/*
 * Tokenizer.swift
 *
 * Public BPE tokenizer surface: GPU training, greedy encoding, streaming
 * dataset writing, and GPU decoding.
 *
 *   LIFECYCLE   loading, saving, and training a vocabulary
 *   VOCABULARY  size, FNV-1a fingerprint, and reserved special tokens
 *   ENCODING    in-memory strings/bytes and streaming files
 *   DATASETS    atomic `.dxft` dataset writing and mmap layout inspection
 *   DECODING    token ids back to exact bytes or UTF-8 text on the GPU
 */

import Foundation
import Metal


/* GPU-resident encoded token buffer returned by zero-copy `Tokenizer.encode(metalBuffer:byteCount:)`. */
public struct EncodedBuffer: @unchecked Sendable {
    public let tokens: MTLBuffer
    public let count: Int
}


/* GPU-resident decoded byte buffer returned by zero-copy `Tokenizer.decode(metalBuffer:tokenCount:)`. */
public struct DecodedBuffer: @unchecked Sendable {
    public let bytes: MTLBuffer
    public let byteCount: Int
}


public final class Tokenizer: @unchecked Sendable {
    static let vocabSizeRange = 257...65_536

    public static let maxInputBytes = Int(UInt32.max)
    public static let maxDatasetTokens = Int(UInt32.max)
    public static let specialTokenNames: [String] = SpecialTokens.names

    let vocab: Vocab
    private let encoder: TrieEncoder
    private let decoder: TokenDecoder
    private let lock = NSLock()


    static func checkInputSize(_ byteCount: Int) throws {
        if byteCount > maxInputBytes {
            throw MetalBPEError.inputTooLarge(byteCount)
        }
    }


    /* ============================================================
     * LIFECYCLE
     * ============================================================ */

    init(vocab: Vocab, engine: Engine) throws {
        self.vocab = vocab
        self.encoder = try TrieEncoder(engine: engine, vocab: vocab)
        self.decoder = try TokenDecoder(engine: engine, vocab: vocab)
    }


    /* Loads the vocabulary of a `.dxft` vocabulary or dataset file (skipping any token stream). */
    public convenience init(contentsOf url: URL) throws {
        let vocab = try Dxft.decode(contentsOf: url)
        let engine = try Engine.shared()
        try self.init(vocab: vocab, engine: engine)
    }


    /* Writes the vocabulary atomically as a standalone `.dxft` file. */
    public func save(to url: URL) throws {
        let encoded = Dxft.encode(vocab)
        try encoded.write(to: url, options: .atomic)
    }


    /* Trains a vocabulary on the GPU from a file (or its leading `maxBytes`). */
    public static func train(
        contentsOf url: URL,
        vocabSize: VocabSize,
        maxBytes: Int? = nil
    ) throws -> Tokenizer {
        let engine = try Engine.shared()
        let result = try Trainer.train(
            contentsOf: url,
            maxBytes: maxBytes,
            configuration: TrainingConfiguration(targetVocabSize: vocabSize.rawValue),
            engine: engine
        )
        return try Tokenizer(vocab: result.vocab, engine: engine)
    }


    /* Trains a vocabulary on the GPU from an in-memory byte array. */
    public static func train(bytes: [UInt8], vocabSize: VocabSize) throws -> Tokenizer {
        return try train(bytes: bytes, entryCount: vocabSize.rawValue)
    }


    /* Trains to an arbitrary entry count in `vocabSizeRange` (used by unit tests). */
    static func train(bytes: [UInt8], entryCount: Int) throws -> Tokenizer {
        let engine = try Engine.shared()
        let result = try Trainer.train(
            bytes: bytes,
            configuration: TrainingConfiguration(targetVocabSize: entryCount),
            engine: engine
        )
        return try Tokenizer(vocab: result.vocab, engine: engine)
    }


    /* ============================================================
     * VOCABULARY
     * ============================================================ */

    /* Metal device backing this tokenizer (use to allocate compatible `MTLBuffer`s). */
    public var device: MTLDevice {
        return encoder.engine.device
    }


    /* Total number of token ids, including the 16 reserved special tokens. */
    public var vocabSize: Int {
        return vocab.size
    }


    /* Order-sensitive FNV-1a hex digest over every entry in the vocabulary. */
    public var fingerprint: String {
        return vocab.fingerprint
    }


    /* The token id of a reserved special token, or `nil` when `name` is unknown. */
    public func specialTokenID(_ name: String) -> UInt32? {
        guard let tokenID = SpecialTokens.id(of: name, vocabSize: vocabSize) else {
            return nil
        }

        return UInt32(tokenID)
    }


    /* ============================================================
     * ENCODING
     * ============================================================ */

    public func encode(_ text: String) throws -> [UInt32] {
        var utf8Text = text

        return try utf8Text.withUTF8 { utf8Buffer in
            try Self.checkInputSize(utf8Buffer.count)
            lock.lock()
            defer { lock.unlock() }
            return try encoder.encode(buffer: utf8Buffer)
        }
    }


    public func encode(bytes: [UInt8]) throws -> [UInt32] {
        try Self.checkInputSize(bytes.count)

        return try bytes.withUnsafeBufferPointer { byteBuffer in
            lock.lock()
            defer { lock.unlock() }
            return try encoder.encode(buffer: byteBuffer)
        }
    }


/*
 * Synchronous GPU-to-GPU encode:
 *   - `input` must belong to `tokenizer.device`. When `input.length >= ((byteCount + 7) & ~7)`,
 *     the GPU reads `input` directly with zero copies (`.shared` or `.private`); shorter `.shared`
 *     buffers fall back to an internal staging copy.
 *   - `into` (optional) must belong to `tokenizer.device`, hold at least `max(16, byteCount * 4)`
 *     bytes, and must not alias `input`. When omitted, a fresh caller-owned `.shared` buffer is
 *     returned and is never overwritten by subsequent calls.
 *   - Synchronous: GPU work is complete when the call returns.
 */
    public func encode(
        metalBuffer input: MTLBuffer,
        byteCount: Int,
        into output: MTLBuffer? = nil,
        chunkSize: Int = 512
    ) throws -> EncodedBuffer {
        lock.lock()
        defer { lock.unlock() }
        let res = try encoder.encode(metalBuffer: input, byteCount: byteCount, into: output, chunkSize: chunkSize)
        return EncodedBuffer(tokens: res.tokens, count: res.count)
    }


    /* Streams a file of any size through the GPU and writes little-endian `UInt32` token ids. */
    @discardableResult
    public func encode(contentsOf input: URL, to output: URL) throws -> Int {
        lock.lock()
        defer { lock.unlock() }
        return try encoder.encode(file: input, to: output)
    }


    /* ============================================================
     * DATASETS
     * ============================================================ */

    /*
     * Streams `input` into a single `.dxft` dataset file (header, raw `UInt32` token
     * stream at byte 16, then vocabulary JSON), replacing `output` atomically on success.
     */
    @discardableResult
    public func encode(contentsOf input: URL, toDataset output: URL) throws -> Int {
        return try encode(contentsOf: input, toDataset: output, maxTokens: Self.maxDatasetTokens)
    }


    func encode(contentsOf input: URL, toDataset output: URL, maxTokens: Int) throws -> Int {
        lock.lock()
        defer { lock.unlock() }
        return try DxftDatasetWriter.write(
            from: input,
            to: output,
            vocab: vocab,
            encoder: encoder,
            maxTokens: maxTokens
        )
    }


    /* The byte offset (always 16, 4-byte aligned) and token count of a `.dxft` dataset file. */
    public static func datasetTokens(in url: URL) throws -> (byteOffset: Int, count: Int) {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }

        let layout = try Dxft.layout(of: handle)
        return (layout.tokenOffset, layout.tokenCount)
    }


    /* ============================================================
     * DECODING
     * ============================================================ */

    public func decode(_ ids: [UInt32]) throws -> String {
        return String(decoding: try decodeBytes(ids), as: UTF8.self)
    }


    /* Decodes token ids into exact bytes on the GPU; special and out-of-range ids emit nothing. */
    public func decodeBytes(_ ids: [UInt32]) throws -> [UInt8] {
        if ids.isEmpty {
            return []
        }

        lock.lock()
        defer { lock.unlock() }
        return try decoder.decode(ids: ids)
    }


    /*
     * Synchronous GPU-to-GPU decode:
     *   - `ids` must belong to `tokenizer.device` and hold at least `tokenCount * 4` bytes
     *     (`.shared` or `.private`).
     *   - Returns a fresh caller-owned `.shared` `MTLBuffer` (never mutated by subsequent calls).
     *   - Synchronous: GPU work is complete when the call returns.
     */
    public func decode(metalBuffer ids: MTLBuffer, tokenCount: Int) throws -> DecodedBuffer {
        lock.lock()
        defer { lock.unlock() }
        let res = try decoder.decode(metalBuffer: ids, tokenCount: tokenCount)
        return DecodedBuffer(bytes: res.bytes, byteCount: res.byteCount)
    }
}
