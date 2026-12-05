/*
 * Dxft.swift
 *
 * Binary `.dxft` container format: a 16-byte little-endian header, an optional
 * 4-byte-aligned `UInt32` token stream, and the vocabulary as a JSON array of
 * byte arrays (`DxftJSON.swift`).
 *
 *   HEADER   16-byte header layout, parsing, and validation against file size
 *   LOADING  reading `.dxft` files or buffers while skipping token sections
 */

import Foundation


enum Dxft {

    /* ============================================================
     * HEADER
     * ============================================================ */

    /* Little-endian UInt32 magic (`0x44584654`; on-disk bytes `54 46 58 44` / ASCII `TFXD`). */
    static let magic: UInt32 = 0x4458_4654
    static let headerBytes = 16


    struct Layout {
        let vocabularySize: Int
        let tokenCount: Int
        let jsonLength: Int

        var tokenOffset: Int {
            return Dxft.headerBytes
        }

        var jsonOffset: Int {
            return Dxft.headerBytes + tokenCount * 4
        }
    }


    static func header(vocabularySize: Int, tokenCount: Int, jsonLength: Int) -> Data {
        var data = Data(capacity: headerBytes)
        let fields = [magic, UInt32(vocabularySize), UInt32(tokenCount), UInt32(jsonLength)]

        for field in fields {
            withUnsafeBytes(of: field.littleEndian) { fieldBytes in
                data.append(contentsOf: fieldBytes)
            }
        }

        return data
    }


    static func encode(_ vocab: Vocab) -> Data {
        let json = encodeByteArrays(vocab)
        var data = header(vocabularySize: vocab.size, tokenCount: 0, jsonLength: json.count)
        data.append(json)
        return data
    }


    /* Parses and validates the 16-byte `.dxft` header against `totalBytes`. */
    static func parseHeader(_ head: Data, totalBytes: Int) throws -> Layout {
        if head.count < headerBytes {
            throw MetalBPEError.invalidVocabularyFile("shorter than the 16-byte header")
        }

        func readField(_ byteOffset: Int) -> Int {
            return head.withUnsafeBytes { raw in
                Int(raw.loadUnaligned(fromByteOffset: byteOffset, as: UInt32.self).littleEndian)
            }
        }

        let fileMagic = UInt32(truncatingIfNeeded: readField(0))

        if fileMagic != magic {
            throw MetalBPEError.invalidVocabularyFile(String(format: "bad magic 0x%08X", fileMagic))
        }

        let parsed = Layout(vocabularySize: readField(4), tokenCount: readField(8), jsonLength: readField(12))
        let isTruncated = parsed.jsonLength <= 0 || totalBytes < parsed.jsonOffset + parsed.jsonLength

        if isTruncated {
            throw MetalBPEError.invalidVocabularyFile("truncated or has no vocabulary")
        }

        return parsed
    }


    /* Reads and validates the 16-byte `.dxft` header against `handle`'s file size. */
    static func layout(of handle: FileHandle) throws -> Layout {
        let fileSize = Int(try handle.seekToEnd())
        try handle.seek(toOffset: 0)

        guard let head = try handle.read(upToCount: headerBytes), head.count == headerBytes else {
            throw MetalBPEError.invalidVocabularyFile("shorter than the 16-byte header")
        }

        return try parseHeader(head, totalBytes: fileSize)
    }


    /* ============================================================
     * LOADING
     * ============================================================ */

    /* Reads only the header and JSON section of a `.dxft` file, skipping any token stream. */
    static func decode(contentsOf url: URL) throws -> Vocab {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }

        let fileLayout = try layout(of: handle)
        try handle.seek(toOffset: UInt64(fileLayout.jsonOffset))

        guard let json = try handle.read(upToCount: fileLayout.jsonLength),
              json.count == fileLayout.jsonLength else {
            throw MetalBPEError.invalidVocabularyFile("truncated or has no vocabulary")
        }

        return try validate(json: json, range: 0..<json.count, expectedCount: fileLayout.vocabularySize)
    }


    /* Decodes an in-memory `.dxft` blob and checks encoder invariants. */
    static func decode(_ data: Data) throws -> Vocab {
        let parsed = try parseHeader(data, totalBytes: data.count)
        let jsonStart = parsed.jsonOffset
        let jsonEnd = jsonStart + parsed.jsonLength
        return try validate(json: data, range: jsonStart..<jsonEnd, expectedCount: parsed.vocabularySize)
    }


    private static func validate(json: Data, range: Range<Int>, expectedCount: Int) throws -> Vocab {
        guard let vocab = parseVocab(json, range: range) else {
            throw MetalBPEError.invalidVocabularyFile("malformed vocabulary JSON")
        }

        if vocab.size != expectedCount {
            throw MetalBPEError.invalidVocabularyFile("header says \(expectedCount) entries, found \(vocab.size)")
        }

        if !vocab.hasByteAlphabet {
            throw MetalBPEError.invalidVocabularyFile("ids 0-255 are not the 256 single bytes")
        }

        let minSupportedEntries = 256 + SpecialTokens.count
        let maxLearnedEntries = Tokenizer.vocabSizeRange.upperBound
        let maxSupportedEntries = maxLearnedEntries + SpecialTokens.count

        if vocab.size < minSupportedEntries {
            throw MetalBPEError.invalidVocabularyFile(
                "\(vocab.size) entries; at least \(minSupportedEntries) (256 bytes + \(SpecialTokens.count) reserved specials) are required"
            )
        }

        if vocab.size > maxSupportedEntries {
            throw MetalBPEError.invalidVocabularyFile("\(vocab.size) entries; at most \(maxSupportedEntries) are supported")
        }

        let specialStart = vocab.size - SpecialTokens.count

        for id in 256..<specialStart {
            if vocab[id].count < 2 {
                throw MetalBPEError.invalidVocabularyFile(
                    "learned entry at id \(id) has \(vocab[id].count) byte(s); expected at least 2"
                )
            }
        }

        for id in specialStart..<vocab.size {
            if !vocab[id].isEmpty {
                throw MetalBPEError.invalidVocabularyFile(
                    "non-empty entry at reserved special token id \(id)"
                )
            }
        }

        if vocab.size > maxLearnedEntries {
            for id in maxLearnedEntries..<vocab.size {
                if !vocab[id].isEmpty {
                    throw MetalBPEError.invalidVocabularyFile(
                        "non-empty entry at reserved id \(id); learned ids fit in 0...65,535"
                    )
                }
            }
        }

        return vocab
    }
}
