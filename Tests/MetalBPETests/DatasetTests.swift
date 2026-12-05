import Testing
import Foundation
@testable import MetalBPE

@Suite("Dataset file")
struct DatasetTests {
    private let tk: Tokenizer

    init() throws {
        tk = try Tokenizer.train(bytes: [UInt8](sampleText.utf8), entryCount: 400)
    }

    /// A fresh directory with the corpus in it; removed by the caller.
    private func workspace(_ text: String = sampleText) throws -> (dir: URL, input: URL) {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let input = dir.appendingPathComponent("corpus.txt")
        try Data(text.utf8).write(to: input)
        return (dir, input)
    }

    private func tokens(_ url: URL, at section: (byteOffset: Int, count: Int)) throws -> [UInt32] {
        let data = try Data(contentsOf: url)
        return data.withUnsafeBytes { raw in
            (0..<section.count).map {
                UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: section.byteOffset + $0 * 4, as: UInt32.self))
            }
        }
    }

    @Test("A dataset file holds the tokens and the vocabulary that produced them")
    func roundTrip() throws {
        let (dir, input) = try workspace()
        defer { try? FileManager.default.removeItem(at: dir) }
        let output = dir.appendingPathComponent("corpus.dxft")

        let count = try tk.encode(contentsOf: input, toDataset: output)
        let section = try Tokenizer.datasetTokens(in: output)
        #expect(section.byteOffset == 16)
        #expect(section.byteOffset % 4 == 0)
        #expect(section.count == count)
        #expect(try tokens(output, at: section) == tk.encode(sampleText))

        let loaded = try Tokenizer(contentsOf: output)
        #expect(loaded.fingerprint == tk.fingerprint)
        let size = try FileManager.default.attributesOfItem(atPath: output.path)[.size] as! Int
        #expect(size == 16 + count * 4 + Dxft.encodeByteArrays(tk.vocab).count)
        #expect(try FileManager.default.contentsOfDirectory(atPath: dir.path).sorted() == ["corpus.dxft", "corpus.txt"])
    }

    @Test("A vocabulary file has an empty token section")
    func vocabularyFileHasNoTokens() throws {
        let (dir, _) = try workspace()
        defer { try? FileManager.default.removeItem(at: dir) }
        let url = dir.appendingPathComponent("vocab.dxft")
        try tk.save(to: url)
        let section = try Tokenizer.datasetTokens(in: url)
        #expect(section.byteOffset == 16 && section.count == 0)
        #expect(throws: MetalBPEError.self) { _ = try Tokenizer.datasetTokens(in: dir.appendingPathComponent("corpus.txt")) }
    }

    @Test("Over the token limit: an explicit error, nothing left behind, an existing file untouched")
    func limitLeavesNothingBehind() throws {
        let (dir, input) = try workspace()
        defer { try? FileManager.default.removeItem(at: dir) }
        let output = dir.appendingPathComponent("corpus.dxft")

        #expect(throws: MetalBPEError.tooManyTokensForDataset(limit: 10)) {
            _ = try tk.encode(contentsOf: input, toDataset: output, maxTokens: 10)
        }
        #expect(try FileManager.default.contentsOfDirectory(atPath: dir.path) == ["corpus.txt"])

        // A file already at the destination survives a failed write.
        try tk.save(to: output)
        let before = try Data(contentsOf: output)
        #expect(throws: MetalBPEError.self) {
            _ = try tk.encode(contentsOf: input, toDataset: output, maxTokens: 10)
        }
        #expect(try Data(contentsOf: output) == before)
        #expect(try FileManager.default.contentsOfDirectory(atPath: dir.path).sorted() == ["corpus.dxft", "corpus.txt"])

        // Exactly at the limit is allowed.
        let count = try tk.encode(sampleText).count
        #expect(try tk.encode(contentsOf: input, toDataset: output, maxTokens: count) == count)
    }

    @Test("Stopping at the limit mid-stream leaves the encoder usable")
    func limitMidStream() throws {
        let text = String(repeating: sampleText, count: 4)
        let (dir, input) = try workspace(text)
        defer { try? FileManager.default.removeItem(at: dir) }
        let encoder = try TrieEncoder(engine: Engine.shared(), vocab: tk.vocab, passBytes: 256)
        let reference = try tk.encode(text)
        let output = dir.appendingPathComponent("out.bin")

        for limit in [1, reference.count / 3, reference.count - 1] {
            FileManager.default.createFile(atPath: output.path, contents: nil)
            let handle = try FileHandle(forWritingTo: output)
            #expect(throws: MetalBPEError.tooManyTokensForDataset(limit: limit)) {
                _ = try encoder.encode(file: input, into: handle, maxTokens: limit)
            }
            try handle.close()
            // The next stream through the same buffers is intact.
            let count = try encoder.encode(file: input, to: output)
            let written = try Data(contentsOf: output).withUnsafeBytes { Array($0.bindMemory(to: UInt32.self)) }
            #expect(count == reference.count && written == reference)
        }
    }

    @Test("File encoding fails loudly on unreadable/directory inputs, preserves output, supports in-place and /dev/null")
    func fileEncodingErrorAndAtomicSafety() throws {
        let (dir, input) = try workspace()
        defer { try? FileManager.default.removeItem(at: dir) }

        let output = dir.appendingPathComponent("existing.bin")
        let sentinel = Data("keep-me-intact".utf8)
        try sentinel.write(to: output)

        let missing = dir.appendingPathComponent("does-not-exist.txt")
        #expect(throws: Error.self) { _ = try tk.encode(contentsOf: missing, to: output) }
        #expect(try Data(contentsOf: output) == sentinel)

        #expect(throws: Error.self) { _ = try tk.encode(contentsOf: dir, to: output) }
        #expect(try Data(contentsOf: output) == sentinel)

        #expect(throws: Error.self) { _ = try tk.encode(contentsOf: missing, toDataset: output) }
        #expect(try Data(contentsOf: output) == sentinel)

        #expect(throws: Error.self) { _ = try tk.encode(contentsOf: dir, toDataset: output) }
        #expect(try Data(contentsOf: output) == sentinel)

        // Direct read(2) error (EISDIR on a directory fd) throws instead of returning 0 tokens silently.
        let encoder = try TrieEncoder(engine: Engine.shared(), vocab: tk.vocab)
        let dirFD = open(dir.path, O_RDONLY)
        #expect(dirFD >= 0)
        defer { if dirFD >= 0 { close(dirFD) } }
        let scratchOut = dir.appendingPathComponent("scratch.bin")
        FileManager.default.createFile(atPath: scratchOut.path, contents: nil)
        let outHandle = try FileHandle(forWritingTo: scratchOut)
        defer { try? outHandle.close() }
        #expect(throws: CocoaError.self) {
            _ = try encoder.encode(descriptor: dirFD, path: dir.path, into: outHandle)
        }

        // In-place output (`input == output`) succeeds atomically.
        let expected = try tk.encode(sampleText)
        let inPlace = dir.appendingPathComponent("inplace.bin")
        try Data(sampleText.utf8).write(to: inPlace)
        let inPlaceCount = try tk.encode(contentsOf: inPlace, to: inPlace)
        let inPlaceWritten = try Data(contentsOf: inPlace).withUnsafeBytes { Array($0.bindMemory(to: UInt32.self)) }
        #expect(inPlaceCount == expected.count && inPlaceWritten == expected)

        // Character-device sink (`/dev/null`) streams without attempting atomic rename.
        let nullCount = try tk.encode(contentsOf: input, to: URL(fileURLWithPath: "/dev/null"))
        #expect(nullCount == expected.count)

        let entries = try FileManager.default.contentsOfDirectory(atPath: dir.path)
        #expect(!entries.contains { $0.hasSuffix(".partial") })
    }
}
