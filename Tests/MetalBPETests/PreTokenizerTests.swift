import Testing
import Foundation
import CryptoKit
import Metal
@testable import MetalBPE

/// Test-only helper: reads up to `limit` leading bytes of a file into memory.
func readTestFile(_ url: URL, limit: Int? = nil) throws -> [UInt8] {
    let handle = try FileHandle(forReadingFrom: url)
    defer { try? handle.close() }
    let size = Int(try handle.seekToEnd())
    try handle.seek(toOffset: 0)
    let want = limit.map { min($0, size) } ?? size
    let fd = handle.fileDescriptor
    return [UInt8](unsafeUninitializedCapacity: want) { buffer, count in
        var filled = 0
        while filled < want {
            let n = read(fd, buffer.baseAddress!.advanced(by: filled), want - filled)
            if n <= 0 { break }
            filled += n
        }
        count = filled
    }
}

/// Unpacked GPU word layout for assertions against CPU references.
private struct UnpackedWords {
    let syms: [UInt16]
    let meta: [UInt32]
    let uniqueWords: Int
    let totalWords: Int
    let dedupedLength: Int

    init(_ gpu: GPUWordLayout) {
        uniqueWords = gpu.uniqueWords
        totalWords = gpu.totalWords
        dedupedLength = gpu.dedupedLength
        syms = dedupedLength == 0 ? [] : Array(UnsafeBufferPointer(
            start: gpu.wordSyms.contents().bindMemory(to: UInt16.self, capacity: dedupedLength),
            count: dedupedLength))
        meta = uniqueWords == 0 ? [] : Array(UnsafeBufferPointer(
            start: gpu.wordMeta.contents().bindMemory(to: UInt32.self, capacity: uniqueWords * 4),
            count: uniqueWords * 4))
    }

    func wordBytes(_ w: Int) -> [UInt8] {
        let off = Int(meta[w * 4 + 0]), len = Int(meta[w * 4 + 1])
        return syms[off..<(off + len)].map(UInt8.init)
    }

    var counts: [UInt32] {
        (0..<uniqueWords).map { meta[$0 * 4 + 2] }
    }
}

/// Word-start mask (1 = a word begins here) built from the same boundary
/// rule the extractors use.
private func wordStarts(_ bytes: [UInt8]) -> [UInt8] {
    guard !bytes.isEmpty else { return [] }
    var starts = [UInt8](repeating: 0, count: bytes.count)
    starts[0] = 1
    var prev = PreTokenizer.charClass(bytes[0])
    for i in 1..<bytes.count {
        let cls = PreTokenizer.charClass(bytes[i])
        if PreTokenizer.isClassBoundary(prevCls: prev, cls: cls) { starts[i] = 1 }
        prev = cls
    }
    return starts
}

/// Reference word counter, written for clarity: every word in input order, counted
/// in a dictionary, the first occurrence giving the order.
private func referenceWords(_ bytes: [UInt8]) -> (words: [[UInt8]], counts: [UInt32], totalWords: Int, dedupedLength: Int) {
    let starts = wordStarts(bytes)
    var index: [ArraySlice<UInt8>: Int] = [:]
    var words: [[UInt8]] = [], counts: [UInt32] = []
    var total = 0, i = 0
    while i < bytes.count {
        var j = i + 1
        while j < bytes.count && starts[j] == 0 { j += 1 }
        total += 1
        if let k = index[bytes[i..<j]] {
            counts[k] += 1
        } else {
            index[bytes[i..<j]] = words.count
            words.append(Array(bytes[i..<j]))
            counts.append(1)
        }
        i = j
    }
    return (words, counts, total, words.reduce(0) { $0 + $1.count })
}

@Suite("Pre-tokenizer")
struct PreTokenizerTests {
    @Test("Character classes")
    func characterClasses() {
        #expect(PreTokenizer.charClass(0x0A) == 4)
        #expect(PreTokenizer.charClass(0x20) == 2)
        #expect(PreTokenizer.charClass(UInt8(ascii: "7")) == 1)
        #expect(PreTokenizer.charClass(UInt8(ascii: "a")) == 0)
        #expect(PreTokenizer.charClass(UInt8(ascii: "Z")) == 0)
        #expect(PreTokenizer.charClass(0xC3) == 0)
        #expect(PreTokenizer.charClass(UInt8(ascii: ",")) == 3)
        #expect(PreTokenizer.charClass(UInt8(ascii: "'")) == 5)
    }

    @Test("Word starts at exact positions")
    func wordStartPositions() {
        let bytes = [UInt8]("ab 12, x\ny".utf8)
        #expect(wordStarts(bytes) == [1, 0, 1, 0, 0, 1, 1, 0, 0, 1])
    }

    /// The words a text splits into.
    private func words(_ text: String) -> [String] {
        let bytes = [UInt8](text.utf8), starts = wordStarts(bytes)
        var out: [String] = [], cur: [UInt8] = []
        for (b, start) in zip(bytes, starts) {
            if start == 1 && !cur.isEmpty { out.append(String(decoding: cur, as: UTF8.self)); cur = [] }
            cur.append(b)
        }
        if !cur.isEmpty { out.append(String(decoding: cur, as: UTF8.self)) }
        return out
    }

    @Test("Spaces attach to the word that follows them: letters, digits or punctuation")
    func spaceAttachesForward() {
        #expect(words("one two") == ["one", " two"])
        #expect(words("a  42") == ["a", "  42"])
        #expect(words("why ? \"hi\"") == ["why", " ?", " \"", "hi", "\""])
        #expect(words("end ...") == ["end", " ..."])
    }

    @Test("An apostrophe attaches to the letters after it, otherwise it is punctuation")
    func apostropheAttachesToLetters() {
        #expect(words("it's") == ["it", "'s"])
        #expect(words("İstanbul'da") == ["İstanbul", "'da"])
        #expect(words("a 'b'") == ["a", " 'b", "'"])
        #expect(words("x...'s") == ["x", "...'s"])
        #expect(words("1'2") == ["1", "'", "2"])
    }

    @Test("A newline attaches to the word before it; the next word starts after it")
    func newlineEndsTheWord() {
        #expect(words("a\nb") == ["a\n", "b"])
        #expect(words("Yes.\n\nNo") == ["Yes", ".\n\n", "No"])
        #expect(words("x \n y") == ["x", " \n", " y"])
        #expect(words("\n\nz") == ["\n\n", "z"])
    }
}

@Suite("Word counter")
struct WordCounterTests {
    @Test("Unique word extraction counts types and frequencies")
    func uniqueWordExtraction() throws {
        let bytes = [UInt8]("elma armut elma muz armut elma".utf8)
        let u = UnpackedWords(try WordCounter.wordLayoutGPU(in: bytes, engine: Engine.shared()))

        #expect(u.totalWords == 6)
        #expect(u.uniqueWords == 4)
        #expect(u.dedupedLength == 19)
        #expect(u.counts.reduce(0) { $0 + Int($1) } == 6)

        let words = (0..<u.uniqueWords).map { String(decoding: u.wordBytes($0), as: UTF8.self) }
        #expect(words == ["elma", " armut", " elma", " muz"])
        #expect(u.counts == [1, 2, 2, 1])
    }

    @Test("GPU word layout packs contiguous offsets, lengths, counts and zero stamps")
    func wordLayout() throws {
        let bytes = [UInt8]("elma armut elma muz".utf8)
        let engine = try Engine.shared()
        let layout = UnpackedWords(try WordCounter.wordLayoutGPU(in: bytes, engine: engine))
        let ref = referenceWords(bytes)

        #expect(layout.totalWords == ref.totalWords)
        #expect(layout.uniqueWords == ref.words.count)
        #expect(layout.dedupedLength == ref.dedupedLength)
        #expect(layout.syms.count == ref.dedupedLength)
        #expect(layout.meta.count == ref.words.count * 4)

        var expectedOffset: UInt32 = 0
        for w in 0..<layout.uniqueWords {
            #expect(layout.meta[w * 4 + 0] == expectedOffset)
            #expect(layout.meta[w * 4 + 1] == UInt32(ref.words[w].count))
            #expect(layout.meta[w * 4 + 2] == ref.counts[w])
            #expect(layout.meta[w * 4 + 3] == 0)
            #expect(layout.wordBytes(w) == ref.words[w])
            expectedOffset += UInt32(ref.words[w].count)
        }
    }

    private func expectSame(_ bytes: [UInt8], _ label: String) throws {
        let engine = try Engine.shared()
        let ref = referenceWords(bytes)
        let gpuRaw = try WordCounter.wordLayoutGPU(in: bytes, engine: engine)
        let gpu = UnpackedWords(gpuRaw)
        #expect(gpu.uniqueWords == ref.words.count, "\(label): uniqueWords")
        #expect((0..<gpu.uniqueWords).map { gpu.wordBytes($0) } == ref.words, "\(label): words")
        #expect(gpu.counts == ref.counts, "\(label): counts")
        #expect(gpu.totalWords == ref.totalWords, "\(label): totalWords")
        #expect(gpu.dedupedLength == ref.dedupedLength, "\(label): dedupedLength")

        let tempURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("metalbpe-wc-\(UUID().uuidString).bin")
        try Data(bytes).write(to: tempURL)
        defer { try? FileManager.default.removeItem(at: tempURL) }

        for sliceBytes in [WordCounter.fileSliceBytes, 257] {
            let fileRaw = try WordCounter.wordLayoutGPU(
                contentsOf: tempURL,
                limit: nil,
                fileSliceBytes: sliceBytes,
                engine: engine
            )
            let file = UnpackedWords(fileRaw)
            #expect(file.uniqueWords == gpu.uniqueWords, "\(label) [file \(sliceBytes)]: uniqueWords")
            #expect(file.totalWords == gpu.totalWords, "\(label) [file \(sliceBytes)]: totalWords")
            #expect(file.dedupedLength == gpu.dedupedLength, "\(label) [file \(sliceBytes)]: dedupedLength")
            #expect(file.syms == gpu.syms, "\(label) [file \(sliceBytes)]: wordSyms")
            #expect(file.meta == gpu.meta, "\(label) [file \(sliceBytes)]: wordMeta")
        }
    }

    @Test("Same words, counts and order as the reference on edge cases")
    func edgeCases() throws {
        let cases: [(String, [UInt8])] = [
            ("empty", []),
            ("one byte", [0x61]),
            ("one word", [UInt8](repeating: 0x61, count: 100_000)),
            ("newlines", [UInt8](repeating: 0x0A, count: 5000)),
            ("spaces then word", [UInt8](repeating: 0x20, count: 300) + [0x61]),
            ("sample", [UInt8]("elma armut elma muz armut elma".utf8)),
            ("apostrophes", [UInt8]("it's İstanbul'da 1'2 a 'b' x...'s\n\n  ,.;".utf8)),
            ("long vs short near slice cut", [UInt8]((
                "a" + String(repeating: "b", count: 1_998) + "z "
                + String(repeating: "az ab bz ", count: 200)
            ).utf8)),
        ]
        for (label, bytes) in cases { try expectSame(bytes, label) }
    }

    @Test("Same result on repetitive text, many distinct words and random bytes")
    func corpora() throws {
        var text = String(repeating: "kirmizi elma yesil armut sari muz mor uzum 42 kez. ", count: 5_000)
        text += (0..<20_000).map { "kelime\($0) " }.joined() + "Türkçe çğıöşü\n\n  ,.;"
        try expectSame([UInt8](text.utf8), "text")

        // Far more distinct words than the initial table holds: forces regrowth.
        var rng = SystemRandomNumberGenerator()
        let random = (0..<(1 << 20)).map { _ in UInt8.random(in: 0...255, using: &rng) }
        try expectSame(random, "random")

        // Small alphabet: long probe chains of near-identical words.
        let letters = [UInt8]("ab ".utf8)
        try expectSame((0..<(1 << 19)).map { _ in letters.randomElement(using: &rng)! }, "ab")
    }
}

/// Opt-in, with the enwik9 regression suite: the pre-tokenizer's complete
/// output on the whole of enwik9 (word order, offsets, counts) must stay
/// byte-identical to the original implementation's.
@Suite("Word counter regression", .enabled(if: ProcessInfo.processInfo.environment["METALBPE_REGRESSION"] == "1"))
struct WordCounterRegressionTests {
    @Test("enwik9 word layout is unchanged")
    func enwik9Layout() throws {
        try requireEnwik9(enwik9URL)
        let engine = try Engine.shared()
        let t0 = Date()
        let gpu = try WordCounter.wordLayoutGPU(contentsOf: enwik9URL, limit: nil, engine: engine)
        print(String(format: "  enwik9 word count %.3f s", Date().timeIntervalSince(t0)))

        let layout = UnpackedWords(gpu)
        let syms32 = layout.syms.map(UInt32.init)
        var h = SHA256()
        syms32.withUnsafeBytes { h.update(bufferPointer: $0) }
        layout.meta.withUnsafeBytes { h.update(bufferPointer: $0) }
        // Pre-tokenizer rules of todo/018 and todo/019. The CPU dedup of
        // todo/004 and the GPU dedup of todo/030 both produced exactly this.
        #expect(h.finalize().prefix(8).map { String(format: "%02x", $0) }.joined() == "30052d4c7b909718")
        #expect(layout.uniqueWords == 3_169_635)
        #expect(layout.totalWords == 231_530_525)
        #expect(layout.dedupedLength == 28_200_356)
    }
}

private let enwik9URL = URL(fileURLWithPath: #filePath)
    .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    .appendingPathComponent("data/enwik9")

/// Opt-in experiment: dedup on vs off with the same BPE
/// semantics. "Off" feeds every word occurrence to the GPU as its own word
/// with count 1. Merges must be identical; the time and work differ.
///
///     METALBPE_DEDUP_OFF=48 swift test -c release --filter "Dedup on/off"
@Suite("Dedup on/off", .enabled(if: ProcessInfo.processInfo.environment["METALBPE_DEDUP_OFF"] != nil
                              && FileManager.default.fileExists(atPath: enwik9URL.path)))
struct DedupOnOffTests {
    @Test("Every occurrence as its own word learns the same merges")
    func dedupChangesNothing() throws {
        let mb = Int(ProcessInfo.processInfo.environment["METALBPE_DEDUP_OFF"] ?? "") ?? 48
        let bytes = try readTestFile(enwik9URL, limit: mb << 20)
        let engine = try Engine.shared()

        let t0 = Date()
        let on = try Trainer.train(bytes: bytes, targetVocabSize: 16384, engine: engine)
        let onSeconds = Date().timeIntervalSince(t0)

        // Every occurrence, in order, count 1.
        var meta = [UInt32]()
        var start = 0
        for i in 1...bytes.count where i == bytes.count || PreTokenizer.wordBoundary[Int(bytes[i - 1]) << 8 | Int(bytes[i])] {
            meta += [UInt32(start), UInt32(i - start), 1, 0]   // offset, length, count, stamp
            start = i
        }
        let syms16 = bytes.map(UInt16.init)
        func makeWords() throws -> GPUWordLayout {
            GPUWordLayout(wordSyms: try engine.makeBuffer(bytes: syms16),
                          wordMeta: try engine.makeBuffer(bytes: meta),
                          uniqueWords: meta.count / 4,
                          totalWords: meta.count / 4,
                          dedupedLength: syms16.count)
        }
        let words = try makeWords()
        let t1 = Date()
        let off = try Trainer.train(gpuWords: words, rebuildWords: makeWords, targetVocabSize: 16384,
                                    engine: engine, listEntries: 1 << 27)
        let offSeconds = Date().timeIntervalSince(t1)

        let onDeduped = try WordCounter.wordLayoutGPU(in: bytes, engine: engine).dedupedLength
        print(String(format: "  dedup ON : %d words fed, %d symbols · train %.2f s (dedup %.2f, GPU %.2f) · list %d entries",
                     on.uniqueWords, onDeduped, onSeconds, on.dedupSeconds, on.gpuSeconds, on.listEntriesUsed))
        print(String(format: "  dedup OFF: %d words fed, %d symbols · train %.2f s (GPU %.2f) · list %d entries · table %d",
                     off.uniqueWords, words.dedupedLength, offSeconds, off.gpuSeconds, off.listEntriesUsed, off.tableSize))
        #expect(off.vocab.entries == on.vocab.entries)
        #expect(off.vocab.fingerprint == on.vocab.fingerprint)
    }
}

