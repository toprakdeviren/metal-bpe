import Testing
import Foundation
import Metal
@testable import MetalBPE

let sampleText: String = {
    let words = ("ananas muz elma karpuz cilek portakal mandalina kayisi seftali kiraz "
               + "uzum incir nar erik armut ayva kavun visne dut bogurtlen "
               + "domates salatalik biber patlican havuc kabak lahana ispanak marul pirasa")
        .split(separator: " ").map(String.init)
    var out = ""
    for i in 0..<120 {
        let k = i % words.count
        out += (words[k...] + words[..<k]).joined(separator: " ") + " \(i) tane.\n"
    }
    return out
}()

private func train(_ text: String = sampleText, vocabSize: Int = 400, batchSize: Int = 8) throws -> TrainResult {
    try Trainer.train(bytes: [UInt8](text.utf8), targetVocabSize: vocabSize,
                      batchSize: batchSize, engine: Engine.shared())
}

@Suite("Trainer")
struct TrainerTests {
    @Test("Training reaches the requested vocabulary size")
    func trainingReachesTargetSize() throws {
        let result = try train(vocabSize: 400)
        #expect(result.vocab.size == 400 + SpecialTokens.count)
        #expect(result.mergesCompleted == 400 - 256)
        #expect(result.uniqueWords > 0)
        #expect(result.totalWords >= result.uniqueWords)
    }

    @Test("Training stops early when no pair occurs twice")
    func trainingStopsWhenPairsAreExhausted() throws {
        let result = try train(vocabSize: 8192, batchSize: 64)
        #expect(result.vocab.size < 8192)
        #expect(result.mergesCompleted == result.vocab.size - 256 - SpecialTokens.count)
    }

    @Test("Every learned entry is the concatenation of two earlier entries")
    func learnedEntriesAreWellFormed() throws {
        let entries = try train().vocab.entries
        for i in 256..<(entries.count - SpecialTokens.count) {
            #expect(entries[i].count >= 2)
            let split = (1..<entries[i].count).contains { k in
                let head = Array(entries[i][0..<k]), tail = Array(entries[i][k...])
                return entries[0..<i].contains(head) && entries[0..<i].contains(tail)
            }
            #expect(split)
        }
    }

    @Test("Training is deterministic")
    func trainingIsDeterministic() throws {
        let a = try train(), b = try train()
        #expect(a.vocab.entries == b.vocab.entries)
        #expect(a.vocab.fingerprint == b.vocab.fingerprint)
    }

    @Test("Batch size does not affect the learned vocabulary")
    func batchSizeDoesNotAffectResult() throws {
        let reference = try train(batchSize: 1)
        for batchSize in [8, 64, 512] {
            #expect(try train(batchSize: batchSize).vocab.entries == reference.vocab.entries)
        }
    }

    @Test("Every VocabSize is accepted by the trainer and fits in 16-bit ids")
    func vocabSizeCasesAreValid() {
        for size in VocabSize.allCases {
            #expect(Tokenizer.vocabSizeRange.contains(size.rawValue))
        }
        #expect(VocabSize.allCases.map(\.rawValue).max() == 1 << 16)
    }

    @Test("Training a VocabSize gives exactly that many entries")
    func vocabSizeIsHonoured() throws {
        // 5,000 pseudo-random words, each twice: far more repeated pairs than 1K needs.
        var seed: UInt32 = 1
        func next() -> Int { seed = seed &* 1_664_525 &+ 1_013_904_223; return Int(seed >> 16) }
        let words = (0..<5000).map { _ in
            String((0..<(3 + next() % 6)).map { _ in Character(UnicodeScalar(UInt8(97 + next() % 26))) })
        }
        let text = (words + words).joined(separator: " ")
        let tok = try Tokenizer.train(bytes: [UInt8](text.utf8), vocabSize: .k1)
        #expect(tok.vocabSize == VocabSize.k1.rawValue + Tokenizer.specialTokenNames.count)
    }

    @Test("A list arena that fills up is grown and the result is unchanged")
    func arenaOverflowIsRetried() throws {
        let bytes = [UInt8](sampleText.utf8)
        let normal = try Trainer.train(bytes: bytes, targetVocabSize: 400, engine: Engine.shared())
        let squeezed = try Trainer.train(bytes: bytes, targetVocabSize: 400, engine: Engine.shared(), listEntries: 8)
        #expect(squeezed.listEntries > 8, "the first attempt should have overflowed")
        #expect(squeezed.listEntriesUsed <= squeezed.listEntries)
        #expect(squeezed.vocab.entries == normal.vocab.entries)
    }

    @Test("An append log that fills up is grown and the result is unchanged")
    func logOverflowIsRetried() throws {
        let bytes = [UInt8](sampleText.utf8)
        let normal = try Trainer.train(bytes: bytes, targetVocabSize: 400, engine: Engine.shared())
        let squeezed = try Trainer.train(bytes: bytes, targetVocabSize: 400, engine: Engine.shared(), logRecords: 2)
        #expect(squeezed.logRecords > 2, "the first attempt should have overflowed")
        #expect(squeezed.vocab.entries == normal.vocab.entries)
    }

    @Test("A pair table that fills up is grown and the result is unchanged")
    func pairTableOverflowIsRetried() throws {
        // High-entropy input: every merge produces many new pairs.
        var seed: UInt32 = 3
        let bytes = (0..<300_000).map { _ -> UInt8 in seed = seed &* 1_664_525 &+ 1_013_904_223; return UInt8(seed >> 24) }
        let normal = try Trainer.train(bytes: bytes, targetVocabSize: 1024, engine: Engine.shared())
        let squeezed = try Trainer.train(bytes: bytes, targetVocabSize: 1024, engine: Engine.shared(),
                                         tableSizeOverride: TrainingPipeline.blockCount)
        #expect(squeezed.tableSize > TrainingPipeline.blockCount, "the first attempt should have overflowed")
        #expect(squeezed.vocab.entries == normal.vocab.entries)
    }

    @Test("Inputs beyond the 32-bit limit are rejected, not trapped on")
    func oversizedInputIsRejected() {
        #expect(throws: MetalBPEError.inputTooLarge(Tokenizer.maxInputBytes + 1)) {
            try Tokenizer.checkInputSize(Tokenizer.maxInputBytes + 1)
        }
        #expect(throws: Never.self) { try Tokenizer.checkInputSize(Tokenizer.maxInputBytes) }
    }

    @Test("Input without words is rejected")
    func emptyInputIsRejected() {
        #expect(throws: MetalBPEError.emptyTrainingInput) {
            _ = try Tokenizer.train(bytes: [], vocabSize: .k1)
        }
    }

    @Test("Invalid or oversized GPU buffer allocations throw instead of trapping")
    func bufferAllocationChecks() throws {
        let engine = try Engine.shared()
        #expect(throws: MetalBPEError.self) { _ = try engine.makeBuffer(length: -1) }
        #expect(throws: MetalBPEError.self) { _ = try engine.makeBuffer(length: engine.device.maxBufferLength + 1) }

        let small: [UInt8] = [7, 8, 9]
        let buf = try engine.makeBuffer(bytes: small)
        let copied = Array(UnsafeBufferPointer(start: buf.contents().assumingMemoryBound(to: UInt8.self), count: small.count))
        #expect(copied == small)
    }

    @Test("Apple7 32-bit dirty-block fallback matches 64-bit atomic_max under overflow retries")
    func apple7FallbackMatchesDefaultOnOverflow() throws {
        let bytes = [UInt8](sampleText.utf8)
        let normal = try Trainer.train(bytes: bytes, targetVocabSize: 400, engine: Engine.shared())
        let fallbackEngine = try Engine(use64BitAtomics: false)
        let fallback = try Trainer.train(
            bytes: bytes,
            targetVocabSize: 400,
            engine: fallbackEngine,
            listEntries: 8
        )
        #expect(fallback.vocab.entries == normal.vocab.entries)
        #expect(fallback.vocab.fingerprint == normal.vocab.fingerprint)
    }

    @Test("Training command buffer execution errors drain speculative batches, never mask primary error, and never retry")
    func trainingExecutionErrorDrainsAndDoesNotRetry() throws {
        let engine = try Engine.shared()
        let bytes = [UInt8](sampleText.utf8)

        // 1. Sequential phase: 2 batches in flight, batch 0 fails validation.
        do {
            let words = try WordCounter.wordLayoutGPU(in: bytes, engine: engine)
            var rebuildCalls = 0
            var submitted: [MTLCommandBuffer] = []
            var checks = 0

            #expect(throws: MetalBPEError.gpuUnavailable("injected seq execution error")) {
                _ = try Trainer.train(
                    gpuWords: words,
                    rebuildWords: {
                        rebuildCalls += 1
                        return try WordCounter.wordLayoutGPU(in: bytes, engine: engine)
                    },
                    targetVocabSize: 400,
                    batchSize: 16,
                    engine: engine,
                    waveStartMerge: 500,
                    configureRun: { run in
                        run.onCommandBufferSubmitted = { submitted.append($0) }
                        run.validateCommandBuffer = { _ in
                            checks += 1
                            if checks == 1 {
                                throw MetalBPEError.gpuUnavailable("injected seq execution error")
                            }
                            throw MetalBPEError.gpuUnavailable("secondary error must not mask primary")
                        }
                    }
                )
            }

            #expect(rebuildCalls == 0)
            #expect(submitted.count == 2)
            #expect(submitted.allSatisfy { $0.status == .completed })
        }

        // 2. Wavefront phase: 2 wave batches in flight, wave batch 0 fails validation.
        do {
            let words = try WordCounter.wordLayoutGPU(in: bytes, engine: engine)
            var rebuildCalls = 0
            var submitted: [MTLCommandBuffer] = []
            var checks = 0

            #expect(throws: MetalBPEError.gpuUnavailable("injected wave execution error")) {
                _ = try Trainer.train(
                    gpuWords: words,
                    rebuildWords: {
                        rebuildCalls += 1
                        return try WordCounter.wordLayoutGPU(in: bytes, engine: engine)
                    },
                    targetVocabSize: 1024,
                    batchSize: 64,
                    engine: engine,
                    waveK: 8,
                    waveStartMerge: 0,
                    configureRun: { run in
                        run.onCommandBufferSubmitted = { submitted.append($0) }
                        run.validateCommandBuffer = { _ in
                            checks += 1
                            if checks == 1 {
                                throw MetalBPEError.gpuUnavailable("injected wave execution error")
                            }
                            throw MetalBPEError.gpuUnavailable("secondary error must not mask primary")
                        }
                    }
                )
            }

            #expect(rebuildCalls == 0)
            #expect(submitted.count == 2)
            #expect(submitted.allSatisfy { $0.status == .completed })
        }
    }
}

@Suite("Encoder")
struct EncoderTests {
    private static let tokenizer = Result { try Tokenizer.train(bytes: [UInt8](sampleText.utf8), entryCount: 400) }
    private var tk: Tokenizer { get throws { try Self.tokenizer.get() } }

    private func cpu(_ tk: Tokenizer, _ bytes: [UInt8]) -> [UInt32] {
        ReferenceEncoder.encode(bytes: bytes, index: ReferenceEncoder.buildIndex(vocab: tk.vocab.entries))
    }

    @Test("GPU and CPU encoders agree, and decoding round-trips")
    func gpuMatchesCpuAndRoundTrips() throws {
        let text = "Istanbul Bogazi ve Marmara Denizi manzarasi."
        let tk = try Tokenizer.train(bytes: [UInt8](text.utf8), entryCount: 300)
        #expect(try tk.encode(text) == cpu(tk, [UInt8](text.utf8)))
        #expect(try tk.decode(try tk.encode(text)) == text)
    }

    @Test("Multi-byte UTF-8 round-trips")
    func multiByteRoundTrip() throws {
        let tk = try tk
        for text in ["Türkçe çğıöşü ÇĞİÖŞÜ", "emoji 🇹🇷 ve \u{2026} tipografi", "a\nb\tc"] {
            let tokens = try tk.encode(text)
            #expect(try tk.decode(tokens) == text)
            #expect(cpu(tk, [UInt8](text.utf8)) == tokens)
        }
    }

    @Test("Chunk size does not affect the token stream")
    func chunkSizeDoesNotAffectResult() throws {
        let tk = try tk
        let bytes = [UInt8](sampleText.utf8)
        #expect(bytes.count > 4096)
        let reference = cpu(tk, bytes)
        let encoder = try TrieEncoder(engine: Engine.shared(), vocab: tk.vocab)
        for chunkSize in [512, 1024, 4096, 65536, 1 << 20] {
            #expect(try encoder.encode(bytes: bytes, chunkSize: chunkSize) == reference)
        }
    }

    @Test("Chunks cut only at word boundaries: indentation and long words survive tiny chunks")
    func chunkCutsNeverSplitTokens() throws {
        // Multi-space runs (indentation joins the following word) and words
        // longer than a chunk: the old space-based cut split both.
        var text = ""
        for i in 0..<300 {
            text += "\n      <timestamp>\(i)</timestamp>\n    <id>  \(i * 7)</id>  x"
            if i % 50 == 0 { text += String(repeating: "0", count: 700) + " " + String(repeating: "ş", count: 400) }
        }
        let bytes = [UInt8](text.utf8)
        let tk = try Tokenizer.train(bytes: bytes, entryCount: 600)
        #expect(tk.vocab.entries.contains { $0.starts(with: [0x20, 0x20]) }, "corpus should teach multi-space entries")
        let reference = cpu(tk, bytes)
        let encoder = try TrieEncoder(engine: Engine.shared(), vocab: tk.vocab)
        for chunkSize in [2, 3, 7, 64, 512, 1 << 20] {
            #expect(try encoder.encode(bytes: bytes, chunkSize: chunkSize) == reference, "chunkSize \(chunkSize)")
        }
    }

    @Test("Tokenization is lossless")
    func tokenizationIsLossless() throws {
        let tk = try tk
        let bytes = [UInt8](sampleText.utf8)
        #expect(try tk.decodeBytes(try tk.encode(bytes: bytes)) == bytes)
    }

    @Test("Invalid UTF-8 survives a byte-level round trip")
    func invalidUTF8RoundTrips() throws {
        let tk = try tk
        let bytes: [UInt8] = [0xFF, 0xC3, 0x20, 0x80, 0x61, 0xE2, 0x82]
        #expect(try tk.decodeBytes(try tk.encode(bytes: bytes)) == bytes)
    }

    @Test("GPU decoder ignores special and out-of-range ids and streams large arrays")
    func decoderSpecialsAndLargeStream() throws {
        let tk = try tk
        let baseIds = try tk.encode(sampleText)
        let endId = tk.specialTokenID("end")!
        let decorated = [endId, UInt32.max, 999_999] + baseIds + [endId]
        #expect(try tk.decode(decorated) == sampleText)

        // Multi-pass GPU decode (> 1M tokens) and multi-pass in-memory encode (> passBytes).
        let bigText = String(repeating: sampleText, count: 300)
        let bigBytes = [UInt8](bigText.utf8)
        let smallPassEncoder = try TrieEncoder(engine: Engine.shared(), vocab: tk.vocab, passBytes: 4096)
        let streamedIds = try smallPassEncoder.encode(bytes: bigBytes)
        #expect(streamedIds == (try tk.encode(bigText)))
        let manyIds = Array(repeating: baseIds, count: 800).flatMap { $0 }
        #expect(manyIds.count > 1_050_000)
        #expect(try tk.decodeBytes(manyIds) == Array(repeating: [UInt8](sampleText.utf8), count: 800).flatMap { $0 })
    }

    @Test("GPU decoder awaits newly committed pass when previous pass fails and remains reusable")
    func decoderErrorPathDrainsInFlightPass() throws {
        let tk = try tk
        let baseIds = try tk.encode(sampleText)
        let ids = Array(repeating: baseIds, count: 3).flatMap { $0 }
        let expected = Array(repeating: [UInt8](sampleText.utf8), count: 3).flatMap { $0 }
        let decoder = try TokenDecoder(engine: Engine.shared(), vocab: tk.vocab, passTokens: max(1, baseIds.count / 2))

        var submitted: [MTLCommandBuffer] = []
        var checks = 0
        #expect(throws: MetalBPEError.gpuUnavailable("injected decode failure")) {
            _ = try decoder.decode(
                ids: ids,
                onSubmitted: { submitted.append($0) },
                validateCommandBuffer: { _ in
                    checks += 1
                    if checks == 1 {
                        throw MetalBPEError.gpuUnavailable("injected decode failure")
                    }
                }
            )
        }

        // Pass 1 was already committed before pass 0 failed; defer must have waited for it.
        #expect(submitted.count == 2)
        #expect(submitted[0].status == .completed)
        #expect(submitted[1].status == .completed)

        // Decoder slots are safe to reuse immediately after the error.
        #expect(try decoder.decode(ids: ids) == expected)
    }

    @Test("Empty and single-byte inputs are handled")
    func degenerateInputs() throws {
        let tk = try tk
        #expect(try tk.encode(bytes: []).isEmpty)
        for n in 1...8 {
            let bytes = [UInt8](repeating: UInt8(ascii: "x"), count: n)
            let tokens = try tk.encode(bytes: bytes)
            #expect(tokens == cpu(tk, bytes))
            #expect(try tk.decodeBytes(tokens) == bytes)
        }
    }

    @Test("Streaming a file gives the same tokens as encoding it in memory")
    func fileEncodingMatchesInMemory() throws {
        let tk = try tk
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let input = dir.appendingPathComponent("in.txt"), output = dir.appendingPathComponent("out.bin")
        try Data(sampleText.utf8).write(to: input)

        let count = try tk.encode(contentsOf: input, to: output)
        let written = try Data(contentsOf: output).withUnsafeBytes { Array($0.bindMemory(to: UInt32.self)) }
        #expect(count == written.count)
        #expect(written == (try tk.encode(sampleText)))
    }

    @Test("Unaligned 8-byte window boundaries and shrinking buffer reuse match CPU greedy")
    func unalignedByteWindowAndBufferReuse() throws {
        let tk = try tk
        let corpus = [UInt8](String(repeating: sampleText, count: 20).utf8)
        #expect(corpus.count > 4200)

        let encoder = try TrieEncoder(engine: Engine.shared(), vocab: tk.vocab, passBytes: 513)
        // Alternate large and small odd lengths so `slot.input` keeps stale tail bytes in the last `uint2`.
        let lengths = [4103, 1, 4097, 2, 4096, 3, 4095, 4, 513, 5, 512, 7, 511, 8, 17, 9, 16, 15, 4099]
        for len in lengths {
            let slice = Array(corpus[0..<len])
            let got = try encoder.encode(bytes: slice)
            #expect(got == cpu(tk, slice), "len=\(len)")
            #expect(try tk.decodeBytes(got) == slice, "decode len=\(len)")
        }
    }

    @Test("Any pass size streams the same tokens, even when a word is longer than a pass")
    func passSizeDoesNotAffectFileEncoding() throws {
        let tk = try tk
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let input = dir.appendingPathComponent("in.txt"), output = dir.appendingPathComponent("out.bin")
        // Words of 3,000 and 9,000 bytes: longer than most passes below, so
        // a pass must grow until the word ends instead of cutting it.
        let text = sampleText + String(repeating: "a", count: 3000) + " " + sampleText
            + String(repeating: "ş", count: 4500) + "\n" + sampleText
        let bytes = [UInt8](text.utf8)
        try Data(bytes).write(to: input)
        let reference = cpu(tk, bytes)

        for passBytes in [64, 1000, 4096, 1 << 20] {
            let encoder = try TrieEncoder(engine: Engine.shared(), vocab: tk.vocab, passBytes: passBytes)
            for _ in 0..<2 {   // the second run reuses the grown buffers
                let count = try encoder.encode(file: input, to: output)
                let written = try Data(contentsOf: output).withUnsafeBytes { Array($0.bindMemory(to: UInt32.self)) }
                #expect(count == written.count, "passBytes \(passBytes)")
                #expect(written == reference, "passBytes \(passBytes)")
            }
        }
    }
}
