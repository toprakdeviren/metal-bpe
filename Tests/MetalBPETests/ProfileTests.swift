import Testing
import Foundation
import Metal
@testable import MetalBPE

// Per-kernel GPU time of a real training run on enwik9, by training phase.
//
//     METALBPE_PROFILE=1 swift test -c release --filter Profile
//     (METALBPE_PROFILE_MB=48 for a slice, METALBPE_PROFILE_VOCAB=65536)
//
// Each kernel runs in its own encoder (this GPU timestamps only at encoder
// boundaries) and each merge in its own command buffer, so absolute numbers
// run higher than in batched training and short kernels can look slower
// (the GPU clocks down between tiny command buffers). Compare shares and
// trends; judge speed with the regression suite.
@Suite("Profile", .enabled(if: ProcessInfo.processInfo.environment["METALBPE_PROFILE"] == "1"))
struct ProfileTests {
    @Test func profile() throws {
        let env = ProcessInfo.processInfo.environment
        let limit = Int(env["METALBPE_PROFILE_MB"] ?? "0").map { $0 > 0 ? $0 << 20 : nil } ?? nil
        let vocabSize = Int(env["METALBPE_PROFILE_VOCAB"] ?? "16384")!
        let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().appendingPathComponent("data/enwik9")
        let engine = try Engine.shared()
        let words = try WordCounter.wordLayoutGPU(contentsOf: url, limit: limit, engine: engine)

        // Same setup as Trainer.train; the kernels are then encoded one per encoder.
        let tableSize = TrainingPipeline.pickTableSize(dedupedLength: words.dedupedLength)
        let run = try TrainingRun(engine: engine, gpuWords: words, tableSize: tableSize,
                                  listEntries: TrainingBuffers.initialListEntries(uniqueWords: words.uniqueWords),
                                  logRecords: TrainingBuffers.initialLogRecords(uniqueWords: words.uniqueWords),
                                  maxBatchSize: 1)
        let buffers = run.buffers, ctx = run.context
        print("  words unique \(words.uniqueWords) table \(tableSize) slotsPerBlock \(buffers.slotsPerBlock)")

        let desc = MTLCounterSampleBufferDescriptor()
        desc.counterSet = engine.device.counterSets!.first { $0.name == "timestamp" }!
        desc.sampleCount = 16
        desc.storageMode = .shared
        let samples = try engine.device.makeCounterSampleBuffer(descriptor: desc)

        let names = ["rebuild", "refresh", "select", "apply"]
        struct Row { var merge: Int; var ticks: [UInt64]; var applyCount: UInt32; var maxCount: UInt32 }
        var rows: [Row] = []
        let totalMerges = vocabSize - 256
        let mergesDone = buffers.iterState.contents().advanced(by: IterState.mergesDoneOffset)
        let wall0 = Date()

        for m in 0..<totalMerges {
            mergesDone.storeBytes(of: UInt32(0), as: UInt32.self)
            let cmd = try engine.makeCommandBuffer()
            var kernels: [(Int, (MTLComputeCommandEncoder) -> Void)] = []
            if m == 0 { kernels.append((0, { TrainingPipeline.encodeRebuild($0, ctx) })) }
            kernels.append((1, { TrainingPipeline.encodeRefreshMax($0, ctx) }))
            kernels.append((2, { TrainingPipeline.encodeSelectWalk($0, ctx) }))
            kernels.append((3, { TrainingPipeline.encodeApplyWords($0, ctx) }))
            for (j, k) in kernels.enumerated() {
                let pass = MTLComputePassDescriptor()
                pass.sampleBufferAttachments[0].sampleBuffer = samples
                pass.sampleBufferAttachments[0].startOfEncoderSampleIndex = 2 * j
                pass.sampleBufferAttachments[0].endOfEncoderSampleIndex = 2 * j + 1
                let enc = cmd.makeComputeCommandEncoder(descriptor: pass)!
                k.1(enc)
                enc.endEncoding()
            }
            cmd.commit()
            cmd.waitUntilCompleted()
            let data = try samples.resolveCounterRange(0..<(2 * kernels.count))!
            let ts = data.withUnsafeBytes { Array($0.bindMemory(to: MTLCounterResultTimestamp.self)) }
            var ticks = [UInt64](repeating: 0, count: 4)
            for (j, k) in kernels.enumerated() { ticks[k.0] = ts[2 * j + 1].timestamp &- ts[2 * j].timestamp }
            let it = buffers.iterState.contents().bindMemory(to: UInt32.self, capacity: 12)
            rows.append(Row(merge: m, ticks: ticks, applyCount: it[2], maxCount: it[7]))
            let err = buffers.errorState.contents().load(as: UInt32.self)
            if err != 0 { print("  stop at merge \(m), flag \(err)"); break }
        }
        let wall = Date().timeIntervalSince(wall0)

        print(String(format: "  merges %d wall %.2f s (one command buffer per merge)", rows.count, wall))

        // Counter-sample timestamps on Apple GPUs are nanoseconds.
        func ms(_ t: UInt64) -> Double { Double(t) / 1e6 }
        let totals = (0..<4).map { k in rows.reduce(0.0) { $0 + ms($1.ticks[k]) } }
        let sum = totals.reduce(0, +)
        for k in 0..<4 { print(String(format: "  total %-8@ %8.1f ms  %5.1f%%", names[k], totals[k], 100 * totals[k] / sum)) }

        let edges = [0, 16, 256, 1024, 4096, 8192, rows.count]
        print("    merges        refresh_us  select_us  apply_us   words/merge  pairCount")
        for b in 0..<(edges.count - 1) where edges[b] < rows.count {
            let r = rows[edges[b]..<min(edges[b + 1], rows.count)]
            let n = Double(r.count)
            func avg(_ k: Int) -> Double { r.reduce(0.0) { $0 + ms($1.ticks[k]) } / n * 1000 }
            let wordsAvg = r.reduce(0.0) { $0 + Double($1.applyCount) } / n
            let countAvg = r.reduce(0.0) { $0 + Double($1.maxCount) } / n
            print(String(format: "  %5d-%-6d  %9.1f  %9.1f  %9.1f  %11.0f  %9.0f",
                         edges[b], min(edges[b + 1], rows.count), avg(1), avg(2), avg(3), wordsAvg, countAvg))
        }
        let slowSelect = rows.sorted { $0.ticks[2] > $1.ticks[2] }.prefix(5)
        for r in slowSelect {
            print(String(format: "  slow select merge %d: %.1f us, words %d", r.merge, ms(r.ticks[2]) * 1000, r.applyCount))
        }
    }
}

// Production batched Wavefront training + in-memory codec profiler (zero disk write noise).
//
//     METALBPE_WAVE_PROFILE=1 METALBPE_PROFILE_INPUT=/path/to/enwik9 swift test -c release --filter BatchedProfile
@Suite("BatchedProfile", .enabled(if: ProcessInfo.processInfo.environment["METALBPE_WAVE_PROFILE"] == "1"))
struct BatchedProfileTests {
    @Test func batchedProfile() throws {
        let env = ProcessInfo.processInfo.environment
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent()
        let corpusURL = URL(fileURLWithPath: env["METALBPE_PROFILE_INPUT"] ?? "data/enwik9", relativeTo: root)
        let sliceMB = Int(env["METALBPE_PROFILE_MB"] ?? "256") ?? 256
        let engine = try Engine.shared()

        let fh = try FileHandle(forReadingFrom: corpusURL)
        defer { try? fh.close() }
        let sliceData = try fh.read(upToCount: sliceMB << 20) ?? Data()
        let bytes = [UInt8](sliceData)
        print(String(format: "PROFILE_INPUT: %d MiB (%d bytes)", bytes.count >> 20, bytes.count))

        // 1. WordCounter + LongWordPartition.scan
        let wcT0 = CFAbsoluteTimeGetCurrent()
        let layout = try WordCounter.wordLayoutGPU(in: bytes, engine: engine)
        let wcMs = (CFAbsoluteTimeGetCurrent() - wcT0) * 1000
        let partT0 = CFAbsoluteTimeGetCurrent()
        let part = try LongWordPartition.scan(gpuWords: layout)
        let partMs = (CFAbsoluteTimeGetCurrent() - partT0) * 1000
        print(String(format: "PROFILE_DEDUP: wordLayoutGPU %.2f ms · LongWordPartition.scan %.3f ms · unique=%d wLong=%d nLong=%d",
                     wcMs, partMs, layout.uniqueWords, part.wLong, part.nLong))

        // 2. Production Batched Wavefront Training (16K and 64K)
        var vocab16: Vocab!
        for vocabTarget in [16384, 65536] {
            var gpuRuns: [Double] = []
            var wallRuns: [Double] = []
            var lastWaves = 0
            var lastFP = ""
            for _ in 0..<3 {
                let cfg = TrainingConfiguration(targetVocabSize: vocabTarget)
                let t0 = CFAbsoluteTimeGetCurrent()
                let res = try Trainer.train(bytes: bytes, configuration: cfg, engine: engine)
                let wall = CFAbsoluteTimeGetCurrent() - t0
                gpuRuns.append(res.gpuSeconds * 1000)
                wallRuns.append(wall * 1000)
                lastWaves = res.wavesExecuted
                lastFP = res.vocab.fingerprint
                if vocabTarget == 16384 { vocab16 = res.vocab }
            }
            gpuRuns.sort()
            wallRuns.sort()
            print(String(format: "PROFILE_TRAIN_%dK: gpu_med %.1f ms (min %.1f) · wall_med %.1f ms · waves=%d · fp=%@",
                         vocabTarget / 1024, gpuRuns[1], gpuRuns[0], wallRuns[1], lastWaves, lastFP))
        }

        // 3. In-memory Greedy Encoding (32 MiB text + 16 MiB binary)
        let encoder = try TrieEncoder(engine: engine, vocab: vocab16)
        let textSlice = Array(bytes.prefix(32 << 20))
        var encTextMs: [Double] = []
        var encodedText: [UInt32] = []
        for _ in 0..<5 {
            let t0 = CFAbsoluteTimeGetCurrent()
            encodedText = try encoder.encode(bytes: textSlice)
            encTextMs.append((CFAbsoluteTimeGetCurrent() - t0) * 1000)
        }
        encTextMs.sort()
        let textGBs = Double(textSlice.count) / (encTextMs[2] / 1000) / 1e9
        print(String(format: "PROFILE_ENCODE_TEXT_32M: med %.2f ms (%.2f GB/s) · tokens=%d",
                     encTextMs[2], textGBs, encodedText.count))

        var rngState: UInt64 = 0x123456789ABCDEF0
        var binBytes = [UInt8](repeating: 0, count: 16 << 20)
        for i in 0..<binBytes.count {
            rngState ^= rngState << 13; rngState ^= rngState >> 7; rngState ^= rngState << 17
            binBytes[i] = UInt8(truncatingIfNeeded: rngState)
        }
        var encBinMs: [Double] = []
        for _ in 0..<5 {
            let t0 = CFAbsoluteTimeGetCurrent()
            _ = try encoder.encode(bytes: binBytes)
            encBinMs.append((CFAbsoluteTimeGetCurrent() - t0) * 1000)
        }
        encBinMs.sort()
        let binGBs = Double(binBytes.count) / (encBinMs[2] / 1000) / 1e9
        print(String(format: "PROFILE_ENCODE_BIN_16M: med %.2f ms (%.2f GB/s)", encBinMs[2], binGBs))

        // 4. In-memory Decoding (normal 16K vocab vs 16K vocab with 1 unused 64 KiB entry)
        let decoderNormal = try TokenDecoder(engine: engine, vocab: vocab16)
        var decNormMs: [Double] = []
        for _ in 0..<5 {
            let t0 = CFAbsoluteTimeGetCurrent()
            let out = try decoderNormal.decode(ids: encodedText)
            decNormMs.append((CFAbsoluteTimeGetCurrent() - t0) * 1000)
            #expect(out.count == textSlice.count)
        }
        decNormMs.sort()
        let decNormGBs = Double(textSlice.count) / (decNormMs[2] / 1000) / 1e9
        print(String(format: "PROFILE_DECODE_NORMAL: med %.2f ms (%.2f GB/s) · ids=%d",
                     decNormMs[2], decNormGBs, encodedText.count))

        // Construct a vocab identical to vocab16 plus one unused 64 KiB entry.
        var giantBytes = vocab16.bytes
        var giantOffsets = vocab16.offsets
        giantBytes.append(contentsOf: [UInt8](repeating: 0x41, count: 65536))
        giantOffsets.append(UInt32(giantBytes.count))
        let vocabGiant = Vocab(bytes: giantBytes, offsets: giantOffsets, maxEntryLength: 65536)

        let decoderGiant = try TokenDecoder(engine: engine, vocab: vocabGiant)
        var decGiantMs: [Double] = []
        for _ in 0..<3 {
            let t0 = CFAbsoluteTimeGetCurrent()
            let out = try decoderGiant.decode(ids: encodedText)
            decGiantMs.append((CFAbsoluteTimeGetCurrent() - t0) * 1000)
            #expect(out.count == textSlice.count)
        }
        decGiantMs.sort()
        let decGiantGBs = Double(textSlice.count) / (decGiantMs[1] / 1000) / 1e9
        print(String(format: "PROFILE_DECODE_GIANT_ENTRY: med %.2f ms (%.2f GB/s) · slowdown=%.1fx",
                     decGiantMs[1], decGiantGBs, decGiantMs[1] / decNormMs[2]))
    }
}
