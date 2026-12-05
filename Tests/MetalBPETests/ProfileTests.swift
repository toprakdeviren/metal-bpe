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
