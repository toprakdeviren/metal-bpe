import Testing
import Foundation
import Metal
@testable import MetalBPE

// Parameter sweep for Wavefront (`waveStartMerge`, `waveK`) and greedy encoder (`chunkSize`),
// plus full 1 GB enwik9 finalist A/B (`FinalistABTests`).
//
//     METALBPE_SWEEP=1 METALBPE_PROFILE_INPUT=/path/to/enwik9 swift test -c release --filter ParamSweepTests
//     METALBPE_FINAL_AB=1 METALBPE_PROFILE_INPUT=/path/to/enwik9 swift test -c release --filter FinalistABTests
//
// Observed 1 GB enwik9 finalist A/B (3 alternating rounds, M4 8-core GPU):
//   16K: 4096/K64 gpu 397.2 ms (wall 426.4 ms) vs 1024/K48 gpu 404.6 ms (wall 447.7 ms) vs 1024/K16 gpu 368.0 ms (wall 421.5 ms)
//   32K: 4096/K64 gpu 457.4 ms (wall 516.7 ms) vs 1024/K48 gpu 459.7 ms (wall 505.2 ms)
//   64K: 4096/K64 gpu 562.1 ms (wall 605.7 ms) vs 1024/K48 gpu 567.0 ms (wall 615.4 ms)
// Decision: keep production defaults (waveStartMerge=4096, waveK=64, chunkSize=512).
@Suite("ParamSweep", .enabled(if: ProcessInfo.processInfo.environment["METALBPE_SWEEP"] == "1"))
struct ParamSweepTests {
    @Test func sweepWavefrontAndChunkSize() throws {
        let env = ProcessInfo.processInfo.environment
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent()
        let corpusURL = URL(fileURLWithPath: env["METALBPE_PROFILE_INPUT"] ?? "data/enwik9", relativeTo: root)
        let sliceMB = Int(env["METALBPE_PROFILE_MB"] ?? "256") ?? 256
        let engine = try Engine.shared()

        let fh = try FileHandle(forReadingFrom: corpusURL)
        defer { try? fh.close() }
        let bytes = [UInt8](try fh.read(upToCount: sliceMB << 20) ?? Data())
        print("SWEEP_INPUT: \(bytes.count >> 20) MiB")

        let baseWords = try WordCounter.wordLayoutGPU(in: bytes, engine: engine)
        let tableSize = TrainingPipeline.pickTableSize(dedupedLength: baseWords.dedupedLength)
        let listEntries = TrainingBuffers.initialListEntries(uniqueWords: baseWords.uniqueWords)
        let logRecords = TrainingBuffers.initialLogRecords(uniqueWords: baseWords.uniqueWords)

        func cloneWords() throws -> GPUWordLayout {
            let syms = try engine.makeBuffer(length: baseWords.wordSyms.length)
            syms.contents().copyMemory(from: baseWords.wordSyms.contents(), byteCount: baseWords.wordSyms.length)
            let meta = try engine.makeBuffer(length: baseWords.wordMeta.length)
            meta.contents().copyMemory(from: baseWords.wordMeta.contents(), byteCount: baseWords.wordMeta.length)
            return GPUWordLayout(
                wordSyms: syms,
                wordMeta: meta,
                uniqueWords: baseWords.uniqueWords,
                totalWords: baseWords.totalWords,
                dedupedLength: baseWords.dedupedLength,
                longPartition: baseWords.longPartition
            )
        }

        func benchTrain(vocabTarget: Int, waveStart: Int, waveK: Int, runs: Int = 3) throws -> (gpuMed: Double, gpuMin: Double, gpuMax: Double, wallMed: Double, waves: Int, vocab: Vocab) {
            var gpuMs: [Double] = []
            var wallMs: [Double] = []
            var waves = 0
            var outVocab: Vocab!
            for _ in 0..<runs {
                let words = try cloneWords()
                let cfg = TrainingConfiguration(
                    targetVocabSize: vocabTarget,
                    listEntries: listEntries,
                    logRecords: logRecords,
                    tableSizeOverride: tableSize,
                    waveK: waveK,
                    waveStartMerge: waveStart
                )
                let t0 = CFAbsoluteTimeGetCurrent()
                let res = try Trainer.train(
                    gpuWords: words,
                    rebuildWords: { try cloneWords() },
                    configuration: cfg,
                    engine: engine
                )
                wallMs.append((CFAbsoluteTimeGetCurrent() - t0) * 1000)
                gpuMs.append(res.gpuSeconds * 1000)
                waves = res.wavesExecuted
                outVocab = res.vocab
            }
            gpuMs.sort()
            wallMs.sort()
            return (gpuMs[runs / 2], gpuMs[0], gpuMs[runs - 1], wallMs[runs / 2], waves, outVocab)
        }

        // Stage 1: waveStartMerge sweep with waveK = 64 (16K and 64K)
        print("=== STAGE 1: waveStartMerge (waveK=64) ===")
        var vocab16: Vocab!
        var vocab64: Vocab!
        var bestStart16 = 4096, bestStart64 = 4096
        var bestGpu16 = Double.infinity, bestGpu64 = Double.infinity
        var refFP16 = "", refFP64 = ""

        for vocabTarget in [16384, 65536] {
            for start in [512, 1024, 2048, 4096] {
                let r = try benchTrain(vocabTarget: vocabTarget, waveStart: start, waveK: 64)
                if vocabTarget == 16384 {
                    if refFP16.isEmpty { refFP16 = r.vocab.fingerprint; vocab16 = r.vocab }
                    #expect(r.vocab.fingerprint == refFP16)
                    if r.gpuMed < bestGpu16 { bestGpu16 = r.gpuMed; bestStart16 = start }
                } else {
                    if refFP64.isEmpty { refFP64 = r.vocab.fingerprint; vocab64 = r.vocab }
                    #expect(r.vocab.fingerprint == refFP64)
                    if r.gpuMed < bestGpu64 { bestGpu64 = r.gpuMed; bestStart64 = start }
                }
                let remMerges = (vocabTarget - 256) - start
                let avgB = Double(remMerges) / Double(max(1, r.waves))
                print(String(format: "SWEEP_START vocab=%dK start=%4d K=64 | gpu_med %6.1f ms [%6.1f..%6.1f] | wall_med %6.1f ms | waves=%4d (%.1f/w) | fp=%@",
                             vocabTarget / 1024, start, r.gpuMed, r.gpuMin, r.gpuMax, r.wallMed, r.waves, avgB, r.vocab.fingerprint))
            }
        }

        // Stage 2: waveK sweep at best start (and 4096 if different)
        print("=== STAGE 2: waveK ===")
        let starts64 = Array(Set([bestStart64, 4096])).sorted()
        for start in starts64 {
            for k in [16, 32, 48, 64] {
                let r = try benchTrain(vocabTarget: 65536, waveStart: start, waveK: k)
                #expect(r.vocab.fingerprint == refFP64)
                let remMerges = (65536 - 256) - start
                let avgB = Double(remMerges) / Double(max(1, r.waves))
                print(String(format: "SWEEP_K     vocab=64K start=%4d K=%2d | gpu_med %6.1f ms [%6.1f..%6.1f] | wall_med %6.1f ms | waves=%4d (%.1f/w) | fp=%@",
                             start, k, r.gpuMed, r.gpuMin, r.gpuMax, r.wallMed, r.waves, avgB, r.vocab.fingerprint))
            }
        }

        let starts16 = Array(Set([bestStart16, 4096])).sorted()
        for start in starts16 {
            for k in [16, 32, 48, 64] {
                let r = try benchTrain(vocabTarget: 16384, waveStart: start, waveK: k)
                #expect(r.vocab.fingerprint == refFP16)
                let remMerges = (16384 - 256) - start
                let avgB = Double(remMerges) / Double(max(1, r.waves))
                print(String(format: "SWEEP_K     vocab=16K start=%4d K=%2d | gpu_med %6.1f ms [%6.1f..%6.1f] | wall_med %6.1f ms | waves=%4d (%.1f/w) | fp=%@",
                             start, k, r.gpuMed, r.gpuMin, r.gpuMax, r.wallMed, r.waves, avgB, r.vocab.fingerprint))
            }
        }

        // Stage 3: Encoder chunkSize sweep (32 MiB text, 16K & 64K vocabs)
        print("=== STAGE 3: encoder chunkSize (32 MiB text) ===")
        let textSlice = Array(bytes.prefix(32 << 20))
        for (label, vocab) in [("16K", vocab16!), ("64K", vocab64!)] {
            let encoder = try TrieEncoder(engine: engine, vocab: vocab)
            var refTokens: [UInt32]?
            for chunkSize in [128, 256, 512, 1024] {
                var times: [Double] = []
                for _ in 0..<5 {
                    let t0 = CFAbsoluteTimeGetCurrent()
                    let toks = try encoder.encode(bytes: textSlice, chunkSize: chunkSize)
                    times.append((CFAbsoluteTimeGetCurrent() - t0) * 1000)
                    if let ref = refTokens {
                        #expect(toks == ref, "token mismatch at chunkSize=\(chunkSize)")
                    } else {
                        refTokens = toks
                    }
                }
                times.sort()
                let gbs = Double(textSlice.count) / (times[2] / 1000) / 1e9
                print(String(format: "SWEEP_CHUNK vocab=%@ chunk=%4d | med %5.2f ms [%5.2f..%5.2f] | %.2f GB/s | tokens=%d",
                             label, chunkSize, times[2], times[0], times[4], gbs, refTokens!.count))
            }
        }
    }
}

// Controlled alternating A/B on full 1 GB enwik9 for finalist Wavefront configs (16K, 32K, 64K).
//
//     METALBPE_FINAL_AB=1 METALBPE_PROFILE_INPUT=/path/to/enwik9 swift test -c release --filter FinalistABTests
@Suite("FinalistAB", .enabled(if: ProcessInfo.processInfo.environment["METALBPE_FINAL_AB"] == "1"))
struct FinalistABTests {
    @Test func finalistAB1GB() throws {
        let env = ProcessInfo.processInfo.environment
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent()
        let corpusURL = URL(fileURLWithPath: env["METALBPE_PROFILE_INPUT"] ?? "data/enwik9", relativeTo: root)
        let engine = try Engine.shared()

        let baseWords = try WordCounter.wordLayoutGPU(contentsOf: corpusURL, limit: nil, engine: engine)
        let tableSize = TrainingPipeline.pickTableSize(dedupedLength: baseWords.dedupedLength)
        let listEntries = TrainingBuffers.initialListEntries(uniqueWords: baseWords.uniqueWords)
        let logRecords = TrainingBuffers.initialLogRecords(uniqueWords: baseWords.uniqueWords)
        print("FINAL_AB_1GB: unique=\(baseWords.uniqueWords) deduped=\(baseWords.dedupedLength) table=\(tableSize)")

        func cloneWords() throws -> GPUWordLayout {
            let syms = try engine.makeBuffer(length: baseWords.wordSyms.length)
            syms.contents().copyMemory(from: baseWords.wordSyms.contents(), byteCount: baseWords.wordSyms.length)
            let meta = try engine.makeBuffer(length: baseWords.wordMeta.length)
            meta.contents().copyMemory(from: baseWords.wordMeta.contents(), byteCount: baseWords.wordMeta.length)
            return GPUWordLayout(
                wordSyms: syms,
                wordMeta: meta,
                uniqueWords: baseWords.uniqueWords,
                totalWords: baseWords.totalWords,
                dedupedLength: baseWords.dedupedLength,
                longPartition: baseWords.longPartition
            )
        }

        struct Candidate { let label: String; let start: Int; let k: Int }

        let suites: [(name: String, vocabTarget: Int, expectedFP: String, candidates: [Candidate])] = [
            ("16K", 16384, "5f7095e6", [
                Candidate(label: "4096/K64", start: 4096, k: 64),
                Candidate(label: "1024/K48", start: 1024, k: 48),
                Candidate(label: "1024/K16", start: 1024, k: 16),
            ]),
            ("32K", 32768, "77b02179", [
                Candidate(label: "4096/K64", start: 4096, k: 64),
                Candidate(label: "1024/K48", start: 1024, k: 48),
            ]),
            ("64K", 65536, "edbc7597", [
                Candidate(label: "4096/K64", start: 4096, k: 64),
                Candidate(label: "1024/K48", start: 1024, k: 48),
            ]),
        ]

        let rounds = 3
        for s in suites {
            var gpuSamples = Array(repeating: [Double](), count: s.candidates.count)
            var wallSamples = Array(repeating: [Double](), count: s.candidates.count)
            var waveCounts = Array(repeating: 0, count: s.candidates.count)

            for _ in 0..<rounds {
                for (ci, c) in s.candidates.enumerated() {
                    let words = try cloneWords()
                    let cfg = TrainingConfiguration(
                        targetVocabSize: s.vocabTarget,
                        listEntries: listEntries,
                        logRecords: logRecords,
                        tableSizeOverride: tableSize,
                        waveK: c.k,
                        waveStartMerge: c.start
                    )
                    let t0 = CFAbsoluteTimeGetCurrent()
                    let res = try Trainer.train(
                        gpuWords: words,
                        rebuildWords: { try cloneWords() },
                        configuration: cfg,
                        engine: engine
                    )
                    let wall = (CFAbsoluteTimeGetCurrent() - t0) * 1000
                    #expect(res.vocab.fingerprint == s.expectedFP)
                    gpuSamples[ci].append(res.gpuSeconds * 1000)
                    wallSamples[ci].append(wall)
                    waveCounts[ci] = res.wavesExecuted
                }
            }

            print("=== 1GB enwik9 \(s.name) (3 alternating rounds) ===")
            for (ci, c) in s.candidates.enumerated() {
                let g = gpuSamples[ci].sorted()
                let w = wallSamples[ci].sorted()
                print(String(format: "FINAL_AB %@ %-8@ | gpu_med %6.1f ms [%6.1f..%6.1f] | wall_med %6.1f ms [%6.1f..%6.1f] | waves=%4d | fp=%@",
                             s.name, c.label, g[1], g[0], g[2], w[1], w[0], w[2], waveCounts[ci], s.expectedFP))
            }
        }
    }
}
