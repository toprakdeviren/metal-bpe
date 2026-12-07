import Testing
import Foundation
import Metal
@testable import MetalBPE


private struct SequentialWaveOracle {
    struct StepRecord: Equatable {
        let pair: UInt32
        let count: UInt32
        let tokenID: UInt32
    }

    var words: [[UInt16]]
    let weights: [UInt32]
    var nextTokenID: UInt32 = 256

    init(gpuWords: GPUWordLayout) {
        let uCount = gpuWords.uniqueWords
        let symsPtr = gpuWords.wordSyms.contents().bindMemory(to: UInt16.self, capacity: gpuWords.dedupedLength)
        let metaPtr = gpuWords.wordMeta.contents().bindMemory(to: UInt32.self, capacity: uCount * 4)
        var wArr: [[UInt16]] = []
        var wtArr: [UInt32] = []
        wArr.reserveCapacity(uCount)
        wtArr.reserveCapacity(uCount)
        for w in 0..<uCount {
            let off = Int(metaPtr[w * 4 + 0])
            let len = Int(metaPtr[w * 4 + 1])
            let wt  = metaPtr[w * 4 + 2]
            wArr.append(Array(UnsafeBufferPointer(start: symsPtr.advanced(by: off), count: len)))
            wtArr.append(wt)
        }
        self.words = wArr
        self.weights = wtArr
    }

    func livePairCounts() -> [UInt32: UInt32] {
        var counts: [UInt32: UInt32] = [:]
        for w in 0..<words.count {
            let s = words[w]
            if s.count < 2 { continue }
            let wt = weights[w]
            for i in 0..<(s.count - 1) {
                let p = (UInt32(s[i]) << 16) | UInt32(s[i + 1])
                counts[p, default: 0] &+= wt
            }
        }
        return counts
    }

    func exactTopK(_ k: Int) -> [(pair: UInt32, count: UInt32)] {
        let counts = livePairCounts()
        var valid = counts.compactMap { (p, c) -> (UInt32, UInt32)? in
            c >= 2 ? (p, c) : nil
        }
        valid.sort { a, b in
            a.1 > b.1 || (a.1 == b.1 && a.0 < b.0)
        }
        return Array(valid.prefix(k))
    }

    mutating func stepOnce() -> StepRecord? {
        guard nextTokenID <= 0xFFFF else { return nil }
        guard let best = exactTopK(1).first else { return nil }
        let a = UInt16(best.pair >> 16)
        let b = UInt16(best.pair & 0xFFFF)
        let z = UInt16(nextTokenID)
        let rec = StepRecord(pair: best.pair, count: best.count, tokenID: nextTokenID)
        nextTokenID += 1

        for w in 0..<words.count {
            let s = words[w]
            if s.count < 2 { continue }
            var hasHit = false
            for idx in 0..<(s.count - 1) where s[idx] == a && s[idx + 1] == b {
                hasHit = true
                break
            }
            if !hasHit { continue }
            var out: [UInt16] = []
            out.reserveCapacity(s.count)
            var i = 0
            while i < s.count {
                if i + 1 < s.count && s[i] == a && s[i + 1] == b {
                    out.append(z)
                    i += 2
                } else {
                    out.append(s[i])
                    i += 1
                }
            }
            words[w] = out
        }
        return rec
    }
}


private enum WaveTestUtil {
    static let overlapAndStampCorpus: [UInt8] = {
        var chunks: [String] = []
        let runs = [
            ("aaa", 11), ("aaaa", 9), ("aaaaa", 13), ("aaaaaa", 8),
            ("aaaaaaa", 7), ("aaaaaaaa", 6), ("baaaaab", 5), ("caaaaaac", 5),
            ("abab", 10), ("ababab", 8), ("abababab", 6), ("aba", 9),
            ("xyz", 7), ("pqrs", 7), ("mnop", 7),
            ("abcdefghijabcdefghijabcdefghijaaaaaabbbbbb", 6),
            ("klmnopqrstklmnopqrstaaaaaaccccccdddddd", 5),
        ]
        for round in 0..<6 {
            for (w, baseCnt) in runs {
                chunks.append(String(repeating: w + " ", count: baseCnt + (round % 3)))
            }
            chunks.append("\n")
        }
        return [UInt8](chunks.joined().utf8)
    }()

    static func readLiveWords(_ words: GPUWordLayout) -> [[UInt16]] {
        let uCount = words.uniqueWords
        let symsPtr = words.wordSyms.contents().bindMemory(to: UInt16.self, capacity: words.dedupedLength)
        let metaPtr = words.wordMeta.contents().bindMemory(to: UInt32.self, capacity: uCount * 4)
        var out: [[UInt16]] = []
        out.reserveCapacity(uCount)
        for w in 0..<uCount {
            let off = Int(metaPtr[w * 4 + 0])
            let len = Int(metaPtr[w * 4 + 1])
            out.append(Array(UnsafeBufferPointer(start: symsPtr.advanced(by: off), count: len)))
        }
        return out
    }

    static func readLivePairCounts(_ run: TrainingRun) -> [UInt32: UInt32] {
        let n = run.buffers.tableSize
        let idsPtr = run.buffers.pairIds.contents().bindMemory(to: UInt32.self, capacity: n)
        let cntPtr = run.buffers.pairCounts.contents().bindMemory(to: UInt32.self, capacity: n)
        var dict: [UInt32: UInt32] = [:]
        for s in 0..<n {
            let id = idsPtr[s]
            if id != TrieCompiler.invalidToken {
                let c = cntPtr[s]
                if c > 0 {
                    #expect(dict[id] == nil, "duplicate key \(id) in GPU open-addressing table")
                    dict[id] = c
                }
            }
        }
        return dict
    }
}


@Suite("Wavefront BPE")
struct WavefrontTests {
    @Test("Shader manifest validates and concatenates all 19 Shaders/**/*.metal files in exact translation-unit order")
    func shaderManifestConcatenationMatchesSingleTranslationUnit() throws {
        #expect(Engine.shaderManifest == [
            "Core/Common",
            "Codec/Encoding",
            "Codec/Decoding",
            "Training/PairTable",
            "Training/PairLists",
            "Training/TableBuild",
            "Training/MergeZero",
            "Training/SequentialMerge",
            "Training/Wavefront/WavefrontTypes",
            "Training/Wavefront/WavefrontTopK",
            "Training/Wavefront/WavefrontInspect",
            "Training/Wavefront/WavefrontCertify",
            "Training/Wavefront/WavefrontApply",
            "WordCounting/WordCounter",
            "Training/LongWord/LongWordBuild",
            "Training/LongWord/LongWordCommon",
            "Training/LongWord/LongWordSequential",
            "Training/LongWord/LongWordWavefrontInspect",
            "Training/LongWord/LongWordWavefrontApply"
        ])
        let combined = try Engine.combinedShaderSource()

        let orderedAnchors = [
            "constant uint WORKGROUP_SIZE",
            "kernel void trie_tokenizer_chunked(",
            "kernel void decode_block_sums(",
            "inline uint table_insert_or_add(",
            "inline void list_record(",
            "kernel void bpe_clear_table(",
            "kernel void bpe_m0_clear(",
            "kernel void bpe_refresh_max(",
            "struct WaveState {",
            "kernel void bpe_wave_topk_blocks(",
            "kernel void bpe_wave_inspect(",
            "kernel void bpe_wave_reduce_sketch(",
            "kernel void bpe_wave_apply(",
            "kernel void wc_insert(",
            "kernel void bpe_long_init(",
            "inline void bpe_push_long_accepted(",
            "kernel void bpe_long_apply_words(",
            "kernel void bpe_long_wave_inspect(",
            "kernel void bpe_long_wave_apply("
        ]
        var prevBound = combined.startIndex
        for anchor in orderedAnchors {
            guard let range = combined.range(of: anchor) else {
                Issue.record("Missing shader section anchor: \(anchor)")
                return
            }
            #expect(range.lowerBound >= prevBound)
            prevBound = range.upperBound
        }

        // Verify strict manifest validation rules on a temporary directory:
        // duplicate entry, missing file, stray file, and same-named files in distinct folders.
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("metalbpe-manifest-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmp.appendingPathComponent("A"), withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: tmp.appendingPathComponent("B"), withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        try "// A\n".write(to: tmp.appendingPathComponent("A/Same.metal"), atomically: true, encoding: .utf8)
        try "// B\n".write(to: tmp.appendingPathComponent("B/Same.metal"), atomically: true, encoding: .utf8)

        let disambiguated = try Engine.combinedShaderSource(in: tmp, manifest: ["B/Same", "A/Same"])
        #expect(disambiguated == "// B\n\n// A\n")

        #expect(throws: MetalBPEError.self) {
            _ = try Engine.combinedShaderSource(in: tmp, manifest: ["A/Same", "A/Same"])
        }
        #expect(throws: MetalBPEError.self) {
            _ = try Engine.combinedShaderSource(in: tmp, manifest: ["A/Same", "B/Same", "C/Missing"])
        }
        #expect(throws: MetalBPEError.self) {
            _ = try Engine.combinedShaderSource(in: tmp, manifest: ["A/Same"])
        }

        _ = try Engine.shared()
        _ = try Engine(use64BitAtomics: false)
    }

    @Test("Cuckoo transition table sets noEvictedBit iff no secondary-slot key hashes to that primary slot")
    func cuckooNoEvictedBitInvariant() throws {
        let tk = try Tokenizer.train(bytes: [UInt8](sampleText.utf8), entryCount: 600)
        let table = try TrieCompiler.transitionTable(vocab: tk.vocab)
        let slotCount = table.slots.count / 2
        var evictedPrimaries = Set<Int>()

        for s in 0..<slotCount {
            let w0 = table.slots[s * 2]
            let rawKey = w0 & TrieCompiler.TransitionTable.rawKeyMask
            if rawKey == TrieCompiler.TransitionTable.rawKeyMask {
                #expect(w0 == TrieCompiler.invalidToken)
                continue
            }
            let primary = Int(TrieCompiler.TransitionTable.hash1(rawKey) >> table.shift)
            if primary != s {
                let secondary = Int(TrieCompiler.TransitionTable.hash2(rawKey) >> table.shift)
                #expect(s == secondary)
                evictedPrimaries.insert(primary)
            }
        }

        for s in 0..<slotCount {
            let w0 = table.slots[s * 2]
            let hasNoEvicted = (w0 & TrieCompiler.TransitionTable.noEvictedBit) != 0
            #expect(hasNoEvicted == !evictedPrimaries.contains(s))
        }
    }

    @Test("Wave inspect state machine matches exact overlapping adjacent counts on runs and overlaps")
    func inspectNeighborStateMachineMatchesExactOverlap() {
        let symA: UInt16 = 97
        let symX: UInt16 = 120
        let symY: UInt16 = 121
        let phZ: UInt16 = 256

        var testWords: [[UInt16]] = []
        for n in 2...12 {
            testWords.append([UInt16](repeating: symA, count: n))
            testWords.append([symX] + [UInt16](repeating: symA, count: n))
            testWords.append([UInt16](repeating: symA, count: n) + [symY])
            testWords.append([symX] + [UInt16](repeating: symA, count: n) + [symY])
            testWords.append([UInt16](repeating: symA, count: n) + [symX] + [UInt16](repeating: symA, count: n))
        }

        for word in testWords {
            var rewritten: [UInt16] = []
            var idx = 0
            while idx < word.count {
                if idx + 1 < word.count && word[idx] == symA && word[idx + 1] == symA {
                    rewritten.append(phZ)
                    idx += 2
                } else {
                    rewritten.append(word[idx])
                    idx += 1
                }
            }

            var expectedCounts: [UInt32: UInt32] = [:]
            var expectedUniqueNewPairs = Set<UInt32>()
            for i in 0..<(rewritten.count - 1) {
                let u = rewritten[i], v = rewritten[i + 1]
                if u == phZ || v == phZ {
                    let p = (UInt32(u) << 16) | UInt32(v)
                    expectedCounts[p, default: 0] += 1
                    expectedUniqueNewPairs.insert(p)
                }
            }

            var simCounts: [UInt32: UInt32] = [:]
            var seen: [UInt32] = []
            var records = 0
            let firstHit = (0..<(word.count - 1)).first { word[$0] == symA && word[$0 + 1] == symA }!
            var readPos = firstHit
            var lastOut: UInt16 = firstHit > 0 ? word[firstHit - 1] : 0

            while readPos < word.count {
                let cur = word[readPos]
                let isMerge = (cur == symA) && (readPos + 1 < word.count) && (word[readPos + 1] == symA)
                if isMerge {
                    if readPos > 0 {
                        let np = (UInt32(lastOut) << 16) | UInt32(phZ)
                        if !seen.contains(np) && seen.count < 16 { seen.append(np); records += 1 }
                        simCounts[np, default: 0] += 1
                    }
                    if readPos + 2 < word.count {
                        let nx = word[readPos + 2]
                        let nextIsMerge = (nx == symA) && (readPos + 3 < word.count) && (word[readPos + 3] == symA)
                        if !nextIsMerge {
                            let np = (UInt32(phZ) << 16) | UInt32(nx)
                            if !seen.contains(np) && seen.count < 16 { seen.append(np); records += 1 }
                            simCounts[np, default: 0] += 1
                        }
                    }
                    lastOut = phZ
                    readPos += 2
                } else {
                    lastOut = cur
                    readPos += 1
                }
            }

            #expect(simCounts == expectedCounts)
            #expect(records == expectedUniqueNewPairs.count)
        }
    }

    @Test("GPU parallel Top-K matches CPU oracle across K=8..64 and 512-in-1 ascending split-fold collisions")
    func exactTopKMatchesOracleAndSplitFold() throws {
        let eng = try Engine.shared()
        let corpora: [[UInt8]] = [
            WaveTestUtil.overlapAndStampCorpus,
            [UInt8](ReferenceBPETests.adversarial.utf8),
            [UInt8](ReferenceBPETests.threeLetters.utf8),
        ]

        for kVal in [8, 16, 32, 48, 64] {
            for bytes in corpora {
                let words = try WordCounter.wordLayoutGPU(in: bytes, engine: eng)
                var oracle = SequentialWaveOracle(gpuWords: words)
                let tableSize = TrainingPipeline.pickTableSize(dedupedLength: words.dedupedLength)
                let run = try TrainingRun(
                    engine: eng,
                    gpuWords: words,
                    tableSize: tableSize,
                    listEntries: TrainingBuffers.initialListEntries(uniqueWords: words.uniqueWords),
                    logRecords: TrainingBuffers.initialLogRecords(uniqueWords: words.uniqueWords),
                    maxBatchSize: 256,
                    maxMerges: 256,
                    waveK: kVal
                )

                for step in 0..<12 {
                    let wb = try run.submitWaves(count: 1, batchSlot: 0, needsInitialRebuild: step == 0, dryRun: true)
                    try run.waitWave(wb)
                    #expect(run.errorFlag == 0 || run.errorFlag == 1)

                    let expectedTop = oracle.exactTopK(kVal)
                    let gpuCands = run.readWaveCandidates()
                    #expect(gpuCands.count == expectedTop.count)
                    for idx in 0..<min(gpuCands.count, expectedTop.count) {
                        #expect(gpuCands[idx].pair == expectedTop[idx].pair && gpuCands[idx].count == expectedTop[idx].count)
                    }
                    if expectedTop.isEmpty { break }

                    let sb = try run.submit(merges: 1, first: step)
                    try run.wait(sb)
                    _ = oracle.stepOnce()
                }
            }
        }

        /* Synthetic 512-in-1 ascending Block 13 (`cur_n + added > 256` split-fold) + `ulong4` + `pool_n > 256`. */
        for testK in [16, 32, 48, 64] {
            let dummyWords = try WordCounter.wordLayoutGPU(in: [UInt8]("aa aa bb bb".utf8), engine: eng)
            let spb = 512
            let tableSize = TrainingPipeline.blockCount * spb
            let run = try TrainingRun(
                engine: eng,
                gpuWords: dummyWords,
                tableSize: tableSize,
                listEntries: 4096,
                logRecords: 4096,
                maxBatchSize: 128,
                maxMerges: 128,
                waveK: testK
            )

            let idsPtr = run.buffers.pairIds.contents().bindMemory(to: UInt32.self, capacity: tableSize)
            let cntPtr = run.buffers.pairCounts.contents().bindMemory(to: UInt32.self, capacity: tableSize)
            let bMaxPtr = run.buffers.blockMax.contents().bindMemory(to: UInt64.self, capacity: TrainingPipeline.blockCount)
            let bSnapPtr = run.buffers.blockMaxSnap.contents().bindMemory(to: UInt64.self, capacity: TrainingPipeline.blockCount)

            memset(run.buffers.pairIds.contents(), 0xFF, tableSize * 4)
            memset(run.buffers.pairCounts.contents(), 0, tableSize * 4)
            memset(run.buffers.blockMax.contents(), 0, TrainingPipeline.blockCount * 8)
            memset(run.buffers.blockMaxSnap.contents(), 0, TrainingPipeline.blockCount * 8)
            memset(run.buffers.errorState.contents(), 0, TrainingPipeline.errorStateBytes)

            var injectedExpected: [(pair: UInt32, count: UInt32)] = []

            var best13: UInt64 = 0
            for s in 0..<512 {
                let slot = 13 * spb + s
                let pair = UInt32(1000 + s)
                let count = UInt32(40_000 + (s / 3) * 10)
                idsPtr[slot] = pair
                cntPtr[slot] = count
                injectedExpected.append((pair, count))
                let packed = (UInt64(count) << 32) | UInt64(0xFFFF_FFFF &- pair)
                if packed > best13 { best13 = packed }
            }
            bMaxPtr[13] = best13
            bSnapPtr[13] = best13

            for b in 0..<16 {
                let blk = 200 + b
                var bestB: UInt64 = 0
                for s in 0..<25 {
                    let slot = blk * spb + s
                    let pair = UInt32(5000 + b * 100 + s)
                    let count = UInt32(41_700 - b * 3 - s * 5)
                    idsPtr[slot] = pair
                    cntPtr[slot] = count
                    injectedExpected.append((pair, count))
                    let packed = (UInt64(count) << 32) | UInt64(0xFFFF_FFFF &- pair)
                    if packed > bestB { bestB = packed }
                }
                bMaxPtr[blk] = bestB
                bSnapPtr[blk] = bestB
            }

            let indPtr = run.buffers.indirectDispatch.contents().bindMemory(to: UInt32.self, capacity: 12)
            indPtr[3] = 1; indPtr[4] = 1; indPtr[5] = 1
            let testW = try run.submitWaves(count: 1, batchSlot: 0, needsInitialRebuild: false, dryRun: true)
            try run.waitWave(testW)
            #expect(run.errorFlag == 0)

            injectedExpected.sort { $0.count > $1.count || ($0.count == $1.count && $0.pair < $1.pair) }
            let topRef = Array(injectedExpected.prefix(testK))
            let gotCands = run.readWaveCandidates()
            #expect(gotCands.count == testK)
            for i in 0..<testK {
                #expect(gotCands[i].pair == topRef[i].pair && gotCands[i].count == topRef[i].count)
            }
        }
    }

    @Test("Certified dry-run prefixes and parallel wave apply match sequential oracle on every intermediate state")
    func certifiedPrefixesAndParallelApplyMatchOracle() throws {
        let corpora: [(String, [UInt8], Int)] = [
            ("overlapAndStamp", WaveTestUtil.overlapAndStampCorpus, 140),
            ("adversarial", [UInt8](ReferenceBPETests.adversarial.utf8), 120),
            ("threeLetters", [UInt8](ReferenceBPETests.threeLetters.utf8), 220),
        ]

        /* Dry-run prefix certification oracle check (`K = 64`). */
        let sharedEng = try Engine.shared()
        for (_, bytes, stepsToTest) in corpora.prefix(2) {
            let words = try WordCounter.wordLayoutGPU(in: bytes, engine: sharedEng)
            var baseOracle = SequentialWaveOracle(gpuWords: words)
            let tableSize = TrainingPipeline.pickTableSize(dedupedLength: words.dedupedLength)
            let run = try TrainingRun(
                engine: sharedEng,
                gpuWords: words,
                tableSize: tableSize,
                listEntries: TrainingBuffers.initialListEntries(uniqueWords: words.uniqueWords),
                logRecords: TrainingBuffers.initialLogRecords(uniqueWords: words.uniqueWords),
                maxBatchSize: 512,
                maxMerges: 512,
                waveK: 64
            )

            for step in 0..<min(45, stepsToTest) {
                let wb = try run.submitWaves(count: 1, batchSlot: 0, needsInitialRebuild: step == 0, dryRun: true)
                try run.waitWave(wb)
                if run.errorFlag == 1 { break }
                #expect(run.errorFlag == 0)

                let ws = run.waveState
                let certB = Int(ws.certified_count)
                let cands = run.readWaveCandidates()
                #expect(certB >= 1 && certB <= cands.count)

                var lookahead = baseOracle
                for r in 0..<certB {
                    guard let refStep = lookahead.stepOnce() else {
                        Issue.record("Oracle ran out of pairs at r=\(r)/\(certB)")
                        break
                    }
                    let c = cands[r]
                    #expect(c.pair == refStep.pair && c.count == refStep.count && ws.base_token_id + UInt32(r) == refStep.tokenID)
                }

                let sb = try run.submit(merges: 1, first: step)
                try run.wait(sb)
                _ = baseOracle.stepOnce()
            }
        }

        /* Wave-by-wave parallel apply differential across 64-bit and Apple7 32-bit fallback. */
        for use64Bit in [true, false] {
            let eng = use64Bit ? sharedEng : try Engine(use64BitAtomics: false)
            for (name, bytes, maxMerges) in corpora {
                let words = try WordCounter.wordLayoutGPU(in: bytes, engine: eng)
                var oracle = SequentialWaveOracle(gpuWords: words)
                let run = try TrainingRun(
                    engine: eng,
                    gpuWords: words,
                    tableSize: TrainingPipeline.blockCount * 4,
                    listEntries: max(65_536, words.uniqueWords * 32),
                    logRecords: max(65_536, words.uniqueWords * 8),
                    maxBatchSize: maxMerges,
                    maxMerges: maxMerges,
                    waveK: 64
                )

                var prevDone = 0
                var waveIdx = 0
                while prevDone < maxMerges {
                    let wb = try run.submitWaves(count: 1, batchSlot: waveIdx & 7, needsInitialRebuild: waveIdx == 0, dryRun: false)
                    try run.waitWave(wb)
                    let err = run.errorFlag
                    if err == 1 { break }
                    #expect(err == 0, "\(name) wave=\(waveIdx) use64=\(use64Bit) err=\(err)")

                    let nowDone = run.mergesDone
                    #expect(nowDone > prevDone && nowDone - prevDone <= 64)

                    for m in run.readMerges(from: prevDone, to: nowDone) {
                        guard let refStep = oracle.stepOnce() else {
                            Issue.record("Oracle stopped early on \(name) wave \(waveIdx)")
                            break
                        }
                        #expect(m.pair == refStep.pair && m.count == refStep.count && m.id == refStep.tokenID)
                    }

                    #expect(WaveTestUtil.readLiveWords(words) == oracle.words)
                    #expect(WaveTestUtil.readLivePairCounts(run) == oracle.livePairCounts())

                    prevDone = nowDone
                    waveIdx += 1
                }

                try run.verifyFinalWinnersZero()
                if run.errorFlag == 1 {
                    let remaining = oracle.stepOnce()
                    #expect(remaining == nil)
                }
            }
        }
    }

    @Test("Wavefront capacity retries and post-final-merge stale-winner fault injection enforce invariants")
    func capacityRetriesAndFinalWinnerFaultInjection() throws {
        let eng = try Engine.shared()
        let capCorpus = [UInt8]((sampleText + " " + ReferenceBPETests.threeLetters).utf8)
        let seqRef = try Trainer.train(
            bytes: capCorpus,
            targetVocabSize: 700,
            engine: eng,
            waveStartMerge: Int.max
        )

        let hybrid = try Trainer.train(bytes: capCorpus, targetVocabSize: 700, engine: eng, waveStartMerge: 64)
        #expect(hybrid.vocab == seqRef.vocab && hybrid.merges == seqRef.merges && hybrid.wavesExecuted > 0)

        let midTrunc = try Trainer.train(bytes: capCorpus, targetVocabSize: 700, engine: eng, logRecords: 96, waveStartMerge: 0)
        #expect(midTrunc.vocab == seqRef.vocab && midTrunc.merges == seqRef.merges)

        let sqArena = try Trainer.train(bytes: capCorpus, targetVocabSize: 700, engine: eng, listEntries: 8, waveStartMerge: 0)
        #expect(sqArena.vocab == seqRef.vocab && sqArena.merges == seqRef.merges)

        let sqLog = try Trainer.train(bytes: capCorpus, targetVocabSize: 700, engine: eng, logRecords: 2, waveStartMerge: 0)
        #expect(sqLog.vocab == seqRef.vocab && sqLog.merges == seqRef.merges)

        let sqTable = try Trainer.train(
            bytes: capCorpus,
            targetVocabSize: 700,
            engine: eng,
            tableSizeOverride: TrainingPipeline.blockCount,
            waveStartMerge: 0
        )
        #expect(sqTable.vocab == seqRef.vocab && sqTable.merges == seqRef.merges)

        /* Fault injection (A) & (B): final wave winner non-zero count on host check and trailing GPU wave. */
        let fWords = try WordCounter.wordLayoutGPU(in: capCorpus, engine: eng)
        let fRun = try TrainingRun(
            engine: eng,
            gpuWords: fWords,
            tableSize: TrainingPipeline.blockCount * 4,
            listEntries: 65_536,
            logRecords: 65_536,
            maxBatchSize: 64,
            maxMerges: 64,
            waveK: 64
        )
        let fw1 = try fRun.submitWaves(count: 1, batchSlot: 0, needsInitialRebuild: true, dryRun: false)
        try fRun.waitWave(fw1)
        #expect(fRun.errorFlag == 0 && fRun.mergesDone >= 1)
        try fRun.verifyFinalWinnersZero()

        let wsPtr = fRun.buffers.waveScratch.contents()
        let prevB = Int(wsPtr.load(as: WaveState.self).prev_certified_count)
        #expect(prevB >= 1)
        let prevSlots = wsPtr
            .advanced(by: TrainingBuffers.wsPrevSlotsOffset * 4)
            .bindMemory(to: UInt32.self, capacity: 64)
        let lastSlot = Int(prevSlots[prevB - 1])
        let cntPtr = fRun.buffers.pairCounts.contents().bindMemory(to: UInt32.self, capacity: fRun.buffers.tableSize)
        #expect(cntPtr[lastSlot] == 0)

        cntPtr[lastSlot] = 7
        #expect(throws: MetalBPEError.trainingKernelFailed(code: 3)) {
            try fRun.verifyFinalWinnersZero()
        }

        var zeroU32: UInt32 = 0
        fRun.buffers.errorState.contents().copyMemory(from: &zeroU32, byteCount: 4)
        var st = fRun.buffers.iterState.contents().load(as: IterState.self)
        st.max_merges = st.merges_done
        fRun.buffers.iterState.contents().copyMemory(from: &st, byteCount: MemoryLayout<IterState>.stride)
        let fw2 = try fRun.submitWaves(count: 1, batchSlot: 1, needsInitialRebuild: false, dryRun: false)
        try fRun.waitWave(fw2)
        #expect(fRun.errorFlag == 3)
        #expect(throws: MetalBPEError.trainingKernelFailed(code: 3)) {
            try fRun.verifyFinalWinnersZero()
        }

        /* Fault injection (C): sequential final merge (`state.winner_slot`) non-zero count. */
        let sWords = try WordCounter.wordLayoutGPU(in: capCorpus, engine: eng)
        let sRun = try TrainingRun(
            engine: eng,
            gpuWords: sWords,
            tableSize: TrainingPipeline.blockCount * 4,
            listEntries: 65_536,
            logRecords: 65_536,
            maxBatchSize: 4,
            maxMerges: 1
        )
        let sb1 = try sRun.submit(merges: 1, first: 0)
        try sRun.wait(sb1)
        #expect(sRun.errorFlag == 0 && sRun.mergesDone == 1)
        try sRun.verifyFinalWinnersZero()
        let sState = sRun.buffers.iterState.contents().load(as: IterState.self)
        let sCntPtr = sRun.buffers.pairCounts.contents().bindMemory(to: UInt32.self, capacity: sRun.buffers.tableSize)
        sCntPtr[Int(sState.winner_slot)] = 5
        #expect(throws: MetalBPEError.trainingKernelFailed(code: 3)) {
            try sRun.verifyFinalWinnersZero()
        }
    }
}
