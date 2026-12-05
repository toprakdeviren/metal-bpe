import Testing
import Foundation
import Metal
@testable import MetalBPE


/*
 * Exact CPU reference oracle over arbitrary 16-bit symbol sequences (`0 ... 65535`),
 * including `firstNewSymbol` boundary tests near `0xFFFF` where `pack_pair(65535, 65535)`
 * collides with `TrieCompiler.invalidToken` (`0xFFFFFFFF`).
 */
private struct FlatL2Oracle {
    struct Word {
        var syms: [UInt16]
        let weight: UInt32
    }

    struct Result {
        let merges: [TrainingRun.Merge]
        let liveWords: [[UInt16]]
        let vocabFingerprint: String?
    }

    static func run(
        words initialWords: [Word],
        maxMerges: Int,
        firstNewSymbol: UInt32 = 256
    ) -> Result {
        var words = initialWords
        var merges: [TrainingRun.Merge] = []
        merges.reserveCapacity(max(0, maxMerges))
        var nextID = firstNewSymbol
        var vocab: Vocab? = (firstNewSymbol == 256) ? Vocab() : nil

        while merges.count < maxMerges && nextID <= 0xFFFF {
            var counts: [UInt32: UInt32] = [:]
            for w in words where w.syms.count >= 2 {
                let wt = w.weight
                for i in 0..<(w.syms.count - 1) {
                    let pair = (UInt32(w.syms[i]) << 16) | UInt32(w.syms[i + 1])
                    if pair == TrieCompiler.invalidToken {
                        continue
                    }
                    counts[pair, default: 0] &+= wt
                }
            }

            var bestPair: UInt32 = TrieCompiler.invalidToken
            var bestCount: UInt32 = 1
            for (pair, cnt) in counts {
                if cnt > bestCount || (cnt == bestCount && pair < bestPair) {
                    bestCount = cnt
                    bestPair = pair
                }
            }

            if bestCount < 2 || bestPair == TrieCompiler.invalidToken {
                break
            }

            let left = UInt16(bestPair >> 16)
            let right = UInt16(bestPair & 0xFFFF)
            let newSym = UInt16(nextID)
            merges.append(TrainingRun.Merge(pair: bestPair, id: nextID, count: bestCount))
            if vocab != nil {
                let assignedId = vocab!.addMerge(symbolA: Int(left), symbolB: Int(right))
                precondition(assignedId == Int(nextID))
            }
            nextID += 1

            for wi in 0..<words.count {
                let s = words[wi].syms
                if s.count < 2 { continue }
                var hasHit = false
                for idx in 0..<(s.count - 1) where s[idx] == left && s[idx + 1] == right {
                    hasHit = true
                    break
                }
                if !hasHit { continue }

                var out: [UInt16] = []
                out.reserveCapacity(s.count)
                var i = 0
                while i < s.count {
                    if i + 1 < s.count && s[i] == left && s[i + 1] == right {
                        out.append(newSym)
                        i += 2
                    } else {
                        out.append(s[i])
                        i += 1
                    }
                }
                words[wi].syms = out
            }
        }

        if vocab != nil {
            vocab!.reserveSpecials()
        }

        return Result(
            merges: merges,
            liveWords: words.map(\.syms),
            vocabFingerprint: vocab?.fingerprint
        )
    }

    static func words(from layout: GPUWordLayout) -> [Word] {
        let uCount = layout.uniqueWords
        if uCount == 0 { return [] }
        let symsPtr = layout.wordSyms.contents().bindMemory(
            to: UInt16.self,
            capacity: max(1, layout.dedupedLength)
        )
        let metaPtr = layout.wordMeta.contents().bindMemory(
            to: UInt32.self,
            capacity: uCount * 4
        )
        var out: [Word] = []
        out.reserveCapacity(uCount)
        for w in 0..<uCount {
            let off = Int(metaPtr[w * 4 + 0])
            let len = Int(metaPtr[w * 4 + 1])
            let wt  = metaPtr[w * 4 + 2]
            let seq = Array(UnsafeBufferPointer(start: symsPtr.advanced(by: off), count: len))
            out.append(Word(syms: seq, weight: wt))
        }
        return out
    }
}


private enum HybridTestUtil {
    static func makeLayout(words: [FlatL2Oracle.Word], engine: Engine) throws -> GPUWordLayout {
        let unique = words.count
        let dedup = words.reduce(0) { $0 + $1.syms.count }
        let symBuf = try engine.makeBuffer(length: max(16, dedup * 2))
        let metaBuf = try engine.makeBuffer(length: max(16, unique * 16))
        let sPtr = symBuf.contents().bindMemory(to: UInt16.self, capacity: max(1, dedup))
        let mPtr = metaBuf.contents().bindMemory(to: UInt32.self, capacity: max(1, unique * 4))

        var off = 0
        var totalW = 0
        for (wi, w) in words.enumerated() {
            mPtr[wi * 4 + 0] = UInt32(off)
            mPtr[wi * 4 + 1] = UInt32(w.syms.count)
            mPtr[wi * 4 + 2] = w.weight
            mPtr[wi * 4 + 3] = 0
            for (k, s) in w.syms.enumerated() {
                sPtr[off + k] = s
            }
            off += w.syms.count
            totalW += Int(w.weight)
        }

        return GPUWordLayout(
            wordSyms: symBuf,
            wordMeta: metaBuf,
            uniqueWords: unique,
            totalWords: totalW,
            dedupedLength: dedup
        )
    }

    static func cloneLayout(_ src: GPUWordLayout, engine: Engine) throws -> GPUWordLayout {
        let sCopy = try engine.makeBuffer(length: max(16, src.wordSyms.length))
        let mCopy = try engine.makeBuffer(length: max(16, src.wordMeta.length))
        if src.wordSyms.length > 0 {
            sCopy.contents().copyMemory(from: src.wordSyms.contents(), byteCount: src.wordSyms.length)
        }
        if src.wordMeta.length > 0 {
            mCopy.contents().copyMemory(from: src.wordMeta.contents(), byteCount: src.wordMeta.length)
        }
        return GPUWordLayout(
            wordSyms: sCopy,
            wordMeta: mCopy,
            uniqueWords: src.uniqueWords,
            totalWords: src.totalWords,
            dedupedLength: src.dedupedLength
        )
    }

    static func pseudoNaturalLongWord(length: Int, seed: UInt64 = 0x9E37_79B9_7F4A_7C15) -> [UInt8] {
        let syllables: [[UInt8]] = [
            Array("tion".utf8), Array("ing".utf8), Array("pre".utf8), Array("con".utf8),
            Array("ter".utf8), Array("pro".utf8), Array("ment".utf8), Array("able".utf8),
            Array("al".utf8), Array("er".utf8), Array("an".utf8), Array("in".utf8),
            Array("de".utf8), Array("re".utf8), Array("un".utf8), Array("st".utf8),
        ]
        var state = seed
        var out: [UInt8] = []
        out.reserveCapacity(length)
        while out.count < length {
            state ^= state >> 12
            state ^= state << 25
            state ^= state >> 27
            let r = state &* 0x2545_F491_4F6C_DD1D
            let syl = syllables[Int(r & 15)]
            let take = min(syl.count, length - out.count)
            out.append(contentsOf: syl.prefix(take))
        }
        return out
    }

    /*
     * Hardware fault injector: copies every active pair list containing `0x80000000 | lpos`
     * entries `factor` times (interleaving forward and reversed slices across threadgroups)
     * directly inside `listArena` on unified memory.
     */
    static func injectDuplicateLongEntries(run: TrainingRun, factor: Int = 3) -> Int {
        let nSlots = run.buffers.tableSize
        let ids = run.buffers.pairIds.contents().bindMemory(to: UInt32.self, capacity: nSlots)
        let cnts = run.buffers.pairCounts.contents().bindMemory(to: UInt32.self, capacity: nSlots)
        let info = run.buffers.listInfo.contents().bindMemory(to: UInt32.self, capacity: nSlots * 2)
        let arenaCap = Int(run.buffers.listCap)
        let arena = run.buffers.listArena.contents().bindMemory(to: UInt32.self, capacity: arenaCap)
        let errPtr = run.buffers.errorState.contents()
        var listTop = Int(errPtr.load(fromByteOffset: TrainingPipeline.listTopOffset, as: UInt32.self))
        var duplicatedSlices = 0

        for s in 0..<nSlots {
            let pid = ids[s]
            let cnt = cnts[s]
            let end = Int(info[s * 2 + 0])
            let len = Int(info[s * 2 + 1])
            if pid == TrieCompiler.invalidToken || cnt == 0 || len == 0 {
                continue
            }

            let base = end - len
            var hasLong = false
            for i in 0..<len where (arena[base + i] & 0x8000_0000) != 0 {
                hasLong = true
                break
            }
            if !hasLong {
                continue
            }

            let newLen = len * factor
            precondition(listTop + newLen <= arenaCap, "listArena too small for duplicate injection")
            var w = 0
            for f in 0..<factor {
                for i in 0..<len {
                    let srcIdx = (f % 2 == 0) ? i : (len - 1 - i)
                    arena[listTop + w] = arena[base + srcIdx]
                    w += 1
                }
            }
            info[s * 2 + 0] = UInt32(listTop + newLen)
            info[s * 2 + 1] = UInt32(newLen)
            listTop += newLen
            duplicatedSlices += 1
        }

        var topU32 = UInt32(listTop)
        errPtr.advanced(by: TrainingPipeline.listTopOffset).copyMemory(from: &topU32, byteCount: 4)
        return duplicatedSlices
    }

    static func verifyLongStateInvariants(_ run: TrainingRun, label: String) {
        guard let lb = run.buffers.longBuffers else { return }
        let st = lb.longState.contents().load(as: LongWordState.self)
        let ind = run.buffers.indirectDispatch.contents().bindMemory(to: UInt32.self, capacity: 18)
        let marks = lb.longMark.contents().bindMemory(to: UInt32.self, capacity: lb.nLong)
        let prvs = lb.longPrv.contents().bindMemory(to: Int32.self, capacity: lb.nLong)
        let meta = run.context.wordMeta.contents().bindMemory(
            to: UInt32.self,
            capacity: max(1, run.context.uniqueWords * 4)
        )
        let starts = lb.longStarts.contents().bindMemory(to: UInt32.self, capacity: lb.wLong + 1)
        let wids = lb.longWids.contents().bindMemory(to: UInt32.self, capacity: lb.wLong)

        #expect(st.acc_0 == 0, "\(label): acc_0 != 0 (\(st.acc_0))")
        #expect(ind[12] == 0 && ind[15] == 0, "\(label): indirect B2/B3 not zeroed (\(ind[12]), \(ind[15]))")

        let nextTok = run.nextTokenId
        for p in 0..<lb.nLong {
            let m = marks[p]
            #expect(m < nextTok, "\(label): long_mark[\(p)]=\(m) >= next_token_id=\(nextTok)")
        }

        for k in 0..<lb.wLong {
            let wi = Int(wids[k])
            let lbase = starts[k]
            let stp = meta[wi * 4 + 3]
            #expect(stp == (0x8000_0000 | lbase), "\(label): META_STAMP corrupted on wi=\(wi)")
            #expect(prvs[Int(lbase)] == -1, "\(label): head long_prv[lbase] != -1 on wi=\(wi)")
        }
    }
}


/*
 * Note on 32-bit dirty-block fallback tests (`Engine(use64BitAtomics: false)`):
 * these force `BPE_HAVE_ATOMIC_ULONG = 0` compilation and execution on the host
 * Apple Silicon GPU (validating the shader/pipeline fallback path), rather than
 * emulating physical Apple7 silicon characteristics.
 */
@Suite("Long-Word Hybrid BPE")
struct LongWordHybridTests {

    @Test("Token 65535 (0xFFFF) boundary and pack_pair(65535, 65535) == INVALID_TOKEN safety")
    func token65535BoundaryAndSentinelSafety() throws {
        let eng64 = try Engine.shared()
        let eng32 = try Engine(use64BitAtomics: false)

        let multiStepWords: [FlatL2Oracle.Word] = [
            FlatL2Oracle.Word(syms: [97, 98, 97, 98, 99, 97, 98, 99, 97, 98, 97, 98, 99, 97, 98, 99], weight: 9),
            FlatL2Oracle.Word(syms: [100, 101, 100, 101, 102, 103], weight: 4),
        ]
        let adjacent65535Words: [FlatL2Oracle.Word] = [
            FlatL2Oracle.Word(syms: [97, 98, 97, 98, 97, 98, 97, 98], weight: 10),
            FlatL2Oracle.Word(syms: [99, 100, 99, 100, 101, 102], weight: 5),
        ]

        for (firstSym, words) in [(UInt32(65531), multiStepWords), (UInt32(65535), adjacent65535Words)] {
            let ref = FlatL2Oracle.run(words: words, maxMerges: 20, firstNewSymbol: firstSym)
            #expect(ref.liveWords[0].contains(65535))

            for (eng, useWave) in [(eng64, false), (eng64, true), (eng32, true)] {
                let lay = try HybridTestUtil.makeLayout(words: words, engine: eng)
                let run = try TrainingRun(
                    engine: eng,
                    gpuWords: lay,
                    tableSize: TrainingPipeline.blockCount,
                    listEntries: 65_536,
                    logRecords: 16_384,
                    maxBatchSize: 32,
                    maxMerges: 20,
                    waveK: 8,
                    longWordThreshold: 4,
                    firstNewSymbol: firstSym
                )
                #expect(run.buffers.longBuffers != nil)

                if useWave {
                    let b = try run.submitWaves(count: 16, batchSlot: 0, needsInitialRebuild: true)
                    try run.waitWave(b)
                } else {
                    let b = try run.submit(merges: 20, first: 0)
                    try run.wait(b)
                }

                #expect(run.errorFlag == 1)
                try run.verifyFinalWinnersZero()
                HybridTestUtil.verifyLongStateInvariants(run, label: "0xFFFF-\(firstSym)-\(useWave)")
                #expect(run.readMerges(from: 0, to: run.mergesDone) == ref.merges)
                #expect(run.extractLiveWords() == ref.liveWords)
            }
        }
    }

    @Test("Homogeneous runs (a == b) and run-head nibbling (X, a) -> W before (a, a) -> Z")
    func homogeneousRunsAndRunHeadNibbling() throws {
        let eng64 = try Engine.shared()
        let eng32 = try Engine(use64BitAtomics: false)

        let nibbleWords: [FlatL2Oracle.Word] = [
            FlatL2Oracle.Word(syms: Array("XaaaaaaaYaaaaa".utf8).map(UInt16.init), weight: 10),
            FlatL2Oracle.Word(syms: Array("XaZXaQ".utf8).map(UInt16.init), weight: 25),
            FlatL2Oracle.Word(syms: [UInt16](repeating: 97, count: 1025), weight: 7),
        ]
        let refNib = FlatL2Oracle.run(words: nibbleWords, maxMerges: 128)

        let configs: [(Engine, Int, Int)] = [
            (eng64, 4, 2),
            (eng64, 4, 0),
            (eng32, 4, 0),
            (eng64, 65_536, 0), /* N_long == 0 fast path */
        ]

        for (eng, threshold, waveStart) in configs {
            let res = try Trainer.train(
                gpuWords: try HybridTestUtil.makeLayout(words: nibbleWords, engine: eng),
                rebuildWords: { try HybridTestUtil.makeLayout(words: nibbleWords, engine: eng) },
                targetVocabSize: 256 + 128,
                engine: eng,
                waveK: 16,
                waveStartMerge: waveStart,
                longWordThreshold: threshold
            )
            let gotMerges = res.merges.enumerated().map { idx, m in
                TrainingRun.Merge(
                    pair: (UInt32(m.left) << 16) | UInt32(m.right),
                    id: UInt32(256 + idx),
                    count: m.count
                )
            }
            #expect(gotMerges == refNib.merges)
            #expect(res.vocab.fingerprint == refNib.vocabFingerprint)
        }

        /* 64 KiB single homogeneous word (`a^65536` -> 15 merges): hybrid `T=512` vs `N_long == 0`. */
        let homogBytes = [UInt8](repeating: 97, count: 65_536)
        let homogHybrid = try Trainer.train(
            bytes: homogBytes,
            targetVocabSize: 512,
            engine: eng64,
            longWordThreshold: 512
        )
        let homogShort = try Trainer.train(
            bytes: homogBytes,
            targetVocabSize: 512,
            engine: eng64,
            longWordThreshold: 131_072
        )
        #expect(homogHybrid.mergesCompleted == 15)
        #expect(homogHybrid.merges == homogShort.merges)
        #expect(homogHybrid.vocab.fingerprint == homogShort.vocab.fingerprint)
    }

    @Test("Global PairTable, mid-run rebuild, dry-run, and Exact Wavefront lockstep (Apple8 & forced BPE_HAVE_ATOMIC_ULONG=0)")
    func globalPairTableAndWavefrontLockstepWithRebuild() throws {
        let eng64 = try Engine.shared()
        let eng32 = try Engine(use64BitAtomics: false)

        var corpus = [UInt8]((sampleText + " " + ReferenceBPETests.adversarial + " ").utf8)
        corpus.append(contentsOf: HybridTestUtil.pseudoNaturalLongWord(length: 8192))
        corpus.append(32)
        corpus.append(contentsOf: [UInt8](repeating: 97, count: 1025))

        let baseLayout = try WordCounter.wordLayoutGPU(in: corpus, engine: eng64)
        let oracle = FlatL2Oracle.run(words: FlatL2Oracle.words(from: baseLayout), maxMerges: 160)
        let tSize = TrainingPipeline.pickTableSize(dedupedLength: baseLayout.dedupedLength)

        /* Phase A: 32 sequential merges with forced mid-run `encodeRebuild` at step 16 + dry-run check. */
        let shortSeqRun = try TrainingRun(
            engine: eng64,
            gpuWords: try HybridTestUtil.cloneLayout(baseLayout, engine: eng64),
            tableSize: tSize,
            listEntries: 1 << 20,
            logRecords: 1 << 18,
            maxBatchSize: 256,
            maxMerges: 160,
            waveK: 32,
            longWordThreshold: 1_000_000
        )
        #expect(shortSeqRun.buffers.longBuffers == nil)

        let hyb64SeqRun = try TrainingRun(
            engine: eng64,
            gpuWords: try HybridTestUtil.cloneLayout(baseLayout, engine: eng64),
            tableSize: tSize,
            listEntries: 1 << 20,
            logRecords: 1 << 18,
            maxBatchSize: 256,
            maxMerges: 160,
            waveK: 32,
            longWordThreshold: 32
        )
        let hyb32SeqRun = try TrainingRun(
            engine: eng32,
            gpuWords: try HybridTestUtil.cloneLayout(baseLayout, engine: eng32),
            tableSize: tSize,
            listEntries: 1 << 20,
            logRecords: 1 << 18,
            maxBatchSize: 256,
            maxMerges: 160,
            waveK: 32,
            longWordThreshold: 32
        )
        #expect(hyb64SeqRun.buffers.longBuffers != nil && hyb32SeqRun.buffers.longBuffers != nil)

        for step in 0..<32 {
            let forceReb = (step == 0) || (step == 16)
            let bS = try shortSeqRun.submit(merges: 1, first: step, forceRebuild: forceReb)
            let b64 = try hyb64SeqRun.submit(merges: 1, first: step, forceRebuild: forceReb)
            let b32 = try hyb32SeqRun.submit(merges: 1, first: step, forceRebuild: forceReb)
            try shortSeqRun.wait(bS)
            try hyb64SeqRun.wait(b64)
            try hyb32SeqRun.wait(b32)

            let expectedPrefix = Array(oracle.merges.prefix(step + 1))
            #expect(shortSeqRun.readMerges(from: 0, to: step + 1) == expectedPrefix)
            #expect(hyb64SeqRun.readMerges(from: 0, to: step + 1) == expectedPrefix)
            #expect(hyb32SeqRun.readMerges(from: 0, to: step + 1) == expectedPrefix)

            if step == 0 || step == 15 || step == 16 || step == 31 {
                let pcShort = shortSeqRun.extractNonZeroPairCounts()
                #expect(pcShort == hyb64SeqRun.extractNonZeroPairCounts())
                #expect(pcShort == hyb32SeqRun.extractNonZeroPairCounts())
                #expect(shortSeqRun.extractLiveWords() == hyb64SeqRun.extractLiveWords())
                #expect(shortSeqRun.extractLiveWords() == hyb32SeqRun.extractLiveWords())
                HybridTestUtil.verifyLongStateInvariants(hyb64SeqRun, label: "seq-\(step)-64")
                HybridTestUtil.verifyLongStateInvariants(hyb32SeqRun, label: "seq-\(step)-32")
            }
        }

        let dryS = try shortSeqRun.submitWaves(count: 1, batchSlot: 0, dryRun: true)
        let dry64 = try hyb64SeqRun.submitWaves(count: 1, batchSlot: 0, dryRun: true)
        let dry32 = try hyb32SeqRun.submitWaves(count: 1, batchSlot: 0, dryRun: true)
        try shortSeqRun.waitWave(dryS)
        try hyb64SeqRun.waitWave(dry64)
        try hyb32SeqRun.waitWave(dry32)
        #expect(shortSeqRun.waveState.certified_count == hyb64SeqRun.waveState.certified_count)
        #expect(shortSeqRun.waveState.certified_count == hyb32SeqRun.waveState.certified_count)
        #expect(shortSeqRun.mergesDone == 32 && hyb64SeqRun.mergesDone == 32 && hyb32SeqRun.mergesDone == 32)

        /* Phase B: Wave-by-wave Exact Wavefront lockstep to 160 merges. */
        let shortWaveRun = try TrainingRun(
            engine: eng64,
            gpuWords: try HybridTestUtil.cloneLayout(baseLayout, engine: eng64),
            tableSize: tSize,
            listEntries: 1 << 20,
            logRecords: 1 << 18,
            maxBatchSize: 256,
            maxMerges: 160,
            waveK: 32,
            longWordThreshold: 1_000_000
        )
        let hyb64WaveRun = try TrainingRun(
            engine: eng64,
            gpuWords: try HybridTestUtil.cloneLayout(baseLayout, engine: eng64),
            tableSize: tSize,
            listEntries: 1 << 20,
            logRecords: 1 << 18,
            maxBatchSize: 256,
            maxMerges: 160,
            waveK: 32,
            longWordThreshold: 32
        )
        let hyb32WaveRun = try TrainingRun(
            engine: eng32,
            gpuWords: try HybridTestUtil.cloneLayout(baseLayout, engine: eng32),
            tableSize: tSize,
            listEntries: 1 << 20,
            logRecords: 1 << 18,
            maxBatchSize: 256,
            maxMerges: 160,
            waveK: 32,
            longWordThreshold: 32
        )

        var waveStep = 0
        while shortWaveRun.mergesDone < 160 && shortWaveRun.errorFlag == 0 {
            let needInit = (waveStep == 0)
            let wS = try shortWaveRun.submitWaves(count: 1, batchSlot: waveStep & 7, needsInitialRebuild: needInit)
            let w64 = try hyb64WaveRun.submitWaves(count: 1, batchSlot: waveStep & 7, needsInitialRebuild: needInit)
            let w32 = try hyb32WaveRun.submitWaves(count: 1, batchSlot: waveStep & 7, needsInitialRebuild: needInit)
            try shortWaveRun.waitWave(wS)
            try hyb64WaveRun.waitWave(w64)
            try hyb32WaveRun.waitWave(w32)

            #expect(shortWaveRun.waveState.certified_count == hyb64WaveRun.waveState.certified_count)
            #expect(shortWaveRun.waveState.certified_count == hyb32WaveRun.waveState.certified_count)

            let done = shortWaveRun.mergesDone
            let expected = Array(oracle.merges.prefix(done))
            #expect(shortWaveRun.readMerges(from: 0, to: done) == expected)
            #expect(hyb64WaveRun.readMerges(from: 0, to: hyb64WaveRun.mergesDone) == expected)
            #expect(hyb32WaveRun.readMerges(from: 0, to: hyb32WaveRun.mergesDone) == expected)

            if waveStep % 5 == 0 || done >= 160 {
                let pcShort = shortWaveRun.extractNonZeroPairCounts()
                #expect(pcShort == hyb64WaveRun.extractNonZeroPairCounts())
                #expect(pcShort == hyb32WaveRun.extractNonZeroPairCounts())
                HybridTestUtil.verifyLongStateInvariants(hyb64WaveRun, label: "wave-\(waveStep)-64")
                HybridTestUtil.verifyLongStateInvariants(hyb32WaveRun, label: "wave-\(waveStep)-32")
            }
            waveStep += 1
        }

        try shortWaveRun.verifyFinalWinnersZero()
        try hyb64WaveRun.verifyFinalWinnersZero()
        try hyb32WaveRun.verifyFinalWinnersZero()
        #expect(hyb64WaveRun.extractLiveWords() == oracle.liveWords)
        #expect(hyb32WaveRun.extractLiveWords() == oracle.liveWords)
    }

    @Test("Capacity overflow retries (arena, append log, pair table) with active long words")
    func capacityOverflowRetriesWithActiveLongWords() throws {
        let eng = try Engine.shared()
        var corpus = [UInt8]((sampleText + " " + ReferenceBPETests.threeLetters + " ").utf8)
        corpus.append(contentsOf: HybridTestUtil.pseudoNaturalLongWord(length: 4096))
        let baseLayout = try WordCounter.wordLayoutGPU(in: corpus, engine: eng)

        let refShort = try Trainer.train(
            gpuWords: try HybridTestUtil.cloneLayout(baseLayout, engine: eng),
            rebuildWords: { try HybridTestUtil.cloneLayout(baseLayout, engine: eng) },
            targetVocabSize: 256 + 200,
            engine: eng,
            waveStartMerge: 32,
            longWordThreshold: 1_000_000
        )

        for waveStart in [32, 0] {
            let squeezed = try Trainer.train(
                gpuWords: try HybridTestUtil.cloneLayout(baseLayout, engine: eng),
                rebuildWords: { try HybridTestUtil.cloneLayout(baseLayout, engine: eng) },
                targetVocabSize: 256 + 200,
                engine: eng,
                listEntries: 64,
                logRecords: 16,
                tableSizeOverride: TrainingPipeline.blockCount,
                waveStartMerge: waveStart,
                longWordThreshold: 32
            )
            #expect(squeezed.listEntries > 64 && squeezed.logRecords > 16)
            #expect(squeezed.merges == refShort.merges)
            #expect(squeezed.vocab.fingerprint == refShort.vocab.fingerprint)
        }
    }

    @Test("3x duplicate LONG_WORD_TAG | lpos hardware fault injection idempotency in Sequential and Wavefront")
    func duplicateLongPositionFaultInjectionIdempotency() throws {
        let eng = try Engine.shared()
        let longNatural = HybridTestUtil.pseudoNaturalLongWord(length: 4096)
        let dupWords: [FlatL2Oracle.Word] = [
            FlatL2Oracle.Word(syms: Array("XaaaaaaaYaaaaa".utf8).map(UInt16.init), weight: 11),
            FlatL2Oracle.Word(syms: [UInt16](repeating: 97, count: 513), weight: 7),
            FlatL2Oracle.Word(syms: longNatural.map(UInt16.init), weight: 3),
            FlatL2Oracle.Word(syms: Array("shortword_alpha_beta".utf8).map(UInt16.init), weight: 15),
        ]

        let cleanRun = try TrainingRun(
            engine: eng,
            gpuWords: try HybridTestUtil.makeLayout(words: dupWords, engine: eng),
            tableSize: 16_384,
            listEntries: 1 << 20,
            logRecords: 1 << 18,
            maxBatchSize: 128,
            maxMerges: 80,
            waveK: 16,
            longWordThreshold: 8
        )
        let cleanB = try cleanRun.submit(merges: 80, first: 0)
        try cleanRun.wait(cleanB)
        try cleanRun.verifyFinalWinnersZero()
        let refMerges = cleanRun.readMerges(from: 0, to: cleanRun.mergesDone)
        let refPC = cleanRun.extractNonZeroPairCounts()
        let refLive = cleanRun.extractLiveWords()

        /* Sequential apply under 3x interleaved/reversed duplicate `0x80000000 | lpos` slices. */
        let dupSeqRun = try TrainingRun(
            engine: eng,
            gpuWords: try HybridTestUtil.makeLayout(words: dupWords, engine: eng),
            tableSize: 16_384,
            listEntries: 1 << 20,
            logRecords: 1 << 18,
            maxBatchSize: 128,
            maxMerges: 80,
            waveK: 16,
            longWordThreshold: 8
        )
        try dupSeqRun.submitMerge0Only()
        let seqInjected = HybridTestUtil.injectDuplicateLongEntries(run: dupSeqRun, factor: 3)
        let bSeq = try dupSeqRun.submit(merges: 80, first: 0, forceRebuild: false, allowPeriodicRebuild: false)
        try dupSeqRun.wait(bSeq)
        try dupSeqRun.verifyFinalWinnersZero()
        HybridTestUtil.verifyLongStateInvariants(dupSeqRun, label: "dup-seq")
        #expect(seqInjected > 0)
        #expect(dupSeqRun.readMerges(from: 0, to: dupSeqRun.mergesDone) == refMerges)
        #expect(dupSeqRun.extractNonZeroPairCounts() == refPC)
        #expect(dupSeqRun.extractLiveWords() == refLive)

        /* Exact Wavefront apply under 3x interleaved/reversed duplicate `0x80000000 | lpos` slices. */
        let dupWaveRun = try TrainingRun(
            engine: eng,
            gpuWords: try HybridTestUtil.makeLayout(words: dupWords, engine: eng),
            tableSize: 16_384,
            listEntries: 1 << 20,
            logRecords: 1 << 18,
            maxBatchSize: 128,
            maxMerges: 80,
            waveK: 16,
            longWordThreshold: 8
        )
        try dupWaveRun.submitMerge0Only()
        let waveInjected = HybridTestUtil.injectDuplicateLongEntries(run: dupWaveRun, factor: 3)
        while dupWaveRun.mergesDone < 80 && dupWaveRun.errorFlag == 0 {
            let wb = try dupWaveRun.submitWaves(count: 16, batchSlot: 0, needsInitialRebuild: false)
            try dupWaveRun.waitWave(wb)
        }
        try dupWaveRun.verifyFinalWinnersZero()
        HybridTestUtil.verifyLongStateInvariants(dupWaveRun, label: "dup-wave")
        #expect(waveInjected > 0)
        #expect(dupWaveRun.readMerges(from: 0, to: dupWaveRun.mergesDone) == refMerges)
        #expect(dupWaveRun.extractNonZeroPairCounts() == refPC)
        #expect(dupWaveRun.extractLiveWords() == refLive)
    }

    @Test("Mid-wave encodeRebuild invariants and constrained acc_cap producer/consumer double-lock")
    func midWaveRebuildAndAccCapDoubleLockGuard() throws {
        let eng = try Engine.shared()
        let longNatural = HybridTestUtil.pseudoNaturalLongWord(length: 4096)
        let words: [FlatL2Oracle.Word] = [
            FlatL2Oracle.Word(syms: Array("XaaaaaaaYaaaaa".utf8).map(UInt16.init), weight: 11),
            FlatL2Oracle.Word(syms: [UInt16](repeating: 97, count: 513), weight: 7),
            FlatL2Oracle.Word(syms: longNatural.map(UInt16.init), weight: 3),
            FlatL2Oracle.Word(syms: Array("shortword_alpha_beta".utf8).map(UInt16.init), weight: 15),
        ]
        let oracle = FlatL2Oracle.run(words: words, maxMerges: 80)

        /* Part A: Mid-wave `submitRebuildOnly()` on partially-merged doubly-linked long words. */
        let midRun = try TrainingRun(
            engine: eng,
            gpuWords: try HybridTestUtil.makeLayout(words: words, engine: eng),
            tableSize: 16_384,
            listEntries: 1 << 20,
            logRecords: 1 << 18,
            maxBatchSize: 128,
            maxMerges: 80,
            waveK: 16,
            longWordThreshold: 8
        )
        let w1 = try midRun.submitWaves(count: 6, batchSlot: 0, needsInitialRebuild: true)
        try midRun.waitWave(w1)
        HybridTestUtil.verifyLongStateInvariants(midRun, label: "before-mid-wave-rebuild")
        try midRun.submitRebuildOnly()
        HybridTestUtil.verifyLongStateInvariants(midRun, label: "after-mid-wave-rebuild")
        while midRun.mergesDone < 80 && midRun.errorFlag == 0 {
            let w2 = try midRun.submitWaves(count: 16, batchSlot: 1, needsInitialRebuild: false)
            try midRun.waitWave(w2)
        }
        try midRun.verifyFinalWinnersZero()
        HybridTestUtil.verifyLongStateInvariants(midRun, label: "final-after-mid-wave-rebuild")
        #expect(midRun.readMerges(from: 0, to: midRun.mergesDone) == oracle.merges)
        #expect(midRun.extractLiveWords() == oracle.liveWords)

        /* Part B: `accCapOverride: 2` producer (`ERR_APPEND_LOG_FULL = 8`) + consumer `min(..., acc_cap)` double-lock. */
        for useWave in [false, true] {
            let tinyAccRun = try TrainingRun(
                engine: eng,
                gpuWords: try HybridTestUtil.makeLayout(words: words, engine: eng),
                tableSize: 16_384,
                listEntries: 1 << 20,
                logRecords: 1 << 18,
                maxBatchSize: 32,
                maxMerges: 8,
                waveK: 8,
                longWordThreshold: 8,
                accCapOverride: 2
            )
            if useWave {
                let wb = try tinyAccRun.submitWaves(count: 1, batchSlot: 0, needsInitialRebuild: true)
                try tinyAccRun.waitWave(wb)
            } else {
                let sb = try tinyAccRun.submit(merges: 1, first: 0)
                try tinyAccRun.wait(sb)
            }

            let ind = tinyAccRun.buffers.indirectDispatch.contents().bindMemory(to: UInt32.self, capacity: 18)
            let st = tinyAccRun.buffers.longBuffers!.longState.contents().load(as: LongWordState.self)
            #expect(tinyAccRun.errorFlag == 8)
            #expect(st.acc_cap == 2 && st.acc_1 <= 2 && st.acc_0 == 0)
            #expect(ind[12] == 0 && ind[15] == 0)
        }
    }

    @Test("31-bit tagged index bounds and public Tokenizer 64 KiB long-word round-trip")
    func taggedIndexBoundsAndPublicTokenizerRoundTrip() throws {
        try LongWordPartition.validateTaggedBounds(
            uniqueWords: WordCounter.maxTableSlots,
            nLong: Int64(Int32.max)
        )

        #expect(throws: MetalBPEError.self) {
            try LongWordPartition.validateTaggedBounds(uniqueWords: Int(Int32.max) + 1, nLong: 0)
        }
        #expect(throws: MetalBPEError.self) {
            try LongWordPartition.validateTaggedBounds(uniqueWords: 1, nLong: Int64(Int32.max) + 1)
        }
        #expect(throws: MetalBPEError.self) {
            try LongWordPartition.validateTaggedBounds(uniqueWords: -1, nLong: 0)
        }
        #expect(throws: MetalBPEError.self) {
            try LongWordPartition.validateTaggedBounds(uniqueWords: 0, nLong: -1)
        }

        let eng = try Engine.shared()
        var corpus = [UInt8]((sampleText + " ").utf8)
        corpus.append(contentsOf: HybridTestUtil.pseudoNaturalLongWord(length: 65_536))
        corpus.append(contentsOf: [UInt8](" end of stream.\n".utf8))

        let layout = try WordCounter.wordLayoutGPU(in: corpus, engine: eng)
        let oracle = FlatL2Oracle.run(
            words: FlatL2Oracle.words(from: layout),
            maxMerges: VocabSize.k1.rawValue - 256
        )

        let tokenizer = try Tokenizer.train(bytes: corpus, vocabSize: .k1)
        #expect(tokenizer.fingerprint == oracle.vocabFingerprint)

        let ids = try tokenizer.encode(bytes: corpus)
        let decoded = try tokenizer.decodeBytes(ids)
        #expect(decoded == corpus)
    }
}
