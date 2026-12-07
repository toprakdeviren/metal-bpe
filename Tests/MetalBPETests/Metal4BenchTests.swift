import Testing
import Foundation
import Metal
@testable import MetalBPE

// Controlled A/B benchmark: Metal 3 MTLCommandQueue vs Metal 4 MTL4CommandQueue + MTL4ArgumentTable
// on full 64K BPE training (4096 sequential merges + ~1402 Exact Wavefront waves = ~23,500 dispatches).
//
//     METALBPE_METAL4_BENCH=1 METALBPE_PROFILE_INPUT=/path/to/enwik9 swift test -c release --filter Metal4BenchTests
//
// Observed 256 MiB enwik9 64K results (3 rounds, M4 8-core GPU):
//   Metal 3 median: gpu 320.5 ms [309.8..344.9], wall 418.3 ms [327.9..529.7], waves=1402, fp=e0b32559
//   Metal 4 median: gpu 328.7 ms [315.4..341.2], wall 602.3 ms [325.3..711.2], waves=1402, fp=e0b32559
// Decision: keep classic MTLCommandQueue in production (shaders already compile as MSL 4.0).
@Suite("Metal4Bench", .enabled(if: ProcessInfo.processInfo.environment["METALBPE_METAL4_BENCH"] == "1"))
struct Metal4BenchTests {
    final class Metal4BatchWaiter: @unchecked Sendable {
        let sem = DispatchSemaphore(value: 0)
        var gpuSeconds: Double = 0
        var error: Error?
    }

    struct BenchResult {
        let encodeMs: Double
        let gpuMs: Double
        let wallMs: Double
        let waves: Int
        let merges: Int
        let fingerprint: String
    }

    @Test func metal3VsMetal4Training64K() throws {
        let env = ProcessInfo.processInfo.environment
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent()
        let corpusURL = URL(fileURLWithPath: env["METALBPE_PROFILE_INPUT"] ?? "data/enwik9", relativeTo: root)
        let sliceMB = Int(env["METALBPE_PROFILE_MB"] ?? "256") ?? 256
        let engine = try Engine.shared()

        let fh = try FileHandle(forReadingFrom: corpusURL)
        defer { try? fh.close() }
        let bytes = [UInt8](try fh.read(upToCount: sliceMB << 20) ?? Data())
        print("METAL4_BENCH_INPUT: \(bytes.count >> 20) MiB")

        let targetVocab = 65536
        let totalMerges = targetVocab - 256
        let waveStart = TrainingPipeline.defaultWaveStartMerge
        let waveK = TrainingPipeline.defaultWaveK
        let batchSize = 256

        // Precompute word layout once to measure pure training (no dedup noise); clone fresh wordSyms/wordMeta per run.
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

        func runMetal3() throws -> BenchResult {
            let words = try cloneWords()
            let run = try TrainingRun(
                engine: engine,
                gpuWords: words,
                tableSize: tableSize,
                listEntries: listEntries,
                logRecords: logRecords,
                maxBatchSize: totalMerges,
                waveK: waveK
            )
            let wall0 = CFAbsoluteTimeGetCurrent()
            let res = try TrainingScheduler.runBatches(
                gpu: run,
                uniqueWords: words.uniqueWords,
                totalWords: words.totalWords,
                batchSize: batchSize,
                totalMergesToLearn: totalMerges,
                waveK: waveK,
                waveStartMerge: waveStart,
                tableSize: tableSize,
                listEntries: listEntries,
                logRecords: logRecords,
                dedupSeconds: 0
            )
            let wallMs = (CFAbsoluteTimeGetCurrent() - wall0) * 1000
            return BenchResult(
                encodeMs: 0,
                gpuMs: res.gpuSeconds * 1000,
                wallMs: wallMs,
                waves: res.wavesExecuted,
                merges: res.mergesCompleted,
                fingerprint: res.vocab.fingerprint
            )
        }

        func runMetal4() throws -> BenchResult {
            let device = engine.device
            guard let queue4 = device.makeMTL4CommandQueue() else {
                throw MetalBPEError.gpuUnavailable("MTL4CommandQueue")
            }

            let words = try cloneWords()
            let run = try TrainingRun(
                engine: engine,
                gpuWords: words,
                tableSize: tableSize,
                listEntries: listEntries,
                logRecords: logRecords,
                maxBatchSize: totalMerges,
                waveK: waveK
            )
            let ctx = run.context
            let buffers = run.buffers
            let kernels = ctx.kernels

            // Run Merge-0 direct initialization on classic queue (1 CB) so both start identically.
            try run.submitMerge0Only()

            // Create 8-slot WaveParams buffer for argument table binding at index 18.
            let wpHost: [WaveParams] = (0..<8).map { WaveParams(batch_slot: UInt32($0), dry_run: 0) }
            let waveParamsBuf = try engine.makeBuffer(bytes: wpHost)

            // Residency set covering all training buffers.
            let resDesc = MTLResidencySetDescriptor()
            resDesc.initialCapacity = 32
            let residencySet = try device.makeResidencySet(descriptor: resDesc)
            let allBuffers: [MTLBuffer] = [
                ctx.wordSyms, ctx.wordMeta, buffers.pairCounts, buffers.pairIds,
                buffers.listInfo, buffers.listArena, buffers.appendLog, buffers.newLists,
                buffers.blockMax, buffers.blockMaxSnap, buffers.errorState, buffers.iterState,
                buffers.mergeLog, buffers.indirectDispatch, buffers.stepParams, buffers.dirtyBlocks,
                buffers.wordClaim, buffers.waveScratch, waveParamsBuf
            ]
            for b in allBuffers {
                residencySet.addAllocation(b)
            }
            residencySet.commit()
            queue4.addResidencySet(residencySet)

            // Argument tables: 1 shared table for sequential + 8 tables for wave slots 0..7 (so index 18 never mutates in flight!).
            func makeArgTable(waveSlot: Int) throws -> MTL4ArgumentTable {
                let desc = MTL4ArgumentTableDescriptor()
                desc.maxBufferBindCount = 19
                let table = try device.makeArgumentTable(descriptor: desc)
                table.setAddress(ctx.wordSyms.gpuAddress, index: 0)
                table.setAddress(ctx.wordMeta.gpuAddress, index: 1)
                table.setAddress(buffers.pairCounts.gpuAddress, index: 2)
                table.setAddress(buffers.pairIds.gpuAddress, index: 3)
                table.setAddress(buffers.listInfo.gpuAddress, index: 4)
                table.setAddress(buffers.listArena.gpuAddress, index: 5)
                table.setAddress(buffers.appendLog.gpuAddress, index: 6)
                table.setAddress(buffers.newLists.gpuAddress, index: 7)
                table.setAddress(buffers.blockMax.gpuAddress, index: 8)
                table.setAddress(buffers.blockMaxSnap.gpuAddress, index: 9)
                table.setAddress(buffers.errorState.gpuAddress, index: 10)
                table.setAddress(buffers.iterState.gpuAddress, index: 11)
                table.setAddress(buffers.mergeLog.gpuAddress, index: 12)
                table.setAddress(buffers.indirectDispatch.gpuAddress, index: 13)
                table.setAddress(buffers.stepParams.gpuAddress, index: 14)
                table.setAddress(buffers.dirtyBlocks.gpuAddress, index: 15)
                table.setAddress(buffers.wordClaim.gpuAddress, index: 16)
                table.setAddress(buffers.waveScratch.gpuAddress, index: 17)
                table.setAddress(waveParamsBuf.gpuAddress + UInt64(waveSlot * MemoryLayout<WaveParams>.stride), index: 18)
                return table
            }

            let argTables = try (0..<8).map { try makeArgTable(waveSlot: $0) }

            // Double-buffered allocators + command buffers (2 in-flight slots).
            let allocators = try (0..<2).map { _ -> MTL4CommandAllocator in
                guard let a = device.makeCommandAllocator() else {
                    throw MetalBPEError.gpuUnavailable("MTL4CommandAllocator")
                }
                return a
            }
            let cmdBufs = try (0..<2).map { _ -> MTL4CommandBuffer in
                guard let c = device.makeCommandBuffer() else {
                    throw MetalBPEError.gpuUnavailable("MTL4CommandBuffer")
                }
                return c
            }

            let indBase = buffers.indirectDispatch.gpuAddress
            let indRefresh = indBase + UInt64(TrainingPipeline.refreshIndirectOffset)
            let indTopkPairs = indBase + UInt64(TrainingPipeline.topkPairsIndirectOffset)
            let indInspect = indBase + UInt64(TrainingPipeline.inspectIndirectOffset)
            let tg256 = GPUDispatch.threadgroup256

            var vocab = Vocab()
            var drained = 0
            var totalEncodeSec = 0.0
            var totalGpuSec = run.gpuSeconds // includes Merge-0

            func drainMerges(from start: Int, to end: Int) {
                for merge in run.readMerges(from: start, to: end) {
                    let left = Int(merge.pair >> 16)
                    let right = Int(merge.pair & 0xFFFF)
                    _ = vocab.addMerge(symbolA: left, symbolB: right)
                }
            }

            func commitAndTrack(ringIdx: Int) -> Metal4BatchWaiter {
                let waiter = Metal4BatchWaiter()
                let opts = MTL4CommitOptions()
                opts.addFeedbackHandler { feedback in
                    if let err = feedback.error {
                        waiter.error = err
                    }
                    let s = feedback.gpuStartTime
                    let e = feedback.gpuEndTime
                    if e > s && s > 0 {
                        waiter.gpuSeconds = e - s
                    }
                    waiter.sem.signal()
                }
                queue4.commit([cmdBufs[ringIdx]], options: opts)
                return waiter
            }

            let wall0 = CFAbsoluteTimeGetCurrent()
            var ringCursor = 0

            // Phase 1: Sequential 0..<waveStart (double-buffered).
            var submitted = 0
            var seqInFlight: (ringIdx: Int, waiter: Metal4BatchWaiter, end: Int)?

            func submitSeq4() -> (ringIdx: Int, waiter: Metal4BatchWaiter, end: Int)? {
                let rem = waveStart - submitted
                if rem <= 0 { return nil }
                let limit = (submitted == 0 && batchSize > 64) ? 64 : batchSize
                let count = min(limit, rem)
                let rIdx = ringCursor & 1
                ringCursor += 1

                let tEnc = CFAbsoluteTimeGetCurrent()
                allocators[rIdx].reset()
                let cb = cmdBufs[rIdx]
                cb.beginCommandBuffer(allocator: allocators[rIdx])
                let enc = cb.makeComputeCommandEncoder()!
                enc.barrier(afterQueueStages: .dispatch, beforeStages: .dispatch, visibilityOptions: .device)
                enc.setArgumentTable(argTables[0])

                for _ in 0..<count {
                    enc.setComputePipelineState(kernels.refreshMax)
                    enc.dispatchThreadgroups(indirectBuffer: indRefresh, threadsPerThreadgroup: tg256)
                    enc.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)

                    enc.setComputePipelineState(kernels.selectWalk)
                    enc.dispatchThreadgroups(threadgroupsPerGrid: TrainingPipeline.selectGrid, threadsPerThreadgroup: tg256)
                    enc.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)

                    enc.setComputePipelineState(kernels.applyWords)
                    enc.dispatchThreadgroups(indirectBuffer: indBase, threadsPerThreadgroup: tg256)
                    enc.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)
                }

                enc.endEncoding()
                cb.endCommandBuffer()
                totalEncodeSec += CFAbsoluteTimeGetCurrent() - tEnc

                let waiter = commitAndTrack(ringIdx: rIdx)
                submitted += count
                return (rIdx, waiter, submitted)
            }

            seqInFlight = submitSeq4()
            while let cur = seqInFlight {
                let next = submitSeq4()
                seqInFlight = next
                if cur.waiter.sem.wait(timeout: .now() + 10) == .timedOut {
                    throw MetalBPEError.gpuUnavailable("Metal4 seq timeout at drained=\(drained)")
                }
                if let err = cur.waiter.error { throw err }
                let ef = run.errorFlag
                if ef != 0 { throw MetalBPEError.trainingKernelFailed(code: ef) }
                totalGpuSec += cur.waiter.gpuSeconds
                let completedUpTo = min(run.mergesDone, cur.end)
                drainMerges(from: drained, to: completedUpTo)
                drained = completedUpTo
            }

            // Phase 2: Exact Wavefront waveStart..<totalMerges (double-buffered).
            var nextSlot = 0
            var isFirstWaveCB = true
            var estAvgB = max(1, min(8, waveK / 4))
            var waveInFlight: (ringIdx: Int, waiter: Metal4BatchWaiter, waves: Int, slot: Int)?

            func submitWave4(remainingEst: Int) -> (ringIdx: Int, waiter: Metal4BatchWaiter, waves: Int, slot: Int)? {
                if remainingEst <= 0 { return nil }
                let waves = isFirstWaveCB
                    ? min(24, remainingEst)
                    : min(48, max(1, (remainingEst + estAvgB - 1) / estAvgB))
                let slot = nextSlot & 7
                nextSlot += 1
                isFirstWaveCB = false

                let rIdx = ringCursor & 1
                ringCursor += 1

                let tEnc = CFAbsoluteTimeGetCurrent()
                allocators[rIdx].reset()
                let cb = cmdBufs[rIdx]
                cb.beginCommandBuffer(allocator: allocators[rIdx])
                let enc = cb.makeComputeCommandEncoder()!
                enc.barrier(afterQueueStages: .dispatch, beforeStages: .dispatch, visibilityOptions: .device)
                enc.setArgumentTable(argTables[slot])

                for _ in 0..<waves {
                    enc.setComputePipelineState(kernels.refreshMax)
                    enc.dispatchThreadgroups(indirectBuffer: indRefresh, threadsPerThreadgroup: tg256)
                    enc.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)

                    enc.setComputePipelineState(kernels.waveTopKBlocks)
                    enc.dispatchThreadgroups(threadgroupsPerGrid: TrainingPipeline.waveScatterGrid, threadsPerThreadgroup: tg256)
                    enc.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)

                    enc.setComputePipelineState(kernels.waveTopKPairs)
                    enc.dispatchThreadgroups(indirectBuffer: indTopkPairs, threadsPerThreadgroup: tg256)
                    enc.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)

                    enc.setComputePipelineState(kernels.waveTopKFinalize)
                    enc.dispatchThreadgroups(threadgroupsPerGrid: GPUDispatch.singleGroup, threadsPerThreadgroup: tg256)
                    enc.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)

                    enc.setComputePipelineState(kernels.waveInspect)
                    enc.dispatchThreadgroups(indirectBuffer: indInspect, threadsPerThreadgroup: tg256)
                    enc.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)

                    enc.setComputePipelineState(kernels.waveReduceSketch)
                    enc.dispatchThreadgroups(threadgroupsPerGrid: TrainingPipeline.selectGrid, threadsPerThreadgroup: tg256)
                    enc.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)

                    enc.setComputePipelineState(kernels.waveCertify)
                    enc.dispatchThreadgroups(threadgroupsPerGrid: GPUDispatch.singleGroup, threadsPerThreadgroup: tg256)
                    enc.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)

                    enc.setComputePipelineState(kernels.waveApply)
                    enc.dispatchThreadgroups(indirectBuffer: indBase, threadsPerThreadgroup: tg256)
                    enc.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)
                }

                enc.endEncoding()
                cb.endCommandBuffer()
                totalEncodeSec += CFAbsoluteTimeGetCurrent() - tEnc

                let waiter = commitAndTrack(ringIdx: rIdx)
                return (rIdx, waiter, waves, slot)
            }

            waveInFlight = submitWave4(remainingEst: totalMerges - drained)
            while let cur = waveInFlight {
                let remAfter = (totalMerges - drained) - cur.waves * estAvgB
                let next = (remAfter > waveK * 4) ? submitWave4(remainingEst: remAfter) : nil
                waveInFlight = next

                if cur.waiter.sem.wait(timeout: .now() + 10) == .timedOut {
                    throw MetalBPEError.gpuUnavailable("Metal4 wave timeout at drained=\(drained)")
                }
                if let err = cur.waiter.error { throw err }
                let ef = run.errorFlag
                if ef != 0 {
                    if let spec = waveInFlight {
                        waveInFlight = nil
                        _ = spec.waiter.sem.wait(timeout: .now() + 5)
                    }
                    if ef == 1 { break }
                    throw MetalBPEError.trainingKernelFailed(code: ef)
                }
                totalGpuSec += cur.waiter.gpuSeconds

                let completedUpTo = min(run.batchDone(slot: cur.slot), totalMerges)
                let delta = completedUpTo - drained
                if delta > 0 {
                    estAvgB = max(1, min(waveK, delta / max(1, cur.waves)))
                    drainMerges(from: drained, to: completedUpTo)
                    drained = completedUpTo
                } else {
                    if let spec = waveInFlight {
                        waveInFlight = nil
                        _ = spec.waiter.sem.wait(timeout: .now() + 5)
                    }
                    throw MetalBPEError.gpuUnavailable("Metal4 wave delta==0 at drained=\(drained), mergesDone=\(run.mergesDone), batchDone=\(completedUpTo)")
                }

                if drained >= totalMerges {
                    if let spec = waveInFlight {
                        waveInFlight = nil
                        spec.waiter.sem.wait()
                        totalGpuSec += spec.waiter.gpuSeconds
                    }
                    break
                }

                if waveInFlight == nil {
                    waveInFlight = submitWave4(remainingEst: totalMerges - drained)
                }
            }

            try run.verifyFinalWinnersZero()
            vocab.reserveSpecials()
            let wallMs = (CFAbsoluteTimeGetCurrent() - wall0) * 1000
            queue4.removeResidencySet(residencySet)

            return BenchResult(
                encodeMs: totalEncodeSec * 1000,
                gpuMs: totalGpuSec * 1000,
                wallMs: wallMs,
                waves: Int(run.waveState.total_waves),
                merges: drained,
                fingerprint: vocab.fingerprint
            )
        }

        // 3 alternating A/B rounds (Metal 3 vs Metal 4).
        for round in 1...3 {
            let m3 = try runMetal3()
            let m4 = try runMetal4()
            #expect(m4.fingerprint == m3.fingerprint, "Metal 4 fingerprint mismatch!")
            #expect(m4.merges == m3.merges)
            #expect(m4.waves == m3.waves)
            print(String(format: "ROUND %d METAL3: gpu %6.1f ms · wall %6.1f ms · waves=%d · fp=%@",
                         round, m3.gpuMs, m3.wallMs, m3.waves, m3.fingerprint))
            print(String(format: "ROUND %d METAL4: gpu %6.1f ms · wall %6.1f ms · cpu_encode %5.2f ms · waves=%d · fp=%@",
                         round, m4.gpuMs, m4.wallMs, m4.encodeMs, m4.waves, m4.fingerprint))
        }
    }
}
