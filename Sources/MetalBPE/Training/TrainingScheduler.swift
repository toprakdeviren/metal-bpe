/*
 * TrainingScheduler.swift
 *
 * Host-side batch orchestration for GPU BPE training: overlaps two in-flight
 * sequential batches (`0..<waveStartMerge`), transitions to certified Exact
 * Wavefront batches (`waveStartMerge..<totalMergesToLearn`), drains speculative
 * command buffers on error without masking primary errors, and assembles the
 * resulting CSR vocabulary.
 */

import Foundation


enum TrainingScheduler {
    private static let errNoMorePairs: UInt32 = 1
    private static let initialLaunchMerges    = 64


    static func runBatches(
        gpu: TrainingRun,
        uniqueWords: Int,
        totalWords: Int,
        batchSize: Int,
        totalMergesToLearn: Int,
        waveK: Int,
        waveStartMerge: Int,
        tableSize: Int,
        listEntries: Int,
        logRecords: Int,
        dedupSeconds: Double
    ) throws -> TrainResult {
        var vocab = Vocab()
        var learnedMerges: [TrainResult.Merge] = []
        learnedMerges.reserveCapacity(totalMergesToLearn)

        func drainMerges(from start: Int, to end: Int) {
            for merge in gpu.readMerges(from: start, to: end) {
                let left = Int(merge.pair >> 16)
                let right = Int(merge.pair & 0xFFFF)
                let assignedId = vocab.addMerge(symbolA: left, symbolB: right)
                assert(assignedId == Int(merge.id))
                learnedMerges.append(TrainResult.Merge(left: left, right: right, count: merge.count))
            }
        }

        var drained = 0
        let earlyTarget = min(waveStartMerge, totalMergesToLearn)
        var earlyStopped = false

        /* Phase 1: sequential prefix (`0..<waveStartMerge`) for high-collision early merges. */
        if earlyTarget > 0 {
            var submitted = 0
            var seqInFlight: TrainingRun.SubmittedBatch?

            func submitNextSeq() throws -> TrainingRun.SubmittedBatch? {
                let remaining = earlyTarget - submitted

                if remaining <= 0 {
                    return nil
                }

                let batchLimit = (submitted == 0 && batchSize > initialLaunchMerges)
                    ? initialLaunchMerges
                    : batchSize
                let mergeCount = min(batchLimit, remaining)
                let batch = try gpu.submit(merges: mergeCount, first: submitted)
                submitted += mergeCount
                return batch
            }

            defer {
                if let pending = seqInFlight {
                    gpu.drain(pending)
                }
            }

            seqInFlight = try submitNextSeq()

            while let currentBatch = seqInFlight {
                let nextBatch = try submitNextSeq()
                seqInFlight = nextBatch

                try gpu.wait(currentBatch)
                let errorFlag = gpu.errorFlag

                if errorFlag != 0 {
                    if let speculative = nextBatch {
                        seqInFlight = nil
                        if errorFlag == errNoMorePairs {
                            try gpu.wait(speculative)
                        } else {
                            gpu.drain(speculative)
                        }
                    }

                    let finalCount = min(gpu.mergesDone, totalMergesToLearn)
                    drainMerges(from: drained, to: finalCount)
                    drained = finalCount

                    if errorFlag == errNoMorePairs {
                        earlyStopped = true
                        break
                    }

                    throw MetalBPEError.trainingKernelFailed(code: errorFlag)
                }

                let completedUpTo = min(gpu.mergesDone, currentBatch.end)
                drainMerges(from: drained, to: completedUpTo)
                drained = completedUpTo

                if completedUpTo < currentBatch.end {
                    if let speculative = seqInFlight {
                        seqInFlight = nil
                        try gpu.wait(speculative)
                    }

                    earlyStopped = true
                    break
                }
            }
        }

        /* Phase 2: certified Exact Wavefront loop (`waveStartMerge..<totalMergesToLearn`). */
        if !earlyStopped && drained < totalMergesToLearn {
            var nextSlot = 0
            var isFirstWaveCB = true
            var estAvgB = max(1, min(8, waveK / 4))
            var waveInFlight: TrainingRun.SubmittedWaveBatch?

            func submitWaveCB(remainingEst: Int) throws -> TrainingRun.SubmittedWaveBatch? {
                if remainingEst <= 0 {
                    return nil
                }

                let waves: Int
                if isFirstWaveCB {
                    waves = min(24, remainingEst)
                } else {
                    waves = min(48, max(1, (remainingEst + estAvgB - 1) / estAvgB))
                }

                let slot = nextSlot & 7
                nextSlot += 1
                let needRebuild = isFirstWaveCB && (earlyTarget == 0)
                isFirstWaveCB = false
                return try gpu.submitWaves(
                    count: waves,
                    batchSlot: slot,
                    needsInitialRebuild: needRebuild,
                    dryRun: false
                )
            }

            defer {
                if let pending = waveInFlight {
                    gpu.drainWave(pending)
                }
            }

            waveInFlight = try submitWaveCB(remainingEst: totalMergesToLearn - drained)

            while let current = waveInFlight {
                let currentSpanEst = current.waves * estAvgB
                let remAfterCurrentEst = (totalMergesToLearn - drained) - currentSpanEst
                let next: TrainingRun.SubmittedWaveBatch? = (remAfterCurrentEst > waveK * 4)
                    ? try submitWaveCB(remainingEst: remAfterCurrentEst)
                    : nil
                waveInFlight = next

                try gpu.waitWave(current)
                let errorFlag = gpu.errorFlag

                if errorFlag != 0 {
                    if let speculative = next {
                        waveInFlight = nil
                        if errorFlag == errNoMorePairs {
                            try gpu.waitWave(speculative)
                        } else {
                            gpu.drainWave(speculative)
                        }
                    }

                    let finalCount = min(gpu.mergesDone, totalMergesToLearn)
                    drainMerges(from: drained, to: finalCount)
                    drained = finalCount

                    if errorFlag == errNoMorePairs {
                        break
                    }

                    throw MetalBPEError.trainingKernelFailed(code: errorFlag)
                }

                let completedUpTo = min(gpu.batchDone(slot: current.slot), totalMergesToLearn)
                let delta = completedUpTo - drained

                if delta > 0 {
                    estAvgB = max(1, min(waveK, delta / max(1, current.waves)))
                    drainMerges(from: drained, to: completedUpTo)
                    drained = completedUpTo
                }

                if drained >= totalMergesToLearn {
                    if let speculative = waveInFlight {
                        waveInFlight = nil
                        try gpu.waitWave(speculative)
                    }

                    break
                }

                if waveInFlight == nil {
                    if delta == 0 {
                        throw MetalBPEError.trainingKernelFailed(code: 99)
                    }

                    waveInFlight = try submitWaveCB(remainingEst: totalMergesToLearn - drained)
                }
            }
        }

        try gpu.verifyFinalWinnersZero()

        vocab.reserveSpecials()
        return TrainResult(
            vocab: vocab,
            mergesCompleted: learnedMerges.count,
            merges: learnedMerges,
            uniqueWords: uniqueWords,
            totalWords: totalWords,
            dedupSeconds: dedupSeconds,
            gpuSeconds: gpu.gpuSeconds,
            tableSize: tableSize,
            listEntries: listEntries,
            listEntriesUsed: gpu.listEntriesUsed,
            logRecords: logRecords,
            wavesExecuted: Int(gpu.waveState.total_waves)
        )
    }
}
