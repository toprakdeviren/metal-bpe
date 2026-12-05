/*
 * TrainingReadback.swift
 *
 * Production host-side readback and correctness verification on `TrainingRun`:
 * shader error flags, merge-log slicing, wavefront progress counters, and
 * post-run final-winner verification.
 */

import Foundation
import Metal


extension TrainingRun {
    private static let errStaleWinnerCount: UInt32 = 3


    var errorFlag: UInt32 {
        return buffers.errorState.contents().load(as: UInt32.self)
    }


    var nextTokenId: UInt32 {
        return buffers.iterState.contents().load(as: IterState.self).next_token_id
    }


    var mergesDone: Int {
        let count = buffers.iterState.contents().load(
            fromByteOffset: IterState.mergesDoneOffset,
            as: UInt32.self
        )
        return Int(count)
    }


    var listEntriesUsed: Int {
        let used = buffers.errorState.contents().load(
            fromByteOffset: TrainingPipeline.listTopOffset,
            as: UInt32.self
        )
        return Int(used)
    }


    func batchDone(slot: Int) -> Int {
        let byteOffset = (TrainingBuffers.wsBatchDoneOffset + (slot & 7)) * 4
        let count = buffers.waveScratch.contents().load(fromByteOffset: byteOffset, as: UInt32.self)
        return Int(count)
    }


    var waveState: WaveState {
        return buffers.waveScratch.contents().load(as: WaveState.self)
    }


    func readMerges(from start: Int, to end: Int) -> [Merge] {
        if end <= start {
            return []
        }

        let log = buffers.mergeLog.contents().bindMemory(to: UInt32.self, capacity: end * 3)
        var merges: [Merge] = []
        merges.reserveCapacity(end - start)

        for index in start..<end {
            let base = index * 3
            merges.append(Merge(pair: log[base], id: log[base + 1], count: log[base + 2]))
        }

        return merges
    }


    /*
     * Verifies that every winning pair from the final sequential merge or final
     * wavefront apply reached `pair_counts[slot] == 0`, even when training ends on
     * the exact last merge/wave of a command buffer with no subsequent wave queued.
     */
    func verifyFinalWinnersZero() throws {
        let errNow = errorFlag
        if errNow != 0 && errNow != 1 {
            throw MetalBPEError.trainingKernelFailed(code: errNow)
        }

        let n = buffers.tableSize
        let ids = buffers.pairIds.contents().bindMemory(to: UInt32.self, capacity: n)
        let cnts = buffers.pairCounts.contents().bindMemory(to: UInt32.self, capacity: n)
        let state = buffers.iterState.contents().load(as: IterState.self)

        if state.winner_slot != TrieCompiler.invalidToken {
            let slot = Int(state.winner_slot)
            if slot < n && ids[slot] == state.winner_pair && cnts[slot] != 0 {
                var code = Self.errStaleWinnerCount
                buffers.errorState.contents().copyMemory(from: &code, byteCount: 4)
                throw MetalBPEError.trainingKernelFailed(code: Self.errStaleWinnerCount)
            }
        }

        let wsPtr = buffers.waveScratch.contents()
        let ws = wsPtr.load(as: WaveState.self)
        let prevB = Int(min(ws.prev_certified_count, 64))

        if prevB > 0 {
            let prevPairs = wsPtr
                .advanced(by: TrainingBuffers.wsPrevPairsOffset * 4)
                .bindMemory(to: UInt32.self, capacity: 64)
            let prevSlots = wsPtr
                .advanced(by: TrainingBuffers.wsPrevSlotsOffset * 4)
                .bindMemory(to: UInt32.self, capacity: 64)

            for r in 0..<prevB {
                let slot = Int(prevSlots[r])
                if slot < n && ids[slot] == prevPairs[r] && cnts[slot] != 0 {
                    var code = Self.errStaleWinnerCount
                    buffers.errorState.contents().copyMemory(from: &code, byteCount: 4)
                    throw MetalBPEError.trainingKernelFailed(code: Self.errStaleWinnerCount)
                }
            }
        }
    }
}
