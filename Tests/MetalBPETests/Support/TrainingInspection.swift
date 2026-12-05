/*
 * TrainingInspection.swift
 *
 * Test-only GPU state inspection helpers on `TrainingRun` for oracle comparison
 * in `WavefrontTests` and `LongWordHybridTests`.
 */

import Foundation
import Metal
@testable import MetalBPE


extension TrainingRun {
    func readWaveCandidates() -> [WaveCand] {
        let count = Int(waveState.cand_count)
        if count <= 0 {
            return []
        }

        let base = buffers.waveScratch.contents()
            .advanced(by: TrainingBuffers.wsCandsOffset * 4)
            .bindMemory(to: WaveCand.self, capacity: count)
        return Array(UnsafeBufferPointer(start: base, count: count))
    }


    func extractNonZeroPairCounts() -> [UInt32: UInt32] {
        let n = buffers.tableSize
        let ids = buffers.pairIds.contents().bindMemory(to: UInt32.self, capacity: n)
        let cnts = buffers.pairCounts.contents().bindMemory(to: UInt32.self, capacity: n)
        var dict: [UInt32: UInt32] = [:]
        for s in 0..<n {
            let pid = ids[s]
            let cnt = cnts[s]
            if pid != TrieCompiler.invalidToken && cnt > 0 {
                dict[pid] = cnt
            }
        }
        return dict
    }


    func extractLiveWords() -> [[UInt16]] {
        let unique = context.uniqueWords
        let meta = context.wordMeta.contents().bindMemory(to: UInt32.self, capacity: max(1, unique * 4))
        let syms = context.wordSyms.contents().bindMemory(
            to: UInt16.self,
            capacity: max(1, context.wordSyms.length / 2)
        )
        let lSym = buffers.longBuffers.map { $0.longSym.contents().bindMemory(to: UInt16.self, capacity: $0.nLong) }
        let lNxt = buffers.longBuffers.map { $0.longNxt.contents().bindMemory(to: Int32.self, capacity: $0.nLong) }

        var out: [[UInt16]] = []
        out.reserveCapacity(unique)
        for wi in 0..<unique {
            let off = Int(meta[wi * 4 + 0])
            let len = Int(meta[wi * 4 + 1])
            let stp = meta[wi * 4 + 3]
            if (stp & 0x8000_0000) != 0, let ls = lSym, let ln = lNxt {
                if len == 0 {
                    out.append([])
                    continue
                }
                var arr: [UInt16] = []
                var p = Int(stp & 0x7FFF_FFFF)
                while p >= 0 {
                    arr.append(ls[p])
                    p = Int(ln[p])
                }
                out.append(arr)
            } else {
                var arr: [UInt16] = []
                arr.reserveCapacity(len)
                for k in 0..<len {
                    arr.append(syms[off + k])
                }
                out.append(arr)
            }
        }
        return out
    }
}


extension Trainer {
    static func train(
        contentsOf url: URL,
        maxBytes: Int? = nil,
        targetVocabSize: Int,
        batchSize: Int = 1024,
        engine: Engine,
        listEntries: Int? = nil,
        logRecords: Int? = nil,
        tableSizeOverride: Int? = nil,
        waveK: Int = TrainingPipeline.defaultWaveK,
        waveStartMerge: Int = TrainingPipeline.defaultWaveStartMerge,
        longWordThreshold: Int = TrainingPipeline.defaultLongWordThreshold
    ) throws -> TrainResult {
        let config = TrainingConfiguration(
            targetVocabSize: targetVocabSize,
            batchSize: batchSize,
            listEntries: listEntries,
            logRecords: logRecords,
            tableSizeOverride: tableSizeOverride,
            waveK: waveK,
            waveStartMerge: waveStartMerge,
            longWordThreshold: longWordThreshold
        )
        return try train(contentsOf: url, maxBytes: maxBytes, configuration: config, engine: engine)
    }


    static func train(
        bytes: [UInt8],
        targetVocabSize: Int,
        batchSize: Int = 1024,
        engine: Engine,
        listEntries: Int? = nil,
        logRecords: Int? = nil,
        tableSizeOverride: Int? = nil,
        waveK: Int = TrainingPipeline.defaultWaveK,
        waveStartMerge: Int = TrainingPipeline.defaultWaveStartMerge,
        longWordThreshold: Int = TrainingPipeline.defaultLongWordThreshold
    ) throws -> TrainResult {
        let config = TrainingConfiguration(
            targetVocabSize: targetVocabSize,
            batchSize: batchSize,
            listEntries: listEntries,
            logRecords: logRecords,
            tableSizeOverride: tableSizeOverride,
            waveK: waveK,
            waveStartMerge: waveStartMerge,
            longWordThreshold: longWordThreshold
        )
        return try train(bytes: bytes, configuration: config, engine: engine)
    }


    static func train(
        gpuWords initial: GPUWordLayout,
        rebuildWords: () throws -> GPUWordLayout,
        targetVocabSize: Int,
        batchSize: Int = 1024,
        engine: Engine,
        listEntries: Int? = nil,
        logRecords: Int? = nil,
        tableSizeOverride: Int? = nil,
        waveK: Int = TrainingPipeline.defaultWaveK,
        waveStartMerge: Int = TrainingPipeline.defaultWaveStartMerge,
        longWordThreshold: Int = TrainingPipeline.defaultLongWordThreshold,
        dedupSeconds: Double = 0,
        configureRun: ((TrainingRun) -> Void)? = nil
    ) throws -> TrainResult {
        let config = TrainingConfiguration(
            targetVocabSize: targetVocabSize,
            batchSize: batchSize,
            listEntries: listEntries,
            logRecords: logRecords,
            tableSizeOverride: tableSizeOverride,
            waveK: waveK,
            waveStartMerge: waveStartMerge,
            longWordThreshold: longWordThreshold
        )
        return try train(
            gpuWords: initial,
            rebuildWords: rebuildWords,
            configuration: config,
            engine: engine,
            dedupSeconds: dedupSeconds,
            configureRun: configureRun
        )
    }
}
