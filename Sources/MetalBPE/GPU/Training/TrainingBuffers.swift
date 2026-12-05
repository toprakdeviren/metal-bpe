/*
 * TrainingBuffers.swift
 *
 * Per-attempt GPU buffer ownership and memory layout for BPE training:
 * pair table, word-list arena, SoA append log, wavefront scratch, indirect dispatch,
 * and optional hybrid long-word buffers.
 */

import Foundation
import Metal


final class TrainingBuffers {
    static let maxListEntries    = 1 << 29
    static let maxLogRecords     = 1 << 26
    static let m0ScratchBytes    = 3 * 65_536 * 4 /* 768 KB: bp_counts + bp_lens + bp_slots */
    static let waveScratchWords  = 65_536         /* 256 KB dedicated wavefront state & sketch */
    static let wsCandsOffset     = 16
    static let wsPrevPairsOffset = 528
    static let wsPrevSlotsOffset = 592
    static let wsLeftMinXOffset  = 17_168
    static let wsLeftMinXWords   = 16_384         /* 64 * 256 buckets initialized to 0xFFFFFFFF */
    static let wsBatchDoneOffset = 49_936

    let tableSize: Int
    let tableMask: UInt32
    let slotsPerBlock: UInt32
    let listCap: UInt32
    let logCap: UInt32
    let waveK: Int

    let pairCounts: MTLBuffer
    let pairIds: MTLBuffer
    let listInfo: MTLBuffer
    let listArena: MTLBuffer
    let appendLog: MTLBuffer
    let m0Scratch: MTLBuffer   /* aliases `appendLog` (0 B extra) unless `logRecords` is squeezed */
    let wordClaim: MTLBuffer   /* per-word `(wave_id << 8) | (255 - rank)` ownership claims */
    let waveScratch: MTLBuffer /* dedicated 256 KB wavefront state, candidates, and sketch */
    let newLists: MTLBuffer
    let blockMax: MTLBuffer
    let blockMaxSnap: MTLBuffer
    let dirtyBlocks: MTLBuffer
    let errorState: MTLBuffer
    let indirectDispatch: MTLBuffer
    let iterState: MTLBuffer
    let mergeLog: MTLBuffer
    let stepParams: MTLBuffer
    let longBuffers: LongWordBuffers?


    static func initialListEntries(uniqueWords: Int, wLong: Int = 0, nLong: Int = 0) -> Int {
        if nLong == 0 {
            return max(1 << 22, min(maxListEntries, uniqueWords * 24))
        }
        let shortWords = max(0, uniqueWords - wLong)
        return max(1 << 22, min(maxListEntries, shortWords * 24 + nLong * 3))
    }


    static func initialLogRecords(uniqueWords: Int, wLong: Int = 0, nLong: Int = 0) -> Int {
        if nLong == 0 {
            return max(1 << 18, min(maxLogRecords, uniqueWords))
        }
        let shortWords = max(0, uniqueWords - wLong)
        return max(1 << 18, min(maxLogRecords, shortWords + nLong / 2))
    }


    init(
        engine: Engine,
        uniqueWords: Int,
        tableSize: Int,
        maxBatchSize: Int,
        listEntries: Int,
        logRecords: Int,
        waveK: Int = TrainingPipeline.defaultWaveK,
        partition: LongWordPartition? = nil,
        accCapOverride: Int? = nil
    ) throws {
        precondition(
            TrainingPipeline.blockCount >= 256 && TrainingPipeline.blockCount % 32 == 0,
            "blockCount must be >= 256 and a multiple of 32"
        )
        precondition(
            tableSize >= TrainingPipeline.blockCount && (tableSize & (tableSize - 1)) == 0,
            "tableSize must be a power of two >= blockCount"
        )
        try LongWordPartition.validateTaggedBounds(
            uniqueWords: uniqueWords,
            nLong: Int64(partition?.nLong ?? 0)
        )

        let clampedK = max(1, min(64, waveK))
        self.tableSize = tableSize
        self.tableMask = UInt32(tableSize - 1)
        self.slotsPerBlock = UInt32(tableSize / TrainingPipeline.blockCount)
        self.listCap = UInt32(listEntries)
        self.logCap = UInt32(logRecords)
        self.waveK = clampedK

        self.pairCounts = try engine.makeBuffer(length: tableSize * 4)
        self.pairIds = try engine.makeBuffer(length: tableSize * 4)
        self.listInfo = try engine.makeBuffer(length: tableSize * 8)
        self.listArena = try engine.makeBuffer(length: listEntries * 4)

        let logBuf = try engine.makeBuffer(length: logRecords * 12)
        self.appendLog = logBuf
        self.m0Scratch = (logBuf.length >= Self.m0ScratchBytes)
            ? logBuf
            : try engine.makeBuffer(length: Self.m0ScratchBytes)

        let claimBytes = max(16, uniqueWords * 4)
        let scratchBytes = Self.waveScratchWords * 4
        let claimBuf = try engine.makeBuffer(length: claimBytes)
        let wsBuf = try engine.makeBuffer(length: scratchBytes)
        memset(claimBuf.contents(), 0, claimBytes)
        memset(wsBuf.contents(), 0, scratchBytes)
        memset(
            wsBuf.contents().advanced(by: Self.wsLeftMinXOffset * 4),
            0xFF,
            Self.wsLeftMinXWords * 4
        )
        self.wordClaim = claimBuf
        self.waveScratch = wsBuf

        self.newLists = try engine.makeBuffer(length: logRecords * 4)
        self.blockMax = try engine.makeBuffer(length: TrainingPipeline.blockCount * 8)
        self.blockMaxSnap = try engine.makeBuffer(length: TrainingPipeline.blockCount * 8)
        self.dirtyBlocks = try engine.makeBuffer(length: TrainingPipeline.blockCount * 4)
        self.errorState = try engine.makeBuffer(length: TrainingPipeline.errorStateBytes)

        let indirectBuf = try engine.makeBuffer(length: 72)
        memset(indirectBuf.contents(), 0, 72)
        let indPtr = indirectBuf.contents().bindMemory(to: UInt32.self, capacity: 18)
        indPtr[13] = 1; indPtr[14] = 1 /* indirect long B2 grid `(0, 1, 1)` */
        indPtr[16] = 1; indPtr[17] = 1 /* indirect long B3 grid `(0, 1, 1)` */
        self.indirectDispatch = indirectBuf

        self.iterState = try engine.makeBuffer(length: MemoryLayout<IterState>.stride)
        self.mergeLog = try engine.makeBuffer(length: max(1, maxBatchSize) * 3 * 4)

        if let part = partition, part.nLong > 0 {
            self.longBuffers = try LongWordBuffers(
                engine: engine,
                partition: part,
                accCapOverride: accCapOverride
            )
        } else {
            self.longBuffers = nil
        }

        let params = StepParams(
            table_mask: self.tableMask,
            slots_per_block: self.slotsPerBlock,
            block_count: UInt32(TrainingPipeline.blockCount),
            list_cap: self.listCap,
            log_cap: self.logCap,
            wave_k: UInt32(clampedK)
        )
        self.stepParams = try engine.makeBuffer(bytes: [params])
    }
}
