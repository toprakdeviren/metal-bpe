/*
 * LongWordPartition.swift
 *
 * Static threshold `T` partitioning of distinct words into dense short words
 * (`length < threshold`) and position-indexed long words (`length >= threshold`),
 * plus 31-bit tagged-index bounds validation and optional long-word GPU buffers.
 */

import Foundation
import Metal


/*
 * Partitions distinct words into dense short words (`length < threshold`) and
 * position-indexed long words (`length >= threshold`). Both `word_id` (`bit 31 == 0`)
 * and `lpos` (`LONG_WORD_TAG | lpos`, `int32_t` in `long_prv/nxt`) must fit in
 * signed non-negative 31-bit integers (`0 ... Int32.max`).
 */
struct LongWordPartition {
    static let maxTaggedIndex = Int(Int32.max)

    let threshold: Int
    let wLong: Int
    let nLong: Int
    let longStarts: [UInt32]
    let longWids: [UInt32]
    let longStartsBuffer: MTLBuffer?
    let longWidsBuffer: MTLBuffer?


    init(
        threshold: Int,
        wLong: Int,
        nLong: Int,
        longStarts: [UInt32],
        longWids: [UInt32],
        longStartsBuffer: MTLBuffer? = nil,
        longWidsBuffer: MTLBuffer? = nil
    ) {
        self.threshold = threshold
        self.wLong = wLong
        self.nLong = nLong
        self.longStarts = longStarts
        self.longWids = longWids
        self.longStartsBuffer = longStartsBuffer
        self.longWidsBuffer = longWidsBuffer
    }


    static func validateTaggedBounds(uniqueWords: Int, nLong: Int64) throws {
        if uniqueWords < 0 || uniqueWords > maxTaggedIndex {
            throw MetalBPEError.gpuUnavailable(
                "31-bit word_id limit exceeded: uniqueWords=\(uniqueWords) > \(maxTaggedIndex)"
            )
        }
        if nLong < 0 || nLong > Int64(maxTaggedIndex) {
            throw MetalBPEError.gpuUnavailable(
                "31-bit long-word slot limit exceeded: nLong=\(nLong) > \(maxTaggedIndex)"
            )
        }
    }


    static func scan(
        gpuWords: GPUWordLayout,
        threshold: Int = TrainingPipeline.defaultLongWordThreshold
    ) throws -> LongWordPartition {
        let unique = gpuWords.uniqueWords
        try validateTaggedBounds(uniqueWords: unique, nLong: 0)
        let clampedT = UInt32(max(2, threshold))

        if let cached = gpuWords.longPartition, cached.threshold == Int(clampedT) {
            try validateTaggedBounds(uniqueWords: unique, nLong: Int64(cached.nLong))
            return cached
        }

        if unique == 0 {
            return LongWordPartition(
                threshold: Int(clampedT),
                wLong: 0,
                nLong: 0,
                longStarts: [0],
                longWids: []
            )
        }

        let metaPtr = gpuWords.wordMeta.contents().bindMemory(to: UInt32.self, capacity: unique * 4)
        var wids: [UInt32] = []
        var starts: [UInt32] = [0]
        var cur64: Int64 = 0

        for wi in 0..<unique {
            let len = metaPtr[wi * 4 + 1]
            if len >= clampedT {
                cur64 += Int64(len)
                try validateTaggedBounds(uniqueWords: unique, nLong: cur64)
                wids.append(UInt32(wi))
                starts.append(UInt32(cur64))
            }
        }

        return LongWordPartition(
            threshold: Int(clampedT),
            wLong: wids.count,
            nLong: Int(cur64),
            longStarts: starts,
            longWids: wids
        )
    }
}


/* Allocated only when `partition.nLong > 0` (`0 B` when a corpus has no words with `length >= T`). */
final class LongWordBuffers {
    let wLong: Int
    let nLong: Int
    let accCap: Int
    let longSym: MTLBuffer
    let longPrv: MTLBuffer
    let longNxt: MTLBuffer
    let longWord: MTLBuffer
    let longMark: MTLBuffer
    let longAccPos: MTLBuffer
    let longAccRank: MTLBuffer
    let longState: MTLBuffer
    let longStarts: MTLBuffer
    let longWids: MTLBuffer
    var isInitialized = false


    init(engine: Engine, partition: LongWordPartition, accCapOverride: Int? = nil) throws {
        precondition(partition.nLong > 0 && partition.wLong > 0)
        try LongWordPartition.validateTaggedBounds(
            uniqueWords: partition.wLong,
            nLong: Int64(partition.nLong)
        )

        self.wLong = partition.wLong
        self.nLong = partition.nLong
        self.accCap = accCapOverride.map { max(1, $0) } ?? max(16, partition.nLong / 2 + 16)

        self.longSym     = try engine.makeBuffer(length: partition.nLong * 2)
        self.longPrv     = try engine.makeBuffer(length: partition.nLong * 4)
        self.longNxt     = try engine.makeBuffer(length: partition.nLong * 4)
        self.longWord    = try engine.makeBuffer(length: partition.nLong * 4)
        self.longMark    = try engine.makeBuffer(length: partition.nLong * 4)
        self.longAccPos  = try engine.makeBuffer(length: accCap * 4)
        self.longAccRank = try engine.makeBuffer(length: accCap)

        let initState = LongWordState(
            acc_0: 0,
            acc_1: 0,
            acc_cap: UInt32(accCap),
            n_long: UInt32(partition.nLong)
        )
        self.longState  = try engine.makeBuffer(bytes: [initState])
        self.longStarts = try partition.longStartsBuffer ?? engine.makeBuffer(bytes: partition.longStarts)
        self.longWids   = try partition.longWidsBuffer ?? engine.makeBuffer(bytes: partition.longWids)
    }
}
