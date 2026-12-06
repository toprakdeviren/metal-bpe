/*
 * GPUWordLayout.swift
 *
 * Distinct words packed on the GPU: 16-bit `wordSyms` and `uint4(offset, length, count, stamp)`
 * metadata in first-occurrence order.
 */

import Metal


struct GPUWordLayout {
    let wordSyms: MTLBuffer
    let wordMeta: MTLBuffer
    let uniqueWords: Int
    let totalWords: Int
    let dedupedLength: Int
    let longPartition: LongWordPartition?


    init(
        wordSyms: MTLBuffer,
        wordMeta: MTLBuffer,
        uniqueWords: Int,
        totalWords: Int,
        dedupedLength: Int,
        longPartition: LongWordPartition? = nil
    ) {
        self.wordSyms = wordSyms
        self.wordMeta = wordMeta
        self.uniqueWords = uniqueWords
        self.totalWords = totalWords
        self.dedupedLength = dedupedLength
        self.longPartition = longPartition
    }


    static func empty(engine: Engine, totalWords: Int) throws -> GPUWordLayout {
        return GPUWordLayout(
            wordSyms: try engine.makeBuffer(length: 16),
            wordMeta: try engine.makeBuffer(length: 16),
            uniqueWords: 0,
            totalWords: totalWords,
            dedupedLength: 0,
            longPartition: nil
        )
    }
}
