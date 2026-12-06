/*
 * WordCounterPipeline.swift
 *
 * Compiled compute pipelines and per-attempt GPU state (`WordCountingAttempt`) for
 * the three-pass GPU word-counting pipeline (`Shaders/WordCounter.metal`):
 *   Pass 1  `wc_insert` + first-offset bitmap `wc_mark` -> `wc_block_sums` -> `prefix_sum`
 *   Pass 2  `wc_emit` -> `wc_len_block_sums` -> `prefix_sum`
 *   Pass 3  `wc_pack_words` -> `GPUWordLayout`
 */

import Foundation
import Metal


struct WordCounterKernels {
    let insert: MTLComputePipelineState
    let mark: MTLComputePipelineState
    let blockSums: MTLComputePipelineState
    let prefixSum: MTLComputePipelineState
    let emit: MTLComputePipelineState
    let lenBlockSums: MTLComputePipelineState
    let packWords: MTLComputePipelineState


    init(engine: Engine) throws {
        insert = try engine.pipeline("wc_insert")
        mark = try engine.pipeline("wc_mark")
        blockSums = try engine.pipeline("wc_block_sums")
        prefixSum = try engine.pipeline("prefix_sum")
        emit = try engine.pipeline("wc_emit")
        lenBlockSums = try engine.pipeline("wc_len_block_sums")
        packWords = try engine.pipeline("wc_pack_words")
    }
}


/*
 * Owns one hash-table sizing attempt (keys, counts, stats, and optional `MTLEvent`
 * chain for streamed file slices). Preserves single-encoder Pass 1 fusion for
 * in-memory runs and `MTLEvent`-serialized Pass 1 slices for streamed file runs.
 */
final class WordCountingAttempt {
    private let engine: Engine
    private let input: MTLBuffer
    private let classes: MTLBuffer
    private let kernels: WordCounterKernels
    private let slotCount: Int
    private let longWordThreshold: UInt32

    private let keys: MTLBuffer
    private let counts: MTLBuffer
    private let stats: MTLBuffer
    private let serialEvent: MTLEvent?
    private var eventTicket: UInt64 = 0
    private var inFlightCommands: [MTLCommandBuffer] = []


    init(
        engine: Engine,
        input: MTLBuffer,
        classes: MTLBuffer,
        kernels: WordCounterKernels,
        slotCount: Int,
        serializedSlices: Bool,
        longWordThreshold: Int = TrainingPipeline.defaultLongWordThreshold
    ) throws {
        self.engine = engine
        self.input = input
        self.classes = classes
        self.kernels = kernels
        self.slotCount = slotCount
        self.longWordThreshold = UInt32(max(2, longWordThreshold))
        self.keys = try engine.makeBuffer(length: slotCount * 4)
        self.counts = try engine.makeBuffer(length: slotCount * 4)
        self.stats = try engine.makeBuffer(length: 8)
        self.serialEvent = serializedSlices ? engine.device.makeEvent() : nil
    }


    /* Ensures all committed GPU slices complete before buffers are released on error paths. */
    func drainInFlightUnchecked() {
        for commandBuffer in inFlightCommands {
            commandBuffer.waitUntilCompleted()
        }

        inFlightCommands.removeAll()
        withExtendedLifetime((input, classes, keys, counts, stats)) {}
    }


    /* Waits for and validates all committed slices without emitting a layout (empty-file path). */
    func finishEmpty() throws -> GPUWordLayout {
        for commandBuffer in inFlightCommands {
            commandBuffer.waitUntilCompleted()
            try commandBuffer.checkStatus(context: "word counter")
        }

        inFlightCommands.removeAll()
        return try GPUWordLayout.empty(engine: engine, totalWords: 0)
    }


    /* Dispatches one `MTLEvent`-chained `wc_insert` slice over `rangeStart..<rangeEnd`. */
    func submitInsertSlice(byteCount: Int, rangeStart: Int, rangeEnd: Int) throws {
        var params = makeParams(byteCount: byteCount, rangeStart: rangeStart, rangeEnd: rangeEnd)
        let sliceLength = rangeEnd - rangeStart
        let insertThreads = (sliceLength + WordCounter.span - 1) / WordCounter.span

        let commandBuffer = try engine.makeCommandBuffer()

        if let event = serialEvent, eventTicket > 0 {
            commandBuffer.encodeWaitForEvent(event, value: eventTicket)
        }

        let encoder = try commandBuffer.makeComputeEncoder()
        encodeInsert(into: encoder, params: &params, threads: insertThreads)
        encoder.endEncoding()

        if let event = serialEvent {
            eventTicket += 1
            commandBuffer.encodeSignalEvent(event, value: eventTicket)
        }

        commandBuffer.commit()
        inFlightCommands.append(commandBuffer)
    }


    /* Runs a full-buffer counting attempt in one Pass-1 encoder; returns `nil` on probe overflow. */
    func runFullBuffer(length byteCount: Int) throws -> GPUWordLayout? {
        var params = makeParams(byteCount: byteCount, rangeStart: 0, rangeEnd: byteCount)
        let commandBuffer = try engine.makeCommandBuffer()
        let encoder = try commandBuffer.makeComputeEncoder()
        encodeInsert(into: encoder, params: &params, threads: (byteCount + WordCounter.span - 1) / WordCounter.span)
        return try finishOrderEmitPack(length: byteCount, openCommandBuffer: commandBuffer, openEncoder: encoder)
    }


    /* Completes ordering, length scan, and packing after streamed `wc_insert` slices; returns `nil` on overflow. */
    func finishAfterStreamedInserts(length byteCount: Int) throws -> GPUWordLayout? {
        return try finishOrderEmitPack(length: byteCount, openCommandBuffer: nil, openEncoder: nil)
    }


    /* ============================================================
     * PASS ENCODING
     * ============================================================ */

    private func makeParams(byteCount: Int, rangeStart: Int, rangeEnd: Int) -> WordCounterParams {
        return WordCounterParams(
            input_length: UInt32(byteCount),
            span: UInt32(WordCounter.span),
            table_mask: UInt32(slotCount - 1),
            max_probe: WordCounter.maxProbe,
            range_start: UInt32(rangeStart),
            range_end: UInt32(rangeEnd),
            boundary: PreTokenizer.boundaryMasks
        )
    }


    private func encodeInsert(
        into encoder: MTLComputeCommandEncoder,
        params: inout WordCounterParams,
        threads: Int
    ) {
        encoder.setComputePipelineState(kernels.insert)
        encoder.setBuffer(input, offset: 0, index: 0)
        encoder.setBuffer(classes, offset: 0, index: 1)
        encoder.setBytes(&params, length: MemoryLayout<WordCounterParams>.stride, index: 2)
        encoder.setBuffer(keys, offset: 0, index: 3)
        encoder.setBuffer(counts, offset: 0, index: 4)
        encoder.setBuffer(stats, offset: 0, index: 5)
        encoder.dispatchThreads(GPUDispatch.grid1D(threads), threadsPerThreadgroup: GPUDispatch.threadgroup256)
    }


    private func finishOrderEmitPack(
        length byteCount: Int,
        openCommandBuffer: MTLCommandBuffer?,
        openEncoder: MTLComputeCommandEncoder?
    ) throws -> GPUWordLayout? {
        let bitmapWords = (byteCount + 31) / 32
        let bitmapBlocks = (bitmapWords + WordCounter.blockWords - 1) / WordCounter.blockWords
        var params = makeParams(byteCount: byteCount, rangeStart: 0, rangeEnd: byteCount)

        let bitmap = try engine.makeBuffer(length: bitmapBlocks * WordCounter.blockWords * 4)
        let blockSums = try engine.makeBuffer(length: bitmapBlocks * 4)
        let blockPrefix = try engine.makeBuffer(length: bitmapBlocks * 4)
        let uniqueOut = try engine.makeBuffer(length: 4)

        /* Pass 1 tail: first-offset bitmap mark and bitmap block prefix sum. */
        let countCommandBuffer: MTLCommandBuffer
        let countEncoder: MTLComputeCommandEncoder

        if let existingCommand = openCommandBuffer, let existingEncoder = openEncoder {
            countCommandBuffer = existingCommand
            countEncoder = existingEncoder
        } else {
            countCommandBuffer = try engine.makeCommandBuffer()

            if let event = serialEvent, eventTicket > 0 {
                countCommandBuffer.encodeWaitForEvent(event, value: eventTicket)
            }

            countEncoder = try countCommandBuffer.makeComputeEncoder()
        }

        countEncoder.setComputePipelineState(kernels.mark)
        countEncoder.setBuffer(keys, offset: 0, index: 0)
        countEncoder.setBuffer(bitmap, offset: 0, index: 1)
        countEncoder.setBytes(&params, length: MemoryLayout<WordCounterParams>.stride, index: 2)
        countEncoder.dispatchThreads(GPUDispatch.grid1D(slotCount), threadsPerThreadgroup: GPUDispatch.threadgroup256)

        countEncoder.setComputePipelineState(kernels.blockSums)
        countEncoder.setBuffer(bitmap, offset: 0, index: 0)
        countEncoder.setBuffer(blockSums, offset: 0, index: 1)
        countEncoder.dispatchThreadgroups(GPUDispatch.grid1D(bitmapBlocks), threadsPerThreadgroup: GPUDispatch.threadgroup256)

        var bitmapScan = PrefixSumParams(num_chunks: UInt32(bitmapBlocks))
        countEncoder.setComputePipelineState(kernels.prefixSum)
        countEncoder.setBuffer(blockSums, offset: 0, index: 0)
        countEncoder.setBuffer(blockPrefix, offset: 0, index: 1)
        countEncoder.setBuffer(uniqueOut, offset: 0, index: 2)
        countEncoder.setBytes(&bitmapScan, length: MemoryLayout<PrefixSumParams>.stride, index: 3)
        countEncoder.dispatchThreadgroups(GPUDispatch.singleGroup, threadsPerThreadgroup: GPUDispatch.threadgroup256)

        countEncoder.endEncoding()
        countCommandBuffer.commit()
        inFlightCommands.append(countCommandBuffer)

        for commandBuffer in inFlightCommands {
            commandBuffer.waitUntilCompleted()
        }

        let completedCommands = inFlightCommands
        inFlightCommands.removeAll()

        for commandBuffer in completedCommands {
            try commandBuffer.checkStatus(context: "word counter")
        }

        withExtendedLifetime((bitmap, blockSums, blockPrefix, uniqueOut)) {}

        let probeOverflowed = stats.contents().load(as: UInt32.self) != 0

        if probeOverflowed {
            return nil
        }

        let uniqueCount = Int(uniqueOut.contents().load(as: UInt32.self))
        let totalWords = Int(stats.contents().load(fromByteOffset: 4, as: UInt32.self))

        if uniqueCount == 0 {
            return try GPUWordLayout.empty(engine: engine, totalWords: totalWords)
        }

        /* Pass 2: rank unique words in first-occurrence order and scan their symbol lengths. */
        let lengthBlocks = (uniqueCount + WordCounter.blockWords - 1) / WordCounter.blockWords
        let outOffsets = try engine.makeBuffer(length: uniqueCount * 4)
        let outLengths = try engine.makeBuffer(length: lengthBlocks * WordCounter.blockWords * 4) /* zero-padded for uint4 loads */
        let outCounts = try engine.makeBuffer(length: uniqueCount * 4)
        let lenBlockSums = try engine.makeBuffer(length: lengthBlocks * 4)
        let lenBlockPrefix = try engine.makeBuffer(length: lengthBlocks * 4)
        let totalSymbolsOut = try engine.makeBuffer(length: 4)
        let longCntBlockSums = try engine.makeBuffer(length: lengthBlocks * 4)
        let longCntBlockPrefix = try engine.makeBuffer(length: lengthBlocks * 4)
        let longSymBlockSums = try engine.makeBuffer(length: lengthBlocks * 4)
        let longSymBlockPrefix = try engine.makeBuffer(length: lengthBlocks * 4)
        let wLongOut = try engine.makeBuffer(length: 4)
        let nLongOut = try engine.makeBuffer(length: 4)

        let emitCommandBuffer = try engine.makeCommandBuffer()
        let emitEncoder = try emitCommandBuffer.makeComputeEncoder()

        emitEncoder.setComputePipelineState(kernels.emit)
        emitEncoder.setBuffer(input, offset: 0, index: 0)
        emitEncoder.setBuffer(classes, offset: 0, index: 1)
        emitEncoder.setBytes(&params, length: MemoryLayout<WordCounterParams>.stride, index: 2)
        emitEncoder.setBuffer(keys, offset: 0, index: 3)
        emitEncoder.setBuffer(counts, offset: 0, index: 4)
        emitEncoder.setBuffer(bitmap, offset: 0, index: 5)
        emitEncoder.setBuffer(blockPrefix, offset: 0, index: 6)
        emitEncoder.setBuffer(outOffsets, offset: 0, index: 7)
        emitEncoder.setBuffer(outLengths, offset: 0, index: 8)
        emitEncoder.setBuffer(outCounts, offset: 0, index: 9)
        emitEncoder.setBuffer(stats, offset: 0, index: 10)
        emitEncoder.dispatchThreadgroups(GPUDispatch.grid1D(bitmapBlocks), threadsPerThreadgroup: GPUDispatch.threadgroup256)

        var thresholdArg = longWordThreshold
        emitEncoder.setComputePipelineState(kernels.lenBlockSums)
        emitEncoder.setBuffer(outLengths, offset: 0, index: 0)
        emitEncoder.setBuffer(lenBlockSums, offset: 0, index: 1)
        emitEncoder.setBuffer(longCntBlockSums, offset: 0, index: 2)
        emitEncoder.setBuffer(longSymBlockSums, offset: 0, index: 3)
        emitEncoder.setBytes(&thresholdArg, length: 4, index: 4)
        emitEncoder.dispatchThreadgroups(GPUDispatch.grid1D(lengthBlocks), threadsPerThreadgroup: GPUDispatch.threadgroup256)

        var lengthScan = PrefixSumParams(num_chunks: UInt32(lengthBlocks))
        emitEncoder.setComputePipelineState(kernels.prefixSum)
        emitEncoder.setBuffer(lenBlockSums, offset: 0, index: 0)
        emitEncoder.setBuffer(lenBlockPrefix, offset: 0, index: 1)
        emitEncoder.setBuffer(totalSymbolsOut, offset: 0, index: 2)
        emitEncoder.setBytes(&lengthScan, length: MemoryLayout<PrefixSumParams>.stride, index: 3)
        emitEncoder.dispatchThreadgroups(GPUDispatch.singleGroup, threadsPerThreadgroup: GPUDispatch.threadgroup256)

        emitEncoder.setBuffer(longCntBlockSums, offset: 0, index: 0)
        emitEncoder.setBuffer(longCntBlockPrefix, offset: 0, index: 1)
        emitEncoder.setBuffer(wLongOut, offset: 0, index: 2)
        emitEncoder.setBytes(&lengthScan, length: MemoryLayout<PrefixSumParams>.stride, index: 3)
        emitEncoder.dispatchThreadgroups(GPUDispatch.singleGroup, threadsPerThreadgroup: GPUDispatch.threadgroup256)

        emitEncoder.setBuffer(longSymBlockSums, offset: 0, index: 0)
        emitEncoder.setBuffer(longSymBlockPrefix, offset: 0, index: 1)
        emitEncoder.setBuffer(nLongOut, offset: 0, index: 2)
        emitEncoder.setBytes(&lengthScan, length: MemoryLayout<PrefixSumParams>.stride, index: 3)
        emitEncoder.dispatchThreadgroups(GPUDispatch.singleGroup, threadsPerThreadgroup: GPUDispatch.threadgroup256)

        emitEncoder.endEncoding()
        emitCommandBuffer.commit()
        emitCommandBuffer.waitUntilCompleted()
        try emitCommandBuffer.checkStatus(context: "word counter")

        let emitFailed = stats.contents().load(as: UInt32.self) != 0

        if emitFailed {
            throw MetalBPEError.gpuUnavailable("wc_emit could not find a word it inserted")
        }

        /* Pass 3: pack unique words into 16-bit `wordSyms`, `uint4` `wordMeta`, and optional GPU long-word partition. */
        let dedupedLength = Int(totalSymbolsOut.contents().load(as: UInt32.self))
        let wLong = Int(wLongOut.contents().load(as: UInt32.self))
        let nLong = Int(nLongOut.contents().load(as: UInt32.self))
        try LongWordPartition.validateTaggedBounds(uniqueWords: uniqueCount, nLong: Int64(nLong))

        let wordSyms = try engine.makeBuffer(length: dedupedLength * MemoryLayout<UInt16>.stride)
        let wordMeta = try engine.makeBuffer(length: uniqueCount * 16)
        let longWidsBuf: MTLBuffer? = (wLong > 0) ? try engine.makeBuffer(length: wLong * 4) : nil
        let longStartsBuf: MTLBuffer? = (wLong > 0) ? try engine.makeBuffer(length: (wLong + 1) * 4) : nil
        var uniqueCountArg = UInt32(uniqueCount)
        var longPackParams = SIMD4<UInt32>(longWordThreshold, UInt32(wLong), UInt32(nLong), 0)

        let packCommandBuffer = try engine.makeCommandBuffer()
        let packEncoder = try packCommandBuffer.makeComputeEncoder()

        packEncoder.setComputePipelineState(kernels.packWords)
        packEncoder.setBuffer(input, offset: 0, index: 0)
        packEncoder.setBuffer(outOffsets, offset: 0, index: 1)
        packEncoder.setBuffer(outLengths, offset: 0, index: 2)
        packEncoder.setBuffer(outCounts, offset: 0, index: 3)
        packEncoder.setBuffer(lenBlockPrefix, offset: 0, index: 4)
        packEncoder.setBuffer(wordSyms, offset: 0, index: 5)
        packEncoder.setBuffer(wordMeta, offset: 0, index: 6)
        packEncoder.setBytes(&uniqueCountArg, length: 4, index: 7)
        packEncoder.setBuffer(longCntBlockPrefix, offset: 0, index: 8)
        packEncoder.setBuffer(longSymBlockPrefix, offset: 0, index: 9)
        packEncoder.setBuffer(longWidsBuf ?? outOffsets, offset: 0, index: 10)
        packEncoder.setBuffer(longStartsBuf ?? outCounts, offset: 0, index: 11)
        packEncoder.setBytes(&longPackParams, length: MemoryLayout<SIMD4<UInt32>>.stride, index: 12)
        packEncoder.dispatchThreadgroups(GPUDispatch.grid1D(lengthBlocks), threadsPerThreadgroup: GPUDispatch.threadgroup256)

        packEncoder.endEncoding()
        packCommandBuffer.commit()
        packCommandBuffer.waitUntilCompleted()
        try packCommandBuffer.checkStatus(context: "word counter")

        let partition = LongWordPartition(
            threshold: Int(longWordThreshold),
            wLong: wLong,
            nLong: nLong,
            longStarts: (wLong == 0) ? [0] : [],
            longWids: [],
            longStartsBuffer: longStartsBuf,
            longWidsBuffer: longWidsBuf
        )

        return GPUWordLayout(
            wordSyms: wordSyms,
            wordMeta: wordMeta,
            uniqueWords: uniqueCount,
            totalWords: totalWords,
            dedupedLength: dedupedLength,
            longPartition: partition
        )
    }
}
