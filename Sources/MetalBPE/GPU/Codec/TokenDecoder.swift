/*
 * TokenDecoder.swift
 *
 * GPU token-stream decoding (`Shaders/Codec.metal`): expands token ids into exact
 * contiguous bytes from flat CSR vocabulary buffers in double-buffered passes.
 *
 *   SETUP     pipeline lookup, vocabulary upload, and pass-size bounding
 *   DECODING  single-pass and double-buffered multi-pass GPU scatter
 */

import Foundation
import Metal


final class TokenDecoder {
    private static let blockTokens = 1024
    private static let targetPassBytes = 16 << 20
    private static let maxPassTokens = 1 << 20
    private static let byteBudgetThreshold = 64

    let engine: Engine
    private let blockSums: MTLComputePipelineState
    private let prefixSum: MTLComputePipelineState
    private let scatter: MTLComputePipelineState
    private let vocabBytes: MTLBuffer
    private let vocabOffsets: MTLBuffer
    private let vocabOffsetsHost: [UInt32]
    private let vocabSize: UInt32
    private let maxEntryLength: Int
    private let passTokens: Int
    private let useByteBudget: Bool
    private let slots: [Slot]


    private final class Slot {
        var ids: MTLBuffer?
        var blockSums: MTLBuffer?
        var blockPrefix: MTLBuffer?
        var output: MTLBuffer?
        let totalBytes: MTLBuffer

        init(engine: Engine) throws {
            totalBytes = try engine.makeBuffer(length: 16)
        }

        var byteCount: Int {
            return Int(totalBytes.contents().load(as: UInt32.self))
        }
    }


    /* ============================================================
     * SETUP
     * ============================================================ */

    init(engine: Engine, vocab: Vocab, passTokens: Int? = nil) throws {
        self.engine = engine
        self.blockSums = try engine.pipeline("decode_block_sums")
        self.prefixSum = try engine.pipeline("prefix_sum")
        self.scatter = try engine.pipeline("decode_scatter")
        self.vocabBytes = try engine.makeBuffer(bytes: vocab.bytes)
        self.vocabOffsets = try engine.makeBuffer(bytes: vocab.offsets)
        self.vocabSize = UInt32(vocab.size)

        let longestEntry = max(1, vocab.maxEntryLength)
        self.maxEntryLength = longestEntry
        if let explicitPassTokens = passTokens {
            self.useByteBudget = false
            self.vocabOffsetsHost = []
            self.passTokens = max(1, explicitPassTokens)
        } else if longestEntry > Self.byteBudgetThreshold {
            self.useByteBudget = true
            self.vocabOffsetsHost = vocab.offsets
            self.passTokens = Self.maxPassTokens
        } else {
            self.useByteBudget = false
            self.vocabOffsetsHost = []
            self.passTokens = min(Self.maxPassTokens, max(1, Self.targetPassBytes / longestEntry))
        }
        self.slots = [try Slot(engine: engine), try Slot(engine: engine)]
    }


    /* ============================================================
     * DECODING
     * ============================================================ */

    func decode(
        ids: [UInt32],
        onSubmitted: ((MTLCommandBuffer) -> Void)? = nil,
        validateCommandBuffer: ((MTLCommandBuffer) throws -> Void)? = nil
    ) throws -> [UInt8] {
        if ids.isEmpty {
            return []
        }

        let validate = validateCommandBuffer ?? check

        return try ids.withUnsafeBufferPointer { idBuffer in
            let totalIds = idBuffer.count
            let base = idBuffer.baseAddress!

            if !useByteBudget && totalIds <= passTokens {
                let slot = slots[0]
                let commandBuffer = try submitPass(
                    slot: slot,
                    from: base,
                    count: totalIds,
                    outputBytes: totalIds * maxEntryLength
                )
                onSubmitted?(commandBuffer)
                commandBuffer.waitUntilCompleted()
                try validate(commandBuffer)

                let decodedCount = slot.byteCount

                if decodedCount == 0 {
                    return []
                }

                let outPtr = slot.output!.contents().bindMemory(to: UInt8.self, capacity: decodedCount)
                return Array(UnsafeBufferPointer(start: outPtr, count: decodedCount))
            }

            var out: [UInt8] = []
            out.reserveCapacity(totalIds * 4)

            var pending: (slot: Slot, commandBuffer: MTLCommandBuffer)?
            var currentSlot = 0
            var offset = 0

            defer {
                pending?.commandBuffer.waitUntilCompleted()
            }

            func finish(_ completed: (slot: Slot, commandBuffer: MTLCommandBuffer)) throws {
                completed.commandBuffer.waitUntilCompleted()
                try validate(completed.commandBuffer)

                let decodedCount = completed.slot.byteCount

                if decodedCount > 0 {
                    let outPtr = completed.slot.output!.contents().bindMemory(to: UInt8.self, capacity: decodedCount)
                    out.append(contentsOf: UnsafeBufferPointer(start: outPtr, count: decodedCount))
                }
            }

            let vocabLimit = UInt32(vocabSize)

            while offset < totalIds {
                let sliceCount: Int
                let sliceOutputBytes: Int

                if useByteBudget {
                    let maxCount = min(passTokens, totalIds - offset)
                    var count = 0
                    var bytes = 0
                    vocabOffsetsHost.withUnsafeBufferPointer { offsetsPtr in
                        while count < maxCount {
                            let tid = base[offset + count]
                            let len = (tid < vocabLimit)
                                ? Int(offsetsPtr[Int(tid) + 1] &- offsetsPtr[Int(tid)])
                                : 0
                            if count > 0 && bytes + len > Self.targetPassBytes {
                                break
                            }
                            bytes += len
                            count += 1
                        }
                    }
                    sliceCount = count
                    sliceOutputBytes = max(1, bytes)
                } else {
                    sliceCount = min(passTokens, totalIds - offset)
                    sliceOutputBytes = sliceCount * maxEntryLength
                }

                let slot = slots[currentSlot]
                let commandBuffer = try submitPass(
                    slot: slot,
                    from: base.advanced(by: offset),
                    count: sliceCount,
                    outputBytes: sliceOutputBytes
                )
                onSubmitted?(commandBuffer)

                let previous = pending
                pending = (slot, commandBuffer)

                if let previous {
                    try finish(previous)
                }

                currentSlot ^= 1
                offset += sliceCount
            }

            if let last = pending {
                pending = nil
                try finish(last)
            }

            return out
        }
    }


    private func submitPass(
        slot: Slot,
        from source: UnsafePointer<UInt32>,
        count: Int,
        outputBytes: Int
    ) throws -> MTLCommandBuffer {
        let blockCount = (count + Self.blockTokens - 1) / Self.blockTokens

        try engine.growBuffer(&slot.ids, to: count * 4, minimum: 4096, tailPadding: 0)
            .contents()
            .copyMemory(from: source, byteCount: count * 4)
        try engine.growBuffer(&slot.blockSums, to: blockCount * 4, minimum: 4096, tailPadding: 0)
        try engine.growBuffer(&slot.blockPrefix, to: blockCount * 4, minimum: 4096, tailPadding: 0)
        try engine.growBuffer(&slot.output, to: outputBytes, minimum: 4096, tailPadding: 0)
        slot.totalBytes.contents().storeBytes(of: UInt32(0), as: UInt32.self)

        let commandBuffer = try engine.makeCommandBuffer()
        let encoder = try commandBuffer.makeComputeEncoder()

        var tokenCountArg = UInt32(count)
        var vocabSizeArg = vocabSize
        var scanParams = PrefixSumParams(num_chunks: UInt32(blockCount))
        let blockGrid = GPUDispatch.grid1D(blockCount)

        encoder.setComputePipelineState(blockSums)
        encoder.setBuffer(slot.ids, offset: 0, index: 0)
        encoder.setBuffer(vocabOffsets, offset: 0, index: 1)
        encoder.setBuffer(slot.blockSums, offset: 0, index: 2)
        encoder.setBytes(&tokenCountArg, length: 4, index: 3)
        encoder.setBytes(&vocabSizeArg, length: 4, index: 4)
        encoder.dispatchThreadgroups(blockGrid, threadsPerThreadgroup: GPUDispatch.threadgroup256)

        encoder.setComputePipelineState(prefixSum)
        encoder.setBuffer(slot.blockSums, offset: 0, index: 0)
        encoder.setBuffer(slot.blockPrefix, offset: 0, index: 1)
        encoder.setBuffer(slot.totalBytes, offset: 0, index: 2)
        encoder.setBytes(&scanParams, length: MemoryLayout<PrefixSumParams>.stride, index: 3)
        encoder.dispatchThreadgroups(
            GPUDispatch.singleGroup,
            threadsPerThreadgroup: GPUDispatch.threadgroup256
        )

        encoder.setComputePipelineState(scatter)
        encoder.setBuffer(slot.ids, offset: 0, index: 0)
        encoder.setBuffer(vocabBytes, offset: 0, index: 1)
        encoder.setBuffer(vocabOffsets, offset: 0, index: 2)
        encoder.setBuffer(slot.blockPrefix, offset: 0, index: 3)
        encoder.setBuffer(slot.output, offset: 0, index: 4)
        encoder.setBytes(&tokenCountArg, length: 4, index: 5)
        encoder.setBytes(&vocabSizeArg, length: 4, index: 6)
        encoder.dispatchThreadgroups(blockGrid, threadsPerThreadgroup: GPUDispatch.threadgroup256)

        encoder.endEncoding()
        commandBuffer.commit()
        return commandBuffer
    }


    /*
     * Synchronous zero-copy GPU-to-GPU decode:
     *   - Reads `UInt32` token ids directly from `ids` (`.shared` or `.private`, same `MTLDevice`).
     *   - Computes exact decoded byte length on the GPU and scatters into a newly allocated,
     *     caller-owned `.shared` `MTLBuffer` (never mutated by subsequent calls).
     *   - Returns only after GPU completion so the output buffer is immediately readable.
     */
    func decode(
        metalBuffer ids: MTLBuffer,
        tokenCount: Int
    ) throws -> (bytes: MTLBuffer, byteCount: Int) {
        if ids.device !== engine.device {
            throw MetalBPEError.gpuUnavailable("ids MTLBuffer belongs to a different Metal device")
        }
        if tokenCount < 0 || tokenCount * 4 > ids.length {
            throw MetalBPEError.inputTooLarge(tokenCount)
        }
        if tokenCount == 0 {
            return (try engine.makeBuffer(length: 16), 0)
        }

        let slot = slots[0]
        let blockCount = (tokenCount + Self.blockTokens - 1) / Self.blockTokens
        try engine.growBuffer(&slot.blockSums, to: blockCount * 4, minimum: 4096, tailPadding: 0)
        try engine.growBuffer(&slot.blockPrefix, to: blockCount * 4, minimum: 4096, tailPadding: 0)
        slot.totalBytes.contents().storeBytes(of: UInt32(0), as: UInt32.self)

        var tokenCountArg = UInt32(tokenCount)
        var vocabSizeArg = vocabSize
        var scanParams = PrefixSumParams(num_chunks: UInt32(blockCount))
        let blockGrid = GPUDispatch.grid1D(blockCount)

        // Pass 1: compute block byte sums and exact total decoded byte count directly from `ids`.
        let scanCB = try engine.makeCommandBuffer()
        let scanEnc = try scanCB.makeComputeEncoder()
        scanEnc.setComputePipelineState(blockSums)
        scanEnc.setBuffer(ids, offset: 0, index: 0)
        scanEnc.setBuffer(vocabOffsets, offset: 0, index: 1)
        scanEnc.setBuffer(slot.blockSums, offset: 0, index: 2)
        scanEnc.setBytes(&tokenCountArg, length: 4, index: 3)
        scanEnc.setBytes(&vocabSizeArg, length: 4, index: 4)
        scanEnc.dispatchThreadgroups(blockGrid, threadsPerThreadgroup: GPUDispatch.threadgroup256)

        scanEnc.setComputePipelineState(prefixSum)
        scanEnc.setBuffer(slot.blockSums, offset: 0, index: 0)
        scanEnc.setBuffer(slot.blockPrefix, offset: 0, index: 1)
        scanEnc.setBuffer(slot.totalBytes, offset: 0, index: 2)
        scanEnc.setBytes(&scanParams, length: MemoryLayout<PrefixSumParams>.stride, index: 3)
        scanEnc.dispatchThreadgroups(GPUDispatch.singleGroup, threadsPerThreadgroup: GPUDispatch.threadgroup256)
        scanEnc.endEncoding()
        scanCB.commit()
        scanCB.waitUntilCompleted()
        try check(scanCB)

        let decodedBytes = slot.byteCount
        let outputBuffer = try engine.makeBuffer(length: max(16, decodedBytes))
        if decodedBytes == 0 {
            return (outputBuffer, 0)
        }

        // Pass 2: scatter decoded bytes directly into the exact-sized `outputBuffer`.
        let scatterCB = try engine.makeCommandBuffer()
        let scatterEnc = try scatterCB.makeComputeEncoder()
        scatterEnc.setComputePipelineState(scatter)
        scatterEnc.setBuffer(ids, offset: 0, index: 0)
        scatterEnc.setBuffer(vocabBytes, offset: 0, index: 1)
        scatterEnc.setBuffer(vocabOffsets, offset: 0, index: 2)
        scatterEnc.setBuffer(slot.blockPrefix, offset: 0, index: 3)
        scatterEnc.setBuffer(outputBuffer, offset: 0, index: 4)
        scatterEnc.setBytes(&tokenCountArg, length: 4, index: 5)
        scatterEnc.setBytes(&vocabSizeArg, length: 4, index: 6)
        scatterEnc.dispatchThreadgroups(blockGrid, threadsPerThreadgroup: GPUDispatch.threadgroup256)
        scatterEnc.endEncoding()
        scatterCB.commit()
        scatterCB.waitUntilCompleted()
        try check(scatterCB)

        return (outputBuffer, decodedBytes)
    }


    private func check(_ commandBuffer: MTLCommandBuffer) throws {
        try commandBuffer.checkStatus(context: "decode")
    }
}
