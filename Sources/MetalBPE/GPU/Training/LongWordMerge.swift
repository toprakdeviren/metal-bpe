/*
 * LongWordMerge.swift
 *
 * Position-indexed hybrid long-word compute dispatches (`Shaders/LongWord.metal`):
 * one-time linked-list initialization (`bpe_long_init`) and three-phase parallel
 * apply for both sequential and wavefront merges (`B1` mark/accept -> `B2` -> `B3`).
 */

import Metal


extension TrainingPipeline {
    static func encodeInitLongIfNeeded(_ encoder: MTLComputeCommandEncoder, _ context: Context) {
        guard let lb = context.buffers.longBuffers, !lb.isInitialized else { return }
        lb.isInitialized = true

        var wLongArg = UInt32(lb.wLong)
        var nLongArg = UInt32(lb.nLong)
        encoder.setComputePipelineState(context.kernels.longInit)
        encoder.setBuffer(context.wordSyms, offset: 0, index: 0)
        encoder.setBuffer(context.wordMeta, offset: 0, index: 1)
        encoder.setBuffer(lb.longStarts, offset: 0, index: 2)
        encoder.setBuffer(lb.longWids, offset: 0, index: 3)
        encoder.setBytes(&wLongArg, length: 4, index: 4)
        encoder.setBytes(&nLongArg, length: 4, index: 5)
        encoder.setBuffer(context.buffers.indirectDispatch, offset: 0, index: 6)
        encoder.setBuffer(lb.longSym, offset: 0, index: 19)
        encoder.setBuffer(lb.longPrv, offset: 0, index: 20)
        encoder.setBuffer(lb.longNxt, offset: 0, index: 21)
        encoder.setBuffer(lb.longWord, offset: 0, index: 22)
        encoder.setBuffer(lb.longMark, offset: 0, index: 23)
        encoder.setBuffer(lb.longState, offset: 0, index: 25)
        encoder.dispatchThreads(
            GPUDispatch.roundedGrid(lb.nLong),
            threadsPerThreadgroup: GPUDispatch.threadgroup256
        )
    }


    static func encodeLongSequentialApply(_ encoder: MTLComputeCommandEncoder, _ context: Context) {
        let kernels = context.kernels
        let indirect = context.buffers.indirectDispatch

        encoder.setComputePipelineState(kernels.longApplyWords)
        encoder.dispatchThreadgroups(
            indirectBuffer: indirect,
            indirectBufferOffset: 0,
            threadsPerThreadgroup: GPUDispatch.threadgroup256
        )
        encoder.setComputePipelineState(kernels.longApplyB2)
        encoder.dispatchThreadgroups(
            indirectBuffer: indirect,
            indirectBufferOffset: indirectLongB2Offset,
            threadsPerThreadgroup: GPUDispatch.threadgroup256
        )
        encoder.setComputePipelineState(kernels.longApplyB3)
        encoder.dispatchThreadgroups(
            indirectBuffer: indirect,
            indirectBufferOffset: indirectLongB3Offset,
            threadsPerThreadgroup: GPUDispatch.threadgroup256
        )
    }


    static func encodeLongWaveApply(_ encoder: MTLComputeCommandEncoder, _ context: Context) {
        let kernels = context.kernels
        let indirect = context.buffers.indirectDispatch

        encoder.setComputePipelineState(kernels.longWaveApply)
        encoder.dispatchThreadgroups(
            indirectBuffer: indirect,
            indirectBufferOffset: 0,
            threadsPerThreadgroup: GPUDispatch.threadgroup256
        )
        encoder.setComputePipelineState(kernels.longWaveApplyB2)
        encoder.dispatchThreadgroups(
            indirectBuffer: indirect,
            indirectBufferOffset: indirectLongB2Offset,
            threadsPerThreadgroup: GPUDispatch.threadgroup256
        )
        encoder.setComputePipelineState(kernels.longWaveApplyB3)
        encoder.dispatchThreadgroups(
            indirectBuffer: indirect,
            indirectBufferOffset: indirectLongB3Offset,
            threadsPerThreadgroup: GPUDispatch.threadgroup256
        )
    }
}
