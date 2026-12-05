/*
 * SequentialMerge.swift
 *
 * Sequential single-merge batch encoding (`Shaders/Merge.metal`):
 * `bpe_refresh_max` -> `bpe_select_walk` -> `bpe_apply_words` (or hybrid long-word apply),
 * plus standalone single-step encoders used by `ProfileTests`.
 */

import Metal


extension TrainingPipeline {
    /* Encodes `batchMerges` sequential merges into `encoder`, using direct Merge-0 at merge 0. */
    static func encodeBatch(
        encoder: MTLComputeCommandEncoder,
        context: Context,
        batchMerges: Int,
        baseMergeIndex: Int,
        forceRebuild: Bool,
        rebuildPeriod: Int = rebuildPeriod,
        allowPeriodicRebuild: Bool = true
    ) {
        let kernels = context.kernels
        let indirect = context.buffers.indirectDispatch
        let hasLong = (context.buffers.longBuffers != nil)
        var buffersBound = false

        for step in 0..<batchMerges {
            let mergeIndex = baseMergeIndex + step
            let needsRebuild = (allowPeriodicRebuild && (mergeIndex % rebuildPeriod == 0))
                || (forceRebuild && step == 0)

            if needsRebuild {
                if mergeIndex == 0 {
                    encodeMerge0Direct(encoder, context, freshBuffers: true)
                } else {
                    encodeRebuild(encoder, context, freshBuffers: false)
                }
                buffersBound = false
            }

            if !buffersBound {
                bindStepBuffers(encoder, context)
                buffersBound = true
            }

            encoder.setComputePipelineState(kernels.refreshMax)
            encoder.dispatchThreadgroups(
                indirectBuffer: indirect,
                indirectBufferOffset: refreshIndirectOffset,
                threadsPerThreadgroup: GPUDispatch.threadgroup256
            )

            encoder.setComputePipelineState(kernels.selectWalk)
            encoder.dispatchThreadgroups(selectGrid, threadsPerThreadgroup: GPUDispatch.threadgroup256)

            if hasLong {
                encodeLongSequentialApply(encoder, context)
            } else {
                encoder.setComputePipelineState(kernels.applyWords)
                encoder.dispatchThreadgroups(
                    indirectBuffer: indirect,
                    indirectBufferOffset: 0,
                    threadsPerThreadgroup: GPUDispatch.threadgroup256
                )
            }
        }
    }


    /* Standalone single-step encoders used by `ProfileTests`. */
    static func encodeRefreshMax(_ encoder: MTLComputeCommandEncoder, _ context: Context) {
        bindStepBuffers(encoder, context)
        encoder.setComputePipelineState(context.kernels.refreshMax)
        encoder.dispatchThreadgroups(
            indirectBuffer: context.buffers.indirectDispatch,
            indirectBufferOffset: refreshIndirectOffset,
            threadsPerThreadgroup: GPUDispatch.threadgroup256
        )
    }


    static func encodeSelectWalk(_ encoder: MTLComputeCommandEncoder, _ context: Context) {
        bindStepBuffers(encoder, context)
        encoder.setComputePipelineState(context.kernels.selectWalk)
        encoder.dispatchThreadgroups(selectGrid, threadsPerThreadgroup: GPUDispatch.threadgroup256)
    }


    static func encodeApplyWords(_ encoder: MTLComputeCommandEncoder, _ context: Context) {
        bindStepBuffers(encoder, context)
        if context.buffers.longBuffers != nil {
            encodeLongSequentialApply(encoder, context)
        } else {
            encoder.setComputePipelineState(context.kernels.applyWords)
            encoder.dispatchThreadgroups(
                indirectBuffer: context.buffers.indirectDispatch,
                indirectBufferOffset: 0,
                threadsPerThreadgroup: GPUDispatch.threadgroup256
            )
        }
    }
}
