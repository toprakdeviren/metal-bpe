/*
 * WavefrontMerge.swift
 *
 * Certified Exact Wavefront batch encoding (`Shaders/Wavefront.metal`):
 * `bpe_refresh_max` -> `bpe_wave_topk_{blocks,pairs,finalize}` -> `bpe_wave_inspect`
 * -> `bpe_wave_reduce_sketch` -> `bpe_wave_certify` -> `bpe_wave_apply` (or hybrid long-word apply).
 */

import Metal


extension TrainingPipeline {
    /* Encodes `waveCount` certified Exact Wavefront iterations into `encoder`. */
    static func encodeWaveBatch(
        encoder: MTLComputeCommandEncoder,
        context: Context,
        waveCount: Int,
        batchSlot: Int,
        dryRun: Bool = false,
        needsInitialRebuild: Bool = false
    ) {
        let kernels = context.kernels
        let indirect = context.buffers.indirectDispatch
        let hasLong = (context.buffers.longBuffers != nil)

        if needsInitialRebuild {
            encodeMerge0Direct(encoder, context, freshBuffers: true)
        }

        bindStepBuffers(encoder, context)
        var waveParams = WaveParams(batch_slot: UInt32(batchSlot & 7), dry_run: dryRun ? 1 : 0)
        encoder.setBytes(&waveParams, length: MemoryLayout<WaveParams>.stride, index: 18)

        for _ in 0..<waveCount {
            encoder.setComputePipelineState(kernels.refreshMax)
            encoder.dispatchThreadgroups(
                indirectBuffer: indirect,
                indirectBufferOffset: refreshIndirectOffset,
                threadsPerThreadgroup: GPUDispatch.threadgroup256
            )

            encoder.setComputePipelineState(kernels.waveTopKBlocks)
            encoder.dispatchThreadgroups(waveScatterGrid, threadsPerThreadgroup: GPUDispatch.threadgroup256)

            encoder.setComputePipelineState(kernels.waveTopKPairs)
            encoder.dispatchThreadgroups(
                indirectBuffer: indirect,
                indirectBufferOffset: topkPairsIndirectOffset,
                threadsPerThreadgroup: GPUDispatch.threadgroup256
            )

            encoder.setComputePipelineState(kernels.waveTopKFinalize)
            encoder.dispatchThreadgroups(GPUDispatch.singleGroup, threadsPerThreadgroup: GPUDispatch.threadgroup256)

            encoder.setComputePipelineState(hasLong ? kernels.longWaveInspect : kernels.waveInspect)
            encoder.dispatchThreadgroups(
                indirectBuffer: indirect,
                indirectBufferOffset: inspectIndirectOffset,
                threadsPerThreadgroup: GPUDispatch.threadgroup256
            )

            encoder.setComputePipelineState(kernels.waveReduceSketch)
            encoder.dispatchThreadgroups(selectGrid, threadsPerThreadgroup: GPUDispatch.threadgroup256)

            encoder.setComputePipelineState(kernels.waveCertify)
            encoder.dispatchThreadgroups(GPUDispatch.singleGroup, threadsPerThreadgroup: GPUDispatch.threadgroup256)

            if !dryRun {
                if hasLong {
                    encodeLongWaveApply(encoder, context)
                } else {
                    encoder.setComputePipelineState(kernels.waveApply)
                    encoder.dispatchThreadgroups(
                        indirectBuffer: indirect,
                        indirectBufferOffset: 0,
                        threadsPerThreadgroup: GPUDispatch.threadgroup256
                    )
                }
            }
        }
    }
}
