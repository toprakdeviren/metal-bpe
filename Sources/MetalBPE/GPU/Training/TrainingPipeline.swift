/*
 * TrainingPipeline.swift
 *
 * Shared training pipeline configuration, compiled compute kernels, unified step
 * buffer binding, and PairTable construction (`Shaders/PairTable.metal`: direct
 * Merge-0 build and general rebuild).
 *
 *   CONFIG     table/block constants and indirect-dispatch byte offsets
 *   CONTEXT    compiled training kernels and per-run buffer bindings
 *   PAIRTABLE  unified step binding, direct Merge-0 build, and general rebuild
 */

import Foundation
import Metal


enum TrainingPipeline {

    /* ============================================================
     * CONFIG
     * ============================================================ */

    static let blockCount               = ShaderConfig.trainingBlockCount
    static let dirtyWords               = ShaderConfig.dirtyWords
    static let selectGroups             = 8
    static let waveScatterGroups        = 16
    static let defaultWaveK             = 64
    static let defaultWaveStartMerge    = 4096
    static let defaultLongWordThreshold = 512
    static let rebuildPeriod            = 65536
    static let errorStateBytes          = (8 + dirtyWords) * 4
    static let listTopOffset            = 8
    static let tableUsedOffset          = 20
    static let refreshIndirectOffset    = 12
    static let inspectIndirectOffset    = 24
    static let topkPairsIndirectOffset  = 36
    static let indirectLongB2Offset     = 48
    static let indirectLongB3Offset     = 60
    static let maxTableSize             = 1 << 27

    static let selectGrid      = GPUDispatch.grid1D(selectGroups)
    static let waveScatterGrid = GPUDispatch.grid1D(waveScatterGroups)


    /* ============================================================
     * CONTEXT
     * ============================================================ */

    struct Kernels {
        let clearTable: MTLComputePipelineState
        let buildTable: MTLComputePipelineState
        let buildAlloc: MTLComputePipelineState
        let m0Clear: MTLComputePipelineState
        let m0Count: MTLComputePipelineState
        let m0Seed: MTLComputePipelineState
        let m0Fill: MTLComputePipelineState
        let refreshMax: MTLComputePipelineState
        let selectWalk: MTLComputePipelineState
        let applyWords: MTLComputePipelineState
        let waveTopKBlocks: MTLComputePipelineState
        let waveTopKPairs: MTLComputePipelineState
        let waveTopKFinalize: MTLComputePipelineState
        let waveInspect: MTLComputePipelineState
        let waveReduceSketch: MTLComputePipelineState
        let waveCertify: MTLComputePipelineState
        let waveApply: MTLComputePipelineState
        let longInit: MTLComputePipelineState
        let longM0Count: MTLComputePipelineState
        let longM0Fill: MTLComputePipelineState
        let longBuildTable: MTLComputePipelineState
        let longApplyWords: MTLComputePipelineState
        let longApplyB2: MTLComputePipelineState
        let longApplyB3: MTLComputePipelineState
        let longWaveInspect: MTLComputePipelineState
        let longWaveApply: MTLComputePipelineState
        let longWaveApplyB2: MTLComputePipelineState
        let longWaveApplyB3: MTLComputePipelineState


        init(engine: Engine) throws {
            clearTable       = try engine.pipeline("bpe_clear_table")
            buildTable       = try engine.pipeline("bpe_build_table")
            buildAlloc       = try engine.pipeline("bpe_build_alloc")
            m0Clear          = try engine.pipeline("bpe_m0_clear")
            m0Count          = try engine.pipeline("bpe_m0_count")
            m0Seed           = try engine.pipeline("bpe_m0_seed")
            m0Fill           = try engine.pipeline("bpe_m0_fill")
            refreshMax       = try engine.pipeline("bpe_refresh_max")
            selectWalk       = try engine.pipeline("bpe_select_walk")
            applyWords       = try engine.pipeline("bpe_apply_words")
            waveTopKBlocks   = try engine.pipeline("bpe_wave_topk_blocks")
            waveTopKPairs    = try engine.pipeline("bpe_wave_topk_pairs")
            waveTopKFinalize = try engine.pipeline("bpe_wave_topk_finalize")
            waveInspect      = try engine.pipeline("bpe_wave_inspect")
            waveReduceSketch = try engine.pipeline("bpe_wave_reduce_sketch")
            waveCertify      = try engine.pipeline("bpe_wave_certify")
            waveApply        = try engine.pipeline("bpe_wave_apply")
            longInit         = try engine.pipeline("bpe_long_init")
            longM0Count      = try engine.pipeline("bpe_long_m0_count")
            longM0Fill       = try engine.pipeline("bpe_long_m0_fill")
            longBuildTable   = try engine.pipeline("bpe_long_build_table")
            longApplyWords   = try engine.pipeline("bpe_long_apply_words")
            longApplyB2      = try engine.pipeline("bpe_long_apply_b2")
            longApplyB3      = try engine.pipeline("bpe_long_apply_b3")
            longWaveInspect  = try engine.pipeline("bpe_long_wave_inspect")
            longWaveApply    = try engine.pipeline("bpe_long_wave_apply")
            longWaveApplyB2  = try engine.pipeline("bpe_long_wave_apply_b2")
            longWaveApplyB3  = try engine.pipeline("bpe_long_wave_apply_b3")
        }
    }


    struct Context {
        let kernels: Kernels
        let buffers: TrainingBuffers
        let wordSyms: MTLBuffer
        let wordMeta: MTLBuffer
        let uniqueWords: Int


        init(
            engine: Engine,
            buffers: TrainingBuffers,
            wordSyms: MTLBuffer,
            wordMeta: MTLBuffer,
            uniqueWords: Int
        ) throws {
            self.kernels = try Kernels(engine: engine)
            self.buffers = buffers
            self.wordSyms = wordSyms
            self.wordMeta = wordMeta
            self.uniqueWords = uniqueWords
        }
    }


    static func pickTableSize(dedupedLength: Int) -> Int {
        var bits = 21

        while bits < 25 && (1 << bits) < (dedupedLength / 8) {
            bits += 1
        }

        return 1 << bits
    }


    /* ============================================================
     * PAIRTABLE
     * ============================================================ */

    /* Binds the unified step buffer table (slots 0..17, plus 19..26 when long words exist). */
    static func bindStepBuffers(_ encoder: MTLComputeCommandEncoder, _ context: Context) {
        let buffers = context.buffers
        encoder.setBuffer(context.wordSyms, offset: 0, index: 0)
        encoder.setBuffer(context.wordMeta, offset: 0, index: 1)
        encoder.setBuffer(buffers.pairCounts, offset: 0, index: 2)
        encoder.setBuffer(buffers.pairIds, offset: 0, index: 3)
        encoder.setBuffer(buffers.listInfo, offset: 0, index: 4)
        encoder.setBuffer(buffers.listArena, offset: 0, index: 5)
        encoder.setBuffer(buffers.appendLog, offset: 0, index: 6)
        encoder.setBuffer(buffers.newLists, offset: 0, index: 7)
        encoder.setBuffer(buffers.blockMax, offset: 0, index: 8)
        encoder.setBuffer(buffers.blockMaxSnap, offset: 0, index: 9)
        encoder.setBuffer(buffers.errorState, offset: 0, index: 10)
        encoder.setBuffer(buffers.iterState, offset: 0, index: 11)
        encoder.setBuffer(buffers.mergeLog, offset: 0, index: 12)
        encoder.setBuffer(buffers.indirectDispatch, offset: 0, index: 13)
        encoder.setBuffer(buffers.stepParams, offset: 0, index: 14)
        encoder.setBuffer(buffers.dirtyBlocks, offset: 0, index: 15)
        encoder.setBuffer(buffers.wordClaim, offset: 0, index: 16)
        encoder.setBuffer(buffers.waveScratch, offset: 0, index: 17)

        if let lb = buffers.longBuffers {
            encoder.setBuffer(lb.longSym, offset: 0, index: 19)
            encoder.setBuffer(lb.longPrv, offset: 0, index: 20)
            encoder.setBuffer(lb.longNxt, offset: 0, index: 21)
            encoder.setBuffer(lb.longWord, offset: 0, index: 22)
            encoder.setBuffer(lb.longMark, offset: 0, index: 23)
            encoder.setBuffer(lb.longAccPos, offset: 0, index: 24)
            encoder.setBuffer(lb.longState, offset: 0, index: 25)
            encoder.setBuffer(lb.longAccRank, offset: 0, index: 26)
        }
    }


    /* Builds the initial pair table at merge 0 directly over the 65,536 byte-pair domain. */
    static func encodeMerge0Direct(
        _ encoder: MTLComputeCommandEncoder,
        _ context: Context,
        freshBuffers: Bool
    ) {
        encodeInitLongIfNeeded(encoder, context)

        let buffers = context.buffers
        let scratch = buffers.m0Scratch
        let clearItems = max(buffers.tableSize, 2 * 65_536)

        var clearParams = ClearParams(
            table_size: UInt32(buffers.tableSize),
            already_zeroed: freshBuffers ? 1 : 0
        )
        var wordTotal = UInt32(context.uniqueWords)

        encoder.setComputePipelineState(context.kernels.m0Clear)
        encoder.setBuffer(buffers.pairCounts, offset: 0, index: 0)
        encoder.setBuffer(buffers.pairIds, offset: 0, index: 1)
        encoder.setBytes(&clearParams, length: MemoryLayout<ClearParams>.stride, index: 2)
        encoder.setBuffer(buffers.listInfo, offset: 0, index: 3)
        encoder.setBuffer(buffers.errorState, offset: 0, index: 4)
        encoder.setBuffer(buffers.indirectDispatch, offset: 0, index: 5)
        encoder.setBuffer(buffers.iterState, offset: 0, index: 6)
        encoder.setBuffer(scratch, offset: 0, index: 7)
        encoder.setBuffer(buffers.blockMax, offset: 0, index: 8)
        encoder.setBuffer(buffers.blockMaxSnap, offset: 0, index: 9)
        encoder.dispatchThreads(GPUDispatch.roundedGrid(clearItems), threadsPerThreadgroup: GPUDispatch.threadgroup256)

        var countItems = context.uniqueWords
        if let lb = buffers.longBuffers {
            var nLongArg = UInt32(lb.nLong)
            encoder.setComputePipelineState(context.kernels.longM0Count)
            encoder.setBuffer(lb.longSym, offset: 0, index: 19)
            encoder.setBuffer(lb.longNxt, offset: 0, index: 21)
            encoder.setBuffer(lb.longWord, offset: 0, index: 22)
            encoder.setBytes(&nLongArg, length: 4, index: 24)
            countItems += lb.nLong
        } else {
            encoder.setComputePipelineState(context.kernels.m0Count)
        }
        encoder.setBuffer(context.wordSyms, offset: 0, index: 0)
        encoder.setBuffer(context.wordMeta, offset: 0, index: 1)
        encoder.setBuffer(scratch, offset: 0, index: 2)
        encoder.setBytes(&wordTotal, length: 4, index: 3)
        encoder.dispatchThreads(GPUDispatch.roundedGrid(countItems), threadsPerThreadgroup: GPUDispatch.threadgroup256)

        encoder.setComputePipelineState(context.kernels.m0Seed)
        encoder.setBuffer(scratch, offset: 0, index: 0)
        encoder.setBuffer(buffers.pairCounts, offset: 0, index: 1)
        encoder.setBuffer(buffers.pairIds, offset: 0, index: 2)
        encoder.setBuffer(buffers.listInfo, offset: 0, index: 3)
        encoder.setBuffer(buffers.blockMax, offset: 0, index: 4)
        encoder.setBuffer(buffers.errorState, offset: 0, index: 5)
        encoder.setBuffer(buffers.dirtyBlocks, offset: 0, index: 6)
        encoder.setBuffer(buffers.indirectDispatch, offset: 0, index: 7)
        encoder.setBuffer(buffers.stepParams, offset: 0, index: 8)
        encoder.dispatchThreads(GPUDispatch.roundedGrid(65_536), threadsPerThreadgroup: GPUDispatch.threadgroup256)

        var fillItems = max(context.uniqueWords, blockCount)
        if let lb = buffers.longBuffers {
            var nLongArg = UInt32(lb.nLong)
            encoder.setComputePipelineState(context.kernels.longM0Fill)
            encoder.setBuffer(lb.longSym, offset: 0, index: 19)
            encoder.setBuffer(lb.longNxt, offset: 0, index: 21)
            encoder.setBytes(&nLongArg, length: 4, index: 24)
            fillItems = max(context.uniqueWords + lb.nLong, blockCount)
        } else {
            encoder.setComputePipelineState(context.kernels.m0Fill)
        }
        encoder.setBuffer(context.wordSyms, offset: 0, index: 0)
        encoder.setBuffer(context.wordMeta, offset: 0, index: 1)
        encoder.setBuffer(scratch, offset: 0, index: 2)
        encoder.setBuffer(buffers.listInfo, offset: 0, index: 3)
        encoder.setBuffer(buffers.listArena, offset: 0, index: 4)
        encoder.setBuffer(buffers.blockMax, offset: 0, index: 5)
        encoder.setBuffer(buffers.blockMaxSnap, offset: 0, index: 6)
        encoder.setBuffer(buffers.errorState, offset: 0, index: 7)
        encoder.setBytes(&wordTotal, length: 4, index: 8)
        encoder.setBuffer(buffers.stepParams, offset: 0, index: 9)
        encoder.dispatchThreads(GPUDispatch.roundedGrid(fillItems), threadsPerThreadgroup: GPUDispatch.threadgroup256)
    }


    /* Counts every adjacent 16-bit pair from scratch and populates each pair's word/position list. */
    static func encodeRebuild(
        _ encoder: MTLComputeCommandEncoder,
        _ context: Context,
        freshBuffers: Bool = false
    ) {
        encodeInitLongIfNeeded(encoder, context)

        let buffers = context.buffers
        var clearParams = ClearParams(
            table_size: UInt32(buffers.tableSize),
            already_zeroed: freshBuffers ? 1 : 0
        )
        var wordTotal = UInt32(context.uniqueWords)
        var tableMask = buffers.tableMask
        var listCap = buffers.listCap

        encoder.setComputePipelineState(context.kernels.clearTable)
        encoder.setBuffer(buffers.pairCounts, offset: 0, index: 0)
        encoder.setBuffer(buffers.pairIds, offset: 0, index: 1)
        encoder.setBytes(&clearParams, length: MemoryLayout<ClearParams>.stride, index: 2)
        encoder.setBuffer(buffers.listInfo, offset: 0, index: 3)
        encoder.setBuffer(buffers.errorState, offset: 0, index: 4)
        encoder.setBuffer(buffers.dirtyBlocks, offset: 0, index: 5)
        encoder.setBuffer(buffers.indirectDispatch, offset: 0, index: 6)
        encoder.setBuffer(buffers.iterState, offset: 0, index: 7)
        encoder.dispatchThreads(GPUDispatch.roundedGrid(buffers.tableSize), threadsPerThreadgroup: GPUDispatch.threadgroup256)

        func dispatchBuildPass(fill: Bool) {
            var passFlag: UInt32 = fill ? 1 : 0
            if let lb = buffers.longBuffers {
                encoder.setComputePipelineState(context.kernels.longBuildTable)
                encoder.setBuffer(lb.longSym, offset: 0, index: 19)
                encoder.setBuffer(lb.longNxt, offset: 0, index: 21)
            } else {
                encoder.setComputePipelineState(context.kernels.buildTable)
            }
            encoder.setBuffer(context.wordSyms, offset: 0, index: 0)
            encoder.setBuffer(context.wordMeta, offset: 0, index: 1)
            encoder.setBuffer(buffers.pairCounts, offset: 0, index: 2)
            encoder.setBuffer(buffers.pairIds, offset: 0, index: 3)
            encoder.setBuffer(buffers.listInfo, offset: 0, index: 4)
            encoder.setBuffer(buffers.listArena, offset: 0, index: 5)
            encoder.setBuffer(buffers.errorState, offset: 0, index: 6)
            encoder.setBytes(&wordTotal, length: 4, index: 7)
            encoder.setBytes(&tableMask, length: 4, index: 8)
            encoder.setBytes(&listCap, length: 4, index: 9)
            encoder.setBytes(&passFlag, length: 4, index: 10)
            encoder.dispatchThreads(GPUDispatch.roundedGrid(context.uniqueWords), threadsPerThreadgroup: GPUDispatch.threadgroup256)
        }

        dispatchBuildPass(fill: false)

        encoder.setComputePipelineState(context.kernels.buildAlloc)
        encoder.setBuffer(buffers.listInfo, offset: 0, index: 0)
        encoder.setBuffer(buffers.errorState, offset: 0, index: 1)
        encoder.setBytes(&clearParams, length: MemoryLayout<ClearParams>.stride, index: 2)
        encoder.setBytes(&listCap, length: 4, index: 3)
        encoder.dispatchThreads(GPUDispatch.roundedGrid(buffers.tableSize), threadsPerThreadgroup: GPUDispatch.threadgroup256)

        dispatchBuildPass(fill: true)
    }
}
