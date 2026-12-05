/*
 * TrainingRun.swift
 *
 * Lifecycle of one GPU training attempt: buffer allocation, initial `IterState`,
 * asynchronous sequential/wavefront batch submission, and completion synchronization.
 *
 *   SETUP    buffer allocation and initial GPU state initialization
 *   BATCHES  asynchronous command-buffer submission, timing, and error checking
 */

import Foundation
import Metal


final class TrainingRun {
    struct Merge: Equatable {
        let pair: UInt32
        let id: UInt32
        let count: UInt32
    }

    struct SubmittedBatch {
        fileprivate let commandBuffer: MTLCommandBuffer
        let end: Int
    }

    struct SubmittedWaveBatch {
        fileprivate let commandBuffer: MTLCommandBuffer
        let waves: Int
        let slot: Int
    }

    let engine: Engine
    let buffers: TrainingBuffers
    let context: TrainingPipeline.Context
    let maxMerges: Int
    private(set) var gpuSeconds: Double = 0
    var onCommandBufferSubmitted: ((MTLCommandBuffer) -> Void)?
    var validateCommandBuffer: ((MTLCommandBuffer) throws -> Void)?


    /* ============================================================
     * SETUP
     * ============================================================ */

    init(
        engine: Engine,
        gpuWords: GPUWordLayout,
        tableSize: Int,
        listEntries: Int,
        logRecords: Int,
        maxBatchSize: Int,
        maxMerges: Int? = nil,
        waveK: Int = TrainingPipeline.defaultWaveK,
        partition: LongWordPartition? = nil,
        longWordThreshold: Int = TrainingPipeline.defaultLongWordThreshold,
        firstNewSymbol: UInt32 = 256,
        accCapOverride: Int? = nil
    ) throws {
        precondition(
            firstNewSymbol >= 256,
            "learned token IDs must be >= 256 (0 is reserved for unmerged long_mark)"
        )
        let resolvedPartition = try partition
            ?? LongWordPartition.scan(gpuWords: gpuWords, threshold: longWordThreshold)
        let limitMerges = max(1, maxMerges ?? maxBatchSize)

        self.engine = engine
        self.maxMerges = limitMerges
        self.buffers = try TrainingBuffers(
            engine: engine,
            uniqueWords: gpuWords.uniqueWords,
            tableSize: tableSize,
            maxBatchSize: max(maxBatchSize, limitMerges),
            listEntries: listEntries,
            logRecords: logRecords,
            waveK: waveK,
            partition: resolvedPartition,
            accCapOverride: accCapOverride
        )
        self.context = try TrainingPipeline.Context(
            engine: engine,
            buffers: buffers,
            wordSyms: gpuWords.wordSyms,
            wordMeta: gpuWords.wordMeta,
            uniqueWords: gpuWords.uniqueWords
        )

        var initialState = IterState(
            symbol_count: UInt32(gpuWords.dedupedLength),
            table_size: UInt32(tableSize),
            apply_count: 0,
            next_token_id: firstNewSymbol,
            symbol_a: 0,
            symbol_b: 0,
            new_symbol: 0,
            max_count: 0,
            merges_done: 0,
            max_symbols: UInt32(gpuWords.dedupedLength),
            winner_pair: TrieCompiler.invalidToken,
            winner_slot: TrieCompiler.invalidToken,
            apply_base: 0,
            log_count: 0,
            max_merges: UInt32(limitMerges)
        )
        buffers.iterState.contents().copyMemory(
            from: &initialState,
            byteCount: MemoryLayout<IterState>.stride
        )

        memset(buffers.errorState.contents(), 0, TrainingPipeline.errorStateBytes)
        var symbolTotal = UInt32(gpuWords.dedupedLength)
        buffers.errorState.contents().advanced(by: 4).copyMemory(from: &symbolTotal, byteCount: 4)
    }


    /* ============================================================
     * BATCHES
     * ============================================================ */

    /* Commits `count` sequential merges starting at `first` without blocking, so the host can pipeline batches. */
    func submit(
        merges count: Int,
        first: Int,
        forceRebuild: Bool? = nil,
        rebuildPeriod: Int = TrainingPipeline.rebuildPeriod,
        allowPeriodicRebuild: Bool = true
    ) throws -> SubmittedBatch {
        let commandBuffer = try engine.makeCommandBuffer()
        let encoder = try commandBuffer.makeComputeEncoder()

        TrainingPipeline.encodeBatch(
            encoder: encoder,
            context: context,
            batchMerges: count,
            baseMergeIndex: first,
            forceRebuild: forceRebuild ?? (allowPeriodicRebuild && first == 0),
            rebuildPeriod: rebuildPeriod,
            allowPeriodicRebuild: allowPeriodicRebuild
        )
        encoder.endEncoding()
        commandBuffer.commit()
        onCommandBufferSubmitted?(commandBuffer)
        return SubmittedBatch(commandBuffer: commandBuffer, end: first + count)
    }


    /* Commits `waves` certified Exact Wavefront iterations without blocking. */
    func submitWaves(
        count waves: Int,
        batchSlot: Int,
        needsInitialRebuild: Bool = false,
        dryRun: Bool = false
    ) throws -> SubmittedWaveBatch {
        let commandBuffer = try engine.makeCommandBuffer()
        let encoder = try commandBuffer.makeComputeEncoder()

        TrainingPipeline.encodeWaveBatch(
            encoder: encoder,
            context: context,
            waveCount: waves,
            batchSlot: batchSlot,
            dryRun: dryRun,
            needsInitialRebuild: needsInitialRebuild
        )
        encoder.endEncoding()
        commandBuffer.commit()
        onCommandBufferSubmitted?(commandBuffer)
        return SubmittedWaveBatch(commandBuffer: commandBuffer, waves: waves, slot: batchSlot & 7)
    }


    func submitMerge0Only() throws {
        let commandBuffer = try engine.makeCommandBuffer()
        let encoder = try commandBuffer.makeComputeEncoder()

        TrainingPipeline.encodeMerge0Direct(encoder, context, freshBuffers: true)
        encoder.endEncoding()
        commandBuffer.commit()
        onCommandBufferSubmitted?(commandBuffer)
        try waitCommandBuffer(commandBuffer)
    }


    func submitRebuildOnly() throws {
        let commandBuffer = try engine.makeCommandBuffer()
        let encoder = try commandBuffer.makeComputeEncoder()

        TrainingPipeline.encodeRebuild(encoder, context, freshBuffers: false)
        encoder.endEncoding()
        commandBuffer.commit()
        onCommandBufferSubmitted?(commandBuffer)
        try waitCommandBuffer(commandBuffer)
    }


    private func drainCommandBuffer(_ cmd: MTLCommandBuffer) {
        cmd.waitUntilCompleted()

        let hasValidTimestamps = cmd.gpuEndTime > cmd.gpuStartTime && cmd.gpuStartTime > 0

        if hasValidTimestamps {
            gpuSeconds += cmd.gpuEndTime - cmd.gpuStartTime
        }
    }


    private func waitCommandBuffer(_ cmd: MTLCommandBuffer) throws {
        drainCommandBuffer(cmd)
        if let validate = validateCommandBuffer {
            try validate(cmd)
        } else {
            try cmd.checkStatus(context: "training")
        }
    }


    func wait(_ batch: SubmittedBatch) throws {
        try waitCommandBuffer(batch.commandBuffer)
    }


    func waitWave(_ batch: SubmittedWaveBatch) throws {
        try waitCommandBuffer(batch.commandBuffer)
    }


    /* Awaits completion without throwing, for cleanup paths that must not mask a primary error. */
    func drain(_ batch: SubmittedBatch) {
        drainCommandBuffer(batch.commandBuffer)
    }


    /* Awaits completion without throwing, for cleanup paths that must not mask a primary error. */
    func drainWave(_ batch: SubmittedWaveBatch) {
        drainCommandBuffer(batch.commandBuffer)
    }
}
