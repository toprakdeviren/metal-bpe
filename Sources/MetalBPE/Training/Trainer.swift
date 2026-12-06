/*
 * Trainer.swift
 *
 * Host entry points and capacity-retry driver for exact GPU BPE training:
 * runs `WordCounter`, partitions long words (`initial length >= T`), retries
 * with doubled table/arena/log capacities on overflow, and delegates batch
 * execution to `TrainingScheduler`.
 */

import Foundation


enum Trainer {
    private static let errPairTableFull: UInt32 = 2
    private static let errListArenaFull: UInt32 = 6
    private static let errAppendLogFull: UInt32 = 8


    static func train(
        contentsOf url: URL,
        maxBytes: Int? = nil,
        configuration: TrainingConfiguration,
        engine: Engine
    ) throws -> TrainResult {
        precondition(
            Tokenizer.vocabSizeRange.contains(configuration.targetVocabSize),
            "vocabulary size \(configuration.targetVocabSize) outside \(Tokenizer.vocabSizeRange)"
        )

        let dedupStart = CFAbsoluteTimeGetCurrent()
        let words = try WordCounter.wordLayoutGPU(
            contentsOf: url,
            limit: maxBytes,
            longWordThreshold: configuration.longWordThreshold,
            engine: engine
        )
        let dedupSeconds = CFAbsoluteTimeGetCurrent() - dedupStart

        return try train(
            gpuWords: words,
            rebuildWords: {
                try WordCounter.wordLayoutGPU(
                    contentsOf: url,
                    limit: maxBytes,
                    longWordThreshold: configuration.longWordThreshold,
                    engine: engine
                )
            },
            configuration: configuration,
            engine: engine,
            dedupSeconds: dedupSeconds
        )
    }


    static func train(
        bytes: [UInt8],
        configuration: TrainingConfiguration,
        engine: Engine
    ) throws -> TrainResult {
        precondition(
            Tokenizer.vocabSizeRange.contains(configuration.targetVocabSize),
            "vocabulary size \(configuration.targetVocabSize) outside \(Tokenizer.vocabSizeRange)"
        )
        try Tokenizer.checkInputSize(bytes.count)

        let dedupStart = CFAbsoluteTimeGetCurrent()
        let words = try WordCounter.wordLayoutGPU(
            in: bytes,
            longWordThreshold: configuration.longWordThreshold,
            engine: engine
        )
        let dedupSeconds = CFAbsoluteTimeGetCurrent() - dedupStart

        return try train(
            gpuWords: words,
            rebuildWords: {
                try WordCounter.wordLayoutGPU(
                    in: bytes,
                    longWordThreshold: configuration.longWordThreshold,
                    engine: engine
                )
            },
            configuration: configuration,
            engine: engine,
            dedupSeconds: dedupSeconds
        )
    }


    /* Runs GPU training, doubling the pair table, list arena, or append log on overflow. */
    static func train(
        gpuWords initial: GPUWordLayout,
        rebuildWords: () throws -> GPUWordLayout,
        configuration: TrainingConfiguration,
        engine: Engine,
        dedupSeconds: Double = 0,
        configureRun: ((TrainingRun) -> Void)? = nil
    ) throws -> TrainResult {
        if initial.uniqueWords == 0 {
            throw MetalBPEError.emptyTrainingInput
        }

        let totalMergesToLearn = configuration.targetVocabSize - 256
        let clampedWaveK = max(1, min(64, configuration.waveK))
        let clampedStart = max(0, configuration.waveStartMerge)
        let initialPart = try LongWordPartition.scan(
            gpuWords: initial,
            threshold: configuration.longWordThreshold
        )

        var tableSize = configuration.tableSizeOverride
            ?? TrainingPipeline.pickTableSize(dedupedLength: initial.dedupedLength)
        var arenaCapacity = configuration.listEntries ?? TrainingBuffers.initialListEntries(
            uniqueWords: initial.uniqueWords,
            wLong: initialPart.wLong,
            nLong: initialPart.nLong
        )
        var logCapacity = configuration.logRecords ?? TrainingBuffers.initialLogRecords(
            uniqueWords: initial.uniqueWords,
            wLong: initialPart.wLong,
            nLong: initialPart.nLong
        )
        var pendingWords: GPUWordLayout? = initial
        var pendingPart: LongWordPartition? = initialPart

        while true {
            /* `TrainingRun` rewrites `wordSyms` and `wordMeta` in place; rebuild only on retry. */
            let words = try pendingWords ?? rebuildWords()
            let part = try pendingPart ?? LongWordPartition.scan(
                gpuWords: words,
                threshold: configuration.longWordThreshold
            )
            pendingWords = nil
            pendingPart = nil

            do {
                let gpuRun = try TrainingRun(
                    engine: engine,
                    gpuWords: words,
                    tableSize: tableSize,
                    listEntries: arenaCapacity,
                    logRecords: logCapacity,
                    maxBatchSize: max(totalMergesToLearn, configuration.batchSize),
                    maxMerges: totalMergesToLearn,
                    waveK: clampedWaveK,
                    partition: part,
                    longWordThreshold: configuration.longWordThreshold
                )
                configureRun?(gpuRun)
                return try TrainingScheduler.runBatches(
                    gpu: gpuRun,
                    uniqueWords: words.uniqueWords,
                    totalWords: words.totalWords,
                    batchSize: configuration.batchSize,
                    totalMergesToLearn: totalMergesToLearn,
                    waveK: clampedWaveK,
                    waveStartMerge: clampedStart,
                    tableSize: tableSize,
                    listEntries: arenaCapacity,
                    logRecords: logCapacity,
                    dedupSeconds: dedupSeconds
                )
            } catch let error as MetalBPEError
                where error == .trainingKernelFailed(code: errPairTableFull) && tableSize < TrainingPipeline.maxTableSize {
                tableSize *= 2
            } catch let error as MetalBPEError
                where error == .trainingKernelFailed(code: errListArenaFull) && arenaCapacity < TrainingBuffers.maxListEntries {
                arenaCapacity = min(arenaCapacity * 2, TrainingBuffers.maxListEntries)
            } catch let error as MetalBPEError
                where error == .trainingKernelFailed(code: errAppendLogFull) && logCapacity < TrainingBuffers.maxLogRecords {
                logCapacity = min(logCapacity * 2, TrainingBuffers.maxLogRecords)
            }
        }
    }
}
