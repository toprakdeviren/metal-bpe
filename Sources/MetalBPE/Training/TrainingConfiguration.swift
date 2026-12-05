/*
 * TrainingConfiguration.swift
 *
 * Internal training configuration bundling target vocabulary size, batch sizing,
 * optional capacity overrides, Exact Wavefront parameters, and long-word threshold.
 */

import Foundation


struct TrainingConfiguration {
    let targetVocabSize: Int

    var batchSize: Int = 1024
    var listEntries: Int? = nil
    var logRecords: Int? = nil
    var tableSizeOverride: Int? = nil

    var waveK: Int = TrainingPipeline.defaultWaveK
    var waveStartMerge: Int = TrainingPipeline.defaultWaveStartMerge
    var longWordThreshold: Int = TrainingPipeline.defaultLongWordThreshold
}
