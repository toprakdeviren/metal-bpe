/*
 * TrainResult.swift
 *
 * Output of one GPU BPE training run: learned vocabulary, ordered merge sequence,
 * and deduplication / GPU / table statistics.
 */

import Foundation


struct TrainResult {
    struct Merge: Equatable {
        let left: Int
        let right: Int
        let count: UInt32
    }

    let vocab: Vocab
    let mergesCompleted: Int
    let merges: [Merge]
    let uniqueWords: Int
    let totalWords: Int
    let dedupSeconds: Double
    let gpuSeconds: Double
    let tableSize: Int
    let listEntries: Int
    let listEntriesUsed: Int
    let logRecords: Int
    let wavesExecuted: Int
}
