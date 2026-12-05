/*
 * MetalBPEError.swift
 *
 * Errors thrown during device setup, training, encoding, and `.dxft` file I/O.
 */

import Foundation


public enum MetalBPEError: Error, Equatable, CustomStringConvertible {
    case noMetalDevice
    case shaderUnavailable(String)
    case gpuUnavailable(String)
    case trainingKernelFailed(code: UInt32)
    case emptyTrainingInput
    case tooManyDistinctWords
    case inputTooLarge(Int)
    case invalidVocabularyFile(String)
    case tooManyTokensForDataset(limit: Int)

    public var description: String {
        switch self {
        case .noMetalDevice:
            return "no Metal-capable GPU found"

        case .shaderUnavailable(let reason):
            return "shader unavailable: \(reason)"

        case .gpuUnavailable(let resource):
            return "GPU resource unavailable: \(resource)"

        case .trainingKernelFailed(let code):
            return "training kernel failed with error flag \(code)"

        case .emptyTrainingInput:
            return "training input contains no words"

        case .tooManyDistinctWords:
            return "training input has too many distinct words for the GPU word table"

        case .inputTooLarge(let byteCount):
            return "input of \(byteCount) bytes exceeds the \(Tokenizer.maxInputBytes)-byte limit"

        case .invalidVocabularyFile(let reason):
            return "invalid vocabulary file: \(reason)"

        case .tooManyTokensForDataset(let limit):
            return "corpus has more than \(limit) tokens, the most a dataset file can hold"
        }
    }
}
