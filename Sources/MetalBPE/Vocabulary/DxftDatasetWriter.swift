/*
 * DxftDatasetWriter.swift
 *
 * Atomic `.dxft` dataset file writer: streams a GPU-encoded `UInt32` token stream
 * between a 16-byte header and the trailing vocabulary JSON, patches the final
 * token count in place, and publishes via atomic `rename(2)`.
 */

import Foundation


enum DxftDatasetWriter {
    static func write(
        from input: URL,
        to output: URL,
        vocab: Vocab,
        encoder: TrieEncoder,
        maxTokens: Int
    ) throws -> Int {
        let inHandle = try FileIO.openReadableFile(input)
        defer { try? inHandle.close() }

        return try FileIO.writeAtomically(to: output, allowSpecialSink: false) { handle in
            let json = Dxft.encodeByteArrays(vocab)
            let initialHeader = Dxft.header(vocabularySize: vocab.size, tokenCount: 0, jsonLength: json.count)
            try handle.write(contentsOf: initialHeader)

            let tokenCount = try encoder.encode(
                descriptor: inHandle.fileDescriptor,
                path: input.path,
                into: handle,
                maxTokens: maxTokens
            )
            try handle.write(contentsOf: json)

            try handle.seek(toOffset: 8)
            let countBytes = withUnsafeBytes(of: UInt32(tokenCount).littleEndian) { Data($0) }
            try handle.write(contentsOf: countBytes)
            return tokenCount
        }
    }
}
