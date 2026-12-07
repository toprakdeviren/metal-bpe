/*
 * TrieEncodingPass.swift
 *
 * Per-slot GPU buffers and three-kernel compute dispatch (`Shaders/Codec.metal`:
 * `trie_tokenizer_chunked` -> `prefix_sum` -> `trie_tokenizer_compact`) for one
 * word-aligned greedy trie encoding pass.
 */

import Foundation
import Metal


/* Working buffers for one GPU pass; three slots let CPU copies overlap GPU work. */
final class TrieEncodingSlot {
    private static let minBufferBytes = 4096

    private let engine: Engine
    var input: MTLBuffer?
    var chunkStarts: MTLBuffer?
    var chunkTokens: MTLBuffer? /* 16-bit staged token ids */
    var chunkCounts: MTLBuffer?
    var chunkOffsets: MTLBuffer?
    var output: MTLBuffer?
    let totalTokens: MTLBuffer

    var byteCount = 0
    var chunkCount = 0
    var chunkSize = 512


    init(engine: Engine) throws {
        self.engine = engine
        self.totalTokens = try engine.makeBuffer(length: 16)
    }


    var tokenCount: Int {
        return Int(totalTokens.contents().load(as: UInt32.self))
    }


    @discardableResult
    func growInput(_ neededBytes: Int) throws -> MTLBuffer {
        return try engine.growBuffer(
            &input,
            to: neededBytes,
            minimum: Self.minBufferBytes,
            tailPadding: GPUBufferUtils.tailPaddingBytes
        )
    }


    func growInputPreserving(filled: Int, newCapacity: Int) throws -> UnsafeMutableRawPointer {
        let targetLength = GPUBufferUtils.paddedLength(
            newCapacity,
            minimum: Self.minBufferBytes,
            tailPadding: GPUBufferUtils.tailPaddingBytes
        )
        let biggerBuffer = try engine.makeBuffer(length: targetLength)

        if let existing = input, filled > 0 {
            biggerBuffer.contents().copyMemory(from: existing.contents(), byteCount: filled)
        }

        input = biggerBuffer
        return biggerBuffer.contents()
    }


    func prepareChunks(byteCount: Int, chunkSize: Int) throws {
        let clampedChunkSize = max(1, chunkSize)
        let numChunks = (byteCount + clampedChunkSize - 1) / clampedChunkSize

        self.byteCount = byteCount
        self.chunkCount = numChunks
        self.chunkSize = clampedChunkSize

        try engine.growBuffer(&chunkStarts, to: numChunks * 4, minimum: Self.minBufferBytes, tailPadding: GPUBufferUtils.tailPaddingBytes)
        try engine.growBuffer(&chunkTokens, to: byteCount * MemoryLayout<UInt16>.stride, minimum: Self.minBufferBytes, tailPadding: GPUBufferUtils.tailPaddingBytes)
        try engine.growBuffer(&chunkCounts, to: numChunks * 4, minimum: Self.minBufferBytes, tailPadding: GPUBufferUtils.tailPaddingBytes)
        try engine.growBuffer(&chunkOffsets, to: numChunks * 4, minimum: Self.minBufferBytes, tailPadding: GPUBufferUtils.tailPaddingBytes)
    }


    @discardableResult
    func growOutput(byteCount: Int) throws -> MTLBuffer {
        return try engine.growBuffer(
            &output,
            to: byteCount * 4,
            minimum: Self.minBufferBytes,
            tailPadding: GPUBufferUtils.tailPaddingBytes
        )
    }
}


/* Compiled trie tables and pipelines for dispatching one chunked encoding pass. */
struct TrieEncodingPass {
    private let tokenizeChunks: MTLComputePipelineState
    private let prefixSum: MTLComputePipelineState
    private let compact: MTLComputePipelineState
    private let transitions: MTLBuffer
    private let transitionShift: UInt32
    private let rootHasChildren: (UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32)
    private let classes: MTLBuffer
    private let boundaryMasks: (UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32)


    init(engine: Engine, vocab: Vocab) throws {
        self.tokenizeChunks = try engine.pipeline("trie_tokenizer_chunked")
        self.prefixSum = try engine.pipeline("prefix_sum")
        self.compact = try engine.pipeline("trie_tokenizer_compact")

        let table = try TrieCompiler.transitionTable(vocab: vocab)
        self.transitions = try engine.makeBuffer(bytes: table.slots)
        self.transitionShift = table.shift
        self.rootHasChildren = table.rootHasChildren
        self.classes = try engine.makeBuffer(bytes: PreTokenizer.classTable)
        self.boundaryMasks = PreTokenizer.boundaryMasks
    }


    func encode(
        into commandBuffer: MTLCommandBuffer,
        slot: TrieEncodingSlot,
        inputOverride: MTLBuffer? = nil,
        outputOverride: MTLBuffer? = nil
    ) throws {
        let encoder = try commandBuffer.makeComputeEncoder()

        var trieParams = TrieParams(
            input_length: UInt32(slot.byteCount),
            num_chunks: UInt32(slot.chunkCount),
            chunk_size: UInt32(slot.chunkSize),
            boundary: boundaryMasks,
            root_has_children: rootHasChildren
        )
        var prefixParams = PrefixSumParams(num_chunks: UInt32(slot.chunkCount))
        var compactParams = CompactTrieParams(num_chunks: UInt32(slot.chunkCount))
        var shift = transitionShift

        let chunkThreads = (slot.chunkCount + 255) / 256 * 256
        encoder.setComputePipelineState(tokenizeChunks)
        encoder.setBuffer(inputOverride ?? slot.input, offset: 0, index: 0)
        encoder.setBuffer(slot.chunkTokens, offset: 0, index: 1)
        encoder.setBuffer(slot.chunkCounts, offset: 0, index: 2)
        encoder.setBytes(&trieParams, length: MemoryLayout<TrieParams>.stride, index: 3)
        encoder.setBuffer(slot.chunkStarts, offset: 0, index: 4)
        encoder.setBuffer(transitions, offset: 0, index: 5)
        encoder.setBytes(&shift, length: 4, index: 6)
        encoder.setBuffer(classes, offset: 0, index: 7)
        encoder.dispatchThreads(
            GPUDispatch.grid1D(chunkThreads),
            threadsPerThreadgroup: GPUDispatch.threadgroup256
        )

        encoder.setComputePipelineState(prefixSum)
        encoder.setBuffer(slot.chunkCounts, offset: 0, index: 0)
        encoder.setBuffer(slot.chunkOffsets, offset: 0, index: 1)
        encoder.setBuffer(slot.totalTokens, offset: 0, index: 2)
        encoder.setBytes(&prefixParams, length: MemoryLayout<PrefixSumParams>.stride, index: 3)
        encoder.dispatchThreadgroups(
            GPUDispatch.singleGroup,
            threadsPerThreadgroup: GPUDispatch.threadgroup256
        )

        let compactGroups = (slot.chunkCount + 7) / 8 /* one 32-lane SIMD group per chunk */
        encoder.setComputePipelineState(compact)
        encoder.setBuffer(slot.chunkTokens, offset: 0, index: 0)
        encoder.setBuffer(slot.chunkCounts, offset: 0, index: 1)
        encoder.setBuffer(slot.chunkOffsets, offset: 0, index: 2)
        encoder.setBuffer(outputOverride ?? slot.output, offset: 0, index: 3)
        encoder.setBytes(&compactParams, length: MemoryLayout<CompactTrieParams>.stride, index: 4)
        encoder.setBuffer(slot.chunkStarts, offset: 0, index: 5)
        encoder.dispatchThreadgroups(
            GPUDispatch.grid1D(compactGroups),
            threadsPerThreadgroup: GPUDispatch.threadgroup256
        )

        encoder.endEncoding()
    }
}
