/*
 * TrieEncoder.swift
 *
 * Greedy longest-match encoding on the GPU (`Shaders/Codec.metal`), cutting chunks
 * and streaming 4 MB triple-buffered passes only on pre-tokenizer word boundaries.
 *
 *   SETUP     pass pipeline compilation and three ring slots
 *   MEMORY    single-pass and 3-slot event-serialized in-memory encoding
 *   FILES     streaming `read(2)` / `FileHandle` encoding with bounded memory
 *   RING      3-slot `MTLEvent`-serialized submission and completion tracking
 */

import Foundation
import Metal


final class TrieEncoder {
    static let fileChunkBytes = 4 << 20
    static let slotCount = 3

    let engine: Engine
    let passBytes: Int

    private let pass: TrieEncodingPass
    private let slots: [TrieEncodingSlot]
    private let passEvent: MTLEvent?
    private var nextEventTicket: UInt64 = 0


    /* ============================================================
     * SETUP
     * ============================================================ */

    init(engine: Engine, vocab: Vocab, passBytes: Int = fileChunkBytes) throws {
        precondition(passBytes >= 2, "passes must hold at least two bytes")

        self.engine = engine
        self.passBytes = passBytes
        self.pass = try TrieEncodingPass(engine: engine, vocab: vocab)
        self.slots = try (0..<Self.slotCount).map { _ in try TrieEncodingSlot(engine: engine) }
        self.passEvent = engine.device.makeEvent()
    }


    /* ============================================================
     * MEMORY
     * ============================================================ */

    func encode(bytes: [UInt8], chunkSize: Int = 512) throws -> [UInt32] {
        return try bytes.withUnsafeBufferPointer { byteBuffer in
            try encode(buffer: byteBuffer, chunkSize: chunkSize)
        }
    }


    /*
     * Synchronous zero-copy GPU-to-GPU encode:
     *   - Reads `input` directly on the GPU when `input.length >= ((byteCount + 7) & ~7)`
     *     (required by the 8-byte `uint2` read window in `Encoding.metal`; supports `.shared`
     *     and `.private` inputs). Shorter `.shared` buffers fall back to an internal staging copy.
     *   - Writes `UInt32` token ids into `output` when provided (must be >= `max(16, byteCount * 4)`
     *     bytes and must not alias `input`), or into a newly allocated owned `MTLBuffer`.
     *   - Returns only after GPU completion so the output buffer is immediately readable.
     */
    func encode(
        metalBuffer input: MTLBuffer,
        byteCount: Int,
        into output: MTLBuffer? = nil,
        chunkSize: Int = 512
    ) throws -> (tokens: MTLBuffer, count: Int) {
        if input.device !== engine.device {
            throw MetalBPEError.gpuUnavailable("input MTLBuffer belongs to a different Metal device")
        }
        if byteCount < 0 || byteCount > input.length {
            throw MetalBPEError.inputTooLarge(byteCount)
        }
        try Tokenizer.checkInputSize(byteCount)

        if let provided = output {
            if provided.device !== engine.device {
                throw MetalBPEError.gpuUnavailable("output MTLBuffer belongs to a different Metal device")
            }
            if provided === input {
                throw MetalBPEError.gpuUnavailable("input and output MTLBuffers must not alias")
            }
        }

        if byteCount == 0 {
            return (try output ?? engine.makeBuffer(length: 16), 0)
        }

        let neededOutputBytes = max(16, byteCount * 4)
        let outputBuffer: MTLBuffer
        if let provided = output {
            if provided.length < neededOutputBytes {
                throw MetalBPEError.inputTooLarge(byteCount)
            }
            outputBuffer = provided
        } else {
            outputBuffer = try engine.makeBuffer(length: neededOutputBytes)
        }

        let slot = slots[0]
        let alignedReadBytes = (byteCount + 7) & ~7
        let inputOverride: MTLBuffer?
        if input.length >= alignedReadBytes {
            inputOverride = input
        } else {
            if input.storageMode == .private {
                throw MetalBPEError.gpuUnavailable(
                    "private input MTLBuffer length (\(input.length)) must be >= 8-byte aligned tail (\(alignedReadBytes))"
                )
            }
            try slot.growInput(byteCount).contents().copyMemory(from: input.contents(), byteCount: byteCount)
            inputOverride = nil
        }

        try slot.prepareChunks(byteCount: byteCount, chunkSize: chunkSize)

        let commandBuffer = try engine.makeCommandBuffer()
        try pass.encode(
            into: commandBuffer,
            slot: slot,
            inputOverride: inputOverride,
            outputOverride: outputBuffer
        )
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        try commandBuffer.checkStatus(context: "encode")

        return (outputBuffer, slot.tokenCount)
    }


    /*
     * Encodes an in-memory buffer on the GPU: inputs up to `passBytes` finish in one
     * GPU round trip; larger inputs stream word-aligned passes across three ring slots.
     */
    func encode(buffer: UnsafeBufferPointer<UInt8>, chunkSize: Int = 512) throws -> [UInt32] {
        let totalBytes = buffer.count

        if totalBytes == 0 {
            return []
        }

        let base = buffer.baseAddress!

        if totalBytes <= passBytes {
            let slot = slots[0]
            try slot.growInput(totalBytes).contents().copyMemory(from: base, byteCount: totalBytes)
            try slot.prepareChunks(byteCount: totalBytes, chunkSize: chunkSize)
            try slot.growOutput(byteCount: totalBytes)

            let commandBuffer = try engine.makeCommandBuffer()
            try pass.encode(into: commandBuffer, slot: slot)
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            try commandBuffer.checkStatus(context: "encode")

            let count = slot.tokenCount

            if count == 0 {
                return []
            }

            let outPtr = slot.output!.contents().bindMemory(to: UInt32.self, capacity: count)
            return Array(UnsafeBufferPointer(start: outPtr, count: count))
        }

        var tokens: [UInt32] = []
        tokens.reserveCapacity(totalBytes / 3)

        var ring = PassRing(capacity: Self.slotCount)
        var previousTicket: UInt64?

        defer {
            ring.waitAllUnchecked()
        }

        func consume(_ slot: TrieEncodingSlot) {
            let count = slot.tokenCount

            if count > 0 {
                let outPtr = slot.output!.contents().bindMemory(to: UInt32.self, capacity: count)
                tokens.append(contentsOf: UnsafeBufferPointer(start: outPtr, count: count))
            }
        }

        var currentSlot = 0
        var offset = 0

        while offset < totalBytes {
            var passEnd = min(offset + passBytes, totalBytes)

            if passEnd < totalBytes {
                if let boundary = PreTokenizer.lastWordStart(base, after: offset, through: passEnd - 1) {
                    passEnd = boundary
                } else {
                    passEnd = PreTokenizer.nextWordStart(base, from: passEnd, end: totalBytes)
                }
            }

            let sliceLength = passEnd - offset
            let slot = slots[currentSlot]
            try slot.growInput(sliceLength).contents().copyMemory(
                from: base.advanced(by: offset),
                byteCount: sliceLength
            )
            try slot.prepareChunks(byteCount: sliceLength, chunkSize: chunkSize)
            try slot.growOutput(byteCount: sliceLength)

            let commandBuffer = try submitPass(slot, waitingOn: &previousTicket)
            try ring.pushAndDrainIfFull(slot: slot, commandBuffer: commandBuffer, consume: consume)

            currentSlot = (currentSlot + 1) % Self.slotCount
            offset = passEnd
        }

        try ring.drainAll(consume: consume)
        return tokens
    }


    /* ============================================================
     * FILES
     * ============================================================ */

    func encode(file inputURL: URL, to outputURL: URL) throws -> Int {
        let inHandle = try FileIO.openReadableFile(inputURL)
        defer { try? inHandle.close() }

        return try FileIO.writeAtomically(to: outputURL) { outHandle in
            try encode(descriptor: inHandle.fileDescriptor, path: inputURL.path, into: outHandle)
        }
    }


    /*
     * Streams `inputURL` through three ring-buffered GPU slots, carrying partial words
     * across pass boundaries so the output equals encoding the whole file in one piece.
     */
    func encode(file inputURL: URL, into outHandle: FileHandle, maxTokens: Int = .max) throws -> Int {
        let inHandle = try FileIO.openReadableFile(inputURL)
        defer { try? inHandle.close() }
        return try encode(
            descriptor: inHandle.fileDescriptor,
            path: inputURL.path,
            into: outHandle,
            maxTokens: maxTokens
        )
    }


    func encode(
        descriptor: Int32,
        path inputPath: String,
        into outHandle: FileHandle,
        maxTokens: Int = .max
    ) throws -> Int {
        var tokenCount = 0
        var ring = PassRing(capacity: Self.slotCount)
        var previousTicket: UInt64?

        defer {
            ring.waitAllUnchecked()
        }

        func consume(_ slot: TrieEncodingSlot) throws {
            let passTokens = slot.tokenCount

            if passTokens > maxTokens - tokenCount {
                throw MetalBPEError.tooManyTokensForDataset(limit: maxTokens)
            }

            tokenCount += passTokens

            if passTokens > 0 {
                let outputData = Data(
                    bytesNoCopy: slot.output!.contents(),
                    count: passTokens * 4,
                    deallocator: .none
                )
                try outHandle.write(contentsOf: outputData)
            }
        }

        var currentSlot = 0
        var carriedBytes = 0
        var endOfFile = false

        readingPasses: while !endOfFile {
            let slot = slots[currentSlot]
            var capacity = max(passBytes, 2 * carriedBytes)
            var staging = try slot.growInput(capacity).contents()
            var filled = carriedBytes
            var searchFloor = 0
            var cutOffset = 0

            while true {
                if filled < capacity {
                    let readResult = try FileIO.readUpTo(
                        descriptor: descriptor,
                        path: inputPath,
                        into: staging.advanced(by: filled),
                        count: capacity - filled
                    )
                    filled += readResult.bytesRead
                    if readResult.endOfFile {
                        endOfFile = true
                    }
                }

                if filled == 0 {
                    break readingPasses
                }

                if endOfFile {
                    cutOffset = filled
                    break
                }

                let bytePtr = staging.assumingMemoryBound(to: UInt8.self)

                if let boundary = PreTokenizer.lastWordStart(bytePtr, after: searchFloor, through: filled - 1) {
                    cutOffset = boundary
                    break
                }

                /* Single word spans the entire buffer: double capacity until the word ends. */
                searchFloor = max(0, filled - 1)
                capacity *= 2
                staging = try slot.growInputPreserving(filled: filled, newCapacity: capacity)
            }

            try slot.prepareChunks(byteCount: cutOffset, chunkSize: 512)
            try slot.growOutput(byteCount: cutOffset)

            let commandBuffer = try submitPass(slot, waitingOn: &previousTicket)
            try ring.pushAndDrainIfFull(slot: slot, commandBuffer: commandBuffer, consume: consume)

            let nextSlot = slots[(currentSlot + 1) % Self.slotCount]
            carriedBytes = filled - cutOffset

            if carriedBytes > 0 {
                let nextStaging = try nextSlot.growInput(max(passBytes, 2 * carriedBytes)).contents()
                nextStaging.copyMemory(from: staging.advanced(by: cutOffset), byteCount: carriedBytes)
            }

            currentSlot = (currentSlot + 1) % Self.slotCount
        }

        try ring.drainAll(consume: consume)
        return tokenCount
    }


    /* ============================================================
     * RING
     * ============================================================ */

    private struct PendingPass {
        let slot: TrieEncodingSlot
        let commandBuffer: MTLCommandBuffer
    }


    private struct PassRing {
        private var entries: [PendingPass?]
        private var head = 0
        private var count = 0

        init(capacity: Int) {
            self.entries = [PendingPass?](repeating: nil, count: capacity)
        }

        mutating func pushAndDrainIfFull(
            slot: TrieEncodingSlot,
            commandBuffer: MTLCommandBuffer,
            consume: (TrieEncodingSlot) throws -> Void
        ) throws {
            let tailIndex = (head + count) % entries.count
            entries[tailIndex] = PendingPass(slot: slot, commandBuffer: commandBuffer)
            count += 1

            if count == entries.count {
                try drainOldest(consume: consume)
            }
        }

        mutating func drainAll(consume: (TrieEncodingSlot) throws -> Void) throws {
            while count > 0 {
                try drainOldest(consume: consume)
            }
        }

        mutating func waitAllUnchecked() {
            while count > 0 {
                entries[head]?.commandBuffer.waitUntilCompleted()
                entries[head] = nil
                head = (head + 1) % entries.count
                count -= 1
            }
        }

        private mutating func drainOldest(consume: (TrieEncodingSlot) throws -> Void) throws {
            let oldest = entries[head]!
            entries[head] = nil
            head = (head + 1) % entries.count
            count -= 1

            oldest.commandBuffer.waitUntilCompleted()
            try oldest.commandBuffer.checkStatus(context: "encode")
            try consume(oldest.slot)
        }
    }


    /*
     * Commits one 4 MB pass while keeping GPU execution strictly serial across passes:
     * the CPU queues up to `slotCount` passes ahead without overlapping two passes on the GPU.
     */
    private func submitPass(_ slot: TrieEncodingSlot, waitingOn previousTicket: inout UInt64?) throws -> MTLCommandBuffer {
        let commandBuffer = try engine.makeCommandBuffer()

        if let event = passEvent, let waitTicket = previousTicket {
            commandBuffer.encodeWaitForEvent(event, value: waitTicket)
        }

        try pass.encode(into: commandBuffer, slot: slot)

        if let event = passEvent {
            nextEventTicket += 1
            commandBuffer.encodeSignalEvent(event, value: nextEventTicket)
            previousTicket = nextEventTicket
        }

        commandBuffer.commit()
        return commandBuffer
    }
}
