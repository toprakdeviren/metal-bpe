/*
 * WordCounter.swift
 *
 * GPU pre-tokenizing and distinct-word extraction (`Shaders/WordCounter.metal`),
 * producing `ushort` symbol streams and `uint4` word metadata in first-occurrence
 * order without sorting.
 *
 *   ENTRY POINTS   reading files or byte arrays into GPU word layouts
 *   FILE STREAM    16 MiB word-aligned `read(2)` overlapped with `MTLEvent`-chained GPU insert
 *   MEMORY INPUT   parallel slice copy into a tail-padded shared `MTLBuffer`
 *   CAPACITY       initial hash-table sizing and doubling retry policy
 */

import Foundation
import Metal


enum WordCounter {
    static let span = 64
    static let maxProbe: UInt32 = 64
    static let blockWords = 1024
    static let maxTableSlots = 1 << 27
    static let fileSliceBytes = 16 << 20

    /*
     * Minimum unread margin kept between a streamed slice's `range_end` cut and `filled`:
     * `ByteWindow` reads aligned 8-byte `uint2` pairs up to `range_end + 6 <= filled - 11`,
     * while subsequent CPU `read(2)` calls write strictly at offsets `>= filled`.
     */
    private static let sliceTailGuard = 17


    /* ============================================================
     * ENTRY POINTS
     * ============================================================ */

    /*
     * Streams `url` in 16 MiB slices overlapped with GPU `wc_insert`, then orders and
     * packs `wordSyms` and `wordMeta` on the GPU; drops temporary buffers via `autoreleasepool`.
     */
    static func wordLayoutGPU(
        contentsOf url: URL,
        limit: Int?,
        fileSliceBytes: Int = fileSliceBytes,
        longWordThreshold: Int = TrainingPipeline.defaultLongWordThreshold,
        engine: Engine
    ) throws -> GPUWordLayout {
        return try autoreleasepool {
            return try streamFileIntoGPU(
                url,
                limit: limit,
                sliceBytes: fileSliceBytes,
                longWordThreshold: longWordThreshold,
                engine: engine
            )
        }
    }


    static func wordLayoutGPU(
        in bytes: [UInt8],
        longWordThreshold: Int = TrainingPipeline.defaultLongWordThreshold,
        engine: Engine
    ) throws -> GPUWordLayout {
        return try autoreleasepool {
            let byteCount = bytes.count

            if byteCount == 0 {
                return try GPUWordLayout.empty(engine: engine, totalWords: 0)
            }

            try Tokenizer.checkInputSize(byteCount)
            let inputBuffer = try copyToInputBuffer(bytes, engine: engine)
            return try countToGPU(
                input: inputBuffer,
                length: byteCount,
                initialSlots: nil,
                longWordThreshold: longWordThreshold,
                engine: engine
            )
        }
    }


    /* ============================================================
     * FILE STREAM
     * ============================================================ */

    /*
     * Reads `url` into one shared `MTLBuffer` in word-aligned slices while dispatching
     * `MTLEvent`-serialized `wc_insert` passes on each completed slice.
     */
    private static func streamFileIntoGPU(
        _ url: URL,
        limit: Int?,
        sliceBytes requestedSliceBytes: Int,
        longWordThreshold: Int,
        engine: Engine
    ) throws -> GPUWordLayout {
        let handle = try FileIO.openReadableFile(url)
        defer { try? handle.close() }

        let fileSize = Int(try handle.seekToEnd())
        try handle.seek(toOffset: 0)

        let wantedBytes = limit.map { min($0, fileSize) } ?? fileSize
        try Tokenizer.checkInputSize(wantedBytes)

        if wantedBytes <= 0 {
            return try GPUWordLayout.empty(engine: engine, totalWords: 0)
        }

        let inputBuffer = try engine.makeBuffer(length: GPUBufferUtils.paddedLength(wantedBytes))
        let destination = inputBuffer.contents()
        let bytePointer = destination.assumingMemoryBound(to: UInt8.self)
        let classes = try engine.makeBuffer(bytes: PreTokenizer.classTable)
        let kernels = try WordCounterKernels(engine: engine)
        let slotCount = initialSlotCount(for: wantedBytes)

        let attempt = try WordCountingAttempt(
            engine: engine,
            input: inputBuffer,
            classes: classes,
            kernels: kernels,
            slotCount: slotCount,
            serializedSlices: true,
            longWordThreshold: longWordThreshold
        )
        defer {
            attempt.drainInFlightUnchecked()
        }

        let descriptor = handle.fileDescriptor
        let sliceBytes = max(64, requestedSliceBytes)
        var filled = 0
        var rangeStart = 0
        var searchFloor = 0
        var targetFill = min(sliceBytes, wantedBytes)
        var endOfFile = false

        while rangeStart < wantedBytes {
            if filled < targetFill && !endOfFile {
                let readResult = try FileIO.readUpTo(
                    descriptor: descriptor,
                    path: url.path,
                    into: destination.advanced(by: filled),
                    count: targetFill - filled
                )
                filled += readResult.bytesRead
                if readResult.endOfFile {
                    endOfFile = true
                }
            }

            let noUnreadBytesLeft = filled <= rangeStart

            if noUnreadBytesLeft {
                break
            }

            let reachedEnd = endOfFile || filled >= wantedBytes
            let cutEnd: Int

            if reachedEnd {
                cutEnd = filled
            } else {
                let searchCeiling = filled - sliceTailGuard
                let canSearchBoundary = searchCeiling > searchFloor

                if canSearchBoundary,
                   let boundary = PreTokenizer.lastWordStart(bytePointer, after: searchFloor, through: searchCeiling) {
                    cutEnd = boundary
                } else {
                    if canSearchBoundary {
                        searchFloor = searchCeiling
                    }

                    targetFill = min(wantedBytes, targetFill + sliceBytes)
                    continue
                }
            }

            try attempt.submitInsertSlice(
                byteCount: reachedEnd ? filled : wantedBytes,
                rangeStart: rangeStart,
                rangeEnd: cutEnd
            )

            rangeStart = cutEnd
            searchFloor = cutEnd
            targetFill = min(wantedBytes, filled + sliceBytes)
        }

        let actualLength = filled

        if actualLength == 0 {
            return try attempt.finishEmpty()
        }

        if let layout = try attempt.finishAfterStreamedInserts(length: actualLength) {
            return layout
        }

        /* Table overflowed on initial capacity: retry on the already-loaded `inputBuffer`. */
        return try countToGPU(
            input: inputBuffer,
            length: actualLength,
            initialSlots: slotCount << 1,
            longWordThreshold: longWordThreshold,
            engine: engine
        )
    }


    /* ============================================================
     * MEMORY INPUT
     * ============================================================ */

    private static func copyToInputBuffer(_ bytes: [UInt8], engine: Engine) throws -> MTLBuffer {
        let byteCount = bytes.count
        let inputBuffer = try engine.makeBuffer(length: GPUBufferUtils.paddedLength(byteCount))

        bytes.withUnsafeBytes { rawBytes in
            nonisolated(unsafe) let source = rawBytes.baseAddress!
            nonisolated(unsafe) let destination = inputBuffer.contents()
            let sliceCount = 16

            DispatchQueue.concurrentPerform(iterations: sliceCount) { slice in
                let start = byteCount * slice / sliceCount
                let end = byteCount * (slice + 1) / sliceCount
                (destination + start).copyMemory(from: source + start, byteCount: end - start)
            }
        }

        return inputBuffer
    }


    /* ============================================================
     * CAPACITY
     * ============================================================ */

    private static func initialSlotCount(for byteCount: Int) -> Int {
        var slotCount = 1 << 12

        while slotCount < byteCount / span {
            slotCount <<= 1
        }

        return slotCount
    }


    private static func countToGPU(
        input: MTLBuffer,
        length byteCount: Int,
        initialSlots: Int?,
        longWordThreshold: Int,
        engine: Engine
    ) throws -> GPUWordLayout {
        if byteCount == 0 {
            return try GPUWordLayout.empty(engine: engine, totalWords: 0)
        }

        let classes = try engine.makeBuffer(bytes: PreTokenizer.classTable)
        let kernels = try WordCounterKernels(engine: engine)
        var slotCount = initialSlots ?? initialSlotCount(for: byteCount)

        while slotCount <= maxTableSlots {
            let attempt = try WordCountingAttempt(
                engine: engine,
                input: input,
                classes: classes,
                kernels: kernels,
                slotCount: slotCount,
                serializedSlices: false,
                longWordThreshold: longWordThreshold
            )

            if let layout = try attempt.runFullBuffer(length: byteCount) {
                return layout
            }

            slotCount <<= 1
        }

        throw MetalBPEError.tooManyDistinctWords
    }
}
