/*
 * BufferUtilities.swift
 *
 * Shared Metal buffer sizing and growth helpers preserving caller-specific
 * tail-padding guarantees (e.g. 16-byte `uint2` window padding for input buffers
 * vs. unpadded growth for decoder staging buffers).
 */

import Metal


enum GPUBufferUtils {
    /* 16-byte tail guard so 8-byte `uint2` window loads stay strictly in bounds. */
    static let tailPaddingBytes = 16


    static func paddedLength(
        _ neededBytes: Int,
        minimum: Int = 16,
        tailPadding: Int = tailPaddingBytes
    ) -> Int {
        return (max(neededBytes, minimum) + tailPadding + 15) & ~15
    }
}


extension Engine {
    @discardableResult
    func growBuffer(
        _ buffer: inout MTLBuffer?,
        to neededBytes: Int,
        minimum: Int = 4096,
        tailPadding: Int = 0
    ) throws -> MTLBuffer {
        if tailPadding > 0 {
            let targetLength = GPUBufferUtils.paddedLength(
                neededBytes,
                minimum: minimum,
                tailPadding: tailPadding
            )

            if let existing = buffer, existing.length >= targetLength {
                return existing
            }

            let allocated = try makeBuffer(length: targetLength)
            buffer = allocated
            return allocated
        }

        if let existing = buffer, existing.length >= neededBytes {
            return existing
        }

        let allocated = try makeBuffer(length: max(neededBytes, minimum))
        buffer = allocated
        return allocated
    }
}
