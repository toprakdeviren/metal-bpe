/*
 * Vocab.swift
 *
 * Vocabulary entries in token-id order packed into one flat CSR byte array
 * (`bytes` and `offsets`), avoiding per-entry heap allocations.
 *
 *   STORAGE      flat byte buffer, offset table, and merge appending
 *   INSPECTION   size, slicing, base byte-alphabet check, and FNV-1a fingerprint
 */

import Foundation


struct Vocab {

    /* ============================================================
     * STORAGE
     * ============================================================ */

    private(set) var bytes: [UInt8]
    private(set) var offsets: [UInt32]
    private(set) var maxEntryLength: Int


    /* Starts with ids 0..255 mapped to the 256 single bytes. */
    init() {
        bytes = Array(0...255)
        bytes.reserveCapacity(512_000)

        offsets = Array(0...256)
        offsets.reserveCapacity(65_553)

        maxEntryLength = 1
    }


    init(bytes: [UInt8], offsets: [UInt32], maxEntryLength: Int) {
        self.bytes = bytes
        self.offsets = offsets
        self.maxEntryLength = maxEntryLength
    }


    init(entries: [[UInt8]]) {
        let totalBytes = entries.reduce(0) { sum, entry in
            sum + entry.count
        }

        var flatBytes: [UInt8] = []
        flatBytes.reserveCapacity(totalBytes)

        var entryOffsets: [UInt32] = []
        entryOffsets.reserveCapacity(entries.count + 1)
        entryOffsets.append(0)

        var longest = 0

        for entry in entries {
            flatBytes.append(contentsOf: entry)
            entryOffsets.append(UInt32(flatBytes.count))

            if entry.count > longest {
                longest = entry.count
            }
        }

        self.bytes = flatBytes
        self.offsets = entryOffsets
        self.maxEntryLength = longest
    }


    /* Appends the concatenation of `symbolA` and `symbolB`, returning the new entry's id. */
    @discardableResult
    mutating func addMerge(symbolA: Int, symbolB: Int) -> Int {
        let leftStart = Int(offsets[symbolA])
        let leftEnd = Int(offsets[symbolA + 1])
        let rightStart = Int(offsets[symbolB])
        let rightEnd = Int(offsets[symbolB + 1])
        let mergedLength = (leftEnd - leftStart) + (rightEnd - rightStart)

        bytes.reserveCapacity(bytes.count + mergedLength)

        for index in leftStart..<leftEnd {
            bytes.append(bytes[index])
        }

        for index in rightStart..<rightEnd {
            bytes.append(bytes[index])
        }

        offsets.append(UInt32(bytes.count))

        if mergedLength > maxEntryLength {
            maxEntryLength = mergedLength
        }

        return offsets.count - 2
    }


    /* Appends empty slots at the tail for the reserved special tokens. */
    mutating func reserveSpecials() {
        let tailOffset = UInt32(bytes.count)
        offsets.append(contentsOf: repeatElement(tailOffset, count: SpecialTokens.count))
    }


    /* ============================================================
     * INSPECTION
     * ============================================================ */

    var size: Int {
        return offsets.count - 1
    }


    subscript(id: Int) -> ArraySlice<UInt8> {
        let start = Int(offsets[id])
        let end = Int(offsets[id + 1])
        return bytes[start..<end]
    }


    /* True when ids 0..255 are the 256 single bytes in ascending order. */
    var hasByteAlphabet: Bool {
        if size < 256 {
            return false
        }

        for id in 0..<256 {
            let start = Int(offsets[id])
            let end = Int(offsets[id + 1])
            let matchesSingleByte = (end - start == 1) && (bytes[start] == UInt8(id))

            if !matchesSingleByte {
                return false
            }
        }

        return true
    }


    /*
     * Order-sensitive 32-bit FNV-1a digest over entry count and every entry
     * (16-bit length, raw bytes, 0xFF terminator; 0xFE for an empty entry).
     */
    var fingerprint: String {
        let fnvBasis: UInt32 = 0x811C_9DC5
        let fnvPrime: UInt32 = 0x0100_0193
        let emptyMarker: UInt8 = 0xFE
        let endMarker: UInt8 = 0xFF

        var hash = fnvBasis

        func mix(_ byte: UInt8) {
            hash = (hash ^ UInt32(byte)) &* fnvPrime
        }

        let entryCount = size
        let countWord = UInt32(entryCount)

        for shift in stride(from: 0, to: 32, by: 8) {
            mix(UInt8(truncatingIfNeeded: countWord >> UInt32(shift)))
        }

        bytes.withUnsafeBufferPointer { rawBytes in
            offsets.withUnsafeBufferPointer { entryOffsets in
                for id in 0..<entryCount {
                    let start = Int(entryOffsets[id])
                    let end = Int(entryOffsets[id + 1])
                    let length = end - start

                    if length == 0 {
                        mix(emptyMarker)
                        continue
                    }

                    mix(UInt8(truncatingIfNeeded: length))
                    mix(UInt8(truncatingIfNeeded: length >> 8))

                    for index in start..<end {
                        mix(rawBytes[index])
                    }

                    mix(endMarker)
                }
            }
        }

        return String(format: "%08x", hash)
    }
}
