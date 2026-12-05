/*
 * DxftJSON.swift
 *
 * Byte-exact CSR JSON serializer and strict `[[UInt8]]` parser for `.dxft`
 * vocabularies, constructing flat `Vocab` storage directly without Foundation
 * intermediate arrays.
 */

import Foundation


extension Dxft {
    private static let asciiTab: UInt8          = 0x09
    private static let asciiLineFeed: UInt8     = 0x0A
    private static let asciiCarriageRet: UInt8  = 0x0D
    private static let asciiSpace: UInt8        = 0x20
    private static let asciiComma: UInt8        = 0x2C
    private static let asciiZero: UInt8         = 0x30
    private static let asciiNine: UInt8         = 0x39
    private static let asciiOpenBracket: UInt8  = 0x5B
    private static let asciiCloseBracket: UInt8 = 0x5D


    /* Produces the exact bytes of `JSONEncoder().encode(entries)` directly from CSR storage. */
    static func encodeByteArrays(_ vocab: Vocab) -> Data {
        let entryCount = vocab.size
        var out: [UInt8] = []
        out.reserveCapacity(vocab.bytes.count * 4 + entryCount * 2 + 2)
        out.append(asciiOpenBracket)

        vocab.bytes.withUnsafeBufferPointer { rawBytes in
            vocab.offsets.withUnsafeBufferPointer { offsets in
                for entryIndex in 0..<entryCount {
                    if entryIndex > 0 {
                        out.append(asciiComma)
                    }

                    out.append(asciiOpenBracket)
                    let start = Int(offsets[entryIndex])
                    let end = Int(offsets[entryIndex + 1])

                    for pos in start..<end {
                        if pos > start {
                            out.append(asciiComma)
                        }

                        let byte = rawBytes[pos]

                        if byte < 10 {
                            out.append(asciiZero + byte)
                        } else if byte < 100 {
                            out.append(asciiZero + byte / 10)
                            out.append(asciiZero + byte % 10)
                        } else {
                            out.append(asciiZero + byte / 100)
                            out.append(asciiZero + (byte / 10) % 10)
                            out.append(asciiZero + byte % 10)
                        }
                    }

                    out.append(asciiCloseBracket)
                }
            }
        }

        out.append(asciiCloseBracket)
        return Data(out)
    }


    /* Strict parser for `[[UInt8]]` JSON directly into a flat `Vocab`; returns `nil` on any syntax error. */
    static func parseVocab(_ data: Data, range: Range<Int>? = nil) -> Vocab? {
        return data.withUnsafeBytes { raw -> Vocab? in
            guard let rawPtr = raw.baseAddress?.assumingMemoryBound(to: UInt8.self) else {
                return nil
            }

            let slice = range ?? (0..<raw.count)
            let base = rawPtr.advanced(by: slice.lowerBound)
            let length = slice.count
            var cursor = 0

            func skipWhitespace() {
                while cursor < length {
                    let byte = base[cursor]
                    let isSpace = byte == asciiSpace
                        || byte == asciiLineFeed
                        || byte == asciiTab
                        || byte == asciiCarriageRet

                    if !isSpace {
                        break
                    }

                    cursor += 1
                }
            }

            skipWhitespace()

            if cursor >= length || base[cursor] != asciiOpenBracket {
                return nil
            }

            cursor += 1
            skipWhitespace()

            var flatBytes: [UInt8] = []
            var offsets: [UInt32] = [0]

            if cursor < length && base[cursor] == asciiCloseBracket {
                cursor += 1
                skipWhitespace()
                return (cursor == length) ? Vocab(bytes: flatBytes, offsets: offsets, maxEntryLength: 0) : nil
            }

            flatBytes.reserveCapacity(length / 3)
            offsets.reserveCapacity(max(272, length / 16))
            var maxEntryLen = 0

            outerLoop: while true {
                skipWhitespace()

                if cursor >= length || base[cursor] != asciiOpenBracket {
                    return nil
                }

                cursor += 1
                skipWhitespace()

                let entryStart = flatBytes.count

                if cursor < length && base[cursor] == asciiCloseBracket {
                    cursor += 1
                } else {
                    while true {
                        skipWhitespace()

                        if cursor >= length || base[cursor] < asciiZero || base[cursor] > asciiNine {
                            return nil
                        }

                        let hasLeadingZero = base[cursor] == asciiZero
                        var value = 0
                        var digitCount = 0

                        while cursor < length && base[cursor] >= asciiZero && base[cursor] <= asciiNine {
                            value = value * 10 + Int(base[cursor] - asciiZero)
                            cursor += 1
                            digitCount += 1

                            if value > 255 {
                                return nil
                            }
                        }

                        if hasLeadingZero && digitCount > 1 {
                            return nil
                        }

                        flatBytes.append(UInt8(value))
                        skipWhitespace()

                        if cursor >= length {
                            return nil
                        }

                        if base[cursor] == asciiComma {
                            cursor += 1
                            continue
                        }

                        if base[cursor] == asciiCloseBracket {
                            cursor += 1
                            break
                        }

                        return nil
                    }
                }

                let entryLen = flatBytes.count - entryStart

                if entryLen > maxEntryLen {
                    maxEntryLen = entryLen
                }

                if flatBytes.count > Int(UInt32.max) {
                    return nil
                }

                offsets.append(UInt32(flatBytes.count))
                skipWhitespace()

                if cursor >= length {
                    return nil
                }

                if base[cursor] == asciiComma {
                    cursor += 1
                    continue outerLoop
                }

                if base[cursor] == asciiCloseBracket {
                    cursor += 1
                    break outerLoop
                }

                return nil
            }

            skipWhitespace()
            return (cursor == length) ? Vocab(bytes: flatBytes, offsets: offsets, maxEntryLength: maxEntryLen) : nil
        }
    }
}
