/*
 * PreTokenizer.swift
 *
 * Byte classes and two-byte word-boundary rules shared by training (WordCounter)
 * and chunked encoding (TrieEncoder).
 *
 *   CLASSES     the six byte classes and the 256-byte lookup table
 *   BOUNDARIES  whether a word begins between two adjacent bytes, and span scans
 */

import Foundation


enum PreTokenizer {

    /* ============================================================
     * CLASSES
     * ============================================================ */

    static let classCount = 6

    private static let classLetter: UInt8      = 0
    private static let classDigit: UInt8       = 1
    private static let classSpace: UInt8       = 2
    private static let classPunctuation: UInt8 = 3
    private static let classNewline: UInt8     = 4
    private static let classApostrophe: UInt8  = 5


    /* A byte's class: letter (ASCII letters and >= 0x80), digit, space, punctuation, LF, or `'`. */
    static func charClass(_ byte: UInt8) -> UInt8 {
        if byte == 0x0A {
            return classNewline
        }

        if byte == 0x27 {
            return classApostrophe
        }

        if byte == 0x20 {
            return classSpace
        }

        if byte >= 0x30 && byte <= 0x39 {
            return classDigit
        }

        if byte >= 0x80 {
            return classLetter
        }

        if byte >= 0x61 && byte <= 0x7A {
            return classLetter
        }

        if byte >= 0x41 && byte <= 0x5A {
            return classLetter
        }

        return classPunctuation
    }


    /* `charClass` for every byte 0..255, uploaded directly to the GPU kernels. */
    static let classTable: [UInt8] = (0...255).map { byte in
        charClass(UInt8(byte))
    }


    /* Precomputed 8-word boundary bitmask table shared by GPU pre-tokenizer kernels. */
    static let boundaryMasks: (UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32) = {
        var masks = [UInt32](repeating: 0, count: 8)

        for prevClass in 0..<classCount {
            for curClass in 0..<classCount {
                if isClassBoundary(prevCls: UInt8(prevClass), cls: UInt8(curClass)) {
                    masks[prevClass] |= 1 << curClass
                }
            }
        }

        return (masks[0], masks[1], masks[2], masks[3], masks[4], masks[5], masks[6], masks[7])
    }()


    /* ============================================================
     * BOUNDARIES
     * ============================================================ */

    /*
     * True when a word begins at a byte of `cls` following `prevCls`:
     *   - newlines attach to the word before them and end it;
     *   - an apostrophe attaches to letters after it (`'s`, `'da`), else acts as punctuation;
     *   - spaces attach to whatever follows them (`" the"`, `" 42"`, `" ?"`).
     */
    static func isClassBoundary(prevCls: UInt8, cls: UInt8) -> Bool {
        if cls == classNewline {
            return false
        }

        if prevCls == classNewline {
            return true
        }

        if prevCls == classApostrophe && cls == classLetter {
            return false
        }

        let prevEffective = (prevCls == classApostrophe) ? classPunctuation : prevCls
        let curEffective = (cls == classApostrophe) ? classPunctuation : cls

        if prevEffective == classSpace {
            return false
        }

        if curEffective == classSpace {
            return true
        }

        return curEffective != prevEffective
    }


    /* `wordBoundary[prev << 8 | cur]`: true when a word starts at `cur` after `prev`. */
    static let wordBoundary: [Bool] = (0..<65_536).map { pair in
        let prevByte = UInt8(pair >> 8)
        let curByte = UInt8(pair & 0xFF)
        return isClassBoundary(prevCls: charClass(prevByte), cls: charClass(curByte))
    }


    /* Raw pointer to `wordBoundary` for tight pass-cutting scans (allocated once). */
    nonisolated(unsafe) private static let boundaryTable: UnsafePointer<Bool> = {
        let table = UnsafeMutablePointer<Bool>.allocate(capacity: 65_536)
        table.initialize(from: wordBoundary, count: 65_536)
        return UnsafePointer(table)
    }()


    /* True when a word begins at `bytes[index]` (requires `index >= 1`). */
    @inline(__always)
    static func startsWord(_ bytes: UnsafePointer<UInt8>, at index: Int) -> Bool {
        let pair = Int(bytes[index - 1]) << 8 | Int(bytes[index])
        return boundaryTable[pair]
    }


    /* The last word start in `(lower + 1)...upper`, or `nil` when none exists. */
    @inline(__always)
    static func lastWordStart(_ bytes: UnsafePointer<UInt8>, after lower: Int, through upper: Int) -> Int? {
        var index = upper

        while index > lower {
            if startsWord(bytes, at: index) {
                return index
            }

            index -= 1
        }

        return nil
    }


    /* The first word start in `from..<end`, or `end` when none exists. */
    @inline(__always)
    static func nextWordStart(_ bytes: UnsafePointer<UInt8>, from: Int, end: Int) -> Int {
        var index = from

        while index < end && !startsWord(bytes, at: index) {
            index += 1
        }

        return index
    }
}
