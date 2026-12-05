/*
 * TransitionTable.swift
 *
 * Packed 8-byte two-choice cuckoo transition table (`TrieCompiler.TransitionTable`)
 * consumed by `trie_tokenizer_chunked` on the GPU, plus host-side step lookup.
 */

import Foundation


extension TrieCompiler {
    /*
     * Two `UInt32`s (8 bytes) per cuckoo slot:
     *   word 0: bits 0..26 = (node << 8 | byte), bit 27 = hasToken,
     *           bits 28..30 = child[16..18],
     *           bit 31 = noEvicted (1 when no key with this primary slot lives in its
     *                    secondary slot; empty slots are 0xFFFFFFFF and also set bit 31)
     *   word 1: bits 0..15 = token id, bits 16..31 = child[0..15]
     *
     * Capping `maxNodes` at `(1 << 19) - 1` keeps `(node << 8) | byte <= 0x07FFFEFF`,
     * reserving `rawKey == 0x07FFFFFF` exclusively for empty slots (`0xFFFFFFFF`).
     */
    struct TransitionTable {
        static let rawKeyMask: UInt32   = 0x07FF_FFFF
        static let hasTokenBit: UInt32  = 0x0800_0000
        static let noEvictedBit: UInt32 = 0x8000_0000
        static let maxNodes             = (1 << 19) - 1
        static let maxEvictions         = 500

        private static let hash1Mul: UInt32   = 0x9E37_79B1
        private static let hash2Shift: UInt32 = 15
        private static let hash2Mul: UInt32   = 0x2C1B_3C6D

        let slots: [UInt32]
        let shift: UInt32
        let rootHasChildren: (UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32)


        static func hash1(_ key: UInt32) -> UInt32 {
            return key &* hash1Mul
        }


        static func hash2(_ key: UInt32) -> UInt32 {
            return (key ^ (key >> hash2Shift)) &* hash2Mul
        }


        static func pack(key: UInt32, child: UInt32, token: UInt32) -> (UInt32, UInt32) {
            let tokenFlag: UInt32 = (token != TrieCompiler.invalidToken) ? hasTokenBit : 0
            let word0 = key | tokenFlag | ((child >> 16) << 28)
            let word1 = (token & 0xFFFF) | ((child & 0xFFFF) << 16)
            return (word0, word1)
        }


        private static func unpack(word0: UInt32, word1: UInt32) -> (child: UInt32, token: UInt32) {
            let child = (word1 >> 16) | (((word0 >> 28) & 7) << 16)
            let hasToken = (word0 & hasTokenBit) != 0
            let token = hasToken ? (word1 & 0xFFFF) : TrieCompiler.invalidToken
            return (child, token)
        }


        /* Child node (`0` when `byte` reaches a leaf) and token id after `node`, or `nil`. */
        func step(node: UInt32, byte: UInt8) -> (child: UInt32, token: UInt32)? {
            if node == 0 {
                let byteVal = UInt32(byte)
                let maskWord: UInt32 = switch byteVal >> 5 {
                case 0: rootHasChildren.0
                case 1: rootHasChildren.1
                case 2: rootHasChildren.2
                case 3: rootHasChildren.3
                case 4: rootHasChildren.4
                case 5: rootHasChildren.5
                case 6: rootHasChildren.6
                default: rootHasChildren.7
                }
                let hasChildren = ((maskWord >> (byteVal & 31)) & 1) != 0
                return (hasChildren ? byteVal + 1 : 0, byteVal)
            }

            let key = (node << 8) | UInt32(byte)
            let offsetA = Int(Self.hash1(key) >> shift) * 2
            let word0A = slots[offsetA]

            if (word0A & Self.rawKeyMask) == key {
                return Self.unpack(word0: word0A, word1: slots[offsetA + 1])
            }

            if (word0A & Self.noEvictedBit) != 0 {
                return nil
            }

            let offsetB = Int(Self.hash2(key) >> shift) * 2
            let word0B = slots[offsetB]

            if (word0B & Self.rawKeyMask) == key {
                return Self.unpack(word0: word0B, word1: slots[offsetB + 1])
            }

            return nil
        }
    }
}
