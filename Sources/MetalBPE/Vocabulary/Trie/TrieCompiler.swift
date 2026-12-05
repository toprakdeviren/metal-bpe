/*
 * TrieCompiler.swift
 *
 * Compiles a flat `Vocab` into a packed two-choice cuckoo `TransitionTable`:
 * direct trie construction, leaf-id elision (`child = 0`), and reverse-order
 * cuckoo placement with `noEvictedBit` marking.
 */

import Foundation


enum TrieCompiler {
    static let invalidToken: UInt32 = 0xFFFF_FFFF


    /*
     * Builds the transition table directly from `vocab`:
     *   - single bytes 0..255 occupy fixed node ids 1..256 (root 0 is skipped on the GPU);
     *   - internal nodes at depth >= 2 receive compact ids starting at 257;
     *   - leaf nodes map to `child = 0` so the GPU emits them in one step.
     */
    static func transitionTable(vocab: Vocab) throws -> TransitionTable {
        if !vocab.hasByteAlphabet {
            throw MetalBPEError.invalidVocabularyFile("ids 0-255 are not the 256 single bytes")
        }

        let vocabCount = vocab.size

        var childHead = [Int32](repeating: -1, count: 257)
        childHead.reserveCapacity(vocabCount * 2)

        var nodeToken = [UInt32](repeating: invalidToken, count: 257)
        nodeToken.reserveCapacity(vocabCount * 2)

        for byte in 0..<256 {
            nodeToken[byte + 1] = UInt32(byte)
        }

        var edgeParent: [Int32] = []
        var edgeByte: [UInt8] = []
        var edgeChild: [Int32] = []
        var edgeNext: [Int32] = []
        edgeParent.reserveCapacity(vocabCount * 2)
        edgeByte.reserveCapacity(vocabCount * 2)
        edgeChild.reserveCapacity(vocabCount * 2)
        edgeNext.reserveCapacity(vocabCount * 2)

        try vocab.bytes.withUnsafeBufferPointer { rawBytes in
            try vocab.offsets.withUnsafeBufferPointer { offsets in
                for tokenId in 256..<vocabCount {
                    let start = Int(offsets[tokenId])
                    let end = Int(offsets[tokenId + 1])

                    if end - start < 2 {
                        continue
                    }

                    if tokenId > 0xFFFF {
                        throw MetalBPEError.invalidVocabularyFile(
                            "non-empty entry at id \(tokenId) exceeds 16-bit token limit"
                        )
                    }

                    var node = Int32(rawBytes[start]) + 1

                    for pos in (start + 1)..<end {
                        let sym = rawBytes[pos]
                        var nextNode: Int32 = -1
                        var edge = childHead[Int(node)]

                        while edge >= 0 {
                            if edgeByte[Int(edge)] == sym {
                                nextNode = edgeChild[Int(edge)]
                                break
                            }

                            edge = edgeNext[Int(edge)]
                        }

                        if nextNode < 0 {
                            nextNode = Int32(childHead.count)
                            childHead.append(-1)
                            nodeToken.append(invalidToken)

                            let newEdge = Int32(edgeByte.count)
                            edgeParent.append(node)
                            edgeByte.append(sym)
                            edgeChild.append(nextNode)
                            edgeNext.append(childHead[Int(node)])
                            childHead[Int(node)] = newEdge
                        }

                        node = nextNode
                    }

                    nodeToken[Int(node)] = UInt32(tokenId)
                }
            }
        }

        var remappedId = [UInt32](repeating: 0, count: childHead.count)
        var rootMask = [UInt32](repeating: 0, count: 8)

        for byte in 0..<256 {
            remappedId[byte + 1] = UInt32(byte + 1)

            if childHead[byte + 1] >= 0 {
                rootMask[byte >> 5] |= 1 << (byte & 31)
            }
        }

        var nextInternalId: UInt32 = 257

        for rawNode in 257..<childHead.count {
            if childHead[rawNode] >= 0 {
                remappedId[rawNode] = nextInternalId
                nextInternalId += 1
            }
        }

        if Int(nextInternalId) >= TransitionTable.maxNodes {
            throw MetalBPEError.invalidVocabularyFile(
                "trie exceeds \(TransitionTable.maxNodes - 1) internal nodes"
            )
        }

        let edgeCount = edgeByte.count
        var tableBits = 4

        while (1 << tableBits) < max(16, (edgeCount * 5) / 2) {
            tableBits += 1 /* keep cuckoo load factor <= 0.40 */
        }

        sizingLoop: while true {
            if tableBits >= 30 {
                throw MetalBPEError.invalidVocabularyFile("transition table exceeds maximum size")
            }

            let shift = UInt32(32 - tableBits)
            let slotCount = 1 << tableBits
            var slots = [UInt32](repeating: invalidToken, count: slotCount * 2)

            /* Insert rare late edges first so frequent early merges claim primary slots. */
            for edge in stride(from: edgeCount - 1, through: 0, by: -1) {
                let parent = remappedId[Int(edgeParent[edge])]
                let rawChild = Int(edgeChild[edge])
                let mappedChild = remappedId[rawChild]
                let token = nodeToken[rawChild]
                let key = (parent << 8) | UInt32(edgeByte[edge])

                var current = TransitionTable.pack(key: key, child: mappedChild, token: token)
                var slot = Int(TransitionTable.hash1(current.0 & TransitionTable.rawKeyMask) >> shift)
                var placed = false

                for _ in 0..<TransitionTable.maxEvictions {
                    let evicted = (slots[slot * 2], slots[slot * 2 + 1])
                    slots[slot * 2] = current.0
                    slots[slot * 2 + 1] = current.1

                    if evicted.0 == invalidToken {
                        placed = true
                        break
                    }

                    current = evicted
                    let evictedKey = current.0 & TransitionTable.rawKeyMask
                    let primarySlot = Int(TransitionTable.hash1(evictedKey) >> shift)
                    slot = (slot == primarySlot)
                        ? Int(TransitionTable.hash2(evictedKey) >> shift)
                        : primarySlot
                }

                if !placed {
                    tableBits += 1
                    continue sizingLoop
                }
            }

            /* Mark every occupied slot `noEvicted`, then clear primary slots whose keys landed in slot B. */
            for s in 0..<slotCount where slots[s * 2] != invalidToken {
                slots[s * 2] |= TransitionTable.noEvictedBit
            }

            for s in 0..<slotCount {
                let w0 = slots[s * 2]
                let placedKey = w0 & TransitionTable.rawKeyMask

                if placedKey == TransitionTable.rawKeyMask {
                    continue
                }

                let primarySlot = Int(TransitionTable.hash1(placedKey) >> shift)

                if primarySlot != s {
                    slots[primarySlot * 2] &= ~TransitionTable.noEvictedBit
                }
            }

            return TransitionTable(
                slots: slots,
                shift: shift,
                rootHasChildren: (
                    rootMask[0], rootMask[1], rootMask[2], rootMask[3],
                    rootMask[4], rootMask[5], rootMask[6], rootMask[7]
                )
            )
        }
    }
}
