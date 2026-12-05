@testable import MetalBPE

/// Reference for `TrieEncoder`: greedy longest match written for clarity,
/// independent of the trie and the GPU. Far too slow for real inputs.
enum ReferenceEncoder {
    /// Vocabulary entries grouped by first byte, longest first.
    typealias Index = [UInt8: [(id: Int, bytes: [UInt8])]]

    static func buildIndex(vocab: [[UInt8]]) -> Index {
        var byFirstByte: Index = [:]
        for (id, bytes) in vocab.enumerated() where !bytes.isEmpty {
            byFirstByte[bytes[0], default: []].append((id: id, bytes: bytes))
        }
        for (key, list) in byFirstByte {
            byFirstByte[key] = list.sorted { $0.bytes.count > $1.bytes.count }
        }
        return byFirstByte
    }

    static func encode(bytes: [UInt8], index: Index) -> [UInt32] {
        var tokens: [UInt32] = []
        tokens.reserveCapacity(bytes.count / 2)
        var i = 0
        let n = bytes.count

        while i < n {
            var bestId = UInt32(bytes[i])
            var bestLen = 1
            for candidate in index[bytes[i]] ?? [] {
                let len = candidate.bytes.count
                if len <= bestLen { break }
                if i + len > n { continue }
                if (1..<len).allSatisfy({ bytes[i + $0] == candidate.bytes[$0] }) {
                    bestId = UInt32(candidate.id)
                    bestLen = len
                    break
                }
            }
            tokens.append(bestId)
            i += bestLen
        }
        return tokens
    }
}
