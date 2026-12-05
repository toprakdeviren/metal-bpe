import Testing
import Foundation
@testable import MetalBPE

// Token-stream comparisons on a whole corpus (bench/README.md):
//
//   METALBPE_TOKCMP_VOCAB=bench/out/ours_1g_16384.dxft swift test -c release --filter "TokenCompare/gpuVersusCPU"
//     GPU encoder (production, chunked) vs an independent CPU greedy
//     longest-match over the whole file in one piece; writes the CPU stream
//     next to the vocabulary as *_cpu_greedy.bin.
//
//   METALBPE_DIFF_VOCAB=… METALBPE_DIFF_A=a.bin METALBPE_DIFF_B=b.bin swift test -c release --filter "TokenCompare/diffStreams"
//     Region diff of any two raw UInt32 token streams over the same corpus.
@Suite("TokenCompare", .serialized)
struct TokenCompareTests {
    static let env = ProcessInfo.processInfo.environment
    static let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent()
    static func url(_ path: String) -> URL { URL(fileURLWithPath: path, relativeTo: root) }

    @Test(.enabled(if: env["METALBPE_TOKCMP_VOCAB"] != nil))
    func gpuVersusCPU() throws {
        let vocabURL = Self.url(Self.env["METALBPE_TOKCMP_VOCAB"]!)
        let corpus = Self.url(Self.env["METALBPE_TOKCMP_INPUT"] ?? "data/enwik9")
        let tok = try Tokenizer(contentsOf: vocabURL)
        let entries = tok.vocab.entries

        let interior = entries.filter { $0.dropFirst().contains(0x20) }
        let multiSpace = entries.filter { $0.starts(with: [0x20, 0x20]) }
        print("TOKCMP vocab \(entries.count): entries with a space after byte 0: \(interior.count) (starting with two spaces: \(multiSpace.count))")

        let gpuURL = vocabURL.deletingPathExtension().appendingPathExtension("gpu.bin")
        let t0 = Date()
        let gpuCount = try tok.encode(contentsOf: corpus, to: gpuURL)
        print(String(format: "TOKCMP GPU   %d tokens in %.3f s", gpuCount, Date().timeIntervalSince(t0)))

        let bytes = try readTestFile(corpus, limit: nil)
        let t1 = Date()
        let cpu = greedy(bytes, trie: ReferenceTrie(vocab: entries))
        print(String(format: "TOKCMP CPU   %d tokens in %.3f s (single thread, whole file in one piece)",
                     cpu.count, Date().timeIntervalSince(t1)))
        // Entries the greedy encoder never emits on this corpus (the 16 empty
        // special-token slots excluded). Mostly intermediate merges that a
        // longer entry always covers.
        var used = [Bool](repeating: false, count: entries.count)
        for t in cpu { used[Int(t)] = true }
        let learned = entries.count - SpecialTokens.count
        let deadBytes = (0..<256).filter { !used[$0] }.count
        let deadMerges = (256..<learned).filter { !used[$0] }.count
        print("TOKCMP dead entries: \(deadBytes) of 256 bytes, \(deadMerges) of \(learned - 256) merges")
        let cpuURL = URL(fileURLWithPath: vocabURL.deletingPathExtension().path + "_cpu_greedy.bin")
        try cpu.withUnsafeBytes { try Data($0).write(to: cpuURL) }

        let gpu = try Data(contentsOf: gpuURL).withUnsafeBytes { Array($0.bindMemory(to: UInt32.self)) }
        try? FileManager.default.removeItem(at: gpuURL)
        report(diff(gpu, cpu, entries, bytes), labelA: "GPU", labelB: "CPU greedy", bytes: bytes)
    }

    @Test(.enabled(if: env["METALBPE_DIFF_A"] != nil))
    func diffStreams() throws {
        let tok = try Tokenizer(contentsOf: Self.url(Self.env["METALBPE_DIFF_VOCAB"]!))
        let bytes = try readTestFile(Self.url(Self.env["METALBPE_DIFF_INPUT"] ?? "data/enwik9"), limit: nil)
        func load(_ k: String) throws -> [UInt32] {
            try Data(contentsOf: Self.url(Self.env[k]!)).withUnsafeBytes { Array($0.bindMemory(to: UInt32.self)) }
        }
        let a = try load("METALBPE_DIFF_A"), b = try load("METALBPE_DIFF_B")
        report(diff(a, b, tok.vocab.entries, bytes), labelA: Self.env["METALBPE_DIFF_A_LABEL"] ?? "A",
               labelB: Self.env["METALBPE_DIFF_B_LABEL"] ?? "B", bytes: bytes)
    }

    /// Independent sorted-edge CPU trie oracle for `gpuVersusCPU`, sharing
    /// nothing with `TrieCompiler`'s cuckoo transition table or GPU chunking.
    private struct ReferenceTrie {
        let nodes: [UInt32]
        let edges: [UInt32]

        init(vocab: [[UInt8]]) {
            var children: [[UInt8: Int]] = [[:]]
            var tokens: [UInt32] = [TrieCompiler.invalidToken]
            for (id, bytes) in vocab.enumerated() where !bytes.isEmpty {
                var node = 0
                for b in bytes {
                    if let next = children[node][b] {
                        node = next
                    } else {
                        let next = children.count
                        children.append([:])
                        tokens.append(TrieCompiler.invalidToken)
                        children[node][b] = next
                        node = next
                    }
                }
                tokens[node] = UInt32(id)
            }
            var flatNodes = [UInt32](repeating: 0, count: children.count * 3)
            var flatEdges: [UInt32] = []
            for node in 0..<children.count {
                let sorted = children[node].sorted { $0.key < $1.key }
                flatNodes[node * 3 + 0] = UInt32(flatEdges.count / 2)
                flatNodes[node * 3 + 1] = UInt32(sorted.count)
                flatNodes[node * 3 + 2] = tokens[node]
                for (sym, child) in sorted {
                    flatEdges.append(UInt32(sym))
                    flatEdges.append(UInt32(child))
                }
            }
            self.nodes = flatNodes
            self.edges = flatEdges
        }
    }

    /// Greedy longest-match by walking the trie from every token start;
    /// deliberately independent of the GPU kernel's code and chunking.
    private func greedy(_ bytes: [UInt8], trie: ReferenceTrie) -> [UInt32] {
        var out: [UInt32] = []
        out.reserveCapacity(bytes.count / 3)
        trie.nodes.withUnsafeBufferPointer { nodes in
            trie.edges.withUnsafeBufferPointer { edges in
                bytes.withUnsafeBufferPointer { b in
                    var pos = 0
                    while pos < b.count {
                        var node = 0, best = UInt32(b[pos]), bestLen = 1, depth = 0
                        while pos + depth < b.count {
                            let first = Int(nodes[node * 3]), count = Int(nodes[node * 3 + 1])
                            let sym = UInt32(b[pos + depth])
                            var lo = 0, hi = count
                            while lo < hi {
                                let mid = (lo + hi) / 2
                                if edges[(first + mid) * 2] & 0xFF < sym { lo = mid + 1 } else { hi = mid }
                            }
                            guard lo < count, edges[(first + lo) * 2] & 0xFF == sym else { break }
                            node = Int(edges[(first + lo) * 2 + 1])
                            depth += 1
                            let id = nodes[node * 3 + 2]
                            if id != TrieCompiler.invalidToken { best = id; bestLen = depth }
                        }
                        out.append(best)
                        pos += bestLen
                    }
                }
            }
        }
        return out
    }

    struct Region { let start: Int; let end: Int; let tokensA: Int; let tokensB: Int }

    /// Regions where two segmentations of the same bytes disagree: walk both
    /// by byte offset and resynchronise where a token boundary coincides.
    private func diff(_ a: [UInt32], _ b: [UInt32], _ vocab: [[UInt8]], _ bytes: [UInt8]) -> (regions: [Region], lengthA: Int, lengthB: Int) {
        let len = vocab.map(\.count)
        var regions: [Region] = []
        var i = 0, j = 0, offA = 0, offB = 0
        while i < a.count && j < b.count {
            if offA == offB && a[i] == b[j] {
                offA += len[Int(a[i])]; offB += len[Int(b[j])]; i += 1; j += 1
                continue
            }
            let start = offA, i0 = i, j0 = j
            repeat {
                if offA <= offB { offA += len[Int(a[i])]; i += 1 } else { offB += len[Int(b[j])]; j += 1 }
            } while offA != offB && i < a.count && j < b.count
            regions.append(Region(start: start, end: offA, tokensA: i - i0, tokensB: j - j0))
        }
        while i < a.count { offA += len[Int(a[i])]; i += 1 }
        while j < b.count { offB += len[Int(b[j])]; j += 1 }
        return (regions, offA, offB)
    }

    private func report(_ d: (regions: [Region], lengthA: Int, lengthB: Int), labelA: String, labelB: String, bytes: [UInt8]) {
        let tokA = d.regions.reduce(0) { $0 + $1.tokensA }, tokB = d.regions.reduce(0) { $0 + $1.tokensB }
        print("TOKCMP \(labelA) vs \(labelB): decoded bytes \(d.lengthA) / \(d.lengthB) (corpus \(bytes.count))")
        print("TOKCMP differing regions \(d.regions.count) · tokens in them \(labelA) \(tokA) vs \(labelB) \(tokB) (net \(tokA - tokB))")
        let fileCut = TrieEncoder.fileChunkBytes
        let atFileCut = d.regions.filter { r in (r.start / fileCut) != ((r.end - 1) / fileCut) || r.end % fileCut == 0 }
        let withDoubleSpace = d.regions.filter { r in
            (max(r.start - 1, 0)..<min(r.end, bytes.count - 1)).contains { bytes[$0] == 0x20 && bytes[$0 + 1] == 0x20 }
        }
        print("TOKCMP   regions spanning a file pass boundary (every \(fileCut >> 20) MiB): \(atFileCut.count) · touching a double space: \(withDoubleSpace.count)")
        for r in d.regions.prefix(4) {
            let ctx = bytes[max(0, r.start - 12)..<min(bytes.count, r.end + 12)]
            print("TOKCMP   at \(r.start): \(r.tokensA) vs \(r.tokensB) tokens · \(String(decoding: ctx, as: UTF8.self).debugDescription)")
        }
    }
}
