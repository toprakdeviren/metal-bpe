import Testing
import Foundation
@testable import MetalBPE

/// Exact BPE written for clarity, not speed: after every merge all pair counts
/// are recounted from scratch. It shares only the definition of a word
/// boundary with the code under test (`PreTokenizer.isClassBoundary`); none of the
/// GPU's incremental bookkeeping.
///
/// Rules: words never merge across a boundary; every adjacent position counts
/// (so `aaa` holds the pair `a a` twice); the highest count wins, ties go to the
/// smaller pair of token ids; a merge rewrites each word left to right without
/// overlap; training stops when no pair occurs twice.
private func referenceMerges(_ bytes: [UInt8], maxMerges: Int) -> [[UInt8]] {
    var freq: [[UInt8]: Int] = [:]
    var start = 0
    for i in 1...bytes.count {
        if i == bytes.count || PreTokenizer.isClassBoundary(prevCls: PreTokenizer.charClass(bytes[i - 1]),
                                                     cls: PreTokenizer.charClass(bytes[i])) {
            freq[Array(bytes[start..<i]), default: 0] += 1
            start = i
        }
    }
    var words = freq.map { (syms: $0.key.map(Int.init), count: $0.value) }
    var vocab: [[UInt8]] = (0..<256).map { [UInt8($0)] }

    for _ in 0..<maxMerges {
        var pairs: [Int: Int] = [:]                   // a << 16 | b -> count
        for w in words where w.syms.count > 1 {
            for i in 0..<(w.syms.count - 1) {
                pairs[w.syms[i] << 16 | w.syms[i + 1], default: 0] += w.count
            }
        }
        guard let best = pairs.max(by: { $0.value < $1.value || ($0.value == $1.value && $0.key > $1.key) }),
              best.value >= 2 else { break }
        let a = best.key >> 16, b = best.key & 0xFFFF, x = vocab.count
        vocab.append(vocab[a] + vocab[b])
        for k in words.indices {
            let s = words[k].syms
            var out: [Int] = []
            out.reserveCapacity(s.count)
            var i = 0
            while i < s.count {
                if i + 1 < s.count && s[i] == a && s[i + 1] == b { out.append(x); i += 2 }
                else { out.append(s[i]); i += 1 }
            }
            words[k].syms = out
        }
    }
    return Array(vocab[256...])
}

private func gpuMerges(_ bytes: [UInt8], maxMerges: Int) throws -> [[UInt8]] {
    let result = try Trainer.train(bytes: bytes, targetVocabSize: 256 + maxMerges,
                                   engine: Engine.shared())
    let entries = result.vocab.entries
    return Array(entries[256..<(entries.count - SpecialTokens.count)])
}

@Suite("Reference BPE")
struct ReferenceBPETests {
    /// Overlaps (`aaaa`, `abab`, `aba`), shared prefixes and suffixes, and many
    /// words with equal counts, so ties are decided by the pair ids.
    static let adversarial: String = {
        let parts: [(String, Int)] = [
            ("aaaa", 7), ("aaaaa", 5), ("aaa", 9), ("abab", 6), ("ababab", 6), ("aba", 4),
            ("abb", 4), ("baab", 3), ("bbbb", 3), ("aabb", 5), ("ba", 5), ("ab", 2),
            ("1111", 4), ("11", 4), ("....", 3), ("!!", 3), ("x\ny", 2), ("abba", 6),
        ]
        var out = ""
        for round in 0..<8 {
            for (word, n) in parts { out += String(repeating: word + " ", count: n + round % 3) }
            out += "\n"
        }
        return out
    }()

    /// Pseudo-random words over {a, b, c}: lots of overlaps and equal counts.
    static let threeLetters: String = {
        var seed: UInt32 = 7
        func next() -> Int { seed = seed &* 1_664_525 &+ 1_013_904_223; return Int(seed >> 16) }
        return (0..<6000).map { _ in
            String((0..<(1 + next() % 9)).map { _ in ["a", "b", "c"][next() % 3] })
        }.joined(separator: " ")
    }()

    @Test("GPU merges equal a from-scratch reference BPE", arguments: [
        ("sample text", 300), ("adversarial patterns", 200), ("three letters", 400),
    ])
    func matchesReference(name: String, merges: Int) throws {
        let text = switch name {
            case "sample text": sampleText
            case "adversarial patterns": Self.adversarial
            default: Self.threeLetters
        }
        let bytes = [UInt8](text.utf8)
        let expected = referenceMerges(bytes, maxMerges: merges)
        let actual = try gpuMerges(bytes, maxMerges: merges)
        // The adversarial corpus has few distinct words and runs out of
        // repeated pairs after a few dozen merges; both sides must stop there.
        #expect(expected.count >= 25, "corpus too small to exercise the trainer")
        #expect(actual.count == expected.count)
        if let i = (0..<min(actual.count, expected.count)).first(where: { actual[$0] != expected[$0] }) {
            Issue.record("first divergence at merge \(i): GPU \(actual[i]) vs reference \(expected[i])")
        }
    }

    @Test("Apple7 32-bit dirty-block fallback matches reference BPE", arguments: [
        ("sample text", 300), ("adversarial patterns", 200), ("three letters", 400),
    ])
    func apple7FallbackMatchesReference(name: String, merges: Int) throws {
        let text = switch name {
            case "sample text": sampleText
            case "adversarial patterns": Self.adversarial
            default: Self.threeLetters
        }
        let bytes = [UInt8](text.utf8)
        let fallbackEngine = try Engine(use64BitAtomics: false)
        #expect(!fallbackEngine.uses64BitAtomics)

        let expected = referenceMerges(bytes, maxMerges: merges)
        let result = try Trainer.train(bytes: bytes, targetVocabSize: 256 + merges, engine: fallbackEngine)
        let entries = result.vocab.entries
        let actual = Array(entries[256..<(entries.count - SpecialTokens.count)])
        #expect(actual == expected)
    }
}
