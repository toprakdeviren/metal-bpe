import Testing
import Foundation
import CryptoKit
import MetalBPE

// Full-corpus regression on enwik9 through the public API only.
//
//     METALBPE_REGRESSION=1 swift test -c release --no-parallel --filter Regression
//
// Needs data/enwik9 (10^9 bytes, http://mattmahoney.net/dc/enwik9.zip).
// Every value below must stay byte-identical: a change that moves any of them
// changed behaviour. History of deliberate changes:
//   010  chunk cuts at word boundaries; GPU stream = whole-file greedy.
//   018  newlines attach to the word before them.
//   019  spaces attach to punctuation too; an apostrophe to the letters after it.
//   020  the 16 special tokens come on top of the learned entries.
// After each, the vocabulary was re-checked against Hugging Face (same merges,
// tie-aware) and the GPU stream against whole-file greedy (0 differences).
// Timings are printed, not asserted.

private let packageRoot = URL(fileURLWithPath: #filePath)
    .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
private let enwik9URL = packageRoot.appendingPathComponent("data/enwik9")
private let enabled = ProcessInfo.processInfo.environment["METALBPE_REGRESSION"] == "1"

/// Opted in but no corpus: fail loudly instead of skipping.
func requireEnwik9(_ url: URL) throws {
    try #require(FileManager.default.fileExists(atPath: url.path),
                 "METALBPE_REGRESSION=1 but \(url.path) is missing; run ./scripts/download-enwik9.sh")
}

struct Baseline: Sendable, CustomTestStringConvertible {
    let vocabSize: VocabSize
    let fingerprint: String
    let vocabSHA: String
    let tokens: Int
    let tokensSHA: String
    var testDescription: String { "\(vocabSize.rawValue / 1024)K" }
}

@Suite("Regression", .serialized, .enabled(if: enabled, "set METALBPE_REGRESSION=1 (./scripts/regression.sh)"))
struct RegressionTests {
    @Test("enwik9: train on the whole file, then tokenize it", arguments: [
        Baseline(vocabSize: .k16, fingerprint: "5f7095e6", vocabSHA: "7a418fe053211b5a",
                 tokens: 281_770_888, tokensSHA: "88eba3010eb8bb1d"),
        Baseline(vocabSize: .k32, fingerprint: "77b02179", vocabSHA: "2209ac4eb8ce3d3a",
                 tokens: 264_532_587, tokensSHA: "e3dd43ff643593ca"),
        Baseline(vocabSize: .k64, fingerprint: "edbc7597", vocabSHA: "69a4525ee770ff6c",
                 tokens: 252_842_047, tokensSHA: "55d3eb5c162507f2"),
    ])
    func enwik9(_ expected: Baseline) throws {
        try requireEnwik9(enwik9URL)
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("metalbpe-regression")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let vocabURL = dir.appendingPathComponent("enwik9_\(expected.vocabSize.rawValue).dxft")
        let tokensURL = dir.appendingPathComponent("enwik9_\(expected.vocabSize.rawValue).bin")
        defer { try? FileManager.default.removeItem(at: tokensURL) }

        let t0 = Date()
        let tok = try Tokenizer.train(contentsOf: enwik9URL, vocabSize: expected.vocabSize)
        let trainSeconds = Date().timeIntervalSince(t0)
        try tok.save(to: vocabURL)

        let t1 = Date()
        let count = try tok.encode(contentsOf: enwik9URL, to: tokensURL)
        let encodeSeconds = Date().timeIntervalSince(t1)

        print(String(format: "  enwik9 %@: train %.2f s · tokenize %.3f s (%.0f MB/s) · %d tokens · %@",
                     expected.testDescription, trainSeconds, encodeSeconds,
                     1000 / encodeSeconds, count, tok.fingerprint))

        #expect(tok.vocabSize == expected.vocabSize.rawValue + Tokenizer.specialTokenNames.count)
        #expect(tok.fingerprint == expected.fingerprint)
        #expect(try sha(vocabURL) == expected.vocabSHA)
        #expect(count == expected.tokens)
        #expect(try sha(tokensURL) == expected.tokensSHA)
        #expect(try isLossless(tokensURL, tokenizer: tok))
    }

    private func sha(_ url: URL) throws -> String {
        let digest = SHA256.hash(data: try Data(contentsOf: url, options: .alwaysMapped))
        return digest.prefix(8).map { String(format: "%02x", $0) }.joined()
    }

    /// Decodes the token stream in slices and compares it with enwik9 byte for byte.
    private func isLossless(_ tokensURL: URL, tokenizer: Tokenizer) throws -> Bool {
        let tokens = try Data(contentsOf: tokensURL, options: .alwaysMapped)
        let source = try Data(contentsOf: enwik9URL, options: .alwaysMapped)
        let ids = tokens.withUnsafeBytes { Array($0.bindMemory(to: UInt32.self)) }
        var pos = source.startIndex
        for start in stride(from: 0, to: ids.count, by: 10_000_000) {
            let bytes = try tokenizer.decodeBytes(Array(ids[start..<min(start + 10_000_000, ids.count)]))
            guard pos + bytes.count <= source.endIndex,
                  source[pos..<(pos + bytes.count)].elementsEqual(bytes) else { return false }
            pos += bytes.count
        }
        return pos == source.endIndex
    }
}
