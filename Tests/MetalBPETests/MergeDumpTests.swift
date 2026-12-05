import Testing
import Foundation
@testable import MetalBPE

// Writes the merge sequence of a real training run for comparison with other
// BPE implementations (bench/compare_merges.py):
//
//     METALBPE_DUMP_OUT=/path/merges.tsv METALBPE_DUMP_INPUT=data/enwik9 \
//     METALBPE_DUMP_MB=48 METALBPE_DUMP_VOCAB=16384 \
//     swift test -c release --filter MergeDump
//
// One line per merge: rank, left bytes (hex), right bytes (hex), pair count.
// This is the production trainer (Trainer.train); the vocabulary is written
// next to the TSV as .dxft.
@Suite("MergeDump", .enabled(if: ProcessInfo.processInfo.environment["METALBPE_DUMP_OUT"] != nil))
struct MergeDumpTests {
    @Test func dump() throws {
        let env = ProcessInfo.processInfo.environment
        let out = URL(fileURLWithPath: env["METALBPE_DUMP_OUT"]!)
        let input = URL(fileURLWithPath: env["METALBPE_DUMP_INPUT"] ?? "data/enwik9",
                        relativeTo: URL(fileURLWithPath: #filePath).deletingLastPathComponent()
                            .deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("/"))
        let mb = Int(env["METALBPE_DUMP_MB"] ?? "0")!
        let vocabSize = Int(env["METALBPE_DUMP_VOCAB"] ?? "16384")!
        let engine = try Engine.shared()

        let t0 = Date()
        let result = try Trainer.train(contentsOf: input, maxBytes: mb > 0 ? mb << 20 : nil,
                                       targetVocabSize: vocabSize, engine: engine)
        let seconds = Date().timeIntervalSince(t0)
        let vocab = result.vocab

        var lines: [String] = []
        func hex(_ e: [UInt8]) -> String { e.map { String(format: "%02x", $0) }.joined() }
        for (i, m) in result.merges.enumerated() {
            lines.append("\(i)\t\(hex(vocab.entries[m.left]))\t\(hex(vocab.entries[m.right]))\t\(m.count)")
        }

        // List arena: lists are never freed, so its use is the peak. One UInt32 per entry.
        let used = result.listEntriesUsed, cap = result.listEntries
        print(String(format: "DUMP list arena: %d of %d entries (%.1f%%) = %.0f of %.0f MiB · unique words %d → %.2f entries/word",
                     used, cap, 100 * Double(used) / Double(cap),
                     Double(used * 4) / 1_048_576, Double(cap * 4) / 1_048_576,
                     result.uniqueWords, Double(used) / Double(result.uniqueWords)))

        try (lines.joined(separator: "\n") + "\n").write(to: out, atomically: true, encoding: .utf8)
        try Dxft.encode(vocab).write(to: out.deletingPathExtension().appendingPathExtension("dxft"))

        print(String(format: "DUMP %d merges · %.2f s · fingerprint %@ · %@", lines.count, seconds,
                     vocab.fingerprint, out.path))
    }
}
