import Testing
import Foundation
import MetalBPE

// One end-to-end training + tokenization through the public API, in its own
// process, with peak RSS (for bench/: comparison with other implementations).
//
//     METALBPE_BENCH_VOCAB=16384 swift test -c release --filter Bench
//
// Peak RSS undercounts Metal buffers; peak footprint (task_vm_info) includes them.
@Suite("Bench", .enabled(if: ProcessInfo.processInfo.environment["METALBPE_BENCH_VOCAB"] != nil))
struct BenchTests {
    @Test func trainAndTokenize() throws {
        let env = ProcessInfo.processInfo.environment
        let size: VocabSize = switch env["METALBPE_BENCH_VOCAB"]! {
            case "16384": .k16
            case "32768": .k32
            default: .k64
        }
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent()
        let corpus = URL(fileURLWithPath: env["METALBPE_BENCH_INPUT"] ?? "data/enwik9", relativeTo: root)
        let tokens = FileManager.default.temporaryDirectory.appendingPathComponent("metalbpe-bench.bin")
        defer { try? FileManager.default.removeItem(at: tokens) }

        let t0 = Date()
        let tok = try Tokenizer.train(contentsOf: corpus, vocabSize: size)
        let train = Date().timeIntervalSince(t0)
        let rssTrain = peakRSS()
        let footprintAfterTrain = peakFootprint()
        let t1 = Date()
        let count = try tok.encode(contentsOf: corpus, to: tokens)
        let encode = Date().timeIntervalSince(t1)
        let footprintTrain = footprintAfterTrain
        print(String(format: "BENCH metal-bpe %@: train %.2f s · peak RSS after train %.0f MiB · peak footprint after train %.0f MiB · tokenize %.3f s · %d tokens · peak RSS %.0f MiB · peak footprint %.0f MiB · %@",
                     "\(size.rawValue)", train, rssTrain, footprintTrain, encode, count, peakRSS(), peakFootprint(), tok.fingerprint))
    }

    /// Peak physical footprint (Activity Monitor's "Memory"); unlike RSS it
    /// includes the process's Metal buffers.
    private func peakFootprint() -> Double {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return kr == KERN_SUCCESS ? Double(info.ledger_phys_footprint_peak) / 1_048_576 : -1
    }

    private func peakRSS() -> Double {
        var usage = rusage()
        getrusage(RUSAGE_SELF, &usage)
        return Double(usage.ru_maxrss) / 1_048_576   // bytes on macOS
    }
}
