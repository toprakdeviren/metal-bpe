import Testing
import Foundation
import Metal
@testable import MetalBPE

// Baseline / A-B benchmark for edge cases (giant words, homogeneous runs, long-token decoding, zero-copy buffers).
//
//     METALBPE_EDGE_BENCH=1 swift test -c release --filter EdgeCaseBenchTests
@Suite("EdgeCaseBench", .enabled(if: ProcessInfo.processInfo.environment["METALBPE_EDGE_BENCH"] == "1"))
struct EdgeCaseBenchTests {
    @Test func benchmarkEdgeCases() throws {
        let engine = try Engine.shared()

        // 1. Single 64 KiB homogeneous word ("a" * 65536) — stresses bpe_push_long_accepted + bpe_long_m0_* + wc_pack_words
        let homo64K = [UInt8](repeating: 0x61, count: 65536)
        var homoGpu: [Double] = [], homoWall: [Double] = [], homoDedup: [Double] = []
        for _ in 0..<5 {
            let cfg = TrainingConfiguration(targetVocabSize: 272, waveStartMerge: 16)
            let t0 = CFAbsoluteTimeGetCurrent()
            let res = try Trainer.train(bytes: homo64K, configuration: cfg, engine: engine)
            homoWall.append((CFAbsoluteTimeGetCurrent() - t0) * 1000)
            homoGpu.append(res.gpuSeconds * 1000)
            homoDedup.append(res.dedupSeconds * 1000)
        }
        homoGpu.sort(); homoWall.sort(); homoDedup.sort()
        print(String(format: "EDGE_HOMO_64K: dedup %.2f ms · gpu %.2f ms [%.2f..%.2f] · wall %.2f ms",
                     homoDedup[2], homoGpu[2], homoGpu[0], homoGpu[4], homoWall[2]))

        // 2. 64 distinct 16 KiB pseudo-random ASCII letter words (1 MiB total long words) — stresses bpe_long_m0_count/fill + wc_pack_words
        var rng: UInt64 = 0xCAFEBABE_12345678
        var longCorpus: [UInt8] = []
        longCorpus.reserveCapacity(64 * 16385)
        for w in 0..<64 {
            if w > 0 { longCorpus.append(0x20) } // space separator
            for _ in 0..<16384 {
                rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17
                longCorpus.append(0x61 + UInt8(rng % 26))
            }
        }
        var longGpu: [Double] = [], longWall: [Double] = [], longDedup: [Double] = []
        var longFP = ""
        for _ in 0..<3 {
            let cfg = TrainingConfiguration(targetVocabSize: 1024, waveStartMerge: 256)
            let t0 = CFAbsoluteTimeGetCurrent()
            let res = try Trainer.train(bytes: longCorpus, configuration: cfg, engine: engine)
            longWall.append((CFAbsoluteTimeGetCurrent() - t0) * 1000)
            longGpu.append(res.gpuSeconds * 1000)
            longDedup.append(res.dedupSeconds * 1000)
            longFP = res.vocab.fingerprint
        }
        longGpu.sort(); longWall.sort(); longDedup.sort()
        print(String(format: "EDGE_LONG_1M_64W: dedup %.2f ms · gpu %.2f ms [%.2f..%.2f] · wall %.2f ms · fp=%@",
                     longDedup[1], longGpu[1], longGpu[0], longGpu[2], longWall[1], longFP))

        // 3. Long-token decoding: 512 x 64 KiB tokens (32 MiB output) and 4096 x 8 KiB tokens (32 MiB output)
        func makeLongVocab(tokenLen: Int, count: Int) -> Vocab {
            var bytes = [UInt8](0...255)
            var offsets = [UInt32](0...256)
            for k in 0..<count {
                let entry = (0..<tokenLen).map { UInt8(($0 + k * 7) & 0xFF) }
                bytes.append(contentsOf: entry)
                offsets.append(UInt32(bytes.count))
            }
            return Vocab(bytes: bytes, offsets: offsets, maxEntryLength: tokenLen)
        }

        let vocab64K = makeLongVocab(tokenLen: 65536, count: 16)
        let dec64K = try TokenDecoder(engine: engine, vocab: vocab64K)
        let ids64K: [UInt32] = (0..<512).map { UInt32(256 + ($0 % 16)) } // 32 MiB
        var d64Ms: [Double] = []
        for _ in 0..<5 {
            let t0 = CFAbsoluteTimeGetCurrent()
            let out = try dec64K.decode(ids: ids64K)
            d64Ms.append((CFAbsoluteTimeGetCurrent() - t0) * 1000)
            #expect(out.count == 512 * 65536)
        }
        d64Ms.sort()
        print(String(format: "EDGE_DECODE_64K_TOK_32M: med %.2f ms [%.2f..%.2f] · %.2f GB/s",
                     d64Ms[2], d64Ms[0], d64Ms[4], Double(32 << 20) / (d64Ms[2] / 1000) / 1e9))

        let vocab8K = makeLongVocab(tokenLen: 8192, count: 64)
        let dec8K = try TokenDecoder(engine: engine, vocab: vocab8K)
        let ids8K: [UInt32] = (0..<4096).map { UInt32(256 + ($0 % 64)) } // 32 MiB
        var d8Ms: [Double] = []
        for _ in 0..<5 {
            let t0 = CFAbsoluteTimeGetCurrent()
            let out = try dec8K.decode(ids: ids8K)
            d8Ms.append((CFAbsoluteTimeGetCurrent() - t0) * 1000)
            #expect(out.count == 4096 * 8192)
        }
        d8Ms.sort()
        print(String(format: "EDGE_DECODE_8K_TOK_32M: med %.2f ms [%.2f..%.2f] · %.2f GB/s",
                     d8Ms[2], d8Ms[0], d8Ms[4], Double(32 << 20) / (d8Ms[2] / 1000) / 1e9))

        // 4. Zero-copy MTLBuffer vs Swift Array codec benchmark (32 MiB text)
        let corpusURL = URL(fileURLWithPath: ProcessInfo.processInfo.environment["METALBPE_PROFILE_INPUT"]
                            ?? "/Users/toprakdeviren/Developer/llm/bpe/data/enwik9")
        if FileManager.default.fileExists(atPath: corpusURL.path) {
            let fh = try FileHandle(forReadingFrom: corpusURL)
            defer { try? fh.close() }
            let text32 = [UInt8](try fh.read(upToCount: 32 << 20) ?? Data())
            let trainSlice = Array(text32.prefix(8 << 20))
            let tok = try Tokenizer.train(bytes: trainSlice, entryCount: 4096)

            let inBuf = try #require(tok.device.makeBuffer(length: (text32.count + 7) & ~7, options: .storageModeShared))
            inBuf.contents().copyMemory(from: text32, byteCount: text32.count)
            let reusableOutBuf = try #require(tok.device.makeBuffer(length: text32.count * 4, options: .storageModeShared))

            var arrEncMs: [Double] = [], zcEncMs: [Double] = []
            var arrDecMs: [Double] = [], zcDecMs: [Double] = []
            var refIds: [UInt32] = []
            var lastEnc: EncodedBuffer!

            for _ in 0..<5 {
                let t0 = CFAbsoluteTimeGetCurrent()
                refIds = try tok.encode(bytes: text32)
                arrEncMs.append((CFAbsoluteTimeGetCurrent() - t0) * 1000)

                let t1 = CFAbsoluteTimeGetCurrent()
                lastEnc = try tok.encode(metalBuffer: inBuf, byteCount: text32.count, into: reusableOutBuf)
                zcEncMs.append((CFAbsoluteTimeGetCurrent() - t1) * 1000)
                #expect(lastEnc.count == refIds.count)

                let t2 = CFAbsoluteTimeGetCurrent()
                let decArr = try tok.decodeBytes(refIds)
                arrDecMs.append((CFAbsoluteTimeGetCurrent() - t2) * 1000)
                #expect(decArr.count == text32.count)

                let t3 = CFAbsoluteTimeGetCurrent()
                let decBuf = try tok.decode(metalBuffer: lastEnc.tokens, tokenCount: lastEnc.count)
                zcDecMs.append((CFAbsoluteTimeGetCurrent() - t3) * 1000)
                #expect(decBuf.byteCount == text32.count)
            }
            arrEncMs.sort(); zcEncMs.sort(); arrDecMs.sort(); zcDecMs.sort()
            let mb32 = Double(text32.count) / 1e9
            print(String(format: "EDGE_ENC_32M_ARRAY:    med %5.2f ms [%5.2f..%5.2f] · %.2f GB/s",
                         arrEncMs[2], arrEncMs[0], arrEncMs[4], mb32 / (arrEncMs[2] / 1000)))
            print(String(format: "EDGE_ENC_32M_ZEROCOPY: med %5.2f ms [%5.2f..%5.2f] · %.2f GB/s",
                         zcEncMs[2], zcEncMs[0], zcEncMs[4], mb32 / (zcEncMs[2] / 1000)))
            print(String(format: "EDGE_DEC_32M_ARRAY:    med %5.2f ms [%5.2f..%5.2f] · %.2f GB/s",
                         arrDecMs[2], arrDecMs[0], arrDecMs[4], mb32 / (arrDecMs[2] / 1000)))
            print(String(format: "EDGE_DEC_32M_ZEROCOPY: med %5.2f ms [%5.2f..%5.2f] · %.2f GB/s",
                         zcDecMs[2], zcDecMs[0], zcDecMs[4], mb32 / (zcDecMs[2] / 1000)))
        }
    }
}
