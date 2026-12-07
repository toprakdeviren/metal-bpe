import Testing
import Foundation
import Metal
@testable import MetalBPE

@Suite("Optimization Boundaries")
struct OptimizationBoundaryTests {
    @Test("4-item/thread prefix_sum matches CPU reference across zero, partial, and 1023/1024/1025 tile boundaries")
    func prefixSumTileBoundaries() throws {
        let engine = try Engine.shared()
        let pipeline = try engine.pipeline("prefix_sum")
        let sizes = [1, 2, 3, 4, 5, 255, 256, 257, 1023, 1024, 1025, 2047, 2048, 2049, 4097, 8192]

        for count in sizes {
            for allZero in [false, true] {
                var input = [UInt32](repeating: 0, count: count)
                if !allZero {
                    var rng: UInt64 = UInt64(count) &* 0x9E37_79B9_7F4A_7C15 ^ 0xA5A5_5A5A
                    for i in 0..<count {
                        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17
                        // Mix zeros and non-zeros so partial/empty lanes are exercised.
                        input[i] = (rng & 3 == 0) ? 0 : UInt32(rng % 97)
                    }
                }

                var expected = [UInt32](repeating: 0, count: count)
                var running: UInt32 = 0
                for i in 0..<count {
                    expected[i] = running
                    running &+= input[i]
                }

                let inBuf = try engine.makeBuffer(bytes: input)
                let outBuf = try engine.makeBuffer(length: max(16, count * 4))
                let totalBuf = try engine.makeBuffer(length: 16)
                var params = PrefixSumParams(num_chunks: UInt32(count))

                let cmd = try engine.makeCommandBuffer()
                let enc = try cmd.makeComputeEncoder()
                enc.setComputePipelineState(pipeline)
                enc.setBuffer(inBuf, offset: 0, index: 0)
                enc.setBuffer(outBuf, offset: 0, index: 1)
                enc.setBuffer(totalBuf, offset: 0, index: 2)
                enc.setBytes(&params, length: MemoryLayout<PrefixSumParams>.stride, index: 3)
                enc.dispatchThreadgroups(GPUDispatch.singleGroup, threadsPerThreadgroup: GPUDispatch.threadgroup256)
                enc.endEncoding()
                cmd.commit()
                cmd.waitUntilCompleted()
                try cmd.checkStatus(context: "prefix_sum boundary test")

                let gotTotal = totalBuf.contents().load(as: UInt32.self)
                #expect(gotTotal == running, "total mismatch for count=\(count) allZero=\(allZero)")

                let outPtr = outBuf.contents().bindMemory(to: UInt32.self, capacity: count)
                let gotOffsets = Array(UnsafeBufferPointer(start: outPtr, count: count))
                #expect(gotOffsets == expected, "offsets mismatch for count=\(count) allZero=\(allZero)")
            }
        }
    }

    @Test("Byte-budgeted TokenDecoder handles 63/64/65 maxEntryLength, used long entries, budget edges, and single-token overflow")
    func decoderByteBudgetBoundaries() throws {
        let engine = try Engine.shared()

        func makeVocab(extraEntries: [[UInt8]]) -> Vocab {
            var bytes = [UInt8](0...255)
            var offsets = [UInt32](0...256)
            var maxLen = 1
            for entry in extraEntries {
                bytes.append(contentsOf: entry)
                offsets.append(UInt32(bytes.count))
                if entry.count > maxLen { maxLen = entry.count }
            }
            return Vocab(bytes: bytes, offsets: offsets, maxEntryLength: maxLen)
        }

        // 1. maxEntryLength 63 / 64 / 65 transition (threshold is 64).
        for len in [63, 64, 65] {
            let entry = (0..<len).map { UInt8(($0 * 7 + len) & 0xFF) }
            let vocab = makeVocab(extraEntries: [entry])
            let decoder = try TokenDecoder(engine: engine, vocab: vocab)
            let ids: [UInt32] = [65, 256, 66, 256, 9999 /* out-of-range -> 0B */, 256, 67]
            let decoded = try decoder.decode(ids: ids)
            var expected: [UInt8] = [65]
            expected.append(contentsOf: entry)
            expected.append(66)
            expected.append(contentsOf: entry)
            expected.append(contentsOf: entry)
            expected.append(67)
            #expect(decoded == expected, "mismatch at maxEntryLength=\(len)")
        }

        // 2. Actively used 64 KiB entry at exact 16 MiB - 1, 16 MiB, and 16 MiB + 1 budget edges.
        let chunk64K = (0..<65536).map { UInt8(($0 * 13 + 5) & 0xFF) }
        let chunk64KMinus1 = Array(chunk64K.prefix(65535))
        let vocab64K = makeVocab(extraEntries: [chunk64K, chunk64KMinus1])
        let decoder64K = try TokenDecoder(engine: engine, vocab: vocab64K)

        // 255 * 64 KiB + (64 KiB - 1) = 16 MiB - 1; 256 * 64 KiB = 16 MiB; +1 byte = 16 MiB + 1
        let edgeCases: [(name: String, ids: [UInt32], expectedBytes: Int)] = [
            ("below 16 MiB", Array(repeating: UInt32(256), count: 255) + [257], (16 << 20) - 1),
            ("exact 16 MiB", Array(repeating: UInt32(256), count: 256), 16 << 20),
            ("above 16 MiB", Array(repeating: UInt32(256), count: 256) + [UInt32(0x5A)], (16 << 20) + 1),
            ("multi-pass mixed", [0x41] + Array(repeating: UInt32(256), count: 260) + [0x42], 260 * 65536 + 2),
        ]
        for tc in edgeCases {
            let out = try decoder64K.decode(ids: tc.ids)
            #expect(out.count == tc.expectedBytes, "byte count mismatch for \(tc.name)")
            if tc.name == "above 16 MiB" {
                #expect(out.last == 0x5A)
                #expect(out.prefix(65536).elementsEqual(chunk64K))
            } else if tc.name == "multi-pass mixed" {
                #expect(out.first == 0x41 && out.last == 0x42)
                #expect(out[1..<65537].elementsEqual(chunk64K))
            }
        }

        // 3. Single token exceeding the 16 MiB pass byte budget (17 MiB entry).
        let giantSize = 17 << 20
        let giantEntry = (0..<giantSize).map { UInt8(($0 * 31 + 3) & 0xFF) }
        let vocabGiant = makeVocab(extraEntries: [giantEntry])
        let decoderGiant = try TokenDecoder(engine: engine, vocab: vocabGiant)
        let giantOut = try decoderGiant.decode(ids: [0x21, 256, 0x3F])
        #expect(giantOut.count == giantSize + 2)
        #expect(giantOut.first == 0x21 && giantOut.last == 0x3F)
        #expect(giantOut[1..<(giantSize + 1)].elementsEqual(giantEntry))
    }

    @Test("GPU LongWordPartition matches CPU scan across custom thresholds and survives capacity overflow retries")
    func gpuLongWordPartitionThresholdsAndRetry() throws {
        let engine = try Engine.shared()
        let corpusText = """
        short mid aaaaaaaaaaaaaaaa bbbbbbbbbbbbbbbbbbbbbbbb xyz
        cccccccccccccccccccccccccccccccccccccccccccc hello world
        dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd
        """ + String(repeating: " alpha beta gamma_long_word_1234567890 ", count: 20)
        let bytes = [UInt8](corpusText.utf8)

        // 1. Custom thresholds: compare GPU-produced partition against forced CPU scan.
        for threshold in [4, 8, 16, 32, 64, 512] {
            let gpuLayout = try WordCounter.wordLayoutGPU(
                in: bytes,
                longWordThreshold: threshold,
                engine: engine
            )
            let gpuPart = try #require(gpuLayout.longPartition)
            #expect(gpuPart.threshold == threshold)

            // Strip cached partition to force CPU scan on the exact same wordMeta buffer.
            let strippedLayout = GPUWordLayout(
                wordSyms: gpuLayout.wordSyms,
                wordMeta: gpuLayout.wordMeta,
                uniqueWords: gpuLayout.uniqueWords,
                totalWords: gpuLayout.totalWords,
                dedupedLength: gpuLayout.dedupedLength,
                longPartition: nil
            )
            let cpuPart = try LongWordPartition.scan(gpuWords: strippedLayout, threshold: threshold)
            #expect(gpuPart.wLong == cpuPart.wLong, "wLong mismatch at T=\(threshold)")
            #expect(gpuPart.nLong == cpuPart.nLong, "nLong mismatch at T=\(threshold)")

            if cpuPart.wLong > 0 {
                let widsBuf = try #require(gpuPart.longWidsBuffer)
                let startsBuf = try #require(gpuPart.longStartsBuffer)
                let gpuWids = Array(UnsafeBufferPointer(
                    start: widsBuf.contents().bindMemory(to: UInt32.self, capacity: cpuPart.wLong),
                    count: cpuPart.wLong
                ))
                let gpuStarts = Array(UnsafeBufferPointer(
                    start: startsBuf.contents().bindMemory(to: UInt32.self, capacity: cpuPart.wLong + 1),
                    count: cpuPart.wLong + 1
                ))
                #expect(gpuWids == cpuPart.longWids, "longWids mismatch at T=\(threshold)")
                #expect(gpuStarts == cpuPart.longStarts, "longStarts mismatch at T=\(threshold)")
            } else {
                #expect(gpuPart.longWidsBuffer == nil)
                #expect(gpuPart.longStartsBuffer == nil)
            }
        }

        // 2. Capacity overflow retry with custom longWordThreshold=16 must match clean run.
        let cleanCfg = TrainingConfiguration(
            targetVocabSize: 320,
            waveStartMerge: 16,
            longWordThreshold: 16
        )
        let tightCfg = TrainingConfiguration(
            targetVocabSize: 320,
            listEntries: 64,
            logRecords: 16,
            tableSizeOverride: 8192,
            waveStartMerge: 16,
            longWordThreshold: 16
        )
        let cleanRes = try Trainer.train(bytes: bytes, configuration: cleanCfg, engine: engine)
        let retryRes = try Trainer.train(bytes: bytes, configuration: tightCfg, engine: engine)
        #expect(retryRes.vocab.fingerprint == cleanRes.vocab.fingerprint)
        #expect(retryRes.mergesCompleted == cleanRes.mergesCompleted)
    }

    @Test("Zero-copy MTLBuffer encode and decode match Swift array API across empty, unaligned, and multi-chunk inputs")
    func zeroCopyMetalBufferCodec() throws {
        let sample = String(repeating: "The quick brown fox jumps over the lazy dog! 12345\n", count: 400)
        let bytes = [UInt8](sample.utf8)
        let tokenizer = try Tokenizer.train(bytes: bytes, entryCount: 512)
        let device = tokenizer.device

        // 1. Empty input
        let emptyBuf = try #require(device.makeBuffer(length: 16, options: .storageModeShared))
        let emptyEnc = try tokenizer.encode(metalBuffer: emptyBuf, byteCount: 0)
        #expect(emptyEnc.count == 0)
        let emptyDec = try tokenizer.decode(metalBuffer: emptyEnc.tokens, tokenCount: 0)
        #expect(emptyDec.byteCount == 0)

        // 2. Unaligned length (exact buffer length, not 8-byte padded -> exercises safe fallback)
        let oddBytes = Array(bytes.prefix(13))
        let oddBuf = try #require(device.makeBuffer(bytes: oddBytes, length: oddBytes.count, options: .storageModeShared))
        let oddEnc = try tokenizer.encode(metalBuffer: oddBuf, byteCount: oddBytes.count)
        let oddRef = try tokenizer.encode(bytes: oddBytes)
        let oddGot = Array(UnsafeBufferPointer(
            start: oddEnc.tokens.contents().bindMemory(to: UInt32.self, capacity: oddEnc.count),
            count: oddEnc.count
        ))
        #expect(oddGot == oddRef)
        let oddDec = try tokenizer.decode(metalBuffer: oddEnc.tokens, tokenCount: oddEnc.count)
        let oddDecBytes = Array(UnsafeBufferPointer(
            start: oddDec.bytes.contents().bindMemory(to: UInt8.self, capacity: oddDec.byteCount),
            count: oddDec.byteCount
        ))
        #expect(oddDecBytes == oddBytes)

        // 3. Zero-copy 8-byte-padded multi-chunk input
        let paddedLen = (bytes.count + 7) & ~7
        let inBuf = try #require(device.makeBuffer(length: paddedLen, options: .storageModeShared))
        inBuf.contents().copyMemory(from: bytes, byteCount: bytes.count)
        let enc = try tokenizer.encode(metalBuffer: inBuf, byteCount: bytes.count)
        let refTokens = try tokenizer.encode(bytes: bytes)
        #expect(enc.count == refTokens.count)
        let gotTokens = Array(UnsafeBufferPointer(
            start: enc.tokens.contents().bindMemory(to: UInt32.self, capacity: enc.count),
            count: enc.count
        ))
        #expect(gotTokens == refTokens)

        let dec = try tokenizer.decode(metalBuffer: enc.tokens, tokenCount: enc.count)
        #expect(dec.byteCount == bytes.count)
        let decBytes = Array(UnsafeBufferPointer(
            start: dec.bytes.contents().bindMemory(to: UInt8.self, capacity: dec.byteCount),
            count: dec.byteCount
        ))
        #expect(decBytes == bytes)
    }
}
