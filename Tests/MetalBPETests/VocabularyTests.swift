import Testing
import Foundation
@testable import MetalBPE

extension Vocab: Equatable {
    public static func == (lhs: Vocab, rhs: Vocab) -> Bool {
        lhs.offsets == rhs.offsets && lhs.bytes == rhs.bytes
    }

    var entries: [[UInt8]] {
        (0..<size).map { Array(self[$0]) }
    }
}

@Suite("Vocabulary")
struct VocabTests {
    @Test("A fresh vocabulary holds the 256 single-byte tokens")
    func baseAlphabet() {
        let vocab = Vocab()
        #expect(vocab.size == 256)
        #expect(vocab.hasByteAlphabet)
    }

    @Test("Special tokens are reserved at the tail as empty entries")
    func specialTokenReservation() {
        var vocab = Vocab()
        vocab.reserveSpecials()
        #expect(vocab.size == 256 + SpecialTokens.count)
        for i in 256..<vocab.size { #expect(vocab[i].isEmpty) }

        #expect(SpecialTokens.id(of: "system", vocabSize: vocab.size) == 256)
        #expect(SpecialTokens.id(of: "end", vocabSize: vocab.size) == 259)
        #expect(SpecialTokens.id(of: "nope", vocabSize: vocab.size) == nil)
        #expect(SpecialTokens.name(of: 259, vocabSize: vocab.size) == "end")
        #expect(SpecialTokens.name(of: 255, vocabSize: vocab.size) == nil)
    }

    @Test("Empty special entries are never emitted")
    func specialsAreNotMatchable() {
        var vocab = Vocab()
        vocab.reserveSpecials()
        let index = ReferenceEncoder.buildIndex(vocab: vocab.entries)
        let emitted = ReferenceEncoder.encode(bytes: [UInt8]("abc".utf8), index: index)
        #expect(emitted.allSatisfy { $0 < 256 })
    }

    @Test("The fingerprint separates vocabularies that differ by one byte")
    func fingerprintDetectsDifference() {
        let a = Vocab(entries: [[1, 2], [3, 4]])
        let b = Vocab(entries: [[1, 2], [3, 5]])
        let c = Vocab(entries: [[1, 2], [3, 4]])
        #expect(a.fingerprint == c.fingerprint)
        #expect(a.fingerprint != b.fingerprint)
    }

    @Test("The fingerprint depends on merge order, not just on the set of entries")
    func fingerprintDependsOnOrder() {
        #expect(Vocab(entries: [[1], [2], [3]]).fingerprint != Vocab(entries: [[1], [3], [2]]).fingerprint)
    }

    @Test("addMerge concatenates the two source entries")
    func addMergeConcatenates() {
        var vocab = Vocab()
        #expect(vocab.addMerge(symbolA: 0x61, symbolB: 0x62) == 256)
        #expect(Array(vocab[256]) == [0x61, 0x62])
        #expect(vocab.addMerge(symbolA: 256, symbolB: 0x63) == 257)
        #expect(Array(vocab[257]) == [0x61, 0x62, 0x63])
    }
}

@Suite("Vocabulary file")
struct DxftTests {
    private func vocabulary(merges: Int = 3) -> Vocab {
        var vocab = Vocab()
        for i in 0..<merges { vocab.addMerge(symbolA: 0x61 + i, symbolB: 0x62 + i) }
        vocab.reserveSpecials()
        return vocab
    }

    @Test("A vocabulary round-trips through .dxft")
    func roundTrip() throws {
        let vocab = vocabulary()
        #expect(try Dxft.decode(Dxft.encode(vocab)) == vocab)
    }

    @Test("The JSON section is byte-identical to JSONEncoder")
    func jsonMatchesJSONEncoder() throws {
        let vocab = vocabulary()
        #expect(Dxft.encodeByteArrays(vocab) == (try JSONEncoder().encode(vocab.entries)))
    }

    @Test("A file carrying a token stream before the vocabulary still loads")
    func tokenSectionIsSkipped() throws {
        let vocab = vocabulary()
        let json = Dxft.encodeByteArrays(vocab)
        var data = Data()
        for field: UInt32 in [Dxft.magic, UInt32(vocab.size), 2, UInt32(json.count), 7, 9] {
            withUnsafeBytes(of: field.littleEndian) { data.append(contentsOf: $0) }
        }
        data.append(json)
        #expect(try Dxft.decode(data) == vocab)
    }

    @Test("Truncated, foreign or inconsistent files are rejected")
    func badInputIsRejected() {
        let good = Dxft.encode(vocabulary())
        var wrongCount = good
        wrongCount[4] &+= 1
        var noAlphabetEntries = vocabulary().entries
        noAlphabetEntries[65] = [66]
        let noAlphabet = Vocab(entries: noAlphabetEntries)

        for bad in [Data([1, 2, 3]), Data(repeating: 0, count: 64), good.prefix(good.count - 1),
                    wrongCount, Dxft.encode(noAlphabet)] {
            #expect(throws: MetalBPEError.self) { _ = try Dxft.decode(bad) }
        }
    }

    @Test("Non-empty entries above the 16-bit learned id limit are rejected instead of crashing")
    func rejectsNonEmptyReservedEntries() throws {
        var entries: [[UInt8]] = (0..<256).map { [UInt8($0)] }
        entries.reserveCapacity(65_537)
        while entries.count < 65_536 {
            entries.append([])
        }
        entries.append([104, 105]) /* id 65,536: exceeds 16-bit learned limit */

        let vocab = Vocab(entries: entries)
        let raw = Dxft.encode(vocab)
        #expect(throws: MetalBPEError.self) { _ = try Dxft.decode(raw) }
        #expect(throws: MetalBPEError.self) { _ = try TrieCompiler.transitionTable(vocab: vocab) }

        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".dxft")
        try raw.write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        #expect(throws: MetalBPEError.self) { _ = try Tokenizer(contentsOf: url) }
    }

    @Test("External .dxft files must have >= 272 entries, empty tail 16 specials, and >= 2-byte learned entries")
    func validatesSpecialTailAndLearnedLengths() throws {
        // Minimal valid vocabulary: 256 bytes + 16 empty specials = 272 entries.
        var minimal = Vocab()
        minimal.reserveSpecials()
        #expect(try Dxft.decode(Dxft.encode(minimal)) == minimal)

        // 1. Fewer than 272 entries (missing reserved specials).
        let noSpecials = Vocab()
        #expect(throws: MetalBPEError.self) { _ = try Dxft.decode(Dxft.encode(noSpecials)) }

        // 2. Non-empty entry inside the trailing 16 special-token slots.
        var badSpecialEntries = vocabulary().entries
        badSpecialEntries[badSpecialEntries.count - 1] = [UInt8(ascii: "x"), UInt8(ascii: "y")]
        #expect(throws: MetalBPEError.self) { _ = try Dxft.decode(Dxft.encode(Vocab(entries: badSpecialEntries))) }

        // 3. Learned entry (id >= 256, before special tail) with 0 or 1 byte.
        var emptyLearnedEntries = vocabulary().entries
        emptyLearnedEntries[256] = []
        #expect(throws: MetalBPEError.self) { _ = try Dxft.decode(Dxft.encode(Vocab(entries: emptyLearnedEntries))) }

        var oneByteLearnedEntries = vocabulary().entries
        oneByteLearnedEntries[256] = [UInt8(ascii: "a")]
        #expect(throws: MetalBPEError.self) { _ = try Dxft.decode(Dxft.encode(Vocab(entries: oneByteLearnedEntries))) }
    }

    @Test("A tokenizer saved to disk loads back identical")
    func tokenizerSaveAndLoad() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".dxft")
        defer { try? FileManager.default.removeItem(at: url) }

        let original = try Tokenizer.train(bytes: [UInt8](sampleText.utf8), entryCount: 400)
        try original.save(to: url)
        let loaded = try Tokenizer(contentsOf: url)

        #expect(loaded.vocabSize == 400 + 16)
        #expect(loaded.fingerprint == original.fingerprint)
        #expect(try loaded.encode(sampleText) == original.encode(sampleText))
        #expect(loaded.specialTokenID("end") == UInt32(400 + 3))
        #expect(loaded.specialTokenID("nope") == nil)
    }
}

@Suite("JSON byte-array parser")
struct ByteArrayParserTests {
    private func check(_ s: String) -> [[UInt8]]? { Dxft.parseVocab(Data(s.utf8))?.entries }

    @Test("Well-formed input matches JSONDecoder")
    func matchesJSONDecoder() throws {
        for s in ["[]", "[[]]", "[[0]]", "[[1,2],[3]]", "[[255,0,128]]", "[[1],[],[2,3]]"] {
            let mine = check(s)
            let ref = try JSONDecoder().decode([[UInt8]].self, from: Data(s.utf8))
            #expect(mine == ref)
        }
    }

    @Test("Malformed input returns nil rather than a wrong value")
    func rejectsMalformed() {
        for s in ["{\"a\":[[1,2]]}", "[[01]]", "[[1,2]] cop", "[[1,2]", "[1,2]", "[[256]]",
                  "[[-1]]", "[[1,]]", "[[1,2],]", "", "[[1 2]]", "[[1],[2]] ]", "null"] {
            #expect(check(s) == nil, "kabul edilmemeliydi: \(s)")
        }
    }

    @Test("A real vocabulary round-trips through the fast path")
    func realVocabularyRoundTrips() throws {
        let entries: [[UInt8]] = (0..<256).map { [UInt8($0)] } + [[104, 101], [108, 108, 111], []]
        let json = try JSONEncoder().encode(entries)
        #expect(Dxft.parseVocab(json)?.entries == entries)
    }
}

@Suite("Trie")
struct TrieTests {
    private func walk(_ table: TrieCompiler.TransitionTable, _ bytes: [UInt8]) -> (token: UInt32?, isLeaf: Bool)? {
        guard !bytes.isEmpty else { return nil }
        var node: UInt32 = 0
        var lastToken: UInt32 = TrieCompiler.invalidToken
        for (i, b) in bytes.enumerated() {
            if node == 0 && i > 0 { return nil }   // reached a leaf before `bytes` ended
            guard let step = table.step(node: node, byte: b) else { return nil }
            node = step.child
            lastToken = step.token
        }
        return (lastToken == TrieCompiler.invalidToken ? nil : lastToken, node == 0)
    }

    private func check(_ entries: [[UInt8]]) throws {
        let vocab = Vocab(entries: entries)
        let table = try TrieCompiler.transitionTable(vocab: vocab)

        // Precompute which non-empty entries are proper prefixes of another entry.
        var hasExtension = Set<[UInt8]>()
        for e in entries where e.count >= 2 {
            for len in 1..<e.count {
                hasExtension.insert(Array(e[0..<len]))
            }
        }

        for (id, bytes) in entries.enumerated() where !bytes.isEmpty {
            let result = walk(table, bytes)
            #expect(result?.token == UInt32(id), "bulunamadi: \(bytes)")
            #expect(result?.isLeaf == !hasExtension.contains(bytes), "yaprak durumu yanlis: \(bytes)")
        }
    }

    @Test("Every entry is reachable and leaves terminate with child == 0")
    func structuralInvariants() throws {
        let base: [[UInt8]] = (0..<256).map { [UInt8($0)] }
        try check(base)
        try check(base + [[104, 101], [104, 101, 108], [], [108, 108, 111]])
    }

    @Test("The transition table finds every edge and nothing else")
    func transitionTable() throws {
        var rng = SystemRandomNumberGenerator()
        for _ in 0..<50 {
            var entries: [[UInt8]] = (0..<256).map { [UInt8($0)] }
            var seen = Set(entries)
            var prefixes = Set<[UInt8]>()
            for b in 0...255 { prefixes.insert([UInt8(b)]) }

            for _ in 0..<Int.random(in: 1...400, using: &rng) {
                let e = (0..<Int.random(in: 2...8, using: &rng)).map { _ in UInt8.random(in: 0...255, using: &rng) }
                if seen.insert(e).inserted {
                    entries.append(e)
                    for len in 1...e.count { prefixes.insert(Array(e[0..<len])) }
                }
            }
            try check(entries)

            let table = try TrieCompiler.transitionTable(vocab: Vocab(entries: entries))
            for _ in 0..<500 {
                let candidate = (0..<Int.random(in: 2...6, using: &rng)).map { _ in UInt8.random(in: 0...255, using: &rng) }
                if !prefixes.contains(candidate) {
                    #expect(walk(table, candidate) == nil)
                }
            }
        }
    }

    @Test("Invariants hold on 200 random vocabularies")
    func fuzz() throws {
        var rng = SystemRandomNumberGenerator()
        for _ in 0..<200 {
            let n = Int.random(in: 1...120, using: &rng)
            var entries: [[UInt8]] = (0..<256).map { [UInt8($0)] }
            var seen = Set(entries)
            for _ in 0..<n {
                let len = Int.random(in: 0...6, using: &rng)
                let e = (0..<len).map { _ in UInt8.random(in: 0...255, using: &rng) }
                if e.isEmpty || seen.insert(e).inserted { entries.append(e) }
            }
            try check(entries)
        }
    }

    @Test("An oversized trie throws invalidVocabularyFile instead of trapping")
    func rejectsOversizedTrie() {
        var entries: [[UInt8]] = (0..<256).map { [UInt8($0)] }
        let tail = [UInt8](repeating: 0x61, count: 900)
        for index in 0..<600 {
            entries.append([UInt8(index & 0xFF), UInt8((index >> 8) & 0xFF)] + tail)
        }
        let vocab = Vocab(entries: entries)
        #expect(throws: MetalBPEError.self) { _ = try TrieCompiler.transitionTable(vocab: vocab) }
    }
}
