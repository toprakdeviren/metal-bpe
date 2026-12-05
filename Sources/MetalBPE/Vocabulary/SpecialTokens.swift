/*
 * SpecialTokens.swift
 *
 * Sixteen reserved chat-template tokens placed at the tail of every vocabulary
 * with empty byte sequences so the encoder never emits them.
 */

enum SpecialTokens {
    static let names: [String] = [
        "system", "user", "assistant", "end", "think", "/think", "pad",
        "reserved_0", "reserved_1", "reserved_2", "reserved_3",
        "reserved_4", "reserved_5", "reserved_6", "reserved_7", "reserved_8"
    ]

    static let count = names.count


    static func id(of name: String, vocabSize: Int) -> Int? {
        guard let offset = names.firstIndex(of: name) else {
            return nil
        }

        return vocabSize - count + offset
    }


    static func name(of id: Int, vocabSize: Int) -> String? {
        let index = id - (vocabSize - count)

        if !names.indices.contains(index) {
            return nil
        }

        return names[index]
    }
}
