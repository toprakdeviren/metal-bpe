/*
 * VocabSize.swift
 *
 * Preset vocabulary sizes a tokenizer can be trained to: learned entries (the
 * 256 byte tokens included), before the 16 reserved special tokens are added.
 */

public enum VocabSize: Int, CaseIterable, Sendable {
    case k1  = 1_024
    case k2  = 2_048
    case k4  = 4_096
    case k8  = 8_192
    case k16 = 16_384
    case k32 = 32_768
    case k64 = 65_536 /* upper limit: learned token ids are 16-bit on the GPU */
}
