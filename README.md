# metal-bpe

A GPU-native, byte-level BPE tokenizer for Apple Silicon.

Train, encode, and decode using Swift and Metal. No Python, Rust, machine learning frameworks, or external runtime dependencies.

```swift
import MetalBPE

let tokenizer = try Tokenizer.train(
    contentsOf: corpusURL,
    vocabSize: .k32
)

try tokenizer.save(to: vocabURL)

let ids = try tokenizer.encode("Hello World")
let text = try tokenizer.decode(ids)
```

## Performance

Training and tokenizing 1 GB of [enwik9](https://mattmahoney.net/dc/textdata.html) on a MacBook Air M4 (8-core GPU, 16 GB unified memory).

Full-corpus regression run (`METALBPE_REGRESSION=1`):

| Vocabulary | Training | Tokens |
|---|---:|---:|
| 16K | 0.87 s | 281,770,888 |
| 32K | 0.97 s | 264,532,587 |
| 64K | 1.08 s | 252,842,047 |

Training times include reading the corpus, pre-tokenization, word counting, GPU long-word partitioning, vocabulary learning, and trie construction.

End-to-end 1 GB `enwik9` benchmark (`BenchTests`, 64K vocabulary, 3 runs):

| Operation | Performance |
|---|---:|
| Training (median) | 1.14 s |
| Tokenizing to SSD (best / median) | 0.493 s / 0.641 s |
| In-memory encoding throughput | 5.8–6.6 GB/s |
| Peak training RSS | ~1.02 GiB |
| Peak physical footprint | ~1.53–1.58 GiB |

### Controlled A/B optimization impact (256 MiB `enwik9`, in-memory)

Measured across 3 alternating A/B rounds against `dd5d24f` (median `[min..max]`):

| Metric | Baseline (`dd5d24f`) | Current | Change |
|---|---:|---:|---|
| 16K training (GPU median) | 215.4 ms `[201.4..224.4]` | **190.8 ms** `[184.1..199.0]` | **-11.4% time** |
| 64K training (GPU median) | 471.5 ms `[382.4..487.6]` | **349.4 ms** `[342.9..406.5]` | **-25.9% median time** |
| 64K training (wall median) | 609.2 ms `[501.2..670.9]` | **491.5 ms** `[478.6..566.2]` | **-19.3% median time** |
| Text encode (32 MiB) | 9.43 ms `[8.10..12.37]` | **7.68 ms** `[7.16..7.84]` | **-18.6% time (+22.8% throughput)** |
| Decode with unused 64 KiB vocab entry | 5331.1 ms `[4857.0..6084.1]` | **31.98 ms** `[30.76..32.32]` | **166.7× faster** |

### Edge-case & zero-copy `MTLBuffer` codec performance

| Workload | Before / Array API | Current / Zero-copy API | Change |
|---|---:|---:|---|
| Single 64 KiB homogeneous word (GPU) | 62.90 ms `[61.50..65.27]` | **33.13 ms** `[32.60..35.57]` | **-47.3% GPU time (1.90×)** |
| 64 × 16 KiB long words, 1 MiB (GPU) | 76.79 ms `[76.59..77.05]` | **72.30 ms** `[71.97..73.66]` | **-5.8% GPU time** |
| Encode 32 MiB (`MTLBuffer`, reusable `into:`) | 8.71 ms (3.85 GB/s) | **5.49 ms (6.12 GB/s)** | **-37.0% time (+58.7% throughput)** |
| Decode 32 MiB (`MTLBuffer`) | 5.95 ms (5.64 GB/s) | **4.99 ms (6.72 GB/s)** | **-16.1% time (+19.2% throughput)** |

### Long-word performance

The hybrid trainer uses position-indexed parallel updates for long words, avoiding the repeated full-word scans of the original trainer.

| Corpus | Original GPU | Hybrid GPU | Speedup |
|---|---:|---:|---:|
| Single 64 KiB word | 10,402.63 ms | 100.73 ms | 103.3× |
| Mixed text + 64 KiB word | 14,097.87 ms | 318.07 ms | 44.3× |
| CJK, 4 MiB, 32K vocabulary | 2,077.08 ms | 901.50 ms | 2.30× |

The first two rows report GPU time; the CJK row reports trainer wall time. All comparisons preserve the exact merge sequence.

On enwik9, the hybrid trainer requires only 1.13 MiB of additional metadata.

## Requirements

- Apple Silicon
- macOS 26 or later
- Metal 4

Apple8 and newer GPUs use 64-bit atomic operations. Apple7 GPUs use a 32-bit fallback.

The fallback has been tested on M4 with 64-bit atomics disabled. Physical M1 hardware has not yet been tested.

## Installation

Add MetalBPE to your Swift package dependencies:

```swift
dependencies: [
    .package(
        url: "https://github.com/toprakdeviren/metal-bpe",
        branch: "main"
    )
]
```

Then add `MetalBPE` to your target dependencies.

## API

The public API consists of `Tokenizer`, `VocabSize`, `EncodedBuffer`, `DecodedBuffer`, and `MetalBPEError`.

### Training

```swift
// Train from a file
let tokenizer = try Tokenizer.train(
    contentsOf: corpusURL,
    vocabSize: .k32
)

// Or train directly from bytes
let tokenizer = try Tokenizer.train(
    bytes: bytes,
    vocabSize: .k32
)
```

### Saving and loading

```swift
try tokenizer.save(to: vocabURL)

let tokenizer = try Tokenizer(contentsOf: vocabURL)
```

### Encoding and decoding

```swift
// String input
let ids = try tokenizer.encode("Hello, world!")
let text = try tokenizer.decode(ids)

// Raw byte input
let ids = try tokenizer.encode(bytes: bytes)
let original = try tokenizer.decodeBytes(ids)
```

Token IDs are represented as `UInt32`.

### Zero-copy Metal buffers

Keep inputs and outputs on the GPU without Swift array materialization (synchronous; buffers must belong to `tokenizer.device`):

```swift
let device = tokenizer.device
let inputBuf = device.makeBuffer(length: (bytes.count + 7) & ~7, options: .storageModeShared)!
inputBuf.contents().copyMemory(from: bytes, byteCount: bytes.count)

// Optional reusable output buffer (`>= max(16, bytes.count * 4)` bytes, must not alias `inputBuf`)
let outputBuf = device.makeBuffer(length: max(16, bytes.count * 4), options: .storageModeShared)!
let encoded = try tokenizer.encode(metalBuffer: inputBuf, byteCount: bytes.count, into: outputBuf)
let decoded = try tokenizer.decode(metalBuffer: encoded.tokens, tokenCount: encoded.count)
```

### Streaming files

Encode a file directly to disk without loading the entire input into memory:

```swift
let count = try tokenizer.encode(
    contentsOf: corpusURL,
    to: tokensURL
)
```

The output contains raw little-endian `UInt32` token IDs.

### Dataset files

Store the vocabulary and token stream together in a single `.dxft` file:

```swift
try tokenizer.encode(
    contentsOf: corpusURL,
    toDataset: dataURL
)

// Locate the token stream for memory-mapped access
let (offset, count) = try Tokenizer.datasetTokens(in: dataURL)

// Load only the vocabulary
let tokenizer = try Tokenizer(contentsOf: dataURL)
```

Dataset files are written under a temporary name and renamed on success.

### Vocabulary information

```swift
tokenizer.vocabSize
tokenizer.fingerprint
tokenizer.specialTokenID("end")
```

Supported vocabulary presets range from `.k1` to `.k64` (1,024–65,536 base entries, including the initial 256 single-byte tokens). Sixteen reserved special tokens are appended *in addition to* the preset count (so `.k16` has 16,400 total entries, `.k32` has 32,784, and `.k64` has 65,552):

`system`, `user`, `assistant`, `end`, `think`, `/think`, `pad`, and `reserved_0` through `reserved_8`.

Special tokens are intended for application-level formatting and chat templates. They are never emitted by ordinary encoding.

## How it works

### Exact BPE training

Training follows deterministic, sequential BPE semantics:

- The most frequent pair wins.
- Ties are resolved by token ID order.
- Merges are applied from left to right without overlap.
- Identical words are counted once and weighted by frequency.

The GPU implementation uses two complementary techniques:

**Exact Wavefront BPE** certifies prefixes of the sequential merge sequence and applies non-conflicting merges in parallel. It preserves the exact merge order rather than approximating BPE with independent batch merges.

**Hybrid long-word training** uses dense storage for short words and position-indexed, doubly linked stable slots for words of 512 bytes or more. Both representations share the same pair table, merge selection, and wavefront certification.

Pre-tokenization, word counting, pair selection, and merge application run on the GPU.

### Greedy encoding

Encoding uses greedy longest-match traversal over a GPU-resident cuckoo trie.

This is intentionally different from rank-ordered BPE encoding used by libraries such as Hugging Face `tokenizers` and `tiktoken`.

Even with equivalent vocabularies, token sequences may differ. MetalBPE is not intended as a drop-in replacement for reproducing another tokenizer's token IDs.

### Pre-tokenization and Unicode

MetalBPE uses byte-level pre-tokenization. Merges do not cross pre-tokenizer boundaries.

The current rules classify ASCII letters, digits, punctuation, spaces, apostrophes, and newlines. All non-ASCII bytes are treated as letter-like.

- Spaces attach to the following word.
- ASCII apostrophes attach to the following letters.
- Newlines attach to the preceding word.

Unicode-aware character classification and normalization are not performed. Non-ASCII punctuation, whitespace, and digits may therefore be grouped differently from Unicode-aware tokenizers.

This affects segmentation and vocabulary learning, not byte-level losslessness.

Arbitrary byte sequences, including malformed UTF-8, are supported:

```swift
let ids = try tokenizer.encode(bytes: bytes)
let decoded = try tokenizer.decodeBytes(ids)

assert(decoded == bytes)
```

Use `decodeBytes` when exact byte preservation is required.

## Correctness

MetalBPE is designed to preserve exact training semantics while parallelizing GPU execution.

The test suite covers:

- Differential testing against a sequential BPE reference.
- Exact Wavefront merge ordering and intermediate pair counts.
- Hybrid short-word and long-word training.
- Overlapping pairs, repeated symbols, and frequency ties.
- Capacity growth, overflow recovery, and table rebuilding.
- GPU encoding against a greedy reference implementation.
- Streaming and in-memory encoding equivalence.
- Byte-level round trips, including malformed UTF-8.
- Both 64-bit and 32-bit atomic training paths.

Training is deterministic. Kernel invariant violations are reported as errors rather than silently returning an invalid vocabulary.

## Tests and benchmarks

```bash
# Unit and reference tests — no network or external corpus
swift test -c release

# Full enwik9 correctness regression
./scripts/regression.sh

# Training and encoding benchmarks
./scripts/benchmark.sh

# Benchmark a specific vocabulary size
./scripts/benchmark.sh 65536
```

The regression and benchmark scripts download enwik9 on first use, verify its SHA-256 checksum, and cache it under `data/`.

To use an existing copy:

```bash
ENWIK9=/path/to/enwik9 ./scripts/regression.sh
```

Expected enwik9 regression results:

| Vocabulary | Tokens | Vocabulary fingerprint |
|---|---:|---|
| 16K | 281,770,888 | `5f7095e6` |
| 32K | 264,532,587 | `77b02179` |
| 64K | 252,842,047 | `edbc7597` |

Regression tests verify correctness, not performance. Benchmark results depend on hardware, system load, and thermal conditions.

Additional profiling and comparison tools are documented in [bench/README.md](bench/README.md).

## File format

The `.dxft` format stores a vocabulary and an optional token stream:

| Field | Representation |
|---|---|
| Magic | UInt32 `0x44584654` (little-endian bytes `54 46 58 44` / ASCII `TFXD`) |
| Vocabulary size | UInt32 |
| Token count | UInt32 |
| Vocabulary JSON length | UInt32 |
| Token stream | UInt32 × token count |
| Vocabulary | JSON |

All integer fields are little-endian. The token stream starts at byte offset 16, allowing direct memory-mapped access.

A vocabulary-only file has a token count of zero.

## Limits

- In-memory inputs are limited to 4 GiB.
- Streaming raw-token encoding is not subject to the in-memory input limit.
- A `.dxft` dataset supports up to 4,294,967,295 tokens.
- Vocabulary size is limited to 65,536 entries, plus 16 reserved special tokens.
- Training requires the distinct-word representation and pair table to fit in available GPU memory.
- The current distinct-word limit is approximately 13 million.

## License

[MIT](LICENSE)
