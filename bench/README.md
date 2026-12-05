# Benchmarking and Comparison Tools

Tools for profiling `MetalBPE` and comparing its merge sequences, token streams, and throughput against reference BPE implementations (Hugging Face `tokenizers` and `tiktoken`).

## Setup

```bash
./scripts/download-enwik9.sh
python3 -m venv bench/venv
bench/venv/bin/pip install tokenizers tiktoken sentencepiece
mkdir -p bench/out
```

Intermediate outputs are written to `bench/out/` (ignored by git alongside `data/` and `bench/venv/`).

## Tools

### Swift opt-in test suites

All timing and comparison suites run in release mode (`-c release`) and are gated by environment variables:

| Suite / Test | Purpose | Command |
|---|---|---|
| `Regression` | Full `enwik9` 16K/32K/64K train + tokenize; verifies vocab fingerprints, `.dxft` and token-stream hashes, token counts, and lossless round-trip | `./scripts/regression.sh` |
| `Bench` | End-to-end train + tokenize timing, peak RSS, and peak memory footprint (single process) | `./scripts/benchmark.sh` or `METALBPE_BENCH_VOCAB=16384 swift test -c release --no-parallel --filter Bench` |
| `Profile` | Per-kernel GPU timing breakdown across training stages | `METALBPE_PROFILE=1 swift test -c release --no-parallel --filter Profile` |
| `MergeDump` | Dumps the learned merge sequence (`rank`, `left`, `right`, `count`) as hex TSV and saves `.dxft` | `METALBPE_DUMP_OUT=$PWD/bench/out/ours.tsv METALBPE_DUMP_VOCAB=16384 swift test -c release --filter MergeDump` |
| `TokenCompare/gpuVersusCPU` | Compares GPU token stream against an independent single-pass CPU greedy encoder | `METALBPE_TOKCMP_VOCAB=bench/out/ours.dxft swift test -c release --filter gpuVersusCPU` |
| `TokenCompare/diffStreams` | Region-by-region diff between two token streams over the same corpus | `METALBPE_DIFF_VOCAB=… METALBPE_DIFF_A=… METALBPE_DIFF_B=… swift test -c release --filter diffStreams` |

### Python scripts

| Script | Purpose |
|---|---|
| `pretok.py` | Hugging Face regex equivalent of `PreTokenizer.swift`, plus a byte-level verification check (`python pretok.py CORPUS BYTES`) |
| `hf_train.py CORPUS VOCAB OUT.tsv [same\|bytelevel]` | Trains Hugging Face BPE (`same` uses `MetalBPE`'s pre-tokenizer regex; `bytelevel` uses standard GPT-2 ByteLevel) and emits merges as hex TSV plus `.json` |
| `hf_encode.py TOKENIZER.json CORPUS` | Tokenizes with Hugging Face (`encode_batch_fast`, all cores); times encode calls only |
| `compare_merges.py OURS.tsv THEIRS.tsv` | Compares two merge sequences grouped by equal-count ties and reports the first real divergence |
| `tiktoken_ours.py VOCAB.dxft CORPUS OUT.bin` | Runs rank-ordered BPE via `tiktoken` using a `MetalBPE` vocabulary and pre-tokenizer regex |

## Common Workflows

### Verify training parity against Hugging Face

```bash
METALBPE_DUMP_OUT=$PWD/bench/out/ours.tsv METALBPE_DUMP_VOCAB=16384 swift test -c release --filter MergeDump
bench/venv/bin/python -I bench/hf_train.py data/enwik9 16384 bench/out/hf.tsv same
bench/venv/bin/python -I bench/compare_merges.py bench/out/ours.tsv bench/out/hf.tsv
```

### Compare greedy GPU encoding against rank-ordered BPE

```bash
METALBPE_TOKCMP_VOCAB=bench/out/ours.dxft swift test -c release --filter gpuVersusCPU
bench/venv/bin/python -I bench/tiktoken_ours.py bench/out/ours.dxft data/enwik9 bench/out/rank.bin
METALBPE_DIFF_VOCAB=bench/out/ours.dxft METALBPE_DIFF_A=bench/out/ours_cpu_greedy.bin \
  METALBPE_DIFF_B=bench/out/rank.bin swift test -c release --filter diffStreams
```

## Measurement Protocol

- **Use `--no-parallel` for timing tests.** Swift Testing runs suites concurrently by default, which inflates timings.
- **Measure multiple rounds and report median (and IQR or min–max).** Cold first runs include page-cache warmup; `./scripts/benchmark.sh` runs 5 rounds per vocabulary size and reports the median.
- **Run on an idle, cool machine.** Background CPU load disproportionately slows CPU baselines, and sustained load on fanless Apple Silicon Macs introduces thermal throttling.
- **Alternate A/B runs in separate processes.** Interleave baseline and candidate runs to cancel thermal or OS drift.

## Fairness Notes

- **Always record `Tokenizer.fingerprint`.** Verify both sides are evaluated with the exact same vocabulary trained on the exact same corpus.
- **Distinguish semantics.** `MetalBPE` performs greedy longest-match encoding; Hugging Face `tokenizers` and `tiktoken` perform rank-ordered BPE. Passing `MetalBPE`'s regex to Hugging Face is useful for merge-equality checks, while throughput comparisons should also measure each library's native configuration.
- **Use consistent units.** Report MB/s as 1,000,000 bytes/s (not MiB/s).
- **Account for I/O scope.** `MetalBPE`'s `encode(contentsOf:to:)` streams from disk and writes the output file inside the timed call, whereas `hf_encode.py` and `tiktoken_ours.py` read/decode the corpus outside the timer and do not write output to disk.
- **Verify losslessness and report token counts.** Always confirm byte-exact round-trip decoding alongside throughput and compression ratio.
