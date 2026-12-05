"""Rank-ordered BPE with metal-bpe's own vocabulary and pre-tokenizer, via
tiktoken (BPE within each pre-token, always merging the lowest-rank pair;
rank = metal-bpe token id = merge order).

    tiktoken_ours.py VOCAB.dxft CORPUS OUT.bin

Writes raw little-endian UInt32 ids. Reports encode time only (the corpus is
read and decoded to str outside the timer), in ~100 MB groups of ~10 MB
pieces cut after a newline, encode_ordinary_batch on all cores."""
import json, os, resource, struct, sys, time
from array import array
import tiktoken
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pretok

vocab_path, corpus, out = sys.argv[1:4]
raw = open(vocab_path, "rb").read()
_, size, ntok, jlen = struct.unpack("<4I", raw[:16])
entries = json.loads(raw[16 + 4 * ntok:16 + 4 * ntok + jlen])
ranks = {bytes(e): i for i, e in enumerate(entries) if e}     # the 16 empty specials are left out
enc = tiktoken.Encoding(name="metal-bpe", pat_str=pretok.PATTERN, mergeable_ranks=ranks, special_tokens={})

data = open(corpus, "rb").read()
threads = os.cpu_count()
pieces, i, target = [], 0, 10_000_000
while i < len(data):
    j = min(i + target, len(data))
    if j < len(data):
        k = data.rfind(b"\n", i, j)
        if k > i: j = k + 1
    pieces.append(data[i:j]); i = j

total, seconds = 0, 0.0
with open(out, "wb") as f:
    for g in range(0, len(pieces), threads):
        texts = [p.decode("utf-8") for p in pieces[g:g + threads]]
        t0 = time.perf_counter()
        ids = enc.encode_ordinary_batch(texts, num_threads=threads)
        seconds += time.perf_counter() - t0
        for part in ids:
            array("I", part).tofile(f); total += len(part)
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
print(f"tiktoken {tiktoken.__version__} (metal-bpe vocab {size}, rank-ordered BPE): {total:,} tokens, "
      f"encode {seconds:.2f} s = {len(data) / 1e6 / seconds:.0f} MB/s, {threads} threads, {len(pieces)} pieces, peak RSS {rss:,.0f} MiB")
