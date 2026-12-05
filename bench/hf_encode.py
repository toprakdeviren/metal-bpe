"""Tokenize a corpus with a saved Hugging Face tokenizer (encode_batch_fast,
all cores), same ~10 MB newline-cut pieces as tiktoken_ours.py; times the
encode calls only.    hf_encode.py TOKENIZER.json CORPUS"""
import os, resource, sys, time
from tokenizers import Tokenizer
tk = Tokenizer.from_file(sys.argv[1])
data = open(sys.argv[2], "rb").read()
pieces, i = [], 0
while i < len(data):
    j = min(i + 10_000_000, len(data))
    if j < len(data):
        k = data.rfind(b"\n", i, j)
        if k > i: j = k + 1
    pieces.append(data[i:j]); i = j
total, seconds, threads = 0, 0.0, os.cpu_count()
for g in range(0, len(pieces), threads):
    texts = [p.decode("utf-8") for p in pieces[g:g + threads]]
    t0 = time.perf_counter()
    out = tk.encode_batch_fast(texts)
    seconds += time.perf_counter() - t0
    total += sum(len(e.ids) for e in out)
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
print(f"HF encode {os.path.basename(sys.argv[1])}: {total:,} tokens, {seconds:.2f} s = {len(data) / 1e6 / seconds:.0f} MB/s, peak RSS {rss:,.0f} MiB")
