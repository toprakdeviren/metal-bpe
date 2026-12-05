"""Train Hugging Face BPE and write its merges as hex TSV.

    hf_train.py CORPUS VOCAB_SIZE OUT.tsv [same|bytelevel]

same       our pre-tokenizer (bench/pretok.py) + byte-level alphabet; same number
           of learned entries (metal-bpe's 16 special tokens come on top).
bytelevel  HF's standard GPT-2 style ByteLevel pre-tokenizer, full VOCAB_SIZE.
"""
import json, os, resource, sys, time
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pretok

corpus, vocab, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
mode = sys.argv[4] if len(sys.argv) > 4 else "same"

tk = Tokenizer(models.BPE())
if mode == "same":
    tk.pre_tokenizer = pre_tokenizers.Sequence([
        pretok.hf_split(), pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    size = vocab
else:
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    size = vocab
tk.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(vocab_size=size, show_progress=False,
                              initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
if mode == "same":
    # tk.train([file]) feeds HF one line at a time, which would split words
    # that contain newlines ("\n\n", ".\n\n"). Feed ~1 MB pieces cut right
    # after a run of newlines instead: a word always starts there.
    import re
    text = open(corpus, "rb").read().decode("utf-8")
    cuts = [m.end() for m in re.finditer(r"\n+(?=[^\n])", text)]
    pieces, last, target = [], 0, 1_000_000
    for c in cuts:
        if c - last >= target:
            pieces.append(text[last:c]); last = c
    pieces.append(text[last:])
    t0 = time.perf_counter()
    tk.train_from_iterator(pieces, trainer, length=len(pieces))
    seconds = time.perf_counter() - t0
else:
    t0 = time.perf_counter()
    tk.train([corpus], trainer)
    seconds = time.perf_counter() - t0

# GPT-2 byte <-> printable-character map used by ByteLevel.
bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
cs = bs[:]
n = 0
for b in range(256):
    if b not in bs:
        bs.append(b); cs.append(256 + n); n += 1
to_byte = {chr(c): b for b, c in zip(bs, cs)}
def raw(s): return bytes(to_byte[ch] for ch in s)

model = json.loads(tk.to_str())["model"]
merges = [m.split(" ") if isinstance(m, str) else m for m in model["merges"]]
tk.save(out.rsplit(".", 1)[0] + ".json")
with open(out, "w") as f:
    for i, (a, b) in enumerate(merges):
        f.write(f"{i}\t{raw(a).hex()}\t{raw(b).hex()}\t\n")
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20   # bytes on macOS
print(f"HF {mode}: {len(merges)} merges, vocab {tk.get_vocab_size()}, train {seconds:.2f} s, "
      f"peak RSS {rss:,.0f} MiB, threads {os.environ.get('RAYON_NUM_THREADS', 'all')}")
