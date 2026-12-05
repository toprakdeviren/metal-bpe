"""Compare two merge sequences (TSV: rank, left hex, right hex, [count]).

The first file must carry counts (metal-bpe). Both implementations pick the
highest count and break ties by the smaller pair of token ids, but they number
the 256 bytes differently (HF's ByteLevel sorts bytes by their printable
character, so e.g. the space byte sorts last). Equal-count merges may
therefore come out in a different order without either side being wrong.

The check walks the reference in runs of equal count and requires each run to
hold the same set of merges on both sides. The first run where the sets differ
is a real divergence and is reported in full."""
import sys

def load(path):
    rows = []
    for line in open(path):
        f = line.rstrip("\n").split("\t")
        rows.append((bytes.fromhex(f[1]), bytes.fromhex(f[2]), int(f[3]) if len(f) > 3 and f[3] else None))
    return rows

ours, theirs = load(sys.argv[1]), load(sys.argv[2])
n = min(len(ours), len(theirs))
pairs_o = [(a, b) for a, b, _ in ours]
pairs_t = [(a, b) for a, b, _ in theirs]

exact = next((i for i in range(n) if pairs_o[i] != pairs_t[i]), n)
print(f"merges: ours {len(ours):,}  theirs {len(theirs):,}")
print(f"identical prefix: {exact:,} merges" + (" (all)" if exact == n else ""))

i, permuted_runs, permuted_merges = 0, 0, 0
divergence = None
while i < n:
    j = i
    while j < n and ours[j][2] == ours[i][2]:
        j += 1
    if set(pairs_o[i:j]) != set(pairs_t[i:j]):
        k = next(k for k in range(i, j) if pairs_o[k] != pairs_t[k])
        divergence = (i, j, k)
        break
    if pairs_o[i:j] != pairs_t[i:j]:
        permuted_runs += 1
        permuted_merges += sum(1 for k in range(i, j) if pairs_o[k] != pairs_t[k])
    i = j

if divergence is None:
    print(f"TIE-AWARE: all {n:,} merges agree; {permuted_runs} equal-count runs differ only in order "
          f"({permuted_merges} merges at a different rank)")
else:
    i, j, k = divergence
    a, b, c = ours[k]
    ta, tb, _ = theirs[k]
    later = next((r for r in range(k, len(ours)) if pairs_o[r] == (ta, tb)), None)
    print(f"TIE-AWARE: agree up to merge {i:,} ({permuted_runs} runs reordered before it)")
    print(f"  first divergent run: ranks {i}-{j - 1}, count {c}")
    print(f"  rank {k}: ours {a!r}+{b!r} (count {c})   theirs {ta!r}+{tb!r}")
    print(f"  theirs' pick in ours: " + (f"rank {later}, count {ours[later][2]}" if later is not None else "never"))

vo = {a + b for a, b in pairs_o}
vt = {a + b for a, b in pairs_t}
print(f"vocabulary (merged byte strings): common {len(vo & vt):,} · only ours {len(vo - vt):,} · only theirs {len(vt - vo):,}")
