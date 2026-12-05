"""Our pre-tokenizer (Sources/MetalBPE/PreTokenizer.swift) as a regex for
Hugging Face tokenizers, plus a byte-level port of the Swift rule to check it.

Dedup splits on byte classes: letter (A-Z, a-z and every byte >= 0x80),
digit, space, punctuation, newline, apostrophe. Spaces attach to whatever
follows them, an apostrophe to the letters after it, newlines to the word
before them. A boundary depends only on the classes of two adjacent bytes,
so the rule is a regular language. A non-ASCII character is all bytes >= 0x80,
i.e. entirely "letter", so the regex can work on characters.

Word = spaces, then letters | digits | punctuation ending in an apostrophe
followed by letters | punctuation, then newlines; or spaces and newlines
alone; or newlines alone (only at the very start of a text)."""

L = r"A-Za-z\x{80}-\x{10FFFF}"
P = r"[^A-Za-z0-9 \n\x{80}-\x{10FFFF}]"          # punctuation, apostrophe included
PATTERN = (rf" *(?:[{L}]+|[0-9]+|{P}*'[{L}]+|{P}+)\n*"
           r"| +\n*"
           r"|\n+")


def char_class(b):
    if b == 0x0A: return 4
    if b == 0x27: return 5
    if b == 0x20: return 2
    if 0x30 <= b <= 0x39: return 1
    if b >= 0x80: return 0
    if 0x61 <= b <= 0x7A or 0x41 <= b <= 0x5A: return 0
    return 3


def is_boundary(prev, cls):
    if cls == 4: return False             # a newline ends the word before it
    if prev == 4: return True             # ... and the next word starts after it
    if prev == 5 and cls == 0: return False   # apostrophe + letters
    p = 3 if prev == 5 else prev
    c = 3 if cls == 5 else cls
    if p == 2: return False               # spaces attach to whatever follows
    if c == 2: return True
    return c != p


def swift_words(data):
    """PreTokenizer.swift's word split, byte for byte."""
    words, start, prev = [], 0, char_class(data[0])
    for i in range(1, len(data)):
        cls = char_class(data[i])
        if is_boundary(prev, cls):
            words.append(data[start:i]); start = i
        prev = cls
    words.append(data[start:])
    return words


def hf_split():
    from tokenizers import pre_tokenizers, Regex
    return pre_tokenizers.Split(Regex(PATTERN), behavior="isolated")


if __name__ == "__main__":
    import sys
    data = open(sys.argv[1], "rb").read(int(sys.argv[2]))
    while True:                      # cut at a character boundary
        try: text = data.decode("utf-8"); break
        except UnicodeDecodeError: data = data[:-1]
    ours = swift_words(data)
    theirs = [p.encode("utf-8") for p, _ in hf_split().pre_tokenize_str(text)]
    print(f"bytes {len(data):,}  words: swift-rule {len(ours):,}  hf-regex {len(theirs):,}")
    if ours == theirs:
        print("IDENTICAL word sequences")
    else:
        i = next(i for i, (a, b) in enumerate(zip(ours, theirs)) if a != b)
        print("FIRST DIFFERENCE at word", i, ours[i-2:i+3], theirs[i-2:i+3])
