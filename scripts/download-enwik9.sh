#!/bin/sh
# Ensures data/enwik9 exists and is byte-identical to the reference corpus.
#   ./scripts/download-enwik9.sh                          download (if missing) + verify
#   ENWIK9=/path/to/enwik9 ./scripts/download-enwik9.sh   use your own copy (symlinked, never modified)
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DEST="$ROOT/data/enwik9"
URL="https://mattmahoney.net/dc/enwik9.zip"
SIZE=1000000000
SHA256=159b85351e5f76e60cbe32e04c677847a9ecba3adc79addab6f4c6c7aa3744bc

verify() {
  [ "$(wc -c < "$1" | tr -d ' ')" = "$SIZE" ] || { echo "error: $1 is not $SIZE bytes" >&2; return 1; }
  [ "$(shasum -a 256 "$1" | cut -d' ' -f1)" = "$SHA256" ] || { echo "error: SHA-256 mismatch for $1" >&2; return 1; }
}

mkdir -p "$ROOT/data"
TMP=""
trap '[ -z "$TMP" ] || rm -rf "$TMP"' EXIT INT TERM HUP

if [ -n "${ENWIK9:-}" ] && ! { [ -f "$DEST" ] && verify "$DEST" 2>/dev/null; }; then
  echo "Verifying $ENWIK9 ..."
  verify "$ENWIK9"
  # Only ever replace a symlink or a missing path; never clobber a regular file.
  if [ -e "$DEST" ] && [ ! -L "$DEST" ]; then
    echo "error: $DEST exists and is not a valid corpus; move it away first" >&2; exit 1
  fi
  ln -sf "$ENWIK9" "$DEST"
elif [ -f "$DEST" ]; then
  echo "Verifying $DEST ..."
  if ! verify "$DEST"; then
    echo "Remove or fix $DEST (or pass ENWIK9=...) and re-run." >&2; exit 1
  fi
else
  echo "data/enwik9 not found. Downloading $URL (~322 MB, unpacks to 1 GB) ..."
  # Same filesystem as DEST so the final mv is an atomic rename.
  TMP=$(mktemp -d "$ROOT/data/.download.XXXXXX")
  curl -fL --progress-bar -o "$TMP/enwik9.zip" "$URL"
  unzip -q "$TMP/enwik9.zip" -d "$TMP"
  verify "$TMP/enwik9"
  mv "$TMP/enwik9" "$DEST"
fi
echo "enwik9 OK ($SIZE bytes, sha256 verified)"
