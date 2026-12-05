#!/bin/sh
# Full-corpus correctness check (token counts + vocab fingerprints). Needs a Metal Mac.
# Training time is NOT asserted; use benchmark.sh for performance.
set -eu
cd "$(dirname "$0")/.."
./scripts/download-enwik9.sh
METALBPE_REGRESSION=1 swift test -c release --no-parallel --filter 'Regression'
