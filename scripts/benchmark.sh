#!/bin/sh
# Train + tokenize enwik9 per vocab size, ROUNDS times (default 5), and report the median.
#   ./scripts/benchmark.sh [vocab ...]      default: 16384 32768 65536
#   ROUNDS=3 ./scripts/benchmark.sh 65536
set -eu
cd "$(dirname "$0")/.."
ROUNDS=${ROUNDS:-5}
./scripts/download-enwik9.sh   # download/verify happens before any timing starts
[ $# -gt 0 ] || set -- 16384 32768 65536
median() { sort -n | awk '{a[NR]=$1} END{print a[int((NR+1)/2)]}'; }
for v in "$@"; do
  : > /tmp/metalbpe-bench.$$
  i=1
  while [ "$i" -le "$ROUNDS" ]; do
    line=$(METALBPE_BENCH_VOCAB=$v swift test -c release --no-parallel --filter Bench 2>&1 | grep '^BENCH') \
      || { echo "error: benchmark ran no test or failed (vocab $v)" >&2; exit 1; }
    echo "  round $i: $line"
    echo "$line" | sed -E 's/.*train ([0-9.]+) s.*tokenize ([0-9.]+) s.*/\1 \2/' >> /tmp/metalbpe-bench.$$
    i=$((i+1))
  done
  t=$(cut -d' ' -f1 /tmp/metalbpe-bench.$$ | median)
  e=$(cut -d' ' -f2 /tmp/metalbpe-bench.$$ | median)
  echo "vocab $v: median of $ROUNDS  train ${t} s · tokenize ${e} s"
  rm -f /tmp/metalbpe-bench.$$
done
