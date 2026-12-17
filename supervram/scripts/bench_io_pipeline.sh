#!/usr/bin/env bash
# Exactness gate + RTX 3090 benchmark for patches 0011 (pipelined/chunked miss reads) and 0012 (prefill read-ahead).
# Both features are off by default and switched on only through environment variables, so every comparison below runs the
# SAME binary with the SAME arguments (matched --n-batch/--n-ubatch on both sides) and only flips the variables.
#
# Usage (from supervram/, after rebuilding llama.cpp + svram-verify with patches 0001-0012 applied):
#   scripts/bench_io_pipeline.sh            # exactness gate, then 3 reps of each RAM-poor configuration
#   REPS=1 SKIP_BENCH=1 scripts/bench_io_pipeline.sh   # exactness gate only (~5 min)
# Env: MODEL (Qwen3-30B-A3B-Q8_0.gguf), CORPUS (32k docs corpus), RA_MIB (read-ahead budget, default 448: 2 buffers of one
#      Q8_0 expert weight), RAM_CAP (4G), REPS (3), CHUNK_KIB (256), OUT (results/opt-io).
# Results: $OUT/exact-*.json (compare_verify reports; "tokens_identical" and "logits_hashes_identical" must both be true)
#          $OUT/SUMMARY.tsv (one line per run: prefill_s, decode_tps, total_s), $OUT/*.json (cold_run records incl. SSD bytes, peak RAM)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
MODELS="${SUPERVRAM_MODELS:-$HOME/models}"
MODEL="${MODEL:-$MODELS/Qwen3-30B-A3B-Q8_0.gguf}"
CORPUS="${CORPUS:-${LONGCTX_CORPUS:-/tmp/claude-1000/dio/corpus-32k.txt}}"
[ -f "$CORPUS" ] || python3 scripts/make_corpus.py third_party/llama.cpp "$CORPUS"
RA_MIB="${RA_MIB:-448}"; RAM_CAP="${RAM_CAP:-4G}"; REPS="${REPS:-3}"; CHUNK_KIB="${CHUNK_KIB:-256}"
OUT="${OUT:-results/opt-io}"; mkdir -p "$OUT"
SV=build/svram-verify
FORCE=results/overnight/bench/canonical-out-2048.txt

# configurations: name -> environment
declare -A CFG=(
  [base]=""
  [pipe]="SVRAM_IO_PIPELINE=1"
  [pipechunk]="SVRAM_IO_PIPELINE=1 SVRAM_IO_CHUNK_KIB=$CHUNK_KIB"
  [ra]="SVRAM_PREFILL_READAHEAD_MIB=$RA_MIB"
  [both]="SVRAM_IO_PIPELINE=1 SVRAM_PREFILL_READAHEAD_MIB=$RA_MIB"
)
ORDER=(base pipe pipechunk ra both)

echo "== 1/2 exactness gate (tokens + per-step logits hashes vs. the same binary with everything off) =="
# (a) decode misses: small cache so most steps miss, n-ubatch 1
# (b) prefill: 8k-token prompt in 2048-token batches (the read-ahead path), then a short decode
gate() { # name args...
  local name="$1"; shift
  for c in "${ORDER[@]}"; do
    env SVRAM_DIRECT_IO=1 ${CFG[$c]} "$SV" --model "$MODEL" --storage cache --direct-io "$@" --json "$OUT/gate-$name-$c.json" \
      > "$OUT/gate-$name-$c.out" 2> "$OUT/gate-$name-$c.err"
  done
  for c in "${ORDER[@]:1}"; do
    python3 scripts/compare_verify.py "$OUT/gate-$name-base.json" "$OUT/gate-$name-$c.json" --output "$OUT/exact-$name-$c.json" > /dev/null || true
    python3 - "$OUT/exact-$name-$c.json" "$name" "$c" <<'PY'
import json, sys
r = json.load(open(sys.argv[1])); ok = r["tokens_identical"] and r["logits_hashes_identical"]
print(f"  {sys.argv[2]:8s} {sys.argv[3]:10s} tokens_identical={r['tokens_identical']} logits_hashes_identical={r['logits_hashes_identical']}  {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
PY
  done
}
gate decode --cache-mib 4096 --n-ctx 2048 --n-batch 1 --n-ubatch 1 --n-predict 256 \
  --prompt "Compare the advantages and disadvantages of microservice architecture versus a monolith for a startup with five engineers."
gate prefill --cache-mib 8192 --n-ctx 8448 --n-batch 2048 --n-ubatch 2048 --prompt-file "$CORPUS" --prompt-tokens 8192 --n-predict 32
for c in "${ORDER[@]:1}"; do
  grep -h "ra_stats\|read-ahead" "$OUT/gate-prefill-$c.err" "$OUT/gate-prefill-$c.out" 2>/dev/null | tail -2 | sed "s/^/  [$c] /" || true
done

[ -n "${SKIP_BENCH:-}" ] && exit 0

echo "== 2/2 RAM-poor benchmark: ${RAM_CAP} RAM cap, evicted page cache, 32k prompt + 2048 forced output, exact (no bias) =="
for rep in $(seq 1 "$REPS"); do
  for c in "${ORDER[@]}"; do
    name="ram-$c-rep$rep"
    env SVRAM_DIRECT_IO=1 ${CFG[$c]} python3 scripts/cold_run.py --model "$MODEL" --svram-verify "$SV" --ram-cap "$RAM_CAP" \
      --name "$name" --out-dir "$OUT" -- --storage cache --cache-mib 14336 --direct-io \
      --warm results/overnight/warm-profile-q8.txt --n-ctx 36352 --n-batch 4096 --n-ubatch 4096 \
      --prompt-file "$CORPUS" --prompt-tokens 32000 --force-tokens "$FORCE" --n-predict 2048 --ignore-eos > /dev/null
    python3 scripts/summarize_bench.py "$OUT/$name.verify.json" "$name"
  done
done
echo "Per-config means: python3 scripts/summarize_io_bench.py $OUT/SUMMARY.tsv"
