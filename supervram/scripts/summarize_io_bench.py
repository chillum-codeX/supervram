#!/usr/bin/env python3
"""Per-configuration mean/stdev of bench_io_pipeline.sh runs (reads the SUMMARY.tsv lines written by summarize_bench.py).

Run names are ram-<config>-rep<N>; prints prefill seconds, decode t/s and total seconds per config, and the change vs `base`.
"""
import re
import statistics
import sys
from collections import defaultdict

rows = defaultdict(lambda: defaultdict(list))
for line in open(sys.argv[1] if len(sys.argv) > 1 else "results/opt-io/SUMMARY.tsv"):
    parts = line.rstrip("\n").split("\t")
    m = re.match(r"ram-(.+)-rep\d+$", parts[0])
    if not m:
        continue
    kv = dict(p.split("=", 1) for p in parts[1:] if "=" in p and not p.startswith("by_pos"))
    for k in ("prefill_s", "decode_tps", "total_s"):
        rows[m.group(1)][k].append(float(kv[k]))


def fmt(v):
    return f"{statistics.mean(v):7.1f} ±{(statistics.stdev(v) if len(v) > 1 else 0):4.1f}"


base = rows.get("base")
print(f"{'config':10s} {'n':>2s} {'prefill_s':>14s} {'decode_tps':>14s} {'total_s':>14s}   vs base (prefill / decode / total)")
for cfg, r in rows.items():
    rel = ""
    if base and cfg != "base":
        b = {k: statistics.mean(base[k]) for k in base}
        rel = (f"{statistics.mean(r['prefill_s']) / b['prefill_s']:.3f}x / {statistics.mean(r['decode_tps']) / b['decode_tps']:.3f}x / "
               f"{statistics.mean(r['total_s']) / b['total_s']:.3f}x")
    print(f"{cfg:10s} {len(r['total_s']):2d} {fmt(r['prefill_s'])} {fmt(r['decode_tps'])} {fmt(r['total_s'])}   {rel}")
