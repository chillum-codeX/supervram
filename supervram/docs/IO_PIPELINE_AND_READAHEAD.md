# Patches 0011-0012: pipelined miss reads and prefill read-ahead

Status: **implemented, CPU-verified, not yet measured on the RTX 3090.** Both features are off by default and are switched on
with environment variables, so a build with these patches behaves exactly like 0001-0010 until you opt in. No number in
this file is a measurement on the GPU; the gains are estimates from the existing logs and are labeled as such. Run
`scripts/bench_io_pipeline.sh` on the 3090 before believing any of them.

## Why these two

The measured profile (`results/overnight/`, `writer_handoff/EVIDENCE_LEDGER.md`) says the RAM-poor path is I/O-bound, but
not perfectly: some of the time is spent waiting for the SSD and the GPU in turn instead of at the same time.

- **Prefill (time to first token).** RAM-poor 32k prefill: 122.8 s cold, 80.1 s with warm start (14 GiB cache). Both fit
  `SSD bytes / 2.4 GB/s + ~25-30 s` (cold: 8 prompt batches x ~29 GB of experts read; warm: about half of each batch's
  experts come from VRAM via `copy_resident`). The ~25-30 s is serial: before this patch every prompt-batch weight was read
  only after the GPU had produced that layer's router ids, so the GPU sat idle during the read and the SSD sat idle during
  the compute. Overlapping them makes prefill `max(read, compute)` rather than `read + compute`.
- **Decode.** A miss read used to finish *all* reads of a layer before issuing *any* host-to-device copy. When a layer has
  several misses, the copies of the first ones can run while the others are still being read.

## 0011 - pipelined and chunked miss reads (decode)

`ggml_expert_io_pool::run_streamed()` hands each finished read back to the calling thread while the others are still in
flight; `read_direct` issues each expert's `tensor_set_async` as soon as all of its chunks have landed.

| Variable | Effect |
|---|---|
| `SVRAM_IO_PIPELINE=1` | copy each missed expert as soon as it is read, not after the whole batch |
| `SVRAM_IO_CHUNK_KIB=N` | split each expert read into N KiB reads (rounded to 4 KiB) so one miss keeps several reads in flight |

Same bytes, same slots, same bookkeeping: only the order and timing of the copies change. **Expected gain: small**
(estimate a few percent of decode). At a 97-99 % hit rate most layers miss 0-2 experts, so there is little to pipeline;
the chunk size is a sweep, not a known win.

## 0012 - prefill read-ahead (time to first token)

A background thread reads the expert weight that the *next* prompt-batch split will stream into a ring of pinned buffers
while the GPU computes the current one. The copy is then served from the buffer (`ra_serve`), with no read on the critical
path.

- **Order is learned, not hard-coded:** the first prompt batch records which weight follows which; every later batch
  (each ubatch streams the weights in the same order) reads ahead along that chain. Model-agnostic.
- **Reads only what a prompt batch would read:** experts that `copy_resident` takes from VRAM are skipped, so read-ahead does
  not add SSD traffic in warm-start runs.
- **Exact by construction:** weights are immutable, so a buffer filled early holds the same bytes a direct read would. A
  request the buffer does not fully cover falls back to the old direct read (`ra_fallbacks`).
- **Safety:** a buffer is refilled only after a CUDA event recorded after its last copy has completed (or after a full
  synchronize if the device has no events). The first small (decode) batch cancels any read still in flight, so read-ahead
  never competes with decode misses.

| Variable | Effect |
|---|---|
| `SVRAM_PREFILL_READAHEAD_MIB=N` | pinned budget; needs at least 2 x the largest expert weight (Q8_0 Qwen3-30B-A3B: ~214 MiB each, so 448) |
| `SVRAM_PREFILL_READAHEAD_MIN_TOKENS=N` | only batches with at least N tokens (default 128) use read-ahead |

New counters (stats struct, `svram-verify` prints `ra_stats served= fallbacks= bytes_read=`).

**Expected gain (estimate):** RAM-poor warm prefill 80 s -> roughly 50-60 s if the ~25-30 s of serial compute fully hides
behind reads; nothing if prefill turns out to be pure SSD time. Memory cost: the pinned budget (448 MiB) comes out of the
RAM cap.

## What was verified here (CPU container, no GPU)

- `test-expert-cache`: 9/9 pass. Two new tests drive the real scheduler with fake backends and a real file read with
  `O_DIRECT` at a non-4-KiB-aligned offset:
  - `test_direct_io_paths_match_host_path`: decode-path misses, 32 KiB experts, 8 experts / 3 slots (hits, misses, LRU
    evictions); outputs and hit/miss/eviction counts identical to the host-memory path for 5 configurations (direct,
    +pipeline, +4 KiB chunks, +both, +12 KiB chunks).
  - `test_prefill_readahead_matches_direct`: two different weights through the prompt-batch path (16 tokens); with
    read-ahead 9 of 12 copies are served from buffers and critical-path SSD bytes drop 3.19 MB -> 0.80 MB, outputs identical.
- Each test was checked to fail when a 4-byte offset bug was planted in the code it guards.
- ThreadSanitizer build: 3 runs of the full suite, no reports.
- Patch chain 0001-0012 applied to pristine `ce8caa6` reproduces the tree byte for byte; `svram-verify` builds and links.

**Not verified here:** CUDA compile of these paths (no `nvcc`), bit-exactness on a real model, and any speed number.

## Run on the 3090

```bash
scripts/setup_llama_cpp.sh                       # pinned llama.cpp + patches 0001-0012
# rebuild build-3090 and svram-verify as before, then:
SKIP_BENCH=1 scripts/bench_io_pipeline.sh        # exactness gate only: every line must say PASS
scripts/bench_io_pipeline.sh                     # gate + 3 reps x 5 configs, RAM-poor 32k workload
python3 scripts/summarize_io_bench.py results/opt-io/SUMMARY.tsv
```

Adopt a feature as default only if the gate passes and its mean beats `base` by more than the run-to-run stdev.

## Not in these patches (next, in order of expected payoff)

1. **Fewer prefill passes.** Prefill time is dominated by `passes x expert bytes`; `-ub 8192` already cut RAM-poor prefill
   80 -> 52 s in `results/overnight/ram4g/` but shrank the cache to 11 GiB and cost decode 42.6 -> 29.5 t/s. The slot cache
   is idle during prompt batches, so its VRAM could hold the larger compute buffer during prefill (or prefill could run
   layer-major and read each expert once per prompt). This is the biggest time-to-first-token lever left.
2. Speculative decoding (draft model / MTP) to amortize each expert load over several tokens; needs a fix for the
   `n_used > n_slots` limit first.
3. CPU compute of misses that are already in RAM (RAM-rich case).
