"""Which llama-server flags to try for a model, fastest first.

The order and values come from the 32,000-token benchmarks in results/overnight/FINAL_RESULTS.md
and bench/SUMMARY.tsv (RTX 3090, 125 GB RAM). `python3 chat/tune.py MODEL` measures the candidates
on the machine at hand and saves the winner, which then goes to the front of the list.
"""
import json
from pathlib import Path

TUNED_PATH = Path(__file__).resolve().parent / "tuned.json"

# Expert weights that live in host RAM are copied to the GPU once per prompt batch, so a 4096
# batch copies them an eighth as often as llama-server's default of 512. Not used when the whole
# model is on the GPU: nothing is copied there, and the larger compute buffer costs VRAM.
BIG_BATCH = ["-b", "4096", "-ub", "4096"]
# Experts in pinned RAM, read in place by the GPU, with the hot ones promoted into a VRAM cache.
ZEROCOPY = ["-ot", r"\.ffn_(up|down|gate)_exps\.=CUDA_Host", "--moe-expert-zerocopy"]
# Experts streamed from the SSD: slowest, but the model does not have to fit in RAM.
DIRECT_IO = ["--moe-expert-storage", "cache", "--moe-expert-direct-io"]
# Prefers experts already in VRAM. Changes the output slightly; 0.01 showed no measurable quality
# loss in this project's tests, 0.02 made text more repetitive.
TURBO = ["--moe-expert-bias", "0.01"]
CACHE_MIB = (14336, 8192)
# Matches the benchmark runs. Harmless for the other configurations.
LAUNCH_ENV = {"SVRAM_SCORE_DECAY": "0.99"}
RAM_HEADROOM_GIB = 6


def available_ram_gib():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 ** 2
    except (OSError, ValueError, IndexError):
        pass
    return 0.0  # unknown: do not risk pinning the model


def _fast(offload_layers):
    return [["-ngl", "999"]] + [["-ngl", "999", "--n-cpu-moe", str(n), *BIG_BATCH] for n in offload_layers]


def _tiered(storage):
    return [["-ngl", "999", *storage, "--moe-expert-cache-size", str(mib), *BIG_BATCH] for mib in CACHE_MIB]


def candidates(kind, mode, size_gib, ram_gib):
    """Ordered argument lists; the first that starts without running out of memory is used."""
    if kind != "moe":
        return [["-ngl", n] for n in ("999", "60", "45", "32", "20", "10")]
    if mode not in ("tiered", "turbo"):
        return _fast((4, 8, 14, 20, 25, 30))
    # Pinned memory cannot be swapped out, so only pin when the whole model clearly fits.
    ladder = _tiered(ZEROCOPY) if ram_gib >= size_gib + RAM_HEADROOM_GIB else []
    ladder += _tiered(DIRECT_IO)
    return [args + TURBO for args in ladder] if mode == "turbo" else ladder


def speculate(args):
    """Flags that draft text repeating the context, checked by the model, so nothing approximate is added.

    The cache tiers only take short batches (one token plus the draft): 8 for zero-copy, 4 for SSD
    streaming. Longer ones bypass the cache. Without a cache, llama-server's long drafts are fine.
    """
    longest = 7 if "--moe-expert-zerocopy" in args else 3 if "--moe-expert-storage" in args else None
    if longest is None:
        return ["--spec-default"]
    lookup = min(4, longest)
    return ["--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", str(lookup), "--spec-ngram-simple-size-m", str(longest)]


def _load_tuned():
    try:
        return json.loads(TUNED_PATH.read_text())
    except (OSError, ValueError):
        return {}


def save_tuned(model_id, mode, args, result):
    tuned = _load_tuned()
    tuned.setdefault(model_id, {})[mode] = {"args": args, **result}
    TUNED_PATH.write_text(json.dumps(tuned, indent=2) + "\n")


def ladder(model_id, kind, mode, size_gib, ram_gib):
    steps = candidates(kind, mode, size_gib, ram_gib)
    best = _load_tuned().get(model_id, {}).get(mode, {}).get("args")
    if best and ("--moe-expert-zerocopy" not in best or ram_gib >= size_gib + RAM_HEADROOM_GIB):
        steps = [best] + [args for args in steps if args != best]
    return steps
