#!/usr/bin/env python3
"""Does speculation pay off on top of the expert cache? Tests on recorded data, no GPU needed.

  cost     does "hot compute + misses x PCIe time" reproduce the measured decode speeds?
  routing  when text repeats, are the same experts used? (routing traces + the tokens that produced them)
  union    how many experts does a batch of k consecutive tokens miss, compared with one token?
  payoff   replay n-gram drafting on the traces, charging misses for every token in the batch, wrong drafts included

Inputs: results/overnight/bench, results/rtx3090/traces, results/rtx3090/quality. Qwen3-30B-A3B Q8_0.
"""
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
LAYERS, TOP_K = 48, 8
EXPERT_MB = 3 * 2048 * 768 * 34 / 32 / 1e6      # gate, up, down at Q8_0
PCIE_GBPS = 10.6                                # measured, results/overnight/LOG.md 02:06
MISS_MS = EXPERT_MB / PCIE_GBPS
SLOTS = int(14336 * 1.048576 / EXPERT_MB / LAYERS)  # per layer, 14 GiB cache


def bench_ms(name, skip=2048):
    return mean(json.loads((ROOT / f"results/overnight/bench/{name}.json").read_text())["step_ms"][skip:])


def load(i):
    """[(token, {layer: experts})] for every generated token of prompt i"""
    rows, cur, last = [], {}, -1
    for line in (ROOT / f"results/rtx3090/traces/q8-p{i}.trace").read_text().splitlines():
        layer, *experts = map(int, line.split())
        if layer <= last:
            rows.append(cur)
            cur = {}
        cur[layer], last = frozenset(experts), layer
    rows.append(cur)
    tokens = json.loads((ROOT / f"results/rtx3090/quality/q8-p{i}.json").read_text())["tokens"]
    return list(zip(tokens, rows[-len(tokens):]))


class Lru:
    def __init__(self):
        self.used, self.clock = [dict() for _ in range(LAYERS)], 0

    def touch(self, need):
        """need: {layer: set}. Returns the (layer, expert) pairs that were missing."""
        self.clock += 1
        missing = []
        for layer, experts in need.items():
            cache = self.used[layer]
            missing += [(layer, e) for e in experts if e not in cache]
            for e in experts:
                cache[e] = self.clock
            while len(cache) > SLOTS:
                del cache[min(cache, key=cache.get)]
        return missing


def cost():
    hot = bench_ms("F0-hot-proxy-v2")
    print(f"expert {EXPERT_MB:.2f} MB, {MISS_MS:.3f} ms over PCIe, {SLOTS} slots per layer, all-hot step {hot:.1f} ms")
    for name, hit in (("G-exact-run2", .945), ("G-bias0.01-run2", .984), ("G-bias0.02-run2", .992)):
        misses = LAYERS * TOP_K * (1 - hit)
        print(f"  {name:17} {misses:5.1f} misses/token  model {hot + misses * MISS_MS:5.1f} ms  measured {bench_ms(name):5.1f} ms")


def routing(streams):
    flat = [(token, experts, s) for s, stream in enumerate(streams) for token, experts in stream]
    starts = {i for i, x in enumerate(flat) if i == 0 or flat[i - 1][2] != x[2]}
    cache, seen = Lru(), defaultdict(list)
    stats = defaultdict(lambda: [0, 0, 0, 0, 0])  # tokens, experts shared, misses, misses predicted, wrong loads
    base = defaultdict(int)
    for i, (token, experts, _) in enumerate(flat):
        resident = [set(c) for c in cache.used]
        missing = set(cache.touch(experts))
        best = 0
        for j in seen[token]:
            n = 0
            while i - n >= 0 and j - n >= 0 and flat[i - n][0] == flat[j - n][0] and n < 32:
                n += 1
                if i - n + 1 in starts or j - n + 1 in starts:
                    break
            if n >= best:
                best, source = n, j
        bucket = "none" if best == 0 else "1" if best == 1 else "2" if best == 2 else "3-4" if best < 5 else "5-8" if best < 9 else "9+"
        s = stats[bucket]
        s[0] += 1
        s[2] += len(missing)
        if best:
            past = flat[source][1]
            s[1] += sum(len(past[l] & experts[l]) for l in experts)
            load = {(l, e) for l in past for e in past[l] if e not in resident[l]}
            s[3] += len(load & missing)
            s[4] += len(load - missing)
        seen[token].append(i)
    print("\nrouting reuse: matched context length (tokens) vs same experts chosen")
    print("  match  tokens  same experts  misses/token  misses predicted  wrong loads/token")
    for b in ("none", "1", "2", "3-4", "5-8", "9+"):
        n, shared, miss, hit, wrong = stats[b]
        if n:
            print(f"  {b:5} {n:7} {shared / n / LAYERS / TOP_K:12.1%} {miss / n:13.1f} {hit / max(1, miss):17.1%} {wrong / n:17.1f}")


def union(streams):
    print("\nbatches of k consecutive tokens (warm cache): distinct experts and misses per batch")
    for k in (1, 2, 4, 8, 16):
        cache, need_n, miss_n, batches = Lru(), 0, 0, 0
        for pass_, stream in enumerate(streams):
            for i in range(0, len(stream) - k + 1, k):
                need = {l: frozenset().union(*(e[l] for _, e in stream[i:i + k])) for l in range(LAYERS)}
                miss = cache.touch(need)
                if pass_:  # first prompt only warms the cache
                    need_n += sum(map(len, need.values())); miss_n += len(miss); batches += 1
        print(f"  k={k:<3} distinct {need_n / batches / LAYERS:5.1f}/layer  misses/batch {miss_n / batches:6.1f}  misses/token {miss_n / batches / k:5.1f}")


def payoff(streams, n=3):
    """Projected tokens/s. The extra compute per drafted token is not measured yet, so it is swept."""
    hot = bench_ms("F0-hot-proxy-v2")
    print("\nn-gram drafting on the cache, projected tokens/s (extra compute per drafted token: 0.5 / 1.5 / 3 ms)")
    for name, repeat in (("new text", False), ("repeating text", True)):
        for draft_max in (0, 3, 7):
            cache, steps, tokens, drafted, missed = Lru(), 0, 0, 0, 0
            for s, stream in enumerate(streams):
                text = stream + stream if repeat else stream    # second half repeats the first word for word
                first = len(stream) if repeat else n
                index, i = {}, n
                for _, experts in text[:n]:
                    cache.touch(experts)
                while i < len(text):
                    source = index.get(tuple(t for t, _ in text[i - n:i]))
                    draft = text[source:min(source + draft_max, i)] if source else []
                    good = 0
                    while good < len(draft) and i + good < len(text) and text[i + good][0] == draft[good][0]:
                        good += 1
                    # the batch is the last accepted token plus the draft; experts of wrong drafts: those of the draft source
                    batch = [text[i - 1][1]] + [text[i + g][1] for g in range(good)] + [e for _, e in draft[good:]]
                    miss = cache.touch({l: frozenset().union(*(e[l] for e in batch)) for l in range(LAYERS)})
                    if i >= first:
                        steps += 1; tokens += good + 1; drafted += len(draft); missed += len(miss)
                    for j in range(i, min(i + good + 1, len(text))):
                        index[tuple(t for t, _ in text[j - n:j])] = j
                    i += good + 1
            speeds = [1000 * tokens / (steps * hot + missed * MISS_MS + drafted * extra) for extra in (.5, 1.5, 3)]
            print(f"  {name:15} draft {draft_max}: {tokens / steps:4.2f} tokens/step, {missed / tokens:5.1f} misses/token  "
                  + " / ".join(f"{v:.0f}" for v in speeds))


if __name__ == "__main__":
    cost()
    data = [load(i) for i in range(1, 9)]
    routing(data)
    union(data)
    payoff(data)
