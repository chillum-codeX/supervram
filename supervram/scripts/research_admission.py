#!/usr/bin/env python3
"""How fast does the zero-copy tier adapt when the topic changes? Replays the routing traces, no GPU needed.

The tier admits a missed expert only if its decayed use count beats that of the slot it would replace. Eight prompts on
different topics are replayed back to back; misses are reported separately for the start and the rest of each one.
Exact routing only: the traces cannot show what the routing bias would have chosen.
"""
from research_speculation import LAYERS, MISS_MS, SLOTS, Lru, bench_ms, load


class Scored:
    """Promotion rule of ggml_backend_sched_expert_cache_promote (one token per step, copies ready at the next step)."""
    def __init__(self, decay, cap):
        self.decay, self.cap = decay, cap
        self.score = [[0.0] * 128 for _ in range(LAYERS)]
        self.resident = [set() for _ in range(LAYERS)]

    def touch(self, need):
        missing = [(l, e) for l, experts in need.items() for e in sorted(experts) if e not in self.resident[l]]
        for l, experts in need.items():
            self.score[l] = [s * self.decay + (e in experts) for e, s in enumerate(self.score[l])]
        promoted = 0
        for l, e in missing:
            if promoted == self.cap:
                break
            slots, score = self.resident[l], self.score[l]
            if len(slots) >= SLOTS:
                victim = min((x for x in slots if x not in need[l]), key=score.__getitem__)
                if score[e] <= score[victim]:
                    continue
                slots.remove(victim)
            slots.add(e)
            promoted += 1
        return missing


if __name__ == "__main__":
    streams, hot = [load(i) for i in range(1, 9)], bench_ms("F0-hot-proxy-v2")
    print(f"{'policy':24} misses/token: tokens 1-128 / 129-384   modelled tok/s")
    policies = [(f"score, decay {d}, cap {c}", Scored(d, c)) for d, c in ((.99, 48), (.99, 192), (.97, 192), (.9, 192), (.7, 192))]
    for name, cache in policies + [("always admit (LRU)", Lru())]:
        parts = [[0, 0], [0, 0]]
        for p, stream in enumerate(streams):
            for i, (_, need) in enumerate(stream):
                n = len(cache.touch(need))
                if p:  # the first prompt only fills the cache
                    parts[i >= 128][0] += n
                    parts[i >= 128][1] += 1
        a, b = (m / n for m, n in parts)
        print(f"{name:24} {a:26.1f} / {b:<9.1f} {1000 / (hot + a * MISS_MS):10.0f} / {1000 / (hot + b * MISS_MS):.0f}")
