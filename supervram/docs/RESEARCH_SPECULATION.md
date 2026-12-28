# Speculation on top of the expert cache

Question: Qwen3-30B-A3B Q8_0 (30 GiB) on a 24 GB RTX 3090 with a 32k context. What limits decode speed now, and what beats it?

**Result: drafting on the zero-copy cache made edits slower on the RTX 3090, so the projection in section 3 was wrong.**
Section 0 has the measurements. The trace results are reproducible with `scripts/research_speculation.py` and
`scripts/research_admission.py`.

## 0. Measured on the RTX 3090 (PCIe 3.0 slot), 2026-12-28

`chat/tune.py`, one run per setting, zero-copy with a 14 GiB cache, 192 promotions per step, experts pinned
(`--load-mode none`):

| Mode | edit tok/s | edit with drafts of 7 | new text tok/s |
|---|---:|---:|---:|
| Tiered (exact) | **38.1** | 27.3 | 32.8 |
| Turbo (bias 0.01) | **61.8** | 42.0 | 20.4 |

- Patch 0011 works (it runs, and drafting was not rejected) but does not pay off. 93% of drafted tokens were accepted, so
  a drafted step took up to about 0.25 s where section 3 assumed about 0.06 s.
- Part of the gap: section 3 charged one PCIe transfer per distinct missing expert. In fact every token that uses it reads it
  again, and it is then copied to VRAM as well. On the traces that is 218 transfers per 8-token step instead of 93, or about
  0.12 s. The rest is unexplained.
- The undrafted 38.1 tok/s agrees with the 40.2 tok/s `svram-verify` benchmark. The "52" in section 3 came from short prompts.
- **Turbo writes new text slower from RAM (20.4) than from the SSD (40.5).** Likely cause: the zero-copy tier admits an expert
  only if its decayed use count beats the one it replaces, and `SVRAM_SCORE_DECAY=0.99` remembers about 100 steps. The SSD
  tier always admits. Replaying a change of topic, 0.99 misses 26 experts per token for the first 128 tokens, 0.97 or lower
  about 18. The effect with the bias on cannot be replayed from the traces and still has to be measured.

## 1. The time goes to two things

`ms per token = 13.3 + 0.473 x missed experts`, fitted to nothing: 13.3 ms is the measured all-experts-in-VRAM run and
0.473 ms is one 5.0 MB expert at the measured 10.6 GB/s.

| Run | misses/token | model | measured |
|---|---:|---:|---:|
| exact | 21.1 | 23.3 ms | 23.6 ms |
| bias 0.01 | 6.1 | 16.2 ms | 15.8 ms |
| bias 0.02 | 3.1 | 14.7 ms | 14.2 ms |

Better caching can only remove the second term, so it stops at 75 tok/s. Going past that means more than one token per pass.

## 2. Drafts and the cache help each other on repeated text

On the recorded routing traces, new text misses 19.5 experts per token. Where the last 5-8 tokens already occurred, it is
4.7, because 84% of the experts are the same ones as last time. Text that can be drafted by lookup mostly has its experts in VRAM.

Dead end: loading the experts used last time before they are needed. It finds at most 44% of the misses and mostly loads wrong ones.

## 3. Projection (exact output, tokens/s), refuted by section 0

Compute per drafted token is not measured, so three values are shown.

| Text | no draft | draft 7 at 0.5 / 1.5 / 3 ms |
|---|---:|---:|
| new | 51 | 51 / 50 / 49 |
| repeated word for word | 52 | 120 / 107 / 92 |

The traces come from short prompts, so their miss rate is lower than in the 32k run (13.7 against 21.1). Lookup drafting does
nothing for new text.

## 4. What blocked it, and patch 0011

The zero-copy tier took one token per call; 2-31 tokens went to the CPU, and `--spec-default` drafts 48-64, which copies
whole layers over PCIe. Patch 0011 accepts up to 8 tokens (one plus a draft of 7) and keeps the routing bias on for them.

Batched and single-token kernels round differently, as in any llama.cpp speculation, so logits are not bit-identical to
undrafted runs. `chat/tune.py` rejects drafting if the start of a greedy answer changes.

## 5. Next experiments, in order

1. Tune Tiered and Turbo with `SVRAM_SCORE_DECAY` at 0.97 and 0.9 (environment variable, no rebuild).
2. Copy missing experts to VRAM once before an 8-token pass, as the SSD tier does, instead of reading them in place per token.
   Only worth building if a profile of a drafted step shows that the time is PCIe reads.
3. The early PCIe prefetch looks 8 loop steps ahead, but a 2048-wide Q8_0 row has only 8 steps, so by arithmetic it never
   fires on this model. Try `-DCMAKE_CUDA_FLAGS=-DMMVQ_ZC_PF_DIST=2`. The gap to the 11.8-12.1 GB/s copy rate is about 12%.
4. A trained draft head (EAGLE-3 or similar; the pinned llama.cpp has the option) is the way to speed up new text.

## 6. Prior work

Speculation combined with expert offloading is published: [SP-MoE](https://arxiv.org/abs/2510.10302),
[MoE-SpeQ](https://arxiv.org/abs/2511.14102), [SpecMoEOff](https://arxiv.org/abs/2508.21706) and
[CCAMoE](https://arxiv.org/abs/2611.28550) (1.78-2.33x on an RTX 4090). These use draft models. The searches did not turn up
one that pairs lookup drafting with an expert cache, but they were not exhaustive.
