---
title: "What the Base Decides: auditing RoPE across the distance it must cover"
date: 2026-12-20 00:00:00 +0300
categories: [Machine Learning, AI Engineering]
tags: [rope, rotary position embeddings, context length, position interpolation, yarn, numpy, long context, evaluation]
math: true
image:
  path: /assets/img/cover-rope-base-audit.webp
  alt: "A fan of rotating arrows slowing from pair to pair beside the wavelengths they complete in tokens"
---

## What the base decides

> **One number, sixty-four dials**
> Rotary position embeddings rotate each query and key by an angle that depends on distance. For pair $i$ of a 128-dimensional head the angle at position $p$ is $p \cdot \text{base}^{-2i/d}$, so `rope_theta` does not set one speed. It allocates a spectrum of them. This post measures what that spectrum does to attention across 131,072 tokens, re-scans the published lower bound on the base, and reads the value out of seven shipped model configurations.
{: .prompt-info }

Rotary Position Embedding arrived with the RoFormer paper, which described rotating the query and key vectors by a rotation matrix whose angle is a multiple of the token position, and argued that the formulation carries an explicit relative position dependency into the attention score while decaying inter-token dependency with distance. The mechanism is small enough to write on one line: pair the dimensions, rotate each pair by the position times its own frequency, and leave the rest of the transformer alone.

What makes the base worth auditing is that every frequency is derived from it. Pair $i$ of a head with dimension $d$ rotates at $\theta_i = \text{base}^{-2i/d}$, a geometric progression that runs from one radian per token for the first pair down to about $10^{-4}$ radians per token for the last one at base 10,000. Change the base and the whole progression shifts. Llama 2 used 10,000 over a 4,096-token window. Code Llama raised the base to 1,000,000 for its long-context fine-tuning stage at 16,384 tokens and reported stable behaviour out to 100,000 tokens. The Llama 3 herd paper raised it to 500,000 and cited Xiong et al. for effectiveness up to 32,768. The configurations read for this post range from 10,000 (DeepSeek-V3, with a YaRN factor of 40 on top) to 10,000,000 (Granite 3.1 8B).

Two questions follow. If the base is a necessary condition for a model to use the window it advertises, as Men et al. (2024) argue, how do the shipped models sit against that bound? And what does a reader see if the frequencies are handed straight to attention, with no trained weights in between? The second question is answerable in numpy in a few seconds, which makes it a useful teaching harness: it isolates one design choice and prints what that choice costs over distance.

## The property, and the spectrum it comes from

Block 1 is the whole mechanism, plus the test that defines it. The function `rope` implements the rotate-half convention used by Llama-style attention: element $j$ is paired with element $j + d/2$. The interleaved convention pairs neighbours instead, a different matrix over the same frequencies.

```python
import numpy as np

def inv_freq(d_head, base):
    """theta_i = base^(-2i/d) for the d/2 room pairs of a rotary head."""
    return base ** (-2.0 * np.arange(d_head // 2) / d_head)

def rope(x, pos, theta):
    """Rotate vector x to position pos. rotate-half convention: pair j with j+d/2."""
    ang = pos * theta
    c, s = np.cos(ang), np.sin(ang)
    h = x.shape[-1] // 2
    return np.concatenate([x[:h] * c - x[h:] * s, x[:h] * s + x[h:] * c])

rng = np.random.default_rng(7)
d, base = 128, 10_000
th = inv_freq(d, base)
q, k = rng.normal(size=d), rng.normal(size=d)

# the defining property: the score depends on the offset only, not on absolute position
offset = 37
dots = [float(rope(q, p, th) @ rope(k, p + offset, th)) for p in (0, 5, 100, 1900, 7000)]
print("offset", offset, "scores at five starting positions:")
print("  " + "  ".join(f"{v:+.6f}" for v in dots))
print(f"  spread across positions: {max(dots) - min(dots):.2e}")

# what the base decides: the wavelength of each pair, in tokens
wavelen = 2 * np.pi / th
print(f"\nd_head={d} base={base:,}")
print(f"  fastest pair (i=0)   wavelength {wavelen[0]:8.2f} tokens")
print(f"  slowest pair (i=63)  wavelength {wavelen[-1]:8.0f} tokens")
for ctx in (4_096, 32_768, 131_072):
    print(f"  pairs whose wavelength exceeds {ctx:>7,}: {int((wavelen > ctx).sum()):2d} of {len(wavelen)}")
```

```text
offset 37 scores at five starting positions:
  -13.032613  -13.032613  -13.032613  -13.032613  -13.032613
  spread across positions: 9.01e-13

d_head=128 base=10,000
  fastest pair (i=0)   wavelength     6.28 tokens
  slowest pair (i=63)  wavelength    54410 tokens
  pairs whose wavelength exceeds   4,096: 18 of 64
  pairs whose wavelength exceeds  32,768:  4 of 64
  pairs whose wavelength exceeds 131,072:  0 of 64
```

The defining property is the first result. The dot product of a rotated query and a rotated key at offset 37 is an identical -13.032613 at starting positions 0, 5, 100, 1,900 and 7,000, with a spread of 9.01e-13 that is float rounding. The absolute position has cancelled and only the offset survives. That is the relative-position dependency RoFormer claims, and it is the reason a model can be trained on positions 0 to 4,095 and still produce a defined score at position 100,000: the score is a function of difference, not of address.

The second result is the thing the base actually controls, and it is more interesting than the first. At base 10,000 with a 128-dimensional head the fastest pair has a wavelength of 6.28 tokens, one full rotation every six tokens, and the slowest pair has a wavelength of 54,410 tokens. Of the 64 pairs, 18 have wavelengths longer than the 4,096-token window they were designed for, 4 are slower than 32,768, and none is slower than 131,072. A pair that never completes a turn inside the window cannot encode fine positional structure there; it behaves close to a fixed bias. The slowest pair at base 10,000 turns about 2.4 times in a 131,072-token window. That is a very thin positional signal at that range, and it is exactly the regime in which the models doing this work raise the base.

## A signed margin over distance

The reason to trust the frequency arithmetic is that someone attached a threshold to it. Men et al. (2024) assume a query vector $q$, a "similar" key $k^* = q + \epsilon$ and a random key $k$, and show that the expected gap between their attention scores, normalised by $2\sigma^2$, is a sum of cosines:

$$\frac{1}{2\sigma^2}\left(\mathbb{E}_{q,k^*}[q^\top R_{m,\theta} k^*] - \mathbb{E}_{q,k}[q^\top R_{m,\theta} k]\right) = \sum_{i=0}^{d/2-1} \cos(m\theta_i) =: B_{m,\theta}$$

The quantity $B_{m,\theta}$ measures the ability to prefer a similar token to a random one at relative distance $m$. When it turns negative, random tokens score higher than similar ones, and the paper's diagnosis is that a small base produces a model whose empirical receptive field is shorter than its training length. They then derive a lower bound on the base for a given usable context length and tabulate it. Their Table 1 records the base and length pairs in the wild at the time: Llama 7B at 10,000 over 2,048, Llama 2 7B at 10,000 over 4,096, Llama 3 8B at 500,000 over 8,192, Mistral 7B v0.2 at 1,000,000 over 32,768, Baichuan2 7B at 10,000 over 4,096.

Their training evidence is the part worth carrying into a design review. A 2B model pretrained from scratch with base 100 over 4,096 tokens could retrieve information from only the most recent 500 tokens. Fine-tuning on 32k with base 10,000 improved the effective length but left it well short of 32,000; fine-tuning the same model with base 1,000,000 produced a longer effective context. A 7B model fine-tuned at 32k with base 10,000 landed at nearly the same effective length as the 2B model with the same base, which is the paper's argument that the base rather than the parameter count sets the ceiling. And a base of 200,000 gave the best perplexity while its accuracy on a long-context evaluation remained very low, a reminder that a decaying perplexity curve does not certify the far end of the window.

Block 2 implements the criterion and scans it, then checks the scan against the paper's Table 2.

```python
import numpy as np

D_HEAD = 128

def B(m, base, d=D_HEAD):
    """Men et al. (2024) B_{m,theta}: the margin between a similar key and a random one."""
    th = base ** (-2.0 * np.arange(d // 2) / d)
    return float(np.cos(m * th).sum())

def first_negative(base, d=D_HEAD, cap=400_000):
    th = base ** (-2.0 * np.arange(d // 2) / d)
    for start in range(1, cap, 20_000):
        m = np.arange(start, min(start + 20_000, cap))[:, None]
        neg = np.nonzero(np.cos(m * th[None, :]).sum(axis=1) < 0)[0]
        if neg.size:
            return start + int(neg[0])
    return None

print("base        first distance where B<0   (d_head=128)")
for base in (10_000, 100_000, 500_000, 1_000_000):
    print(f"{base:>10,}  {first_negative(base):>10,}")

print("\nmargin B at four distances")
print("distance   base 10,000   base 1,000,000")
for m in (2_048, 8_192, 32_768, 131_072):
    print(f"{m:>8,}   {B(m, 10_000):>11.3f}   {B(m, 1_000_000):>14.3f}")

print("\npaper Table 2 rows, re-scanned")
rows = {1_000: 4.3e3, 2_000: 1.6e4, 4_000: 2.7e4, 8_000: 8.4e4,
        16_000: 3.1e5,32_000: 6.4e5, 64_000: 2.1e6, 128_000: 7.8e6}
held = 0
for L, b in rows.items():
    m = first_negative(b, cap=1_500_000)
    ok = m is not None and m >= L
    held += ok
    print(f"L={L:>7,}  bound base {b:>9.1e}  our first B<0: {str(m):>9}  {'holds' if ok else 'short'}")
print(f"rows that hold to their stated length: {held} of {len(rows)}")
```

```text
base        first distance where B<0   (d_head=128)
    10,000       1,707
   100,000       7,757
   500,000      18,438
 1,000,000      27,115

margin B at four distances
distance   base 10,000   base 1,000,000
   2,048         7.634           20.761
   8,192         1.594           21.371
  32,768         3.614           15.474
 131,072        -0.373            0.134

paper Table 2 rows, re-scanned
L=  1,000  bound base   4.3e+03  our first B<0:      1077  holds
L=  2,000  bound base   1.6e+04  our first B<0:      2724  holds
L=  4,000  bound base   2.7e+04  our first B<0:      4079  holds
L=  8,000  bound base   8.4e+04  our first B<0:      8592  holds
L= 16,000  bound base   3.1e+05  our first B<0:     12223  short
L= 32,000  bound base   6.4e+05  our first B<0:     27685  short
L= 64,000  bound base   2.1e+06  our first B<0:     77306  holds
L=128,000  bound base   7.8e+06  our first B<0:    128915  holds
rows that hold to their stated length: 6 of 8
```

The first failure point moves out as the base rises, from 1,707 tokens at base 10,000 to 27,115 at base 1,000,000. The signed margin at 131,072 tokens is -0.373 for base 10,000 and 0.134 for base 1,000,000, one on each side of the line the criterion draws. Neither is comfortable: a margin of 0.134 against a random baseline is thin, and the paper says as much when it notes that the boundary is not strict because layers stack and the model can partly compensate.

The re-scan of the published table is a check on the reader's own understanding rather than a refutation. Six of the paper's eight rows hold to the length they claim when scanned with a 128-dimensional head: base 4,300 reaches 1,077, base 16,000 reaches 2,724, base 27,000 reaches 4,079, base 84,000 reaches 8,592, base 2.1 million reaches 77,306, and base 7.8 million reaches 128,915. The 16,000 and 32,000 rows come up short at 12,223 and 27,685. The numerical solution depends on the head dimension and on the precision of the root find, and the paper itself calls the boundary loose, so a two-row shortfall at one assumed $d$ is the honest result to record.

The scan also exposes a shape that the phrase "lower bound" hides. The margin is not monotone in distance. At base 10,000 it reads 7.634 at 2,048 tokens, drops to 1.594 at 8,192, rises to 3.614 at 32,768, and falls to -0.373 at 131,072. Because the sum is over cosines of incommensurate frequencies, the phases re-align at some distances. A model can therefore appear usable in a band beyond the first crossing, which is one reason a single-distance probe can mislead a team into thinking a base is adequate.

## A retrieval probe in numpy

The margin is an expectation over random vectors. Block 3 turns it into a retrieval test a reader can reproduce and change: a 128-dimensional query, a similar key equal to the query plus noise of 0.35 standard deviations, eight random distractor keys placed at random positions between 1 and the probed distance, and 400 trials per cell. The score is the rotary dot product. With eight distractors, a model that ranks at random gets the similar key first one time in nine, which is about 0.11.

```python
import numpy as np

def inv_freq(d, base):
    return base ** (-2.0 * np.arange(d // 2) / d)

def pi_scale(th, factor):
    """Position Interpolation: divide every frequency by the extension factor."""
    return th / factor

def llama3_band(d, base, factor, low_freq_factor=1.0, high_freq_factor=4.0, orig=8192):
    """Hugging Face's rope_type="llama3" band scaling, per frequency."""
    th = inv_freq(d, base)
    out = th.copy()
    for i, t in enumerate(th):
        w = 2 * np.pi / t
        if w > orig / low_freq_factor:
            out[i] = t / factor
        elif w < orig / high_freq_factor:
            pass
        else:
            smooth = (orig / w - low_freq_factor) / (high_freq_factor - low_freq_factor)
            out[i] = (1 - smooth) * t / factor + smooth * t
    return out

def rope(x, pos, th):
    ang = pos * th
    c, s = np.cos(ang), np.sin(ang)
    h = x.shape[-1] // 2
    return np.concatenate([x[:h] * c - x[h:] * s, x[:h] * s + x[h:] * c])

def accuracy(th, m, d=128, distractors=8, trials=400, seed=11, eps=0.35):
    """Share of trials where the similar key outranks all random keys at distance m."""
    rng = np.random.default_rng(seed)
    wins = 0
    for _ in range(trials):
        q = rng.normal(size=d)
        k_sim = q + eps * rng.normal(size=d)
        qr = rope(q, 0, th)
        s_sim = qr @ rope(k_sim, m, th)
        s_best = max(qr @ rope(rng.normal(size=d), int(p), th)
                     for p in rng.integers(1, m + 1, size=distractors))
        wins += s_sim > s_best
    return wins / trials

D = 128
DIST = (64, 512, 2_048, 8_192, 32_768)
CONFIGS = {
    "base 10k, 8k train": inv_freq(D, 10_000),
    "base 10k + PI x16": pi_scale(inv_freq(D, 10_000), 16),
    "base 100k": inv_freq(D, 100_000),
    "base 500k": inv_freq(D, 500_000),
    "base 500k + llama3 band x8": llama3_band(D, 500_000, 8.0),
    "base 1M": inv_freq(D, 1_000_000),
}
print("config                       seed   " + "  ".join(f"{m:>6,}" for m in DIST))
for name, th in CONFIGS.items():
    for seed in (11, 3):
        row = [accuracy(th, m, seed=seed) for m in DIST]
        print(f"{name:28s} {seed:>4}   " + "  ".join(f"{v:6.2f}" for v in row))
```

```text
config                       seed       64     512   2,048   8,192  32,768
base 10k, 8k train             11     1.00    0.80    0.50    0.17    0.24
base 10k, 8k train              3     1.00    0.83    0.51    0.13    0.26
base 10k + PI x16              11     1.00    1.00    0.96    0.80    0.49
base 10k + PI x16               3     1.00    1.00    0.97    0.84    0.49
base 100k                      11     1.00    0.96    0.83    0.93    0.13
base 100k                       3     1.00    0.97    0.85    0.92    0.12
base 500k                      11     1.00    1.00    0.95    0.91    0.79
base 500k                       3     1.00    1.00    0.98    0.92    0.80
base 500k + llama3 band x8     11     1.00    1.00    1.00    1.00    0.96
base 500k + llama3 band x8      3     1.00    1.00    1.00    1.00    0.97
base 1M                        11     1.00    1.00    0.95    0.96    0.86
base 1M                         3     1.00    1.00    0.96    0.98    0.87
```

Configurations are compared at the same five distances, and two seeds are printed for each so the reader can see the sampling noise rather than trust a single number.

At base 10,000 with an 8k training window, accuracy goes 1.00 at 64 tokens, 0.80 at 512, 0.50 at 2,048 and 0.17 at 8,192. The probe is at 0.24 by 32,768, above 0.17, which is the non-monotonicity of the margin showing up in a retrieval count: past the aliasing region some trials score correctly again. A rounded summary would say the model is useless beyond 2,048 tokens, and the table says something more specific: it is close to chance beyond 2,048 and does not stay there.

Position Interpolation does what its paper says. Chen et al. linearly down-scale position indices to fit the original window and report LLaMA extended to 32,768 tokens with fewer than 1,000 fine-tuning steps, with an interpolated upper bound roughly 600 times smaller than the extrapolated one. Dividing every frequency by 16 in this harness holds accuracy at 1.00 through 512, 0.96 at 2,048, 0.80 at 8,192 and 0.49 at 32,768. It degrades smoothly and it never reaches the far end, which is what linear compression of the whole spectrum should do.

Raising the base alone is a blunter instrument. Base 100,000 reads 0.83 at 2,048, 0.93 at 8,192 and 0.13 at 32,768, a sag in the middle followed by a collapse, because a scalar base shifts every pair and leaves the arithmetic progression's internal ratios intact. Base 500,000 does better, at 0.91 for 8,192 and 0.79 for 32,768, and base 1,000,000 reaches 0.96 and 0.86. The band scaling used by Llama 3, which leaves the fastest pairs untouched, divides only the slowest pairs, and blends in between, holds 1.00 through 8,192 and 0.96 at 32,768 on the same base of 500,000 that scored 0.79 with a scalar setting. Selecting which pairs to stretch beats stretching all of them.

Two seeds differ by at most 0.04 in every cell, so the ordering of the configurations is not a sampling artefact. What the probe does not model is the rest of the network: training, the MLP blocks, multiple heads with different heads' learned queries, and a softmax over real text. A model trained on long sequences can adapt part of the way, which is why the paper's bound is described as a boundary rather than a wall. The probe isolates the frequency allocation and says what that allocation alone permits.

## What shipped configs do

Block 4 reads seven configurations from the `config.json` stored in each public repository on 26 December 2026, computes how many of a 128-dimensional head's 64 pairs have wavelengths longer than the advertised window, and looks the window up in the paper's lower-bound table, using the largest tabulated length at or below the window (so Qwen3's 40,960 is checked against the 32,768 row).

```python
import numpy as np

# rope_theta, max_position_embeddings and rope_scaling read from each repo's
# config.json on 26 December 2026 (NousResearch mirror for Llama 3.1; the
# meta-llama and google/gemma-2 repos are gated and were not read)
MODELS = [
    ("Llama-3.1-8B-Instruct", 500_000,    131_072, 128, "llama3 x8"),
    ("Qwen2.5-7B-Instruct",   1_000_000,   32_768, 128, None),
    ("Qwen3-8B",              1_000_000,   40_960, 128, None),
    ("granite-3.1-8b-instruct",10_000_000, 131_072, 128, None),
    ("OLMo-2-1124-7B",        500_000,      4_096, 128, None),
    ("Mistral-7B-v0.3",       1_000_000,   32_768, 128, None),
    ("DeepSeek-V3",           10_000,     163_840,  64, "yarn x40"),
]

# Men et al. (2024) Table 2: smallest base that holds B_m >= 0 up to a length
LOWER_BOUND = {1_024: 4.3e3, 2_048: 1.6e4, 4_096: 2.7e4, 8_192: 8.4e4,
               16_384: 3.1e5, 32_768: 6.4e5, 65_536: 2.1e6, 131_072: 7.8e6}

print(f"{'model':24s} {'base':>11s} {'window':>8s} {'d':>4s} "
      f"{'pairs >window':>14s} {'bound':>9s}  scaling / verdict")
for name, base, ctx, d, scaling in MODELS:
    th = base ** (-2.0 * np.arange(d // 2) / d)
    wavelen = 2 * np.pi / th
    slow = int((wavelen > ctx).sum())
    bound = LOWER_BOUND[max(k for k in LOWER_BOUND if k <= ctx)]
    if base >= bound:
        verdict = "base >= bound"
    elif scaling:
        verdict = f"below bound, rescaled ({scaling})"
    else:
        verdict = "BELOW BOUND, no scaling"
    print(f"{name:24s} {base:11,} {ctx:8,} {d:4d} {slow:>10d} /64 {bound:9.1e}  {verdict}")
```

```text
model                           base   window    d  pairs >window     bound  scaling / verdict
Llama-3.1-8B-Instruct        500,000  131,072  128         15 /64   7.8e+06  below bound, rescaled (llama3 x8)
Qwen2.5-7B-Instruct        1,000,000   32,768  128         24 /64   6.4e+05  base >= bound
Qwen3-8B                   1,000,000   40,960  128         23 /64   6.4e+05  base >= bound
granite-3.1-8b-instruct   10,000,000  131,072  128         24 /64   7.8e+06  base >= bound
OLMo-2-1124-7B               500,000    4,096  128         32 /64   2.7e+04  base >= bound
Mistral-7B-v0.3            1,000,000   32,768  128         24 /64   6.4e+05  base >= bound
DeepSeek-V3                   10,000  163,840   64          0 /64   7.8e+06  below bound, rescaled (yarn x40)
```

Llama 3.1 8B advertises 131,072 tokens with a base of 500,000, which is below the 7.8 million bound at that length, and the configuration says why the model can still work: `rope_type` is `llama3` with a factor of 8 over an original 8,192-token window, the band scaling that scored 0.96 at 32,768 in the probe. DeepSeek-V3 sits even further below the bound on its base alone, at 10,000, and carries a YaRN scaling with factor 40 over a 4,096-token training window: the model rotates a 64-dimensional slice of its 128-dimensional attention vector, so its 32 pairs have no pair slower than the advertised window until the scaling stretches them. Both are cases of a model that reaches past its base with a frequency transformation rather than a larger number.

The unscaled models that clear the bound do it by choosing a base large enough for the window. Qwen2.5 7B and Mistral 7B v0.3 both run 1,000,000 over 32,768 against a bound of 640,000; Qwen3 8B runs 1,000,000 over 40,960; Granite 3.1 8B runs 10,000,000 over 131,072 against 7.8 million. OLMo-2 7B is the interesting case: 500,000 over a 4,096-token window, nearly 19 times the bound, with 32 of 64 pairs slower than the window they operate in. Nothing in the criterion says that is harmful, and the model's own evaluation is the place to settle it. What the arithmetic says is that half its spectrum is nearly stationary within its window, which is a design choice rather than a defect, and one worth noticing before copying the number into another recipe.

## How to read your own config

1. Read the three fields before the model: `rope_theta`, `max_position_embeddings`, and the `rope_scaling` block. The base alone does not describe the model, as Llama 3.1 and DeepSeek-V3 both show. Note that some repositories (the `meta-llama` and `google/gemma-2` ones at the time of writing) refuse anonymous fetches, so a mirror may be the only way to read the file.
2. Count the pairs that never complete a turn. Compute $2\pi / \theta_i$ for each pair and compare with the window. A large number of pairs slower than the window is not an error, but it tells you how much of the spectrum is nearly static.
3. Look the window up in the lower-bound table before deciding the base is adequate. A base below the bound with no scaling is the configuration the 2B training result warns about.
4. Prefer an allocation change to a scalar bump when you extend a model. Band scaling and YaRN act per frequency; a base change acts on all of them. The probe here separates them by 0.17 on the same base.
5. Budget the fine-tuning, not just the arithmetic. Position Interpolation got LLaMA to 32,768 with under 1,000 steps; YaRN's abstract claims 10 times fewer tokens and 2.5 times fewer training steps than previous methods. If you implement YaRN's frequency ramp, implement its logit temperature too: the paper fits $\sqrt{1/t} = 0.1 \ln s + 1$ for scale $s$, and skipping it means the implementation is not the method.
6. Probe at the distances you actually serve. Seed the harness, run two seeds, and read the far column rather than a summary. Perplexity on a long-context set hid a low long-context accuracy in the paper's own experiments.

> **The one-line version**
> The base sets a spectrum, not a speed. Raise it and you buy reach with a sag you did not ask for; select the pairs and you buy the reach on purpose. Either way, measure the far end.
{: .prompt-tip }

## Key takeaways

| Check | What the harness measures | What to do |
| --- | --- | --- |
| Relative property | scores identical to 9.01e-13 across starting positions at a fixed offset | treat the score as a function of offset only |
| Spectrum census, base 10,000 | 18 of 64 pairs slower than 4,096 tokens; 4 slower than 32,768 | know how much of the spectrum is nearly static |
| Signed margin, 128-dim head | B at 131,072 is -0.373 for base 10k and 0.134 for 1M | compare the base with the lower-bound row before trusting the window |
| Retrieval probe, 8k window | base 10k falls from 1.00 at 64 tokens to 0.17 at 8,192 | do not assume accuracy degrades in one direction |
| Extension methods at 32,768 | scalar 500k 0.79, band scaling on 500k 0.96, PI x16 0.49 | select the pairs to stretch rather than raising one number |
| Shipped configs | five of seven clear the bound unscaled; Llama 3.1 and DeepSeek-V3 rescale | read `rope_scaling` with the base |

## References

- Su, Lu, Pan, Murtadha, Wen, Liu, *RoFormer: Enhanced Transformer with Rotary Position Embedding*, 2021 — https://arxiv.org/abs/2104.09864
- Men, Xu, Wang, Zhang, Lin, Han, Chen, *Base of RoPE Bounds Context Length*, 2024 — https://arxiv.org/abs/2405.14591
- Chen, Wong, Chen, Tian, *Extending Context Window of Large Language Models via Positional Interpolation*, 2023 — https://arxiv.org/abs/2306.15595
- Peng, Quesnelle, Fan, Shippole, *YaRN: Efficient Context Window Extension of Large Language Models*, 2023 — https://arxiv.org/abs/2309.00071
- Rozière et al., *Code Llama: Open Foundation Models for Code*, 2023 — https://arxiv.org/abs/2308.12950
- Grattafiori et al., *The Llama 3 Herd of Models*, 2024 — https://arxiv.org/abs/2407.21783
- Llama 3.1 8B configuration (NousResearch mirror) — https://huggingface.co/NousResearch/Meta-Llama-3.1-8B-Instruct/blob/main/config.json
- Qwen2.5 7B configuration — https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/config.json
- Qwen3 8B configuration — https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json
- Granite 3.1 8B configuration — https://huggingface.co/ibm-granite/granite-3.1-8b-instruct/blob/main/config.json
- OLMo-2 7B configuration — https://huggingface.co/allenai/OLMo-2-1124-7B/blob/main/config.json
- Mistral 7B v0.3 configuration — https://huggingface.co/mistralai/Mistral-7B-v0.3/blob/main/config.json
- DeepSeek-V3 configuration — https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json

## Related posts

- [Half the Cache, Twice the Context](/posts/kv-cache-quantization-long-context/)
- [Who Survives the Squeeze](/posts/kv-cache-eviction-policy-audit/)
- [The Tokenizer Was the Point](/posts/morena-open-african-language-model-tokenizer/)
- [Prompt Order Is a Cost Control](/posts/prompt-prefix-cache-order-cost/)
- [Who Pays for the Draft](/posts/speculative-decoding-draft-cost/)
