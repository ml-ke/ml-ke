---
title: "One Percent of the Mix, Eight Passes of the Corpus"
date: 2026-12-05 00:00:00 +0300
categories: [Machine Learning, ML Ops]
tags: [data-mixture, pretraining, data-curation, multilingual, training-data]
math: true
image:
  path: /assets/img/cover-one-percent-mix-eight-passes.webp
  alt: "A five-part mixture bar feeding a corpus stack that cycles eight times for the smallest source"
---

> **The number to check first**
> A mixture weight tells you what share of the compute a source gets. It says nothing about how many times that source is read. For that you need the corpus size, and the corpus size is usually missing from the run card.
{: .prompt-info }

Two pretraining runs can log the same mixture, the same 40 billion token budget and the same loss curve, while one skims four percent of a large corpus and the other re-reads a small one eight times. Nothing in the config file shows the difference. It lives in a division almost nobody writes down, and it decides whether the multilingual slice of the mixture is a sample or a loop.

This post does that arithmetic on a five-source fixture, then runs the numbers through a scaled sampler to check the parts that are easy to get wrong: how much of each source is actually visited, and whether repeated draws land in the same training batch.

## A weight is a share of compute

Take a token budget $T$, a source with $C_i$ tokens and a mixture weight $p_i$. The tokens drawn from that source are $p_i T$, so the number of passes over it is

$$ e_i = \frac{p_i \, T}{C_i} $$

That is the whole calculation. Everything that follows is a consequence of it.

The fixture below is deliberately small: five sources, a 40 billion token budget, weights set by hand the way a team would set them while tuning a multilingual mixture. The sizes are invented, but the arithmetic is the arithmetic you would run on real counts.

| Source | Corpus | Weight | Tokens drawn | Epochs | Reading |
|---|---|---|---|---|---|
| English web | 800B | 0.70 | 28.0B | 0.04 | a four percent sample |
| Code | 200B | 0.15 | 6.0B | 0.03 | three percent of the source |
| Maths | 40B | 0.10 | 4.0B | 0.10 | one pass in ten |
| Swahili | 0.6B | 0.04 | 1.6B | 2.67 | nearly three passes |
| Wolof | 0.05B | 0.01 | 0.4B | 8.00 | eight passes |

The Wolof line is the one to sit with. One percent of the mixture, a number small enough to look like a rounding decision, is an instruction to read a fifty-million-token corpus eight times. The English line, at seventy percent, is an instruction to ignore 96 percent of the available text.

Those two statements describe the same run.

## The weight is not portable, the corpus size is the variable

Here is the part that bites when a mixture is copied between projects. A one percent weight means different things at different corpus sizes:

| Corpus size | Epochs at a 1% weight |
|---|---|
| 0.05B tokens | 8.00 |
| 0.5B tokens | 0.80 |
| 5B tokens | 0.08 |
| 50B tokens | 0.01 |

The weight is identical in all four rows. The instruction ranges over a factor of eight hundred, and the number that moved was never a knob. When a mixture is transplanted from a run with a large corpus to a run with a small one, the small sources silently inherit a repetition budget that nobody chose.

## Flattening the mixture with a temperature exponent

Most teams do not set weights one by one. They take corpus proportions and flatten them with an exponent $\alpha$, so that $p_i \propto C_i^{\alpha}$. At $\alpha = 1$ the weights reproduce the data's own proportions, which means small sources are almost absent. At $\alpha = 0$ every source is weighted equally, which means a tiny corpus is looped until it is memorised. Everything useful sits in between.

| $\alpha$ | English epochs | Swahili epochs | Wolof epochs | Wolof weight |
|---|---|---|---|---|
| 1.0 | 0.04 | 0.04 | 0.04 | 0.000 |
| 0.7 | 0.03 | 0.29 | 0.60 | 0.001 |
| 0.5 | 0.03 | 1.04 | 3.60 | 0.004 |
| 0.3 | 0.02 | 3.44 | 19.60 | 0.024 |

At $\alpha = 0.5$ the Wolof source moves from 0.04 epochs to 3.60 while holding a 0.4 percent weight. That lands it just under the four-pass line discussed below. At $\alpha = 0.3$ it reaches 19.60 epochs, which is a different kind of run altogether: the model sees each of fifty thousand tokens roughly twenty times, and the mixture is no longer really a mixture.

Learned weights arrive at the same place by another route. [DoReMi](https://arxiv.org/abs/2305.10429) trains a 280M-parameter proxy model with group distributionally robust optimization to produce domain weights, then trains an 8B model on data resampled with those weights; the paper reports a 6.5 point average few-shot accuracy gain over The Pile's default weights and reaches baseline accuracy in 2.6 times fewer steps. Useful, and still subject to the division above. A learned weight is a weight, and it needs the same epoch audit before it ships.

## Run it on your own counts

The first script is the calculator. It prints the epoch table, sweeps the temperature exponent and shows what a fixed weight does across corpus sizes. Every figure quoted above comes from its output.

{% raw %}
```python
T = 40e9  # token budget
# name: (corpus tokens, hand-set mixture weight)
mix = {
    "English web": (800e9, 0.70),
    "Code": (200e9, 0.15),
    "Maths": (40e9, 0.10),
    "Swahili": (0.6e9, 0.04),
    "Wolof": (0.05e9, 0.01),
}

print(f"budget {T/1e9:.0f}B tokens, hand-set weights")
print("  source        weight   tokens seen   corpus size   epochs")
for name, (c, p) in mix.items():
    seen = p * T
    print(f"  {name:12s}  {p:6.2f}   {seen/1e9:9.1f}B   {c/1e9:9.2f}B   {seen/c:6.2f}")

# weights proportional to corpus size, flattened by a temperature exponent
print("  temperature exponent alpha, weight_i proportional to size_i ** alpha")
print("  alpha   English epochs   Swahili epochs   Wolof epochs   Wolof weight")
for alpha in (1.0, 0.7, 0.5, 0.3):
    raw = {n: c ** alpha for n, (c, _) in mix.items()}
    z = sum(raw.values())
    w = {n: raw[n] / z for n in raw}
    ep = {n: w[n] * T / mix[n][0] for n in raw}
    print(f"  {alpha:5.1f}   {ep['English web']:12.2f}   {ep['Swahili']:13.2f}   "
          f"{ep['Wolof']:11.2f}   {w['Wolof']:7.3f}")

# what a share means without knowing the corpus size
print("  the same 1 percent weight, at different corpus sizes")
for size_b in (0.05, 0.5, 5.0, 50.0):
    print(f"    corpus {size_b:5.2f}B tokens -> {0.01 * T / (size_b * 1e9):6.2f} epochs")

# billed tokens against distinct tokens actually covered
print("  billed tokens vs distinct tokens covered (1 - exp(-epochs))")
for epochs in (1, 4, 8, 24):
    billed = epochs * 1.0
    distinct = 1 - __import__("math").exp(-epochs)
    print(f"    {epochs:3d} epochs: {billed:5.1f}x corpus billed, {distinct:5.2f}x corpus covered")
```
{% endraw %}

```text
budget 40B tokens, hand-set weights
  source        weight   tokens seen   corpus size   epochs
  English web     0.70        28.0B      800.00B     0.04
  Code            0.15         6.0B      200.00B     0.03
  Maths           0.10         4.0B       40.00B     0.10
  Swahili         0.04         1.6B        0.60B     2.67
  Wolof           0.01         0.4B        0.05B     8.00
  temperature exponent alpha, weight_i proportional to size_i ** alpha
  alpha   English epochs   Swahili epochs   Wolof epochs   Wolof weight
    1.0           0.04            0.04          0.04     0.000
    0.7           0.03            0.29          0.60     0.001
    0.5           0.03            1.04          3.60     0.004
    0.3           0.02            3.44         19.60     0.024
  the same 1 percent weight, at different corpus sizes
    corpus  0.05B tokens ->   8.00 epochs
    corpus  0.50B tokens ->   0.80 epochs
    corpus  5.00B tokens ->   0.08 epochs
    corpus 50.00B tokens ->   0.01 epochs
  billed tokens vs distinct tokens covered (1 - exp(-epochs))
      1 epochs:   1.0x corpus billed,  0.63x corpus covered
      4 epochs:   4.0x corpus billed,  0.98x corpus covered
      8 epochs:   8.0x corpus billed,  1.00x corpus covered
     24 epochs:  24.0x corpus billed,  1.00x corpus covered
```

The arithmetic is cheap. What people get wrong is the interpretation, so the next question is what the run actually touches.

## What a small weight leaves unread

A weight of 0.04 over an 800B source draws 28B tokens, which is a four percent sample of the source with replacement. Repeated draws leave about $1 - e^{-e_i}$ of the corpus covered, so at 0.035 epochs, which the calculator rounds to 0.04, roughly 96 percent of the English source is never seen at all. That is not a defect, and it is not a secret. It is just invisible when the run card reports the budget instead of the coverage.

The second script makes that concrete on a scaled fixture: equal-size documents of 100,000 tokens, so document counts follow from the token counts in the table above. It draws 400,000 documents by the mixture weights, records how many distinct documents each source contributes, and compares the never-seen fraction against the Poisson expectation. It then repeats the same source sequence under epoch-wise permutation and asks a different question: how often does a batch contain a document that is already in it?

{% raw %}
```python
import math, random

# a scaled fixture: equal-size documents (100,000 tokens each), so doc counts = tokens / 1e5
SOURCES = [
    ("English web", 8_000_000, 0.70),
    ("Code", 2_000_000, 0.15),
    ("Maths", 400_000, 0.10),
    ("Swahili", 6_000, 0.04),
    ("Wolof", 500, 0.01),
]
DRAWS = 400_000
BATCH = 64

names = [s[0] for s in SOURCES]
sizes = [s[1] for s in SOURCES]
weights = [s[2] for s in SOURCES]
cum, acc = [], 0.0
for w in weights:
    acc += w
    cum.append(acc)


def draw_sources(seed):
    rng = random.Random(seed)
    out = []
    for _ in range(DRAWS):
        r = rng.random()
        for i, c in enumerate(cum):
            if r <= c:
                out.append(i)
                break
    return out


rng = random.Random(5)
source_seq = draw_sources(20261205)
docs_iid = [(i, rng.randrange(sizes[i])) for i in source_seq]

counts = [0] * len(SOURCES)
seen = [set() for _ in SOURCES]
for i, doc in docs_iid:
    counts[i] += 1
    seen[i].add(doc)

print(f"{DRAWS} i.i.d. document draws from {len(SOURCES)} sources")
print("  source        target  realized   epochs   distinct   never seen   exp(-e)")
for i, name in enumerate(names):
    epochs = counts[i] / sizes[i]
    print(f"  {name:12s}  {weights[i]:6.2f}  {counts[i]/DRAWS:8.4f}  {epochs:7.3f}"
          f"   {len(seen[i]):9d}   {1 - len(seen[i])/sizes[i]:8.3f}   {math.exp(-epochs):8.3f}")


def batch_duplicates(docs):
    pairs = batches = 0
    for b in range(0, len(docs), BATCH):
        chunk = docs[b:b + BATCH]
        d = len(chunk) - len(set(chunk))
        pairs += d
        batches += d > 0
    return batches, pairs


# epoch-wise permutation over the same source sequence
rng = random.Random(11)
order = {i: list(range(sizes[i])) for i in range(len(SOURCES))}
cursor = {i: 0 for i in order}
for i in order:
    rng.shuffle(order[i])
docs_epoch = []
for i in source_seq:
    if cursor[i] >= len(order[i]):
        rng.shuffle(order[i])
        cursor[i] = 0
    docs_epoch.append((i, order[i][cursor[i]]))
    cursor[i] += 1

print(f"  batches of {BATCH} that repeat a document already in the same batch")
for label, docs in (("i.i.d.", docs_iid), ("epoch permutation", docs_epoch)):
    batches, pairs = batch_duplicates(docs)
    print(f"    {label:18s} {batches:5d} of {DRAWS // BATCH} batches, {pairs:5d} repeated draws")
```
{% endraw %}

```text
400000 i.i.d. document draws from 5 sources
  source        target  realized   epochs   distinct   never seen   exp(-e)
  English web     0.70    0.7004    0.035      275164      0.966      0.966
  Code            0.15    0.1500    0.030       59122      0.970      0.970
  Maths           0.10    0.1001    0.100       38077      0.905      0.905
  Swahili         0.04    0.0393    2.622        5552      0.075      0.073
  Wolof           0.01    0.0102    8.128         499      0.002      0.000
  batches of 64 that repeat a document already in the same batch
    i.i.d.                11 of 6250 batches,    11 repeated draws
    epoch permutation      0 of 6250 batches,     0 repeated draws
```

Three things fall out of that output.

The realized shares track the targets closely, which is the boring good news: a weighted sampler does what it says. The interesting columns are the last three. At 0.035 epochs the English source contributes 275,164 distinct documents out of 8 million, and 96.6 percent of the source is never drawn. The intuition that "we trained on the whole web" survives because the web is huge and the sample is small, and it is true only at the level of aggregate tokens.

Second, the never-seen column matches the Poisson expectation almost to the decimal, including for Wolof at 8.128 epochs where only 0.2 percent of documents go unread. The model has effectively memorised the window, and the run card says "one percent of the mixture".

Third, and this one surprised me: at these weights, i.i.d. sampling produced almost no within-batch duplication. Eleven batches out of 6,250 carried a repeated document, and epoch permutation produced none. The cost of eight passes over a small corpus is serial repetition across the run, not duplicated pairs inside a gradient step. If your worry was that a sampler wastes batches on identical documents, at this mixture it does not. The worry worth having is the one the epoch column states plainly.

There is a second batch-level consequence that the epoch table does not show. A one percent source contributes 0.64 documents to a batch of 64 on average, which means roughly half of all gradient steps contain no document from that source at all. A mixture proportion is an average over the run, not a guarantee about any single step. If the small source is the part of the model you care about, the per-step gradient is mostly not about it, and the fix is either a larger weight, a smaller batch for that stage, or accepting that the language is learned in occasional bursts.

## The tokenizer sits inside the denominator

Epochs are counted in tokens, which makes them depend on a component that is usually chosen months earlier. A language whose text the tokenizer splits more finely produces more tokens for the same words, so a fixed token weight buys fewer words and, at the same corpus size in tokens, a different epoch count than a better-covered language. Two sources can report 2.6 epochs and mean different amounts of text seen. When a mixture is described as "equal epochs per language", ask whether epochs were computed on tokens from the same tokenizer that the training run used, or on token counts carried over from an older vocabulary. The [post on MORENA](/posts/morena-open-african-language-model-tokenizer/) walks through what a tokenizer change does to per-language token counts.

## Where four passes comes from

The epoch count is not just bookkeeping. [Muennighoff et al.](https://arxiv.org/abs/2305.16264) trained across 400 runs up to 900 billion tokens and 9 billion parameters and found that, at a fixed compute budget, training with up to four epochs of repeated data gives negligible loss change compared with unique data. With more repetition the value of the extra compute decays toward zero. Four is not a law of nature, and the paper's own scaling rule accounts for the decay rather than banning repetition. It marks the point where another pass stops adding new text and starts spending compute on tokens the model has already seen.

The coverage arithmetic in the first output shows why the marginal pass pays less:

| Epochs | Corpus billed | Corpus covered |
|---|---|---|
| 1 | 1.0x | 0.63x |
| 4 | 4.0x | 0.98x |
| 8 | 8.0x | 1.00x |
| 24 | 24.0x | 1.00x |

At four epochs you have covered 98 percent of the source and paid four times. At eight you have covered a hundred percent and paid eight times, which means four of those passes bought almost nothing new. Below one epoch, the same table runs in the other direction: the first pass over a large source covers only 63 percent of it, so "one epoch" is not the same as "saw everything".

This is why the published pipelines treat repetition as a policy decision rather than a side effect. [FineWeb2](https://arxiv.org/abs/2506.20920) deduplicates globally per language, stores each kept document's MinHash cluster size in metadata, and describes upsampling by cluster size. The scheme it reviews, from Tang et al., repeats documents according to how many copies they had:

| Duplicate cluster size | Repeats |
|---|---|
| 2 to 5 | 3 |
| 5 to 100 | 5 |
| 101 to 1,000 | 8 |
| over 1,000 | 10 |

The paper argues against adopting it unchanged, on two grounds that matter here. The duplicated documents in that scheme are generally the lower-quality ones, so repeating them most is backwards, and the weights do not transfer across languages because smaller datasets have a shifted cluster-size distribution. That is the same arithmetic problem in a different costume: a repeat count attached to a cluster is another way of writing $e_i$, and it stacks with the mixture. A document in a ten-repeat bucket inside a source drawn at 2.6 epochs is read twenty-six times over the run.

Deduplication moves $C_i$ in the other direction, and that is where the two topics meet. [FineWeb](https://arxiv.org/abs/2406.17557) reports that global MinHash deduplication across 96 snapshots removed as much as 90 percent of base-filtered data from the oldest crawls and left 4 trillion tokens from 15 trillion, and that the resulting model barely improved over one trained on non-deduplicated data. Deduping a source by 30 percent raises its epochs by the same 30 percent at a fixed weight: the Swahili line above would go from 2.62 passes to 3.74 without the mixture changing at all.

## Three ways the audit goes wrong

The arithmetic is simple enough that the mistakes are rarely in the division. They are in what gets divided.

- **Weights copied onto a new corpus version.** The mixture is a line in a config that outlives the data snapshot it was tuned on. Re-crawl, refilter or dedup the source and $C_i$ changes, so the same weight now means a different number of passes. The run card still says 0.04.
- **Dedup run after the mixture was set.** Cleaning is usually scheduled late, because it is expensive. When a source loses 30 percent of its tokens in that step, every weight pointing at it quietly gains 30 percent of repetition, and nobody recomputes.
- **Counting duplicates at document level only.** Near-duplicates survive exact dedup, so the effective corpus for a small language is often smaller than the count in the table. The measured pass count is a lower bound on how often the model sees the same text, never an upper bound.

None of these needs a bug to happen. They need a config that was correct against last quarter's data, which is most configs.

## How to apply this to your own mixture

| Step | What to write down | What it catches |
|---|---|---|
| 1 | Token count per source, after filtering | The denominator that weights hide |
| 2 | Epochs at the planned budget for every source | Any source above four passes |
| 3 | Coverage fraction at those epochs | Large sources you are mostly not reading |
| 4 | The flattening exponent, not just the weights | Silent over-repetition of small corpora |
| 5 | Dedup rate, then recompute epochs | Repetition introduced by cleaning |
| 6 | Decision per source: more passes, more data, or less coverage | The choice the mixture made for you |

A run card that records only the weights and the total budget is missing the two numbers that determine what the model sees. Adding epochs and coverage per source costs a few lines of arithmetic and makes the mixture reviewable by someone who was not in the room when it was set.

## Key takeaways

| Point | Evidence |
|---|---|
| A mixture weight is a share of compute, not of the corpus | $e_i = p_i T / C_i$; a 1% weight is eight epochs at 0.05B and 0.01 at 50B |
| Flattening the weights is the repetition knob | $\alpha = 0.5$ moves Wolof from 0.04 to 3.60 epochs |
| Large weights leave most of a source unread | 0.035 epochs leaves 96.6% of the 800B source unseen |
| Past four epochs, extra passes buy little | 8 epochs bill 8x the corpus for 1.00x coverage; Muennighoff et al. find decay beyond four |
| Dedup changes the epoch count | FineWeb's global pass cut 15T tokens to 4T, up to 90% removed from the oldest crawls |
| i.i.d. sampling is not the duplicate-batch problem | 11 of 6,250 batches carried an in-batch repeat at these weights |

## References

- Muennighoff et al., *Scaling Data-Constrained Language Models*, arXiv:2305.16264 — [arxiv.org/abs/2305.16264](https://arxiv.org/abs/2305.16264) — four-epoch result, decay beyond it, 400 runs up to 900B tokens and 9B parameters.
- Xie et al., *DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining*, arXiv:2305.10429 — [arxiv.org/abs/2305.10429](https://arxiv.org/abs/2305.10429) — 280M proxy, 8B target, 6.5 point gain, 2.6x fewer steps.
- Penedo et al., *The FineWeb Datasets*, arXiv:2406.17557 — [arxiv.org/abs/2406.17557](https://arxiv.org/abs/2406.17557) — 15T tokens from 96 snapshots, 5-grams with 112 hashes in 14 buckets of 8, global dedup to 4T tokens.
- Penedo et al., *FineWeb2: One Pipeline to Scale Them All*, arXiv:2506.20920 — [arxiv.org/abs/2506.20920](https://arxiv.org/abs/2506.20920) — per-language global MinHash, cluster-size metadata and upsampling.

## Related posts

- [Your Corpus Is Duplicating Itself: MinHash + LSH Dedup You Can Measure Tonight](/posts/minhash-lsh-corpus-dedup/) — the dedup side of the same ledger.
- [Wolof in Five Sizes: What Orange's Open-Weight Release Actually Gives You](/posts/wolof-five-sizes-orange-release/) — what a small-language corpus actually contains.
- [The Tokenizer Was the Point: Measuring MORENA, an Open 1.5B Model for 12 African Languages](/posts/morena-open-african-language-model-tokenizer/) — why token counts move per language.
