---
title: "The Vote Stops at the Mode: measuring what more samples can buy"
date: 2027-01-02 00:00:00 +0300
categories: [LLM, AI Engineering]
tags: [test-time compute, self-consistency, sampling, evaluation, statistics, llm]
image:
  path: /assets/img/cover-vote-stops-at-the-mode.webp
  alt: "Forty ballot slips stacked on four answer boxes, the tallest stack on the wrong answer pressed against a dashed ceiling, beside a coverage curve that climbs to 1.00 and a vote line that falls back to 0.45"
---

> **The short version**
> Sampling a model n times and voting feels free: more draws, and the answer should get closer to right. Two ceilings stop it. Correlation caps the information at `1 / rho` independent draws, and a mode that is wrong caps the vote at zero, however many draws you spend. On released GSM8K logs the measured correlation is 0.47, so ten thousand samples per problem carry the weight of about two. An exact computation at per-draw accuracy 0.70 reaches 0.974 at 21 draws when the draws are independent and only 0.863 when the correlation is 0.10. A 2,000-problem simulation shows plurality accuracy peaking at 0.567 at 16 draws and falling to 0.457 at 256 while coverage reaches 1.000; voting made 55% of those problems worse.
{: .prompt-info }

A chat endpoint that samples forty answers and returns the most common one is the cheapest improvement in applied LLM work. Nothing else changes: one loop and a `Counter`. Papers since 2022 report large gains from it, and the 2024 wave of repeated-sampling work pushed it to hundreds of samples per problem.

Two 2026 papers say where that stops. Bay and Yearick treat sampling as cluster sampling and derive two ceilings: a correlation ceiling, where n draws are worth at most `1 / rho` independent ones, and a modal ceiling, where a plurality can only return the model's most common answer, correct or not ([arXiv:2606.28661](https://arxiv.org/abs/2606.28661)). Bahuguna measures the second on GPQA Diamond and finds that majority voting lowers per-problem accuracy on 56.6% of the problems for one 7B model and on 65.7% for another ([arXiv:2608.11403](https://arxiv.org/abs/2608.11403)).

The scope here is one model, one prompt and a budget of draws, plus a harness to read the two numbers off logs you already have. Routing a query to a stronger model is [a different budget](/posts/model-cascade-escalation-budget/), and how many eval items a comparison needs is [a different sample](/posts/paired-eval-significance/).

## What a vote is counting

Fix a problem and let the model define a distribution over answers. The correct answer is one point in that distribution; the mode is the most probable answer. Draw n samples and two different things follow.

**Coverage** asks whether any sample was correct. It rises with n as long as the correct answer has any probability at all, and is capped only by what the model can produce.

**Selection** asks whether the answer you return is correct. A plurality vote returns the empirical mode, so an unlimited budget converges to the mode and stops there. The gap between the two, an answer the model can produce but not pick, is what the paper calls the identifiability gap.

Three published anchors set the scale. Self-consistency with 40 sampled paths took PaLM-540B from 56.5% greedy decoding to 74.4% majority vote on GSM8K, and from 79.0% to 86.6% on SVAMP ([Wang et al.](https://arxiv.org/abs/2203.11171), Table 1). Repeated sampling scales coverage over four orders of magnitude, and on SWE-bench Lite took a coder model from 15.9% at one sample to 56% at 250, against a single-sample state of the art of 43%; in domains without automatic verifiers the same paper finds majority voting and reward models "plateau beyond several hundred samples" ([Brown et al.](https://arxiv.org/abs/2407.21787)). A compute-optimal allocation of test-time compute was more than 4x more efficient than a best-of-n baseline, and on problems where a small model has non-trivial success rates it could beat a 14x larger model ([Snell et al.](https://arxiv.org/abs/2408.03314)).

Those three results do not contradict each other. They are measurements of different goals: finding a correct answer, returning one, and estimating a benchmark mean.

Coverage is also only worth something when a verifier can cash it. Three domains supply one: code checked against a test suite, a proof checked by an assistant, a numeric answer checked against a key. Everywhere else the selector is a proxy, a finite test suite or a learned reward model, and the modal ceiling applies to the proxy. Best-of-n with a learned reward model sits between the two ceilings: a perfect verifier lifts it to coverage, a scorer that behaves like a frequency count collapses it to the modal hit rate, and a real reward model lands somewhere in between. The practical upshot is to decide which of the two situations you are in before buying samples. Sampling enough to solve a task and sampling enough to pick the right solution are different budgets.

## The correlation ceiling

The design effect is the oldest tool in this area and the whole of the first ceiling. Let `Y_i` be 1 when draw i is correct, with mean s and pairwise correlation rho. The count `K` of correct draws has variance `n s (1 - s) [1 + (n - 1) rho]`, so the observed success rate behaves like `n_eff = n / (1 + (n - 1) rho)` independent draws (Bay and Yearick, equation 7). Two consequences follow.

The first is a finite ceiling. As n grows, `n_eff` approaches `1 / rho` and never passes it, reaching half the ceiling at about `n = 1 / rho`. The second is that the marginal value of a draw decays quadratically: the n-th draw is worth `(1 - rho) / [1 + (n - 1) rho]^2` independent samples, so past the ceiling every further draw refines the estimate by almost nothing.

{% raw %}
```python
import math

def n_eff(n, rho):
    return n / (1 + (n - 1) * rho)

def worth_of_nth(n, rho):
    return n_eff(n, rho) - n_eff(n - 1, rho)

RHO = (0.05, 0.10, 0.25, 0.47)

print("effective samples: n_eff = n / (1 + (n - 1) * rho)")
print(f"{'rho':>5} {'1/rho':>7} {'half-way at n':>14}")
for r in RHO:
    print(f"{r:5.2f} {1/r:7.1f} {1/r:14.0f}")

print()
print("drawn" + "".join(f"   rho={r:.2f}" for r in RHO) + "   <- n_eff")
for n in (1, 4, 16, 64, 256, 1000, 10000):
    print(f"{n:>5}" + "".join(f"   {n_eff(n, r):8.2f}" for r in RHO))

print()
print(f"rho=0.10: the 2nd draw is worth {worth_of_nth(2, 0.10):.3f} independent samples")
print(f"rho=0.10: the 10th is worth {worth_of_nth(10, 0.10):.2f}, "
      f"the 100th {worth_of_nth(100, 0.10):.3f}")
print(f"rho=0.50: 256 draws carry n_eff={n_eff(256, 0.50):.2f}, so a naive interval "
      f"is {math.sqrt(1 + 255 * 0.50):.1f}x too narrow")
print(f"rho=0.47: 10000 draws carry n_eff={n_eff(10000, 0.47):.2f}")
```
{% endraw %}

```text
effective samples: n_eff = n / (1 + (n - 1) * rho)
  rho   1/rho  half-way at n
 0.05    20.0             20
 0.10    10.0             10
 0.25     4.0              4
 0.47     2.1              2

drawn   rho=0.05   rho=0.10   rho=0.25   rho=0.47   <- n_eff
    1       1.00       1.00       1.00       1.00
    4       3.48       3.08       2.29       1.66
   16       9.14       6.40       3.37       1.99
   64      15.42       8.77       3.82       2.09
  256      18.62       9.66       3.95       2.12
 1000      19.63       9.91       3.99       2.13
10000      19.96       9.99       4.00       2.13

rho=0.10: the 2nd draw is worth 0.818 independent samples
rho=0.10: the 10th is worth 0.26, the 100th 0.008
rho=0.50: 256 draws carry n_eff=1.99, so a naive interval is 11.3x too narrow
rho=0.47: 10000 draws carry n_eff=2.13
```

Read three rows of that table. At `rho = 0.10` the tenth draw is worth 0.26 of an independent sample and the hundredth is worth 0.008, so a thousand-sample run carries the estimation information of about ten draws. At `rho = 0.50`, 256 draws are worth 1.99, which means a confidence interval computed as if the draws were independent is 11.3 times too narrow. At `rho = 0.47`, ten thousand draws are worth 2.13.

That last row is not invented. The correlation is not an assumption about batching or temperature: it comes from the fact that a hard problem is hard on every draw. Bay and Yearick estimate it from the released sampling logs of Brown et al., where each problem was sampled up to ten thousand times, and get a between-problem correlation of about 0.4 to 0.6 everywhere:

| Benchmark | Model | Mean accuracy s | rho | 1/rho | Coverage at 10k | Self-consistency |
|---|---|---|---|---|---|---|
| GSM8K | Llama-3-8B-Instruct | 0.77 | 0.47 | 2.1 | 1.00 | 0.87 |
| GSM8K | Llama-3-70B-Instruct | 0.93 | 0.41 | 2.5 | 1.00 | 0.97 |
| MATH | Llama-3-8B-Instruct | 0.27 | 0.48 | 2.1 | 0.98 | n/a |
| MATH | Llama-3-70B-Instruct | 0.48 | 0.61 | 1.6 | 0.98 | n/a |

The two columns on the right are the two ceilings in one line. Coverage at ten thousand samples reaches 1.00; the vote stops at 0.87 on the same log, so for about an eighth of GSM8K problems the correct answer is in the pool and the vote does not return it. MATH has no numeric answer extractor, which is why the self-consistency column is empty rather than zero.

One assumption is worth naming. The formula is exact when the draws within a problem share a single pairwise correlation, the exchangeable case. When the correlation differs from problem to problem the same expression is a limiting average rather than an identity, and the paper says so. That matters for the arithmetic you quote, not for the decision: the estimator in the last section returns one pooled number, and the paper's own caution is that the pooled number only describes the level at which it was estimated.

## The ceiling on one table

The binary case is where the ceiling has an exact form, and it is worth computing once so the decimals in the paper are familiar. Let each problem have its own success rate theta drawn from a beta distribution with mean s and intraclass correlation rho. Then the number of correct draws out of n is a beta-binomial, and the probability that a majority of n draws is correct can be summed exactly.

{% raw %}
```python
import math

def log_beta(a, b):
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)

def majority_accuracy(n, s, rho):
    """Exact P(a majority of n draws is correct) for theta ~ Beta(mean s, icc rho)."""
    if rho == 0.0:
        return sum(math.comb(n, k) * s**k * (1 - s)**(n - k)
                   for k in range(n // 2 + 1, n + 1))
    a, b = s * (1 / rho - 1), (1 - s) * (1 / rho - 1)
    total = 0.0
    for k in range(n // 2 + 1, n + 1):
        logp = (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
                + log_beta(k + a, n - k + b) - log_beta(a, b))
        total += math.exp(logp)
    return total

def betacf(a, b, x, itmax=300, eps=3e-14, fpmin=1e-300):
    """Continued fraction for the incomplete beta, Lentz's method."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > fpmin else fpmin)
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)),
                   -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1.0 + aa * d
            d = 1.0 / (d if abs(d) > fpmin else fpmin)
            c = 1.0 + aa / c
            c = c if abs(c) > fpmin else fpmin
            delta = d * c
            h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h

def betai(a, b, x):
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                  + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1) / (a + b + 2):
        return bt * betacf(a, b, x) / a
    return 1.0 - bt * betacf(b, a, 1.0 - x) / b

RHOS = (0.0, 0.05, 0.10, 0.25, 0.50)
print("per-draw accuracy s=0.70: majority-vote accuracy, exact")
print(f"{'n':>5}" + "".join(f"  rho={r:.2f}" for r in RHOS))
for n in (1, 5, 21, 101):
    print(f"{n:>5}" + "".join(f"  {majority_accuracy(n, 0.70, r):9.3f}" for r in RHOS))
limit = [1.0] + [1.0 - betai(0.70 * (1 / r - 1), 0.30 * (1 / r - 1), 0.5) for r in RHOS[1:]]
print("limit" + "".join(f"  {v:9.3f}" for v in limit))
```
{% endraw %}

```text
per-draw accuracy s=0.70: majority-vote accuracy, exact
    n  rho=0.00  rho=0.05  rho=0.10  rho=0.25  rho=0.50
    1      0.700      0.700      0.700      0.700      0.700
    5      0.837      0.813      0.794      0.754      0.719
   21      0.974      0.910      0.863      0.781      0.725
  101      1.000      0.953      0.891      0.790      0.727
limit      1.000      0.965      0.900      0.793      0.728
```

At a per-draw accuracy of 0.70, independent draws give a majority accuracy of 0.974 by n = 21 and 1.000 by n = 101. A correlation of 0.10 takes the 21-draw figure to 0.863 and the 101-draw figure to 0.891. A correlation of 0.50 takes both to about 0.726 and says the limit is 0.728, which is what the last row computes: the majority bound of the paper's Corollary 4, the probability that theta exceeds one half.

Two readings follow. The first is that the ceiling is a wall rather than a slowdown: raising n from 21 to 101 with `rho = 0.25` buys 0.781 to 0.790, nine thousandths for five times the draws. The second is that the binary bound is the pessimistic one. A plurality over many candidate answers is not a binary jury, and the same paper reads a single-session log in which the majority bound is 0.20 while the plurality ceiling is 0.45. If your task has more than two plausible answers, the first table's `1 / rho` bound still applies to the estimate of the mean, but the height of the selection wall is set by something else.

## When the most common answer is wrong

That something else is the answer distribution. On a problem whose mode is a wrong answer, more samples do not average the error away: they confirm it. The benchmark paper states it plainly: as n grows, self-consistency accuracy on a fixed problem converges to one if the mode is correct and to zero if it is not, while pass@n rises to one either way.

A simulation makes the trade visible, because the aggregate number hides it. Below, 2,000 four-option problems, where 45% of them have the correct answer as the mode and 55% have a wrong answer as the mode, with the correct answer still carrying three tenths of the mass. Ties are broken at random, independent of ground truth.

{% raw %}
```python
import random
from collections import Counter

rng = random.Random(20270102)
OPTIONS = ("A", "B", "C", "D")

# Two kinds of problem, 45 / 55 by share. A is the correct answer.
CLASSES = (
    ("mode correct", 0.45, (0.60, 0.1333, 0.1333, 0.1333)),
    ("mode wrong",   0.55, (0.30, 0.45, 0.15, 0.10)),
)

problems = []
for _ in range(2000):
    u, acc = rng.random(), 0.0
    for name, share, probs in CLASSES:
        acc += share
        if u < acc:
            problems.append((name, probs))
            break

def plurality_correct(probs, n):
    counts = Counter(rng.choices(OPTIONS, weights=probs, k=n))
    top = max(counts.values())
    tied = [o for o in OPTIONS if counts[o] == top]
    # ties are broken at random, independent of ground truth
    return rng.choice(tied) == "A"

print(f"{'n':>5} {'coverage@n':>11} {'plurality@n':>12}")
for n in (1, 2, 4, 8, 16, 32, 64, 256):
    coverage = sum(1 - (1 - p[0]) ** n for _, p in problems) / len(problems)
    hits = sum(plurality_correct(p, n) for _, p in problems) / len(problems)
    print(f"{n:>5} {coverage:11.3f} {hits:12.3f}")

print()
print("class            share  one draw  vote@64  change")
worse = 0.0
for name, share, probs in CLASSES:
    reps = 400
    vote = sum(plurality_correct(probs, 64) for _ in range(reps)) / reps
    print(f"{name:14s}  {share:5.2f}  {probs[0]:8.2f}  {vote:7.2f}  {vote - probs[0]:+7.2f}")
    if vote < probs[0]:
        worse += share
print(f"\nshare of problems whose expected accuracy falls when you vote: {worse:.2f}")
modal_hit = sum(share for _, share, p in CLASSES if p.index(max(p)) == 0)
print(f"share whose correct answer is the mode: {modal_hit:.2f}")
```
{% endraw %}

```text
    n  coverage@n  plurality@n
    1       0.436        0.424
    2       0.660        0.438
    4       0.857        0.520
    8       0.968        0.561
   16       0.998        0.567
   32       1.000        0.550
   64       1.000        0.502
  256       1.000        0.457

class            share  one draw  vote@64  change
mode correct     0.45      0.60     1.00    +0.40
mode wrong       0.55      0.30     0.11    -0.19

share of problems whose expected accuracy falls when you vote: 0.55
share whose correct answer is the mode: 0.45
```

The coverage column does what coverage does: 0.436 at one draw, 1.000 by 32. The plurality column rises to 0.567 at 16 draws, then falls, and at 256 draws it is back at 0.457, sitting on the modal hit rate of 0.45. Read the class table at 64 samples: the aggregate vote accuracy there is 51.1% against 43.5% for a single draw, a 7.5-point gain made of a +0.40 gain on the 45% of problems whose mode is correct and a -0.19 loss on the 55% whose mode is wrong. By 256 draws the aggregate has fallen back to 45.7%, still above the single-draw 43.5% and now within a point of the modal ceiling. Reporting only the aggregate hides a loss on most problems.

That shape is what Bahuguna measured on real problems. All 198 GPQA Diamond questions, 64 samples per problem at temperature 0.7, two instruction-tuned models from different families. Majority voting lowered per-problem accuracy on 112 of the 198 problems, 56.6%, for one model and on 65.7% for the other. GPQA Diamond is the subset where both expert validators answered correctly and the majority of non-experts did not, 198 questions in biology, chemistry and physics whose reported accuracy is 81.3% for experts and 22.1% for non-experts, both selection-skewed, with many questions taking 45 minutes or more ([Rein et al.](https://arxiv.org/abs/2311.12022), Table 2). That is the regime where a model's mode is often wrong.

The paper also tests the obvious fix, and this is the part worth stealing. If voting hurts on the mode-wrong problems, gate the vote: only vote where the samples agree, or where token entropy is low. Both gates fail. The agreement gate captured 0.8% of the cases on one model and 1.6% on the other; the entropy gate 0.5% and 0.9%. A separate measurement explains why a token-level gate was never going to work here: averaged over a 602-token chain, entropy measures fluency, and a sample that disagreed with its problem's plurality still emitted its answer at a median margin of at least 20.4 nats. Cheap confidence signals do not tell you which problems will backfire.

Two habits from that work cost nothing and are easy to copy. Drop samples whose answer cannot be extracted instead of counting them as wrong votes; the study's parse rate was 99.5% on one model and 98.6% on the other, and an unparseable sample carries no answer to vote on. Then report the effective answer count with the accuracy, because it says whether a small budget could have settled the vote at all. A three-way answer distribution of 0.45, 0.35 and 0.20 has an effective count of `1 / (0.2025 + 0.1225 + 0.04) = 2.74` answers, so its plateau arrives in single digits of draws rather than hundreds. The paper's single-session log, on a multiple-choice benchmark, narrowed to about thirteen modes and plateaued at 0.45.

## Reading the ceiling out of a log

The ceiling is only useful if it can be estimated from runs already on disk. It can. Any log that records, per problem, how many of n attempts were correct supports the analysis-of-variance estimator for clustered binary data.

{% raw %}
```python
import math
import random

# A sampling log: per problem, n draws and c correct answers. Here the draws come
# from a beta-binomial with a known correlation, so the estimator can be checked.
rng = random.Random(7)
M, N, TRUE_RHO, S = 400, 32, 0.25, 0.60
a = S * (1 / TRUE_RHO - 1)
b = (1 - S) * (1 / TRUE_RHO - 1)

log = []
for _ in range(M):
    theta = rng.betavariate(a, b)
    c = sum(1 for _ in range(N) if rng.random() < theta)
    log.append((N, c))

def rho_hat(log):
    """Analysis-of-variance estimator for clustered binary data."""
    sizes = [n for n, _ in log]
    p_hat = [c / n for n, c in log]
    n0 = sum(sizes) / len(sizes)
    grand = sum(c for _, c in log) / sum(sizes)
    ms_between = sum(n * (p - grand) ** 2 for n, p in zip(sizes, p_hat)) / (len(log) - 1)
    ms_within = sum(n * p * (1 - p) for n, p in zip(sizes, p_hat)) / (sum(sizes) - len(log))
    rho = (ms_between - ms_within) / (ms_between + (n0 - 1) * ms_within)
    return max(rho, 0.0), ms_between, ms_within

rho, msb, msw = rho_hat(log)
mean_n = sum(n for n, _ in log) // len(log)
s_hat = sum(c for _, c in log) / sum(n for n, _ in log)

print(f"problems {len(log)}, draws each {mean_n}, per-attempt accuracy {s_hat:.3f}")
print(f"MS between {msb:.5f}, MS within {msw:.5f}")
print(f"rho_hat {rho:.3f}   (generated at {TRUE_RHO})")
print(f"n_eff = {mean_n / (1 + (mean_n - 1) * rho):.2f} of {mean_n} draws")
print(f"ceiling 1/rho = {1 / rho:.1f} independent draws")
print(f"interval is {math.sqrt(1 + (mean_n - 1) * rho):.2f}x wider than n={mean_n} suggests")
```
{% endraw %}

```text
problems 400, draws each 32, per-attempt accuracy 0.593
MS between 2.04761, MS within 0.18323
rho_hat 0.241   (generated at 0.25)
n_eff = 3.77 of 32 draws
ceiling 1/rho = 4.1 independent draws
interval is 2.91x wider than n=32 suggests
```

The estimator returns 0.241 against a generated 0.25 on 400 problems, and 32 draws per problem come back as 3.77 independent ones. Two cautions come from the paper and both bite. On a benchmark where many problems are solved by every draw or by none, the within-problem variance collapses and the estimator can return a negative number, which should be clipped at zero. And a pooled estimate mixes two different correlations: the spread of difficulty between problems, and the run-to-run correlation within one problem. The second was negligible in the single-session log the paper reads, about 0.0007, which is why re-decoding one prompt barely moved that problem's success rate while the vote still plateaued at 0.45.

One number decides when the vote has settled: the effective answer count, `1 / sum_a p(a)^2`. It says how concentrated the answer distribution is, and the vote needs a small multiple of it, not a small multiple of the sample budget. The same log read across nine distinct judge models, rather than nine draws of one model, gave a mean pairwise error correlation of 0.39, so nine judges were worth about two effective votes. Diversity of model does not buy independence either.

## A budget rule for each goal

The three goals saturate at different points, and a single sample count cannot serve all three. The paper's allocation rule follows from the ceilings above, and it fits in a table.

| Goal | What improves with n | Ceiling | Where the budget should go |
|---|---|---|---|
| Coverage (a verifier certifies the answer) | keeps improving | none within problem | more samples, up to the verifier's budget |
| Selection (return one answer, no verifier) | stops once the plurality settles | modal hit rate, can fall with n | lower answer concentration, not more draws |
| Estimation (a benchmark mean) | stops at 1/rho | 1/rho independent draws | more problems, not more samples per problem |

Lowering answer concentration means temperature, nucleus sampling, prompt diversity, or mixing models: anything that spreads the mass across answers so the plurality has further to travel before it is wrong. Sampling past the effective answer count buys nothing, and on the problems whose mode is wrong it buys the wrong answer more confidently.

One part of that rule is a prediction rather than a measurement, and the paper is explicit about it. The within-problem correlation it measures is about 0.0007, so re-decoding one prompt barely moves that problem's success rate, and what holds the plateau down is the concentration of the answer distribution. Whether decoding choices that spread the answers actually raise the plateau is pre-registered as a test, with the falsifiable alternative that the plateau is flat in the decoding configuration. If your own logs show a plateau that temperature moves, that is a finding worth logging separately.

## How to use this

1. Log the draw, not just the answer. For each problem keep n, the count correct, and the answer string of each draw. Every number in this post comes from a log of that shape.
2. Estimate the correlation with the code above, clipped at zero, and label which level it was estimated at (one problem, one benchmark).
3. Report `n_eff` next to n. A run of 256 samples at a correlation of 0.5 is 1.99 independent observations, not 256, and the interval is 11.3 times wider than the naive one.
4. Compute the effective answer count `1 / sum_a p(a)^2` from the answer strings. It tells you how many draws the vote needs, typically a small multiple of it, and it is far below the hundred-sample budgets that papers report.
5. Report the per-problem sign, not only the aggregate. The 64-sample run in the simulation above gains 7.5 aggregate points while 55% of the problems lose.
6. Do not gate the vote on agreement or token entropy. Both were tested and both missed almost every case worth gating.

If the goal is a benchmark mean rather than a returned answer, the arithmetic is even more blunt: at the measured between-problem correlations, sampling a problem ten thousand times for an accuracy estimate is worth about two independent observations. Fresh problems beat fresh samples.

## Key takeaways

| Claim | Number | Source |
|---|---|---|
| n draws are worth n_eff = n / (1 + (n - 1) rho) independent ones | ceiling 1/rho | Bay and Yearick, eq. 7 |
| Measured between-problem correlation | 0.41 to 0.61 | their Table 1, four configurations |
| 10,000 samples per problem, at rho = 0.47 | 2.13 independent | this post, block one |
| 256 draws at rho = 0.50 | 1.99 effective, interval 11.3x too narrow | this post, block one |
| Majority accuracy at s = 0.70, n = 21 | 0.974 independent, 0.863 at rho = 0.10 | exact, block two |
| Plurality accuracy, 2,000 simulated problems | peaks 0.567 at n = 16, 0.457 at n = 256 | block three |
| Problems made worse by the vote | 55% simulated, 56.6% and 65.7% measured | block three, Bahuguna |
| Confidence gates that would have caught it | captured under 2% of cases | Bahuguna |

## References

- Bay, Y. Y. and Yearick, K. A., When More Sampling Hurts: The Modal Ceiling and Correlation Ceiling of Test-Time Scaling — https://arxiv.org/abs/2606.28661
- Bahuguna, U., When Self-Consistency Backfires: Majority Vote Hurts the Majority of Hard Science Problems for Small LLMs — https://arxiv.org/abs/2608.11403
- Brown, B. et al., Large Language Monkeys: Scaling Inference Compute with Repeated Sampling — https://arxiv.org/abs/2407.21787
- Wang, X. et al., Self-Consistency Improves Chain of Thought Reasoning in Language Models — https://arxiv.org/abs/2203.11171
- Snell, C. et al., Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters — https://arxiv.org/abs/2408.03314
- Rein, D. et al., GPQA: A Graduate-Level Google-Proof Q&A Benchmark — https://arxiv.org/abs/2311.12022

## Related posts

- [Is Your +3-Point Eval Gain Real?](/posts/paired-eval-significance/) — the item count, rather than the sample count, behind a comparison
- [The Denominator Is the Metric](/posts/rag-recall-at-k-denominator/) — what a recall figure is allowed to claim
- [pass@k Is Not Reliability](/posts/passk-eval-reliability/) — coverage and consistency are different questions
- [Cascade Routing: Pay for the Big Model Only on the Queries That Need It](/posts/model-cascade-escalation-budget/) — spending the inference budget per query instead of per prompt
- [Who Pays for the Draft](/posts/speculative-decoding-draft-cost/) — the other inference-time budget that stops paying
