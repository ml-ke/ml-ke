---
title: "The Best Checkpoint Is Not the Highest Score"
date: 2026-12-11 00:00:00 +0300
categories: [Machine Learning, AI Engineering]
tags: [model selection, evaluation, checkpointing, statistical significance, mlops]
image:
  path: /assets/img/cover-best-checkpoint-not-highest-score.webp
  alt: "Sixteen scored checkpoints drawn as bars against a dashed true-accuracy line, the tallest bar circled in red as the top score, and the checkpoint that actually generalises best ringed in green"
---

## The number at the top of the board

> **The short version**
> Sixteen checkpoints, one eval set of 300 items, and the training script keeps whichever one scored highest. Run that exact procedure 2,000 times in simulation and the winner is the genuinely best checkpoint 21% of the time. The score it reports sits 2.3 percentage points above what the model goes on to achieve. The checkpoint you ship is usually close to the best one, because the curve near its peak is flat. The number you publish is not close, and that number is what the next team compares against, what the README repeats, and what the paper reports. This post measures the gap, tests five selection rules against each other, and ends with a recipe you can drop into a training loop today.

Every fine-tuning run ends the same way. The trainer evaluates after each epoch, prints a table of accuracy, and something in the script or the person watching picks the row with the biggest number. Hugging Face makes this a two-line config: `load_best_model_at_end=True` with `metric_for_best_model="accuracy"` loads the checkpoint whose single eval metric was highest, and the docs describe it plainly as "load the best checkpoint at the end of training". That is a reasonable default. It is also an estimator, applied to a finite sample, and then maximised over many candidates, which is the exact setup where estimators get optimistic.

## Why the top of the board is a biased pick

Start with one score. A checkpoint answers $n$ eval items and gets $c$ right. The accuracy $p = c/n$ is a proportion, and its standard error is

$$\mathrm{SE}(p) = \sqrt{\frac{p(1-p)}{n}}.$$

At $p = 0.835$ the arithmetic is unforgiving: 300 items give a standard error of 2.14 percentage points, so a 95% interval runs about 4.2 points wide on each side. The table below fixes $p$ and varies the set size.

| Eval items | Standard error | 95% half width |
|-----------:|---------------:|---------------:|
| 100 | 3.71 pp | 7.28 pp |
| 300 | 2.14 pp | 4.20 pp |
| 1,000 | 1.17 pp | 2.30 pp |

A single score from a 300-item set is therefore a blurry fact. Now pick the maximum over 16 checkpoints. You are no longer reading one estimate; you are reading the largest of 16 correlated estimates, and the largest of a set of noisy numbers is biased upward by construction. If the 16 estimates were independent, the expected maximum would sit about $1.77\sigma$ above the mean, and with $\sigma = 2.14$ pp that is 3.8 points of pure selection lift. The checkpoints are not independent, because they are scored on the same items and the hard items are hard for all of them, which pulls the lift down to 2.3 points. Still a lift.

This is not a quirk of deep learning. Cawley and Talbot showed in 2010 that optimising a selection criterion with non-negligible variance over-fits that criterion, and that the effect is "often of comparable magnitude to differences in performance between learning algorithms". Varma and Simon had made the same point on microarray data four years earlier, with a demonstration that is hard to forget: on datasets where the two classes were drawn from the same distribution, so that no signal existed at all, a cross-validation-tuned classifier reported an error below 30% on 18.5% of null sets for one method and 38% for another, while its performance on independent test data was no better than chance.

Nothing about your model has to be broken for this to happen. The selection procedure manufactures the gain.

## A simulation you can run

To measure the size of the effect rather than assert it, I built a small simulation with the shape of a real fine-tuning run. Sixteen checkpoints, a true accuracy curve that rises to 0.835 at epoch 10 and then decays as the model starts to memorise, and a 300-item eval set. Items have a shared difficulty, so an item that stumps epoch 9 usually stumps epoch 10 as well; the code models that with a correlation of 0.8 between checkpoints on the same item. Each checkpoint's correctness follows from its true accuracy, which makes item sampling the only source of noise.

Five rules are compared over 2,000 simulated training runs:

- **naive**: take the epoch with the highest eval score.
- **one_se**: take the *earliest* epoch whose score is within one standard error of the highest, which is the rule `glmnet` uses to pick a regularisation strength.
- **twice**: evaluate twice and take the epoch with the best average of the two scores.
- **split**: pick on half the items, then report the score on the other half.
- **shortlist**: take the top three scores, re-evaluate those three on a fresh set four times larger, and pick the winner.

{% raw %}
```python
import numpy as np
from statistics import NormalDist

K, N, TRIALS, RHO, SEED = 16, 300, 2000, 0.80, 2718
ND = NormalDist()


def true_curve(k):
    t = np.arange(1, k + 1)
    return 0.70 + 0.15 * (1 - np.exp(-t / 4.0)) - 0.0025 * np.maximum(0, t - 9) ** 1.5


P = true_curve(K)
Q = np.array([ND.inv_cdf(p) for p in P])
pmax, jb_true = P.max(), int(P.argmax())


def sample(rng, n, k):
    z = rng.standard_normal(n)                          # item difficulty, shared
    e = rng.standard_normal((n, k))                     # checkpoint x item noise
    x = RHO * z[:, None] + np.sqrt(1 - RHO ** 2) * e
    return (x < Q[:k][None, :]).mean(axis=0)


def se(p, n):
    return float(np.sqrt(max(p * (1 - p), 1e-9) / n))


rows = {k: [] for k in ["naive", "one_se", "twice", "split", "shortlist"]}

for t in range(TRIALS):
    rng = np.random.default_rng(SEED + t)
    obs = sample(rng, N, K)
    j = int(obs.argmax())
    rows["naive"].append((P[j], obs[j] - P[j], j - jb_true))

    thr = obs[j] - se(obs[j], N)
    cand = int(np.argmax(obs >= thr))                   # earliest within 1 SE
    rows["one_se"].append((P[cand], obs[cand] - P[cand], cand - jb_true))

    obs2 = sample(rng, N, K)
    j2 = int(((obs + obs2) / 2).argmax())
    rows["twice"].append((P[j2], (obs[j2] + obs2[j2]) / 2 - P[j2], j2 - jb_true))

    half = N // 2
    js = int(sample(rng, half, K).argmax())
    conf = sample(rng, N - half, K)
    rows["split"].append((P[js], conf[js] - P[js], js - jb_true))

    top = np.argsort(obs)[-3:]
    fresh = sample(rng, 4 * N, K)
    jf = int(top[np.argmax(fresh[top])])
    rows["shortlist"].append((P[jf], fresh[jf] - P[jf], jf - jb_true))

print(f"curve peak: epoch {jb_true+1}, true accuracy {pmax:.3f}")
print(f"{TRIALS} simulated runs, {K} checkpoints, eval n={N}, item correlation rho={RHO}\n")
hdr = f"{'selector':<12}{'regret pp':>10}{'reported-true pp':>19}{'picked true best':>18}{'epochs late':>13}"
print(hdr)
print("-" * len(hdr))
for k in rows:
    a = np.array(rows[k])
    regret = (pmax - a[:, 0]) * 100
    rep = a[:, 1] * 100
    hit = (a[:, 2] == 0).mean() * 100
    print(f"{k:<12}{regret.mean():>10.2f}{rep.mean():>19.2f}{hit:>17.1f}%{a[:, 2].mean():>13.2f}")
print(f"{'oracle':<12}{0.0:>10.2f}{0.0:>19.2f}{100.0:>17.1f}%{0.0:>13.2f}")
```
{% endraw %}

```text
curve peak: epoch 10, true accuracy 0.835
2000 simulated runs, 16 checkpoints, eval n=300, item correlation rho=0.8

selector     regret pp   reported-true pp  picked true best  epochs late
------------------------------------------------------------------------
naive             0.50               2.31             20.8%        -0.19
one_se            1.10               2.06              8.5%        -2.41
twice             0.37               1.53             24.1%        -0.08
split             0.72               0.01             15.2%        -0.32
shortlist         0.29               0.58             28.0%         0.02
oracle            0.00               0.00            100.0%         0.00
```

## What the table says

Two different costs are in the table and they get conflated in practice. **Regret** is how far the shipped checkpoint's true accuracy falls below the best checkpoint's true accuracy. **Reported minus true** is how much the number attached to the shipped checkpoint exaggerates it.

The naive rule loses 0.50 points of real accuracy, and exaggerates the winner by 2.31 points. Those numbers are not contradictory. The curve is flat near its peak, so picking epoch 9 instead of epoch 10 costs almost nothing in model quality, while picking the lucky score in a noisy column costs a great deal in honesty. The model is mostly fine; the reported number is not.

The one-standard-error rule is worse on both counts, which deserves its own section. Doubling the eval effort (`twice`) cuts the exaggeration by a third, to 1.53 points, and lifts the hit rate to 24%. Splitting the eval set removes the exaggeration almost entirely (0.01 points) but selects more noisily, because each half is only 150 items; it fixes what you report, not what you pick. The shortlist rule is the only one of the five that is close to good at both jobs: 0.29 points of regret, 0.58 points of exaggeration, and the correct checkpoint 28% of the time.

A 28% hit rate still sounds bad, and it is worth being precise about why that is acceptable. The 16 checkpoints are not 16 distinct models; they are one model at 16 points along a trajectory, and epochs 8 to 12 differ by less than a point of true accuracy. Being wrong about which of those you ship is cheap. Being wrong about the number is not, because the number outlives the run.

## Why the one-standard-error rule does not transfer

The one-standard-error rule comes from regularisation paths, and its meaning depends on what "one standard error away" points at. In `cv.glmnet` the rule picks "the largest value of lambda such that error is within 1 standard error of the minimum", and larger lambda means a simpler model: fewer nonzero coefficients, more shrinkage, less variance. Taking the most regularised model inside the noise band is a bet that a simpler model generalises at least as well, and decades of lasso practice say the bet usually pays.

Epochs do not line up that way. The earliest epoch inside the band is not a simpler model of the same function; it is an undertrained one. In the simulation the rule picks an epoch 2.41 epochs before the peak on average, which costs 1.10 points of true accuracy and lands on the truly best checkpoint 8.5% of the time, the worst of the five rules tested. The rule is not wrong in general. It is being applied along an axis where the direction of the rule does not mean what it means for lambda, and the measured cost of that mistake is larger than the selection bias it was borrowed to fix.

## How the numbers scale

Selection bias is a function of two things you control: how many items the eval has, and how many checkpoints compete. The second simulation sweeps both, 300 runs per cell.

{% raw %}
```python
import numpy as np
from statistics import NormalDist

ND = NormalDist()


def true_curve(k):
    t = np.arange(1, k + 1)
    return 0.70 + 0.15 * (1 - np.exp(-t / 4.0)) - 0.0025 * np.maximum(0, t - 9) ** 1.5


def run(n, k, trials=300, seed=99, rho=0.80):
    P = true_curve(k)
    Q = np.array([ND.inv_cdf(p) for p in P])
    jb = int(P.argmax())
    reg, inf, hit, pse, ise = [], [], [], [], []
    for t in range(trials):
        rng = np.random.default_rng(seed * 1000 + t)
        z = rng.standard_normal(n)
        e = rng.standard_normal((n, k))
        ok = (rho * z[:, None] + np.sqrt(1 - rho ** 2) * e) < Q[None, :]
        obs = ok.mean(axis=0)
        j = int(obs.argmax())
        reg.append((P.max() - P[j]) * 100)
        inf.append((obs[j] - P[j]) * 100)
        hit.append(j == jb)
        d = ok[:, jb].astype(float) - ok[:, max(jb - 1, 0)].astype(float)
        pse.append(d.std(ddof=1) / np.sqrt(n) * 100)
        ise.append(np.sqrt(P[jb] * (1 - P[jb]) / n) * 100)
    return (np.mean(reg), np.mean(inf), np.mean(hit) * 100,
            np.mean(pse), np.mean(ise))


print(f"{'n':>6}{'K':>4}{'regret pp':>12}{'reported-true pp':>19}{'picked true best':>18}")
print("-" * 59)
for n in (100, 300, 1000):
    for k in (8, 16, 32):
        r, i, h, _, _ = run(n, k)
        print(f"{n:>6}{k:>4}{r:>12.2f}{i:>19.2f}{h:>17.1f}%")

_, _, _, paired, single = run(300, 16)
print(f"\nindependent 1 SE of one 300-item score at p=0.835: {single:.2f} pp")
print(f"unpaired 1 SE of the gap between two such scores: {single * np.sqrt(2):.2f} pp")
print(f"paired 1 SE of the gap on the same 300 items: {paired:.2f} pp")
```
{% endraw %}

```text
     n   K   regret pp   reported-true pp  picked true best
-----------------------------------------------------------
   100   8        1.26               3.22             29.0%
   100  16        0.93               4.40             12.3%
   100  32        0.87               4.33             13.3%
   300   8        0.73               1.76             38.7%
   300  16        0.56               2.39             18.7%
   300  32        0.50               2.24             18.0%
  1000   8        0.35               0.73             57.3%
  1000  16        0.27               1.07             29.3%
  1000  32        0.30               1.14             28.7%

independent 1 SE of one 300-item score at p=0.835: 2.14 pp
unpaired 1 SE of the gap between two such scores: 3.03 pp
paired 1 SE of the gap on the same 300 items: 2.38 pp
```

Read the columns separately. Regret does not grow with the candidate pool; it falls slightly, from 1.26 to 0.87 points at 100 items, because more candidates means a better chance of landing on the true peak. Exaggeration moves the other way: it rises from 8 to 16 checkpoints and then flattens, and it falls by a factor of three or four as the eval grows from 100 items to 1,000. The flattening is the correlation at work. Doubling the pool does not double the chance of a lucky draw once the new checkpoints score almost the same as the old ones. A larger candidate pool makes your reported number worse without making your model worse.

The last three lines are the useful diagnostic. Comparing two scores from two independent samples needs a gap of about 3.03 pp before it is one standard error from zero, which is why a 1-point gap between adjacent checkpoints is unreadable on 300 items. Compare the same two checkpoints on the same items and the standard error drops to 2.38 pp, roughly 21% narrower, because the shared item difficulty cancels. Pairing does not rescue a 300-item set on its own, but it is why the standard advice to test on shared items is right, and it is the mechanism behind the McNemar-style comparisons in [the paired evaluation post](/posts/paired-eval-significance/).

To resolve a 1-point gap at 95% confidence with two independent samples you need about 10,600 items at this accuracy level. Nobody evaluating a 7B model per epoch has that budget, which is why the selection has to be cheap and the confirmation has to be targeted instead.

Two published results say the same thing from different directions. Recht and colleagues rebuilt the CIFAR-10 and ImageNet test sets from scratch and measured accuracy drops of 3% to 15% and 11% to 14%, which is what a score means when the set it was measured on changes. Dodge and colleagues showed that a single best test score is insufficient to conclude which model is better, and proposed reporting expected validation performance as a function of search budget instead of the maximum. That is the same argument as the candidate window here: a maximum over a budget is a biased summary of the budget.

## The recipe that works

The rule that survives both simulations has three steps, and each step answers a different question.

1. **Journal every checkpoint on the same items.** Store correct and total per checkpoint, not just the accuracy. Pairing, per-slice checks and interval estimates all need the raw counts, and they are lost the moment you log only the mean.
2. **Build a candidate window, not a winner.** Take every checkpoint whose score is within one standard error of the highest. That window is deliberately generous, because the top score is usually inflated, and a narrow window would exclude the checkpoint you actually want.
3. **Confirm the window on a fresh set that is larger than the journal, then publish the confirmed score with an interval.** The fresh set does the ranking; the journal only nominates.

The code below implements the three steps and runs them on the worst naive outcome found among the 2,000 simulated runs, so the mechanic is visible on a case where the naive rule loses badly.

{% raw %}
```python
import numpy as np
from statistics import NormalDist

ND = NormalDist()
RHO = 0.80
K = 16
t = np.arange(1, K + 1)
P = 0.70 + 0.15 * (1 - np.exp(-t / 4.0)) - 0.0025 * np.maximum(0, t - 9) ** 1.5
Q = np.array([ND.inv_cdf(p) for p in P])
TRUE = {int(t[i]): float(P[i]) for i in range(K)}


def draw(rng, n):
    x = RHO * rng.standard_normal(n)[:, None] + np.sqrt(1 - RHO ** 2) * rng.standard_normal((n, K))
    return (x < Q[None, :]).sum(axis=0)


def wilson(correct, total, z=1.96):
    p = correct / total
    d = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / d
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total ** 2)) / d
    return centre - half, centre + half


def journal_from(counts, n):
    return {int(t[i]): (int(counts[i]), n) for i in range(K)}


def shortlist(journal, z=1.0):
    best = max(journal, key=lambda e: journal[e][0] / journal[e][1])
    c, n = journal[best]
    p = c / n
    margin = z * np.sqrt(p * (1 - p) / n)
    keep = [e for e in journal if journal[e][0] / journal[e][1] >= p - margin]
    return sorted(keep), best, margin


# find the worst naive outcome among 2000 simulated runs, then show the recipe on that run
worst = (0.0, None)
for s in range(2000):
    rng = np.random.default_rng(1000 + s)
    counts = draw(rng, 300)
    pick = int(np.argmax(counts)) + 1
    regret = P.max() - TRUE[pick]
    if regret > worst[0]:
        worst = (float(regret), s)

regret, s = worst
rng = np.random.default_rng(1000 + s)
journal = journal_from(draw(rng, 300), 300)
naive = max(journal, key=lambda e: journal[e][0] / journal[e][1])
keep, best, margin = shortlist(journal)
conf = journal_from(draw(np.random.default_rng(9000 + s), 3000), 3000)
ranked = sorted(keep, key=lambda e: -conf[e][0] / conf[e][1])
pick = ranked[0]
lo, hi = wilson(*conf[pick])

print(f"worst naive outcome in 2000 runs (regret {regret*100:.1f} pp)")
print(f"journal n=300: naive pick epoch {naive} at {journal[naive][0]/300:.3f}")
print(f"shortlist within 1 SE ({margin*100:.2f} pp): {keep}")
print("confirmation n=3000: " + ", ".join(f"epoch {e} {conf[e][0]/conf[e][1]:.3f}" for e in ranked))
print(f"pick epoch {pick}: {conf[pick][0]/conf[pick][1]:.3f}, 95% CI {lo:.3f} to {hi:.3f}")
print(f"true accuracy: naive pick {TRUE[naive]:.3f}, confirmed pick {TRUE[pick]:.3f}, best {P.max():.3f}")
print(f"reported score at naive pick: {journal[naive][0]/300:.3f} against true {TRUE[naive]:.3f}")
```
{% endraw %}

```text
worst naive outcome in 2000 runs (regret 4.0 pp)
journal n=300: naive pick epoch 4 at 0.860
shortlist within 1 SE (2.00 pp): [4, 5, 6, 8, 9, 10, 11, 12, 15]
confirmation n=3000: epoch 10 0.851, epoch 9 0.840, epoch 11 0.838, epoch 12 0.838, epoch 8 0.837, epoch 6 0.827, epoch 15 0.818, epoch 5 0.812, epoch 4 0.798
pick epoch 10: 0.851, 95% CI 0.837 to 0.863
true accuracy: naive pick 0.795, confirmed pick 0.835, best 0.835
reported score at naive pick: 0.860 against true 0.795
```

This run is the tail case, chosen so you can see the failure. A 300-item eval flattered epoch 4 to 0.860 when its true accuracy was 0.795, a lift of 6.5 points from item sampling alone, which happens often enough to appear among 2,000 runs. The confirmation set puts epoch 4 last of the nine candidates, at 0.798, and puts epoch 10 first at 0.851 with an interval from 0.837 to 0.863. The recipe recovers the best checkpoint and, more importantly, reports 0.851 instead of 0.860 against a true value of 0.835.

The nine-candidate shortlist is the honest cost of a generous window. If 27,000 evaluations is too much, shrink the window to 0.5 standard errors and accept a higher chance of excluding the true best, or confirm in two stages: 500 fresh items to cut nine candidates to three, then 3,000 on the final three. Both are cheaper than discovering after deployment that the number in the README was a sampling artefact.

## What to log before the next training run

The practices below cost little and each one removes a specific failure from the table above.

| Practice | What it fixes |
|----------|---------------|
| Log per-item outcomes per checkpoint, not just the mean | Pairing, slice checks and intervals all become possible later |
| Evaluate every checkpoint on the same item set | Pairs the comparison, narrowing the gap's standard error from 3.03 to 2.38 pp in the simulation |
| Keep a confirmation split untouched until selection is done | Removes the 2.3-point exaggeration; its reported-true column is the only one in the first table within a rounding error of zero |
| Freeze the candidate window before looking at the confirmation set | Prevents the confirmation set from becoming another selection set |
| Report a confirmed score with a Wilson interval | Makes the 95% band visible; at 3,000 items it is about 1.3 points wide per side |
| Prefer the last epoch when the curve never turns over | Selection bias needs a peak to distort; a monotone curve has none |

Two habits are worth adding. First, if you use `load_best_model_at_end` in a Hugging Face trainer, know what it does: it ranks checkpoints by one metric on one eval set and reloads the maximum, with `metric_for_best_model` defaulting to `"loss"`. That is the naive rule in the first row of the table, implemented by the framework, and the fix is not to disable it but to confirm its choice before you publish a number. Second, record the eval set size next to every score you report. A score without an $n$ is not a measurement, and two such scores compared without one invite you to read noise as progress.

None of this is an argument against early stopping or against picking a checkpoint. It is an argument for separating two decisions that the standard stack fuses: which checkpoint to ship, and what number to claim for it. The first tolerates noise because the curve is flat at the top. The second does not, because a selected maximum is biased by construction, and that bias responds to the size of the candidate pool rather than to the quality of the model.

## Key takeaways

| Claim | Measured value | What to do about it |
|-------|----------------|---------------------|
| The top score is usually not the best checkpoint | correct 20.8% of the time over 16 checkpoints, 300 items | Treat the top row as a nomination, not a decision |
| The winner's reported score is inflated | +2.31 pp at 300 items, 16 checkpoints | Confirm on a fresh set before publishing |
| Inflation grows, then saturates, as the pool grows | 1.76 pp at 8 checkpoints to 2.39 pp at 16, flat at 32 | Budget a confirmation set whenever you tune over many runs |
| A second eval pass cuts the exaggeration by a third | +1.53 pp instead of +2.31 pp | Cheapest single fix when you cannot hold data back |
| The one-standard-error rule does not transfer to epochs | 1.10 pp regret, 8.5% hit rate | Keep it for regularisation paths, not for checkpoint choice |
| Pairing narrows the gap you can resolve | 2.38 pp versus 3.03 pp standard error | Score all checkpoints on the same items |

The short version for a Monday morning: keep every checkpoint's raw counts, nominate a window instead of a winner, confirm the window on data the selection has never seen, and publish the confirmed number with an interval. The model at the end of that process is about as good as the one the naive script would have shipped. The difference is that you can defend the number.

## References

- Cawley, G. C. and Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *Journal of Machine Learning Research* 11: 2079-2107 — https://www.jmlr.org/papers/v11/cawley10a.html
- Varma, S. and Simon, R. (2006). Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics* 7: 91 — https://pmc.ncbi.nlm.nih.gov/articles/PMC1397873/
- Friedman, J., Hastie, T. and Tibshirani, R. `cv.glmnet`: the `lambda.1se` rule, largest lambda within one standard error of the minimum — https://glmnet.stanford.edu/reference/cv.glmnet.html
- Brown, L. D., Cai, T. T. and DasGupta, A. (2001). Interval estimation for a binomial proportion. *Statistical Science* 16(2): 101-133 — https://projecteuclid.org/journals/statistical-science/volume-16/issue-2/Interval-Estimation-for-a-Binomial-Proportion/10.1214/ss/1009213286.full
- Recht, B., Roelofs, R., Schmidt, L. and Shankar, V. (2019). Do ImageNet classifiers generalize to ImageNet? arXiv:1902.10811 — https://arxiv.org/abs/1902.10811
- Dodge, J., Gururangan, S., Card, D., Schwartz, R. and Smith, N. A. (2019). Show your work: improved reporting of experimental results. arXiv:1909.03004 — https://arxiv.org/abs/1909.03004
- Hugging Face Transformers, `TrainingArguments`: `load_best_model_at_end` and `metric_for_best_model` — https://huggingface.co/docs/transformers/main_classes/trainer

## Related posts

- [Is your +3-point eval gain real? Gating a comparison with paired statistics](/posts/paired-eval-significance/) — the significance machinery for two systems, which this post applies to a family of checkpoints.
- [pass@k is not reliability: sizing an eval so the pass^k you publish survives](/posts/passk-eval-reliability/) — the same sampling logic on the agent side, where tasks rather than items are the unit.
- [Your model's 0.9 is not a 90% chance](/posts/probability-calibration-risk-scores/) — what the score means once you have picked a checkpoint and want to act on it.
- [How many labels does a language classifier need?](/posts/annotation-budget-language-classifier/) — the other side of the same budget question, sizing the eval before the run rather than after.
