---
title: "The Decay Already Did the Averaging: auditing weight averaging before you trust it"
date: 2026-12-18 00:00:00 +0300
categories: [Machine Learning, ML Ops]
tags: [weight averaging, EMA, stochastic weight averaging, model soups, checkpointing, training, diversity, numpy]
math: true
image:
  path: /assets/img/cover-decay-already-did-the-averaging.webp
  alt: "A fan of trajectories narrowing into a single point, a tight bracket labelled with its width, and an inset where two separate blobs average to a midpoint marked 50.00 percent"
---

## Introduction

> **The short version**
> Weight averaging pays out in proportion to how far apart the checkpoints are. A cosine decay drives that distance down four-fold by design, and on the harness below the average of the decay window scored 94.99% against 95.06% for the last iterate, while EMA with the common 0.999 decay scored 53.86%, close to chance. Three independently trained models averaged to exactly 50.00%. A constant-LR tail looked like a rescue until the annealed run was given the same extra steps, and then it won, 96.67% to 96.24%. The average is free; the diversity it consumes is not.
{: .prompt-info }

Weight averaging is one of the few training tricks that costs nothing at inference time. You keep the weights you already trained, add them up, divide, and deploy a single model. Ensembling five models buys accuracy with five times the compute per token; a five-model soup buys whatever it buys for the price of one. That asymmetry is why the trick keeps reappearing: stochastic weight averaging in 2018, model soups in 2022, EMA shadows in every modern recipe, and a 2026 pretraining study that tested checkpoint merging at the two-billion-parameter scale.

The catch is a condition that the code examples usually leave out. An average is an interpolator, and what it interpolates is distance between checkpoints. When that distance is large, the mean can gain from the variance around it. When the distance has collapsed, the mean is the point you already had, and sometimes it is worse. A learning rate schedule is a machine for collapsing that distance on purpose: the decay phase shrinks the updates until the iterate barely moves. So the most natural moment to average checkpoints, the end of a run, is the moment when averaging has the least to work with.

This post builds a small harness, runs four candidates against it, and shows what the published numbers look like when the budget is controlled. Every figure below comes from the printed output of a block in this post, and the blocks are seeded, so you can rerun them.

## The gain is a variance term

Take $k$ checkpoints $\theta_1 \dots \theta_k$ from one run and average their weights:

$$\bar\theta = \frac{1}{k}\sum_{i=1}^{k}\theta_i$$

Suppose the loss around the minimum $\theta^*$ is roughly quadratic, so that $L(\theta) = L^* + \tfrac{1}{2}(\theta-\theta^*)^\top H(\theta-\theta^*)$ for a positive semi-definite matrix $H$. Write each checkpoint as $\theta_i = \bar\theta + e_i$, where the deviations $e_i$ have mean zero by construction. Expanding the mean loss of the members gives

$$\frac{1}{k}\sum_{i=1}^{k} L(\theta_i) \;=\; L(\bar\theta) \;+\; \frac{1}{2k}\sum_{i=1}^{k} e_i^\top H\, e_i$$

so that

$$L(\bar\theta) \;=\; \frac{1}{k}\sum_i L(\theta_i) \;-\; \frac{1}{2k}\sum_i (\theta_i-\bar\theta)^\top H\,(\theta_i-\bar\theta)$$

The second term is non-negative, so inside one quadratic basin the average is at least as good as the mean of its members, and the improvement is exactly the variance of the checkpoints measured through the curvature. Two consequences follow, and both matter more than the headline accuracy gain.

First, the payout is quadratic in spread. Halve the distance between checkpoints and the gain term falls to a quarter. A cosine decay that pulls the spread down four-fold reduces the same term by roughly sixteen-fold, which is the whole story of the decay phase in one line.

Second, the identity says nothing about points outside the basin. If two checkpoints sit in different basins, or in the same basin under different permutations of hidden units, there is no quadratic model that covers both, and the mean of the two is just a point in parameter space with no reason to be good. A measure of spread tells you which regime you are in, and nothing else does.

## What the published numbers require

Five sources describe weight averaging, and all of them state the same precondition in different words.

| Source | Setup | Headline number | What it requires |
|---|---|---|---|
| Izmailov et al., 2018 (SWA) | ResNet-164 on CIFAR-100, cyclic or constant LR | 78.49% to 79.77% | snapshots along a constant or cyclic LR tail, not a decaying one |
| Wortsman et al., 2022 (model soups) | CLIP, ALIGN and a ViT-G, fine-tuned with different hyperparameters | ViT-G reaches 90.94% top-1 on ImageNet | a shared pre-trained initialisation, so the fine-tunes sit in one basin |
| Morales-Brotons et al., 2024 (EMA) | systematic EMA study on image classification | better label-noise robustness, prediction consistency, calibration and transfer; best decay 0.968 at epoch 137 | BatchNorm statistics recomputed, or the bias shows |
| Ainsworth et al., 2022 (Git Re-Basin) | independently trained ResNets on CIFAR-10 | zero-barrier interpolation after unit permutation | permute the hidden units first, then average |
| Curci et al., 2026 (ACL industry) | Villanova 2B pretraining, stable then decaying LR | +1.7 points in the stable phase, +0.1 in decay; Pearson $r = 0.925$ between diversity and gain | checkpoints whose diversity has not already been annealed away |

The disagreement is about magnitude and never about the condition. The 2026 pretraining study is the most direct test of the condition: it measured the RMS distance between checkpoints four thousand steps apart, watched it stay flat through the stable phase and fall towards zero through the decay, and found the accuracy gain tracking it with $r = 0.925$ and $R^2 = 0.855$. It also tried to manufacture the missing diversity inside the decay phase, with checkpoint dropout, Gaussian noise and TIES merging, and recovered between 0.3 and 0.4 points where the stable phase had given 1.7. Merging before decay did not carry over either: in their Table 1, initialising from a merged model and then decaying it on the same data and schedule did not consistently beat the last checkpoint, which is their reason for treating merging as a stable-phase technique.

The EMA study adds a hardware warning that has nothing to do with statistics. Its Section 3.4 finds that model weights tolerate much larger averaging windows than BatchNorm statistics do, which is why PyTorch ships `update_bn`: a pass over the loader to re-estimate the running mean and variance after the weights are averaged. Skip that pass and the averaged model carries one model's BatchNorm buffers with another model's weights.

## A harness you can run on a laptop

The simulation is small on purpose: a two-input, two-hidden-layer network (64 units each, ReLU, mean squared error), 300 training points from two moons with 5% of labels flipped, 4000 test points with clean labels, batch size 16, momentum 0.9, learning rate 0.1, ten seeds. Training runs 150 steps at constant learning rate and then 50 steps of cosine decay to zero. Snapshots are taken every five steps.

This is a model of the averaging mechanism, not a benchmark of any shipped model. At this scale the differences are small and the seed noise is real, which is exactly why every comparison below is run on ten seeds and reported with the win count.

```python
import numpy as np


def moons(n, rng, noise=0.2, flip_p=0.05):
    t = rng.uniform(0, np.pi, n)
    lo = np.arange(n) < n // 2
    x = np.where(lo[:, None], np.c_[np.cos(t), np.sin(t)],
                 np.c_[1 - np.cos(t), 0.5 - np.sin(t)])
    y = (~lo).astype(float)
    flip = rng.random(n) < flip_p
    return x + rng.normal(0, noise, x.shape), np.where(flip, 1 - y, y)


def params(seed, sizes=(2, 64, 64, 1)):
    r = np.random.default_rng(seed)
    p = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        p += [r.normal(0, np.sqrt(2 / a), (a, b)), np.zeros(b)]
    return p


def grads(p, xb, yb, l2=1e-4):
    z1 = xb @ p[0] + p[1]; h1 = np.maximum(z1, 0)
    z2 = h1 @ p[2] + p[3]; h2 = np.maximum(z2, 0)
    d = ((h2 @ p[4] + p[5]).ravel() - yb) / len(yb)
    g = [None] * 6
    g[4] = h2.T @ d[:, None]; g[5] = d.sum(keepdims=True)
    dh = (d[:, None] @ p[4].T) * (z2 > 0)
    g[2] = h1.T @ dh; g[3] = dh.sum(0)
    dh = (dh @ p[2].T) * (z1 > 0)
    g[0] = xb.T @ dh; g[1] = dh.sum(0)
    for j in (0, 2, 4):
        g[j] = g[j] + l2 * p[j]
    return g


def acc(p, x, y):
    h = np.maximum(x @ p[0] + p[1], 0)
    h = np.maximum(h @ p[2] + p[3], 0)
    return float((((h @ p[4] + p[5]).ravel() > 0.5) == y).mean())


def train(seed, x, y, pre=150, dec=50, lr=0.1, tail=0, batch=16, every=5):
    p = params(seed)
    m = [np.zeros_like(w) for w in p]
    rng = np.random.default_rng(seed + 1000)
    sn = {}
    for it in range(pre + dec + tail):
        if it < pre or it >= pre + dec:
            cur = lr
        else:
            cur = lr * 0.5 * (1 + np.cos(np.pi * (it - pre) / dec))
        i = rng.integers(0, len(y), batch)
        g = grads(p, x[i], y[i])
        for j in range(6):
            m[j] = 0.9 * m[j] + g[j]
            p[j] = p[j] - cur * m[j]
        if it % every == 0 or it in (pre + dec - 1, pre + dec + tail - 1):
            sn[it] = np.concatenate([w.ravel() for w in p]).copy()
    return p, sn


def unflat(v, shapes):
    out, k = [], 0
    for s in shapes:
        n = int(np.prod(s))
        out.append(v[k:k + n].reshape(s))
        k += n
    return out


x, y = moons(300, np.random.default_rng(0))
xt, yt = moons(4000, np.random.default_rng(1), flip_p=0.0)

rows = {"last iterate": [], "stable window avg": [], "decay window avg": []}
div = {"stable": [], "decay": []}
for seed in range(10):
    p, sn = train(seed, x, y)
    sh = [w.shape for w in p]
    avg = lambda lo, hi: unflat(np.mean([v for k, v in sn.items() if lo <= k < hi], axis=0), sh)
    rows["last iterate"].append(acc(p, xt, yt))
    rows["stable window avg"].append(acc(avg(110, 150), xt, yt))
    rows["decay window avg"].append(acc(avg(180, 200), xt, yt))
    for name, lo, hi in (("stable", 110, 150), ("decay", 180, 200)):
        ks = [k for k in sorted(sn) if lo <= k < hi and k + 10 in sn]
        div[name].append(np.mean([np.sqrt(np.mean((sn[k + 10] - sn[k]) ** 2)) for k in ks]))

print("2-64-64-1, 300 points, 5% flipped labels, 150 stable + 50 cosine steps, 10 seeds")
for k, v in rows.items():
    print(f"{k:20s} {100 * np.mean(v):6.2f}%")
for k, v in div.items():
    print(f"RMS distance per 10 steps, {k:6s} window: {np.mean(v):.5f}")
print(f"decay / stable diversity ratio: {np.mean(div['decay']) / np.mean(div['stable']):.2f}")
curve = {k: [] for k in (100, 125, 145, 175, 199)}
for seed in range(10):
    p, sn = train(seed, x, y)
    sh = [w.shape for w in p]
    for k in curve:
        curve[k].append(acc(unflat(sn[k], sh), xt, yt))
print("test accuracy along the run: " +
      ", ".join(f"step {k} {100 * np.mean(v):.2f}%" for k, v in curve.items()))
print(f"numpy {np.__version__}")
```

```
2-64-64-1, 300 points, 5% flipped labels, 150 stable + 50 cosine steps, 10 seeds
last iterate          95.06%
stable window avg     93.88%
decay window avg      94.99%
RMS distance per 10 steps, stable window: 0.00342
RMS distance per 10 steps, decay  window: 0.00084
decay / stable diversity ratio: 0.24
test accuracy along the run: step 100 91.22%, step 125 92.88%, step 145 92.43%, step 175 94.42%, step 199 95.06%
numpy 2.5.5
```

Three readings, in order of practical importance.

The diversity column is the mechanism, measured: 0.00342 RMS between checkpoints ten steps apart in the stable phase, 0.00084 in the decay tail, a ratio of 0.24. Squaring that ratio gives about 0.06, so the variance term in the identity above falls by a factor of about sixteen between the two windows before any accuracy is measured.

The decay window average is the last iterate, rounded: 94.99% against 95.06%. Averaging 41 snapshots from the tail of a cosine schedule moved the number by seven hundredths of a point. That is what a collapsed spread predicts, and it is also what the 2026 pretraining study reported at 629 billion tokens, where the decay-phase gain was 0.1 points against 1.7 in the stable phase.

The stable window average is worse than both, at 93.88%. The accuracy trace in the last line explains it: the model was still climbing at step 145 (92.43%, up from 91.22% at step 100) and reached 95.06% by step 199. An average of steps 110 to 149 is a lagging estimator of a model that was still improving. Averaging pays at a plateau where the iterate bounces, not on a slope where it is still descending.

## EMA decay is a horizon, not a magic number

Exponential moving averages are the more common form of the trick in production code, and they fail in a different direction. The update is

$$\tilde\theta_t = \alpha\,\tilde\theta_{t-1} + (1-\alpha)\,\theta_t$$

with $\alpha$ close to one. Unroll it and the weight remaining on the initial parameters after $T$ steps is exactly $\alpha^T$. At the decay value that most training scripts copy from a large model's config, 0.999, and a 200-step run, that is $0.999^{200} = 0.8186$: more than four fifths of the shadow model is still the random initialisation.

```python
import numpy as np


def moons(n, rng, noise=0.2, flip_p=0.05):
    t = rng.uniform(0, np.pi, n)
    lo = np.arange(n) < n // 2
    x = np.where(lo[:, None], np.c_[np.cos(t), np.sin(t)],
                 np.c_[1 - np.cos(t), 0.5 - np.sin(t)])
    y = (~lo).astype(float)
    flip = rng.random(n) < flip_p
    return x + rng.normal(0, noise, x.shape), np.where(flip, 1 - y, y)


def params(seed, sizes=(2, 64, 64, 1)):
    r = np.random.default_rng(seed)
    p = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        p += [r.normal(0, np.sqrt(2 / a), (a, b)), np.zeros(b)]
    return p


def grads(p, xb, yb, l2=1e-4):
    z1 = xb @ p[0] + p[1]; h1 = np.maximum(z1, 0)
    z2 = h1 @ p[2] + p[3]; h2 = np.maximum(z2, 0)
    d = ((h2 @ p[4] + p[5]).ravel() - yb) / len(yb)
    g = [None] * 6
    g[4] = h2.T @ d[:, None]; g[5] = d.sum(keepdims=True)
    dh = (d[:, None] @ p[4].T) * (z2 > 0)
    g[2] = h1.T @ dh; g[3] = dh.sum(0)
    dh = (dh @ p[2].T) * (z1 > 0)
    g[0] = xb.T @ dh; g[1] = dh.sum(0)
    for j in (0, 2, 4):
        g[j] = g[j] + l2 * p[j]
    return g


def acc(p, x, y):
    h = np.maximum(x @ p[0] + p[1], 0)
    h = np.maximum(h @ p[2] + p[3], 0)
    return float((((h @ p[4] + p[5]).ravel() > 0.5) == y).mean())


def train(seed, x, y, decays, pre=150, dec=50, lr=0.1, batch=16):
    p = params(seed)
    m = [np.zeros_like(w) for w in p]
    ema = {d: [w.copy() for w in p] for d in decays}
    rng = np.random.default_rng(seed + 1000)
    for it in range(pre + dec):
        cur = lr if it < pre else lr * 0.5 * (1 + np.cos(np.pi * (it - pre) / dec))
        i = rng.integers(0, len(y), batch)
        g = grads(p, x[i], y[i])
        for j in range(6):
            m[j] = 0.9 * m[j] + g[j]
            p[j] = p[j] - cur * m[j]
            for d in decays:
                ema[d][j] = d * ema[d][j] + (1 - d) * p[j]
    return p, ema


x, y = moons(300, np.random.default_rng(0))
xt, yt = moons(4000, np.random.default_rng(1), flip_p=0.0)

decays = [0.95, 0.98, 0.99, 0.999]
last, ema_acc = [], {d: [] for d in decays}
for seed in range(10):
    p, ema = train(seed, x, y, decays)
    last.append(acc(p, xt, yt))
    for d in decays:
        ema_acc[d].append(acc(ema[d], xt, yt))

print("200 optimizer steps, one EMA update per step, 10 seeds")
print(f"last iterate        {100 * np.mean(last):6.2f}%")
for d in decays:
    print(f"EMA decay {d:<5}     {100 * np.mean(ema_acc[d]):6.2f}%"
          f"   initial weight left {(d ** 200) * 100:6.2f}%")
print()
print("timm warmup decay = 1 - (1 + step/gamma)^-power, gamma = 1")
for power in (0.75, 2 / 3):
    a = 1000 ** (1 / power) - 1
    b = 10000 ** (1 / power) - 1
    print(f"power {power:.4f}: 0.999 at step {a:8.0f}, 0.9999 at step {b:9.0f},"
          f" decay at step 100 is {1 - 101 ** (-power):.4f}")
```

```
200 optimizer steps, one EMA update per step, 10 seeds
last iterate         95.06%
EMA decay 0.95       94.93%   initial weight left   0.00%
EMA decay 0.98       94.12%   initial weight left   1.76%
EMA decay 0.99       90.84%   initial weight left  13.40%
EMA decay 0.999      53.86%   initial weight left  81.86%

timm warmup decay = 1 - (1 + step/gamma)^-power, gamma = 1
power 0.7500: 0.999 at step     9999, 0.9999 at step    215442, decay at step 100 is 0.9686
power 0.6667: 0.999 at step    31622, 0.9999 at step    999999, decay at step 100 is 0.9539
```

At 0.999 the shadow model scored 53.86% on a task where chance is 50.00%, and it was carrying 81.86% of its weight from the initialisation. At 0.95 the residue is 0.00% and the shadow model ties the last iterate (94.93% against 95.06%). The rule that produces those two lines is not a per-mille folklore: pick the averaging horizon $H$ in optimizer steps you actually want, set $\alpha = 1 - 1/H$, and check $\alpha^T$ before trusting it. For $H = 20$ that is 0.95, for $H = 100$ it is 0.99, and for a 200-step run neither 0.99 nor 0.999 is anywhere near a converged average.

This is what timm's EMA warmup is for. Its docstring, in the source, gives the formula $\text{decay} = 1 - (1 + \text{step}/\gamma)^{-p}$ with $\gamma = 1$, and claims that power 3/4 reaches 0.999 at 10K steps and 0.9999 at 215.4K steps, while power 2/3 suits runs of a million steps or more. Inverting the formula reproduces the claims to the step: 9999 and 215,442 for power 3/4, 31,622 and 999,999 for power 2/3. At step 100 the warmed-up decay is 0.9686 or 0.9539 depending on the power, instead of 0.999, which is the difference between a shadow that moves and one that cannot.

Two implementation notes from the same sources. In bfloat16 or float16, the EMA increment $(1-\alpha)(\theta - \tilde\theta)$ sits below the mantissa resolution at typical decay values and rounds to zero, so timm's V3 implementation applies stochastic rounding to the EMA tensors (or you keep the shadow in float32). And an EMA over `parameters()` leaves BatchNorm buffers at one model's values, which is the case `update_bn` exists to repair.

## Two independent runs have no mean

The last measurement is the one that needs no statistics at all. Train three models from three different initialisations, then average their weights coordinate by coordinate.

```python
import numpy as np


def moons(n, rng, noise=0.2, flip_p=0.05):
    t = rng.uniform(0, np.pi, n)
    lo = np.arange(n) < n // 2
    x = np.where(lo[:, None], np.c_[np.cos(t), np.sin(t)],
                 np.c_[1 - np.cos(t), 0.5 - np.sin(t)])
    y = (~lo).astype(float)
    flip = rng.random(n) < flip_p
    return x + rng.normal(0, noise, x.shape), np.where(flip, 1 - y, y)


def params(seed, sizes=(2, 64, 64, 1)):
    r = np.random.default_rng(seed)
    p = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        p += [r.normal(0, np.sqrt(2 / a), (a, b)), np.zeros(b)]
    return p


def grads(p, xb, yb, l2=1e-4):
    z1 = xb @ p[0] + p[1]; h1 = np.maximum(z1, 0)
    z2 = h1 @ p[2] + p[3]; h2 = np.maximum(z2, 0)
    d = ((h2 @ p[4] + p[5]).ravel() - yb) / len(yb)
    g = [None] * 6
    g[4] = h2.T @ d[:, None]; g[5] = d.sum(keepdims=True)
    dh = (d[:, None] @ p[4].T) * (z2 > 0)
    g[2] = h1.T @ dh; g[3] = dh.sum(0)
    dh = (dh @ p[2].T) * (z1 > 0)
    g[0] = xb.T @ dh; g[1] = dh.sum(0)
    for j in (0, 2, 4):
        g[j] = g[j] + l2 * p[j]
    return g


def acc(p, x, y):
    h = np.maximum(x @ p[0] + p[1], 0)
    h = np.maximum(h @ p[2] + p[3], 0)
    return float((((h @ p[4] + p[5]).ravel() > 0.5) == y).mean())


def unflat(v, shapes):
    out, k = [], 0
    for s in shapes:
        n = int(np.prod(s))
        out.append(v[k:k + n].reshape(s))
        k += n
    return out


def train(seed, x, y, pre=150, dec=50, tail=0, lr=0.1, batch=16, every=5):
    p = params(seed)
    m = [np.zeros_like(w) for w in p]
    rng = np.random.default_rng(seed + 1000)
    sn = {}
    for it in range(pre + dec + tail):
        if it < pre or it >= pre + dec:
            cur = lr
        else:
            cur = lr * 0.5 * (1 + np.cos(np.pi * (it - pre) / dec))
        i = rng.integers(0, len(y), batch)
        g = grads(p, x[i], y[i])
        for j in range(6):
            m[j] = 0.9 * m[j] + g[j]
            p[j] = p[j] - cur * m[j]
        if it % every == 0 or it in (pre + dec - 1, pre + dec + tail - 1):
            sn[it] = np.concatenate([w.ravel() for w in p]).copy()
    return p, sn


x, y = moons(300, np.random.default_rng(0))
xt, yt = moons(4000, np.random.default_rng(1), flip_p=0.0)

runs = [train(s, x, y) for s in (0, 1, 2)]
sh = [w.shape for w in runs[0][0]]
print("three independent 200-step runs")
print("  singles: " + ", ".join(f"{100 * acc(p, xt, yt):.2f}%" for p, _ in runs))
cross = unflat(np.mean([sn[199] for _, sn in runs], axis=0), sh)
print(f"  equal-weight average of the three: {100 * acc(cross, xt, yt):.2f}%")

print()
print("150 stable + 50 cosine + 200 constant-LR steps, 10 seeds")
ann, tlast, tavg = [], [], []
for seed in range(10):
    p, sn = train(seed, x, y, tail=200)
    sh = [w.shape for w in p]
    ann.append(acc(unflat(sn[199], sh), xt, yt))
    tlast.append(acc(p, xt, yt))
    vs = [v for k, v in sn.items() if k >= 200]
    tavg.append(acc(unflat(np.mean(vs, axis=0), sh), xt, yt))
wins = sum(1 for a, b in zip(tavg, ann) if a > b)
print(f"  annealed iterate at step 200:     {100 * np.mean(ann):6.2f}%")
print(f"  last iterate of the tail at 400:  {100 * np.mean(tlast):6.2f}%")
print(f"  average of the {len(vs)} tail snapshots:  {100 * np.mean(tavg):6.2f}%")
print(f"  tail average beats the annealed iterate in {wins} of 10 seeds")
a400 = []
for seed in range(10):
    p, sn = train(seed, x, y, pre=300, dec=100)
    a400.append(acc(p, xt, yt))
print(f"  same 400-step budget, annealed 300+100:  {100 * np.mean(a400):6.2f}%")
print(f"  tail average beats that in {sum(1 for a, b in zip(tavg, a400) if a > b)} of 10 seeds")
```

```
three independent 200-step runs
  singles: 94.83%, 96.10%, 95.20%
  equal-weight average of the three: 50.00%

150 stable + 50 cosine + 200 constant-LR steps, 10 seeds
  annealed iterate at step 200:      95.06%
  last iterate of the tail at 400:   96.31%
  average of the 41 tail snapshots:   96.24%
  tail average beats the annealed iterate in 9 of 10 seeds
  same 400-step budget, annealed 300+100:   96.67%
  tail average beats that in 0 of 10 seeds
```

Three models that each scored between 94.83% and 96.10% averaged to 50.00%, which is a coin flip. This is the permutation symmetry that Git Re-Basin names: hidden units can be reordered without changing the function, so two runs from different initialisations return the same kind of function with units in different places. Coordinate-wise averaging then pairs unit 3 of one model with whatever unit 3 happens to be in the other, and the result is not a model of anything. The paper's fix is an alignment step, matching units of one network to a reference network before averaging, after which simple averaging works with minimal performance loss. Without that step, cross-run averaging is not an averaging error, it is a different operation entirely.

The rest of that block is the recipe that is supposed to save you: after the decay, hold the learning rate at 0.1 for 200 more steps and average the 41 snapshots taken along the tail. Against the annealed model at step 200 it looks like a clear win, 96.24% against 95.06%, in nine seeds out of ten. Then the last two lines spend the same 400 steps on the plain annealed schedule instead, 300 stable steps and 100 cosine steps, and it scores 96.67%, beating the tail average in all ten seeds.

That is the control the averages need. The tail bought extra optimizer steps, not extra quality from averaging. Given the same steps, the annealed model is the better of the two, and the averaged point is 0.43 points behind it. None of this contradicts the SWA paper, whose baseline was a fixed training budget with the snapshots taken at no extra cost inside it; it contradicts the way the trick gets copied, as a free accuracy multiplier applied to whatever checkpoints happen to be lying around.

## How to audit an average before you ship it

Four numbers, all cheap to compute from a checkpoint directory, decide whether averaging is worth an experiment.

| Number | How to compute it | What it decides |
|---|---|---|
| RMS distance between checkpoints separated by N steps | mean over the window of $\lVert \theta_{t+N} - \theta_t \rVert_2$, reported per phase of the schedule | whether there is spread for the average to consume |
| Window average versus last iterate, both on validation data | one evaluation each, no test set | whether the average is a no-op (equal within noise) or a real move |
| Budget-matched annealed run | same total steps, no extra tail | whether an apparent gain is the averaging or the extra steps |
| EMA residue $\alpha^T$ | one line of arithmetic | whether the shadow is an average of training or a mix with the initialisation |

Then the decision table that follows from the measurements above.

| Condition | Action |
|---|---|
| spread collapsed ($\lVert\theta_{t+N}-\theta_t\rVert$ down four-fold or more in the window) | do not average the window; expect the last iterate within noise |
| spread still present and the iterate is at a plateau | average snapshots over the plateau, keep the last iterate as the comparison |
| checkpoints come from different runs or different initialisations | align or abandon; coordinate-wise mean is a coin flip |
| EMA decay above 0.99 on a run shorter than 10K steps | lower the decay to $1 - 1/H$, or adopt a warmup schedule |
| BatchNorm in the model | recompute running statistics after the average with `update_bn` |
| EMA or average in bfloat16 | use stochastic rounding, or keep the shadow in float32 |

Two operational notes beyond the table. First, log the RMS distance per phase of the schedule in the same run that logs the loss. It is one pass over the checkpoints, and it is the only quantity that predicts the 2026 pretraining study's gain with $r = 0.925$. Second, if the averaged model is going to be annealed further, check that yourself: the 2026 study's merged-then-decayed models did not consistently beat the last checkpoint, so an average is not a better starting point for the next phase by default.

## Key takeaways

| Takeaway | Detail |
|---|---|
| The gain is a variance term | Inside one basin, the average beats the mean of its members by the variance of the checkpoints through the curvature; halve the spread and the gain falls four-fold |
| The decay phase is where spread goes to die | 0.00342 RMS in the stable window, 0.00084 in the decay tail, ratio 0.24 |
| Averaging a collapsed window is a no-op | 94.99% decay-window average against 95.06% last iterate, ten seeds |
| EMA decay is a horizon | 0.999 on 200 steps keeps 81.86% of the initialisation and lands at 53.86% |
| Never average across runs | 94.83%, 96.10% and 95.20% averaged to 50.00% without unit alignment |
| Match the budget before claiming a gain | The tail average's apparent win reversed against a 400-step annealed run, 96.24% against 96.67%, in all ten seeds |

## References

- Izmailov, Podoprikhin, Garipov, Vetrov and Wilson, *Averaging Weights Leads to Wider Optima and Better Generalization*, UAI 2018 — https://arxiv.org/abs/1803.05407
- Wortsman et al., *Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time*, ICML 2022 — https://arxiv.org/abs/2203.05482
- Morales-Brotons, Vogels and Hendrikx, *Exponential Moving Average of Weights in Deep Learning: Dynamics and Benefits*, TMLR 2024 — https://arxiv.org/abs/2411.18704
- Ainsworth, Hayase and Srinivasa, *Git Re-Basin: Merging Models modulo Permutation Symmetries* — https://arxiv.org/abs/2209.04836
- Curci, Simonazzi, Molinari and Zugarini, *Practical Guidelines for Model Merging in LLMs Pre-Training*, ACL 2026 Industry Track — https://aclanthology.org/2026.acl-industry.105/
- Song and Zheng, *Model Merging in the Era of Large Language Models: Methods, Applications, and Future Directions*, March 2026 — https://arxiv.org/abs/2603.09938
- timm `ModelEmaV2` and `ModelEmaV3`, decay warmup and stochastic rounding notes — https://github.com/huggingface/pytorch-image-models/blob/main/timm/utils/model_ema.py
- PyTorch `torch.optim.swa_utils`, `AveragedModel` and `update_bn` — https://github.com/pytorch/pytorch/blob/main/torch/optim/swa_utils.py

## Related posts

- [The Best Checkpoint Is Not the Highest Score](/posts/best-checkpoint-not-highest-score/)
- [Is Your +3-Point Eval Gain Real? Gating a Comparison with Paired Statistics](/posts/paired-eval-significance/)
- [Your Model's 0.9 Is Not a 90% Chance: Calibrating Risk Scores Before You Set the Threshold](/posts/probability-calibration-risk-scores/)
- [Who Survives the Squeeze: auditing a fixed KV cache budget](/posts/kv-cache-eviction-policy-audit/)
