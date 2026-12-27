---
title: "The Bill for Backprop: auditing activation memory and the recompute budget"
date: 2026-12-27 00:00:00 +0300
categories: [Machine Learning, ML Ops]
tags: [activation memory, gradient checkpointing, activation recomputation, training memory, transformers, memory budget, qwen, llama]
math: true
image:
  path: /assets/img/cover-activation-memory-recompute-budget.webp
  alt: "One layer's stored tensors as a bar chart: two attention-score bars of 4 GiB dwarf the linear ones, beside three bars showing activation memory falling from 398 GiB to 48 GiB to 13 GiB"
---

> **The short version**
> A training step's largest memory line is not the weights. One 8,192-token sequence through Qwen3-8B keeps 11.06 GiB of activations per layer for the backward pass, 398.2 GiB across 36 layers, 26 times the 15.26 GiB of bf16 weights. Nine tenths of that is a single tensor family, the attention score matrix, which grows with the square of the sequence length and whose coefficient counts heads rather than width. Recomputing the attention block during backward takes the same model to 48.2 GiB at peak; recomputing every layer takes it to 13.3 GiB. The price of that recompute is not a constant: 2.7% of FLOPs for GPT-3 at 2k context, 23.5% for Qwen3-8B at 8k, and 55.1% at 32k, where recomputing everything would be cheaper.
{: .prompt-info }

Memory budgets for LLM work are usually written as a weight count: eight billion parameters at two bytes is fifteen gigabytes, and the rest of the card is yours. Fine-tuning changes the arithmetic, because autograd keeps every forward tensor the backward pass will need, and a single decoder layer keeps more than the model's weights by a factor that grows with sequence length.

The accounting below comes from one paper: Korthikanti et al., *Reducing Activation Recomputation in Large Transformer Models* (NVIDIA, May 2022). It derives the per-layer figure, items every tensor, and gives the two recompute strategies with their FLOPs cost. What follows reproduces that arithmetic in plain Python against five shipped `config.json` files, then checks where each recommendation holds and where it stops holding. Nothing here needs a GPU: the numbers are byte counts.

## What autograd keeps

An activation, in that paper's sense, is any tensor created in the forward pass that gradient computation needs later: the input to every matmul, the softmax output, the dropout masks, the values that attention multiplies against. Weights and optimiser state are excluded, and so are small buffers. A layer-norm stores its input of $sbh$ elements, while its mean and variance are $sb$ each, and with $h$ in the thousands those two are a rounding error against the input, so the paper counts the input and drops the rest. Tensors are counted at two bytes each (fp16 or bf16) and masks at one byte, with no model parallelism.

One layer, itemised:

```python
# Per-layer activation accounting, Korthikanti et al. (2022), section 4.1.
# Sizes in bytes: 2 per element for bf16/fp16 tensors, 1 per element for masks.
def layer_inventory(s, b, h, a):
    return {
        "attn linear input":        2*s*b*h,
        "attn dropout mask":          s*b*h,
        "Q/K/V shared input":       2*s*b*h,
        "Q and K kept for QK^T":    4*s*b*h,
        "softmax output":          2*a*s*s*b,
        "softmax dropout mask":      a*s*s*b,
        "attn-over-V input + V":   2*a*s*s*b + 2*s*b*h,
        "mlp first linear input":   2*s*b*h,
        "mlp second linear input":  8*s*b*h,
        "mlp gelu input":           8*s*b*h,
        "mlp dropout mask":           s*b*h,
        "two layer-norm inputs":    4*s*b*h,
    }

def eq1(s, b, h, a):
    return s*b*h*(34 + 5*a*s/h)

s, b, h, a = 8192, 1, 4096, 32
inv = layer_inventory(s, b, h, a)
total = sum(inv.values())
for name, val in inv.items():
    print(f"{name:24s} {val/2**30:8.4f} GiB")
print(f"{'sum of the twelve items':24s} {total/2**30:8.4f} GiB")
print(f"{'s b h (34 + 5 a s / h)':24s} {eq1(s,b,h,a)/2**30:8.4f} GiB")
print("closed form identical:", total == eq1(s, b, h, a))
print("score term share: %.1f%%" % (100 * 5*a*s*s*b / total))
no_masks = sum(v for k, v in inv.items() if "mask" not in k)
print("dropout-free layer: %.2f GiB, %.1f%% less" % (no_masks/2**30, 100*(1 - no_masks/total)))
```

```text
attn linear input          0.0625 GiB
attn dropout mask          0.0312 GiB
Q/K/V shared input         0.0625 GiB
Q and K kept for QK^T      0.1250 GiB
softmax output             4.0000 GiB
softmax dropout mask       2.0000 GiB
attn-over-V input + V      4.0625 GiB
mlp first linear input     0.0625 GiB
mlp second linear input    0.2500 GiB
mlp gelu input             0.2500 GiB
mlp dropout mask           0.0312 GiB
two layer-norm inputs      0.1250 GiB
sum of the twelve items   11.0625 GiB
s b h (34 + 5 a s / h)    11.0625 GiB
closed form identical: True
score term share: 90.4%
dropout-free layer: 9.00 GiB, 18.6% less
```

Those twelve lines are the whole cost of one layer of Qwen3-8B at 8,192 tokens with batch 1. Three of them, the softmax output, its dropout mask, and the attention-over-values input, total 10.00 GiB. The other nine total 1.0625 GiB. The score term is the one to keep hold of: 90.4% of the layer's activation memory is the score matrix, and the score matrix has $s^2$ in it.

Three of the rows are dropout masks, one for the attention output, one for the softmax, one for the MLP, and together they are 2.06 GiB of the 11.06. Both Qwen3-8B and Llama-3.1-8B ship with `attention_dropout: 0.0` in their configuration files, so a modern layer keeps none of them, and the last line of the output prices that: 9.00 GiB instead of 11.06, 18.6% less, with the closed form becoming $32sbh + 4as^2b$. Read the paper's formula for those models as conservative by about a fifth, and read the score term as 8.00 GiB rather than 10.00.

## The terms, item by item

Grouping the twelve items the way the paper does gives four blocks and one closed form.

| Block | What it stores | Bytes |
|---|---|---|
| Attention, linear | projection input, the shared Q/K/V input, Q and K kept for the score product, V and the attention-over-V input | $11\,sbh$ |
| Attention, scores | softmax output (2), its dropout mask (1), the attention-over-V input (2), each $a \times s^2 \times b$ | $5\,a s^2 b$ |
| MLP | two linear inputs (2 + 8), the gelu input (8), the dropout mask (1) | $19\,sbh$ |
| Layer-norms | two inputs, one per norm | $4\,sbh$ |

$$A_{\text{layer}} = s b h \left(34 + 5 \frac{a s}{h}\right) \text{ bytes}$$

With $h = a \cdot d$ for a head width $d$, the second term simplifies to $5s/d$: the head count cancels, and the quadratic term depends on sequence length divided by head width. Two models with the same head width therefore store the same score tensors per token however many heads they run, because a wider model has more heads and proportionally more width.

That simplification is also a warning about the models in this series. Qwen3-4B reports `hidden_size` 2560 with 32 heads and `head_dim` 128, so its attention inner width is 4,096, larger than the width its layer-norms and MLP endpoints use. The formula above was derived for the standard case where the two agree, so the shares computed below for that model are the paper's accounting applied literally, not a measurement.

## The crossover sits at 6.8 head widths

Set the quadratic term equal to the rest and solve for the sequence length:

$$5 \frac{a s}{h} = 34 \quad\Rightarrow\quad s^* = \frac{34 h}{5 a} = 6.8\, d$$

Below $s^*$, the linear tensors dominate the layer's activations. Above it, the scores do, and every doubling of sequence length doubles their share rather than adding to it.

```python
# config.json values read from huggingface.co on 27 December 2026.
MODELS = {
    "Qwen3-8B":        dict(h=4096, a=32, L=36, head_dim=128, params=8190735360),
    "Llama-3.1-8B":    dict(h=4096, a=32, L=32, head_dim=128, params=8030261248),
    "Qwen2.5-7B":      dict(h=3584, a=28, L=28, head_dim=128, params=7615616512),
    "Mistral-7B-v0.3": dict(h=4096, a=32, L=32, head_dim=128, params=7248023552),
    "Qwen3-4B":        dict(h=2560, a=32, L=36, head_dim=128, params=4022468096),
}

def score_term(s, h, a):
    return 5 * a * s / h          # the quadratic term, in units of s b h bytes

def crossover(h, a):
    return 34 * h / (5 * a)       # sequence length where scores equal the rest

print(f"{'model':16s} {'h':>5s} {'heads':>5s} {'s* (tokens)':>12s} {'score share @4k':>16s} {'@8k':>7s}")
for name, m in MODELS.items():
    h, a = m["h"], m["a"]
    row = []
    for s in (4096, 8192):
        f = score_term(s, h, a) / (34 + score_term(s, h, a))
        row.append(100 * f)
    print(f"{name:16s} {h:5d} {a:5d} {crossover(h,a):12.1f} {row[0]:15.1f}% {row[1]:6.1f}%")

print()
print("s* per head-dim, if h = heads x head_dim:", {d: round(34*d/5, 1) for d in (64, 96, 128, 192)})
q = MODELS["Qwen3-4B"]
print("Qwen3-4B: hidden 2560 but heads x head_dim =", q["a"] * q["head_dim"])
```

```text
model                h heads  s* (tokens)  score share @4k     @8k
Qwen3-8B          4096    32        870.4            82.5%   90.4%
Llama-3.1-8B      4096    32        870.4            82.5%   90.4%
Qwen2.5-7B        3584    28        870.4            82.5%   90.4%
Mistral-7B-v0.3   4096    32        870.4            82.5%   90.4%
Qwen3-4B          2560    32        544.0            88.3%   93.8%

s* per head-dim, if h = heads x head_dim: {64: 435.2, 96: 652.8, 128: 870.4, 192: 1305.6}
Qwen3-4B: hidden 2560 but heads x head_dim = 4096
```

All four 128-dim models cross at the same place, 870.4 tokens, because the crossing depends on head width alone. A 64-dim head crosses at 435.2, a 192-dim head at 1,305.6. Put differently: at 4,096 tokens the scores are already more than four fifths of the layer's activations, and at 8,192 they are nine tenths. A training run at any sequence length an LLM is ever trained at lives deep in the quadratic regime, which is why the paper's own fix targets that term specifically.

## Five shipped models, three strategies

Three ways to spend memory, from the paper's Table 2:

- **Store everything** (Eq. 5): all twelve items, with tensor parallelism dividing part of it by $t$.
- **Recompute the attention block** (selective, Eq. 6): keep the $34sbh$ family, rebuild the score tensors during backward.
- **Recompute every layer** (a group of one): keep the layer input, $2sbh$ per layer.

```python
MODELS = {
    "Qwen3-8B":        dict(h=4096, a=32, L=36, params=8190735360),
    "Llama-3.1-8B":    dict(h=4096, a=32, L=32, params=8030261248),
    "Qwen2.5-7B":      dict(h=3584, a=28, L=28, params=7615616512),
    "Mistral-7B-v0.3": dict(h=4096, a=32, L=32, params=7248023552),
    "Qwen3-4B":        dict(h=2560, a=32, L=36, params=4022468096),
}
GIB = 2**30

def storage(s, b, h, a, L):
    unit = s * b * h
    score = unit * 5 * a * s / h          # one layer's score tensors
    layer = unit * (34 + 5 * a * s / h)
    return dict(store=L * layer,                       # Eq. 5
                sel_keep=L * unit * 34,                # Eq. 6, stored only
                sel_peak=L * unit * 34 + score,        # plus one layer being recomputed
                full_keep=L * unit * 2,
                full_peak=L * unit * 2 + layer)

s, b = 8192, 1
print(f"{'model':16s} {'store':>8s} {'sel keep':>9s} {'sel peak':>9s} {'full peak':>10s} "
      f"{'weights':>8s} {'store:weights':>14s}")
for name, m in MODELS.items():
    t = storage(s, b, m["h"], m["a"], m["L"])
    w = 2 * m["params"]
    print(f"{name:16s} {t['store']/GIB:8.1f} {t['sel_keep']/GIB:9.1f} {t['sel_peak']/GIB:9.1f} "
          f"{t['full_peak']/GIB:10.1f} {w/GIB:8.2f} {t['store']/w:14.1f}x")
print()
q = MODELS["Qwen3-8B"]
t = storage(s, b, q["h"], q["a"], q["L"])
print("Qwen3-8B stored only, every layer recomputed: %.2f GiB (Eq. 6)" % (t["full_keep"]/GIB))
print("the same scheme with the live layer counted:   %.2f GiB" % (t["full_peak"]/GIB))
print("one layer's score tensors alone:               %.2f GiB" % (s*b*q["h"]*5*q["a"]*s/q["h"]/GIB))
```

```text
model               store  sel keep  sel peak  full peak  weights  store:weights
Qwen3-8B            398.2      38.2      48.2       13.3    15.26           26.1x
Llama-3.1-8B        354.0      34.0      44.0       13.1    14.96           23.7x
Qwen2.5-7B          271.0      26.0      34.8       11.2    14.19           19.1x
Mistral-7B-v0.3     354.0      34.0      44.0       13.1    13.50           26.2x
Qwen3-4B            383.9      23.9      33.9       12.1     7.49           51.2x

Qwen3-8B stored only, every layer recomputed: 2.25 GiB (Eq. 6)
the same scheme with the live layer counted:   13.31 GiB
one layer's score tensors alone:               10.00 GiB
```

The weights column is 2 bytes times the parameter count the Hugging Face API reports for each repository's safetensors files. Three things stand out.

First, the gap between store and recompute. Qwen3-8B goes from 398.2 GiB to 48.2 GiB by rebuilding one block, and to 13.3 GiB by rebuilding all of it. Rebuilding the attention block removes 87.9% of the memory; rebuilding everything removes another 72.4% of what is left. The first step is where the money is, because the tensor family it removes is the quadratic one.

Second, the difference between `sel keep` and `sel peak`. Eq. 6 gives the stored tensors, 38.2 GiB. During the backward pass of a layer being recomputed, that layer's score tensors exist in memory again, which is 10.00 GiB at this configuration, so the allocator sees 48.2 GiB. The same correction on the full recompute row is larger in relative terms: 2.25 GiB stored against 13.31 GiB with the live layer counted, because the live layer is a whole $11.06$ GiB. The paper's Eq. 6 is an accounting of stored activations, not a peak-memory promise, and reading its table as a promise is how a 24 GiB planner ends up surprised.

Third, the ratio column. A 4B model at 383.9 GiB, 51.2 times its own weights, is the worst of the five, not the best. Narrow layers with 32 heads at 128 dimensions pay the score term without gaining width, and 36 of those layers accumulate.

## The square-root rule and where it stops applying

The classic checkpointing result is Chen et al., *Training Deep Nets with Sublinear Memory Cost* (2016): an $n$-layer network can be trained in $O(\sqrt{n})$ memory for the cost of one extra forward pass per mini-batch. Their measured case was a 1,000-layer residual network on ImageNet, 48 GB reduced to 7 GB with 30 percent additional running time. The scheme partitions layers into groups of about $\sqrt{n}$, stores each group's input, and recomputes a group's interior during its backward pass. Memory falls to $n/k + k$ group-equivalents, minimised at $k = \sqrt{n}$.

That derivation assumes a stored group input costs about what a layer's activations cost. It did, in a conv net. In a transformer it does not, and the ratio is not close.

```python
GIB = 2**30

# memory(k) = L/k stored boundary tensors + k layers of live activations
def memory_bytes(s, b, h, a, L, k):
    boundary = 2 * s * b * h                      # one stored layer input
    layer_act = s * b * h * (34 + 5*a*s/h)
    return (L / k) * boundary + k * layer_act

def best_k(s, b, h, a, L):
    ks = range(1, L + 1)
    k = min(ks, key=lambda k: memory_bytes(s, b, h, a, L, k))
    return k, memory_bytes(s, b, h, a, L, k)

s, b, h, a, L = 8192, 1, 4096, 32, 36
for k in (1, 2, 4, 6, 9, 18, 36):
    print(f"Qwen3-8B, group of {k:2d} layers: {memory_bytes(s,b,h,a,L,k)/GIB:7.2f} GiB")
k, mem = best_k(s, b, h, a, L)
print(f"best group size {k}, {mem/GIB:.2f} GiB  (vs {L*s*b*h*(34+5*a*s/h)/GIB:.1f} GiB stored)")

# the same sweep when a checkpoint costs as much as a layer's activations
# (the regime Chen et al. 2016 analysed): memory(k) = L/k + k
for L2 in (100, 1000):
    k2 = min(range(1, L2 + 1), key=lambda k: L2 / k + k)
    print(f"Chen regime, {L2} layers: best k={k2}, memory={L2/k2 + k2:.1f} layer-units "
          f"= 2*sqrt(L)={2*L2**0.5:.1f}")
```

```text
Qwen3-8B, group of  1 layers:   13.31 GiB
Qwen3-8B, group of  2 layers:   23.25 GiB
Qwen3-8B, group of  4 layers:   44.81 GiB
Qwen3-8B, group of  6 layers:   66.75 GiB
Qwen3-8B, group of  9 layers:   99.81 GiB
Qwen3-8B, group of 18 layers:  199.25 GiB
Qwen3-8B, group of 36 layers:  398.31 GiB
best group size 1, 13.31 GiB  (vs 398.2 GiB stored)
Chen regime, 100 layers: best k=10, memory=20.0 layer-units = 2*sqrt(L)=20.0
Chen regime, 1000 layers: best k=32, memory=63.2 layer-units = 2*sqrt(L)=63.2
```

In the regime Chen et al. analysed the sweep reproduces $2\sqrt{L}$ exactly: 100 layers give 20.0 units at $k = 10$, 1,000 layers give 63.2 units at $k = 32$. In the transformer, a stored group input is $2sbh$ and a layer's activations are $354sbh$ at this configuration, so the boundary term is 177 times cheaper than the term it replaces. Grouping layers buys nothing: peak memory rises monotonically from 13.31 GiB at $k = 1$ to 398.31 GiB at $k = 36$. The optimum is $k = \sqrt{L/r}$ with $r = 177$, which is 0.45, and a group cannot be smaller than one layer.

So the useful lever in a transformer is not how many layers to group, it is which tensors inside a layer to keep. Korthikanti et al. call that selective activation recomputation, and the recommendation follows from the two numbers already in hand: the score tensors are 90.4% of the layer's memory and a small share of its arithmetic.

## What the recompute costs at your sequence length

The paper's Appendix A counts FLOPs per layer as $24Bsh^2 + 4Bs^2h$ in the forward pass, plus the logits layer, then triples the sum for one forward and one backward, giving model FLOPs per iteration:

$$\text{model FLOPs} = 72 B L s h^2 \left(1 + \frac{s}{6h} + \frac{v}{12hL}\right)$$

Recomputing the attention block adds the two $2Bs^2h$ attention products a second time, which replaces $s/6h$ with $s/3h$. The ratio of the two is the price of the saving.

```python
# Eq. 7 and Eq. 8 of Korthikanti et al. (2022), Appendix A:
#   model FLOPs    = 72 B L s h^2 (1 + s/(6h) + v/(12hL))
#   hardware FLOPs = 72 B L s h^2 (1 + s/(3h) + v/(12hL))   with the attention block recomputed
def recompute_overhead(s, h, L, v):
    model = 1 + s/(6*h) + v/(12*h*L)
    hardware = 1 + s/(3*h) + v/(12*h*L)
    return hardware / model - 1

CASES = [
    ("GPT-3 175B @2k",     2048, 12288,  96, 50257),
    ("MT-NLG 530B @2k",    2048, 20480, 105, 50432),
    ("Qwen3-8B @2k",       2048,  4096,  36, 151936),
    ("Qwen3-8B @8k",       8192,  4096,  36, 151936),
    ("Qwen3-8B @32k",     32768,  4096,  36, 151936),
]
print(f"{'config':18s} {'exact Eq 8/7':>13s} {'s/(6h) only':>12s}")
for name, s, h, L, v in CASES:
    print(f"{name:18s} {100*recompute_overhead(s,h,L,v):12.1f}% {100*s/(6*h):11.1f}%")
print("one full extra forward pass costs 33.3% (3 passes become 4)")
```

```text
config              exact Eq 8/7  s/(6h) only
GPT-3 175B @2k              2.7%         2.8%
MT-NLG 530B @2k             1.6%         1.7%
Qwen3-8B @2k                7.1%         8.3%
Qwen3-8B @8k               23.5%        33.3%
Qwen3-8B @32k              55.1%       133.3%
one full extra forward pass costs 33.3% (3 passes become 4)
```

The first two rows reproduce the paper's own claims: 2.7% FLOPs overhead for GPT-3 and 1.6% for MT-NLG, both at 2,048 tokens. The third column shows the shortcut from the paper's Eq. 9, which drops the vocabulary term and gives 2.8% and 1.7%; the exact ratio is what matches their printed figures. That same shortcut is badly misleading at long context, where it says 133.3% for Qwen3-8B at 32k while the full ratio, with the logits layer included, is 55.1%.

The comparison that matters is against 33.3% for a complete extra forward pass. At 2k tokens, recomputing the attention block costs 7.1% against 33.3%, a clear win. At 8k it is 23.5% against 33.3%, still a win. At 32k it is 55.1%, which is worse than recomputing everything: past that point the attention arithmetic you would redo exceeds a fresh forward pass over the whole network. The crossover, from the exact ratio, is at

$$s = 3h\left(1 + \frac{v}{12hL}\right) = 13{,}343 \text{ tokens}$$

for Qwen3-8B at its 40,960-token window. A 32k or 40k training run on this class of model is in the regime where the two strategies converge, and the paper's own note that full recomputation "can introduce as much as 30 to 40% computational time overhead" is the honest comparison there.

## Where the ceiling lands on one card

Put the pieces together on Qwen3-8B and ask a simpler question: what is the longest sequence that fits, at batch 1, for a given card.

```python
GIB = 2**30

def peak_bytes(strategy, s, b, h, a, L):
    unit = s * b * h
    if strategy == "store":
        return L * unit * (34 + 5*a*s/h)
    if strategy == "select":
        return L * unit * 34 + unit * 5*a*s/h        # stored + the layer in flight
    return L * unit * 2 + unit * (34 + 5*a*s/h)      # every layer a group of one

def max_seq(budget_gib, h, a, L, params, strategy, b=1):
    room = budget_gib * GIB - 2 * params            # bf16 weights, nothing else deducted
    if room <= 0:
        return 0
    lo, hi = 1, 10**7                                # binary search on s
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if peak_bytes(strategy, mid, b, h, a, L) <= room:
            lo = mid
        else:
            hi = mid - 1
    return lo

q = dict(h=4096, a=32, L=36, params=8190735360)
print(f"{'budget':>8s} {'store':>9s} {'select':>9s} {'full':>9s}   tokens at batch 1, Qwen3-8B")
for budget in (16, 24, 48, 80):
    row = [max_seq(budget, strategy=st, **q) for st in ("store", "select", "full")]
    print(f"{budget:6d} GiB {row[0]:9,d} {row[1]:9,d} {row[2]:9,d}")
print("Qwen3-8B max_position_embeddings: 40,960")
```

```text
budget     store    select      full   tokens at batch 1, Qwen3-8B
    16 GiB       137       158     1,256
    24 GiB       913     1,772     6,422
    48 GiB     2,073     5,901    13,528
    80 GiB     3,066    10,408    19,531
Qwen3-8B max_position_embeddings: 40,960
```

Reading the 24 GiB row: with the weights loaded and nothing else on the card, storing every activation buys a 913-token training sequence, recomputing the attention block buys 1,772, and recomputing every layer buys 6,422. The second and third numbers are the practical difference between a 1k and a 6k fine-tuning window on the same hardware, and the decision costs 23.5% of throughput at 8k and about 7% at 2k.

Two caveats on that table, both of which move it down rather than up. It subtracts weights only. A full fine-tune also holds gradients at 2 bytes per parameter and AdamW state at 12 (fp32 master weights plus two fp32 moments), which is 122.1 GiB for 8.19B parameters before any activations, so the table describes LoRA or adapter training, where the frozen base holds no gradients and no optimiser state. And it assumes a standard attention implementation that materialises the score matrix, which leads to the caveat below.

## Three levers that move the bill

Before reaching for checkpointing, three cheaper knobs, measured on the same configuration. The first is already switched off in both model families: with the dropout masks gone the layer stores 324 GiB rather than 398, 18.6% less, for free.

```python
GIB = 2**30

def store(s, b, h, a, L):
    return L * s * b * h * (34 + 5*a*s/h)

def score(s, b, h, a, L):
    return L * a * s * s * b * 5

h, a, L = 4096, 32, 36                    # Qwen3-8B

# a layer trained without dropout keeps no masks: 34 -> 32, 5 -> 4
no_drop = L * 8192 * h * (32 + 4*a*8192/h)
print(f"dropout-free layer, 8k: {no_drop/GIB:.2f} GiB vs {store(8192,1,h,a,L)/GIB:.2f} GiB "
      f"({100*(1-no_drop/store(8192,1,h,a,L)):.1f}% less)")

# same 8,192 tokens as one sequence or four of 2,048
one = store(8192, 1, h, a, L)
four = 4 * store(2048, 1, h, a, L)
print(f"one 8,192-token sequence:      {one/GIB:6.1f} GiB total, {score(8192,1,h,a,L)/GIB:5.1f} GiB scores")
print(f"four 2,048-token sequences:    {four/GIB:6.1f} GiB total, {4*score(2048,1,h,a,L)/GIB:5.1f} GiB scores")
print(f"ratio at identical token count: {one/four:.1f}x")

# batch 8 at 8,192
print(f"batch 8 at 8,192 tokens:       {8*store(8192,1,h,a,L)/GIB:.0f} GiB storing every activation")
```

```text
dropout-free layer, 8k: 324.00 GiB vs 398.25 GiB (18.6% less)
one 8,192-token sequence:       398.2 GiB total, 360.0 GiB scores
four 2,048-token sequences:     128.2 GiB total,  90.0 GiB scores
ratio at identical token count: 3.1x
batch 8 at 8,192 tokens:       3186 GiB storing every activation
```

The second lever is the one people miss. Four sequences of 2,048 tokens hold the same 8,192 tokens as one long sequence, and they store 128.2 GiB against 398.2 GiB, a factor of 3.1, because the score term falls by four as the sequence length falls by four while the linear term pays the same either way. What it costs is context: the model cannot attend across the four boundaries, so this is a lever for objectives that do not need long-range attention (classification heads, short SFT turns, per-document training), not for long-context work. The third lever, batch size, is purely linear and has no discount: batch 8 on the same sequence is 3,186 GiB of stored activations.

## How to audit your own step

Ordered by how much arithmetic each step saves:

1. **Compute $s^* = 6.8\,d$.** If your training sequence is longer than about a thousand tokens, the score term is your memory problem, and no amount of batch-shape tuning will change that.
2. **Itemise one layer at your configuration.** The twelve-line inventory above is a lower bound on peak memory before a single kernel runs, and it is the number to compare against what the allocator reports.
3. **Measure, don't assume.** `torch.cuda.max_memory_allocated()` before and after a backward pass, with and without `torch.utils.checkpoint`, settles which row of the table you are in. The PyTorch documentation describes checkpointing as a technique that "trades compute for memory", recommends `use_reentrant=False`, and notes that the non-reentrant implementation stops recomputing as soon as the needed activations exist.
4. **Choose the granularity the library gives you.** PyTorch 2.16 ships a selective checkpointing policy with per-operator actions (`MUST_SAVE`, `PREFER_RECOMPUTE`, and their `PREFER_SAVE` counterparts), which is the API version of keeping the $34sbh$ family and rebuilding the rest.
5. **Check whether your attention is fused.** FlashAttention computes the score matrix in tiles that stay in on-chip SRAM, and its own authors write that standard implementations "materialize the matrices S and P to HBM, which takes $O(N^2)$ memory". With a fused kernel the $5as^2b$ term is not in HBM in the first place, so Eq. 1 overstates the case for recomputation and the remaining linear term is closer to the truth. Measure before paying 23.5%.
6. **Watch the direction of the trade above 13k tokens.** At that point attention recompute costs as much as a full extra forward pass, and sequence-parallel or tensor-parallel layouts that divide the linear term instead (Table 2 of the paper) are the better lever.

## Key takeaways

| Claim | Figure from this post | What to do with it |
|---|---|---|
| Activations outgrow weights | 398.2 GiB of activations against 15.26 GiB of bf16 weights for Qwen3-8B at 8,192 tokens, batch 1 | Budget the training step from activations, not parameters |
| One tensor family dominates | 10.00 of 11.06 GiB per layer, 90.4%, is softmax output, its mask and the attention-over-values input | Recompute or fuse that block first |
| The crossover depends on head width | $s^* = 6.8 d$; 870.4 tokens for a 128-dim head, 435.2 for 64 | Any real training sequence is in the quadratic regime |
| Recompute the attention block | 398.2 GiB to 48.2 GiB peak, at 23.5% extra FLOPs at 8k | The selective strategy is the default for long sequences |
| Count the layer in flight | Eq. 6 says 2.25 GiB stored, the allocator sees 13.31 GiB | Read tables of stored activations as floors, not ceilings |
| The square-root grouping rule does not transfer | boundary tensor 177x cheaper than a layer's activations; best group is one layer | Group layers only in conv-era ratios |
| Recompute cost grows with context | 2.7% at 2k for GPT-3 scale, 23.5% at 8k for an 8B, 55.1% at 32k | Above 13,343 tokens, recompute everything or shorten the window |

## References

- Korthikanti, Casper, Lym, McAfee, Andersch, Shoeybi, Catanzaro, *Reducing Activation Recomputation in Large Transformer Models*, NVIDIA, May 2022 — https://arxiv.org/abs/2205.05198
- Chen, Xu, Zhang, Guestrin, *Training Deep Nets with Sublinear Memory Cost*, 2016 — https://arxiv.org/abs/1604.06174
- PyTorch, *torch.utils.checkpoint* documentation, v2.16 — https://docs.pytorch.org/docs/stable/checkpoint.html
- Dao, Fu, Ermon, Rudra, Ré, *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, 2022 — https://arxiv.org/abs/2205.14135
- Qwen, *Qwen3-8B config.json* — https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json
- Qwen, *Qwen3-4B config.json* — https://huggingface.co/Qwen/Qwen3-4B/blob/main/config.json
- Qwen, *Qwen2.5-7B-Instruct config.json* — https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/config.json
- Mistral AI, *Mistral-7B-v0.3 config.json* — https://huggingface.co/mistralai/Mistral-7B-v0.3/blob/main/config.json
- Nous Research mirror, *Meta-Llama-3.1-8B-Instruct config.json* — https://huggingface.co/NousResearch/Meta-Llama-3.1-8B-Instruct/blob/main/config.json
- Hugging Face, *model metadata API* (parameter counts, read 27 December 2026) — https://huggingface.co/api/models/Qwen/Qwen3-8B

## Related posts

- [The padding tax: what your batch shape actually bills you for](/posts/padding-tax-batch-shape/)
- [Who survives the squeeze: auditing a fixed KV cache budget](/posts/kv-cache-eviction-policy-audit/)
- [Rank is a budget: auditing LoRA adapters](/posts/lora-rank-budget/)
- [The average of averages is not the mean](/posts/average-of-averages-gradient-accumulation/)
- [Four bits and a half: reading GGUF blocks](/posts/four-bits-and-a-half/)
