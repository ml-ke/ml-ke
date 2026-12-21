---
title: "Empty Seats and Spilled Tokens: auditing a mixture-of-experts router"
date: 2026-12-21 00:00:00 +0300
categories: [Machine Learning, AI Engineering]
tags: [mixture of experts, routing, load balancing, capacity factor, DeepSeek, Mixtral, Switch Transformer, numpy]
math: true
image:
  path: /assets/img/cover-empty-seats-spilled-tokens.webp
  alt: "Eight expert buffers, one overflowing onto the floor while another keeps empty slots, beside a bias dial marked with its update rate"
---

## Introduction

> **The short version**
> A capacity factor is a buffer, and a buffer only helps when the imbalance is bounded. In the router simulated below, a modest popularity spread spilled 35.6% of assignments at capacity factor 1.0 and still 16.8% at 2.0, where half the reserved slots were padding. A flat router spilled 1.7% at factor 1.0, and 1.8% per layer compounds to 65.5% of tokens losing at least one layer over 60 layers. A per-expert bias updated by sign fixed the skew once the step matched the training horizon: 0.02 reached the band at step 66, while 0.001 would need roughly 1,340 steps. DeepSeek-V3 runs that knob at 0.001 for its first 14.3T tokens, then switches it to 0.0.
{: .prompt-info }

A sparse mixture-of-experts layer replaces one feed-forward block with several and lets a small learned router choose which ones see each token. That is the whole trick behind the parameter headlines. DeepSeek-V3 lists 671B parameters with 37B activated per token, because each of its MoE layers holds one shared expert and 256 routed experts and activates 8 of the routed set for every token. Mixtral 8x7B is the smaller version of the same idea: 8 experts, two chosen per token, 47B total parameters and 13B active.

The router is where the accounting gets slippery. Every token must be sent to k experts, every expert gets an average share of k/N of the tokens, and real routers do not hand out shares evenly. Two things can then go wrong at once: an expert can be oversubscribed past its reserved slots, and the reserved slots can sit empty. Padding and spill are two different bills, and a capacity factor changes only one of them.

Both measurements run on a router small enough to execute in a second. What follows is the arithmetic, plus what Switch Transformer, Mixtral and DeepSeek-V3 report about their own routing.

## What the capacity factor sets

Static-shape MoE implementations have to size each expert's buffer before the tokens arrive, because the tensors are compiled. Switch Transformer's equation 3 sets that size:

$$\text{expert capacity} = \left\lceil \frac{T \cdot k}{N} \cdot c_f \right\rceil$$

where T is the tokens in the batch, N the experts, k the number chosen per token, and c_f the capacity factor. Switch uses k = 1, so the fair share per expert is T/N. Generalising to k > 1 is the same formula with T·k assignments spread over N experts, which is the form used below. The ceilings matter as much as the factor: at k = 4, N = 64 and T = 4096, the fair share is exactly 256 assignments per expert, so a factor of 1.25 buys 320 slots and 1.5 buys 384.

Here is that arithmetic and the spill that follows from a skewed router. The router model draws a fixed per-expert popularity from a normal with the given spread, then adds unit-variance noise per token and takes the top k. A spread of 0 is a flat router; a spread of 1.0 is one expert receiving 13.7 times its fair share.

{% raw %}
```python
import math, random

def capacity(tokens, experts, k, cf):
    return math.ceil(tokens * k / experts * cf)

def routed_counts(tokens, experts, k, spread, seed):
    rng = random.Random(seed)
    popularity = [rng.gauss(0.0, spread) for _ in range(experts)]
    counts = [0] * experts
    for _ in range(tokens):
        ranked = sorted(((popularity[i] + rng.gauss(0.0, 1.0), i) for i in range(experts)), reverse=True)[:k]
        for _, i in ranked:
            counts[i] += 1
    return counts

def drop_rate(counts, cap):
    return 1.0 - sum(min(c, cap) for c in counts) / sum(counts)

T, N, K = 4096, 64, 4
print(f"tokens={T} experts={N} k={K} fair share={T*K//N} assignments per expert")
for cf in (1.0, 1.25, 1.5, 2.0):
    cap = capacity(T, N, K, cf)
    slots = N * cap
    print(f"cf={cf:4.2f} capacity={cap:4d} slots={slots:5d} padding={(1 - T*K/slots)*100:5.1f}%")

print("drop rate by router spread, seed=11")
for spread in (0.0, 0.5, 1.0):
    counts = routed_counts(T, N, K, spread, 11)
    top = max(counts) / sum(counts)
    cells = "  ".join(f"cf={cf:.2f}:{drop_rate(counts, capacity(T,N,K,cf))*100:4.1f}%" for cf in (1.0, 1.25, 1.5, 2.0))
    print(f"spread={spread:3.1f} top_expert={top*100:4.1f}% x_fair={top*N:4.1f}  {cells}")
```
{% endraw %}

```
tokens=4096 experts=64 k=4 fair share=256 assignments per expert
cf=1.00 capacity= 256 slots=16384 padding=  0.0%
cf=1.25 capacity= 320 slots=20480 padding= 20.0%
cf=1.50 capacity= 384 slots=24576 padding= 33.3%
cf=2.00 capacity= 512 slots=32768 padding= 50.0%
drop rate by router spread, seed=11
spread=0.0 top_expert= 1.7% x_fair= 1.1  cf=1.00: 1.7%  cf=1.25: 0.0%  cf=1.50: 0.0%  cf=2.00: 0.0%
spread=0.5 top_expert=11.6% x_fair= 7.4  cf=1.00:35.6%  cf=1.25:28.1%  cf=1.50:22.9%  cf=2.00:16.8%
spread=1.0 top_expert=21.4% x_fair=13.7  cf=1.00:58.6%  cf=1.25:53.5%  cf=1.50:49.0%  cf=2.00:42.8%
```

Both costs are visible. Padding is booked whether a token arrives or not: at factor 1.5 the layer reserves 384 slots per expert for a fair share of 256, so a third of the arithmetic is zeros. Spill is the other side, and Switch describes the consequence directly: a token routed to a full expert has its computation skipped and its representation passed to the next layer through the residual connection. The layer simply does not run for that token.

The second table is the uncomfortable one. A flat router spills 1.7% at factor 1.0 and nothing at all at 1.25, because the spilling at 1.7% is ordinary multinomial fluctuation: with 256 expected assignments per expert, the busiest of 64 experts will sit a couple of standard deviations above the mean. Give the experts any real preference and the buffer stops being a fix. At a spread of 0.5 the busiest expert receives 7.4 times its fair share, and there is no capacity factor that pays for 7.4: at 2.0 the layer drops 16.8% of assignments and also bills 50% padding.

Switch Transformer measured the trade in the other direction. Table 1 of the paper compares 128-expert Switch-Base models at three capacity factors, and the smaller buffers are the faster and slightly better ones:

| Model | Capacity factor | Quality after 100k steps (neg. log perp.) | Time to quality (hours) | Speed (examples/sec) |
|---|---|---|---|---|
| Switch-Base | 2.0 | -1.554 | 72.8 | 860 |
| Switch-Base | 1.25 | -1.553 | 65.0 | 910 |
| Switch-Base | 1.0 | -1.561 | 62.8 | 1000 |
| MoE-Base (top-2) | 2.0 | -1.547 | 68.7 | 840 |
| MoE-Base (top-2) | 1.25 | -1.559 | 80.7 | 790 |

The paper's reading is that Switch Transformers "perform better at lower capacity factors (1.0, 1.25)" and that smaller expert capacities suit the regime where memory is scarce. It also flags one row as unexpected: the top-2 MoE model slowed from 840 to 790 examples per second when its capacity factor went from 2.0 to 1.25, which is the signature of a static-buffer implementation where smaller buffers mean more routing overhead per useful token.

## Skew is a router problem, not a buffer problem

The practical consequence: capacity factor only buys balance for the skew you already have, and it bills you for the whole buffer while doing it. A router whose busiest expert takes twice its fair share can be covered by a factor of 2, at which point half the slots are padding. A router whose busiest expert takes 13.7 times its fair share cannot be covered by any factor a team would pay for.

So the audit question is not "what capacity factor did you set" but "what is the busiest expert's multiple of its fair share, and is it bounded". That number is cheap to log. The DeepSeek group's load-balancing paper defines the same idea as maximal violation, or MaxVio: the largest deviation of an expert's load from perfect balance, divided by the balanced load. A MaxVio of 0.1 means the busiest expert carries 10% more than its share. A MaxVio of 5 means the router has effectively collapsed onto a few experts.

MaxVio is also the number the balancing machinery tries to control, and the mechanism they propose is unusual enough to be worth reading carefully.

## The bias that never enters the gradient

The conventional fix for router collapse is an auxiliary loss that penalises uneven assignment counts. It works, and it also puts a gradient into training that fights the language-modelling objective: Switch and GShard both used one, and the DeepSeek paper notes that a large auxiliary coefficient impairs model performance. Their alternative adds a per-expert bias to the router's scores before the top-k decision, and updates that bias after each step based on the load the expert just received:

$$g_{i,t} = \begin{cases} s_{i,t} & s_{i,t} + b_i \in \mathrm{TopK}(\{s_{j,t} + b_j\}) \\ 0 & \text{otherwise} \end{cases}$$

$$b_i \leftarrow b_i - u \cdot \operatorname{sign}(c_i - \bar{c})$$

Two details in there are load-bearing. The bias is used only for the selection; the gating weight that multiplies the expert's output is still the original affinity score s. And the update runs on the previous batch's counts, which the paper says is deliberate: using the current sequence's load would break the causal constraint and leak future-token information. The step size u is the hyperparameter to get right, and in their 1B and 3B ablation it was 0.001.

Below is the same rule on a routed batch of 16,384 tokens, 64 experts, k = 4, at capacity factor 1.0, with a popularity spread of 0.6. Each row is one setting of u, run for 120 steps. "First in band" is the first step at which MaxVio fell to 0.25 or less, "tail" is the average MaxVio over the last 20 steps, "final drop" is the share of assignments that hit a full buffer on step 120, and the last column is the largest absolute bias the run reached.

{% raw %}
```python
import numpy as np

def simulate(steps, u, batch=16384, experts=64, k=4, spread=0.6, seed=5):
    rng = np.random.default_rng(seed)
    pop = rng.normal(0.0, spread, experts)
    bias = np.zeros(experts)
    target = batch * k / experts
    cap = int(np.ceil(target))
    curve, drops = [], []
    for _ in range(steps):
        scores = pop + bias + rng.normal(0.0, 1.0, (batch, experts))
        idx = np.argpartition(-scores, k, axis=1)[:, :k]
        counts = np.bincount(idx.ravel(), minlength=experts).astype(float)
        curve.append(np.max(np.abs(counts - target)) / target)
        drops.append(np.maximum(counts - cap, 0).sum() / (batch * k))
        bias -= u * np.sign(counts - counts.mean())
    return curve, drops, float(np.max(np.abs(bias)))

STEPS = 120
print("batch=16384 tokens, 64 experts, k=4, capacity factor 1.0, spread=0.6")
peaks = {}
for u in (0.0, 0.001, 0.005, 0.02, 0.05, 0.2):
    curve, drops, peak = simulate(STEPS, u)
    peaks[u] = peak
    band = next((i + 1 for i, v in enumerate(curve) if v <= 0.25), None)
    print(f"u={u:<6} first_in_band={str(band):>5} tail_maxvio={sum(curve[-20:])/20:5.3f} "
          f"final_drop={drops[-1]*100:5.1f}% max_abs_bias={peak:6.3f}")

flat, flat_drops, _ = simulate(STEPS, 0.0, spread=0.0)
print(f"no-skew router, u=0: tail_maxvio={sum(flat[-20:])/20:5.3f} final_drop={flat_drops[-1]*100:4.1f}%")
gap = peaks[0.02]
print(f"gap closed by u=0.02: {gap:.2f} -> predicted steps {gap/0.02:.0f}, {gap/0.05:.0f}, {gap/0.001:.0f}")
steps = 14.3e12 / (15360 * 4096)
print(f"DeepSeek-V3 first phase: {steps:.0f} steps at 15360 seqs x 4K, bias budget at u=0.001: {steps*0.001:.0f}")
print(f"final phase 500B tokens: {500e9 / (15360 * 4096):.0f} steps at u=0.0")
```
{% endraw %}

```
batch=16384 tokens, 64 experts, k=4, capacity factor 1.0, spread=0.6
u=0.0    first_in_band= None tail_maxvio=5.782 final_drop= 40.6% max_abs_bias= 0.000
u=0.001  first_in_band= None tail_maxvio=5.264 final_drop= 32.1% max_abs_bias= 0.120
u=0.005  first_in_band= None tail_maxvio=3.135 final_drop=  9.5% max_abs_bias= 0.600
u=0.02   first_in_band=   66 tail_maxvio=0.112 final_drop=  1.8% max_abs_bias= 1.340
u=0.05   first_in_band=   26 tail_maxvio=0.163 final_drop=  3.1% max_abs_bias= 1.350
u=0.2    first_in_band= None tail_maxvio=0.449 final_drop=  9.6% max_abs_bias= 2.400
no-skew router, u=0: tail_maxvio=0.080 final_drop= 1.3%
gap closed by u=0.02: 1.34 -> predicted steps 67, 27, 1340
DeepSeek-V3 first phase: 227292 steps at 15360 seqs x 4K, bias budget at u=0.001: 227
final phase 500B tokens: 7947 steps at u=0.0
```

The table is a two-sided failure. At u = 0 the router keeps its original skew: MaxVio 5.78, 40.6% of assignments spilled. At u = 0.001 nothing has happened within 120 steps: the largest bias in the run only reached 0.12, one tenth of the 1.34 that a balanced run needed, and 32.1% of assignments still spill. At u = 0.02 the router reaches the band at step 66 and holds MaxVio at 0.112 with 1.8% spill. At u = 0.05 it gets there sooner, step 26, but settles higher at 0.163 and spills 3.1%. At u = 0.2 it never gets below 0.25 at all. Too slow is a slow failure and too fast is an oscillation, which is what the DeepSeek paper's own figure 4 reports for its update-rate sweep.

The arithmetic behind the ordering is simple enough to use as a planning rule: the bias has to walk a distance equal to the skew it is correcting, and it walks u per step, so the time to close a gap of G is about G/u steps. The run needed 1.34, and 1.34/0.02 is 67 steps against 66 observed; 1.34/0.05 is 27 steps against 26 observed; 1.34/0.001 is 1,340 steps, which is why the 0.001 row looks frozen at 120 steps.

That is the number that reconciles DeepSeek-V3's 0.001 with a simulation where 0.001 does nothing. Their pre-training batch is 15,360 sequences of up to 4K tokens, so a step consumes at most 62,914,560 tokens. Their first 14.3T tokens is therefore at least 227,292 steps, and at u = 0.001 that is a bias budget of 227 in either direction, far more than any skew needs to close. They then set the update speed to 0.0 for the remaining 500B tokens, which at the same batch is 7,947 steps. So the knob is slow on purpose and only works because the run is long: the same value on a 120-step fine-tune is a frozen parameter.

Two more numbers from the same paper finish the picture. The routing uses 1 shared expert plus 256 routed experts with 8 activated per token, and the affinity function is a sigmoid rather than a softmax, with the selected scores normalised afterwards. A small complementary sequence-wise balance loss, with coefficient 0.0001, picks up the residual imbalance inside individual sequences. And their result table is the reason the mechanism is worth copying: at 1B parameters, auxiliary-loss-controlled training reached perplexity 9.56 at MaxVio 0.72, against 9.50 at MaxVio 0.04 for the bias version; at 3B, 7.97 at 0.52 against 7.92 at 0.04.

## A one percent layer is not one percent of tokens

Everything above has been per layer, and a transformer has dozens of MoE layers, so the per-layer spill rate needs converting into a per-sequence one. If a token loses a layer with probability p, and the layer's spill is independent of the last one, the share of tokens that lose at least one layer across L layers is 1 - (1 - p)^L. Independence is the generous assumption here, since a router skew or a domain-specific token batch tends to persist across layers.

{% raw %}
```python
import math, random

def drop_rate(counts, cap):
    return 1.0 - sum(min(c, cap) for c in counts) / sum(counts)

T, N, K = 4096, 64, 4
rng = random.Random(11)
counts = [0] * N
for _ in range(T):
    ranked = sorted(((rng.gauss(0.0, 1.0), i) for i in range(N)), reverse=True)[:K]
    for _, i in ranked:
        counts[i] += 1
cap = math.ceil(T * K / N)
p = drop_rate(counts, cap)
print(f"balanced router, capacity factor 1.0: per-layer drop={p*100:.1f}%")
for layers in (1, 12, 24, 60, 128):
    print(f"layers={layers:3d} tokens_that_lost_a_layer={(1 - (1 - p)**layers)*100:5.1f}%")
for target, layers in ((0.90, 60), (0.90, 128), (0.99, 60)):
    budget = 1 - target ** (1 / layers)
    print(f"per-layer budget for {target*100:.0f}% clean tokens over {layers} layers: {budget*100:.2f}%")
for layers in (24, 60, 128):
    print(f"if 1.0% were per layer: {layers} layers -> {(1 - 0.99**layers)*100:5.1f}% of tokens lose a layer")
```
{% endraw %}

```
balanced router, capacity factor 1.0: per-layer drop=1.8%
layers=  1 tokens_that_lost_a_layer=  1.8%
layers= 12 tokens_that_lost_a_layer= 19.2%
layers= 24 tokens_that_lost_a_layer= 34.7%
layers= 60 tokens_that_lost_a_layer= 65.5%
layers=128 tokens_that_lost_a_layer= 89.7%
per-layer budget for 90% clean tokens over 60 layers: 0.18%
per-layer budget for 90% clean tokens over 128 layers: 0.08%
per-layer budget for 99% clean tokens over 60 layers: 0.02%
if 1.0% were per layer: 24 layers ->  21.4% of tokens lose a layer
if 1.0% were per layer: 60 layers ->  45.3% of tokens lose a layer
if 1.0% were per layer: 128 layers ->  72.4% of tokens lose a layer
```

A router with no skew at all spills 1.8% per layer at capacity factor 1.0, and that is the multinomial floor: 256 assignments per expert is small. Over 60 layers, two thirds of tokens lose at least one layer somewhere. The three budget lines invert the question into the form an engineer can use: to keep 90% of tokens intact through a 60-layer model, per-layer spill has to stay under 0.18%; for 90% through a 128-layer model, under 0.08%. Switch Transformer's reported figure, that dropped tokens were "typically < 1%" and independent of the number of experts, is quoted without a per-layer breakdown, so the arithmetic here is an illustration of the compounding rather than a correction to it. If a 1% rate were per layer, 60 layers would put 45.3% of tokens on the residual path at least once.

The DeepSeek-V3 report's claim is the opposite end of the same question: because its load balance held through training, and because it adds inference-time deployment strategies for balance, it drops no tokens at all, in training or in inference. Mixtral's paper says the same thing structurally rather than as a policy: its sparse matrix multiplications "naturally handle cases where different experts get a variable number of tokens assigned to them", so there is no capacity buffer to overflow. Which is the important realisation. Capacity factors and token dropping belong to implementations with static shapes, like Switch and GShard, where expert buffers must be compiled ahead of the batch. Variable-size kernels, which Mixtral and DeepSeek-V3 describe, have no buffer, so they cannot spill and instead pay for imbalance in tail latency: the slowest expert sets the step time. Mixtral's paper names that cost directly, noting that expert parallelism "introduces challenges in load balancing" because the workload must be spread evenly across GPUs.

## Who drops tokens, and who declines to

Putting the three papers side by side gives a cleaner picture than any one of them:

| Model | Experts | k per token | Active share | Capacity buffer | Token dropping |
|---|---|---|---|---|---|
| Switch-Base | 128 (every other FFN layer) | 1 | 1/128 of expert params per token | capacity factor 1.0 to 2.0 | Yes, typically under 1% |
| Mixtral 8x7B | 8 | 2 | 13B of 47B parameters | none, variable-size matmuls | No buffer to overflow |
| DeepSeek-V3 | 1 shared + 256 routed | 8 routed | 37B of 671B parameters | node-limited to 4 nodes | None, training or inference |

Two things follow for anyone reading a model card. The first is that the active-parameter number is a routing claim and should be checked against the routing configuration: 37B of 671B on DeepSeek-V3 is roughly 9 of 257 experts active per token, and 13B of 47B on Mixtral is 2 of 8. The second is that "does this model drop tokens" is a question about the implementation, not the architecture. A paper can describe MoE routing and never mention capacity, because its kernels handle uneven expert loads natively. If you are reading a config file and it has a capacity factor in it, you are on the static-shape path, and the four tables above apply.

One detail from the DeepSeek-V3 report matters for the middle column: node-limited routing caps each token at 4 nodes, chosen by summing the highest affinity scores on each node, and the routed experts for a layer sit on 64 GPUs across 8 nodes. That cap is a communication budget, not a compute buffer, and the paper treats its absence of dropping as a consequence of both load balance and deployment layout. The two failure modes are not the same shape: a static buffer overflows and drops; an unbalanced variable-size layout stalls the step.

## How to audit a router before you trust its numbers

The harness above is a model of the arithmetic, not a measurement of any particular model: scores here are a fixed popularity plus unit-variance noise, whereas real routers have token-dependent logits that move during training and correlate within a sequence. What carries over is the accounting. A checklist that follows it:

| Question | How to measure it | What a bad answer looks like |
|---|---|---|
| What does the buffer cost? | capacity = ceil(T·k/N·c_f), then 1 - T·k/(N·capacity) | A capacity factor above 1.25 on an already balanced router, paying 20% or more in padding |
| Is the router skewed? | Per-step assignment counts per expert; MaxVio = max deviation / fair share | MaxVio above about 0.3 for a sustained period, or a top expert above 2x fair share |
| Is the buffer the fix? | Drop rate at the deployed c_f, plus the top expert's multiple | Busiest expert at 7x fair share with c_f = 2.0: unbounded skew cannot be buffered |
| What is the per-layer spill budget? | 1 - target^(1/L) for your clean-pass target and layer count | Quoting a per-layer spill of 1% for a 60-layer model that needs 90% clean tokens |
| Is the bias step right for the horizon? | Steps = gap/u; compare with total steps available | u = 0.001 on a run of a few hundred steps, where the bias never leaves zero |
| Does this stack drop at all? | Read the kernel: static capacity buffer or variable-size gather | Assuming a capacity factor applies to a model whose paper never mentions one |

Run the first two before a long training job, because both are cheap: the capacity arithmetic is a config parse, and assignment counts are one log line per layer per step. The third is the decision the arithmetic supports: if the busiest expert is at 7x its share, no capacity factor will save the run, and the fix belongs in the router (an auxiliary loss, a bias update, or a routing floor) rather than in the buffer.

For the bias route, two rules from the measurements are worth carrying. Match u to the horizon rather than to a paper's value: the number that works at 227,292 steps is the number that does nothing at 120, and the failure is invisible because the run looks fine while quietly spilling. And expect a residual violation at the optimum rather than zero: the best setting here settled at MaxVio 0.112 against a floor of 0.080 from a router with no skew at all, and 1.8% spill against a floor of 1.3%. A balance target below the multinomial floor is a target that cannot be met, and chasing it with a larger u buys oscillation instead.

## Key takeaways

| Takeaway | Detail |
|---|---|
| Padding and spill are different bills | Factor 1.5 bills 33.3% of slots as zeros at a 256 fair share; a skewed router spills regardless of the factor |
| Capacity is not a substitute for balance | Top expert at 7.4x fair share spilled 16.8% even at factor 2.0, while paying 50% padding |
| The flat-router floor is multinomial, not zero | 256 assignments per expert gave 1.7% spill at factor 1.0, gone by 1.25 |
| Per-layer spill compounds | 1.8% per layer over 60 layers puts 65.5% of tokens on the residual path at least once |
| The bias step is a horizon setting | Gap 1.34 closed in 66 steps at u = 0.02 and 26 at u = 0.05; u = 0.001 needs about 1,340 |
| Too fast oscillates | u = 0.2 never reached the band in 120 steps and spilled 9.6% against 1.8% at the optimum |
| Dropping is an implementation property | Mixtral and DeepSeek-V3 report variable-size routing and no token dropping; Switch reports a capacity buffer and under 1% |
| Active parameters are a routing claim | 37B of 671B comes from activating 8 of 256 routed experts plus the shared one; check k and the shared count |

## References

- Fedus, Zoph and Shazeer, *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity*, JMLR 2022 — https://arxiv.org/abs/2101.03961
- Shazeer et al., *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer*, ICLR 2017 — https://arxiv.org/abs/1701.06538
- Jiang et al., *Mixtral of Experts*, 2024 — https://arxiv.org/abs/2401.04088
- Wang, Gao, Zhao, Sun and Dai, *Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts*, 2024 — https://arxiv.org/abs/2408.15664
- DeepSeek-AI, *DeepSeek-V3 Technical Report*, 2024 — https://arxiv.org/abs/2412.19437

## Related posts

- [Who survives the squeeze: auditing a fixed KV cache budget](/posts/kv-cache-eviction-policy-audit/)
- [The padding tax: what your batch shape actually bills you for](/posts/padding-tax-batch-shape/)
- [What the draft costs: speculative decoding's price list](/posts/speculative-decoding-draft-cost/)
- [Rank is a budget: auditing LoRA adapters](/posts/lora-rank-budget/)
- [The best checkpoint is not the highest score](/posts/best-checkpoint-not-highest-score/)
