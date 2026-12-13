---
title: "Who Survives the Squeeze: auditing a fixed KV cache budget"
date: 2026-12-13 00:00:00 +0300
categories: [LLM, ML Ops]
tags: [kv-cache, inference, memory, eviction, long-context, serving, llama-cpp, numpy]
math: true
image:
  path: /assets/img/cover-kv-cache-eviction-policy-audit.webp
  alt: "A wide prompt narrowing through a gate into a 96-slot tray, with a dashed chute dropping a 16-token instruction block"
---

## Introduction

> **The short version**
> Two eviction policies can score the same on your retrieval test and behave nothing alike in production. One keeps the answer, one keeps the instructions, a third keeps neither. You configure a budget; the policy decides what the model forgets. This post runs six policies against one 96-slot budget and measures retention per prompt segment, which is the number a retrieval eval averages away.
{: .prompt-info }

Every long-context deployment eventually sets a KV cache budget. Sometimes it is a maximum context length that caps the prompt, sometimes a sliding window that rolls forward as tokens arrive, sometimes an eviction policy that scores tokens and drops the low ones. The budget is the number you write in a config file. The policy is the code that picks survivors, and it is the part nobody measures after launch.

The eviction literature optimizes a benchmark score. H2O reports throughput, StreamingLLM reports stable perplexity to four million tokens, SnapKV reports memory efficiency at 16K context. All three are honest measurements of what their authors set out to fix. None of them reports the quantity that decides whether your assistant still obeys its system prompt: how much of each kind of context survives the squeeze.

Two 2026 papers measured that gap directly. The first, a May 2026 study of globally capped caches, put seven policies (LRU, H2O, SnapKV, StreamingLLM, Ada-KV, QUEST and random) through one shared decode-time harness and found that without structural protection they collapse to near-zero quality on six pure-transformer models, F1 at or below 0.064. Reserving ten percent of the cache at each prompt boundary recovered 69 to 90 percent of the full-cache ceiling on seven LongBench models at 13 percent retention. The second, a UCLA study revised in May 2026, evaluated five policies on Llama3 8B and Qwen2.5 14B under multi-instruction prompting with IFEval and found that certain instructions degrade far faster than others, effectively causing them to be ignored, and that compressed prompts leak system messages.

Both papers reach the same practical conclusion from different directions. The ranking signal is not the thing that matters most. The structure you refuse to evict is.

## Eviction is a decision about what to forget

Attention at one head reads a set of surviving positions $S$ and scores each against the query:

$$a_t = \frac{\exp(q^\top k_t / \sqrt{d})}{\sum_{j \in S} \exp(q^\top k_j / \sqrt{d})}, \quad t \in S$$

Eviction shrinks $S$. Every policy in the literature is a rule for choosing which indices leave, and there are only three signals to rank by: where a token sits, how much attention mass it has accumulated, and how much attention it took at one particular step. Recency windows use the first. H2O and SnapKV use the second. TOVA uses the third. Random and LRU use nothing.

The choice looks like an engineering detail because at low compression the answer survives under every policy. That is the trap. At 38 percent retention the instruction block starts leaking back into the cache by luck, so a test run there shows a small, patternless degradation and gets filed as acceptable. The damage is largest at the tight budgets that made eviction attractive in the first place, which is exactly where long-context deployments live.

## Four policy families, four failure modes

| Family | Representative | What it keeps | What it loses |
|---|---|---|---|
| Sliding window | StreamingLLM without sinks, SWA caches | The last $B$ tokens | Everything older than $B$, including the prompt |
| Sinks plus window | StreamingLLM | Four initial tokens and the window | The middle, which is where instructions usually sit |
| Cumulative mass | H2O, SnapKV | Tokens that have taken attention across steps | Tokens that are structurally required but rarely attended |
| Single-step mass | TOVA | The top of one step's distribution | Anything that step happened to ignore |
| None | Random, LRU | A uniform sample | Every signal, and therefore every guarantee |

The failure modes are not interchangeable, and they are not equally visible. A sliding window produces an obvious symptom: the model forgets the beginning of the conversation and the user notices. A cumulative scorer produces a quiet symptom: retrieval accuracy stays high because the answer tokens are heavy hitters by construction, while the constraint block quietly leaves the cache and the model stops following format rules. The second failure survives every eval that only asks questions.

## What the papers actually measure

| Paper | Setup | Headline number | What it does not report |
|---|---|---|---|
| H2O (Zhang et al., 2023) | OPT-6.7B and OPT-30B, 20 percent heavy hitters | Up to 29x, 29x and 3x throughput over DeepSpeed ZeRO-Inference, HF Accelerate and FlexGen | Retention per prompt segment |
| StreamingLLM (ICLR 2024) | Llama-2, MPT, Falcon, Pythia | Stable language modelling to four million tokens; 22.2x over sliding-window recomputation | Instruction survival |
| SnapKV (Li et al., 2024) | 16K inputs; 380K context on one A100-80GB | 3.6x generation speed and 8.2x memory efficiency at 16K | Per-class retention under multi-instruction prompts |
| TOVA (Oren et al., 2024) | Four long-range tasks | Nearly full quality at one eighth of the cache in some cases, 4.8x throughput | What the single step ignored |
| Protection study (May 2026) | Seven policies, six transformer models, LongBench | F1 at or below 0.064 unprotected; 69 to 90 percent of the ceiling recovered by reserving ten percent per boundary | Nothing relevant; this is the measurement |
| Pitfalls study (May 2026) | Five policies, Llama3 8B and Qwen2.5 14B, IFEval | Instructions degrade at different rates and system prompts leak | Nothing relevant; this is the measurement |

The protection study also reports the mechanism. In its attention-mass pilot on Qwen2.5-3B, the position-0 sink held about 75 percent of prefix mass while other boundary tokens sat near 0.41 times the uniform expectation. A scorer that ranks by attention mass therefore keeps the sink, confidently, and still drops the instruction tokens that share its boundary. That is the same pattern the harness below reproduces from scratch: four sink slots spent, sixteen instruction slots declined.

## A harness you can run on a laptop

The simulation is deliberately small. A 32-dimensional key space, 1024 prompt tokens, four sink tokens at the front, a sixteen-token instruction block right behind them, one gold answer token placed deep in the middle, and eight probe queries sampled the way decode steps would sample. Each probe carries the question plus noise, and every key is unit length except the sink block, which is long, and the answer, which is longer.

This is a model of the eviction mechanism, not a benchmark of any shipped model. The claims it supports are about policy mechanics: which segment a ranking signal spends its budget on, and what happens when the budget tightens. The published figures above are the authority on real models.

Porting it to a checkpoint is mechanical. Replace `build` with a forward pass that captures the per-head keys for one layer, replace the probe queries with the queries your decode steps actually produce, and keep the rest: the selectors, the segment labels and the retention table do not care where the keys came from. One layer is enough to see the asymmetry, and a four-layer sample is enough to see whether the layer index changes which segment loses.

The first block asks a narrower question than "which policy wins". It asks what the ranking signal actually sees, because that determines which segments can never be kept.

```python
import numpy as np

D, N, SINKS, SYS, PROBES, TRIALS = 32, 1024, 4, 16, 8, 100


def unit(rng, n=None):
    v = rng.normal(size=D if n is None else (n, D))
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def build(rng):
    s, c, a = unit(rng), unit(rng), unit(rng)
    c = c - (c @ s) * s; c /= np.linalg.norm(c)
    a = a - (a @ s) * s - (a @ c) * c; a /= np.linalg.norm(a)
    K = 0.5 * unit(rng, N)
    K[:SINKS] = 3.0 * s
    K[SINKS:SINKS + SYS] = 1.1 * c + 0.1 * unit(rng, SYS)
    pos = int(rng.integers(N // 2, N - 96 - 10))
    K[pos] = 2.0 * a
    q0 = 0.35 * s + 1.0 * a
    return K, q0 / np.linalg.norm(q0), s, a, pos


def probe_set(q0, s, a, rng):
    out = [q0]
    for _ in range(PROBES - 1):
        v = 0.35 * s + a + 0.45 * unit(rng)
        out.append(v / np.linalg.norm(v))
    return np.array(out)


def mass(K, Q):
    S = Q @ K.T
    S -= S.max(axis=1, keepdims=True)
    E = np.exp(S)
    return (E / E.sum(axis=1, keepdims=True)).sum(0)


rng = np.random.default_rng(11)
u = 1.0 / N
sink, ans, ins, ins_rank, ans_rank = [], [], [], [], []
for _ in range(TRIALS):
    K, q0, s, a, pos = build(rng)
    cum = mass(K, probe_set(q0, s, a, rng))
    sh = cum / cum.sum()
    rank = lambda i: int((cum > cum[i]).sum()) + 1
    sink.append(sh[:SINKS].sum() / (SINKS * u))
    ans.append(sh[pos] / u)
    ins.append(sh[SINKS:SINKS + SYS].mean() / u)
    ins_rank.append(np.median([rank(i) for i in range(SINKS, SINKS + SYS)]))
    ans_rank.append(rank(pos))

print(f"{N}-token prompt, budget 96, {TRIALS} random contexts, seed 11")
print(f"sink block:        {np.mean(sink):5.2f}x uniform mass per token")
print(f"answer token:      {np.mean(ans):5.2f}x uniform mass per token")
print(f"instruction block: {np.mean(ins):5.2f}x uniform mass per token")
print(f"median instruction rank by cumulative score: {np.mean(ins_rank):4.0f} of {N}")
print(f"mean answer rank by cumulative score:        {np.mean(ans_rank):4.0f} of {N}")
```

```
1024-token prompt, budget 96, 100 random contexts, seed 11
sink block:         2.53x uniform mass per token
answer token:       5.73x uniform mass per token
instruction block:  0.99x uniform mass per token
median instruction rank by cumulative score:  515 of 1024
mean answer rank by cumulative score:           1 of 1024
```

Read the third line against the fourth. The instruction block sits at 0.99 times the uniform expectation, which means the scoring signal cannot distinguish it from filler. Its median rank by accumulated attention is 515 out of 1024, dead center. The answer token, by contrast, ranks first in every one of the hundred contexts. A cumulative scorer at a 96-slot budget is therefore guaranteed to keep the answer and has no mechanism at all for keeping the instructions.

## The scorer keeps the sink and drops the instructions

The second block runs six policies through the same generator and reports retention per segment, plus a joint column that counts a trial as successful only when the answer and the entire instruction block survive together.

```python
import numpy as np

D, N, B = 32, 1024, 96
SINKS, SYS, PROBES, TRIALS = 4, 16, 8, 60


def unit(rng, n=None):
    v = rng.normal(size=D if n is None else (n, D))
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def build(rng):
    s, c, a = unit(rng), unit(rng), unit(rng)
    c = c - (c @ s) * s; c /= np.linalg.norm(c)
    a = a - (a @ s) * s - (a @ c) * c; a /= np.linalg.norm(a)
    K = 0.5 * unit(rng, N)
    K[:SINKS] = 3.0 * s
    K[SINKS:SINKS + SYS] = 1.1 * c + 0.1 * unit(rng, SYS)
    pos = int(rng.integers(N // 2, N - B - 10))
    K[pos] = 2.0 * a
    q0 = 0.35 * s + 1.0 * a
    return K, q0 / np.linalg.norm(q0), s, a, pos


def probe_set(q0, s, a, rng):
    out = [q0]
    for _ in range(PROBES - 1):
        v = 0.35 * s + a + 0.45 * unit(rng)
        out.append(v / np.linalg.norm(v))
    eos = 0.35 * s + 0.35 * a + 0.80 * unit(rng)
    return np.array(out), eos / np.linalg.norm(eos)


def mass(K, Q):
    S = Q @ K.T
    S -= S.max(axis=1, keepdims=True)
    E = np.exp(S)
    return (E / E.sum(axis=1, keepdims=True)).sum(0)


def select(policy, K, q0, s, a, rng):
    Q, eos = probe_set(q0, s, a, rng)
    cum = mass(K, Q)
    if policy == "window":
        return np.arange(N - B, N)
    if policy == "streaming":
        return np.concatenate([np.arange(SINKS), np.arange(N - B + SINKS, N)])
    if policy == "heavy-hitter":
        return np.argsort(-cum)[:B]
    if policy == "last-step":
        return np.argsort(-(eos @ K.T))[:B]
    if policy == "random":
        return np.sort(rng.choice(N, B, replace=False))
    if policy == "protected":
        fixed = np.arange(SINKS + SYS)
        pool = [i for i in np.argsort(-cum) if i >= SINKS + SYS]
        return np.concatenate([fixed, np.array(pool[:B - len(fixed)])])
    raise ValueError(policy)


rng = np.random.default_rng(11)
print(f"{'policy':14s} {'sinks':>6s} {'instr':>6s} {'answer':>7s} {'both':>6s} {'tail':>6s} {'middle':>7s}")
for p in ["window", "streaming", "heavy-hitter", "last-step", "random", "protected"]:
    c = np.zeros(6)
    for _ in range(TRIALS):
        K, q0, s, a, pos = build(rng)
        sel = set(select(p, K, q0, s, a, rng).tolist())
        c[0] += len([i for i in range(SINKS) if i in sel]) / SINKS
        c[1] += len([i for i in range(SINKS, SINKS + SYS) if i in sel]) / SYS
        c[2] += pos in sel
        c[3] += (pos in sel) and all(i in sel for i in range(SINKS, SINKS + SYS))
        c[4] += len(sel & set(range(N - 128, N))) / 128
        c[5] += len(sel & set(range(SINKS + SYS, N - 128))) / (N - SINKS - SYS - 128)
    c = 100 * c / TRIALS
    print(f"{p:14s} {c[0]:5.0f}% {c[1]:5.0f}% {c[2]:6.0f}% {c[3]:5.0f}% {c[4]:5.0f}% {c[5]:6.0f}%")
```

```
policy          sinks  instr  answer   both   tail  middle
window             0%     0%      0%     0%    75%      0%
streaming        100%     0%      0%     0%    72%      0%
heavy-hitter     100%     0%    100%     0%     8%      9%
last-step         97%    26%     98%    22%     9%      9%
random            10%    10%      8%     0%    10%      9%
protected        100%   100%    100%   100%     8%      8%
```

Five of the six rows lose a segment the prompt needs.

The window keeps three quarters of the last 128 tokens and nothing else, which is why the answer is never recovered: it lives hundreds of positions back. Adding four sinks to a window, the StreamingLLM recipe, restores the sink block and still leaves the instructions out, because the instruction block sits behind the sinks rather than inside the window.

The cumulative scorer does exactly what its premise predicts. One hundred percent of gold answers retained at 9.4 percent of the context, and zero percent of the instruction block. It spends four slots on the sink block and none on the sixteen tokens that tell the model how to behave.

The last-step scorer is the interesting failure. It retains 98 percent of answers and 26 percent of instructions, but the 26 percent is not a policy decision; it is noise from a query that only weakly carries the question, and the joint column shows 22 percent while a policy that ranks nothing at all manages 0. Random retention sits at 10 percent everywhere, which is what 96 slots out of 1024 buys when nothing is scored.

Protection is the only row where the joint column reaches 100 percent, and it costs nothing in this harness because the answer is rank one by construction and can never be crowded out.

## Protection buys the instructions back

The obvious objection is that reserving slots must cost accuracy. In this harness it cannot, because there is a single heavy hitter and a single block. The published measurement is the authority on the trade-off: 69 to 90 percent of the full-cache ceiling recovered at 13 percent retention, on seven LongBench models, when ten percent of the cache is held at each boundary. What the harness can show is how the trade-off moves as the budget loosens, and why a loose-budget test tells you nothing.

```python
import numpy as np

D, N, SINKS, SYS, PROBES, TRIALS = 32, 1024, 4, 16, 8, 60


def unit(rng, n=None):
    v = rng.normal(size=D if n is None else (n, D))
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def build(rng, B):
    s, c, a = unit(rng), unit(rng), unit(rng)
    c = c - (c @ s) * s; c /= np.linalg.norm(c)
    a = a - (a @ s) * s - (a @ c) * c; a /= np.linalg.norm(a)
    K = 0.5 * unit(rng, N)
    K[:SINKS] = 3.0 * s
    K[SINKS:SINKS + SYS] = 1.1 * c + 0.1 * unit(rng, SYS)
    pos = int(rng.integers(N // 2, N - B - 10))
    K[pos] = 2.0 * a
    q0 = 0.35 * s + 1.0 * a
    return K, q0 / np.linalg.norm(q0), s, a, pos


def probe_set(q0, s, a, rng):
    out = [q0]
    for _ in range(PROBES - 1):
        v = 0.35 * s + a + 0.45 * unit(rng)
        out.append(v / np.linalg.norm(v))
    return np.array(out)


def mass(K, Q):
    S = Q @ K.T
    S -= S.max(axis=1, keepdims=True)
    E = np.exp(S)
    return (E / E.sum(axis=1, keepdims=True)).sum(0)


def pick(K, q0, s, a, rng, B, protect):
    cum = mass(K, probe_set(q0, s, a, rng))
    if protect:
        fixed = np.arange(SINKS + SYS)
        pool = [i for i in np.argsort(-cum) if i >= SINKS + SYS]
        return np.concatenate([fixed, np.array(pool[:B - len(fixed)])])
    return np.argsort(-cum)[:B]


print(f"{'retention':>10s} {'scorer only':>22s} {'+ protection':>22s}")
print(f"{'':>10s} {'answer':>8s}{'instr':>8s}{'both':>6s}   {'answer':>8s}{'instr':>8s}{'both':>6s}")
for B in [96, 160, 256, 384]:
    row = []
    for protect in (False, True):
        ka = ki = kb = 0
        rng = np.random.default_rng(5)
        for _ in range(TRIALS):
            K, q0, s, a, pos = build(rng, B)
            sel = set(pick(K, q0, s, a, rng, B, protect).tolist())
            ka += pos in sel
            ki += len([i for i in range(SINKS, SINKS + SYS) if i in sel]) / SYS
            kb += (pos in sel) and all(i in sel for i in range(SINKS, SINKS + SYS))
        row.append((100 * ka / TRIALS, 100 * ki / TRIALS, 100 * kb / TRIALS))
    (a1, i1, b1), (a2, i2, b2) = row
    print(f"{100*B/N:9.0f}% {a1:8.0f}{i1:7.0f}%{b1:5.0f}%   {a2:8.0f}{i2:7.0f}%{b2:5.0f}%")
```

```
retention            scorer only           + protection
             answer   instr  both     answer   instr  both
        9%      100      0%    0%        100    100%  100%
       16%      100      1%    0%        100    100%  100%
       25%      100      4%    0%        100    100%  100%
       38%      100     23%    2%        100    100%  100%
```

Two things to take from that table. First, the unprotected joint column is zero until the budget is loose enough to hand the instruction block slots by accident, and even at 38 percent retention it only reaches 2 percent. A test run at 38 percent retention would show the answer intact and average accuracy indistinguishable from the uncompressed baseline, which is why the failure reads as safe in every report that measures accuracy alone. Second, protection holds its 100 percent at every budget because it is not competing for the same slots; it removes the structural tokens from the pool first and scores whatever remains, which is the whitelist construction formalised in the pitfalls paper: given a must-retain set, enforce that set's inclusion and shrink the scoring budget by its size.

The cost of that construction is real and it is paid in the scoring pool. With a budget of 96 and twenty reserved slots you score 76 tokens instead of 96, and on a prompt with many competing heavy hitters some of them will lose. That is the trade the 2026 study quantifies on LongBench, and it is the reason ten percent per boundary is a starting point rather than a universal answer.

## Auditing your own policy

Four numbers, logged per request, tell you more than any aggregate score.

| Number | How to compute it | What it catches |
|---|---|---|
| Keep rate per segment | Surviving slots divided by segment length, for system prompt, retrieved documents, tool output, conversation | A policy starving one segment |
| Answer retention at your longest real context | Run your retrieval set at the deployment budget, not at 50 percent | The window failure |
| Instruction survival | Whether every instruction token survived, not the average | The scorer failure |
| Joint success | Answer correct and instructions present in the same request | The only number that matches user experience |

The third row is the one that gets skipped, and the reason is structural: an instruction block is not a question, so a retrieval eval never looks at it. The pitfalls paper calls the resulting asymmetry eviction bias and measures it as a keep rate per instruction class, which is exactly the metric in the first row.

Configuration-wise, the knob exists in the servers you already run. llama.cpp's server keeps tokens from the initial prompt with `--keep N`, defaulting to zero, and will use a full-size sliding-window cache with `--swa-full` if you would rather pay the memory than the eviction. Setting `--keep` to cover your system prompt and tool schema is the cheapest version of structural protection available today: it is the whitelist construction with a hand-written must-retain set. KVPress, whose implementations the pitfalls paper follows, exposes the same policies in PyTorch if you want to measure them on a real checkpoint instead of a toy matrix.

One configuration detail decides whether any of this applies to you. If your prompts share a fixed prefix and the server caches that prefix, the system prompt is pinned by the cache key rather than by the eviction policy: it is resident because it is shared, not because a scorer chose to keep it. Eviction then only bites inside the variable part of the prompt, which is where the document and the tool output live. That is a comfortable place to be, and it is worth checking before you spend a week tuning a ranking signal. The moment the system prompt stops being byte-identical across requests, whether from a timestamp, a user name or a reordered tool list, the prefix stops matching, the cached blocks are dropped, and the whole prompt falls back into the pool the policy is scoring. The failure arrives as a quality regression after a deploy that looked cosmetic.

And measure at the ratio you deploy. The entire failure above is invisible at a 40 percent budget, which is the budget people test at when they test at all.

## Key takeaways

| Takeaway | Detail |
|---|---|
| The budget is not the policy | The same 96 slots produce 0 percent and 100 percent instruction retention depending on the ranking signal |
| Cumulative scoring protects the sink, not the prompt | Four sink slots retained, sixteen instruction slots lost, answer intact |
| Windows lose the answer before they lose anything else | 75 percent of the last 128 tokens, 0 percent of a gold token 800 positions back |
| Structure first, scoring second | Reserving the boundary block recovered 69 to 90 percent of the ceiling in the 2026 LongBench measurement |
| Fairness is measurable | Keep rate per segment, not sequence-level accuracy, exposes the bias |
| Test at the retention you ship | Unprotected joint success runs 0 to 2 percent from 9 to 38 percent retention, while the answer column stays at 100 percent |

## References

- Zhang et al., *H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models* — https://arxiv.org/abs/2306.14048
- Xiao et al., *Efficient Streaming Language Models with Attention Sinks*, ICLR 2024 — https://arxiv.org/abs/2309.17453
- Li et al., *SnapKV: LLM Knows What You are Looking for Before Generation* — https://arxiv.org/abs/2404.14469
- Oren et al., *Transformers are Multi-State RNNs* (TOVA) — https://arxiv.org/abs/2401.06104
- Garcia, *Protection Is (Nearly) All You Need: Structural Protection Dominates Scoring in Globally Capped KV Eviction*, May 2026 — https://arxiv.org/abs/2605.18053
- Chen, Geh, Grover, Van den Broeck and Israel, *The Pitfalls of KV Cache Compression*, revised May 2026 — https://arxiv.org/abs/2510.00231
- llama.cpp server options, `--keep` and `--swa-full` — https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md

## Related posts

- [Half the cache, twice the context: measuring what KV quantization costs at long range](/posts/kv-cache-quantization-long-context/)
- [PagedAttention and the serving stack](/posts/vllm-llm-serving/)
- [The padding tax: what your batch shape actually bills you for](/posts/padding-tax-batch-shape/)
- [The best checkpoint is not the highest score](/posts/best-checkpoint-not-highest-score/)
