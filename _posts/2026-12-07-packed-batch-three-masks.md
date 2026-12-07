---
title: "Three Masks in a Packed Batch: What Your Loss Denominator Actually Trains"
date: 2026-12-07 00:00:00 +0300
categories: [Machine Learning, AI Engineering]
tags: [sequence packing, supervised fine-tuning, loss masking, attention mask, training data, batching]
math: true
image:
  path: /assets/img/cover-packed-batch-three-masks.webp
  alt: "One rail of token cells carrying two documents, with three stacked mask layers above it: a blocked attention triangle, position numbers restarting at the seam, and greyed prompt slots"
---

> **Packing is a data-format decision with a loss hidden inside it.** A packed batch concatenates several training documents into one fixed-width block so that no slot is padding. Three separate masks decide whether that block is equivalent to training the documents one at a time: the attention mask that stops a token seeing into the next document, the position ids that restart at each boundary, and the label mask that decides which slots carry a target. Frameworks expose all three under different names, and the defaults are not uniform. This post measures what each one is worth, and gives you a four-assertion check you can paste into your own collator tests.
{: .prompt-info }

## What packing does to the denominator

Start with the arithmetic, because it sets up everything that follows. Krell and colleagues measured the padding share on common NLP datasets and report that up to 50% of all tokens can be padding, rising to 89% in a case they describe as uncommon but not extreme (GLUE-cola at sequence length 128) [1]. NeMo's documentation makes the same argument from the other end, promising up to 10x in FLOPs and 6x in training time from packed sequences with no change in convergence [5]. The efficiency claim is not in dispute. The question is what the pack does to the number you log as `loss`.

A pack turns a batch of variable-length examples into one long sequence, and every quantity you normally express per example now has to be re-expressed per slot. Three of them matter: how many slots exist, how many slots carry a target, and what you divide the summed cross-entropy by. Those are three different numbers.

Here is that arithmetic run on a synthetic fine-tuning set with a shape most instruction-tuning corpora share: a prompt-heavy front and a short answer, with one example in three carrying a long reasoning trace.

```python
import random

BLOCK = 2048
random.seed(13)

# 400 synthetic SFT examples in two flavours: short answers and long traces.
examples = []
for i in range(400):
    prompt = max(24, min(1000, int(random.gauss(230, 85))))
    if i % 3 == 0:                      # one in three carries a long reasoning trace
        completion = max(200, min(1400, int(random.gauss(640, 190))))
    else:
        completion = max(12, min(300, int(random.gauss(95, 40))))
    examples.append((prompt, completion))

# first-fit-decreasing over the concatenated length
order = sorted(range(len(examples)), key=lambda i: -(examples[i][0] + examples[i][1]))
packs = []                               # [used, [(p, c), ...]]
for i in order:
    p, c = examples[i]
    n = p + c
    for b in packs:
        if b[0] + n <= BLOCK:
            b[0] += n
            b[1].append((p, c))
            break
    else:
        packs.append([n, [(p, c)]])

real = sum(p + c for p, c in examples)
slots = len(packs) * BLOCK
prompt_tokens = sum(p for p, c in examples)
completion_tokens = sum(c for p, c in examples)

print(f"examples                 {len(examples)}")
print(f"real tokens              {real}")
print(f"packs                    {len(packs)} x {BLOCK} = {slots}")
print(f"padding                  {slots-real} token slots ({(slots-real)/slots:.1%})")
lens = [p + c for p, c in examples]
for bs in (4, 16):                      # the same examples, padded instead of packed
    pad = 0
    for s in range(0, len(lens), bs):
        chunk = lens[s : s + bs]
        pad += max(chunk) * len(chunk) - sum(chunk)
    print(f"padded to a batch of {bs:2d}   {pad} pad slots ({pad/(real+pad):.1%} of the batch)")
print(f"prompt tokens            {prompt_tokens} ({prompt_tokens/real:.1%} of real)")
print(f"completion tokens        {completion_tokens} ({completion_tokens/real:.1%} of real)")
print()
print(f"denominator, pack slots           {slots}")
print(f"denominator, full-sequence loss   {real - len(examples)}")
print(f"denominator, completion-only      {completion_tokens}")
print(f"cost of dividing by pack slots    {slots/completion_tokens:.2f}x the supervised count")
print()

shares = sorted(sum(c for p, c in docs) / BLOCK for used, docs in packs)
print(f"per-pack supervised share  min {shares[0]:.1%}  median {shares[len(shares)//2]:.1%}  max {shares[-1]:.1%}")
print(f"spread across packs        {shares[-1]/shares[0]:.1f}x")
print(f"mean docs per pack         {len(examples)/len(packs):.2f}")
```

```text
examples                 400
real tokens              207316
packs                    102 x 2048 = 208896
padding                  1580 token slots (0.8%)
padded to a batch of  4   173284 pad slots (45.5% of the batch)
padded to a batch of 16   264108 pad slots (56.0% of the batch)
prompt tokens            91430 (44.1% of real)
completion tokens        115886 (55.9% of real)

denominator, pack slots           208896
denominator, full-sequence loss   206916
denominator, completion-only      115886
cost of dividing by pack slots    1.80x the supervised count

per-pack supervised share  min 16.8%  median 65.1%  max 88.7%
spread across packs        5.3x
mean docs per pack         3.92
```

Two numbers in that output matter. Padding is 0.8% of slots, so the packer did its job. Padded to the longest example in each batch, the same 400 examples would spend 45.5% of their slots on pad at a batch of four and 56.0% at a batch of sixteen, which brackets the "up to 50%" Krell and colleagues measured on real datasets [1]. But packing removed the padding, not the prompts. Prompts are 44.1% of the real tokens, and under completion-only training they contribute no targets at all. The result is a block where half the slots are supervised and half are context you are paying to forward.

A pack of 2,048 slots holds 1,136 supervised targets on average, and the ratio is not stable across packs. Some packs fill with long traces and reach 88.7% supervised; others fill with short answers and sit at 16.8%. If your loss code divides by block length, the size of the step you take is a function of which examples happened to land in that block.

$$
\mathcal{L}_{\text{step}}=\frac{1}{D}\sum_{i\in S}\ell_i,\qquad
D=\begin{cases}
|S| & \text{supervised targets}\\
N_{\text{slots}} & \text{pack width}
\end{cases}
$$

The numerator is the same in both rows. The denominator differs by 1.80x on average and by up to 5.3x between packs. Nothing in the training log distinguishes the two cases unless you go looking, because the loss curve you plot is the quantity you divided.

## Three masks, three different failures

The masking story is usually told as one thing ("packing with attention masking"). It is three things, and they fail independently.

| Mask | What it prevents | What breaks without it | Where it is set |
|---|---|---|---|
| Attention segments | A query attending to a slot of a different document | Cross-document leakage; the loss falls for the wrong reason and the model learns a join it should not know | Block-diagonal mask, or `cu_seq_lens` in varlen attention |
| Position ids | Absolute or rotary positions running on through the seam | The second document reads as a continuation of the first; the pack is no longer the same problem | `position_ids` restarting at each document |
| Labels | Prompt, padding and seam slots contributing a target | Denominator mismatch; the model trains on questions it was meant to condition on | `-100` outside the completion span |

The first two are structural: they change what the model computes. The third is accounting: it changes what the loss means. A run can have the first two correct and still train the wrong objective, which is why "I turned packing on" is not a verification.

There is a cost argument inside the first row, and it is the reason implementing all this yourself is a bad idea. A dense block-triangular attention mask keeps attention cost at $\big(\sum_i s_i\big)^2$ over a pack of subsequence lengths $s_i$, where the unpadded cost is $\sum_i s_i^2$. The larger the pack, the worse the ratio. NeMo's approach passes cumulative sequence lengths to a varlen attention kernel instead, so attention between documents is never computed and the cost stays at $\sum_i s_i^2$ [5]. If you take one sentence from their documentation, take that one: the pack size you can afford is set by how you mask, not by how much memory you have.

## Testing equivalence instead of trusting the flags

The property worth testing is stronger than "masking is on". Krell et al. show that a packed model can be made mathematically equivalent to the unpacked one, which is what lets a packed run reuse an existing pre-training or fine-tuning recipe without re-tuning [1]. Equivalence gives you a test: take a handful of documents, run each alone, then run the pack, and compare per-document loss.

The code below does that with a one-head attention model small enough to read: 24 tokens of vocabulary, 12 dimensions, causal, one document of 9 tokens and one of 7.

```python
import numpy as np

rng = np.random.default_rng(7)
V, D = 24, 12
E = rng.normal(0, 0.5, (V, D))
P = rng.normal(0, 0.1, (40, D))
Wq, Wk, Wv, Wo = (rng.normal(0, 1 / np.sqrt(D), (D, D)) for _ in range(4))
Wu = rng.normal(0, 1 / np.sqrt(D), (D, V))

doc_a = [3, 7, 11, 5, 19, 2, 8, 13, 6]
doc_b = [17, 4, 9, 21, 10, 1, 16]


def forward(ids, seg, pos):
    """One causal attention head. seg marks which document each slot belongs to."""
    x = E[ids] + P[pos]
    q, k, v = x @ Wq, x @ Wk, x @ Wv
    n = len(ids)
    scores = q @ k.T / np.sqrt(D)
    allowed = np.tril(np.ones((n, n), bool)) & (seg[:, None] == seg[None, :])
    scores = np.where(allowed, scores, -np.inf)
    scores = scores - scores.max(axis=1, keepdims=True)
    A = np.exp(scores)
    A = A / A.sum(axis=1, keepdims=True)
    h = (A @ v) @ Wo + x
    return h @ Wu, A


def ce(logits, targets, ignore=()):
    """Mean cross entropy over positions that predict a target."""
    out = []
    for i in range(len(targets)):
        if i in ignore:
            continue
        z = logits[i] - logits[i].max()
        p = np.exp(z)
        p /= p.sum()
        out.append(-np.log(p[targets[i]]))
    return float(np.mean(out))


def doc_loss(ids):
    logits, _ = forward(np.array(ids), np.zeros(len(ids), int), np.arange(len(ids)))
    return ce(logits, ids[1:])            # position i predicts ids[i+1]


la, lb = doc_loss(doc_a), doc_loss(doc_b)
print(f"unpacked loss      doc A {la:.6f}   doc B {lb:.6f}")

ids = np.array(doc_a + doc_b)
seg = np.array([0] * len(doc_a) + [1] * len(doc_b))
pos_ok = np.array(list(range(len(doc_a))) + list(range(len(doc_b))))
pos_bad = np.arange(len(ids))

# correct: attention blocked across documents, position ids restart per document
logits_ok, _ = forward(ids, seg, pos_ok)
a_ok = ce(logits_ok[: len(doc_a)], doc_a[1:])
b_ok = ce(logits_ok[len(doc_a) :], doc_b[1:])

# broken: causal only, position ids run through the whole pack
logits_bad, attn = forward(ids, np.zeros(len(ids), int), pos_bad)
a_bad = ce(logits_bad[: len(doc_a)], doc_a[1:])
b_bad = ce(logits_bad[len(doc_a) :], doc_b[1:])

# the extra target a pack creates: A's last slot asked to predict B[0]
cross = ce(logits_bad[len(doc_a) - 1 : len(doc_a)], doc_b[:1])

print(f"packed, segment mask on    doc A {a_ok:.6f}   doc B {b_ok:.6f}")
print(f"packed, segment mask off   doc A {a_bad:.6f}   doc B {b_bad:.6f}")
print(f"max |packed_masked - unpacked|  {max(abs(a_ok - la), abs(b_ok - lb)):.2e}")
print(f"loss delta when mask is off     doc A {a_bad - la:+.4f}   doc B {b_bad - lb:+.4f}")
print(f"target invented at the seam      {cross:.4f}")
print()

# the same defect, measured as a distribution shift at the second document's start
probs_clean = np.exp(logits_ok[len(doc_a)] - logits_ok[len(doc_a)].max())
probs_clean /= probs_clean.sum()
probs_leak = np.exp(logits_bad[len(doc_a)] - logits_bad[len(doc_a)].max())
probs_leak /= probs_leak.sum()
tv = 0.5 * np.abs(probs_clean - probs_leak).sum()
print(f"attention rows at B[0] reaching into A: {attn[len(doc_a), :len(doc_a)].sum():.3f} of the mass")
print(f"total-variation distance, clean vs leaked: {tv:.4f}")
print(f"argmax  clean {int(probs_clean.argmax())}   leaked {int(probs_leak.argmax())}")
```

```text
unpacked loss      doc A 2.983941   doc B 3.748846
packed, segment mask on    doc A 2.983941   doc B 3.748846
packed, segment mask off   doc A 2.983941   doc B 3.486019
max |packed_masked - unpacked|  0.00e+00
loss delta when mask is off     doc A +0.0000   doc B -0.2628
target invented at the seam      3.2093

attention rows at B[0] reaching into A: 0.888 of the mass
total-variation distance, clean vs leaked: 0.3504
argmax  clean 8   leaked 21
```

Three readings of that output are worth keeping.

The first is the zero. Packed with segments and reset positions, the per-document loss is bit-identical to the unpacked run (max difference `0.00e+00`). This is not a coincidence of a toy model; it is the equivalence the packing paper sets out to preserve, and it is the reason the check is cheap: you do not need a reference implementation, only the unpacked run you already have.

The second is the sign. When the segment mask is off, document B's loss falls by 0.26 nats. Cross-contamination makes the objective easier, not harder. The model at B's first slot has 0.888 of its attention mass pointed back into document A, so it is predicting a token from a context that will not exist at inference. A run with this bug shows a loss curve that looks better than the clean run, and there is no moment in training where that gets corrected.

The third is the shape of the failure. Document A's loss is unchanged to four decimals in both cases, because causal attention already prevents A's slots from seeing B. Every pack has a first document, and every first document is immune. If your spot check opens a pack and looks at the first example, it passes on a broken collator.

## The seam target that belongs to no document

The label story has a detail that catches people who concatenate ids by hand. Causal language-model loss shifts by one: the target for the logit at slot $i$ is the label at slot $i+1$. Concatenate two documents and you have invented a target at the seam, where the last slot of document A is asked to predict the first token of document B. That target belongs to neither document, and it will be trained on a join that never occurs at inference.

The transformers collator solves it in one line per sequence: the first label of every document is replaced with `separator_id`, which defaults to `-100` [3]. Since labels are what get shifted, that single substitution kills the seam target for the slot before it, and nothing else changes. Positions restart in the same pass, and `return_seq_idx` and `return_flash_attn_kwargs` will hand the boundary metadata to a varlen attention kernel if you ask for it.

One trap sits in the same constructor. RoBERTa-like models with absolute position embeddings begin at `padding_idx + 1`, usually 2, not 0; the documentation states plainly that passing the default 0-based `position_ids` to those models silently shifts every position embedding and degrades outputs [3]. For a decoder-only model this does not apply, but the failure mode is worth naming: a wrong position offset does not raise, it just trains a slightly worse model, and the loss curve still goes down.

## A checker to paste into your collator tests

Between the seam and the position ids there are four properties you can assert on any pack, no reference model needed beyond the unpacked losses you already compute. The harness below implements them against the same toy model and then runs four collator variants through it, three of them deliberately broken.

```python
import numpy as np

rng = np.random.default_rng(7)
V, D = 24, 12
E = rng.normal(0, 0.5, (V, D))
P = rng.normal(0, 0.1, (40, D))
Wq, Wk, Wv, Wo = (rng.normal(0, 1 / np.sqrt(D), (D, D)) for _ in range(4))
Wu = rng.normal(0, 1 / np.sqrt(D), (D, V))

docs = [
    [3, 7, 11, 5, 19, 2, 8, 13, 6],
    [17, 4, 9, 21, 10, 1, 16],
    [12, 6, 20, 14],
    [22, 0, 15, 18, 23, 5, 2, 11, 9, 7, 13],
]


def logits_for(ids, seg, pos):
    x = E[ids] + P[pos]
    q, k, v = x @ Wq, x @ Wk, x @ Wv
    n = len(ids)
    s = q @ k.T / np.sqrt(D)
    allowed = np.tril(np.ones((n, n), bool)) & (seg[:, None] == seg[None, :])
    s = np.where(allowed, s, -np.inf)
    s = s - s.max(axis=1, keepdims=True)
    A = np.exp(s)
    A /= A.sum(axis=1, keepdims=True)
    return ((A @ v) @ Wo + x) @ Wu


def token_ce(logit, target):
    z = logit - logit.max()
    p = np.exp(z) / np.exp(z).sum()
    return float(-np.log(p[target]))


def unpacked_losses():
    out = []
    for d in docs:
        lg = logits_for(np.array(d), np.zeros(len(d), int), np.arange(len(d)))
        out.append(float(np.mean([token_ce(lg[i], d[i + 1]) for i in range(len(d) - 1)])))
    return out


REF = unpacked_losses()


def collate(order, mode):
    ids, seg, pos, start = [], [], [], []
    for k, j in enumerate(order):
        d = docs[j]
        start.append(len(ids))
        ids += d
        seg += [k] * len(d)
        pos += list(range(len(d))) if mode != "global_pos" else list(range(len(ids) - len(d), len(ids)))
    ids = np.array(ids)
    if mode == "no_seg":
        seg = np.zeros(len(ids), int)
    else:
        seg = np.array(seg)
    labels = [-100] * len(ids)
    for s, j in zip(start, order):
        d = docs[j]
        for i in range(1, len(d)):
            labels[s + i] = d[i]
        if mode != "seam_labels":
            labels[s] = -100
        else:
            labels[s] = ids[s]
    return ids, seg, np.array(pos), labels, start


def measure(order, mode):
    ids, seg, pos, labels, start = collate(order, mode)
    lg = logits_for(ids, seg, pos)
    per_doc = []
    for k, s in enumerate(start):
        d = docs[order[k]]
        terms = [token_ce(lg[s + i - 1], labels[s + i]) for i in range(1, len(d)) if labels[s + i] != -100]
        per_doc.append(float(np.mean(terms)))
    seam = [token_ce(lg[s - 1], labels[s]) for s in start[1:] if labels[s] != -100]
    return per_doc, seam, int(pos.max()), max(len(d) for d in docs) - 1


def audit(order, mode):
    per_doc, seam, pmax, longest_pos = measure(order, mode)
    gap = max(abs(a - REF[j]) for a, j in zip(per_doc, order))
    rev = measure(list(reversed(order)), mode)[0][::-1]
    ogap = max(abs(a - b) for a, b in zip(per_doc, rev))
    return gap, seam, {
        "loss invariant": gap < 1e-9,
        "no seam targets": len(seam) == 0,
        "positions restart": pmax <= longest_pos,
        "order invariant": ogap < 1e-9,
    }


print("unpacked reference losses:", " ".join(f"{x:.4f}" for x in REF))
print("targets in the pack:", sum(len(d) - 1 for d in docs))
for mode in ("correct", "no_seg", "global_pos", "seam_labels"):
    gap, seam, checks = audit([0, 1, 2, 3], mode)
    flags = " ".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in checks.items())
    print(f"{mode:12s} gap {gap:.2e}  {flags}")
    if seam:
        print(f"{'':12s} {len(seam)} seam targets, mean loss {np.mean(seam):.4f}")
```

```text
unpacked reference losses: 2.9839 3.7488 3.1741 3.0796
targets in the pack: 27
correct      gap 0.00e+00  loss invariant=PASS no seam targets=PASS positions restart=PASS order invariant=PASS
no_seg       gap 2.58e-01  loss invariant=FAIL no seam targets=PASS positions restart=PASS order invariant=FAIL
global_pos   gap 6.79e-02  loss invariant=FAIL no seam targets=PASS positions restart=FAIL order invariant=FAIL
seam_labels  gap 0.00e+00  loss invariant=PASS no seam targets=FAIL positions restart=PASS order invariant=PASS
             3 seam targets, mean loss 3.4716
```

The four assertions are:

1. **Loss invariant.** Each document's loss inside the pack matches its unpacked loss to 1e-9.
2. **No seam targets.** No label at a document's first slot is supervised.
3. **Positions restart.** The highest position id in the pack does not exceed the longest document.
4. **Order invariant.** Reversing the document order in the pack leaves every document's loss unchanged.

The fourth is the cheapest detector of position-id leakage, and it catches something the first misses in practice. In the `global_pos` row, the pack keeps the segment mask and breaks only the position ids: the loss gap is 0.068, large enough to fail, but on a longer pack with similar document lengths it would be smaller and easier to dismiss. The order check does not depend on magnitude. If a document's loss depends on where in the pack it sits, the pack is not order-invariant, and no amount of tuning makes it so.

The `seam_labels` row shows why the seam needs its own assertion rather than being folded into the loss comparison. Those three extra targets belong to no document, so per-document attribution cannot see them: the row reports a perfect loss gap of `0.00e+00` while carrying three targets at 3.4716 nats each that no document owns. Counting them is the check; comparing losses is not enough.

## What the tooling already does, and where it stops

None of this needs hand-rolling in 2026, and the four stacks a reader is likely to touch draw the boundary in roughly the same place. They own the attention and position plumbing. You own the label span, which is the part that depends on your data.

| Stack | What you turn on | What it covers | What you still own |
|---|---|---|---|
| TRL `SFTTrainer` | `SFTConfig(packing=True)`, `assistant_only_loss=True` | Attention segments, position ids, assistant-span labels | Chat template must carry `{% raw %}{% generation %}{% endraw %}` / `{% raw %}{% endgeneration %}{% endraw %}`; without them there is no assistant span to mask [4] |
| transformers | `DataCollatorWithFlattening(...)` | Concatenation, `separator_id=-100`, per-sequence `position_ids`, optional `cu_seq_lens` | `position_ids_start` for RoBERTa-like models, and the attention path that consumes `seq_idx` [3] |
| Axolotl | `sample_packing: true`, `pad_to_sequence_len: true` | Packing, padding to a constant width, varlen metadata | `pad_to_multiple_of` must match what your kernel wants; `fa_varlen_kwargs_in_collator` moves `cu_seq_lens` derivation into the collator to avoid several host-device syncs per layer [6] |
| NeMo | `packed_sequence=True`, `PackedSequenceSpecs(packed_sequence_size=2048)` | varlen attention via `cu_seq_lens`, so cross-document attention is never computed | Micro batch size must be 1; the global batch has to be reduced by the average number of sequences per pack [5] |

TRL's own docs describe the default that matters most for the denominator: on a prompt-completion dataset the trainer computes loss on completion tokens only unless you set `completion_only_loss=False` [4]. That default is the right one for instruction tuning and it is also the one that makes prompt tokens 44% of your pack without contributing a single target. Worth knowing before you read a loss curve as a measure of answer quality.

One version note, because it dates the feature and the sources disagree: the paper that introduced per-example masking to the transformers collator says the capability landed in version 4.44 in its abstract and 4.43 in its body text [2]. Pin the version you actually run and check the collator's docstring in that install rather than trusting either number.

## How to apply this to your own run

Six steps, in the order that saves the most time.

1. **Count before you pack.** Build the length histogram, pack it offline with first-fit-decreasing, and print the three denominators. If completion-only training puts your supervised share below about a third, the pack is mostly context and your step size will swing with the mix.
2. **Log supervised tokens per step, not just loss.** The count is available in every collator. If it moves 5x between steps, so does the gradient scale under a slot-count denominator.
3. **Assert the four properties once, on a fixed four-document batch.** Compare packed per-document loss to the unpacked run at 1e-9. Fix the batch and keep it in your test suite; a collator change that breaks masking will pass a smoke test and fail this one.
4. **Reverse the order and re-run.** This catches position-id leakage with no reference losses at all, which makes it the assertion to keep when the unpacked baseline is expensive.
5. **Count seam targets.** If any label at a document's first slot is not `-100`, your pack contains joins that no document owns.
6. **Check the attention path, not just the mask.** A dense block-triangular mask raises attention cost from $\sum_i s_i^2$ to $\big(\sum_i s_i\big)^2$ [5]. If you pack to 8,192 tokens and keep the dense mask, you have spent the memory you saved on padding and may not notice until the pack stops fitting.

## Key takeaways

| Claim | Evidence |
|---|---|
| Packing removes padding, not the prompt share of the batch | 0.8% padding, 44.1% prompt tokens in the 400-example pack above |
| A slot-count denominator scales every step by the pack's supervised share | 1.80x average cost, 5.3x spread between packs |
| Correct masks make a pack exactly equal to the unpacked run | per-document loss identical to `0.00e+00` |
| Broken attention masks make the loss look better, not worse | document B's loss falls 0.26 nats with 0.888 of its attention on the previous document |
| The seam target is invisible to per-document loss but not to a label count | 3 targets at 3.4716 nats in a pack that otherwise audits clean |

## References

- Krell, Kosec, Perez and Fitzgibbon, *Efficient Sequence Packing without Cross-contamination* — [arXiv:2107.02027](https://arxiv.org/abs/2107.02027)
- Kundu, Lee, Wynter, Ganti and Mishra, *Enhancing Training Efficiency Using Packing with Flash Attention* — [arXiv:2407.09105](https://arxiv.org/abs/2407.09105)
- transformers, `DataCollatorWithFlattening` — [huggingface.co/docs/transformers/main_classes/data_collator](https://huggingface.co/docs/transformers/main_classes/data_collator)
- TRL, `SFTTrainer` (packing, `assistant_only_loss`, `completion_only_loss`) — [huggingface.co/docs/trl/sft_trainer](https://huggingface.co/docs/trl/sft_trainer)
- NeMo Framework, *Sequence Packing* — [docs.nvidia.com/nemo-framework/user-guide/25.04/sft_peft/packed_sequence.html](https://docs.nvidia.com/nemo-framework/user-guide/25.04/sft_peft/packed_sequence.html)
- Axolotl, configuration reference (`sample_packing`, `pad_to_sequence_len`) — [docs.axolotl.ai/docs/config-reference.html](https://docs.axolotl.ai/docs/config-reference.html)

## Related posts

- [The Padding Tax: What Your Batch Shape Actually Bills You For](/posts/padding-tax-batch-shape/) — the serving-side version of the same arithmetic
- [One Percent of the Mix, Eight Passes of the Corpus](/posts/one-percent-mix-eight-passes/) — what a data weight does to the tokens a model actually reads
- [Chunk Boundary Damage in RAG](/posts/chunk-boundary-damage-rag/) — the retriever-side cost of cutting text in the wrong place
- [Fine-tuning African Language LLMs](/posts/fine-tuning-african-language-llms/) — where prompt-to-answer ratios vary far more than in English corpora
