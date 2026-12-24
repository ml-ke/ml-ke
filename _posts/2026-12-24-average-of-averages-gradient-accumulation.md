---
title: "The Average of Averages Is Not the Mean: what gradient accumulation did to a token loss"
date: 2026-12-24 00:00:00 +0300
categories: [Machine Learning, AI Engineering]
tags: [gradient accumulation, loss normalization, training, transformers, causal LM, numpy, mlops]
math: true
image:
  path: /assets/img/cover-average-of-averages-gradient-accumulation.webp
  alt: "Four unequal micro-batch bars given equal quarter weights beside the token shares they should carry"
---

## The average of averages is not the mean

> **The promise and the denominator**
> Split a batch that will not fit into G micro-batches, average the G losses, take one optimizer step. The update is supposed to equal the update a single large batch would have produced. It equals it only when the micro-batches hold the same number of tokens.
{: .prompt-info }

Gradient accumulation is how a large effective batch is bought on one small GPU. The arithmetic looks like school statistics: average the parts and you have averaged the whole. With a token-level loss the whole has a denominator, and averaging the parts drops it.

For causal language modelling that loss is the mean cross-entropy over non-padding tokens. Its size depends on how many tokens each micro-batch contributed, so the per-micro-batch means are averages of different quantities and cannot simply be averaged again. Hugging Face's `transformers` Trainer shipped that mistake in its default loss path. It was reported publicly on 16 October 2024, fixed in pull request #34191, and shipped in 4.46.0, which reached PyPI on 24 October 2024.

What follows rebuilds the arithmetic in numpy, measures how far the wrong average moves the gradient, and lists what to check in your own loop now that the library is fixed.

## Two averages of the same numbers

Fix an accumulation window of G micro-batches, micro-batch $i$ holding $n_i$ tokens with per-token loss $\ell_t$. The objective the optimizer should descend is

$$\mathcal{L} = \frac{\sum_{i=1}^{G} \sum_{t \in b_i} \ell_t}{\sum_{i=1}^{G} n_i}$$

The path that averages per-batch means computes

$$\hat{\mathcal{L}} = \frac{1}{G} \sum_{i=1}^{G} \frac{1}{n_i} \sum_{t \in b_i} \ell_t$$

Every micro-batch carries weight $1/G$ whatever its token count. The two expressions coincide when all $n_i$ are equal, and only then. Hugging Face's write-up states the rule plainly:

> "For gradient accumulation across token-level tasks like causal LM training, the correct loss should be computed by the total loss across all batches in a gradient accumulation step divided by the total number of all non padding tokens in those batches. This is not the same as the average of the per-batch loss values."

Unsloth, who reproduced the bug with the original reporter, derived the size of the mistake: summing G per-partition means gives a total G times too large, because each partition divided by its own mean length, and the denominator has to be pinned before the backward pass rather than after it. Their test with the normalisation removed entirely restored matching loss curves, which is what identified the denominator as the culprit.

The report itself is worth reading for its shape. A finetuning user, credited in Hugging Face's post as bnjmn_marie, noticed that turning gradient accumulation on changed the loss of a run that was otherwise identical, and Unsloth reproduced it within a day. That is the comparison that finds this class of bug: two configurations that should be the same experiment. A unit test that checks a training step for shape, dtype and loss being finite will pass over a wrong denominator, because nothing about the tensors is malformed. Only the scalar the loss was divided by is wrong.

## The weights, printed

Block 1 does that arithmetic on one window of four micro-batches holding 512, 48, 300 and 12 tokens.

```python
import numpy as np

# one accumulation window: four micro-batches with unequal token counts
tokens = np.array([512, 48, 300, 12])
rng = np.random.default_rng(7)
mean_loss = rng.uniform(1.2, 3.0, size=len(tokens))   # per-token mean loss of each micro-batch

naive = mean_loss.mean()                              # mean of means, then divided by G
correct = (mean_loss * tokens).sum() / tokens.sum()    # sum of losses over sum of tokens
weight_naive = np.full(len(tokens), 1 / len(tokens))
weight_true = tokens / tokens.sum()

print(f"{'batch':>5}  {'tokens':>6}  {'mean loss':>9}  {'naive w':>7}  {'token share':>11}  {'ratio':>6}")
for i, (n, l, wn, wt) in enumerate(zip(tokens, mean_loss, weight_naive, weight_true)):
    print(f"{i:>5}  {n:>6}  {l:>9.4f}  {wn:>7.3f}  {wt:>11.4f}  {wn / wt:>6.2f}")

print(f"\ntotal tokens {tokens.sum()}")
print(f"naive (mean of means)   {naive:.6f}")
print(f"correct (tokens pooled) {correct:.6f}")
print(f"naive is off by {(naive - correct) / correct * 100:+.2f}%")

# the same window with equal token counts: the two agree exactly
flat = np.full(len(tokens), tokens.sum() / len(tokens))
print(f"equal-size window, gap: {abs(naive - (mean_loss * flat).sum() / flat.sum()):.2e}")
```

```text
batch  tokens  mean loss  naive w  token share   ratio
    0     512     2.3252    0.250       0.5872    0.43
    1      48     2.8150    0.250       0.0550    4.54
    2     300     2.5962    0.250       0.3440    0.73
    3      12     1.6054    0.250       0.0138   18.17

total tokens 872
naive (mean of means)   2.335441
correct (tokens pooled) 2.435484
naive is off by -4.11%
equal-size window, gap: 4.44e-16
```

The ratio column is the naive weight over the token share. The 512-token micro-batch should carry 58.7% of the window and carries 25%; the 12-token batch should carry 1.4% and carries 25%, an 18.17x overstatement. Because the short batch in this draw happens to be the easy one (loss 1.6054 against 2.8150 for the 48-token batch), the wrong average lands 4.11% below the pooled loss. In a longer window of short, easy examples the bias would compound instead of partly cancelling.

The last line is the reason the bug survived: with equal token counts the gap between the two paths is 4.44e-16, which is float noise. On fixed-length data there is nothing to see, and most of the test fixtures anyone writes are fixed-length.

## The same error at the gradient

A loss discrepancy is easy to dismiss as an accounting quirk. Block 2 pushes it into parameters: a four-class softmax classifier over six features, one micro-batch per class, so the four micro-batches hold 80, 300, 900 and 3000 tokens, a 37.5x spread.

```python
import numpy as np

D, C = 6, 4
counts = [80, 300, 900, 3000]            # tokens per micro-batch, one class each
rng = np.random.default_rng(11)

X = np.vstack([rng.normal(loc=c * 0.6, scale=1.0, size=(n, D))
               for c, n in enumerate(counts)])
y = np.concatenate([np.full(n, c) for c, n in enumerate(counts)])
W = np.zeros((C, D))


def ce_sum(idx):
    """Sum of token cross-entropies on idx, and its gradient with respect to W."""
    xb, yb = X[idx], y[idx]
    z = xb @ W.T
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    grad = (p - np.eye(C)[yb]).T @ xb          # d(sum loss)/dW
    return grad


total = len(y)
bounds = np.cumsum([0] + counts)
shards = [np.arange(bounds[i], bounds[i + 1]) for i in range(len(counts))]
g_full = ce_sum(np.arange(total)) / total                       # token-normalised truth

g_naive = sum(ce_sum(s) / len(s) for s in shards) / len(shards)   # per-batch mean, then /G
g_tok = sum(ce_sum(s) for s in shards) / total                   # sum, then one division

rel = lambda g: np.linalg.norm(g - g_full) / np.linalg.norm(g_full)
print(f"tokens per micro-batch {counts}, ratio {max(counts) / min(counts):.1f}x, steps {len(shards)}")
print(f"relative gradient error, mean of means : {rel(g_naive):.4f}")
print(f"relative gradient error, tokens pooled : {rel(g_tok):.2e}")

perm = rng.permutation(total).reshape(4, -1)                      # equal-size control
g_even = sum(ce_sum(s) / len(s) for s in perm) / 4
print(f"relative gradient error, equal shards  : {rel(g_even):.2e}")
```

```text
tokens per micro-batch [80, 300, 900, 3000], ratio 37.5x, steps 4
relative gradient error, mean of means : 0.7366
relative gradient error, tokens pooled : 1.10e-15
relative gradient error, equal shards  : 1.41e-15
```

The mean-of-means gradient differs from the true gradient by 74% of the true gradient's norm. That is one update out of however many thousand, but the error is systematic rather than random: it always over-weights the short micro-batch, so it does not average away. Both correct normalisations land at 1e-15, which is what a float64 arithmetic difference should look like.

## What makes the shards unequal

In a shuffled stream the micro-batches come out roughly the same size and the error is small. In a length-grouped stream they do not. Block 3 builds 1,200 examples with log-normal token counts, sorts them ascending as a length-grouped sampler would, and shards the sorted stream into G groups of equal example count. The pool is 133,083 tokens, the longest example 2,498 tokens, the shortest 4.

```python
import numpy as np

D, C = 6, 4
rng = np.random.default_rng(11)

# a training stream: log-normal sequence lengths, as real chat data has
lengths = np.clip(rng.lognormal(mean=4.2, sigma=1.0, size=1200).astype(int), 4, 4096)
order = np.argsort(lengths)                      # a length-grouped sampler
labels_of = np.digitize(lengths, np.quantile(lengths, [0.25, 0.5, 0.75]))

tokens_X = np.vstack([rng.normal(loc=c * 0.6, scale=1.0, size=(lengths[i], D))
                      for i, c in enumerate(labels_of)])
tokens_y = np.concatenate([np.full(lengths[i], labels_of[i]) for i in range(len(lengths))])
W = np.zeros((C, D))
total = len(tokens_y)


def ce_sum(idx):
    xb, yb = tokens_X[idx], tokens_y[idx]
    z = xb @ W.T
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    return (p - np.eye(C)[yb]).T @ xb


g_full = ce_sum(np.arange(total)) / total
norm = np.linalg.norm(g_full)
starts = np.concatenate([[0], np.cumsum(lengths[order])[:-1]])
ends = starts + lengths[order]


def shard_error(G, shuffle, seed=2026):
    order_idx = (np.random.default_rng(seed).permutation(len(lengths))
                 if shuffle else np.arange(len(lengths)))
    g_sum, sizes = 0.0, []
    for grp in np.array_split(order_idx, G):
        tok = np.concatenate([np.arange(starts[i], ends[i]) for i in grp])
        sizes.append(len(tok))
        g_sum = g_sum + ce_sum(tok) / len(tok)
    return np.linalg.norm(g_sum / G - g_full) / norm, max(sizes) / min(sizes)


print(f"{'G':>3}  {'sorted error':>13}  {'size ratio':>10}  {'shuffled error':>15}")
for G in (1, 2, 4, 8, 16, 32):
    es, rs = shard_error(G, shuffle=False)
    er, _ = shard_error(G, shuffle=True)
    print(f"{G:>3}  {es:>13.4f}  {rs:>9.1f}x  {er:>15.2e}")
print(f"\ntotal tokens {total}, longest example {lengths.max()}, shortest {lengths.min()}")
```

```text
  G   sorted error  size ratio   shuffled error
  1         0.0000        1.0x         6.78e-16
  2         0.0628        5.3x         1.30e-03
  4         0.0975       13.9x         1.40e-03
  8         0.0651       29.7x         2.11e-03
 16         0.0515       55.7x         5.37e-03
 32         0.0474       98.7x         6.92e-03

total tokens 133083, longest example 2498, shortest 4
```

Sorted sharding holds the gradient error between 4.7% and 9.8% at every G above 1. Shuffling keeps it between 0.13% and 0.69%, rising with G as the random size differences grow. The size ratio itself climbs from 5.3x to 98.7x while the error does not track it: what sets the error is how unequal the shard token counts are inside one window, and a weight error of that kind is the same size at G=2 as at G=32.

The sampler choice is therefore part of the loss function. Hugging Face's `TrainingArguments` exposes `train_sampling_strategy`, whose `group_by_length` mode uses a `LengthGroupedSampler` "to group samples of roughly the same length together (to minimize padding and be more efficient)". A newer `batch_rebalance` mode uses a `BatchRebalanceSampler` to "balance padded-token cost across devices and gradient-accumulation steps within each effective batch, reducing padding waste and peak memory vs `group_by_length`". That second property is the condition this arithmetic wants: if the token cost is balanced across the accumulation steps, the average of means is close to the pooled mean. Length grouping optimises padding, not token balance.

## The bias that survives a shuffle

Shuffling makes the error small, and small is not the same as absent. Write the naive weight of a shard as its token share times a factor. With $N$ tokens in the window and $G$ shards, the naive weight is $1/G$ and the token share is $n_i/N$, so the factor on shard $i$ is

$$\frac{n_i}{N} \cdot \frac{N}{G n_i} = \frac{\bar{n}}{n_i}$$

By Jensen's inequality $E[1/n_i] \geq 1/E[n_i] = 1/\bar{n}$, with equality only when every shard holds the same count, so the factors average above 1. Since the naive weights must still sum to 1, that excess is paid for by the large shards being underweighted by the same total. The gap is second-order in the size variance, which is why it is small at G=2 and grows with G. Block 4 measures the gap on a random stream of 1,200 log-normal lengths.

```python
import numpy as np

rng = np.random.default_rng(2026)
lengths = np.clip(rng.lognormal(mean=4.2, sigma=1.0, size=1200).astype(int), 4, 4096)
total = lengths.sum()

print(f"{'G':>3}  {'mean n_bar/n_i':>15}  {'excess':>10}  {'worst shard':>12}")
for G in (2, 4, 8, 16, 32):
    shard_tokens = np.array([lengths[i].sum() for i in np.array_split(range(len(lengths)), G)])
    ratio = (total / G) / shard_tokens          # naive weight over token share, per shard
    print(f"{G:>3}  {ratio.mean():>15.5f}  {ratio.mean() - 1:>10.5f}  {ratio.max():>12.2f}")
print(f"\nshard size spread at G=32: "
      f"{(shard_tokens.max() / shard_tokens.min()):.1f}x, order of shards is random")
```

```text
G   mean n_bar/n_i      excess   worst shard
  2          1.01193     0.01193          1.12
  4          1.02015     0.02015          1.26
  8          1.02249     0.02249          1.35
 16          1.03121     0.03121          1.42
 32          1.07696     0.07696          1.73

shard size spread at G=32: 2.9x, order of shards is random
```

At G=32 a random split of this stream over-weights the average shard by 7.7% relative to its token share, and the worst shard by 73%. The gradient error in block 3 was much smaller than that for the same reason it is smaller than a scale factor: the excess and the deficit sit on different shards and partly cancel in the sum. Two conclusions follow. Shuffling controls the damage rather than removing it, and a sampler that sorts by length removes the cancellation along with the shuffle, which is how a 7.7% average weight error becomes the 4.7% to 9.8% gradient error the previous table measured.

## What the library does now

The patch changed three things. The causal-LM loss became `ForCausalLMLoss(logits, labels, vocab_size, **kwargs)`, dropping `reduction="mean"` in favour of `reduction="sum"` followed by a division by `num_items`, popped from the keyword arguments. The Trainer learned to compute that number before the window runs. And the denominator for a causal LM is the count of shifted labels.

The docs for the current API spell the contract out. Pass `num_items_in_batch` into a custom `compute_loss` and Trainer divides the loss by the number of prediction targets across all mini-batches. Without it, "Trainer divides loss by `gradient_accumulation_steps`". For causal LMs, `num_items_in_batch` counts `labels[..., 1:]`, because the shift leaves position 0 of every sequence without a target; when a data collator supplies `shift_labels` directly, such as a padding-free collator, Trainer counts over that tensor instead.

| What your `compute_loss` returns | What Trainer does with it | How to declare it |
| --- | --- | --- |
| a per-batch mean | divides by `gradient_accumulation_steps` | `loss_is_scaled_for_ga = False` |
| a sum already divided by `num_items_in_batch` | nothing further | `loss_is_scaled_for_ga = True` |

Determining the denominator is the awkward part, and it is why the fix needed a Trainer change rather than a one-line loss change. You cannot normalise the first micro-batch correctly without knowing how many tokens the other G-1 micro-batches will contribute, so the window has to be read before the backward passes begin. Zach Mueller's walkthrough of the trainer-side fix implements it by prefetching `gradient_accumulation_steps` batches, summing `(labels != -100).sum()` over all of them, and passing that total to the loss for each. His loop also handles the tail: the last window of an epoch holds `len(dataloader) % gradient_accumulation_steps` batches, and the count must be the remainder rather than G.

The consequences were measured at the weight level rather than the loss level by Unsloth, who trained LoRA adapters across a sweep from batch size 1 with 16 accumulation steps to batch size 16 with 1. Against the full-batch run, the L2 norm difference ran from 0.0196 to 0.0286 with an inherent accumulation floor of 0.0068 from float addition, and their fixed path cut the error by over a magnitude. The floor is real and worth remembering: even a correct implementation is not bit-identical to a full batch, so any test of it needs a tolerance, not an equality.

If you are pinned below 4.46.0 there is no `num_items_in_batch` to pass, which leaves two options. Upgrade, or take the loss out of the model, reduce it with `sum`, and normalise once per window yourself. Unsloth shipped the second option as a patched training loop, and a patch posted in the pull request thread guards on the version and warns on anything older than 4.46.0 because of the accumulation issue. Both are honest ways to hold the line, and both need the denominator counted before the backward passes start.

There is also a reason to prefer a real larger batch when it fits. The docs say gradient accumulation should be used only when a larger batch does not fit in memory, and that "it doesn't improve throughput over training with a true large batch". Buying batch size with it is a memory trade, not a speed one.

## The count that survives the fix

The second trap is counting positions instead of targets. Block 5 pads three sequences of 5, 9 and 2 labels into a 3x9 tensor with `-100` as the ignore value and counts both ways.

```python
import numpy as np

PAD = -100
lengths = [5, 9, 2]                      # three sequences, padded to the longest
T = max(lengths)
labels = np.full((len(lengths), T), PAD)
for i, L in enumerate(lengths):
    labels[i, :L] = np.arange(1, L + 1)

positions = int((labels != PAD).sum())            # non-ignored positions
shifted = int((labels[:, 1:] != PAD).sum())        # non-ignored prediction targets
ignored_first = int((labels[:, 0] != PAD).sum())   # first position never a target

print(f"labels shape {labels.shape}")
print(f"non-ignored positions        {positions}")
print(f"non-ignored shifted targets  {shifted}")
print(f"lost to the causal shift     {positions - shifted}  (one per sequence: {ignored_first})")
print(f"denominator error if you count positions: {positions / shifted:.4f}x  "
      f"-> loss scaled by {shifted / positions:.4f}")
```

```text
labels shape (3, 9)
non-ignored positions        16
non-ignored shifted targets  13
lost to the causal shift     3  (one per sequence: 3)
denominator error if you count positions: 1.2308x  -> loss scaled by 0.8125
```

Three targets vanish to the shift, one per sequence, so counting positions gives a denominator 1.2308 times too large and a loss scaled by 0.8125. With batch size 1 the error is one token in a few hundred and easy to miss in a loss curve; with short sequences it is not. This is the reason the docs describe the count in terms of shifted labels rather than labels.

Mueller's post shows a second version of the same class of mistake, one that no library flag fixes: a per-token `reduction="mean"` assumes the same number of labels arrives at every step. Take labels `[[0], [0,1], [0,1,2], [0,1,2,3]]` split into two micro-batches. The first holds two sequences of average length 0.75 and the second two of average length 3.5. Neither batch mean is an estimate of anything stable, because the number of labels per batch is not constant.

## Which unit are you averaging

The arithmetic here is not a library bug so much as a definition that has to be chosen. Three sensible objectives exist for the same data, and each one has a different correct normalisation.

| Objective | Averaged over | Correct accumulation |
| --- | --- | --- |
| token-level loss | every non-padding target | sum of losses over sum of targets |
| example-level loss | every sequence, each sequence weighted once | sum of per-sequence losses over sequences |
| batch-level loss | every micro-batch | mean of batch means, which is what the old path computed |

The old path was a batch-level estimator applied to a token-level loss. It is the correct answer to a question nobody asked. If your loss is already a per-sequence average, equal weighting per micro-batch is right as long as every micro-batch holds the same number of sequences; if it holds variable numbers, the same argument reappears one level up and you need a sequence count in the denominator. Writing down which unit the average is over is the whole fix.

It also explains why the bug was not caught by a loss-curve check. The training loss the Trainer reported was computed with the same wrong denominator as the gradients, so it agreed with itself. The comparison that catches it is between an accumulated run and a full-batch run of identical tokens, which is what the original reporter did and what block 2 does in miniature. The repository's pull-request checklist asks contributors to run `make test-convergence` before a modelling change is merged, which is the same idea at scale: token-level equality between two training configurations that should be equivalent.

## How to apply this in your own loop

1. Divide by tokens once, at the end of the window. Accumulate gradients from a sum-reduced cross-entropy, then divide by the window's target count. Do not divide by `gradient_accumulation_steps` for a token-level loss.
2. Compute the denominator before the backward passes. That means prefetching the G batches of the window, or letting the Trainer pass `num_items_in_batch` into your `compute_loss`.
3. Count targets, not positions. Use `labels[..., 1:]` for a causal LM, `ignore_index=-100` for padding, and if your collator already produces `shift_labels`, let Trainer count over that tensor.
4. Handle the partial window. The last window of an epoch holds fewer than G batches; its denominator is the remainder, and its reduced micro-batch count has to be matched by the divisor.
5. Log the token count per micro-batch. If the counts inside one window differ by more than about 2x, the two normalisers give different answers and the token-pooled one is the one you want.
6. Assert it once. Compare the accumulated gradient against a full-batch gradient on the same window and assert the relative error is below 1e-6 for the pooled path. Seed the data and the initialisation so the assertion is repeatable, and remember the float-addition floor means the exact-match assertion will fail even when the code is right.
7. Prefer a sampler that balances token cost within the window where the framework offers one, and remember that length grouping exists to cut padding, not to balance tokens.

> **The one-line version**
> Average the losses, and you have averaged the micro-batches. Sum the losses and divide by the tokens, and you have averaged the tokens. Only the second one is the objective the model was written to optimise.
{: .prompt-tip }

## Key takeaways

| Check | What the wrong path does | What to do |
| --- | --- | --- |
| Token weighting inside a window | gives every micro-batch 1/G, so a 12-token batch outweighs its share 18.17x | sum losses, divide by total targets |
| Gradient error, uneven shards | 74% of the gradient norm in the four-shard demo, 4.7% to 9.8% across sorted shards | pool the tokens, not the means |
| Fixed-length test data | hides the bug entirely, gap 4.44e-16 | test with unequal lengths on purpose |
| Denominator source | `reduction="mean"` then divide by G | `num_items_in_batch`, counted over shifted labels |
| Last window of an epoch | divides by G when the window holds the remainder | divide by the remainder |
| Choosing a sampler | `group_by_length` equalises padding, not tokens | `batch_rebalance` where it is available |

## References

- Hugging Face, *Fixing Gradient Accumulation*, 16 October 2024 — https://huggingface.co/blog/gradient_accumulation
- Han, *Bug Fixes in LLM Training: Gradient Accumulation*, Unsloth — https://unsloth.ai/blog/gradient
- Hugging Face, *Gradient accumulation*, transformers documentation — https://huggingface.co/docs/transformers/grad_accumulation
- Zucker, *Fix Gradient Accumulation issue*, huggingface/transformers pull request #34191 — https://github.com/huggingface/transformers/pull/34191
- Mueller, *PyTorch, Gradient Accumulation, and the dreaded lack of reproducibility* — https://muellerzr.github.io/blog/gradient_accumulation_part2.html
- *transformers 4.46.0*, PyPI release files dated 24 October 2024 — https://pypi.org/project/transformers/4.46.0/
- Hugging Face, *Trainer* documentation, `train_sampling_strategy` — https://huggingface.co/docs/transformers/main_classes/trainer

## Related posts

- [The decay already did the averaging](/posts/decay-already-did-the-averaging/)
- [The padding tax: what your batch shape actually bills you for](/posts/padding-tax-batch-shape/)
- [One percent of the mix, eight passes of the corpus](/posts/one-percent-mix-eight-passes/)
- [The best checkpoint is not the highest score](/posts/best-checkpoint-not-highest-score/)
- [Rank is a budget: auditing LoRA adapters](/posts/lora-rank-budget/)
