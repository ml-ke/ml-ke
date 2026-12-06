---
title: "One Token per Gene, One Residual per Cell: Reading CellGemma Before a Virtual Screen"
date: 2026-12-06 00:00:00 +0300
categories: [Machine Learning, AI Engineering]
tags: [cellgemma, gemma 4, perturbation prediction, single cell, transcriptomics, open weights, biology foundation models, benchmark audit]
math: true
image:
  path: /assets/img/cover-cellgemma-residual-perturbation-screen.webp
  alt: "A cell outline takes in a ribbon of gene tokens labelled plus GPNMB and minus CD274, a dashed grey arrow marked mean shift runs beside a solid cyan arrow marked residual, and at right a tumour cell carries a green kill marker"
---

## Introduction

> **The release, in one line**
> On 1 December 2026 Google DeepMind published CellGemma, an Apache 2.0 open-weights model that predicts how a cell's transcriptome shifts after a small molecule, a CRISPR perturbation, a cytokine or a clinical intervention. It is built on Gemma 4 E4B, carries 4.5B effective parameters, and reports beating a population-mean baseline on all 32 held-out splits in its technical report.
{: .prompt-info }

This is a good release to write about, and not only because it is good news. Most of what gets called a biological foundation model is a paper with a benchmark table and no artifact. CellGemma arrived with weights, per-dataset decoder checkpoints, a model card carrying the full 32-row result table, an inference recipe, and a prospective wet-lab test in which compounds chosen by the model were ordered, tested, and in some cell lines enhanced the killing of tumour cells by CAR T therapy. That combination is rare enough to be worth reading carefully.

It also carries a specific technical bet that anyone building on it should understand before running a screen: the model does not predict the whole post-treatment expression profile. It predicts the residual, the part left over after the population average is subtracted. Once you see that, the benchmark numbers, the failure modes and the right way to use it follow from one equation.

## What the artifact contains

The artifact is a two-stage system. Stage one is the language model: a decoder-only Gemma 4 E4B checkpoint fine-tuned to emit a ranked list of genes, each prefixed `+` or `-` to mark direction relative to the mean-shift prediction. Stage two is a small MLP, shipped per dataset under `decoders/<dataset>/`, that turns the ranked gene list plus the cell's baseline expression into continuous expression and log-fold-change vectors. The LM does biology; the decoder does arithmetic.

| Property | Value |
|---|---|
| Base architecture | Gemma 4 E4B, dense |
| Total parameters | 8B with embeddings (Per-Layer Embeddings are lookup tables) |
| Effective parameters | 4.5B |
| Layers | 42 |
| Context length | 16K tokens |
| Vocabulary | 282,025 tokens, of which 262,144 base plus 19,881 gene tokens |
| Output | ranked residual genes, `+GENE` / `-GENE` |
| Licence | Apache 2.0 |
| Decoders included | tahoe, l1000, emeraldbay, sciplex, nadig/replogle, vcc, norman, parse, dong, tisch |

The training numbers in the report are concrete: pre-training touched 564 million single-cell profiles, tokenised as roughly 500 billion tokens, and fine-tuning covered 10 perturbation datasets spanning 15,905 perturbations across 235 cell lines from 20 tissue lineages. The Hugging Face repository `google/cellgemma-e4b` reports its last modification at 2026-12-01T13:21:17Z, and its `createdAt` field reads 2026-09-27, which is the repository being prepared rather than the release date. At check time the base repository showed 14,517 downloads and 607 likes, while a community GGUF quantisation published the same day showed 20,811 downloads, a reminder that a lot of people who want to try a biology model first want it to run on the hardware they already own.

Two small consistency checks are worth doing on any release table, and both pass here. The 282,025 vocabulary entry is exactly 262,144 plus 19,881, so the gene tokens were added rather than swapped in. And 4.5B effective parameters against 8B total is consistent with the E4B design, where per-layer embedding tables are large but used only as lookups.

## The residual, and the baseline nobody beats

Here is the equation that does the work:

$$y_{\text{pert}} = \max(0,\, x_{\text{ctrl}} + \bar{\Delta}) + \delta_{\text{res}}$$

The control profile $x_{\text{ctrl}}$ is the cell before treatment. $\bar{\Delta}$ is the empirical mean shift, the average response to that perturbation across cells, which is also the baseline every model in the paper is asked to beat. $\delta_{\text{res}}$ is the cell-specific residual, and that is the only term CellGemma is trained to generate. Everything the population average already explains is handed to the model as context instead of as a target.

That choice explains why the mean-shift baseline is such an awkward opponent. For a compound that shuts down a pathway, the average response already captures a large share of the signal, and a model that predicts the residual gets no credit for reproducing it. The report is explicit that this is the baseline most published methods fail to clear: in its comparison, the strongest broad-coverage published generalist, TxPert, recovers 30.8% of achievable signal against 32.7% for the mean shift.

The `max(0, ...)` in the same equation is easier to skip past, and it is where implementations go wrong. Expression is non-negative, so the reference baseline is clipped at zero. Any control gene that a negative mean shift pushes below zero lands at exactly zero, and its residual can then only be zero or positive: the model literally cannot express further downregulation for that gene. How often the floor binds depends on how sparse your matrix is and how hard the perturbation represses:

```python
import random

random.seed(7)
N_GENES = 20_000

# baseline control: 55% dropout zeros, the rest a long right tail of expressed genes
control = [0.0 if random.random() < 0.55 else random.lognormvariate(0.3, 1.3) for _ in range(N_GENES)]
expressed = [c for c in control if c > 0]

def shift(depth, frac, seed):
    rnd = random.Random(seed)
    delta = [rnd.gauss(0.0, 0.05) for _ in range(N_GENES)]
    hits = rnd.sample(range(N_GENES), int(frac * N_GENES))
    for i in hits:
        delta[i] -= rnd.lognormvariate(0.0, 0.6) * depth
    return delta

for depth in (0.4, 1.0, 2.0):
    delta = shift(depth, 0.12, int(depth * 10))
    base = [max(0.0, c + d) for c, d in zip(control, delta)]
    floored = sum(1 for b in base if b == 0.0)
    pushed = sum(1 for c, b in zip(control, base) if c > 0 and b == 0.0)
    print(
        f"repression depth {depth:>4}: base floored on {floored:5d}/{N_GENES} genes ({100*floored/N_GENES:4.1f}%), "
        f"{pushed:4d} of {len(expressed):5d} expressed genes ({100*pushed/len(expressed):4.1f}%) pushed to zero, "
        f"so their residual can only be zero or positive"
    )
```

```text
repression depth  0.4: base floored on  6390/20000 genes (31.9%),  211 of  8953 expressed genes ( 2.4%) pushed to zero, so their residual can only be zero or positive
repression depth  1.0: base floored on  6695/20000 genes (33.5%),  464 of  8953 expressed genes ( 5.2%) pushed to zero, so their residual can only be zero or positive
repression depth  2.0: base floored on  6945/20000 genes (34.7%),  706 of  8953 expressed genes ( 7.9%) pushed to zero, so their residual can only be zero or positive
```

A 12% repression programme is enough to strand 2.4% to 7.9% of expressed genes at that floor at realistic depths. If you reimplement the decoder and score yourself against raw targets, those genes count as misses for reasons that have nothing to do with model quality. The published pipeline avoids this by making the decoder predict the change relative to the clipped baseline, which is the detail worth copying.

## One token per gene

The second design choice is the tokenizer, and for anyone who has watched a language model fight with a gene symbol it is the more satisfying one. Gemma 4's tokenizer decomposes `CD274` into `CD`, `2`, `7`, `4`. Four tokens, no biological meaning in any of them. CellGemma extends the vocabulary with 19,881 canonical HGNC protein-coding gene tokens, so `CD274` is one token and a cell's transcriptome becomes a sentence of whole words rather than a stream of syllables.

The payoff is context. A cell is described by its top 1,000 expressed genes in descending order of expression, which is 1,000 tokens instead of three to four thousand, and that leaves room in a 16K window for the perturbation description. The ranking also makes the representation invariant to sequencing depth, which matters when the cells being compared come from different libraries.

The prompt has three parts: a preamble describing the task, the perturbation and its conditions, then `Source:` with the ranked control genes and `Mean Global prediction:` with the dataset-wide mean shift as another ranked list. For CRISPR and cytokine perturbations, which have no SMILES string to describe them, the authors serialise the target gene's neighbourhood from the STRING interaction database into relational triples such as `BCL2L11 functional MCL1`, taking the top 20 partners at a confidence of at least 0.700 where at least three partners are available and falling back to 0.400 for thinly studied genes, all inside a 500-word budget. It is a pragmatic way to give a zero-shot target some pathway context, and it is the piece most likely to change in a future version, since it hard-codes one database's confidence thresholds into the prompt.

## What the 32 held-out splits actually say

The report keeps two aggregate scores, and the difference between them is the most useful thing in the benchmark section.

Normalized Recovery divides each split's correlation by that assay's achievable ceiling, which ranges from 0.59 on L1000 to 0.98 on Norman, then averages over the settings a method can run. It measures modelling quality but deliberately ignores coverage. Benchmark Score averages over all 32 settings, assigns zero to any setting a method cannot run, and therefore punishes narrow methods. The abstract leads with the Pearson delta result: 48.9% of achievable signal recovered against 32.7% for the mean shift, across all 32 settings.

The aggregate table tells a more sober story. CellGemma's Normalized Recovery is 0.466 against 0.389 for the mean shift, and its Benchmark Score is 0.818 against 0.794. Both gaps are real, and the paper's claim that it is the only broad-coverage method to clear the mean holds. But the same column shows a linear decomposition baseline, Rhaister, at 0.516 Normalized Recovery, higher than CellGemma, on a fraction of the settings. That is not a contradiction; it is what restricted coverage buys. The honest reading is that the advantage over a mean-shift baseline is modest once you weight the metrics equally, and large on specific splits.

Which splits have the largest gains is worth knowing, because it predicts where the model will help you:

| Split | CellGemma | Mean shift | Reading |
|---|---|---|---|
| Tahoe, unseen perturbation | 0.56 | 0.26 | the baseline collapses without the specific perturbation, the model does not |
| EmeraldBay, unseen perturbation | 0.25 | 0.05 | same pattern on an assay with a lower ceiling, both numbers small |
| TISCH, cross-study | 0.28 | 0.05 | transfer across clinical studies, the hardest setting in the table |
| Norman, one gene seen | 0.49 | 0.46 | within the combined error bars, treat as a tie |
| Parse, unseen donor | 0.20 | 0.16 | donor variation is where the advantage is smallest |
| L1000, unseen cell line | 0.15 | 0.13 | effectively no advantage |

The pattern is consistent: the model earns its keep where the perturbation is new, and barely helps where the cell context is new. The audit below computes that from the published rows and counts how many wins are separable at the stated precision.

```python
import statistics as st

# (dataset, split, cellgemma, sem_cg, mean_shift, sem_ms) transcribed from the model card
ROWS = [
    ("Tahoe", "Unseen Pert./Cell", 0.76, 0.01, 0.56, 0.02),
    ("Tahoe", "Unseen Perturbation", 0.56, 0.02, 0.26, 0.02),
    ("Tahoe", "Unseen Mechanism", 0.56, 0.01, 0.30, 0.02),
    ("Tahoe", "Unseen Cell Line", 0.73, 0.01, 0.59, 0.02),
    ("EmeraldBay", "Unseen Pert./Cell", 0.48, 0.02, 0.30, 0.02),
    ("EmeraldBay", "Unseen Perturbation", 0.25, 0.01, 0.05, 0.01),
    ("EmeraldBay", "Unseen Mechanism", 0.34, 0.02, 0.08, 0.01),
    ("EmeraldBay", "Unseen Cell Line", 0.43, 0.02, 0.25, 0.02),
    ("SciPlex", "Unseen Pert./Cell", 0.23, 0.02, 0.09, 0.02),
    ("SciPlex", "Unseen Perturbation", 0.28, 0.02, 0.10, 0.01),
    ("SciPlex", "Unseen Mechanism", 0.24, 0.04, 0.11, 0.03),
    ("L1000", "Unseen Pert./Cell", 0.38, 0.01, 0.28, 0.01),
    ("L1000", "Unseen Perturbation", 0.34, 0.01, 0.18, 0.01),
    ("L1000", "Unseen Cell Line", 0.15, 0.01, 0.13, 0.01),
    ("Parse", "Unseen Pert./Cell", 0.30, 0.01, 0.20, 0.01),
    ("Parse", "Unseen Perturbation", 0.16, 0.01, 0.06, 0.01),
    ("Parse", "Unseen Donor", 0.20, 0.02, 0.16, 0.01),
    ("Parse", "Unseen Cell Type", 0.29, 0.02, 0.21, 0.02),
    ("Dong", "Unseen Pert./Cell", 0.56, 0.10, 0.39, 0.11),
    ("Dong", "Unseen Perturbation", 0.47, 0.06, 0.36, 0.06),
    ("Dong", "Unseen Donor", 0.58, 0.05, 0.47, 0.06),
    ("Dong", "Unseen Cell Type", 0.53, 0.06, 0.50, 0.06),
    ("Nadig HepG2", "Unseen Perturbation", 0.57, 0.01, 0.44, 0.01),
    ("Nadig Jurkat", "Unseen Perturbation", 0.45, 0.02, 0.35, 0.01),
    ("Nadig K562", "Unseen Perturbation", 0.45, 0.02, 0.34, 0.01),
    ("Nadig RPE1", "Unseen Perturbation", 0.61, 0.02, 0.54, 0.02),
    ("VCC", "Unseen Perturbation", 0.16, 0.02, 0.11, 0.01),
    ("Norman", "Both Genes Seen", 0.74, 0.02, 0.53, 0.05),
    ("Norman", "One Gene Seen", 0.49, 0.02, 0.46, 0.02),
    ("Norman", "Both Genes Unseen", 0.55, 0.03, 0.48, 0.05),
    ("TISCH", "Within-Study", 0.53, 0.01, 0.22, 0.01),
    ("TISCH", "Cross-Study", 0.28, 0.02, 0.05, 0.01),
]

gaps = [cg - ms for _, _, cg, _, ms, _ in ROWS]
cg_mean = st.mean(r[2] for r in ROWS)
ms_mean = st.mean(r[4] for r in ROWS)

noise = [r for r in ROWS if (r[2] - r[4]) <= (r[3] + r[5])]
clear = [r for r in ROWS if (r[2] - r[4]) >= 2 * (r[3] + r[5])]

def family(split):
    if "Cell Line" in split:
        return "unseen cell line"
    if "Donor" in split or "Cell Type" in split:
        return "unseen donor / cell type"
    if "Mechanism" in split:
        return "unseen mechanism"
    if "Perturbation" in split or "Genes Unseen" in split or "One Gene" in split:
        return "unseen perturbation"
    if "Cross-Study" in split:
        return "cross-study"
    return "within-seen"

fam = {}
for r in ROWS:
    fam.setdefault(family(r[1]), []).append(r[2] - r[4])

print(f"splits audited: {len(ROWS)}")
print(f"mean Pearson delta: cellgemma {cg_mean:.3f}  mean-shift {ms_mean:.3f}  gap {cg_mean-ms_mean:.3f}")
print(f"gap range: {min(gaps):.2f} to {max(gaps):.2f}; median {st.median(gaps):.2f}")
print(f"splits whose gap is inside the combined error bars: {len(noise)}")
for r in noise:
    print(f"   {r[0]} / {r[1]}: {r[2]:.2f}+-{r[3]:.2f} vs {r[4]:.2f}+-{r[5]:.2f}  gap {r[2]-r[4]:.2f}, bars {r[3]+r[5]:.2f}")
print(f"splits clearing twice the combined bars: {len(clear)}")
for name, g in sorted(fam.items(), key=lambda kv: -st.mean(kv[1])):
    print(f"   {name:26s} n={len(g):2d}  mean gap {st.mean(g):.3f}")
```

```text
splits audited: 32
mean Pearson delta: cellgemma 0.427  mean-shift 0.286  gap 0.141
gap range: 0.02 to 0.31; median 0.13
splits whose gap is inside the combined error bars: 7
   L1000 / Unseen Cell Line: 0.15+-0.01 vs 0.13+-0.01  gap 0.02, bars 0.02
   Dong / Unseen Pert./Cell: 0.56+-0.10 vs 0.39+-0.11  gap 0.17, bars 0.21
   Dong / Unseen Perturbation: 0.47+-0.06 vs 0.36+-0.06  gap 0.11, bars 0.12
   Dong / Unseen Donor: 0.58+-0.05 vs 0.47+-0.06  gap 0.11, bars 0.11
   Dong / Unseen Cell Type: 0.53+-0.06 vs 0.50+-0.06  gap 0.03, bars 0.12
   Norman / One Gene Seen: 0.49+-0.02 vs 0.46+-0.02  gap 0.03, bars 0.04
   Norman / Both Genes Unseen: 0.55+-0.03 vs 0.48+-0.05  gap 0.07, bars 0.08
splits clearing twice the combined bars: 20
   cross-study                n= 1  mean gap 0.230
   unseen mechanism           n= 3  mean gap 0.217
   within-seen                n= 8  mean gap 0.176
   unseen perturbation        n=13  mean gap 0.124
   unseen cell line           n= 3  mean gap 0.113
   unseen donor / cell type   n= 4  mean gap 0.065
```

Seven of the 32 wins sit inside the combined error bars, four of them on the Dong cytokine splits where the published intervals are wide, and 20 clear twice the bars. The naive mean across the rows is 0.427 against 0.286, which is not the 48.9% figure from the abstract: the published normalization divides by each assay's ceiling before averaging, and the raw table does not. Anyone quoting a single number for this model should say which of the three they mean.

## The bench test

The part that lifts this above a benchmark release is section three of the report. CAR T cells only kill a tumour if the target antigen sits on its surface in workable density. The authors picked thyroid carcinoma lines with low or undetectable GPNMB, ran virtual screens over roughly 19,880 gene knockdowns and 15,000 compounds, and asked which perturbation would raise surface GPNMB. The launch post puts the simulation count above a million.

Five prioritised compounds went to the bench. NVP-BHG712 raised surface GPNMB in a concentration-dependent way in all three lines and improved GPNMB CAR T killing in two of them; marimastat and DMH-1 did so in one line only. None of the compounds were in the training or evaluation data, which is what makes the test prospective rather than a retrospective fit, and in the co-culture experiments CAR T cells alone did not clear the tumour cells while pretreated cells were eliminated.

The authors are careful about what this shows. The screen was run in established cell lines, so activity in a real tumour microenvironment is unmeasured. Raising a tumour-associated antigen also raises the on-target, off-tumour question: the report cites the pulmonary toxicity seen with mesothelin-directed CAR T as the consequence when healthy tissue carries the target, and notes that the complementary problem, lowering the antigen in healthy cells, is untested. Two virtual screens that share a model's assumptions can agree with each other and still be wrong, which is why the bench step is the evidence and the simulation is the prior.

## Where it breaks

- **Priors depend on coverage.** For a perturbation or a cell context that training barely saw, the mean shift fed into the prompt is itself weak, and the residual is being predicted against a bad reference. The report says so directly in its limitations.
- **The residual is truncated.** The model emits a ranked gene list, not a full continuous profile. Genes outside the generated sequence cannot be ranked, which shows up as a trade-off on threshold-free ranking metrics.
- **The data are concentrated.** Cancer cell lines and immune cells dominate the fine-tuning mixture, so generalisation to primary tissue, other disease states and non-human systems is characterised weakly or not at all.
- **It is not peer-reviewed.** The technical report was posted alongside the weights on 1 December and has not been through review. Every number above comes from the authors' own evaluation, run by teams that also built the baselines.

None of that undercuts the release. It sets the correct confidence: this is a strong, open, unusually well-instrumented prior for choosing which experiments to run, not a substitute for running them.

## How to use it without getting fooled

1. **Beat the mean shift on your own split first.** Before believing any CellGemma prediction on your data, compute the mean response for that perturbation, score it, and score the model. If your split looks like the L1000 unseen-cell-line row, the model adds nothing and your time is better spent on more replicates.
2. **Match the decoder to the assay.** The LM is one checkpoint; the decoders are per dataset. Running `parse` data through the `l1000` decoder will produce continuous numbers that look fine and mean nothing.
3. **Keep the control sentence in rank order.** The input is the top 1,000 expressed genes sorted by expression, not a normalised vector or a set of marker genes. Feeding an unordered or differently filtered list changes the prompt distribution the model was trained on.
4. **Treat output as a ranking, then check direction.** The value in the generated list is which genes appear near the top and whether they carry `+` or `-`. The magnitudes come from the decoder and inherit its assumptions about that dataset.
5. **Use two screens as one hypothesis, not two.** Genetic and chemical screens that agree have still only been through one model. The count of independent lines of evidence is the number of wet-lab confirmations, not the number of virtual screens.

For a first run, the model card's own path is the cheapest: load the model and one decoder from Hugging Face, follow the documented prompt format, and reproduce one row of the published table on a dataset you have locally before trusting anything new.

## Key takeaways

| Question | Answer |
|---|---|
| What was released | CellGemma, Apache 2.0, 4.5B effective parameters, Gemma 4 E4B base, plus 10 per-dataset decoder checkpoints |
| What it predicts | the residual transcriptional response after the population mean shift, as a ranked `+GENE` / `-GENE` list |
| Headline result | 48.9% of achievable signal on Pearson delta across 32 held-out splits, against 32.7% for the mean shift |
| Sober result | aggregate Normalized Recovery 0.466 against 0.389, Benchmark Score 0.818 against 0.794 |
| Where it helps | unseen perturbations and unseen mechanisms |
| Where it does not | unseen cell lines and donors, where gaps shrink to 0.02 to 0.07 and often sit inside the error bars |
| Wet-lab evidence | GPNMB thyroid carcinoma lines, ~19,880 knockdowns and 15,000 compounds screened virtually, five compounds tested, several raised surface antigen and improved CAR T killing |
| Main caveats | coverage-dependent priors, truncated residual output, cancer-line-heavy training data, no peer review yet |

The release is worth an afternoon if you work on perturbation data, single-cell atlases or antigen engineering. Read the residual equation first, then the split you care about, then decide whether the model has anything to say about your cells.

## References

- Wang, Mahmoudieh et al., *Predicting Transcriptional Responses to Diverse Perturbations with CellGemma*, Google DeepMind and University of Pennsylvania, 1 December 2026 (technical report, PDF) — https://storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf
- CellGemma model card, Gemma documentation — https://gemma.ai/models/cellgemma/model-card/
- `google/cellgemma-e4b`, Hugging Face model repository, Apache 2.0, last modified 2026-12-01 — https://huggingface.co/google/cellgemma-e4b
- *CellGemma: Predicting cell responses to help accelerate cancer research*, Google launch post, 1 December 2026 — https://blog.google/innovation-and-ai/models-and-research/google-deepmind/cellgemma/
- CBIRT, *CellGemma: DeepMind's open model predicts how cells answer back to drugs*, 3 December 2026 — https://cbirt.net/cellgemma-deepmind-cell-response-model/
- `galinilin/cellgemma-e4b-GGUF`, community quantisation published 1 December 2026 — https://huggingface.co/galinilin/cellgemma-e4b-GGUF

## Related posts

- [A Chemistry Exam You Can Audit](/posts/litmusbench-chemistry-benchmark-audit/) — how to read a benchmark table before trusting the headline score
- [The Model Was Not the Intervention](/posts/tanzania-retina-screening-trial/) — a randomised trial where the pathway, not the accuracy number, moved the outcome
- [Open Weights at the Front Line](/posts/open-weights-tb-screening-front-line/) — what changes when a screening model is downloadable rather than rented
