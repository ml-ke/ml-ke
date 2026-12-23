---
title: "Four Gigabytes of Medicine: MedGemma 2 on a Phone and the African Benchmark Column"
date: 2026-12-23 00:00:00 +0300
categories: [AI in Africa, AI Engineering]
tags: [MedGemma 2, open weights, health ai, AfriMed-QA, medical benchmarks, edge inference, quantization, tool calling, fhir, deployment planning]
image:
  path: /assets/img/cover-medgemma-2-four-gigabytes-of-medicine.webp
  alt: "Three horizontal bars on a gigabyte axis, a 4.69 GB phone build, a 15.99 GB laptop build and a 51.61 GB server build, beside MedAgentBench and AfriMed-QA scores"
---

> **The short version**
> On 3 December 2026 Google Research put MedGemma 2 into general availability: an open-weight clinical model built on Gemma 4, in a 26-billion-parameter mixture of experts with 3.8B active per token and an edge model called E4B. The E4B ships as a 4.69 GB mixed-precision file that runs offline on a phone. The model card reports 68.3 on AfriMed-QA, the pan-African medical question set. This post checks the three things a deployment team has to weigh: which build fits which hardware, what the benchmark columns are measured against, and what the licence permits.
{: .prompt-info }

The October post in this series read open medical weights as a distribution argument, through a tuberculosis programme in Indonesia ([Open Weights, 45 Seconds, 4 km Underground](/posts/open-weights-tb-screening-front-line/)). That post ended on the economics of fine-tuning a 4B model on a ministry's own radiographs. This one is about the successor and the two things that changed with it: native tool calling, and a 4-bit build small enough to put in a phone that has no signal.

A model that emits FHIR queries and Python is a different kind of component from one that answers questions, and a 4.69 GB file sets a different expectation than a 51 GB one. The numbers below come from four places: the Google Research announcement, the developer blog on the edge deployment, the model card tables, and the Hugging Face API read on 23 December. Where the two descriptions disagree, both are quoted.

## What the release added

Two instruction-tuned checkpoints, both multimodal input with text output, both built on Gemma 4. The weights went public on Hugging Face on 1 December, at 10:30:53 UTC for the 26B MoE repository and 10:29:45 UTC for the E4B, two days before the announcement; the model card's release history dates both checkpoints to 3 December.

| | 26B MoE (A4B) | E4B |
|---|---|---|
| Total parameters | 25.2B on the model card | ~8B including per-layer embeddings |
| Counted in the safetensors file | 25,805,936,206 | 7,996,156,490 |
| Effective or active | 3.8B active per token | 4.5B effective, dense |
| Layers | 30 | 42 |
| Experts | 128 routed, 8 active, 1 shared | none |
| Sliding window | 1,024 tokens | 512 tokens |
| Context | up to 256K, validated at 128K | up to 128K |
| Vision encoder | Gemma 4 native | Gemma 4 native |
| Audio input | none | Gemma 4 audio encoder, this size only |

Three capabilities are new relative to MedGemma 1 and 1.5, and all three are tool-shaped. The model can generate HL7 FHIR queries and SQL against a patient record, write Python for a clinical calculation, and ground an answer in supplied documents with citations to the passage. Google evaluated the first of those on MedAgentBench, a virtual FHIR EHR with multi-step retrieval, calculation and ordering tasks, and on AgentEHR, an SQL-based record benchmark. The code path was graded on MedCalc-Bench Verified by a harness that extracts inputs, runs the generated Python in a sandbox and scores the result.

The audio encoder is a separate story and only in the 4B. The model card reports word error rates on four de-identified dictation sets, against Gemma 4 E4B and against MedASR, Google's dedicated medical recogniser.

| Dictation set | MedGemma 2 4B | Gemma 4 E4B | MedASR |
|---|---|---|---|
| Radiology | 10.6 | 27.2 | 5.4 |
| Family medicine | 11.9 | 28.4 | 7.3 |
| General and internal medicine | 15.9 | 29.5 | 9.5 |
| Internal medicine | 17.6 | 43.2 | 10.2 |

The medical model is roughly twice as accurate as its own base on dictation, and still about twice the error rate of a small dedicated recogniser. If the requirement is one artefact covering transcription, reasoning and tool calls, the 4B is the only build that offers all three.

One note from the card runs against the obvious assumption. MedGemma 2 uses Gemma 4's native vision and audio encoders, and the card states that neither received separate medical pre-training; it points to MedSigLIP, the medical image encoder from the first generation, for classification, zero-shot labelling and image retrieval tasks. MedGemma 1 and 1.5 used a MedSigLIP-derived encoder. The medical adaptation in this release sits in the language model and the post-training, not in the perception stack.

Google's announcement counts more than 10 million downloads, more than 60,000 unique users derived from those downloads, more than 1,000 derivative models and more than 2,000 publications citing the work; the underlying research appeared in *Nature Medicine* on 6 October 2026, volume 32, pages 3695 to 3704, open access. The download figure includes both generations and every quantised copy, so it is an ecosystem count rather than an adoption count.

## Three sizes, checked against the files

The announcement gives a deployment table with memory figures; the repository tree gives exact file sizes. The table tells you what Google tested, the files tell you what you will download.

{% raw %}
```python
# Facts read from the Hugging Face API on 23 December 2026.
# param counts and safetensors byte totals:
#   google/medgemma-2-26B-A4B-it -> 25,805,936,206 params, 51,612,112,544 bytes
#   google/medgemma-2-E4B-it     ->  7,996,156,490 params, 15,992,595,884 bytes
# file sizes from the same API's tree listing (decimal MB):
#   litert-community/medgemma-2-e4b-it-litert-lm  4,692.6
#   unsloth/medgemma-2-E4B-it-GGUF   Q2_K_XL 3,717.1, mmproj-F16 990.4
# card inference memory: 58 GB for the 26B MoE, 18 GB for the E4B (research blog table)
MODELS = {
    "26B MoE": (25_805_936_206, 51_612_112_544, 58.0),
    "E4B":     ( 7_996_156_490, 15_992_595_884, 18.0),
}

for name, (params, nbytes, card_gb) in MODELS.items():
    print(f"{name:8s} {params:>15,d} params  {nbytes / 1e9:5.2f} GB  "
          f"{nbytes / params:.4f} bytes/param  4-bit floor {params * 0.5 / 1e9:5.2f} GB  "
          f"card inference memory {card_gb:5.1f} GB = {card_gb * 1e9 / nbytes:.3f}x the weights")

print(f"26B MoE active share, 3.8B of 25.2B on the model card: {3.8 / 25.2:.1%}")

litertlm = 4692.6 / 1000
e4b_floor = 7_996_156_490 * 0.5 / 1e9
llamacpp = (3717.1 + 990.4) / 1000
print(f"\nmeasured E4B 4-bit .litertlm {litertlm:.2f} GB = {litertlm / e4b_floor:.2f}x its 4-bit floor")
print(f"llama.cpp Q2_K_XL + mmproj   {llamacpp:.2f} GB = {llamacpp / litertlm - 1:+.1%} against the .litertlm")

FILES = {"E4B 4-bit": 4.6926, "E4B bf16": 15.9926, "26B bf16": 51.6121}
print("\nweight file as a share of device memory (weights only, no KV cache or activations)")
print(f"{'device':>7s}  " + "  ".join(f"{k:>10s}" for k in FILES))
for device in (8, 12, 24, 80):
    cells = []
    for gb in FILES.values():
        share = gb / device
        cells.append(f"{share:9.0%}" + (" over" if share > 1 else "     "))
    print(f"{device:5d}GB  " + "  ".join(cells))
```
{% endraw %}

```
26B MoE   25,805,936,206 params  51.61 GB  2.0000 bytes/param  4-bit floor 12.90 GB  card inference memory  58.0 GB = 1.124x the weights
E4B        7,996,156,490 params  15.99 GB  2.0000 bytes/param  4-bit floor  4.00 GB  card inference memory  18.0 GB = 1.126x the weights
26B MoE active share, 3.8B of 25.2B on the model card: 15.1%

measured E4B 4-bit .litertlm 4.69 GB = 1.17x its 4-bit floor
llama.cpp Q2_K_XL + mmproj   4.71 GB = +0.3% against the .litertlm

weight file as a share of device memory (weights only, no KV cache or activations)
 device   E4B 4-bit    E4B bf16    26B bf16
    8GB        59%            200% over       645% over
   12GB        39%            133% over       430% over
   24GB        20%             67%            215% over
   80GB         6%             20%             65%     
```

The byte-per-parameter ratio is 2.0000 for both repositories, which confirms the published checkpoints are bfloat16 and that the file sizes are exactly what the parameter counts imply. No hidden tax on the download.

The 4-bit claim survives two independent routes. Google's mixed-precision LiteRT-LM build for the E4B is 4,692.6 MB, and the smallest vision-capable llama.cpp route is a 3,717.1 MB Q2_K_XL plus a 990.4 MB projector, 4.71 GB. Two teams quantising separately landed within 0.3% of each other, which is a strong sign that 4.69 GB is a real floor for this model rather than a rounding chosen for a slide. It is also 1.17 times the pure 4-bit arithmetic weight floor of 4.00 GB, and that gap is the mixed-precision design: the accuracy-sensitive layers stay at higher precision, which is why the file is 4.69 GB rather than the 4.00 GB floor.

The inference memory figures sit at 1.124 and 1.126 times the weight file, 58 GB against 51.61 GB and 18 GB against 15.99 GB. A planner can read that ratio as the overhead budget for KV cache and activations at the context lengths Google quoted. On the smallest devices the share matters. The 4-bit build is 39% of a 12 GB phone's RAM, which leaves room; the bf16 E4B file is 133% of that phone and will not load.

These are weight sizes, not peak memory. The card validates both sizes at 128K tokens, and a 128K context on 30 or 42 layers adds KV cache on top of the numbers above. Google's own guidance keeps the claim narrow: the E4B runs in roughly 4 to 5 GB of active RAM in the 4/8-bit build, on hardware with 12 GB or more of total system RAM to leave headroom for the operating system.

The documentation disagrees with itself in one place. The model card gives the 26B MoE 25.2B total parameters; the safetensors metadata counts 25,805,936,206, about 0.6B more. The card does not reconcile the two, and the vision encoder is a plausible home for the difference, since the card's own count excludes it. Size arithmetic in this post uses the safetensors figure, because that is the file a deployment downloads.

## What the percentages rest on

The announcement quotes relative gains against Gemma 4 at both sizes. Those are easy to over-read, since a 9% improvement on a 48.7 baseline is 4.6 points. The next block recomputes each claim from the card's own pairs.

{% raw %}
```python
# Pairs from the MedGemma 2 model card (MedGemma 2 value, Gemma 4 value) against the
# relative gain Google quotes in the 3 December 2026 announcement.
PAIRS = [
    ("MedAgentBench success rate", "4B",  53.3, 48.7, "9%"),
    ("MedAgentBench success rate", "26B", 86.3, 81.3, "6%"),
    ("AgentEHR common F1",         "4B",  27.7, 10.2, "over 2.5x"),
    ("AgentEHR common F1",         "26B", 30.7, 23.5, "31%"),
    ("MedCalc Verified accuracy",  "4B",  59.1, 37.9, "56%"),
    ("MedCalc Verified accuracy",  "26B", 72.8, 66.2, "10%"),
    ("Grounded clinical QA",       "4B",  94.8, 85.2, "11%"),
    ("Grounded clinical QA",       "26B", 95.6, 90.8, "5%"),
]

ok = 0
for task, size, new, base, claim in PAIRS:
    ratio = new / base
    rel = (ratio - 1) * 100
    if claim.endswith("x"):
        holds = ratio > float(claim.split()[1].rstrip("x"))
    else:
        holds = round(rel) == int(claim.rstrip("%"))
    ok += holds
    print(f"{task:27s} {size:4s} {new:5.1f} vs {base:5.1f}  x{ratio:4.2f}  "
          f"+{rel:5.1f}%  claimed {claim:10s} {'holds' if holds else 'does not hold'}")
print(f"\n{ok} of {len(PAIRS)} quoted relative gains reproduce from the card's own pairs")

AFRIMED = {"GPT-4o, 2024 paper": 79.0, "MedGemma 2 4B": 68.3, "Gemma 4 E4B": 66.9,
           "sub-10B band top, 2024 paper": 60.0}
print("\nAfriMed-QA accuracy, one benchmark, two reports")
for k, v in AFRIMED.items():
    print(f"  {k:30s} {v:5.1f}")
print(f"  15,000 questions at 68.3% = {15000 * 0.683:,.0f} correct")
print(f"  MedGemma 2 4B above the 2024 sub-10B band top by "
      f"{68.3 - 60.0:.1f} points, below GPT-4o by {79.0 - 68.3:.1f}")
```
{% endraw %}

```
MedAgentBench success rate  4B    53.3 vs  48.7  x1.09  +  9.4%  claimed 9%         holds
MedAgentBench success rate  26B   86.3 vs  81.3  x1.06  +  6.2%  claimed 6%         holds
AgentEHR common F1          4B    27.7 vs  10.2  x2.72  +171.6%  claimed over 2.5x  holds
AgentEHR common F1          26B   30.7 vs  23.5  x1.31  + 30.6%  claimed 31%        holds
MedCalc Verified accuracy   4B    59.1 vs  37.9  x1.56  + 55.9%  claimed 56%        holds
MedCalc Verified accuracy   26B   72.8 vs  66.2  x1.10  + 10.0%  claimed 10%        holds
Grounded clinical QA        4B    94.8 vs  85.2  x1.11  + 11.3%  claimed 11%        holds
Grounded clinical QA        26B   95.6 vs  90.8  x1.05  +  5.3%  claimed 5%         holds

8 of 8 quoted relative gains reproduce from the card's own pairs

AfriMed-QA accuracy, one benchmark, two reports
  GPT-4o, 2024 paper              79.0
  MedGemma 2 4B                   68.3
  Gemma 4 E4B                     66.9
  sub-10B band top, 2024 paper    60.0
  15,000 questions at 68.3% = 10,245 correct
  MedGemma 2 4B above the 2024 sub-10B band top by 8.3 points, below GPT-4o by 10.7
```

Eight of eight. The arithmetic in the announcement is honest about its own pairs, including the one stated as "over 2.5x", which is 2.72x on the card. That is the low bar a release should clear, and it clears it.

The higher bar is the comparison set, and there the tables are narrower than they look. Every column pairs MedGemma 2 against Gemma 4 or MedGemma 1.5, which are Google's own models. No third-party medical model appears in any of the tool-use, grounding or record tables. So the numbers support a claim about medical post-training, and say nothing about how the model ranks against another vendor's. The internal labels compound this: the grounded clinical question answering table, the record comprehension and summarisation tables, the PDF extraction sets and the four dictation sets are all marked as internal data, with asterisks on the card. MedAgentBench, AgentEHR, MedCalc-Bench Verified, ClinSeek-Bench, MedQA, MedMCQA, PubMedQA and AfriMed-QA are the external ones.

The absolute gaps are modest at the edge size. 53.3 against 48.7 on MedAgentBench is 4.6 points. 68.3 against 66.9 on AfriMed-QA is 1.4 points. The 26B is stronger where it counts for a coding agent, 86.3 against 81.3 on MedAgentBench, and the mixture is what makes that affordable: 15.1% of the parameters are active per token, so a 25.8B checkpoint serves at the latency of a much smaller model.

Not every row favours the medical model, which is a useful sign the tables are not curated to a single story. On the discharge summarisation table the 4B trails its Gemma 4 sibling on the course summary row, 7.08 against 7.09, and so does the 26B, 7.29 against 7.31; both lead on the discharge summary row, 7.35 against 7.26 and 7.58 against 7.49. MedCaseReasoning at 23.2 for the E4B is the weakest column on the card by a wide margin.

The imaging table makes a sharper point about this release's direction. There the 26B beats Gemma 4 on all six rows, and the 4B beats Gemma 4 on all six as well, but the previous generation's 4B beats the new 4B on four of them: MIMIC-CXR 89.5 against 86.3, histopathology PathMCQA 70.0 against 63.3, dermatology US-DermMCQA 73.5 against 68.5, and the longitudinal MS-CXR-T 65.7 against 65.1. Whatever this release bought, it bought on text, tools and records, and at the small size it cost a little image accuracy along the way. Anyone whose use case is a skin photograph should run both generations before assuming the newer model is better.

## The African benchmark column

| Benchmark | Metric | MedGemma 2 4B | MedGemma 1.5 4B | Gemma 4 E4B |
|---|---|---|---|---|
| AfriMed-QA | Accuracy | 68.3 | not reported | 66.9 |
| MedQA (4-option) | Accuracy | 82.3 | 69.1 | 74.0 |
| MedMCQA | Accuracy | 63.8 | 59.8 | 62.6 |
| PubMedQA | Accuracy | 78.6 | 67.6 | 73.0 |
| MMLU Med | Macro accuracy | 81.6 | 69.6 | 79.0 |
| MedCaseReasoning | Accuracy | 23.2 | not reported | 20.7 |
| MedCase (MCQA) | Accuracy | 44.6 | not reported | 38.7 |

AfriMed-QA is a pan-African, English-language medical question-answering benchmark: 15,000 open and closed-ended questions sourced from more than 60 medical schools across 16 countries, covering 32 specialties. It was submitted to arXiv in November 2024 (2411.15640), revised through 2025, and won the Best Social Impact Paper award at ACL 2025. The authors evaluated 30 models across correctness and demographic bias and reported a range from 0.17 accuracy for Gemma-2B to 0.79 for GPT-4o, with GPT-4o, Claude-3.5-sonnet and Llama-3-405B as the top three.

Their finding matters more than the leaderboard position: smaller edge-friendly models clustered in the 40 to 60% range while the best proprietary systems scored above 75%, and models below 10B struggled to reach a passing score. Google's card now reports a 4B-class model at 68.3, inside the band the 2024 paper recorded for models of 11B to 70B. Gemma 4 E4B, the general model it was tuned from, already scores 66.9, so the medical fine-tuning is worth 1.4 points here. The generational comparison that would tell you more cannot be made, because MedGemma 1.5 4B is not reported on this row.

Three caveats keep that extract in proportion. Google's harness, prompt format and subset choice are not stated in the card, so the 68.3 was not necessarily measured the way the 2024 paper measured GPT-4o's 0.79; both numbers carry the same label and may not be the same measurement. The paper's authors note that more than 60% of the expert multiple-choice questions came from West Africa, so a single continental label is coarser than the geography it covers. The benchmark is also English-only text questions, which says nothing about image reasoning, dictation in Swahili, or the FHIR query generation the rest of the card is about.

The most encouraging result in the paper is not a model score at all. In the human evaluation, consumers consistently preferred LLM answers and explanations to the clinician-written answers they were compared against. Whether that holds up as evidence, it comes from the same group that documented how far the models' accuracy trails, and it bears on how a health system would price a triage tool.

## What "open" means on these repositories

Both first-party repositories are gated on Hugging Face. The API reports `gated: auto` for both, which means a user must accept the Health AI Developer Foundations terms before downloading. MarkTechPost noted the licensing point plainly when the release went out: the weights use the HAI-DEF Terms of Use, not the Apache 2.0 licence that Gemma 4 itself carries.

That distinction matters for public-sector deployment. Accepting a click-through licence is a step a ministry, an NGO or a county health team can take, but it ends in terms written for a general health AI foundation model rather than a redistribution licence. Read them before planning a tender around the weights.

The card also assigns responsibility in plain language. Developers are responsible for hosting, sandboxing and validating all code execution and database queries in their own secure environments. The model generates a FHIR query or a piece of Python; nothing about the release makes that query safe to run against a live record system. The card's own evaluation did the sandboxing in a harness, which is the pattern it expects a developer to reproduce.

The 8 December edge post, which covers how people will actually run this, is honest about its scope. It describes a developer showcase in Google AI Edge Gallery: a RAG wrapper over the public-domain CDC and NIH biosafety manual, sixth edition, indexed on-device with EmbeddingGemma 2, locked to five fixed example prompts. The post says so directly, that the showcase pairs fixed prompts with a bundled public-domain reference document strictly to illustrate retrieval. It is a demonstration of offline grounding, not a clinical tool.

The download counters suggest where the model is really being taken. On 23 December, Hugging Face reported 22,810 downloads for Google's own E4B repository and 18,866 for the 26B MoE repository. The community quantisations of the same weights report more: unsloth's 26B GGUF repository 898,183, its E4B GGUF 459,270, ggml-org's 26B GGUF 101,522, and LiteRT-LM's own E4B build 9,896. The counters are a thirty-day window and count fetch requests, not users, but most of the traffic is people taking somebody's quantised copy, which is what open weights do to a distribution.

## How to try it without a data centre

Four entry points, in order of how little hardware they need.

| What you have | Build | Size to download |
|---|---|---|
| Android or iOS phone, or a laptop you want to test offline | LiteRT-LM mixed 4/8-bit `.litertlm` from the litert-community repository | 4.69 GB |
| A CPU-only laptop with llama.cpp or Ollama | E4B UD-Q2_K_XL plus mmproj-F16 projector | 4.71 GB |
| A workstation with one 24 GB GPU | E4B bf16 safetensors, or UD-Q4_K_XL at 5.13 GB plus projector | 15.99 GB or 6.1 GB |
| A server with one 80 GB GPU | 26B MoE bf16 safetensors, or UD-Q4_K_XL at 17.01 GB | 51.61 GB |

The Apple Silicon route exists too: community MLX conversions cover both sizes, and the LiteRT-LM documentation covers the 4-bit build on macOS, Windows and Linux. The HAI-DEF Cookbook, linked from the announcement, has working examples of the tool-calling patterns, which have no equivalent in the previous generation.

Then the validation work, which is where a project succeeds or stalls.

- **Re-run a slice of your own questions before trusting a benchmark row.** Google does not state the harness behind the AfriMed-QA figure, so your prompt format and subset will not reproduce it exactly. A few hundred questions from your own caseload will tell you more than the card's 68.3.
- **Compare against the base model, not just against expectations.** Gemma 4 E4B scored 66.9 on AfriMed-QA and 48.7 on MedAgentBench. If your task gains nothing on a base-model comparison, the medical tuning is not what is helping.
- **Point generated FHIR and SQL at a stub server first.** The model writes queries; a schema error there is cheap to find and expensive to find on a live system.
- **Sandbox the Python.** The card says so, and the release's own evaluation shows the pattern: extract the calculation, execute it in an isolated process, validate the result, then show it to a clinician.
- **Keep the citations attached to the answer.** Grounding only helps if the passage the model cited is the passage the clinician checks, and if the reference document is the current version.
- **Decide about audio before choosing a size.** Only the 4B accepts audio, and at 10.6 to 17.6% word error it is a convenience rather than a replacement for a dedicated recogniser.

For a facility that already has a 24 GB GPU, the E4B in bf16 at 15.99 GB is the honest place to start: it is the reference build, no quantisation loss, and the card's validation was run on it. The 4.69 GB phone build is the one that changes what a project can promise outside the facility. Test it on the phone itself rather than on a laptop emulating one, because the memory ceiling is the constraint the build was made for.

## Key takeaways

| Point | What the evidence says |
|---|---|
| Release | General availability 3 December 2026, built on Gemma 4; total parameters 25.2B on the card, 25,805,936,206 in the safetensors file |
| Sizes | 26B MoE with 3.8B active per token, and a dense E4B at ~8B with 4.5B effective |
| Smallest usable build | 4.69 GB mixed 4/8-bit `.litertlm`, or 4.71 GB as a llama.cpp Q2_K_XL plus projector |
| Weight file, bf16 | 51.61 GB for the 26B MoE, 15.99 GB for the E4B, exactly 2.0000 bytes per parameter |
| Peak memory rule | The card's inference memory is 1.12 times the weight file at the quoted context lengths |
| Benchmark claims | All eight quoted relative gains reproduce from the card's own pairs, 8 of 8 |
| African benchmark | AfriMed-QA 68.3 at 4B against 66.9 for Gemma 4 E4B; the 2024 paper found sub-10B models in the 40 to 60% band |
| Licence | HAI-DEF Terms of Use, gated repositories, not Apache 2.0 |
| Biggest caveat | Every comparison is against Google's own models, and several tables are internal datasets |

## References

- Mahvar, Fereshteh and Maddie Traverse. *Introducing MedGemma 2: Our most capable open model for health AI developers*. Google Research blog, 3 December 2026 — [research.google](https://research.google/blog/introducing-medgemma-2-our-most-capable-open-model-for-health-ai-developers/)
- *Introducing MedGemma 2: our most advanced open model for healthcare*. The Keyword, Google, 3 December 2026 — [blog.google](https://blog.google/innovation-and-ai/technology/health/medgemma-2/)
- Dobo, Ander, Alice Zheng and Salil Tambe. *Bringing Health AI to the Edge with MedGemma 2*. Google Developers Blog, 8 December 2026 — [developers.googleblog.com](https://developers.googleblog.com/bringing-health-ai-to-the-edge-with-medgemma-2/)
- Health AI Developer Foundations. *MedGemma 2 model card* (benchmark tables, architecture, release history, 17 December 2026 revision) — [developers.google.com](https://developers.google.com/health-ai-developer-foundations/medgemma/model-card)
- Health AI Developer Foundations. *Terms of Use* — [developers.google.com](https://developers.google.com/health-ai-developer-foundations/terms)
- Google. *medgemma-2-26B-A4B-it* on Hugging Face (gated; parameters, file sizes and download counts read via the API, 23 December 2026) — [huggingface.co](https://huggingface.co/google/medgemma-2-26B-A4B-it)
- Google. *medgemma-2-E4B-it* on Hugging Face (gated; read via the API, 23 December 2026) — [huggingface.co](https://huggingface.co/google/medgemma-2-E4B-it)
- LiteRT-LM community. *medgemma-2-e4b-it-litert-lm* checkpoints — [huggingface.co](https://huggingface.co/litert-community/medgemma-2-e4b-it-litert-lm)
- unsloth. *medgemma-2-26B-A4B-it-GGUF* and *medgemma-2-E4B-it-GGUF* quantisations — [huggingface.co](https://huggingface.co/unsloth/medgemma-2-26B-A4B-it-GGUF)
- Olatunji, Tobi et al. *AfriMed-QA: A Pan-African, Multi-Specialty, Medical Question-Answering Benchmark Dataset*. arXiv:2411.15640, revised September 2025; ACL 2025 — [arxiv.org](https://arxiv.org/abs/2411.15640)
- Sellergren, Andrew et al. *An open vision-language model for diverse medical applications*. Nature Medicine 32, 3695-3704, 6 October 2026 — [nature.com](https://www.nature.com/articles/s41591-026-04626-w)
- Razzaq, Asif. *Google AI Releases MedGemma 2: Open Medical AI Model With Tool Calling*. MarkTechPost, 4 December 2026 — [marktechpost.com](https://www.marktechpost.com/2026/12/04/google-medgemma-2-open-medical-model/)
- Google. *MedGemma 2* on Google AI Edge, LiteRT-LM model page — [developers.google.com](https://developers.google.com/edge/litert-lm/models/medgemma-2)

## Related posts

- [Open Weights, 45 Seconds, 4 km Underground](/posts/open-weights-tb-screening-front-line/) — the previous generation of the same model family in a TB screening programme
- [A Sandbox Before the Ward: Kenya's Health AI Testbed and the Audit It Needs](/posts/kenya-health-ai-sandbox-audit/) — what a ministry would ask a maternal health model to prove
- [The Corpus Before the Chatbot: Reading the Three GenAI for Good Winners](/posts/genai-for-good-corpus-before-chatbot/) — reading a health or education AI claim by its dataset first
- [Wolof in Five Sizes: What Orange's Open-Weight Release Actually Gives You](/posts/wolof-five-sizes-orange-release/) — the same size-versus-capability arithmetic on a language release
