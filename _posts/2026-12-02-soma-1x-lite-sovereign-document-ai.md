---
title: "Two Billion Parameters for the Paper Archive: Reading Amini's Soma-1X Lite"
date: 2026-12-02 00:00:00 +0300
categories: [AI in Africa, AI Engineering]
tags: [document-ai, ocr, open-weights, african-languages, sovereign-ai, vision-language]
image:
  path: /assets/img/cover-soma-1x-lite-sovereign-document-ai.webp
  alt: "A scanned page marked with bounding boxes on the left, an arrow to structured table rows on the right"
---

## The archive was always the dataset

> **The short version**
> On 25 November 2026, African AI company Amini released Soma-1X Lite, a 2-billion-parameter vision-language model under Apache 2.0 that turns scanned pages into structured, machine-readable records. It runs on one GPU or a CPU, ships GGUF builds, reports 84.7 on olmOCR-Bench, and posts a 2.90% mean character error rate across ten African languages. This is a genuine win for builders. It is also not a straight-through pipeline, and the arithmetic below shows why.
{: .prompt-info }

Most of the world's institutional memory is still paper. Land registries, civil registers, cabinet papers, geological survey reports, hospital admission books, police diaries. A country can hold centuries of it and still be invisible to any model trained on the web, because a model learns from what it can read and those shelves are not readable yet.

That is the gap Soma-1X Lite addresses, and it is worth taking seriously for two reasons. First, the release is open weight and permissively licensed, so the capability is not rented from a vendor API. Second, the reported numbers include the awkward part most releases skip: transcription accuracy in scripts that no OCR benchmark was designed to test.

## What actually shipped

The specification matters more than the announcement, so here is the release read off the repository and the model card rather than the press release.

| Property | Value | Where it comes from |
|---|---|---|
| Parameters | 2 billion | Model card |
| Base model | Qwen/Qwen3.5-2B, fine-tuned | Repository metadata (`base_model`) |
| Licence | Apache 2.0 | Repository metadata (`license:apache-2.0`) |
| Task | Image to structured text: content, semantic blocks, bounding boxes, reading order | Model card |
| Tables and maths | Tables emitted as HTML, expressions as LaTeX | Model card |
| olmOCR-Bench | 84.7 | Amini's reported evaluation |
| OmniParse-Bench | 84.37, rising to 86.53 with a multi-pass harness | Amini's reported evaluation |
| African-language transcription | 2.90% mean character error rate, best in 7 of 10 languages | Model card, 435 held-out pages |
| Throughput | ~15,000 pages per hour on one NVIDIA RTX PRO 6000 | Amini |
| GPU compute cost | ~$0.22 per 1,000 pages | Amini |
| Deployment | Single GPU workstation, or CPU via GGUF in llama.cpp or Ollama | Model card, TechCabal |
| Published language tags | 13 total: en, fr, es plus sw, yo, ha, wo, ln, xh, af, rw, ny, sg | Repository metadata |

The metadata and the claim line up. The card says ten African languages; the repository carries exactly ten African language codes alongside English, French and Spanish. That consistency is a small thing, but it is the kind of check that catches a release whose evaluation set is broader than its tokenizer.

## A finetune, not a from-scratch model, and that is fine

The base model is Qwen3.5-2B, so this is a fine-tune, which the repository states plainly in `base_model_relation: finetune`. Some African-language releases do train from scratch, and that is a different and harder claim. Here the contribution is the document task, the training data drawn from real government archives, and the evaluation in scripts the base model barely saw. The training recipe on the card is supervised fine-tuning followed by reinforcement learning with verifiable rewards, weighted toward transcription fidelity, structural accuracy and spatial grounding.

For a reader deciding whether to use it, the provenance is good news. A 2B finetune is cheap to host, cheap to quantise and cheap to re-tune on a county's own forms. A from-scratch frontier effort would not be.

## Why 14.5% is the number that matters

Amini's framing is that countries which never fully digitised can skip a step, moving from analogue records directly to AI-ready data. The framing only holds if the resulting data is usable, and the baseline is bleak.

TechCabal, reporting the release, cites the 2019 Africa Open Data Index from Open Knowledge International: of 420 government datasets assessed across 30 African countries, only 14.5% were available in machine-readable formats. That is the real competitor here, not a rival OCR model. A PDF full of glyphs that only a human can read is not a dataset. It is a photograph of one.

Seen from that angle, the useful question is not whether Soma-1X Lite beats a frontier API by a few benchmark points. It is whether a ministry can take a million scanned pages and end up with rows it can query, filter and join, on hardware it controls, without shipping the archive to a foreign endpoint. The cost arithmetic on that question is almost trivial: at the published rate, a million pages is about 66.7 hours of GPU time and roughly $220 in compute. The expensive part was never the inference.

## The benchmark, read carefully

The headline is that Soma-1X Lite scores 84.7 on olmOCR-Bench, ahead of Gemini 3.8 Flash, GPT-5.5 and Claude Sonnet 5. The claim is Amini's, and the model card is unusually explicit about how the comparison was assembled: open-weight scores were taken from the olmOCR-Bench leaderboard on Hugging Face, while API model scores came from published third-party evaluations by Unsiloed AI, Interfaze and the Nanonets IDP leaderboard.

That is a defensible method and a fragile one. Cross-leaderboard comparisons mix harnesses. A model scored by its own authors on a public benchmark is not the same measurement as a model scored by a third party on the same benchmark, and the card's own wording, "in our reported evaluations", is the honest qualifier.

The multilingual evaluation is smaller than the headline suggests, and also more interesting. Five open models, 435 held-out document pages, ten African languages. That is roughly 43 pages per language. Enough to separate a model that handles Yoruba diacritics from one that mangles them. Not enough to promise a specific error rate on a specific registry's handwriting, paper stock and ink.

The card also says Soma was best in seven of ten languages. Read that sentence twice. A model can hold the lowest mean character error rate across a set and still lose three languages inside it, and the mean tells you nothing about which three. For a ministry whose archive is in one language, the mean is the wrong number to quote in a procurement memo. Ask for the per-language table, or run your own.

## The error budget: 2.9% is good, and still not straight-through

Here is where a release post usually stops and an engineering post should start. A 2.90% character error rate is the best of the five models tested, and it is still 29 wrong characters per thousand. Institutional records are exactly the setting where a single transposed digit matters, which is why TechCabal quotes Amini's head of data science on confidence scores and human-in-the-loop review rather than on straight-through automation.

Sizing that review burden is simple arithmetic. The script below assumes character errors are independent, which is a simplification, but it is enough to see the shape of the problem.

{% raw %}
```python
CER = 0.029  # Amini's reported mean character error rate, ten African languages

print(f"{'chars/page':>10} {'errors/page':>12} {'P(>=1 error)':>13}")
for chars in (800, 1500, 2500, 4000):
    print(f"{chars:>10} {chars * CER:>12.1f} {1 - (1 - CER) ** chars:>12.4%}")

print()
key_chars = 40
print(f"key fields only, 40 chars  -> {key_chars * CER:.2f} expected char errors per record")
print(f"compute cost, 1,000 pages  -> ${0.22:.2f}")
print(f"compute cost, 1M pages     -> ${1_000_000 / 1000 * 0.22:,.0f}")
print(f"hours at 15,000 pages/hour -> {1_000_000 / 15000:.1f}")
```
{% endraw %}

```
chars/page  errors/page  P(>=1 error)
       800         23.2    100.0000%
      1500         43.5    100.0000%
      2500         72.5    100.0000%
      4000        116.0    100.0000%

key fields only, 40 chars  -> 1.16 expected char errors per record
compute cost, 1,000 pages  -> $0.22
compute cost, 1M pages     -> $220
hours at 15,000 pages/hour -> 66.7
```

The second column is the one to sit with. At this error rate, a 2,500-character page carries about 72 wrong characters, and the probability that it carries at least one is, for practical purposes, one. Every page needs some review. The third line is the encouraging one: if you narrow the audit to the forty characters that matter on a form, name, date, identifier, amount, you are at roughly one expected error per record. That is a review gate a clerk can clear, not a re-typing job.

So the design that follows from the numbers is a field-level confidence gate, not a page-level pass or fail. Soma emits bounding boxes and confidence scores precisely so that a review interface can jump to the uncertain token and show it against the source scan. Amini's own description of the deployment is exactly that: users review, verify and correct against the original page.

> **What breaks without the gate**
> BusinessTech Africa made the same point in plainer language: the model's confidence scores "flag information that may need attention", and a wrongly captured figure in a geological report or a public register "can cause problems further down the line". A missing digit does not announce itself. It surfaces years later as a title dispute or a mispriced mineral tenement.
{: .prompt-warning }

## What character error rate does not tell you

Character error rate folds three different failures into one number: substitutions, insertions and deletions. For a registry, they are not interchangeable. A dropped line and a garbled line both cost characters, but only one of them leaves a gap you can notice, and CER rewards whichever produces fewer character edits. In general, a model that emits nothing at all scores better on the pages it refused than a model that emits something wrong, which is precisely backwards for a system whose job is to surface uncertainty.

The measure also treats a missing diacritic the same as a misread digit. A Yoruba name transcribed without its tone marks is still legible to a human reader and still a different string in a database index. The model card says Soma preserves language-specific characters and diacritics, and the 2.90% figure includes them, which cuts both ways: it is a harder test than plain ASCII OCR, and it is not a field-level guarantee.

Then there is the failure mode that vision-language models bring and classical OCR pipelines do not. A VLM can produce fluent, plausible text that was never on the page. Classical OCR fails loudly, emitting garbage where the ink was bad. A generative parser can fail quietly by inventing a surname that looks right. That asymmetry is why the bounding boxes matter more than the benchmark score: each extracted element is tied to a location on the original scan, so a reviewer can look at the paper and not at the model's confidence in itself.

## Designing the review gate

If every page needs a full re-read, the release saves nobody anything. The workable design is field-level gating: transcribe everything, auto-accept the fields the model is sure about, and route the rest to a clerk with the source page open beside them. The demo below models 50,000 fields drawn from two populations, 85% easy and a hard tail of 15%, then spends the review budget in confidence order and measures what is left.

{% raw %}
```python
import random

random.seed(42)
N = 50_000

# Two populations of fields: easy ones the model almost always reads
# correctly, and a hard tail. p = true probability the field is correct.
truth = []
for _ in range(N):
    if random.random() < 0.85:
        truth.append(random.uniform(0.97, 0.997))   # easy
    else:
        truth.append(random.uniform(0.30, 0.85))    # hard tail

confidence = truth                                  # calibrated scores
verdicts = [random.random() < p for p in truth]

order = sorted(range(N), key=lambda i: confidence[i], reverse=True)
baseline = 1 - sum(verdicts) / N

print(f"baseline field error, no gate: {baseline:.2%}")
print(f"{'review budget':>13} {'residual error':>15} {'error cut':>10}")
for budget in (0.0, 0.05, 0.10, 0.15, 0.25):
    accept = order[: int(N * (1 - budget))]
    residual = 1 - sum(verdicts[i] for i in accept) / len(accept)
    print(f"{budget:>12.0%} {residual:>14.2%} {1 - residual / baseline:>9.0%}")
```
{% endraw %}

```
baseline field error, no gate: 7.70%
review budget  residual error  error cut
          0%          7.70%        0%
          5%          4.88%       37%
         10%          2.77%       64%
         15%          1.60%       79%
         25%          1.47%       81%
```

The shape is the useful part. Spending 15% of the review budget in confidence order removes about four fifths of the field errors, and going past that buys almost nothing because the hard tail has already been cleared. The knee sits where the hard population ends. On a real collection, that knee is the number you want before you staff a digitisation project: it tells you how many clerks you need per million pages.

Two honest caveats. First, the demo assumes the confidence scores are calibrated, meaning a field scored 0.97 really is right 97% of the time. Real scores are frequently overconfident, and an overconfident gate does the worst thing available: it auto-accepts mistakes with a straight face. Bin accuracy against confidence on a few hundred of your own fields before trusting any threshold. Second, the demo assumes the ranking carries signal. If a vendor's confidence scores are noise, ranking buys nothing and the review budget degenerates into a random audit, which detects errors without removing them. Confidence quality is a measurable property, and it belongs in the trial, not the brochure.

## What the archive work looked like

The training story is the strongest part of the release because it is specific. Development started in Barbados, through the government's R.O.A.D. programme, which is preserving and digitising one of the most extensive archives of Atlantic slave-society records. Millions of pages, many handwritten, many fragile, some centuries old. Faded ink, annotations in the margins, tables drawn by hand, pages that were never flat.

Amini's chief executive, Kate Kallot, frames the constraint as the advantage: "We did not ask how big we could build. We asked how small we could build and still stand among the best in the world." Chereda Grannum, who manages the programme, describes the point of the work as more than retrieval, saying the records hold "the traces of human lives" and that making them searchable is part of restoring memory and dignity.

The commercial pipeline is running the same recipe elsewhere. Amini is working with Botswana's Ministry of Minerals and Energy on decades of geological reporting, borehole logs and hand-drawn maps, feeding extracted data into its Kanzi platform alongside drilling, geochemistry and satellite data. The Central African Republic is described as next. Whatever one thinks of the benchmark table, those are the document classes that break naive OCR: ruled ledgers, stamps, rotas, annotations and bilingual forms.

## A small model is a deployment decision, not a scoring one

The detail I would flag to any public-sector engineering team is the form factor. A 2B model that runs on a single workstation, or slowly on a CPU, with GGUF builds for llama.cpp and Ollama, changes who can hold the archive. It does not require a dedicated data centre. Documents can be processed offline, so records need not leave the jurisdiction at all.

That is a procurement argument before it is an accuracy argument. Most registries cannot send citizen records to a hosted endpoint, and most cannot afford a frontier API bill for a backfile of millions of pages either. Amini puts the cost at roughly a tenth of frontier models, and at the published rate the compute for a million pages is a rounding error next to the cost of the clerks who review it.

The honest caveat: throughput and cost figures are vendor measurements on named hardware, and a CPU deployment will be far slower than 15,000 pages an hour. Benchmark the machine you actually own.

## How to evaluate it for your own registry

If you are considering a document model for a real collection, the release gives you a template for the questions to ask. This is the checklist I would run, in order.

| Gate | Question | Why it decides the project |
|---|---|---|
| Licence | Is it Apache 2.0 or equivalent for commercial use? | Government digitisation is commercial use. This one clears it. |
| Provenance | Is it a finetune or trained from scratch? | A finetune is cheaper to host and easier to adapt; it also inherits base-model limits. |
| Per-language accuracy | What is the error rate for *your* language, not the mean? | The mean can hide the three languages it lost. |
| Audit surface | Does it emit confidence scores and bounding boxes? | Without them, review is a full re-read. With them, it is a queue. |
| Form factor | Can it run on hardware you control, offline? | Data residency is usually the binding constraint, not accuracy. |
| Benchmark provenance | Who ran the comparison, and on which harness? | Cross-leaderboard tables are indicative, not decisive. |
| Your own sample | How does it do on 200 pages of your file? | Every measurement above is someone else's corpus. |

The last row is the one that matters and the one nobody publishes. Forty-three pages per language is a signal. Two hundred pages of your own handwriting, your own ink and your own column layouts is evidence.

## Why this belongs in the positive column

An African company built a small, openly licensed model for the least glamorous task in AI, reading damaged paper, and published the weights, the inference instructions and the evaluation code so that a ministry or a university can check the claims instead of trusting them. That is the shape a useful release takes: modest compute, a narrow task, an artifact you can audit.

The results are real but bounded. 84.7 on a public benchmark, 2.90% mean character error rate on ten languages and 435 pages, roughly a tenth of frontier cost, on hardware a country can own. None of that removes the review gate, and the arithmetic above is the reason to keep it. What it does remove is the excuse that the archive is invisible because no one could read it.

## Key takeaways

| Point | Detail |
|---|---|
| What shipped | Soma-1X Lite: 2B vision-language model, Apache 2.0, fine-tuned from Qwen3.5-2B, released 25 November 2026 |
| Reported results | 84.7 olmOCR-Bench, 84.37 OmniParse-Bench (86.53 with multi-pass), 2.90% mean character error rate over ten African languages |
| Deployment | One GPU at ~15,000 pages/hour, or CPU via GGUF; offline capable |
| Economics | ~$0.22 of GPU compute per 1,000 pages, ~$220 and ~67 hours for a million pages |
| The catch | 2.9% still means ~72 wrong characters on a 2,500-character page; budget for field-level review, not straight-through ingestion |
| The gate | In the demo above, reviewing the lowest-confidence 15% of fields cut field errors by 79%; the knee sits at the share of genuinely hard records |
| The discipline | Check per-language error rates and benchmark provenance before quoting a mean |

## References

- Amini, "Introducing Soma-1X Lite: A 2B Model for Document Intelligence" — https://www.amini.ai/blog-post/introducing-soma-1x-lite-a-2b-model-for-document-intelligence
- Hugging Face model card, AminiTech/Soma-1X-lite (licence, base model, benchmarks, languages) — https://huggingface.co/AminiTech/Soma-1X-lite
- Amini release statement via APO Africa Newsroom, 25 November 2026 — https://www.africa-newsroom.com/press/amini-releases-soma-an-open-ai-model-to-take-nations-from-analogue-to-aiready
- TechCabal, John Adoyi, "Amini wants to turn Africa's paper archives into data for AI", 25 November 2026 — https://techcabal.com/2026/11/25/amini-africa-paper-archives-data-ai/
- SMBtech, "Amini's Soma-1X Lite open model turns paper archives into AI-ready data", 30 November 2026 — https://smbtech.au/news/aminis-soma-1x-lite-open-model-turns-paper-archives-into-ai-ready-data/
- BusinessTech Africa, "Amini develops AI tool to turn Africa's paper records into digital data" — https://www.businesstechafrica.co.za/article/amini-develops-ai-tool-to-turn-africas-paper-records-into-digital-data

## Related posts

- [Wolof in Five Sizes: Reading Orange's Licence Before the Benchmark](/posts/wolof-five-sizes-orange-release/) — the open-weight licence question for African-language models
- [Low-Resource NLP: What Actually Works](/posts/low-resource-nlp/) — why language coverage claims need per-language evidence
- [Three Rules and a Ballot Box: Auditing Labeling Functions Before You Train](/posts/weak-supervision-labeling-function-audit/) — auditing the data layer that feeds a model
- [Four Bits and a Half: What Quantization Actually Costs](/posts/four-bits-and-a-half/) — what shrinking a model does to its outputs
- [WHO Prequalifies AI TB Screening: What the Listing Does and Does Not Prove](/posts/who-prequalification-cad-tb-ai-screening/) — reading a global-health AI approval
