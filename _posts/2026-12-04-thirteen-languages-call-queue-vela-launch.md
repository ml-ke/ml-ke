---
title: "Thirteen Languages and a Call Queue: Reading Botlhale's Vela 4.0 Launch"
date: 2026-12-04 00:00:00 +0300
categories: [AI in Africa, AI Engineering]
tags: [speech recognition, african languages, south africa, evaluation, asr, call centres, code-switching]
image:
  path: /assets/img/cover-thirteen-languages-call-queue-vela-launch.webp
  alt: "A telephone handset feeding a waveform that splits into twelve labelled speech channels, with a thin stream bypassing the rack into an unlabelled bucket"
---

> **The short version**
> On 27 November 2026 the South African company Botlhale AI launched Vela 4.0 in Cape Town, with a second launch in Johannesburg on 3 December: a customer-support platform, in-call agents, and speech APIs for thirteen languages. It is the most concrete local-language voice stack a South African company has put in front of developers, and it lands on a real gap, since 8.7% of South Africans speak English at home and roughly nine in ten callers do not. What the launch does not publish is the number that decides whether you can route calls to it, which is how well it hears each of the thirteen. The census and one sample-size calculation can tell you which question to ask.

Vela began as a multilingual call-analytics tool: it transcribed contact-centre calls after the fact and surfaced repeat calls, difficult interactions and the reasons customers were ringing in. The interesting part of this launch is the move into the call itself. The company's new agents are meant to answer callers in their own language rather than only reviewing the conversation afterwards, and the speech models behind them are now sold as APIs that other people's products can call. That is a harder problem than analytics, because a transcript that arrives a minute late can be reviewed by a human, while a reply that arrives after the caller has started repeating themselves cannot.

## What shipped, and what was not published

Two independent South African outlets covered the launch, and they agree on the shape of it. BusinessTech Africa describes Vela 4.0 as an upgraded version of the support and call-analytics platform, plus Vela agents and APIs covering speech recognition, text-to-speech and translation. The Open Letter frames the same move more sharply: the analytics tool is becoming a tool that handles enquiries, and the company has moved from "here is what your customers said" to "here is the answer". The showcase ran at Workshop17 Watershed in Cape Town on Friday 27 November, and again in Johannesburg on Thursday 3 December.

The company is not new to this. BusinessTech Africa dates Botlhale to 2019 under Thapelo Nthite, and notes its place in Grindstone's tenth accelerator cohort in 2022/23. The Open Letter adds the recent record: the multilingual and African-language category at the South African AI Awards, and Innovation City's startup of the year in 2025.

What the launch did not include is the part an engineer needs. BusinessTech Africa states plainly that the company has not disclosed pricing, detailed performance specifications or customer names. As of checking, the product site still headlined Vela 3.0, so the marketing pages trail the announcement.

| Product | What it does | Detail published at launch |
|---|---|---|
| Vela 4.0 | Call analytics on recorded conversations | Version upgrade; no accuracy figures |
| Vela agents | Answer callers during the call | No latency, containment or hand-off figures |
| Speech APIs | ASR, text-to-speech, translation | Language list; early-access sign-up |

That is not a criticism of a launch event, which is a sales and partner moment rather than a paper. It does mean the language list is the only quantitative statement on offer, so it is worth reading closely.

## The thirteen, read against the census

The API page lists twelve African languages, Tshivenda, isiZulu, Afrikaans, Sesotho, Swahili, isiXhosa, Setswana, Sepedi, Xitsonga, Kinyarwanda, siSwati and isiNdebele, and the home page adds English (South Africa). That is thirteen, and it is a coherent commercial choice: ten of them are the African official languages that Stats SA enumerates, and the other two, Kinyarwanda and Swahili, are the languages of large migrant and cross-border populations. South African Sign Language, which Stats SA counts as the twelfth official language since July 2023, is not on the list, though it is spoken in 0.02% of households.

The useful question is what share of a call queue that list can hear. Stats SA's Census 2022 release gives the distribution of the language most often spoken in the household, so this is arithmetic rather than guesswork:

{% raw %}
```python
# Census 2022 (Stats SA, Tables 2.8 and 2.9): share of the population by the
# language most often spoken in the household, and the residual buckets that
# the report names separately.
NATIONAL = {
    "isiZulu": 24.4, "isiXhosa": 16.3, "Afrikaans": 10.6, "Sepedi": 10.0,
    "English": 8.7, "Setswana": 8.3, "Sesotho": 7.8, "Xitsonga": 4.7,
    "siSwati": 2.8, "Tshivenda": 2.5, "isiNdebele": 1.7, "Shona": 1.2,
    "Chichewa/Nyanja": 0.3, "Portuguese": 0.2, "Khoi, Nama and San": 0.01,
    "South African Sign Language": 0.02,
    "Other (Swahili and Kinyarwanda are not enumerated separately)": 0.4,
}

# The thirteen languages the speech APIs advertise: twelve African plus SA English.
ADVERTISED = ["isiZulu", "isiXhosa", "Afrikaans", "Sepedi", "Setswana", "Sesotho",
              "Xitsonga", "siSwati", "Tshivenda", "isiNdebele",
              "Kinyarwanda", "Swahili", "English"]

covered = sum(v for k, v in NATIONAL.items() if k in ADVERTISED)
official = sum(v for k, v in NATIONAL.items() if k in ADVERTISED and k != "English")
print(f"census shares sum to {sum(NATIONAL.values()):.2f}% (rounding)")
print(f"covered by the advertised list: {covered:.1f}%")
print(f"ten African official languages alone: {official:.1f}%")
print(f"english home language: {NATIONAL['English']}% "
      f"-> {100 - NATIONAL['English']:.1f}% speak something else at home")

print("\ncensus categories the list does not name:")
for k, v in sorted(NATIONAL.items(), key=lambda kv: -kv[1]):
    if k not in ADVERTISED and v >= 0.01:
        print(f"  {v:5.2f}%  {k}")

# Same arithmetic per province, Table 2.9: only the residual columns are needed,
# because every official-language column is on the advertised list.
RESIDUAL = {  # Shona, Chichewa, Portuguese, Khoi/Nama/San, Other, sign language
    "Western Cape":   [2.0, 0.5, 0.1, 0.00, 0.7, 0.01],
    "Gauteng":        [2.1, 0.6, 0.3, 0.01, 0.7, 0.02],
    "KwaZulu-Natal":  [0.3, 0.2, 0.1, 0.00, 0.2, 0.01],
    "Limpopo":        [1.6, 0.0, 0.0, 0.01, 0.4, 0.02],
    "Eastern Cape":   [0.5, 0.1, 0.0, 0.01, 0.4, 0.01],
    "North West":     [1.6, 0.2, 0.2, 0.01, 0.3, 0.03],
    "Mpumalanga":     [0.6, 0.1, 0.3, 0.01, 0.3, 0.02],
    "Free State":     [0.3, 0.0, 0.0, 0.01, 0.3, 0.01],
    "Northern Cape":  [0.4, 0.1, 0.1, 0.17, 0.3, 0.02],
}
print("\ncoverage of the advertised list by province:")
for prov, resid in sorted(RESIDUAL.items(), key=lambda kv: sum(kv[1])):
    print(f"  {prov:15s} {100 - sum(resid):5.1f}%  (gap {sum(resid):.1f} points)")
```
{% endraw %}

```text
census shares sum to 99.93% (rounding)
covered by the advertised list: 97.8%
ten African official languages alone: 89.1%
english home language: 8.7% -> 91.3% speak something else at home

census categories the list does not name:
   1.20%  Shona
   0.40%  Other (Swahili and Kinyarwanda are not enumerated separately)
   0.30%  Chichewa/Nyanja
   0.20%  Portuguese
   0.02%  South African Sign Language
   0.01%  Khoi, Nama and San

coverage of the advertised list by province:
  Free State       99.4%  (gap 0.6 points)
  KwaZulu-Natal    99.2%  (gap 0.8 points)
  Eastern Cape     99.0%  (gap 1.0 points)
  Northern Cape    98.9%  (gap 1.1 points)
  Mpumalanga       98.7%  (gap 1.3 points)
  Limpopo          98.0%  (gap 2.0 points)
  North West       97.7%  (gap 2.3 points)
  Western Cape     96.7%  (gap 3.3 points)
  Gauteng          96.3%  (gap 3.7 points)
```

Two things fall out. First, the list covers 97.8% of South African households, which is a genuinely strong number and is worth saying plainly: a vendor that shipped the ten African official languages plus English has covered almost the whole home-language map, and the "nine in ten South Africans do not speak English at home" line in the company's own pitch is confirmed by the census at 91.3%.

Second, the gap is not evenly distributed. The largest language the list does not name is Shona, at 1.2% nationally, and it is 2.1% of Gauteng and 2.0% of the Western Cape, which are the two provinces where a support line is most likely to be busy. Kinyarwanda and Swahili are covered, but the census does not enumerate them separately, so their South African population sits inside a residual bucket of 0.4% and nobody can tell you its size from public data.

## Coverage is a property of your queue, not the country

A national coverage figure is the wrong number to buy on, because the mix changes completely between provinces.

| Province | Largest home language | Second | Third | List coverage |
|---|---|---|---|---|
| Gauteng | isiZulu 23.1% | Sesotho 13.1% | Sepedi 12.6% | 96.3% |
| Western Cape | Afrikaans 41.2% | isiXhosa 31.4% | English 22.0% | 96.7% |
| KwaZulu-Natal | isiZulu 80.0% | English 14.4% | isiXhosa 3.1% | 99.2% |
| Limpopo | Sepedi 55.5% | Tshivenda 17.4% | Xitsonga 17.3% | 98.0% |
| Free State | Sesotho 72.3% | Afrikaans 10.3% | isiXhosa 5.5% | 99.4% |

Census 2022, Table 2.9. The coverage column applies the thirteen-language list to that province's residual categories.

Gauteng is the case that breaks a national average. It is the largest province by population, and no language reaches a quarter of it: isiZulu leads at 23.1%, then Sesotho at 13.1%, Sepedi at 12.6% and Setswana at 10.4%. A call centre in Johannesburg is running a genuinely multilingual queue in a way that one in KwaZulu-Natal, where four in five households speak isiZulu, simply is not. A Cape Town line sits between the two, with Afrikaans at 41.2% and isiXhosa at 31.4%.

The practical version of this section is one afternoon of work: take a month of your own calls, tag the language by hand on a random sample of a few hundred, and run the same sum with your numbers instead of the census. The answer you get is the only coverage figure that describes your queue.

## How many utterances to trust a per-language number

Coverage tells you which languages matter. It does not tell you whether the system hears them, and the second question has a sample-size answer that most launch material skips.

Word error rate is a proportion, so its confidence interval depends entirely on how many utterances you scored. For a language at 15% WER, a tight interval needs more data than people expect:

{% raw %}
```python
import math

Z = 1.96  # 95% interval

def half_width(p, n):
    """95% CI half-width, in percentage points, for a WER estimate p on n utterances."""
    return 100 * Z * math.sqrt(p * (1 - p) / n)

def n_needed(p, target_pp):
    """Utterances needed for a +/- target_pp interval on a WER of p."""
    h = target_pp / 100
    return math.ceil(Z**2 * p * (1 - p) / h**2)

def min_detectable(p1, p2, n):
    """Smallest WER gap two systems can resolve, n utterances each, in points."""
    se = math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)
    return 100 * Z * se

NEED = n_needed(0.15, 3)
print("utterances for +/-3 points at WER 0.15:", NEED)
print("utterances for +/-3 points at WER 0.10:", n_needed(0.10, 3))
print("half-width at n=200, WER 0.15:", round(half_width(0.15, 200), 1), "points")
print("smallest gap two systems resolve at n=200 (0.15 vs 0.20):",
      round(min_detectable(0.15, 0.20, 200), 1), "points")

SHARES = {"isiZulu": 24.4, "isiXhosa": 16.3, "Sepedi": 10.0, "Setswana": 8.3,
          "Sesotho": 7.8, "Xitsonga": 4.7, "siSwati": 2.8, "Tshivenda": 2.5,
          "isiNdebele": 1.7, "Shona": 1.2}

print(f"\nutterances a random national sample needs to yield {NEED} in each language:")
for lang, share in SHARES.items():
    print(f"  {lang:10s} {share:5.1f}% -> {math.ceil(NEED / (share / 100)):>7,} utterances")

POOL = math.ceil(NEED / 0.244)  # the isiZulu row above, i.e. 2,234
print(f"\nutterances per language inside a {POOL:,}-utterance random pool:")
for lang, share in SHARES.items():
    print(f"  {lang:10s} {round(POOL * share / 100):>4}")
```
{% endraw %}

```text
utterances for +/-3 points at WER 0.15: 545
utterances for +/-3 points at WER 0.10: 385
half-width at n=200, WER 0.15: 4.9 points
smallest gap two systems resolve at n=200 (0.15 vs 0.20): 7.4 points

utterances a random national sample needs to yield 545 in each language:
  isiZulu     24.4% ->   2,234 utterances
  isiXhosa    16.3% ->   3,344 utterances
  Sepedi      10.0% ->   5,450 utterances
  Setswana     8.3% ->   6,567 utterances
  Sesotho      7.8% ->   6,988 utterances
  Xitsonga     4.7% ->  11,596 utterances
  siSwati      2.8% ->  19,465 utterances
  Tshivenda    2.5% ->  21,800 utterances
  isiNdebele   1.7% ->  32,059 utterances
  Shona        1.2% ->  45,417 utterances

utterances per language inside a 2,234-utterance random pool:
  isiZulu     545
  isiXhosa    364
  Sepedi      223
  Setswana    185
  Sesotho     174
  Xitsonga    105
  siSwati      63
  Tshivenda    56
  isiNdebele   38
  Shona        27
```

That last table is the warning about test-set design. A genuinely large evaluation of 2,234 utterances, if drawn at random from the population, contains enough isiZulu to put a three-point interval on it and only about 38 isiNdebele utterances. To score isiNdebele as precisely as isiZulu you need roughly 32,000 recordings in the pool, or a quota design that deliberately over-samples the small languages. The over-sampling is correct methodology; it is also invisible in the published number, which is why the sample design matters as much as the sample size.

The other row is the one that kills vendor comparisons. At 200 utterances per language, the interval on a 15% WER is plus or minus 4.9 points, and the smallest gap between two systems that the set can resolve is 7.4 points. A launch claim that one model beats another by five points on a 200-utterance test set is inside the noise, however honestly it was measured.

Two caveats keep this honest. The interval above is the textbook normal approximation, which assumes independent utterances; when a handful of speakers dominate a small corpus, utterances are correlated and the true interval is wider, which is why bootstrap methods are the standard for ASR significance testing. And none of this is a claim about Vela, because the company has published no per-language error rates at all. It is the shape of the question you would ask of any vendor, including this one.

## Code-switching is the part the list cannot describe

Vela's original pitch was built around a specific behaviour: people switch languages mid-call, speak informally, and often call from noisy lines. That is the right thing to design for, and it is also the thing a language list cannot express.

The census question behind the 97.8% is which language is spoken *most often in the household*. It says nothing about switching, and switching is what a support line actually receives. A caller can open in isiZulu, give an account number in English and close in Sesotho, and a system that handles each of the three in isolation can still fail the call. The practical consequence is that 97.8% coverage is a lower bound on how complicated the audio is, not an upper bound on how well it will be handled.

If you are evaluating a stack for this, the metric that matters is not global WER but error at the switch points, and the design question is where language identification sits. A pipeline that tags one language per turn will mis-transcribe a sentence that starts in one language and ends in another, while a segment-level tag survives it at the cost of more calls to the model. Neither is wrong, but the difference shows up in the transcripts, and it is worth asking which one you are buying.

## The pilot is cheaper than the benchmark

Everything so far is about reading somebody else's number. If you are the buyer, you can generate a better one, and the product's own history says how. Vela's original job was to surface repeat calls, the same customer ringing back about the same thing. That is a behavioural metric, it needs no annotation, and it is already sitting in the analytics half of the same platform.

| Signal | What it captures | Why it survives a vendor benchmark |
|---|---|---|
| Repeat call within seven days, same account | Whether the first answer resolved the issue | Depends on your queue, not on a test set |
| Escalation after the agent replies | Whether the agent knew where its competence ended | Measures the hand-off, which no WER reports |
| Share of calls with at least one language switch | Whether your audio looks like the audio the model was scored on | Hand-tag a hundred calls and you have the answer |
| Median handle time | What the automation actually saves | Includes the silence the caller hears |

The design that makes this credible is boring and worth stating: route a share of traffic to the agent, keep the rest on the existing path, and compare repeat-call rates over a few weeks. A before-and-after comparison against last quarter will be confounded by seasonality, promotions and whatever else changed in the queue; a split test will not. The analytics layer supplies the outcome measure, so the cost of the pilot is mostly the tagging and the waiting.

## What to ask before you route calls to it

The launch material gives you a language list and an early-access form. Here is the rest of the checklist, in the order that a pilot would surface it.

| Question | Why it decides the pilot |
|---|---|
| Per-language WER, on how many utterances, sampled how? | Below about 500 utterances per language the number is not resolvable; a quota design is a good sign, a bare average is not |
| Measured on 8 kHz telephony audio or on clean recordings? | Contact-centre audio is narrowband and compressed; studio benchmarks flatter every system |
| Is language ID per turn, per segment, or left to the caller? | Decides whether a mid-sentence switch survives transcription |
| What is the time from end of speech to first audio back? | The caller's patience, not the model's accuracy, is what fails first on a live call |
| Does the TTS voice list match the ASR list? | They often do not; half a loop is not a loop |
| Where is the audio processed, and how long is it retained? | POPIA obligations attach to recordings of identifiable callers |

The latency row deserves the emphasis, because it is the difference between the two products. Post-call analytics can batch, retry and compress; an in-call agent has one shot at a reply, and every extra second of endpointing is a second of silence the caller hears. Asking for a measured end-to-end figure, not a model-inference figure, is the single most useful question in that table.

## What is genuinely good here

The negative reading of this launch is that a vendor shipped a language list and no numbers. The positive reading is more accurate and more interesting. A South African company that started in 2019 with call analytics has shipped in-call agents in twelve African languages plus English, on top of a contact-centre industry that employed about 150,000 people in 2024. Local-language voice is exactly the place where the gap between a demo and a product is widest, because the failure mode is silent: an English-first system transcribes the English half of a mixed call fluently and drops the rest, and the transcript looks fine until somebody reads it.

Covering the ten African official languages is not a marketing rounding. It is 89.1% of South African households on the census categories alone, and 97.8% with English, which leaves very little of the household map outside the list. The remaining work is the work every speech vendor has: publish the per-language numbers, say what audio they were measured on, and describe what happens at a switch point. The list is the easy part, and this one is better than most.

## Key takeaways

| Point | Number |
|---|---|
| Launch | Vela 4.0, agents and speech APIs, Cape Town 27 Nov 2026, Johannesburg 3 Dec 2026 |
| Languages advertised | 13: twelve African plus English (South Africa) |
| Household coverage of that list | 97.8% nationally, 96.3% in Gauteng, 99.4% in Free State |
| Largest language not named | Shona, 1.2% nationally, 2.1% in Gauteng |
| Utterances for a three-point interval at 15% WER | 545 per language |
| Smallest gap resolvable at 200 utterances | 7.4 points |
| Published per-language accuracy | None at launch |

## References

BusinessTech Africa, "Botlhale AI launches new tools to bring African languages into customer service", 3 December 2026 — https://www.businesstechafrica.co.za/article/botlhale-ai-launches-new-tools-to-bring-african-languages-into-customer-service

The Open Letter, "Botlhale AI launches Vela 4.0 to answer customers in their home language" — https://theopenletter.io/p/botlhale-vela-launch

Botlhale AI, speech API and supported-languages page — https://botlhale.ai/speech-apis/

Statistics South Africa, *Census 2022: Statistical Release P0301.4*, Tables 2.8 and 2.9 — https://census.statssa.gov.za/assets/documents/2022/P03014_Census_2022_Statistical_Release.pdf

Bisani and Ney, "Bootstrap estimates for confidence intervals in ASR performance evaluation", ICASSP 2004 — http://www-i6.informatik.rwth-aachen.de/PostScript/InterneArbeiten/Bisani_BootstrapEstimatesForConfidenceIntervalsInASRPerformanceEvaluation_ICASSP_2004.pdf

## Related posts

- [Wolof in five sizes: what Orange's open-weight release actually gives you](/posts/wolof-five-sizes-orange-release/)
- [Same script, fifty-one answers: what Morocco's open Darija release actually solves](/posts/morocco-darija-speech-stack/)
- [Ten African startups, one constraint map](/posts/google-africa-applied-ai-lab-cohort/)
- [Two billion parameters for the paper archive: reading Amini's Soma-1X Lite](/posts/soma-1x-lite-sovereign-document-ai/)
