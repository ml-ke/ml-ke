---
title: "A Calcium Score of Zero: what a second number adds to a routine heart scan"
date: 2027-01-01 00:00:00 +0300
categories: [Machine Learning, Data Science]
tags: [medical imaging, risk prediction, clinical validation, statistics, cardiovascular, oxford, jama cardiology]
image:
  path: /assets/img/cover-calcium-score-zero-second-number.webp
  alt: "A calcium report card reading zero beside a ring of forty-five tiles with ten lit, and two bars marking 1.4 and 4.0 deaths per thousand patient-years"
---

> **The story, in one paragraph.**
> On 29 December the Guardian reported a new AI tool from Oxford that finds hidden heart inflammation in routine heart scans years before a heart attack. The paper behind it appeared in JAMA Cardiology on 11 November 2026, seven weeks earlier: a non-contrast CT fat-attenuation score trained on 6,818 patients and tested on 19,110, with a median 6.7 years of follow-up, 536 cardiovascular deaths and 1,727 major events. Adding the score to a calcium score moves the area under the curve from 0.76 to 0.80. Among people with a calcium score of zero, it separates a group with a death rate of 4.0 per 1,000 patient-years from the rest at 1.4, and 44.9% of that group's 89 deaths fall in the flagged share, which the paper's own rates put at about 22% of the group. That is a real finding and a modest one, and the distance between the two readings is arithmetic.
{: .prompt-info }

The scan in question is ordinary and old. A calcium score comes from a CT of the heart taken without a contrast injection, gated to the heartbeat, and reported as an Agatston number: the total burden of calcified plaque across the coronary arteries. Clinicians already act on it, and its most reassuring value, written on a large share of reports every year, is zero.

Zero gets read as an all-clear more readily than the evidence supports. In the cohort this post is about, 42% of the cardiovascular deaths and 51% of the major cardiovascular events occurred in people whose calcium score sat below 100 Agatston units, the mildest category. The joint first author, Dr Kenneth Chan, put it the way the release did: "A calcium score of zero is reassuring, but it does not mean that someone has no risk of a future heart attack."

The second number is inflammatory. Fat immediately around an inflamed coronary artery shifts toward higher attenuation, and that shift is quantified by the fat attenuation index, FAI. On contrast-enhanced coronary CT angiography the score has years of prognostic work behind it. Reading the same signal from the non-contrast scan is what the new paper claims, and if it holds it is a good thing: no dye, no extra radiation, no second appointment, a second read of an image that is already on disk.

## A zero calcium score, and a second number

Contrast-enhanced CT angiography (CCTA) needs an intravenous injection, an extra scan, and a specialist read. The non-contrast calcium scan is the cheaper study, the one health systems already run for risk assessment, and its images have been sitting in archives for two decades.

The model in the paper is a deep-learning segmentation pipeline. It was trained in a derivation cohort of 6,818 patients to find the lumen and the perivascular fat interface on non-contrast CT, with what the methods call artificial generative contrast used to help delineate the two. The FAI score for each artery comes out of a research version of the CaRi-Heart device, and the mean of the three artery scores is the number that enters the statistics.

The output is not a yes or no. It is a continuous score, reported against a percentile, and the paper cuts at the 75th to describe who is above it. For a reader following this class of work, that detail sets up everything below, because a continuous score that flags roughly a fifth of a group is a different product from a test that gives a clean answer.

## Two stories, one research programme

The December coverage described two different products, and the difference between them is the contrast injection.

| date | what happened |
|---|---|
| July 2026 | the same result presented at the SCCT meeting, reported by TCTMD on 22 July: 19,159 patients, 9 UK centres, 6.8 years |
| 1 October 2026 | paper accepted, JAMA Cardiology |
| 11 November 2026 | published online, open access, doi 10.1001/jamacardio.2026.5006 |
| 11 November 2026 | Oxford BRC release, with the line that further research is needed before the technology could be widely used in primary prevention or screening |
| 2 December 2026 | NICE recommends CaRi-Heart, the contrast-scan version, for everyone having a cardiac CT after chest pain |
| 29 December 2026 | Guardian report on the non-contrast model, headlined "New AI tool spots heart inflammation years before it can cause heart attack" |
| 31 December 2026 | Guardian article last modified |

The 2 December story is the regulatory one, and it concerns the older device. CaRi-Heart reads a contrast CCTA, and NICE's recommendation covers everyone in England who gets that scan after chest pain, around 300,000 people a year according to the British Heart Foundation. The same release reports an NHS England pilot of more than 1,600 participants in which about half were started on a statin or had their dose increased after the score reclassified them. The modelled benefit, from the Oxford team rather than from a randomised trial, is 12% of cardiac deaths and 11% of heart attacks prevented.

The 29 December story is a research result, not a deployment. The non-contrast score has no NICE recommendation, and the release for the paper says in plain words that further research is needed before it could be used for primary prevention or screening. Dates matter here in the way they usually do: "new" describes the news cycle, not the publication, and the paper is seven weeks old. The conference version reported in July also carried slightly different numbers, 19,159 patients at nine UK centres with 6.8 years of median follow-up, against 19,110 and 6.7 in the journal. Version drift between an abstract and a paper is ordinary; quote the version you read.

## What the cohort prints

The study is a cohort analysis inside ORFAN, the Oxford Risk Factors and Non-Invasive Imaging study, which enrolled consecutive patients scanned clinically between 2010 and 2021. The unit is a person who was referred for a scan, not a healthy volunteer. That distinction returns in the limitations.

| quantity | printed value |
|---|---|
| derivation cohort | 6,818 patients |
| external validation cohort | 19,110 patients, median age 56, 48.6% female |
| follow-up | median 6.7 years, interquartile range 4.6 to 10.0 |
| events | 536 cardiovascular deaths, 1,727 major adverse events |
| outcomes | primary: cardiovascular death; secondary: MACE (heart attack, new heart failure, or cardiovascular death) |
| discrimination, cardiovascular death | AUC 0.76 with the calcium score alone; 0.81 adding the CCTA FAI score; 0.80 adding the non-contrast FAI score |
| hazard ratio per standard deviation, calcium score of zero | 1.54 (95% CI 1.40 to 1.70) contrast version; 1.59 (1.40 to 1.81) non-contrast version |
| reclassification of deaths, calcium score of zero | 46.1% moved to high or very high risk by the contrast score; 44.9% by the non-contrast score |
| reclassification of deaths, calcium score 1 to 99 | 45.7% and 44.2% |
| net reclassification index, no plaque present | 0.29 (0.22 to 0.34) and 0.29 (0.23 to 0.35) |
| death rate, calcium score of zero | 1.4 per 1,000 patient-years, rising to 4.0 above the 75th percentile |
| event rate, calcium score of zero | 5.9 per 1,000 patient-years, rising to 13.3 above the 75th percentile |

Four things in that table are worth reading twice. The validation cohort is nearly three times the derivation cohort, and it is external, which is the design that usually catches a model that memorised one scanner. The hazard ratios are per standard deviation, so they describe a shift along a continuous score rather than a jump between two boxes. The AUC gain is 0.04 in the comparison that matters for the new tool. And the largest reclassification shares sit where the calcium score is least informative, at zero and at 1 to 99.

```python
# JAMA Cardiology, published online 11 November 2026: the ORFAN external
# validation cohort. Printed: 19,110 patients, median 6.7 years, 536 CV deaths,
# 1,727 MACE, 89 CV deaths at CAC 0 and 138 at CAC 1-99, with 44.9% and 44.2%
# of those deaths above the 75th percentile of the non-contrast FAI score.
import math

N, DEATHS, MACE, YEARS = 19_110, 536, 1_727, 6.7
ZERO_DEATHS, MILD_DEATHS = 89, 138


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (mid - half) * 100, (mid + half) * 100


print(f"cohort {N:,} patients, {YEARS} years median follow-up")
print(f"CV deaths {DEATHS} ({DEATHS / N:.1%}), MACE {MACE} ({MACE / N:.1%})")
print(f"deaths per 1000 patient-years: {DEATHS / (N * YEARS) * 1000:.1f}")
below = ZERO_DEATHS + MILD_DEATHS
print(f"CV deaths below CAC 100: {below} of {DEATHS} = {below / DEATHS:.1%} (paper prints 42%)")
for label, k, pct in (("CAC 0", ZERO_DEATHS, 44.9), ("CAC 1-99", MILD_DEATHS, 44.2)):
    hits = round(k * pct / 100)
    lo, hi = wilson(hits, k)
    print(f"{label:<8} {pct}% of {k} deaths = {hits} flagged; Wilson 95% CI [{lo:.1f}, {hi:.1f}]")
```

```
cohort 19,110 patients, 6.7 years median follow-up
CV deaths 536 (2.8%), MACE 1727 (9.0%)
deaths per 1000 patient-years: 4.2
CV deaths below CAC 100: 227 of 536 = 42.4% (paper prints 42%)
CAC 0    44.9% of 89 deaths = 40 flagged; Wilson 95% CI [35.0, 55.3]
CAC 1-99 44.2% of 138 deaths = 61 flagged; Wilson 95% CI [36.2, 52.5]
```

Two checks pass in that block. The 42% in the key points is 227 deaths of 536, which is 89 in the zero-calcium group plus 138 in the mild group. And the 44.9% is 40 deaths of 89, an interval that runs from 35% to 55%: the point estimate carries a wide band because the event count is small. A single-centre audit that flagged 45% of zero-calcium deaths would sit comfortably inside that band on 89 events, and so would a result of 35%.

## The arithmetic behind a zero calcium score

The pair of rates the paper prints for a calcium score of zero, 1.4 and 4.0 per 1,000 patient-years, is where a reader can test how the score behaves. Two questions follow: how big is the flagged group that produces the second rate, and what does the split mean for a person who gets stuck with a flag.

The paper prints the share of deaths (44.9% of 89) and the two rates, but not the share of patients flagged. The two together pin that share down, on the assumption that the printed rates describe the whole zero-calcium group.

```python
# Rates the paper prints for a CAC score of zero, per 1000 person-years,
# and what the two printed shares say about how many patients were flagged.
HORIZON = 6.7
RATE_REST_D, RATE_FLAG_D = 1.4, 4.0
RATE_REST_M, RATE_FLAG_M = 5.9, 13.3
DEATH_SHARE = 0.449  # of the 89 CV deaths at CAC 0, above the 75th percentile

print(f"CV death {RATE_REST_D} -> {RATE_FLAG_D} per 1000 py = {RATE_FLAG_D / RATE_REST_D:.2f}x")
print(f"MACE {RATE_REST_M} -> {RATE_FLAG_M} per 1000 py = {RATE_FLAG_M / RATE_REST_M:.2f}x")
print(f"over {HORIZON} years at those rates: "
      f"{RATE_REST_D * HORIZON / 1000:.2%} rest, {RATE_FLAG_D * HORIZON / 1000:.2%} flagged")

# Share flagged, s, consistent with both printed numbers:
#   s * RATE_FLAG_D / (s * RATE_FLAG_D + (1 - s) * RATE_REST_D) = DEATH_SHARE
s = DEATH_SHARE * RATE_REST_D / (RATE_FLAG_D * (1 - DEATH_SHARE) + DEATH_SHARE * RATE_REST_D)
print(f"share flagged implied by 4.0 vs 1.4 and a 44.9% death share: {s:.1%}")
print(f"if a full quartile were flagged the death share would be "
      f"{0.25 * RATE_FLAG_D / (0.25 * RATE_FLAG_D + 0.75 * RATE_REST_D):.1%}")
print(f"flag rate {s:.1%} against {DEATH_SHARE:.1%} of deaths: LR+ {DEATH_SHARE / s:.2f}, "
      f"LR- {(1 - DEATH_SHARE) / (1 - s):.2f}")

# Illustrative: a treatment that cuts risk by a quarter, applied only to the flagged group.
absolute = RATE_FLAG_D * HORIZON / 1000
print(f"absolute risk flagged over {HORIZON} years {absolute:.2%}; "
      f"NNT at 25% relative reduction = {1 / (absolute * 0.25):.0f}")
```

```
CV death 1.4 -> 4.0 per 1000 py = 2.86x
MACE 5.9 -> 13.3 per 1000 py = 2.25x
over 6.7 years at those rates: 0.94% rest, 2.68% flagged
share flagged implied by 4.0 vs 1.4 and a 44.9% death share: 22.2%
if a full quartile were flagged the death share would be 48.8%
flag rate 22.2% against 44.9% of deaths: LR+ 2.02, LR- 0.71
absolute risk flagged over 6.7 years 2.68%; NNT at 25% relative reduction = 149
```

The arithmetic says the flagged group is about a fifth of the zero-calcium patients, not a quarter, and that 44.9% of deaths in a fifth of patients is a likelihood ratio of 2.02. A negative result multiplies the odds by 0.71, a reduction of 29%. This is the profile of a risk-enhancing factor, which is exactly the phrase the paper uses in its conclusions, and not the profile of a test that rules risk in or out.

The absolute figures keep the picture honest. Over 6.7 years the flagged group's death rate is 2.68% and the rest's is 0.94%. If a statin cut risk by a quarter, and only the flagged group took one, you would treat 149 flagged patients to prevent one cardiovascular death over that horizon. That number is not in the paper, and it is illustrative rather than a result. It is the number a clinic has to live with, one flag per 4.5 patients scanned, one death prevented per 149 flags.

## How many scans sit behind one reclassified death

The last arithmetic is the one a service manager asks about: how many scans a clinic feeds the model to surface one death that the calcium score alone would have called low risk. This needs one derived number, the size of the zero-calcium group, which the paper does not print. It follows from the deaths and the mean rate.

```python
# Two derived quantities the paper does not print: roughly how large the CAC-0
# group is, and how many scans sit behind one reclassified death.
# Assumptions: the printed rates apply across the whole CAC-0 group, the only
# split is the flagged share solved in the previous block, and the median
# follow-up stands in for everyone (89 deaths at 6.7 years).
DEATHS, HORIZON = 89, 6.7
RATE_REST_D, RATE_FLAG_D = 1.4, 4.0
S = 0.2222          # share flagged, from the 44.9% death share and 4.0 vs 1.4
FLAGGED_DEATHS = 40 # 44.9% of 89

mean_rate = S * RATE_FLAG_D + (1 - S) * RATE_REST_D
person_years = DEATHS / (mean_rate / 1000)
patients = person_years / HORIZON
print(f"mean CAC-0 death rate {mean_rate:.2f} per 1000 py -> "
      f"{person_years:,.0f} person-years, about {patients:,.0f} patients")
print(f"that is {patients / 19_110:.0%} of the 19,110-patient cohort (not printed in the paper)")
print(f"flagged patients {patients * S:,.0f}; one reclassified death per "
      f"{patients * S / FLAGGED_DEATHS:.0f} flagged scans, or {patients / FLAGGED_DEATHS:.0f} CAC-0 scans")
print(f"patients needed to scan to find one flagged: {1 / S:.1f}")
```

```
mean CAC-0 death rate 1.98 per 1000 py -> 45,001 person-years, about 6,717 patients
that is 35% of the 19,110-patient cohort (not printed in the paper)
flagged patients 1,492; one reclassified death per 37 flagged scans, or 168 CAC-0 scans
patients needed to scan to find one flagged: 4.5
```

None of that is a headline figure, and the assumptions are doing visible work: the median follow-up stands in for every patient, the 22.2% split carries the rounding of the solve above, and a stratum-specific share could move both numbers. Read it as order of magnitude. One reclassified death per 168 zero-calcium scans, or per 37 flagged ones, is what these rates imply when nothing else is going on.

Two consequences follow. First, the flag is common enough to be a workflow question, roughly one scan in four or five, not a rare specialist referral. Second, the yield per flag is small in absolute terms, which is why the paper's conclusion says "risk-enhancing factor that may prompt intensification of established, evidence-based preventive measures" and not "screening test" or "gatekeeper for statins". The phrase choice is the study's own honesty.

## What the paper does not claim

The cohort was symptomatic people referred for a CT angiogram, so the study cannot say what the score does in a symptom-free population. The authors say so: the population "comprised symptomatic individuals with clinical indication for CCTA, potentially limiting generalisability to subclinical primary prevention populations". The Oxford release's next-steps line is the same point in plainer words. The non-contrast scans are also reconstructed at 2 to 3 mm, against 0.6 to 0.75 mm for the contrast study, so the model works with lower resolution and more partial-volume artefact.

There is no trial here. The paper shows that a score predicts, in a cohort, and that it reclassifies. It does not show that acting on it prevents anything; the modelled 12% figure belongs to the older contrast device, not to the non-contrast score.

Disclosures are heavy and worth naming. Several authors are Caristo Diagnostics employees, founders or shareholders, others report paid advisory roles or stock options, patents are licensed to the company, and the score in the paper was computed with a research version of the Caristo device. Dr Charalambos Antoniades, the senior author, reports grants and personal fees from Caristo. This is normal for a translation study from a university spin-out; it also means the independent replication the paper asks for, in a symptom-free population, has not happened yet.

The quotes are worth separating too. "Years before" is supportable: the median follow-up is 6.7 years. The BHF release describes the contrast tool as able to predict "heart attacks a decade in advance", which is a claim about CaRi-Heart reading a contrast scan, and the November paper reports 6.7 years of median follow-up for the non-contrast score. The word the senior author used in the November release was "potential". Also worth noting: across coronary calcification categories the score's relative contribution weakens as calcium rises. The effect is strongest where the calcium score is least informative, at zero.

## How to use this

If you are building any clinical risk model, the paper is a useful template and the arithmetic above is the checklist to bring to the next one.

1. **Ask for the calibration-free numbers first.** AUC, the net reclassification index, the reclassification of events, and absolute rates per 1,000 patient-years are four different answers to four different questions. The paper prints all four: AUC 0.76 to 0.80, index 0.29 in people with no plaque, 44.9% of deaths reclassified, 1.4 to 4.0 per 1,000 patient-years.
2. **Ask what share of the group is flagged.** A likelihood ratio cannot be read until you know the flag rate. Here the release prints the reclassification share and the rates, and the flag rate has to be derived; a clinic cannot plan capacity from a number it is not given.
3. **Hold the events count next to the percentage.** 44.9% is 40 deaths, interval 35.0 to 55.3. The confidence interval, not the percentage, is the honest statement about what the study knows.
4. **Ask where the model was trained and what the method calls the reference.** This one was trained on 6,818 and tested on 19,110 patients from 27 institutions, and its reference was an established score from the same lab. That is good design; an independent external score would be better.
5. **Read the funding and disclosure lines before the discussion.** They tell you whether the conclusion is the paper's own or the company's.

For a health system with expensive imaging, the appeal is straightforward. A non-contrast calcium scan needs no contrast agent, no additional radiation and no extra appointment, and the score is computed from an image that already exists. That is the difference between a tool that can only be used where a cardiac CT angiography service exists and one that could run on scans an ordinary district hospital already takes. It does not yet justify a change in care, because no one has shown that the flag changes what happens to the patient. What it does justify is the next study, in a symptom-free population, with the same arithmetic printed alongside the AUC.

## Key takeaways

| what is new | what the numbers are | what to check next |
|---|---|---|
| a non-contrast CT score for coronary inflammation, published 11 November, reported 29 December | trained on 6,818 patients, tested on 19,110, 6.7 years of follow-up | the "new" date is a news cycle; the paper is seven weeks old |
| calcium score of zero is not zero risk | 42% of cardiovascular deaths and 51% of major events occur below a calcium score of 100 | 44.9% of the 89 zero-calcium deaths were flagged, in a group about 22% of the cohort |
| discrimination improves over calcium alone | AUC 0.76 to 0.80 (non-contrast) or 0.81 (contrast) | a 0.04 gain, from a score with a hazard ratio of 1.59 per standard deviation |
| the risk split is real at zero calcium | 1.4 to 4.0 deaths per 1,000 patient-years; 5.9 to 13.3 events | likelihood ratio 2.02; absolute risk 0.94% to 2.68% over 6.7 years |
| the volume a service would need | about 1 reclassified death per 168 zero-calcium scans, 37 flagged | derived here under stated assumptions, not printed in the paper |
| what it is not | no trial, no primary-prevention population, no NICE recommendation for this version | the contrast device was approved on 2 December; this score is research-grade |

## References

1. Chan K, Gissler MC, Sobirov I, et al. "Assessment of Coronary Inflammatory Risk From Noncontrast Cardiac Computed Tomography." JAMA Cardiology, published online 11 November 2026 — [jamanetwork.com](https://jamanetwork.com/journals/jamacardiology/fullarticle/2856456)
2. Same paper, full text and disclosures — [PMC13756199](https://pmc.ncbi.nlm.nih.gov/articles/PMC13756199/) and [PubMed 43013289](https://pubmed.ncbi.nlm.nih.gov/43013289)
3. Andrew Gregory, "New AI tool spots heart inflammation years before it can cause heart attack." The Guardian, 29 December 2026, modified 31 December 2026 — [theguardian.com](https://www.theguardian.com/society/2026/dec/29/new-ai-tool-spots-heart-inflammation-years-before-it-can-cause-heart-attack)
4. NIHR Biomedical Research Centre: Oxford, "Standard non-contrast CT scans reveal hidden coronary inflammation, research shows" (11 November 2026) — [oxfordbrc.nihr.ac.uk](https://oxfordbrc.nihr.ac.uk/standard-non-contrast-ct-scans-reveal-hidden-coronary-inflammation-research-shows/)
5. Radcliffe Department of Medicine, "Research shows for the first time that standard non-contrast CT scans can be analysed by AI to reveal hidden coronary inflammation" — [rdm.ox.ac.uk](https://www.rdm.ox.ac.uk/news/research-shows-for-the-first-time-that-standard-non-contrast-ct-scans-can-be-analysed-by-ai-to-reveal-hidden-coronary-inflammation)
6. NIHR BRC Oxford, "Groundbreaking AI technology that predicts heart attack risk approved for NHS use" (2 December 2026) — [oxfordbrc.nihr.ac.uk](https://oxfordbrc.nihr.ac.uk/groundbreaking-ai-technology-that-predicts-heart-attack-risk-approved-for-nhs-use/)
7. British Heart Foundation, "AI technology that predicts heart attacks approved for NHS use" (2 December 2026) — [bhf.org.uk](https://www.bhf.org.uk/what-we-do/news-from-the-bhf/news-archive/2026/december/ai-technology-that-predicts-heart-attacks-approved-for-nhs-use)
8. University of Oxford, "AI technology that predicts heart attack risk approved for NHS use" (2 December 2026) — [ox.ac.uk](https://www.ox.ac.uk/news/2026-12-02-ai-technology-that-predicts-heart-attack-risk-approved-for-nhs-use)
9. Chan K, Wahome E, Tsiachristas A, et al. "Inflammatory risk and cardiovascular events in patients without obstructive coronary artery disease: the ORFAN multicentre, longitudinal cohort study." The Lancet, volume 403, 15 June 2024 — [thelancet.com](https://www.thelancet.com/journals/lancet/article/PIIS0140-6736(24)00596-8/fulltext)
10. IBTimes UK, "Oxford Scientists Develop AI Tool Using 19,000 Patient Scans to Detect Hidden Heart Attack Risk Years Early" (30 December 2026) — [ibtimes.co.uk](https://www.ibtimes.co.uk/oxford-ai-detects-hidden-heart-inflammation-1841819)
11. TCTMD, "Quantifying Inflammation Can Add to CV Risk Prediction Even in No-Contrast Scans" (22 July 2026) — [tctmd.com](https://www.tctmd.com/news/quantifying-inflammation-can-add-cv-risk-prediction-even-no-contrast-scans)

## Related posts

- [Ten Zones Out of 519: what an 83.3% outbreak forecast covers](/posts/ten-zones-out-of-519/) — the same treatment for a public-health score: denominators, intervals and the cost of a flag
- [Four Gigabytes of Medicine: MedGemma 2 on a Phone and the African Benchmark Column](/posts/medgemma-2-four-gigabytes-of-medicine/) — another health model whose numbers deserve the arithmetic
- [A Sandbox Before the Ward: Kenya's Health AI Testbed and the Audit It Needs](/posts/kenya-health-ai-sandbox-audit/) — what a public health AI pilot should be asked to show before rollout
- [Is Your +3-Point Eval Gain Real? Gating a Comparison with Paired Statistics](/posts/paired-eval-significance/) — why a 0.04 gain in discrimination needs its interval printed beside it
- [The Best Checkpoint Is Not the Highest Score](/posts/best-checkpoint-not-highest-score/) — picking a model by the number that matters rather than the one that is easiest to print
