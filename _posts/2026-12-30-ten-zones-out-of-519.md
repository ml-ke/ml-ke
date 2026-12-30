---
title: "Ten Zones Out of 519: what an 83.3% outbreak forecast covers"
date: 2026-12-30 00:00:00 +0300
categories: [AI in Africa, Machine Learning]
tags: [epidemic forecasting, public health, who afro, earth ai, geospatial foundation models, evaluation, ranking metrics, drc, google research]
image:
  path: /assets/img/cover-ten-zones-out-of-519.webp
  alt: "A wall of 519 health-zone tiles with ten lit cyan and three outlined red, beside a recall interval from 60.8 to 94.2 straddling a 73 percent baseline marker"
---

> **The announcement, in one paragraph.** On 16 December Google Research opened early access to Outbreak Resilience, a programme inside its Earth AI and Crisis Resilience work that lends public-health teams three forecasting tools: monthly population embeddings, a geospatial reasoning agent, and an engine that trains a spatial model from a plain-language question. The evidence behind it is stronger than a pilot: 83.3% Recall@10 on newly invaded health zones during the 2026 Bundibugyo Ebola outbreak in the Democratic Republic of the Congo, which is 15 of 18 zones named inside a top-ten list drawn from 519 health zones across five weekly forecasts. Three zones were never named. Fifty alert slots produced fifteen hits. And the paper's own 95% interval, 60.8 to 94.2, contains the 73% baseline it is said to beat.
{: .prompt-info }

Both halves of that paragraph belong in the same breath, and most coverage of the launch kept only the first. This post reads the number against its own denominators: what was ranked, how many slots a response actually got, what a miss costs a coordinator, and how much of the gap survives an interval. The arithmetic sits in three blocks below, each written against the standard library and runnable as printed.

For a ministry deciding whether to staff a weekly forecast desk, the useful question is not whether 83.3 is a good score. It is what a ten-name list buys on top of a system that already detects outbreaks quickly. The answer turns out to be: up to a week of lead time, at a cost of two false alarms for every zone that matters, on evidence from one outbreak in one country.

## What opened on the sixteenth, and what was already on the shelf

The launch itself is modest in wording. A post on the company blog dated 16 December says Outbreak Resilience extends the Crisis Resilience line, which already covered floods, wildfires, cyclones, earthquakes and extreme heat, into disease ([blog.google](https://blog.google/innovation-and-ai/models-and-research/google-research/google-earth-ai-outbreak-resilience/)). The technical detail is in a Google Research post of the same day by Shravya Shetty and Anna Carter ([research.google](https://research.google/blog/building-planetary-resilience-against-disease-outbreaks/)). Academic, scientific and public-health organisations apply for early access.

Three capabilities sit inside the programme. The Population Dynamics Foundation Model produces 330-dimensional location embeddings, refreshed monthly, from anonymised search trends and busyness patterns, points of interest, weather and air quality. A Geospatial Reasoning agent built with Gemini turns a natural-language question into a multi-step plan across more than 70 Earth AI tools and public datasets, and returns plans, data attribution and inspectable code. The Planetary Prediction Engine automates dataset selection and model search, so a plain-language query plus local outcome data becomes a trained and validated spatial model. Health teams supply their own case counts and health-zone boundaries.

The trap for a reader is that the launch date is not the date of the evidence. The paper behind the score, [arXiv:2608.26088](https://arxiv.org/abs/2608.26088), was submitted on 26 August 2026 and revised on 24 September. The Democratic Republic of the Congo work was described publicly on 6 October, when the WHO Regional Office for Africa's Dakar hub used the reasoning prototype to map remote mining corridors and located 48 exposed settlements and more than 45,500 at-risk people in minutes, against a process that would normally take weeks ([blog.google](https://blog.google/innovation-and-ai/technology/health/google-earth-ai/)). Unite.AI made the point plainly in its coverage: the Congolese examples predate the initiative, so they are supporting evidence for a launch rather than a new deployment in December ([unite.ai](https://www.unite.ai/google-launches-outbreak-resilience-with-early-access-to-earth-ai/)). The programme's own site labels its demonstrations as illustrations of the capabilities, not operational disease forecasts.

What changed on 16 December is therefore a front door: a named programme, an application route and a support structure. That is worth something real to a district health office with no way to commission a custom spatial model, and nothing at all to a reader who takes the date as the date of the result.

The outbreak being forecast was not a small one. WHO's 1 August update reported 3,605 confirmed cases and 1,587 deaths in the DRC, a crude case fatality ratio of 44%, spread across 49 health zones in five provinces, and called it the largest Ebola outbreak the country has recorded ([WHO](https://www.who.int/emergencies/disease-outbreak-news/item/2026-DON614)). On 19 June the count was 896 confirmed cases in 33 health zones ([WHO](https://www.who.int/emergencies/disease-outbreak-news/item/2026-DON608)). The five-week evaluation window, 8 June to 6 July, sits inside that growth.

## The test, in its own denominators

The design is the part to copy, whatever one makes of the score.

| part of the design | what the paper fixes |
|---|---|
| task | one week ahead, which currently uninfected health zones report a new case |
| unit | admin-3 health zone; 519 zones nationally |
| training cutoffs | 18 May, 25 May and 1 June 2026 |
| evaluation cutoffs | 8, 15, 22 and 29 June, then 6 July 2026 |
| candidates each week | the zones still uninfected at that cutoff |
| metric | Recall@10: share of newly invaded zones inside the ten highest-risk names |
| events scored | 18 newly invaded zones |
| result | 15 of 18, or 83.3% |
| comparison | INRB's published Bayesian model, printed at about 73% |
| printed intervals | 60.8 to 94.2 full stack; 54.8 to 91.0 covariates only |

Every cutoff is a date, not a random split, and the evaluation prompt is printed in the paper's appendix along with them. The test set is defined as the zones uninfected at each cutoff, so a newly infected zone leaves the candidate pool and nothing is scored twice. That is a nowcast protocol rather than a retrospective ranking of the whole map, which is the commoner and easier failure in this class of work.

```python
# 2026 DRC Bundibugyo virus outbreak: five weekly nowcasting cutoffs
# (8 June - 6 July 2026) each ranked the health zones still uninfected and
# named a top ten. Table 2 of arXiv:2608.26088 prints the Recall@10 rungs.
import math

N_ZONES, N_NEW, K = 519, 18, 10

def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (centre - half) * 100, (centre + half) * 100

rungs = [("Bayesian baseline (INRB)", 0.73, None),
         ("PPE + covariates", 0.7778, 14),
         ("PPE full stack", 0.8333, 15)]
print(f"{'rung':<26} {'recall@10':>9} {'of 18':>6} {'95% CI':>16}")
for name, r, hits in rungs:
    ci = "not printed" if hits is None else "[{:5.1f}, {:5.1f}]".format(*wilson(hits, N_NEW))
    print(f"{name:<26} {r:>9.1%} {r * N_NEW:>6.1f} {ci:>16}")
print(f"chance per week: {K}/{N_ZONES} = {K / N_ZONES:.2%}; "
      f"expected hits over {N_NEW} events = {N_NEW * K / N_ZONES:.2f}")
print(f"one health zone = {1 / N_NEW:.1%} of the 18; the printed gap = {(0.8333 - 0.73) * N_NEW:.1f} zones")
```

```
rung                       recall@10  of 18           95% CI
Bayesian baseline (INRB)       73.0%   13.1      not printed
PPE + covariates               77.8%   14.0   [ 54.8,  91.0]
PPE full stack                 83.3%   15.0   [ 60.8,  94.2]
chance per week: 10/519 = 1.93%; expected hits over 18 events = 0.35
one health zone = 5.6% of the 18; the printed gap = 1.9 zones
```

Chance is ten names in 519, or 1.93% a week, and the expected haul over 18 events is 0.35 zones. The probability of fifteen or more by chance is 1.4e-23, so the result is not an artefact of a lucky draw. One caution travels with the lift: the candidate pool each week is the zones still uninfected, which shrinks as the outbreak spreads, so chance rises above 1.93% and the lift falls below 43-fold. The national count of 519 is the friendliest version of the base rate, not the harshest.

The interval column is worth a second look. It reproduces both printed bounds to the decimal, which means the paper's 95% intervals are Wilson score intervals computed on 15 and 14 of 18. That tells you how the authors expect the number to be read, and it is not as a point estimate.

## Fifty slots and thirty percent precision

Recall at ten flatters at rare base rates. The number a coordinator lives with is what arrives on a Monday: a list of ten names and a field team that can service some of them. Over five weeks the model offered fifty slots and filled fifteen of them with zones that were invaded. Two of every three names on the list were wrong.

```python
# Fifty top-ten slots across five weeks caught 15 of the 18 newly invaded zones.
from math import comb

WEEKS, K, N_ZONES, N_NEW, HITS = 5, 10, 519, 18, 15
slots = WEEKS * K
print(f"slots {slots} | hits {HITS} | slot precision {HITS / slots:.0%} | "
      f"missed {N_NEW - HITS} zones ({1 - HITS / N_NEW:.1%})")
print(f"alerts per zone surfaced: {slots / HITS:.2f}")
print(f"newly invaded zones per week: {N_NEW / WEEKS:.1f}")
p = K / N_ZONES
tail = sum(comb(N_NEW, i) * p ** i * (1 - p) ** (N_NEW - i) for i in range(HITS, N_NEW + 1))
print(f"P({HITS}+ of {N_NEW} in the top ten by chance) = {tail:.1e}")
for r in (0.50, 0.73, 0.833, 0.942):
    print(f"  at recall {r:>5.1%}: {K / (r * N_NEW / WEEKS):.1f} alerts per zone surfaced")
```

```
slots 50 | hits 15 | slot precision 30% | missed 3 zones (16.7%)
alerts per zone surfaced: 3.33
newly invaded zones per week: 3.6
P(15+ of 18 in the top ten by chance) = 1.4e-23
  at recall 50.0%: 5.6 alerts per zone surfaced
  at recall 73.0%: 3.8 alerts per zone surfaced
  at recall 83.3%: 3.3 alerts per zone surfaced
  at recall 94.2%: 2.9 alerts per zone surfaced
```

Whether 30% is a good trade depends on what an alert costs, and that varies by an order of magnitude between a phone call to a zone health office and a team flown in with vaccines and a mobile laboratory. The arithmetic does settle one question, though: what the claimed improvement is worth. Moving from the baseline's 73% to 83.3% takes alerts per zone surfaced from 3.8 to 3.3, half an alert saved per zone. A ministry asked to switch systems is being offered half a field visit per zone, measured on eighteen zones.

Where the forecast sits in the response matters as much as its precision. WHO's regional office has been cutting detection time on its own: its programme manager for health emergency intelligence and surveillance, Dr Etien Luc Koua, says the region reduced the time to detect outbreaks from seven days to two between 2023 and 2025, in the same research post ([research.google](https://research.google/blog/building-planetary-resilience-against-disease-outbreaks/)). A weekly model that names the right zone gives a coordinator up to seven days to position vaccines, diagnostics and mobile laboratories before cases are confirmed. On top of a two-day detection median, that is the difference between reacting to a confirmed case and preparing for one. The detection network this is meant to feed, which reached 44 of 47 member states with radio mining and machine classification, is [the other half of the same story](/posts/africa-outbreak-early-warning-network/).

## One zone per rung

The paper's Table 2 is a three-rung ladder: the Bayesian baseline, then covariates added, then the full stack with embeddings. The differences between the rungs read like progress and are, in the arithmetic of 18 events, one health zone each.

```python
# Is +10.3 points separable on 18 events? Exact conditional test on the
# 15-versus-13 split, then the events a two-proportion test would need.
from math import comb, sqrt

def exact_two_sided(k1, k2):  # 18 events per arm
    total = k1 + k2
    table = sum(comb(18, k) * comb(18, total - k)
                for k in range(max(0, total - 18), min(18, total) + 1))
    centre = total / 2
    extreme = sum(comb(18, k) * comb(18, total - k)
                  for k in range(max(0, total - 18), min(18, total) + 1)
                  if abs(k - centre) >= abs(k1 - centre))
    return extreme / table

def per_arm(p1, p2, z=1.96, zb=0.8416):
    pbar = (p1 + p2) / 2
    num = z * sqrt(2 * pbar * (1 - pbar)) + zb * sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    return (num / (p1 - p2)) ** 2

print(f"exact two-sided p, 15/18 versus 13/18: {exact_two_sided(15, 13):.3f}")
print(f"events per arm for 80% power: 73% v 83.3% -> {per_arm(0.73, 0.8333):.0f}; "
      f"73% v 94.2% -> {per_arm(0.73, 0.942):.0f}")
for n in (18, 60, 120, 250):
    print(f"  n={n:>3} events per arm -> z = {0.1033 / sqrt(2 * 0.78 * 0.22 / n):.2f}")
```

```
exact two-sided p, 15/18 versus 13/18: 0.691
events per arm for 80% power: 73% v 83.3% -> 250; 73% v 94.2% -> 47
  n= 18 events per arm -> z = 0.75
  n= 60 events per arm -> z = 1.37
  n=120 events per arm -> z = 1.93
  n=250 events per arm -> z = 2.79
```

Fourteen of eighteen is exactly 77.8%, fifteen of eighteen exactly 83.3%, and 73% of eighteen is 13.1. So the ladder runs 13.1, 14, 15 and the headline gain of 10.3 points is 1.9 zones. With eighteen events the Wilson interval on 15 of 18 spans 33 points and contains the baseline, so the two figures cannot be told apart at this sample size: the exact conditional test on 15 against 13 returns p = 0.69. The paper's own printed intervals do the same work, 60.8 to 94.2 against a baseline printed as about 73 with no interval at all.

A fair caveat on that test: the 73% is a published figure from INRB's model rather than a zone-by-zone row in the paper's table, so turning it into 13.1 of 18 is arithmetic on a rounded number, not a paired count. The doubt runs one way regardless. At eighteen events one zone is 5.6 points, and a claim that rests on two zones cannot be separated from noise by any test.

What would settle it is volume. Two hundred and fifty events per arm gives 80% power to tell 73% from 83.3% apart; if the true value sat at the top of the interval, 94.2%, forty-seven per arm would do. At the 3.6 newly invaded zones a week this outbreak produced, 250 events is about sixty-nine weeks of an outbreak this size, so the practical route is pooling several outbreaks across seasons and countries rather than running longer on one. The authors reach the same point in their limitations: the epidemiological nowcasting evaluation, they write, is limited to a single outbreak.

Credit where it is due, because the arithmetic above exists only because of choices they made. They printed intervals on both rungs, published the ladder including the rung that gained least, named the limitation, and put the evaluation prompt with exact cutoffs in an appendix. A scorecard that prints one number and no cutoffs cannot be checked this way at all.

## What travels to the other three evaluations

Three more evaluations sit in the same programme, and their denominators are the reason to keep reading.

| evaluation | site and partner | unit | result | what it is not |
|---|---|---|---|---|
| health-system indicators | Malawi, with Cooper/Smith | 552 health facility catchment areas | embedding-based estimates beat conventional geostatistical methods on 13 of 15 indicators | retrospective; compared to geostatistics, not to current district practice |
| seasonal dengue | Brazil, with the University of Oxford and collaborators | more than 5,500 municipalities | embeddings improved mean probabilistic forecast performance in 19 of 20 model-horizon combinations | retrospective; horizons from one month to one year |
| food security downscaling | Nigeria | 30 states up to 581 local government areas | R² 66.1 against 31.5 for the covariate baseline; MAE 10.0 against 13.6 | target estimated by post-stratification and held blind |
| cholera hotspots | DRC, with WHO AFRO | health zones | epidemiological records plus embeddings improved predictability up to eight weeks ahead | an evaluation reported in prose, with no published score |

Three of the four are retrospective and single-country. The Malawi comparison is against geostatistical methods rather than against what a district officer does today, and the Nigerian target was itself estimated rather than measured. What travels from this set is not a score but a recipe: night-time lights, vegetation indices, mobility flows and frozen foundation-model embeddings, with splits fixed in advance and an ablation for each ingredient. The 83.3% does not travel. The design does, and it is cheap, because the whole nowcast used three training cutoffs and five evaluation cutoffs.

## How to use this

As a checklist, five questions for a health team being shown a top-k forecast.

1. **What was the candidate pool each week?** A top-ten list over 519 zones and a top-ten list over 60 zones are different products. Ask for the pool at each cutoff, not the national count.
2. **How many names can the response service in a week?** That sets k. If two teams can reach three zones, ask for precision at three. A promise framed at ten, when the response can only cover three, is a promise the system cannot keep.
3. **What is the interval, and is there one on the comparison too?** An interval on the headline and no interval on the baseline is a disclosure, not a comparison.
4. **Prospective or retrospective?** Fixed cutoffs, a written protocol and a named scoring rule are the minimum. The appendix prompt in this paper is a decent template for what pre-registration looks like in this class of work.
5. **What happens to the zones that never appear?** Three of eighteen were never in a list. A system that does not say what happens when it is silent has not been designed for the field.

For a team building the same thing, the recipe is short. Rank a candidate grid, print the candidate count beside every recall number, print precision at k next to recall at k, put an interval on both sides of any comparison, and do the power sum before writing the abstract. [The paired-eval post](/posts/paired-eval-significance/) covers the significance test when the unit is a paired eval item; here the unit is an invasion, events are scarce, and the interval is the only honest instrument. Both the Wilson interval and the sample-size arithmetic are computed above with no dependencies.

One further note for replicators: the early-access route is an application, but the prompt, the covariates and the cutoff dates are published, so a replay on public data is possible without it. The part that is not published is the fitted model, which is also the part a ministry would want to audit.

## Key takeaways

| what the launch added | the numbers behind it | what to check next |
|---|---|---|
| early access to three tools, applied for, announced 16 December | 330-dimensional monthly embeddings, a reasoning agent over 70-plus datasets, an engine that trains from a question | the evidence predates the launch: paper 26 August, prototype 6 October |
| 83.3% Recall@10 on newly invaded health zones | 15 of 18 events, five weekly cutoffs on a 519-zone map | fifty slots used, so 30% of alert slots were right |
| not a lucky draw | chance is 1.93% a week; fifteen or more by chance has probability 1.4e-23 | the candidate pool shrinks weekly, so the lift is under 43-fold |
| a 73% to 83.3% improvement | one health zone per rung, 1.9 zones in total | interval 60.8 to 94.2 contains 73; exact p = 0.69 |
| the volume a claim would need | about 250 events per arm for 80% power, at 3.6 new zones a week | pool outbreaks, do not run longer in one |
| transferable results elsewhere | Malawi 13 of 15 indicators, Brazil 19 of 20 model-horizon pairs, Nigeria R² 66.1 | retrospective and single-country: the design travels, the score does not |

## References

1. Google Research, "Building planetary resilience against disease outbreaks" (16 December 2026) — [research.google](https://research.google/blog/building-planetary-resilience-against-disease-outbreaks/)
2. Google, "Here's how we're helping communities and public health teams with Outbreak Resilience" (16 December 2026) — [blog.google](https://blog.google/innovation-and-ai/models-and-research/google-research/google-earth-ai-outbreak-resilience/)
3. Ma et al., "Planetary Prediction Engine: Autonomous Geospatial Prediction via Intelligent Data Selection and Foundation Model Embeddings" (arXiv:2608.26088, submitted 26 August 2026, revised 24 September 2026) — [arxiv.org](https://arxiv.org/abs/2608.26088)
4. Google, "Making global public health more proactive with Google Earth AI" (6 October 2026) — [blog.google](https://blog.google/innovation-and-ai/technology/health/google-earth-ai/)
5. Unite.AI, "Google Launches Outbreak Resilience With Early Access to Earth AI" (16 December 2026) — [unite.ai](https://www.unite.ai/google-launches-outbreak-resilience-with-early-access-to-earth-ai/)
6. AI.info, "Google opens early access to experimental outbreak forecasting tools" (17 December 2026) — [ai.info](https://ai.info/news/google-earth-ai-outbreak-resilience-early-access)
7. Google Research, "Asking bold questions, accelerating breakthroughs" (2026 in review) — [research.google](https://research.google/blog/asking-bold-questions-accelerating-breakthroughs/)
8. WHO, "Ebola disease caused by Bundibugyo virus, Democratic Republic of the Congo" (Disease Outbreak News, 1 August 2026) — [who.int](https://www.who.int/emergencies/disease-outbreak-news/item/2026-DON614)
9. WHO, "Ebola disease caused by Bundibugyo virus, Democratic Republic of the Congo and Uganda" (Disease Outbreak News, 19 June 2026) — [who.int](https://www.who.int/emergencies/disease-outbreak-news/item/2026-DON608)
10. Humanitarian Data Exchange, "DRC health zone and health area boundaries" (519 health zones with DHIS2 codes) — [data.humdata.org](https://data.humdata.org/dataset/drc-health-data)
11. Wikipedia, "Health zone (Democratic Republic of the Congo)" — [wikipedia.org](https://en.wikipedia.org/wiki/Health_zone_(Democratic_Republic_of_the_Congo))
12. Google Research, "Putting Earth AI to work: geospatial agents for our planet's biggest challenges" — [research.google](https://research.google/blog/putting-earth-ai-to-work-geospatial-agents-for-our-planets-biggest-challenges/)
13. ML Kenya, "Africa's Outbreak Radar Reached 44 of 47 States" (12 October 2026) — [/posts/africa-outbreak-early-warning-network/](/posts/africa-outbreak-early-warning-network/)
14. ML Kenya, "Is Your +3-Point Eval Gain Real? Gating a Comparison with Paired Statistics" (21 October 2026) — [/posts/paired-eval-significance/](/posts/paired-eval-significance/)
15. ML Kenya, "pass@k Is Not Reliability: Sizing an Eval So the pass^k You Publish Survives" (31 October 2026) — [/posts/passk-eval-reliability/](/posts/passk-eval-reliability/)

## Related posts

- [Africa's Outbreak Radar Reached 44 of 47 States](/posts/africa-outbreak-early-warning-network/) — the detection network a weekly forecast is meant to feed
- [Four Gigabytes of Medicine: MedGemma 2 on a Phone and the African Benchmark Column](/posts/medgemma-2-four-gigabytes-of-medicine/) — the other health model this quarter whose benchmark column can be checked
- [Eight Countries and No List: Reading the $5M AI Agriculture Consortium](/posts/eight-countries-no-list/) — a consortium whose published numbers rewarded the same treatment
- [Four Times the Fields: The Delivery Stack Behind the Google–Gates Farmer AI Plan](/posts/gates-google-farmer-ai-stack/) — how a reach figure is built and where it thins out
- [A Sandbox Before the Ward: Kenya's Health AI Testbed and the Audit It Needs](/posts/kenya-health-ai-sandbox-audit/) — what a public-sector health pilot should be measured on before rollout
