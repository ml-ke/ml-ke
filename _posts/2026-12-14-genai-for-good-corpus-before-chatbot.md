---
title: "The Corpus Before the Chatbot: Reading the Three GenAI for Good Winners"
date: 2026-12-14 00:00:00 +0300
categories: [AI in Africa, AI Engineering]
tags: [RAG, grounded AI, public sector, agriculture, health, climate, Lesotho, The Gambia, Bangladesh, evaluation]
image:
  path: /assets/img/cover-genai-for-good-corpus-before-chatbot.webp
  alt: "Three answer bubbles, each joined by a green source line to a corpus sheet labelled leribe-maize, maseru-bean or gambia-ncd-guidance, and a fourth dashed question handed off to an extension worker"
---

> **The short version**
> IEEE and the ITU ran a challenge for public-sector AI assistants in three countries: a crop advisor in Lesotho, a hypertension navigator in The Gambia, and a drought advisor in Bangladesh. All three winners built retrieval over a small corpus that a named local institution had reviewed. None of them shipped a general-purpose chatbot. In each case an answer is supposed to name its source or go to a person.
{: .prompt-info }

On 7 December, IEEE Spectrum published a progress report on the three teams that won the first GenAI for Good Challenge: AgriConnect Lesotho with Keletso, Innov8AI with ASante, and PolisenseAI with its Multimodal Early Weather Advisor. The winners were named in July at the AI for Good Global Summit in Geneva, so the report is not an announcement. It is the first detailed account of what the three prototypes do, five months after the prize.

The competition is worth reading closely for what it selected. IEEE Humanitarian Technologies and the ITU's Telecommunication Development Sector launched the challenge on 7 October 2025 with a constraint: finalists had to build on GENIE.AI, ITU's open-source, GovStack-aligned RAG framework, not on a vendor stack of their choosing. Teams pitched at three named public-sector use cases: an agriculture extension chatbot in Lesotho, a non-communicable disease prevention chatbot in The Gambia, and an extreme weather advisor for farmers in Bangladesh.

More than 300 submissions arrived from 79 countries. A committee of 80-plus industry and in-country experts scored them, nine finalists built prototypes in cloud environments the organisers provided, and three teams won up to $25,000 each. The prize is structured as $10,000 to deploy a prototype plus a $15,000 bonus on reaching deployment milestones.

What the three winners have in common is not a model. It is a corpus and a rule about when to use it. Each assistant retrieves from a bounded body of guidance that a local institution reviewed, and each one is expected to point at that guidance or hand the question to a human. That is the part a team working on a Kenyan crop, clinic or county helpline can copy this quarter.

This is not the embedding question, covered for low-resource African languages in August, or the recall arithmetic covered in September; both are linked below. The subject here is who owns the corpus, and what the assistant may do when the corpus is silent.

## What the challenge required

The timeline is short enough to state in one table.

| Stage | Date |
|---|---|
| Challenge launched, applications open | 7 October 2025 |
| Application deadline | 1 December 2025 |
| Finalists notified | 10 February 2026 |
| Winners announced at the AI for Good Global Summit, Geneva | July 2026 |
| Progress report in IEEE Spectrum | 7 December 2026 |

The format explains what won. In phase one, applicants submitted narrative proposals covering design, implementation and expected impact; in phase two, finalists built working prototypes in cloud environments supplied by the organisers. Criteria were published at the start of each phase, and a committee of industry, in-country and technology experts scored submissions on technical quality, implementation feasibility and potential humanitarian impact. All submissions and the resulting solutions were open-sourced.

The framework constraint matters because it removes model choice from the contest. Every finalist started from the same architecture: GENIE.AI, a modular, Dockerised, Kubernetes-friendly stack with a hybrid retrieval pipeline, agentic and tool-calling support, built on the Open Platform for Enterprise AI and aligned with GovStack digital public infrastructure standards. When everyone has the same retrieval plumbing, what separates two submissions is the corpus and the deployment design.

The prize terms also set a direction of travel. Winners work with UN agencies, including the World Health Organization, the FAO and the World Meteorological Organization, and the IEEE programme page describes a "clear pathway to transition ownership to relevant country stakeholders". An assistant that lives only in a startup's cloud is not the endpoint being bought.

## A district agronomy sheet from a national university

Lesotho's farming is mostly smallholding: smallholders produce up to 80 percent of the food the country grows, according to the FAO, and nearly half the population lives below the food poverty line, according to the World Food Programme. Advice is delivered by government extension workers, and the ratio is the problem: T'sepo Thamae, one of Keletso's cofounders, says a single extension worker may be responsible for 3,000 farming households.

Thamae and Reitumetse P. Sehloho grew up in Lesotho and built Keletso through AgriConnect Lesotho. The assistant advises on planting time, pest management and harvest timing, with maize and beans as the first crops. The corpus is the part worth copying. The team worked with agricultural experts at the National University of Lesotho in Maseru to curate information about the crop-production cycle for each of the country's districts, then loaded that verified material into a retrieval system. Keletso does not decide on its own; users are expected to review its guidance, they can send feedback, and the assistant identifies the sources behind its advice so the reader can check them.

"The country" and "the district" are different corpora. A national planting calendar cannot tell a farmer in one district to expect the first effective rains at the same time as a farmer in another, and it says nothing about a local pest outbreak. District-level sheets cost more to build, because each one needs an agronomist to review it, and they are the difference between generic advice and advice that can be acted on.

The prototype is text-based and in English today. The team plans a mobile app, support for Sesotho, and audio input and output. That sequence is honest. The current users are extension workers, who work in English and can check a claim against a source; the farmer-facing layer in Sesotho over voice is a harder product and it is scheduled rather than claimed. The pilot is described as a field validation expected to involve 14 extension workers in two districts, designed to see how the guidance reaches smaller-scale farmers where digital literacy is limited and connectivity is poor. The team has worked with Lesotho's Ministry of Agriculture, the FAO and the ITU on expertise, development and planning.

## A health navigator that stops at the clinic door

The Gambia's health target is a gap in awareness, not in diagnosis. A nationwide survey of 9,171 adults aged 35 and older found hypertension prevalence of 47.0 percent; among people with hypertension, 54.7 percent were aware of it, which leaves 45.3 percent unaware, and 32.5 percent were on treatment. Blood pressure control was 10.0 percent of all hypertensives. Those are the numbers from Jobe and colleagues in eClinicalMedicine in 2023, and they describe a condition that a cuff can measure but a health system is not measuring.

Innov8AI, founded in 2021 by Andy Skumanich and Jahan Hill to help people find accurate COVID-19 information, turned to that gap in 2025. Its assistant, ASante, is a conversational navigator: a user describing blurred vision, headaches or lightheadedness can get an explanation of possible concerns and a recommendation about when to see a clinician. The system pairs retrieval with an LLM, and the retrieval index is a selected collection of health guidance curated by Gambian government officials, because a model's built-in knowledge need not reflect current or locally authoritative guidance.

The boundaries are explicit in the team's own description. It is not a general-purpose tool; it is designed to be overseen by health institutions. It is not meant to replace clinical judgment. It recognises possible problems, encourages a clinic visit, and prepares the person for a conversation with a clinician. A prototype is running and is being introduced to Gambian health professionals and officials. The team is working out what a pilot would require and coordinating with other West African ministries and WHO advisers.

Put the two Gambia facts next to each other and the design makes sense. Nearly half the adults over 35 with hypertension do not know it, and a text assistant cannot take a blood pressure reading. What it can do is shorten the distance between a symptom someone notices and a clinic visit. Whether it does is a question for the pilot, not the prototype.

## Forecasts turned into voice calls

PolisenseAI started in 2025 in Peru. Bruno Galdos grew up in Arequipa, where one season can sell well and the next can fail on weather alone. He and Jose Pastor, both engineers, founded the company to bring scattered climate data together in one place. Galdos describes it as a territorial climate engine: a multimodal geospatial agent that combines satellite imagery, weather and climate data, terrain and infrastructure to answer three questions about a place, namely what to protect, where to intervene first and where to invest.

Its deployment for the challenge is the Bangladesh use case. The Multimodal Early Weather Advisor takes a farm location and returns forecasts, a drought-risk assessment, recommended crop actions, and alerts when hotter-than-normal or dry conditions are expected. The interface is conversational and in Bengali. Delivery is deliberately low-bandwidth: simple language through voice calls and SMS, for users with different levels of literacy and different phones. The first phase targets underserved communities, and the team hopes to expand past 50,000 farms and into other South Asian countries.

The company runs pilots in Argentina, Bangladesh, Jordan, Moldova and Peru, across water, forests, agriculture and energy. In Arequipa, a vegetation-change analysis uses satellite imagery to track whether a plot is gaining, losing or holding vegetation, which helps a farmer identify the more fertile fields. A second pilot with the U.S. Water Alliance uses terrain, vegetation and precipitation data to suggest sites for small natural reservoirs.

The channel choice is the lesson here. A forecast that arrives as a Bengali voice call on a basic phone reaches a different farmer than a dashboard does. The ITU's use-case brief for Bangladesh asked for localised weather alerts, water-saving tips and crop-specific risk guidance for drought preparation, and a message its recipient cannot read meets none of those specifications.

## Three corpora, one pattern

Set the three side by side and the shared structure is visible.

| Project | Corpus owner | What is retrieved | Channel | Human gate | Evidence so far |
|---|---|---|---|---|---|
| Keletso (Lesotho) | Agronomy experts at the National University of Lesotho | District crop-cycle guidance for maize and beans | Text in English; Sesotho, voice and mobile planned | Extension worker reviews; sources shown; feedback loop | Field validation planned with 14 extension workers in two districts |
| ASante (The Gambia) | Gambian government officials | Curated guidance on hypertension and tobacco use | Conversational text | Recommends a clinic visit; not a diagnostic tool | Prototype introduced to health officials; pilot requirements being explored |
| MEWA (Bangladesh) | Meteorological forecasts, satellite observations, terrain data | Forecast, drought risk and crop actions for a farm location | Bengali, by voice call and SMS | Farmer or extension worker decides; alerts are advisory | Pilots running in five countries; target above 50,000 farms |

Three things follow from the table.

The corpus has an owner with a name, not a vendor. A university agronomy department, a health ministry's officials, a meteorological and satellite data pipeline. That is what makes an answer checkable by the person receiving it, and it is also what keeps the corpus current, provided someone has the job of updating it after a season or a guideline changes.

The corpus has a scope narrow enough to evaluate. Maize and beans. Hypertension and tobacco. Drought risk for a located farm. Narrow scope is not a limitation of ambition. It is what makes a question set possible, because a team can write down the questions the tool should answer and count how often it answers them with a source.

Every row has a place where the machine stops. An extension worker who reviews, a clinician who sees the patient, a farmer who receives an alert and decides. None of the three is presented as an autonomous decision-maker, and in each case the hand-off is described as a feature rather than a failure.

## The answerability gate, in code

Two rules do most of the work in a grounded assistant, and both are cheap to implement. Put geographic scope in metadata and filter on it before ranking, so a question about one district cannot be answered from another district's sheet. Set an answerability threshold and escalate when the best retrieval score falls below it.

The block below runs both rules on a four-chunk toy corpus: a reproduction of the pattern, not the winners' stack, which runs on GENIE.AI with a language model.

```python
import re
from collections import Counter

CORPUS = [
    {"id": "leribe-maize", "district": "Leribe", "crop": "maize",
     "source": "NUL-curated, Leribe",
     "text": "Maize planting follows the first effective rains in November. "
             "Test soil pH before planting and target 5.5 to 6.5. "
             "Top-dress with ammonium nitrate six weeks after emergence."},
    {"id": "leribe-bean", "district": "Leribe", "crop": "bean",
     "source": "NUL-curated, Leribe",
     "text": "Common bean is planted in November to December. "
             "Scout for bean stem maggot two weeks after emergence and remove wilted stems."},
    {"id": "maseru-maize", "district": "Maseru", "crop": "maize",
     "source": "NUL-curated, Maseru",
     "text": "Maize planting follows the first effective rains. "
             "Target soil pH 5.5 to 6.5 and sow once 25 mm of rain has fallen over three days. "
             "Top-dress with ammonium nitrate at six weeks."},
    {"id": "maseru-bean", "district": "Maseru", "crop": "bean",
     "source": "NUL-curated, Maseru",
     "text": "Bean is planted by mid-December. "
             "Scout for aphids from flowering and treat only when colonies cover the growing tip."},
]

STOP = {"the", "a", "an", "in", "on", "at", "of", "to", "for", "before", "after",
        "and", "is", "are", "what", "should", "be", "do", "does", "how", "with"}

def tokens(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]

def named_districts(query, corpus):
    words = set(re.findall(r"[a-z]+", query.lower()))
    return [d for d in {c["district"] for c in corpus} if d.lower() in words]

def answer(query, corpus, threshold=2, use_filter=True):
    named = named_districts(query, corpus) if use_filter else []
    q = Counter(tokens(query))
    scored = []
    for c in corpus:
        if named and c["district"] not in named:
            continue
        overlap = sum(min(n, c["text"].lower().count(t)) for t, n in q.items())
        scored.append((overlap, c["id"], c["source"]))
    scored.sort(key=lambda r: (-r[0], r[1]))
    best = scored[0] if scored else (0, "none", "-")
    if best[0] < threshold:
        return (best[0], "none", "-"), "escalate to extension worker"
    return best, "answer with source"

QUERIES = [
    "Leribe maize soil pH before planting",
    "Maseru maize soil pH before planting",
    "Maseru bean aphid control at flowering",
    "Mokhotlong quinoa planting date",
]

print("with the district filter")
print(f"{'question':<42} {'top chunk':<14} {'score':>5}  {'decision':<28} source")
for q in QUERIES:
    best, decision = answer(q, CORPUS)
    print(f"{q:<42} {best[1]:<14} {best[0]:>5}  {decision:<28} {best[2]}")

answered = sum(1 for q in QUERIES if answer(q, CORPUS)[1].startswith("answer"))
print(f"\nanswerable with a named source: {answered} of {len(QUERIES)}")
print(f"corpus chunks: {len(CORPUS)} across {len({c['district'] for c in CORPUS})} districts")

print("\nsame corpus, district filter removed")
for q in QUERIES[:2]:
    best, decision = answer(q, CORPUS, use_filter=False)
    print(f"{q:<42} {best[1]:<14} {best[0]:>5}  {decision:<28} {best[2]}")
```

```text
with the district filter
question                                   top chunk      score  decision                     source
Leribe maize soil pH before planting       leribe-maize       4  answer with source           NUL-curated, Leribe
Maseru maize soil pH before planting       maseru-maize       4  answer with source           NUL-curated, Maseru
Maseru bean aphid control at flowering     maseru-bean        3  answer with source           NUL-curated, Maseru
Mokhotlong quinoa planting date            none               1  escalate to extension worker -

answerable with a named source: 3 of 4
corpus chunks: 4 across 2 districts

same corpus, district filter removed
Leribe maize soil pH before planting       leribe-maize       4  answer with source           NUL-curated, Leribe
Maseru maize soil pH before planting       leribe-maize       4  answer with source           NUL-curated, Leribe
```

Two rows in that output are the whole argument.

The fourth query names a district that is not in the corpus, plus a crop that is not either. The best overlap is one token, below the threshold of two, so the harness returns nothing and escalates. A system tuned only for helpfulness would have produced a sentence about planting dates from whichever chunk scored highest, and a reader would have had no way to tell that the sheet described a different district.

The last two lines are the ablation. Remove the district filter and the Maseru maize question scores four against both maize chunks, ties, and loses the alphabetical tiebreak to `leribe-maize`. The harness returns an answer with a source, at the same score and the same confidence as the correct one. That is what a missing metadata filter looks like: not an error, just a wrong district delivered politely. Keletso's district-by-district curation is how the real system avoids this class of bug.

## What has not been published yet

Three prototypes and a design pattern are not evidence that the pattern works. On the record as of 7 December:

- Keletso's field validation with 14 extension workers in two districts is described as expected; no results are published.
- ASante has a running prototype and is exploring the requirements for a pilot. No pilot dates are given.
- MEWA is running pilots in five countries. No outcomes are published for the Bangladesh phase, and the 50,000-farm figure is a target the team hopes for.
- No accuracy, answerable-rate or wrong-district figures are published for any of the three, and the $15,000 milestone bonus is attached to deployment milestones, not to measured accuracy.

The open-sourcing commitment is the useful lever. If all submissions and resulting solutions are released, then the corpora are inspectable, and a reader can ask how many district sheets exist, who signed them off and when they were last revised. Those questions are more informative than a demo video.

When results arrive, look for a labelled question set per district or condition, so the answerable-with-source rate has a denominator; a wrong-district rate, since a confidently sourced wrong answer is the failure mode above; an escalation rate, with a sample of escalated questions checked for being unanswerable rather than badly retrieved; time to answer on the channel the user actually has; language coverage reported separately from English accuracy; and whether the corpus has a named maintainer after the grant.

A wider warning comes from this blog's reading of the PROMPTS trial in Kenya: a phone-based maternal health service moved five knowledge and care-seeking domains by 0.06 to 0.09 standard deviations and left danger-sign care seeking non-significant at p=0.096. Component performance and programme effect are separate measurements. A good answerable rate shows that retrieval works, not that a clinic visit followed. Process endpoints such as time to escalate and share of referrals completed move in months and can be counted from the platform's own logs.

## A checklist for the next team

For a team building an assistant in this class, eight things are worth settling before writing the retrieval code.

1. **Name the corpus owner and the review cadence.** A university department, a ministry unit, a met service. State who signs off each sheet and how often it is revised, in the project document.
2. **Put scope in metadata and filter on it.** District, crop, condition, language. The ablation above is the reason.
3. **Carry the source on every answer.** Readable to the user, not a footnote in a log file. An extension worker who cannot check a claim cannot be helped by it.
4. **Set an answerability threshold and make escalation a feature.** The escalation queue is also the best source of new corpus entries: the questions the tool could not answer tell the owner which sheets to write next.
5. **Choose the channel before the model.** Voice call, SMS, basic phone, offline. MEWA's Bengali voice and SMS delivery is a product decision that a chat window would have made impossible.
6. **Treat an English prototype as a starting point.** Keletso is in English text today, with Sesotho, voice and mobile on the roadmap. That is a schedule, and the schedule should be in the budget.
7. **Write the evaluation set before the pilot.** Questions per district, an answerable label, and the four rates: answered with a source, wrong scope, escalated, time to answer.
8. **Plan the handover on day one.** The IEEE programme expects ownership to move to country stakeholders. Data model, corpus ownership and update process should be deliverable items, not closing notes.

## Key takeaways

| Claim | What the evidence supports |
|---|---|
| The winners are corpora, not models | Keletso retrieves district guidance curated with National University of Lesotho agronomists; ASante uses guidance curated by Gambian officials; MEWA joins forecasts and satellite data |
| Citations are a labour instrument | A single Lesotho extension worker may cover 3,000 farming households; a tool that cannot name its sheet gives the officer nothing to check |
| District scope belongs in metadata | In the toy harness, removing the filter lets a Maseru question answer from the Leribe chunk at the same score |
| Every team kept a human gate | Extension worker review, a clinic visit, a farmer acting on an alert. None is presented as an autonomous decision-maker |
| Channel decided reach | MEWA delivers Bengali forecasts by voice call and SMS for a reason: a forecast nobody can read is not a service |
| No outcomes yet | Field validation and pilots are upcoming; the milestone bonus is tied to deployment, not accuracy, and open-sourcing is the lever for inspection |

## References

- Pepitone, Julianne. *Meet the Winners of the IEEE GenAI for Good Challenge*. IEEE Spectrum, 7 December 2026 — [spectrum.ieee.org](https://spectrum.ieee.org/2026-ieee-genai-for-good)
- International Telecommunication Union. *GenAI for Good Challenge* — [itu.int](https://www.itu.int/en/ITU-D/ICT-Applications/Pages/Initiatives/ITU_OSPO/Open-Source_AI_for_Public_Services/GenAI-for-Good-Community-Challenge.aspx)
- IEEE Humanitarian Technologies. *GenAI for Good Challenge, First Edition* — [ieeeht.org](https://ieeeht.org/get-involved/funding-opportunities/genai-for-good/first-edition/)
- International Telecommunication Union. *GENIE.AI Framework* — [itu.int](https://www.itu.int/en/ITU-D/ICT-Applications/Pages/Initiatives/ITU_OSPO/Open-Source_AI_for_Public_Services/GENIE-AI_framework.aspx)
- Jobe, Modou, et al. *Evaluating the hypertension care cascade in middle-aged and older adults in The Gambia: findings from a nationwide survey*. eClinicalMedicine 64, 2023, 102226 — [lshtm.ac.uk PDF](https://researchonline.lshtm.ac.uk/id/eprint/4680368/1/Jobe-etal-2023-Evaluating-hypertension-care-cascade.pdf)
- Food and Agriculture Organization of the United Nations. *Lesotho, Family Farming Knowledge Platform* — [fao.org](https://www.fao.org/family-farming/countries/lso/en/)
- World Food Programme. *Lesotho* — [wfp.org](https://www.wfp.org/countries/lesotho)
- World Today News. *IEEE, ITU Name GenAI for Good Winners for Agriculture, Health, Climate*. 14 December 2026 — [world-today-news.com](https://www.world-today-news.com/ieee-itu-name-genai-for-good-winners-for-agriculture-health-climate/)
- Es, Shahul, et al. *RAGAS: Automated Evaluation of Retrieval Augmented Generation*. arXiv:2309.15217 — [arxiv.org](https://arxiv.org/abs/2309.15217)

## Related posts

- [The Denominator Is the Metric: Auditing a RAG Retriever Before You Blame the Model](/posts/rag-recall-at-k-denominator/) — the retrieval arithmetic underneath this post
- [Building RAG Systems for Low-Resource African Languages](/posts/rag-low-resource-african-languages/) — the embedding problem Keletso will meet at Sesotho
- [The Bottleneck Is Adoption, Not Innovation: Reading Nigeria's AI Maternal Health Multiplier](/posts/nigeria-maternal-health-multiplier/) — cost per person reached for a phone-based health service
- [Prequalified: WHO Opens Its Procurement List to AI TB Screening Software](/posts/who-prequalification-cad-tb-ai-screening/) — the procurement gate that follows a pilot
- [Thirteen Languages and a Call Queue: Reading Botlhale's Vela 4.0 Launch](/posts/thirteen-languages-call-queue-vela-launch/) — voice-first delivery on the same continent
