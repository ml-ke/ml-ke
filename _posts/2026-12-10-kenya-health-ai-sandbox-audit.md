---
title: "A Sandbox Before the Ward: Kenya's Health AI Testbed and the Audit It Needs"
date: 2026-12-10 00:00:00 +0300
categories: [AI in Africa, Machine Learning]
tags: [Kenya, health AI, evaluation, triage, maternal health, public sector, sandbox]
image:
  path: /assets/img/cover-kenya-health-ai-sandbox-audit.webp
  alt: "A phone feeding message bubbles into a dashed sandbox with three gauges, a gated path to a county hospital, and a 2,980-message audit ruler"
---

> **The proposal, in one line**
> On 3 December 2026, Kenya's Ministry of Health discussed a **Kenya Health AI Sandbox** with a Google DeepMind delegation, described as a place to test and evaluate AI tools *before* wider adoption. The model catalogue is not the hard part. The audit design is.
{: .prompt-info }

Health ministries rarely get to choose the order of operations. Usually a tool arrives with a vendor, a pilot and a press release, and the evaluation is written afterwards to describe what happened. The readout from Afya House this month describes something closer to the reverse: a testbed proposed first, adoption second.

That is worth taking seriously, and worth being precise about. Two Kenyan newsrooms carried the account on the day, and the ministry's own notice, posted two days later, has more detail than either. None of them reports an agreement, a budget, a timeline or a named product. What exists is a stated intention to build an evaluation layer before tools reach county hospitals.

The interesting question is not which model goes in. It is what the sandbox counts, and whether the counting design can survive contact with a helpline that handles 10,000 queries a day.

## What was put on the table

The Ministry of Health notice is dated 3 December and was posted on 5 December. Principal Secretary for Medical Services Dr Ouma Oluga met a Google DeepMind delegation headed by Catherine Pollard, the company's Director of Impact, with Pascal Mwele, Public Sector Lead at Google Cloud, also attending.

Four things were discussed:

- AI-ready digital health infrastructure.
- The proposed Kenya Health AI Sandbox, to support testing and evaluation of AI solutions.
- Local technical capacity, through research partnerships, fellowships, mentorship and technology transfer.
- Health data governance and responsible adoption.

Four priority areas were named: maternal and newborn health, clinical decision support, disease surveillance, and health commodity supply chain management. The proposal is framed as building on three existing instruments, the Digital Health Act 2023, the Digital Health Agency, and the Kenya Artificial Intelligence Strategy 2025–2030.

Oluga's conditions are the part a vendor should read twice. Adoption, he said, must respond to the country's healthcare needs, strengthen national and county health systems, safeguard Kenyan ownership of health data, and comply with national laws and regulations. Radio Kaya's account adds the phrase that matters most for sequencing: the sandbox would evaluate solutions before their wider adoption.

There is precedent for the instrument itself. The Communications Authority of Kenya already runs a regulatory sandbox for ICT innovators, catalogued in the OECD.AI policy inventory. A health sandbox would be a second, sector-specific instance of a mechanism the country has used before, not a novel invention.

Two things the readout does **not** say, and which any honest reading has to hold open: no funding was announced, and no scope was defined beyond the four priority areas. A sandbox with no defined protocol is a meeting room with better branding. The protocol is the deliverable.

## The procurement already in flight

The sandbox discussion is not happening in a vacuum. The Digital Health Agency floated seven tenders on 25 August 2026 to rebuild the Taifa Care platform, and the tender documents describe a foundational AI-driven digital health platform for reproductive, maternal, newborn, child and adolescent health.

The scope in those documents is broad. Antenatal care, delivery, postnatal care and family planning modules. Immunisation tracking, adolescent health services, emergency obstetric care and maternal death surveillance, all feeding the existing Taifa Care systems. A national blood bank management system. A data quality audit tool. A birth-and-death notification registry linking disease surveillance to civil registration. Consultants are required to audit and support FHIR implementation guides across Taifa Care and the Health Information Exchange.

Read those two tracks together and the sequencing question becomes concrete. A platform is being procured. A testbed is being proposed. If the platform lands before the testbed has a protocol, the evaluation will be retrospective, and retrospective evaluations of deployed systems tend to measure adoption.

| Priority area | What Kenya already runs | What a sandbox would have to show |
|---|---|---|
| Maternal and newborn health | PROMPTS helpdesk, UlizaLlama triage model, Taifa Care RMNCAH tenders | Referral completion, time to a clinician for a danger sign |
| Clinical decision support | No general CDS product in either track | Decisions on held-out cases against standard care |
| Disease surveillance | Community health information system, registry tender | Signal lead time against the current register |
| Commodity supply chain | Taifa Care procurement data | Stock-out days avoided, per county |

## The infrastructure clause is the audit clause

The first item on the ministry's list, AI-ready digital health infrastructure, reads like plumbing. It is the precondition for every evaluation that follows.

An audit of a triage model needs each message joined to what happened next: the encounter that followed, the facility that received the referral, the outcome recorded at discharge. Without a join key and a shared data model, an auditor can count messages and nothing else. That is why the tender's requirement that consultants audit FHIR implementation guides across Taifa Care and the Health Information Exchange matters more than it sounds. A common data model gives a message, an encounter, an observation and a referral the same shape, so an audit becomes a query instead of a file-matching exercise run by hand in a spreadsheet.

Provenance is the second half of that clause. An audit cannot attribute a decision to the model, the helpdesk nurse or the clinician unless the record says who produced it. A testbed that does not require provenance fields will generate evaluations in which nobody can say what caused the result, which is how pilots end up described as promising.

## What the other three priority areas would have to prove

Maternal and newborn health has the clearest evidence base, so it is the easiest of the four to specify. The other three need their endpoints written down just as carefully.

**Disease surveillance.** The measurable is signal lead time against the existing register, with a catchment denominator attached. A signal without a denominator is a rumour with a timestamp. The tender's birth-and-death registry, which links surveillance data to civil registration, points at a narrower and more testable endpoint: how quickly a death that has already occurred reaches the register, and how often it arrives with a usable cause.

**Clinical decision support.** The measurable is decision quality on held-out cases, scored against a guideline-derived rubric, with the comparator being the standard of care a clinician has in practice. Note what that rules out. A system that retrieves the right guideline paragraph and presents it has demonstrated retrieval, not reasoning, and a case set drawn from the same source as the training material will not separate the two.

**Commodity supply chain.** The measurable is stock-out days avoided per county, not forecast error. Forecast accuracy can improve while stock-outs get worse, because the requisition cycle, the transport leg and the county budget all sit between the prediction and the shelf.

None of these endpoints requires a randomised trial to start. All of them require definitions fixed before enrolment, which is the same discipline the audit arithmetic demands.

## The Kenyan evaluation that already says what to measure

If you want to know what a health AI sandbox in Kenya should measure, there is a local answer that predates the sandbox by eight years. PROMPTS, run by Jacaranda Health, launched in 2018 as a two-way SMS service on feature phones with no data requirement. Messages are triaged by AI into routine questions and danger signs, and danger signs are escalated to a human clinical helpdesk.

The platform was tested in an unmasked, 1:1 parallel-arm cluster randomised trial across 40 facilities in 8 counties, with 6,139 pregnant individuals consented at baseline and followed through pregnancy and postpartum. Take-up in treatment facilities was about 85%, or 1,453 of 1,700. Outcomes came from phone surveys at 36 to 42 weeks of gestation and again 7 to 8 weeks after childbirth.

The intention-to-treat results, as standardised indices:

| Domain | Effect (SD) | 95% CI | p |
|---|---|---|---|
| Knowledge | +0.08 | 0.03 to 0.12 | 0.002 |
| Birth preparedness | +0.08 | 0.02 to 0.13 | 0.018 |
| Routine care seeking | +0.07 | 0.03 to 0.11 | 0.003 |
| Newborn care | +0.09 | 0.07 to 0.12 | <0.001 |
| Postpartum care content | +0.06 | 0.01 to 0.12 | 0.043 |
| Danger sign care seeking | not significant | −0.01 to 0.08 | 0.096 |

Every domain where the platform sent information moved, by 0.06 to 0.09 standard deviations. The domain the system was built to act on, danger sign care seeking, did not move in the trial.

That single row is the most useful sentence available to anyone designing a health AI sandbox in Kenya. It is not an argument that triage does not work. It is an argument that **component performance and programme effect are different measurements**, and that a system can be good at flagging while the outcome it was meant to shift stays flat for reasons the model cannot reach: transport, cost, household decision rights, the fear of being seen at a clinic. The trial authors are explicit that outcomes were self-reported and the study was not powered to detect effects on health outcomes.

The operating numbers make the same point from the other side. As reported by The Star from the operator's data, PROMPTS now reaches an estimated three million mothers at roughly KSh 96 per enrollee, answers 10,000 queries a day, and responds to high-risk cases within 10 minutes, with 90% of those mothers reporting they received medical care. The language stack behind it is not an afterthought: UlizaLlama was built by adapting Llama 2 on more than one million anonymised clinical exchanges aligned with WHO and Ministry of Health protocols, because stock models handled the Sheng, Kiswahili and English code-switching badly. A human quality-assurance gate sits behind the model.

Those are operational metrics, self-reported by the operator, and they are the right kind of metric for an operator to publish. They are not the same claim as the trial's. A sandbox that accepts "90% received care" as its endpoint has measured a follow-up call, not a health system.

## The audit arithmetic a testbed has to settle first

Here is where most sandbox protocols quietly fail. Suppose the question is the one that matters for a triage system: **how often does the model send a true danger sign down the routine queue?** The only way to answer it is to audit messages by hand and count misses. At that point, sample size decides the answer before the model does.

The code below sizes that audit. The inputs are stated, including the miss rate, because the point is the arithmetic, not a claim about any product.

```python
import math

def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)

FN = 0.02  # assumed miss rate among true danger signs, per 100 triaged

print("Audit sizing for a helpline triage check (assumed miss rate 2% of danger signs)")
print()
print(f"{'audited':>8} {'prevalence':>11} {'danger signs':>13} {'misses exp.':>12} {'P(see none)':>12}")
for n in (200, 500, 1000, 2000):
    for prev in (0.02, 0.05, 0.10):
        k = n * prev
        print(f"{n:>8} {prev:>10.0%} {k:>13.1f} {k * FN:>12.2f} {(1 - FN) ** k:>12.0%}")

k_needed = math.ceil(math.log(0.05) / math.log(1 - FN))
print()
print(f"danger signs needed to bound the miss rate at 2% with zero observed misses: {k_needed}")
for prev in (0.02, 0.05, 0.10):
    print(f"  at {prev:.0%} danger-sign prevalence: {math.ceil(k_needed / prev):,} messages audited")

lo, hi = wilson(3, 60)
print()
print(f"3 misses in 60 danger signs reads as 5.0%; Wilson 95% interval {lo:.1%} to {hi:.1%}")
```

```text
Audit sizing for a helpline triage check (assumed miss rate 2% of danger signs)

 audited  prevalence  danger signs  misses exp.  P(see none)
     200         2%           4.0         0.08          92%
     200         5%          10.0         0.20          82%
     200        10%          20.0         0.40          67%
     500         2%          10.0         0.20          82%
     500         5%          25.0         0.50          60%
     500        10%          50.0         1.00          36%
    1000         2%          20.0         0.40          67%
    1000         5%          50.0         1.00          36%
    1000        10%         100.0         2.00          13%
    2000         2%          40.0         0.80          45%
    2000         5%         100.0         2.00          13%
    2000        10%         200.0         4.00           2%

danger signs needed to bound the miss rate at 2% with zero observed misses: 149
  at 2% danger-sign prevalence: 7,450 messages audited
  at 5% danger-sign prevalence: 2,980 messages audited
  at 10% danger-sign prevalence: 1,490 messages audited

3 misses in 60 danger signs reads as 5.0%; Wilson 95% interval 1.7% to 13.7%
```

Three things fall out of that table.

**A random audit will usually report zero misses even when the miss rate is 2%.** At 500 randomly chosen messages and a 5% danger-sign prevalence, the audit contains about 25 danger signs and expects half a miss. Sixty per cent of such audits see none, and a report that says "no missed danger signs found" is then a statement about the sample, not the system.

**You need 149 danger signs, not 149 messages, to bound the miss rate at 2% with no observed misses.** At 5% prevalence that is 2,980 audited messages; at 2% prevalence, 7,450. A sandbox protocol that promises "monthly review of 200 conversations" has promised a number that cannot answer its own question.

**A small audit with a few observed misses cannot support a point estimate.** Three misses in 60 danger signs reads as 5%, with a 95% interval from 1.7% to 13.7%. Publishing "5% miss rate" from that sample is not wrong so much as uninformative, and the interval is the honest form of the answer.

The fix is not a bigger random sample. It is stratification: audit the danger-sign stratum directly, drawing on messages already labelled positive by the escalated helpdesk, and add a small daily clinician review of unflagged messages as a drift check. The escalated cases are the cheap labels. A protocol that ignores them is paying for the same information twice.

How much cheaper, at real helpline traffic:

```python
import math

daily_queries = 10_000
prevalence = 0.05
flagged_per_day = daily_queries * prevalence
k_needed = math.ceil(math.log(0.05) / math.log(0.98))

print(f"flagged danger signs per day at {prevalence:.0%}: {flagged_per_day:,.0f}")
print(f"danger signs needed to bound a 2% miss rate with zero misses: {k_needed}")
print(f"stratified route, drawn from one day of flagged traffic: {k_needed / flagged_per_day:.0%}")
for prev in (0.02, 0.05):
    print(f"random route at {prev:.0%} prevalence: {math.ceil(k_needed / prev):,} messages to read")
print(f"reading effort, random versus stratified at 5%: {math.ceil(k_needed / 0.05) / k_needed:.1f}x")
```

```text
flagged danger signs per day at 5%: 500
danger signs needed to bound a 2% miss rate with zero misses: 149
stratified route, drawn from one day of flagged traffic: 30%
random route at 2% prevalence: 7,450 messages to read
random route at 5% prevalence: 2,980 messages to read
reading effort, random versus stratified at 5%: 20.0x
```

At 10,000 queries a day and a 5% danger-sign prevalence, 149 reviews is 30% of a single day of flagged traffic. The random route reads 2,980 messages for the same bound, twenty times the work, and it still has to be a random draw rather than the cases the helpdesk already escalated. The stratified design is not an optimisation. It is the difference between an audit that finishes inside a month and one that does not finish.

## The endpoint arithmetic behind "improve outcomes"

The endpoint choice is where the numbers get uncomfortable. Kenya's maternal mortality ratio is 355 deaths per 100,000 live births according to the Division of Reproductive, Maternal, Newborn, Child and Adolescent Health report cited by The Star, against an SDG target below 70. The National Council for Population and Development figure cited by Kenyans.co.ke puts annual deaths from pregnancy and childbirth complications at nearly 5,000. Kenya also records about 30,400 stillbirths a year, 15 per 1,000 births, and more than 40% of those are deaths of babies alive at labour onset, which points at intrapartum monitoring and emergency response rather than antenatal care.

Now size a trial on that endpoint. Detecting a 10% relative reduction in a 15-per-1,000 intrapartum stillbirth rate, from 15.0 to 13.5 per 1,000, at 80% power and two-sided 5% alpha, needs roughly 98,000 births per arm on a normal approximation. No county delivers that in a year of pilot.

This is not an argument against measuring outcomes. It is an argument about which measurement belongs where. A sandbox cannot be powered on mortality. It can be powered on the process outcomes that sit between a danger sign and a death: time from message to clinician contact, share of flagged cases that reach a facility within 24 hours, share of referrals with a documented receiving facility, stock-out days for the commodities the protocols assume. Those move in weeks and can be counted from the platform's own logs, provided someone pre-specifies the definitions before enrolment.

The temptation to borrow someone else's effect size should also be resisted. A three-country randomised trial published in npj Digital Medicine in September 2026 found that physicians given GPT-4o scored 18 percentage points higher on simulated primary care cases in Kenya, 10.7 in Indonesia and 7.2 in the Netherlands. It is a good result and it is about simulated cases; the authors state that harms were not assessed and that the findings derive from controlled conditions rather than real clinical practice. An 18-point gain on a case score is a reason to run a sandbox. It is not a forecast of what a deployment will do to a county's referral numbers.

## A five-question spec for the testbed

If the sandbox is going to be built, these are the questions its protocol should answer in writing, before the first model is enrolled.

1. **What is the endpoint, in units a county can count?** "Improves maternal outcomes" is not an endpoint. "Median minutes from danger-sign message to clinician contact, and share of flagged cases arriving at a facility within 24 hours" is.
2. **What is the comparator?** The npj trial's control arm had no internet and no clinical guidelines, which isolates the model's contribution and exaggerates it relative to real practice. A sandbox should compare against the standard of care a clinician actually has, not against a stripped room.
3. **How is the audit drawn?** State the stratum, the sample size, and the interval you will report. If the answer is a random slice of 200 messages, the arithmetic above says the audit cannot see what it is looking for.
4. **What is the harm register?** Missed danger signs, delayed escalations, wrong-language advice and data exposure all belong in a named log with an owner. "Harms were not assessed" is a sentence that should never appear in a sandbox report.
5. **Who owns the data and what happens at exit?** Oluga's condition about Kenyan ownership is the one that shapes procurement. A testbed that cannot say where the evaluation data lives, and what the vendor keeps after it leaves, will not survive its first county audit.

Item five deserves its own paragraph, because the law already sets the floor. Health status is named in the Data Protection Act 2019's definition of sensitive personal data, and the Office of the Data Protection Commissioner's guidance note on health data is explicit that purpose limitation bars reuse of patient data for other purposes, research included, without explicit consent. The same guidance states that a data protection impact assessment is mandatory where processing is likely to result in high risk. A testbed running on live message traffic should assume it qualifies. A sandbox protocol that treats the impact assessment as paperwork filed after launch has the sequencing backwards.

Two additions worth making to that list. Pre-register the protocol, including the endpoint definitions, so the evaluation cannot be redefined after results. And publish the negative findings, because the most useful row in the PROMPTS table is the one where the effect did not appear.

## Key takeaways

| Claim | What the evidence supports |
|---|---|
| Kenya is building a health AI sandbox | A sandbox was discussed and proposed on 3 December 2026; no agreement, budget or timeline was announced |
| A testbed is a sampling decision | A 500-message random audit at 5% prevalence sees zero misses 60% of the time at a 2% miss rate |
| 149 danger signs, not 149 messages | Bounding the miss rate at 2% with no observed misses needs 1,490 to 7,450 audited messages, depending on prevalence |
| Component gains are not programme effects | PROMPTS moved five domains by 0.06 to 0.09 SD and left danger-sign care seeking non-significant at p=0.096 |
| Mortality cannot be a pilot endpoint | A 10% relative fall in a 15-per-1,000 rate needs about 98,000 births per arm; process endpoints are where a testbed gets power |
| Borrowed effect sizes need their caveats | The 18-point Kenyan gain in the npj trial was on simulated cases, with harms not assessed |

## References

- Ministry of Health, Kenya. *Kenya and Google DeepMind Explore AI Solutions to Strengthen Healthcare Delivery*. 3 December 2026, posted 5 December 2026 — [health.go.ke](https://www.health.go.ke/kenya-and-google-deepmind-explore-ai-solutions-strengthen-healthcare-delivery)
- Muchira, Christine. *Kenya targets AI solutions for maternal, newborn healthcare*. KBC, 3 December 2026 — [kbc.co.ke](https://www.kbc.co.ke/kenya-targets-ai-solutions-for-maternal-newborn-healthcare/)
- Luchi, Athuman. *Kenya moves to Integrate Artificial Intelligence into Health Services*. Radio Kaya, 3 December 2026 — [radiokaya.co.ke](https://radiokaya.co.ke/kenya-moves-to-integrate-artificial-intelligence-into-health-services/)
- Magwambo, Eunice. *How AI is being used to save mums, newborns*. The Star, 7 December 2026 — [the-star.co.ke](https://www.the-star.co.ke/news/big-read/2026-12-06-healthcare)
- Amunga, Maxwell. *Taifa Care Eyes AI-Powered System to Track Pregnancy, Births and Child Health*. Kenyans.co.ke, 25 August 2026 — [kenyans.co.ke](https://www.kenyans.co.ke/news/126464-taifa-care-eyes-ai-powered-system-track-pregnancy-births-and-child-health)
- Vatsa, Rajet, et al. *A digital health platform for maternal and newborn care in Kenya: a cluster randomised trial*. PLOS Medicine — [PMC11835334](https://pmc.ncbi.nlm.nih.gov/articles/PMC11835334/)
- Rounding, Nicholas, et al. *Impact of LLM assistance on physician decision-making: a multi-country randomized controlled trial*. npj Digital Medicine, 9 September 2026 — [nature.com](https://www.nature.com/articles/s41746-026-03111-5)
- Ministry of Information, Communications and the Digital Economy. *Kenya Artificial Intelligence Strategy 2025–2030* — [ict.go.ke](https://ict.go.ke/node/641)
- Office of the Data Protection Commissioner. *Guidance Note on the Processing of Health Data* — [odpc.go.ke](https://www.odpc.go.ke/wp-content/uploads/2024/02/ODPC-Guidance-Note-on-Processing-of-Health-Data.pdf)
- OECD.AI. *Regulatory Sandbox, Communications Authority of Kenya* — [oecd.ai](https://oecd.ai/en/dashboards/policy-initiatives/regulatory-sandbox-4925)

## Related posts

- [Certified in Europe, Judged at the Health Post: What a Class IIb CE Mark Really Buys Primary Care](/posts/ai-primary-care-class-iib-ce/) — the procurement side of the same problem
- [The Model Was Not the Intervention: Reading Tanzania's Retina Screening Trial](/posts/tanzania-retina-screening-trial/) — where a screening effect goes when the delivery layer is thin
- [The Bottleneck Is Adoption, Not Innovation: Reading Nigeria's AI Maternal Health Multiplier](/posts/nigeria-maternal-health-multiplier/) — the cost arithmetic behind phone-based maternal care
- [Prequalified: WHO Opens Its Procurement List to AI TB Screening Software](/posts/who-prequalification-cad-tb-ai-screening/) — what an international evaluation actually certifies
