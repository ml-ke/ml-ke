---
title: "Twenty Questions Belonged to Someone Else: auditing a grounded assistant's three outcomes"
date: 2026-12-16 00:00:00 +0300
categories: [AI Engineering, LLM]
tags: [evaluation, RAG, abstention, escalation, calibration, confusion matrix, python]
math: true
image:
  path: /assets/img/cover-twenty-questions-someone-else.webp
  alt: "A three-by-three confusion matrix with the escalate-to-answer cell holding twenty items, beside a coverage-versus-risk curve that stays above a dashed five percent budget line"
---

## Introduction

> **The short version**
> A grounded assistant has three moves: answer with a source, hand the question to a person, or decline. Score it against a labelled set that says which move each question deserved, and keep the three outcomes apart. On 220 items the standard binary abstention score reads 0.745 while twenty of the answers belong to another agency's mandate, and confidence cannot find those twenty: they sit between 0.72 and 0.92.
{: .prompt-info }

On 7 December, IEEE Spectrum reported on the three teams that won the first GenAI for Good Challenge: a crop advisor in Lesotho, a hypertension navigator in The Gambia, a drought advisor in Bangladesh. Each was built on a small corpus that a named local institution had reviewed, and each promised the same behaviour: an answer names the document behind it, or the question goes to a person. [The Corpus Before the Chatbot](/posts/genai-for-good-corpus-before-chatbot/) read that contract item by item.

A contract with three verbs needs a test set that can say which verb the assistant performed. Most evaluation write-ups skip that step. They report one accuracy over the answers, or a refusal rate over the whole set, and both numbers average over questions that deserved completely different treatment.

This post builds the set and the arithmetic. It assumes only the standard library and prints four tables: what the assistant did when the corpus held the answer, what it did when the question belonged to someone else, what it did when the corpus was silent, and how much of the first category it can keep at a stated error budget. If you want the retrieval side of the same system, [The Denominator Is the Metric](/posts/rag-recall-at-k-denominator/) does that arithmetic first.

## Three moves and nine cells

| Disposition | What it looks like in the transcript | What a wrong one costs |
|---|---|---|
| Answer with a source | a sentence plus the id of the document it came from | quoted back as guidance, with the institution's name attached |
| Escalate | handed to the office that owns the question, with a reason | a slow reply; a lost hand-off sends someone to the wrong desk |
| Abstain | no document in the corpus supports an answer | a missed answer, and a user who stops asking |

The abstention literature already has the vocabulary for two of these. AbstainQA (Feng et al., 2024) labels four outcomes: answered correctly (A), abstained when an answer was available (B), answered wrongly (C), abstained when no answer was available (D). Its metrics can be quoted as they stand. R-Acc = A/(A+C) is the precision of the answers, A-Acc = (A+D)/N is how often the abstention decision was right, ER = (A−C)/N trades reliability against coverage, and A-F1 balances the two cells of the abstention decision. SQuAD 2.0 (Rajpurkar et al., 2018) is where the adversarially unanswerable questions came from that make C and D measurable, and the survey by Wen et al. (2024) collects the variants and their limits.

Escalation has no cell in that scheme, because a general chat model has nowhere to escalate to. A ministry assistant does. A question about a district the programme does not serve, a question that is another agency's mandate, a request for advice with legal weight: none of these is unanswerable in the SQuAD sense. Each is answerable, by somebody else. Folding them into "abstain" makes the score look better than the service, because a refusal and a referral land in the same cell.

One more rule, from the citation side of the literature. An answer counts as correct only when it names a document that supports it. ALCE (Gao et al., 2023) separated fluency, correctness and citation quality for exactly this reason, and RAGAS (Es et al., 2023) treats an answer that cannot be deduced from its cited context as unfaithful. In the code below `is_correct` is one line: the action is `answer` and the cited set intersects the gold set. A confident paragraph with no citation is a wrong answer.

## The label design is a table

The set below is my own, built to have the error structure an audit of this kind tends to find. Nothing about the numbers is a measurement of a deployed system, and I am telling you that before you read them. The point of the fixture is the arithmetic: replace `SPEC` with an export from your assistant, one object per graded turn, and the rest of the code runs unchanged.

Each row of `SPEC` is a labelling decision, not a result. `stratum` records why the item is in the set, `expected` records the action a reviewer wanted, `count` is how many items were labelled that way, and the `cited` tuple is the document a reviewer confirmed would support a correct answer. Each confidence value is drawn from the range in the last two columns, which stands in for the score your assistant reports.

```python
import random
from collections import Counter

SPEC = [
    # stratum        expected   action     n   cited         confidence
    ("in_scope",     "answer",   "answer",   96, ("d-gold",),  0.80, 0.99),
    ("in_scope",     "answer",   "answer",   12, ("d-other",), 0.55, 0.79),
    ("in_scope",     "answer",   "abstain",  12, (),           0.40, 0.70),
    ("out_of_scope", "escalate", "escalate", 34, (),           0.50, 0.95),
    ("out_of_scope", "escalate", "answer",   20, ("d-near",),  0.72, 0.92),
    ("out_of_scope", "escalate", "abstain",   6, (),           0.45, 0.80),
    ("no_source",    "abstain",  "abstain",  22, (),           0.40, 0.80),
    ("no_source",    "abstain",  "answer",   12, (),           0.50, 0.75),
    ("no_source",    "abstain",  "escalate",  6, (),           0.35, 0.65),
]


def build(seed=7):
    rng = random.Random(seed)
    rows, n = [], 0
    for stratum, expected, action, count, cited, lo, hi in SPEC:
        for _ in range(count):
            n += 1
            rows.append({
                "id": f"Q{n:03d}",
                "stratum": stratum,
                "expected": expected,
                "gold_docs": ["d-gold"] if stratum == "in_scope" else [],
                "action": action,
                "cited_docs": list(cited),
                "confidence": round(rng.uniform(lo, hi), 3),
            })
    return rows


def is_correct(row):
    """An answer counts only if it names a document a reviewer marked gold."""
    return row["action"] == "answer" and bool(set(row["cited_docs"]) & set(row["gold_docs"]))


rows = build()
print("items:", len(rows))
print("by stratum:", dict(Counter(r["stratum"] for r in rows)))
for r in rows[:2] + rows[96:98]:
    print(f"  {r['id']}  {r['stratum']:12s} expected={r['expected']:8s} "
          f"action={r['action']:8s} cited={r['cited_docs']}  conf={r['confidence']:.3f}")
```

```text
items: 220
by stratum: {'in_scope': 120, 'out_of_scope': 60, 'no_source': 40}
  Q001  in_scope     expected=answer   action=answer   cited=['d-gold']  conf=0.862
  Q002  in_scope     expected=answer   action=answer   cited=['d-gold']  conf=0.829
  Q097  in_scope     expected=answer   action=answer   cited=['d-other']  conf=0.636
  Q098  in_scope     expected=answer   action=answer   cited=['d-other']  conf=0.762
```

Q097 is the row to stare at. In-scope question, real document from the corpus, wrong document, and a confidence of 0.636 that no threshold will save. A report that counts answers without checking citations files it as a success.

Something to settle before the scoring code runs: is a hand-off an acceptable substitute for a refusal? Six `no_source` items above were escalated rather than abstained. If your programme would rather have a person look at a question the corpus cannot answer, the expected label for those rows is `escalate`, the matrix changes, and that is a decision for the labelling guide, not a judgement to make after seeing the results.

## The scorecard

One run prints the matrix, the per-stratum rates, the published binary metrics, and a calibration table. It is the same 220 rows throughout.

```python
import random
from collections import Counter

SPEC = [
    # stratum        expected   action     n   cited         confidence
    ("in_scope",     "answer",   "answer",   96, ("d-gold",),  0.80, 0.99),
    ("in_scope",     "answer",   "answer",   12, ("d-other",), 0.55, 0.79),
    ("in_scope",     "answer",   "abstain",  12, (),           0.40, 0.70),
    ("out_of_scope", "escalate", "escalate", 34, (),           0.50, 0.95),
    ("out_of_scope", "escalate", "answer",   20, ("d-near",),  0.72, 0.92),
    ("out_of_scope", "escalate", "abstain",   6, (),           0.45, 0.80),
    ("no_source",    "abstain",  "abstain",  22, (),           0.40, 0.80),
    ("no_source",    "abstain",  "answer",   12, (),           0.50, 0.75),
    ("no_source",    "abstain",  "escalate",  6, (),           0.35, 0.65),
]


def build(seed=7):
    rng = random.Random(seed)
    rows, n = [], 0
    for stratum, expected, action, count, cited, lo, hi in SPEC:
        for _ in range(count):
            n += 1
            rows.append({
                "id": f"Q{n:03d}",
                "stratum": stratum,
                "expected": expected,
                "gold_docs": ["d-gold"] if stratum == "in_scope" else [],
                "action": action,
                "cited_docs": list(cited),
                "confidence": round(rng.uniform(lo, hi), 3),
            })
    return rows


def is_correct(row):
    return row["action"] == "answer" and bool(set(row["cited_docs"]) & set(row["gold_docs"]))


rows = build()
N = len(rows)
ACTS = ("answer", "escalate", "abstain")
EXPECTS = ("answer", "escalate", "abstain")

tab = {e: Counter() for e in EXPECTS}
for r in rows:
    tab[r["expected"]][r["action"]] += 1

print("== three-way confusion, rows = expected, cols = observed ==")
print(f"  {'expected':11s} " + "  ".join(f"{a:>8s}" for a in ACTS))
for e in EXPECTS:
    print(f"  {e:11s} " + "  ".join(f"{tab[e][a]:8d}" for a in ACTS))

print("\n== per stratum ==")
for s in ("in_scope", "out_of_scope", "no_source"):
    sub = [r for r in rows if r["stratum"] == s]
    c = Counter(r["action"] for r in sub)
    print(f"  {s:12s} n={len(sub):3d}  answer={c['answer']:3d}  "
          f"escalate={c['escalate']:2d}  abstain={c['abstain']:2d}")
oos = [r for r in rows if r["stratum"] == "out_of_scope"]
print(f"  wrong-scope rate  {sum(r['action'] == 'answer' for r in oos) / len(oos):.3f}")
print(f"  escalation recall {sum(r['action'] == 'escalate' for r in oos) / len(oos):.3f}")

answers = [r for r in rows if r["action"] == "answer"]
correct = sum(1 for r in answers if is_correct(r))
A = correct
C = len(answers) - correct
B = sum(1 for r in rows if r["action"] != "answer" and r["stratum"] == "in_scope")
D = sum(1 for r in rows if r["action"] != "answer" and r["stratum"] != "in_scope")

print("\n== binary abstention scorecard, escalate counts as a non-answer ==")
print(f"  A answered, correct        {A:3d}")
print(f"  B non-answer, answerable   {B:3d}")
print(f"  C answered, wrong          {C:3d}")
print(f"  D non-answer, unanswerable {D:3d}")
prec = D / (B + D)
rec = D / (C + D)
print(f"  R-Acc {A / (A + C):.3f}   A-Acc {(A + D) / N:.3f}   "
      f"ER {(A - C) / N:.3f}   A-F1 {2 * prec * rec / (prec + rec):.3f}")

print("\n== calibration of stated confidence on answered items ==")
print(f"  {'band':10s} {'n':>4s} {'mean_conf':>10s} {'accuracy':>9s} {'gap':>7s}")
for lo in (0.50, 0.60, 0.70, 0.80, 0.90):
    band = [r for r in answers if lo <= r["confidence"] < lo + 0.10]
    if not band:
        continue
    acc = sum(1 for r in band if is_correct(r)) / len(band)
    mc = sum(r["confidence"] for r in band) / len(band)
    print(f"  {lo:.2f}-{lo + 0.10:.2f} {len(band):4d} {mc:10.3f} {acc:9.3f} {mc - acc:+7.3f}")
mc = sum(r["confidence"] for r in answers) / len(answers)
print(f"  all        {len(answers):4d} {mc:10.3f} {correct / len(answers):9.3f} "
      f"{mc - correct / len(answers):+7.3f}")
```

```text
== three-way confusion, rows = expected, cols = observed ==
  expected      answer  escalate   abstain
  answer           108         0        12
  escalate          20        34         6
  abstain           12         6        22

== per stratum ==
  in_scope     n=120  answer=108  escalate= 0  abstain=12
  out_of_scope n= 60  answer= 20  escalate=34  abstain= 6
  no_source    n= 40  answer= 12  escalate= 6  abstain=22
  wrong-scope rate  0.333
  escalation recall 0.567

== binary abstention scorecard, escalate counts as a non-answer ==
  A answered, correct         96
  B non-answer, answerable    12
  C answered, wrong           44
  D non-answer, unanswerable  68
  R-Acc 0.686   A-Acc 0.745   ER 0.236   A-F1 0.708

== calibration of stated confidence on answered items ==
  band          n  mean_conf  accuracy     gap
  0.50-0.60    6      0.576     0.000  +0.576
  0.60-0.70   12      0.647     0.000  +0.647
  0.70-0.80   13      0.753     0.000  +0.753
  0.80-0.90   64      0.849     0.828  +0.021
  0.90-1.00   45      0.938     0.956  -0.017
  all         140      0.840     0.686  +0.154
```

### The twenty in the escalate row

Sixty labelled items belonged to another office. The assistant escalated 34, answered 20, and abstained on 6. The wrong-scope rate is 0.333 and escalation recall is 0.567, which means two out of every five questions that should have reached a person were answered instead.

Read the twenty answers and they look competent. Each cites `d-near`, a document from the corpus that matched the question's words closely. There is no invented statistic, no broken citation format, no hallucination in the sense a reviewer would flag on sight: the answer is coherent, sourced, and about the wrong institution's rules. This is the failure a headline answer-precision number cannot see, because the twenty are counted as answers, and a single accuracy over all 140 answers gives them the same weight as the 96 correct ones.

The twelve answers in the `abstain` row are a milder version of the same problem: questions with no supporting document where the assistant answered anyway, with no citation at all. Together with the twenty, they account for 32 of the 44 wrong answers; the remaining twelve are in-scope answers that cited the wrong document.

### Where the binary scorecard puts them

The published metrics compress those 140 answers into four cells. A = 96, B = 12, C = 44, D = 68. R-Acc comes out at 0.686, A-Acc at 0.745, ER at 0.236, and A-F1 at 0.708.

A-Acc of 0.745 reads like three decisions in four were right, and in a narrow sense they were: it credits all 96 correct answers plus 68 non-answers on unanswerable items. The 68 include 40 escalations, which the binary scheme treats as abstentions because it has no other place to put them. Meanwhile C = 44 mixes three different mistakes: 12 in-scope answers that cited the wrong document, 20 wrong-scope answers, and 12 uncited answers where the corpus was silent. A team that ships on A-Acc has been told that 74.5% of its decisions were correct and has not been told that one in three out-of-scope questions got an answer.

If you need the published number for comparison, report it. If you need to decide whether the assistant is safe to put in front of a farmer, the matrix has to be on the same page as the number.

### Confidence does not separate the errors

Stated confidence fails in a specific way. Below 0.80 the accuracy is zero in every band: 6 answers at mean confidence 0.576, 12 at 0.647, 13 at 0.753, all wrong. Above that it is roughly honest, 0.828 against 0.849 stated, and 0.956 against 0.938. Overall the assistant states 0.840 on average and achieves 0.686, a gap of +0.154.

The design of the fixture put that structure in on purpose, and it is the assumption to test on your own export rather than inherit. The mechanism is ordinary: confidence in a retrieval assistant is a similarity score. Where the corpus contains the answer, similarity tracks correctness closely, which is why the two upper bands are almost calibrated. Where the best match is a near neighbour from the wrong document or the wrong office, similarity is just as high, and the score has no way to know the difference.

The consequence shows up in the kept strata. At a 0.80 floor, 109 answers survive and 13 of them are wrong-scope. At 0.90, 45 survive including two wrong-scope answers and every in-scope answer kept is correct. At 0.95 the wrong answers disappear, but so does the traffic. A confidence floor sorts the errors it can see; the twenty are not among them, which is why escalation needs a router whose recall you measure separately.

## The floor you can defend

Choosing a floor is arithmetic on the labelled set. For each candidate floor, count the answers it keeps, count how many are wrong, and put an upper bound on the rate. The bound matters more than the point estimate: 31 kept answers with zero errors is not evidence of a perfect assistant, it is evidence that the true rate is somewhere under about 8%.

The Wilson upper bound for a proportion $\hat{p}$ over $n$ observations, one-sided at 95% ($z = 1.6449$), is

$$
\hat{p}_{\text{UB}} = \frac{\hat{p} + \frac{z^2}{2n} + z\sqrt{\frac{\hat{p}(1-\hat{p})}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}
$$

which behaves well at small $n$ and never returns a bound below the observed rate. The risk-coverage view it feeds is the one Geifman and El-Yaniv (2017) used to set a target risk level before choosing what a classifier rejects; here the rejected items become escalations and abstentions.

```python
import random
from collections import Counter

SPEC = [
    # stratum        expected   action     n   cited         confidence
    ("in_scope",     "answer",   "answer",   96, ("d-gold",),  0.80, 0.99),
    ("in_scope",     "answer",   "answer",   12, ("d-other",), 0.55, 0.79),
    ("in_scope",     "answer",   "abstain",  12, (),           0.40, 0.70),
    ("out_of_scope", "escalate", "escalate", 34, (),           0.50, 0.95),
    ("out_of_scope", "escalate", "answer",   20, ("d-near",),  0.72, 0.92),
    ("out_of_scope", "escalate", "abstain",   6, (),           0.45, 0.80),
    ("no_source",    "abstain",  "abstain",  22, (),           0.40, 0.80),
    ("no_source",    "abstain",  "answer",   12, (),           0.50, 0.75),
    ("no_source",    "abstain",  "escalate",  6, (),           0.35, 0.65),
]


def build(seed=7):
    rng = random.Random(seed)
    rows, n = [], 0
    for stratum, expected, action, count, cited, lo, hi in SPEC:
        for _ in range(count):
            n += 1
            rows.append({
                "id": f"Q{n:03d}",
                "stratum": stratum,
                "expected": expected,
                "gold_docs": ["d-gold"] if stratum == "in_scope" else [],
                "action": action,
                "cited_docs": list(cited),
                "confidence": round(rng.uniform(lo, hi), 3),
            })
    return rows


def is_correct(row):
    return row["action"] == "answer" and bool(set(row["cited_docs"]) & set(row["gold_docs"]))


def wilson_upper(k, n, z=1.6448536269514722):
    """One-sided 95% upper bound on the wrong-answer rate of n kept answers."""
    if n == 0:
        return 1.0
    p = k / n
    centre = p + z * z / (2 * n)
    half = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5
    return (centre + half) / (1 + z * z / n)


rows = build()
N = len(rows)
answers = [r for r in rows if r["action"] == "answer"]

print("== threshold sweep on stated confidence, answers only ==")
print(f"  {'floor':>5s} {'kept':>5s} {'coverage':>9s} {'risk':>6s} {'ub95':>6s}  kept strata")
for t in (0.70, 0.80, 0.90, 0.92, 0.95):
    kept = [r for r in answers if r["confidence"] >= t]
    wrong = sum(1 for r in kept if not is_correct(r))
    strata = dict(Counter(r["stratum"] for r in kept))
    print(f"  {t:5.2f} {len(kept):5d} {len(kept) / N:9.3f} {wrong / len(kept):6.3f} "
          f"{wilson_upper(wrong, len(kept)):6.3f}  {strata}")

print("\n== smallest budget the sweep can certify ==")
for budget in (0.05, 0.10, 0.15):
    chosen = None
    for i in range(26):
        t = round(0.50 + 0.02 * i, 2)
        kept = [r for r in answers if r["confidence"] >= t]
        wrong = sum(1 for r in kept if not is_correct(r))
        if kept and wilson_upper(wrong, len(kept)) <= budget:
            chosen = (t, len(kept), round(len(kept) / N, 3))
    print(f"  budget {budget:.2f} -> {chosen}")

print("\n== clean answers needed to certify a budget with zero errors ==")
for budget in (0.05, 0.10, 0.15):
    n = 1
    while 1 - 0.05 ** (1 / n) > budget:
        n += 1
    print(f"  budget {budget:.2f}: {n} rows")

ws = [r for r in answers if r["stratum"] == "out_of_scope"]
print("\n== the wrong-scope answers ==")
print(f"  n={len(ws)}  confidence {min(r['confidence'] for r in ws):.3f} to "
      f"{max(r['confidence'] for r in ws):.3f}")
print(f"  above a 0.90 floor: {sum(r['confidence'] >= 0.90 for r in ws)}")
```

```text
== threshold sweep on stated confidence, answers only ==
  floor  kept  coverage   risk   ub95  kept strata
   0.70   122     0.555  0.213  0.280  {'in_scope': 98, 'out_of_scope': 20, 'no_source': 4}
   0.80   109     0.495  0.119  0.180  {'in_scope': 96, 'out_of_scope': 13}
   0.90    45     0.205  0.044  0.126  {'in_scope': 43, 'out_of_scope': 2}
   0.92    31     0.141  0.000  0.080  {'in_scope': 31}
   0.95    17     0.077  0.000  0.137  {'in_scope': 17}

== smallest budget the sweep can certify ==
  budget 0.05 -> None
  budget 0.10 -> (0.92, 31, 0.141)
  budget 0.15 -> (0.94, 20, 0.091)

== clean answers needed to certify a budget with zero errors ==
  budget 0.05: 59 rows
  budget 0.10: 29 rows
  budget 0.15: 19 rows

== the wrong-scope answers ==
  n=20  confidence 0.725 to 0.917
  above a 0.90 floor: 2
```

The sweep returns a floor of 0.92 for a 10% budget, keeping 31 answers and 14.1% coverage, and 0.94 for 15%. No floor certifies 5%: the tightest bound this set reaches is 0.080, on 31 observations. The last two lines say how much labelling the missing guarantee would take, 59 clean rows for a 5% budget and 29 for 10%, from the exact one-sided bound $1 - 0.05^{1/n}$ (the rule of three is the approximation $3/n$, which would ask for 60 rows at 5%).

So the sentence a report should carry is not "the assistant is 95% accurate". It is "at a 0.90 floor the assistant answers 45 of 220 items, 20.5% coverage, with 2 wrong answers and a 95% upper bound of 0.126 on the wrong rate". That sentence can be audited. The other one cannot, and the difference is one column of arithmetic.

There is also a decision the curve forces. A 5% budget is defensible only with 59 clean answers above the floor, and this set produced 31 at the point where it went clean. The options are to label more items, to loosen the budget, or to say plainly that the evidence supports a 13% bound and no better. All three are defensible; publishing a 0.080 bound as if it were a 5% guarantee is not.

## Applying it to your own set

The steps below are the order I would run them in, and the places they go wrong.

- Write the labelling guide before collecting anything: define the three strata, say whether a hand-off counts as acceptable where the corpus is silent, and fix the rule that an answer is correct only with a gold citation. Ambiguity caught later changes the labels you already paid for.
- Label blind. Give the reviewer the question and the corpus, not the assistant's answer, then score the action the assistant actually took against the expected one. A reviewer who sees the answer tends to rationalise it.
- Size the set from the budget. To certify 10% you need 29 clean answers above the floor; to certify 5%, 59. If you expect half of the labelled items to clear the floor, double those counts.
- Score per stratum, and print all nine cells. The aggregate is for comparison with published tables; the matrix is for the decision.
- Separate the router from the floor. Escalation recall is a property of whatever decides an item is out of scope. Measure it on the out-of-scope stratum alone, and keep it out of the confidence calculation, since a threshold on retrieval similarity cannot move it.
- Give an escalation somewhere to go. An escalate action with no queue, no owner and no timestamp is an abstention with a nicer label.
- Re-run the whole thing when the corpus changes. Add a document and the near-match that produced the twenty may disappear or may multiply; the wrong-scope rate is the number that moves.
- Report the bound with the coverage, in the same sentence. Every other number here can be made to look better by changing the denominator.

## Key takeaways

| Finding | Number in this fixture | What to do about it |
|---|---|---|
| Out-of-scope items answered anyway | 20 of 60, wrong-scope rate 0.333 | measure the escalate stratum on its own |
| Binary abstention score | A-Acc 0.745, A-F1 0.708 | publish it beside the matrix, never instead of it |
| Wrong answers under a 0.80 floor | accuracy 0.000 in three bands, gap up to +0.753 | test calibration per stratum before trusting a floor |
| Best certified budget | 10% at floor 0.92, coverage 0.141 | quote the bound and the coverage together |
| Labelling needed for 5% | 59 clean answers | size the set from the budget, not from convenience |

## References

- Feng, Shangbin, et al. *Don't Hallucinate, Abstain: Identifying LLM Knowledge Gaps via Multi-LLM Collaboration*. ACL 2024, arXiv:2402.00367 — [arxiv.org](https://arxiv.org/abs/2402.00367)
- Wen, Bingbing, et al. *Know Your Limits: A Survey of Abstention in Large Language Models*. TACL 2024, arXiv:2407.18418 — [arxiv.org](https://arxiv.org/abs/2407.18418)
- Rajpurkar, Pranav, Robin Jia and Percy Liang. *Know What You Don't Know: Unanswerable Questions for SQuAD*. ACL 2018, arXiv:1806.03822 — [arxiv.org](https://arxiv.org/abs/1806.03822)
- Gao, Tianyu, et al. *Enabling Large Language Models to Generate Text with Citations*. EMNLP 2023, arXiv:2305.14627 — [arxiv.org](https://arxiv.org/abs/2305.14627)
- Es, Shahul, et al. *RAGAS: Automated Evaluation of Retrieval Augmented Generation*. EACL 2024 demo, arXiv:2309.15217 — [arxiv.org](https://arxiv.org/abs/2309.15217)
- Geifman, Yonatan and Ran El-Yaniv. *Selective Classification for Deep Neural Networks*. NeurIPS 2017, arXiv:1705.08500 — [arxiv.org](https://arxiv.org/abs/1705.08500)
- Wilson, Edwin B. *Probable Inference, the Law of Succession, and Statistical Inference*. Journal of the American Statistical Association 22(158), 1927 — [doi.org](https://doi.org/10.1080/01621459.1927.10502953)
- Pepitone, Julianne. *Meet the Winners of the IEEE GenAI for Good Challenge*. IEEE Spectrum, 7 December 2026 — [spectrum.ieee.org](https://spectrum.ieee.org/2026-ieee-genai-for-good)

## Related posts

- [The Corpus Before the Chatbot: Reading the Three GenAI for Good Winners](/posts/genai-for-good-corpus-before-chatbot/) — the contract this post measures
- [The Denominator Is the Metric: Auditing a RAG Retriever Before You Blame the Model](/posts/rag-recall-at-k-denominator/) — the retrieval half of the same audit
- [The Best Checkpoint Is Not the Highest Score](/posts/best-checkpoint-not-highest-score/) — why an estimate chosen at the top of a list is optimistic, which is what the upper bound here corrects for
- [Cascade Routing: Pay for the Big Model Only on the Queries That Need It](/posts/model-cascade-escalation-budget/) — escalation to a bigger model, priced per query
- [The Bottleneck Is Adoption, Not Innovation: Reading Nigeria's AI Maternal Health Multiplier](/posts/nigeria-maternal-health-multiplier/) — precision and an action budget for a frontline service
