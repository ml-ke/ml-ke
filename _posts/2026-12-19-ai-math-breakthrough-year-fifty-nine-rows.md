---
title: "Fifty-Nine Rows and Three Axioms: Reading AI's Breakthrough Year in Mathematics"
date: 2026-12-19 00:00:00 +0300
categories: [Math, AI Engineering]
tags: [mathematics, research evaluation, the Riemann hypothesis, lean, formal verification, peer review, open problems]
image:
  path: /assets/img/cover-ai-math-breakthrough-year-fifty-nine-rows.webp
  alt: "A six-bar ledger of entries per month, four in July to twenty in December, beside a verification panel listing 175,187 compiling modules, five theorems on three axioms and a proof cut from seventeen million lines to seventy-six thousand"
---

## What the award named

> **The short version**
> On 17 December *Science* named the transformation of mathematics by artificial intelligence its 2026 Breakthrough of the Year. The evidence is a set of claimed proofs, headlined by the Riemann hypothesis on 20 November. This post reads the ledger those claims are logged in: 59 entries in a Wikipedia table between 16 July and 18 December, the labs named, the fields, and the kind of check each row offers. The table is short, it accelerates, and its final column is more informative than the headline.
{: .prompt-info }

On 17 December 2026 *Science* named the transformation of mathematics by artificial intelligence its 2026 Breakthrough of the Year. The write-up is "Math's metamorphosis: 2026 Breakthrough of the Year" by Tom Howarth, in volume 394, issue 6830, pages 1290 to 1291, DOI 10.1126/science.aep0959. The sentence about timing is the one every summary kept quoting: "Although impressive results came thick and fast from the year's beginning, September marked the start of a blizzard of landmark proofs."

Nine runner-ups were named beside it, and two of them come from Chinese research teams: new evidence from the Beijing Spectrometer III experiment for glueballs, and the first nuclear clocks, built by independent teams in Europe and China. The award is Western, but the year it describes was not confined to Western labs.

The award coverage sums the year up in a handful of claims. On 20 November, Levent Alpöge, a number theorist employed by Anthropic, announced in a four-page post on his personal website a proof of the Riemann hypothesis and of its generalisation to Dirichlet L-functions, developed with an internal version of Claude. The conjecture had stood open for 167 years. OpenAI claimed to have solved the Navier–Stokes existence and smoothness problem, one of the seven Millennium Prize Problems. OpenAI and Anthropic independently reported refutations of the exponential time hypothesis, a 27-year-old assumption in theoretical computer science. And OpenAI uploaded 722 AI-generated manuscripts on unsolved problems in one evening, then withdrew three within a day.

*Science* printed the caveat that keeps the story honest as well. It remains unclear how many of these results will withstand scrutiny, and the Riemann proof arrived as an idea buried in seventeen million lines of Lean, the proof assistant's programming language, which mathematicians were still reading.

## The ledger the headline rests on

Almost every one of those claims is written down in a public ledger, and the ledger can be counted. The Wikipedia article "List of mathematical discoveries made with artificial intelligence" keeps a table of them month by month from July 2026, with a "Before mid-2026" section that runs back through the Ramanujan machine of February 2021, AlphaTensor, AlphaEvolve and the formalizations of 2025.

The table is the artifact worth reading, because its columns are the ones the press coverage drops. Date, author or authors, LLM, field, topic, location in a file repository, and a peer review column. That last column is where a row says what has actually been done to check it: "working paper uploaded to GitHub", "Lean formalization verified by Andrew Sutherland", "review pending", "Verified by several independent mathematicians".

I pulled the "After mid-2026" section through the MediaWiki API on 19 December and parsed its six tables. The count is 59 rows, dated from 16 July to 18 December 2026.

| Month | Entries | Representative rows |
|---|---|---|
| July | 4 | cycle double cover conjecture, Jacobian conjecture counterexample, Crouzeix, Dinitz–Garg–Goemans |
| August | 11 | non-sofic groups, Sendov, complex structure on the 6-sphere, share of zeta zeros |
| September | 7 | Fermat's Last Theorem formalized, Köthe, Dittert, N conjecture |
| October | 5 | matrix multiplication, local smoothing, exponential time hypothesis, Yang–Mills existence |
| November | 12 | Riemann hypothesis, Navier–Stokes, VP vs VNP, matrix multiplication lower bound |
| December | 20 | abc, Beal, Schanuel, Vaught, Artin, Dedekind, Whitehead, Erdős–Hajnal |

The field column runs well beyond number theory, though number theory leads it. Complexity theory, graph theory, combinatorics, algebraic and analytic number theory, harmonic analysis, differential geometry, quantum complexity, model theory, algebraic topology, percolation theory and computational geometry all appear.

Counting by the lab named in the LLM column gives OpenAI 26 rows (44.1%), Anthropic 16 (27.1%), Google 6 (10.2%), and 13 rows (22.0%) with no lab named; two rows name two labs. The unnamed rows are mostly rows where the model is described rather than named: ten read "Unreleased internal model", two "Internal models", one "Unknown". Most of those link to OpenAI's repository, so the OpenAI figure is a floor rather than a total.

## The pace, measured

The ledger answers a question the headline cannot: how fast. This is the only calculation in the post, and it uses nothing but the standard library.

{% raw %}
```python
# The 59 rows of the Wikipedia table "List of mathematical discoveries made
# with artificial intelligence", section "After mid-2026", read through the
# MediaWiki API on 19 December 2026 and frozen here as
# (date, LLM column as printed, review flags in the table's review cells):
#   lean   = a Lean formalization is mentioned for the entry
#   review = an independent human reviewer or exposition is named
ROWS = [
    ("2026-07-16", "GPT-5.6 Sol Ultra", "review"),
    ("2026-07-20", "Claude Fable 5", "review"),
    ("2026-07-22", "GPT-5.6 Pro", "-"),
    ("2026-07-27", "GPT-5.6 Sol", "review"),
    ("2026-08-01", "Unreleased version of GPT-6 Astra", "lean"),
    ("2026-08-01", "Unreleased version of GPT-6 Astra", "lean+review"),
    ("2026-08-01", "Unreleased version of GPT-6 Astra", "lean+review"),
    ("2026-08-03", "OpenAI GPT-5.6 Pro", "lean"),
    ("2026-08-10", "Unreleased research version of Claude", "review"),
    ("2026-08-12", "Unreleased version of Claude", "-"),
    ("2026-08-20", "Unreleased version of Claude", "-"),
    ("2026-08-24", "Claude", "lean"),
    ("2026-08-25", "GPT-5.6 Sol", "lean"),
    ("2026-08-28", "Anthropic, Claude", "lean"),
    ("2026-08-30", "OpenAI", "-"),
    ("2026-09-04", "Anthropic, Claude", "lean+review"),
    ("2026-09-04", "Epoch AI, GPT-6 Astra", "lean+review"),
    ("2026-09-05", "Epoch AI, GPT-6 Astra", "lean"),
    ("2026-09-05", "Epoch AI, GPT-6 Astra", "lean"),
    ("2026-09-06", "OpenAI Codex, AxiomMath", "lean"),
    ("2026-09-10", "Epoch AI, GPT-6 Astra", "-"),
    ("2026-09-10", "Epoch AI, GPT-6 Astra", "lean"),
    ("2026-10-06", "OpenAI", "review"),
    ("2026-10-05", "Unreleased research version of Claude", "lean"),
    ("2026-10-26", "OpenAI", "lean"),
    ("2026-10-26", "Internal models", "-"),
    ("2026-10-26", "Internal models", "review"),
    ("2026-11-06", "Non-public Anthropic model", "lean+review"),
    ("2026-11-20", "Anthropic, Claude and OpenAI models", "lean"),
    ("2026-11-20", "Anthropic, Claude", "lean+review"),
    ("2026-11-23", "Anthropic, Claude / OpenAI models", "lean"),
    ("2026-11-23", "ChatGPT, OpenAI", "-"),
    ("2026-11-24", "OpenAI", "-"),
    ("2026-11-24", "OpenAI", "lean"),
    ("2026-11-24", "Gemini 4 Carbon", "lean"),
    ("2026-11-24", "OpenAI", "-"),
    ("2026-11-24", "OpenAI", "-"),
    ("2026-11-25", "Cogentic, Google", "-"),
    ("2026-11-25", "Gemini 4 Carbon", "lean"),
    ("2026-12-01", "Unreleased Claude model", "-"),
    ("2026-12-02", "Anthropic, internal Claude research model", "-"),
    ("2026-12-03", "Internal Gemini 4 model, Google", "-"),
    ("2026-12-03", "Internal Gemini 4 model, Google", "-"),
    ("2026-12-04", "Unreleased internal model", "lean+review"),
    ("2026-12-05", "Unknown", "lean+review"),
    ("2026-12-12", "Unreleased internal model", "-"),
    ("2026-12-12", "Unreleased internal model", "lean+review"),
    ("2026-12-12", "Unreleased internal model", "lean+review"),
    ("2026-12-12", "Unreleased internal model", "lean+review"),
    ("2026-12-12", "Unreleased internal model", "lean+review"),
    ("2026-12-12", "Unreleased internal model", "lean+review"),
    ("2026-12-12", "Unreleased internal model", "lean+review"),
    ("2026-12-12", "Unreleased internal model", "lean+review"),
    ("2026-12-12", "Anthropic, Claude", "lean+review"),
    ("2026-12-12", "Anthropic, Claude", "lean+review"),
    ("2026-12-14", "GPT-6.3 Astra", "-"),
    ("2026-12-14", "Unreleased internal model", "lean+review"),
    ("2026-12-15", "GPT-6.3 Astra", "lean"),
    ("2026-12-18", "Cogentic", "lean"),
]

from collections import Counter
from datetime import date


def labs(llm):
    s = llm.lower()
    found = set()
    if any(k in s for k in ("gpt", "codex", "chatgpt", "openai")):
        found.add("OpenAI")
    if any(k in s for k in ("claude", "anthropic")):
        found.add("Anthropic")
    if any(k in s for k in ("gemini", "google", "cogentic")):
        found.add("Google")
    return found or {"unnamed"}


days = [date.fromisoformat(d) for d, _, _ in ROWS]
print(f"entries {len(ROWS)}   first {days[0]}   last {days[-1]}   span {(days[-1] - days[0]).days} days")
print()

print("entries per month")
for month in range(7, 13):
    print(f"  2026-{month:02d}  {sum(1 for d in days if d.month == month):2d}")
print()


def window(lo, hi):
    sel = [d for d in days if lo <= d <= hi]
    span = (hi - lo).days + 1
    return len(sel), span, len(sel) / span * 7


print("pace, entries per week")
for lo, hi in [
    (date(2026, 7, 16), date(2026, 8, 31)),
    (date(2026, 9, 1), date(2026, 12, 18)),
    (date(2026, 11, 19), date(2026, 12, 18)),
    (date(2026, 12, 1), date(2026, 12, 18)),
]:
    n, span, wk = window(lo, hi)
    print(f"  {lo} to {hi}  {n:2d} in {span:3d} days  {wk:.1f}")
print()

labcount, multi = Counter(), 0
for _, llm, _ in ROWS:
    found = labs(llm)
    for name in found:
        labcount[name] += 1
    multi += len(found) > 1

print("lab named in the LLM column")
for name, n in labcount.most_common():
    print(f"  {name:10s} {n:2d}  {100 * n / len(ROWS):5.1f}%")
print(f"  rows naming two labs: {multi}")
print()

lean = sum(1 for _, _, f in ROWS if "lean" in f)
review = sum(1 for _, _, f in ROWS if "review" in f)
none = sum(1 for _, _, f in ROWS if f == "-")
lean_only = sum(1 for _, _, f in ROWS if f == "lean")
review_only = sum(1 for _, _, f in ROWS if f == "review")
print("what the review cells name")
print(f"  Lean formalization      {lean:2d}  {100 * lean / len(ROWS):5.1f}%   (no human review named: {lean_only})")
print(f"  human reviewer          {review:2d}  {100 * review / len(ROWS):5.1f}%   (no Lean named: {review_only})")
print(f"  neither recorded        {none:2d}  {100 * none / len(ROWS):5.1f}%")
print()

perday = Counter(days)
busiest, n = perday.most_common(1)[0]
print(f"busiest day: {busiest} with {n} entries")
print(f"days with three or more entries: {sum(1 for v in perday.values() if v >= 3)}")
```
{% endraw %}

Its output:

```
entries 59   first 2026-07-16   last 2026-12-18   span 155 days

entries per month
  2026-07   4
  2026-08  11
  2026-09   7
  2026-10   5
  2026-11  12
  2026-12  20

pace, entries per week
  2026-07-16 to 2026-08-31  15 in  47 days  2.2
  2026-09-01 to 2026-12-18  44 in 109 days  2.8
  2026-11-19 to 2026-12-18  31 in  30 days  7.2
  2026-12-01 to 2026-12-18  20 in  18 days  7.8

lab named in the LLM column
  OpenAI     26   44.1%
  Anthropic  16   27.1%
  unnamed    13   22.0%
  Google      6   10.2%
  rows naming two labs: 2

what the review cells name
  Lean formalization      36   61.0%   (no human review named: 18)
  human reviewer          24   40.7%   (no Lean named: 6)
  neither recorded        17   28.8%

busiest day: 2026-12-12 with 10 entries
days with three or more entries: 4
```

The output gives three separate readings. The pace first: 2.2 entries a week from 16 July to 31 August, 2.8 a week from 1 September to 18 December, and 7.2 in the last 30 days. December alone, 20 rows in 18 days, works out at 7.8 a week. Then concentration: 31 of the 59 entries are dated on or after 19 November, four days carry three or more entries, and the busiest of them, 12 December, carries ten. Then the labs: 26 rows name OpenAI, 16 Anthropic, 13 none at all.

The repository behind the October dump tells the same story from the other side. Its catalogue counted 722 manuscripts at the initial commit on 6 October, 730 on 25 November, 736 on 5 December, 748 on 12 December and 752 covering 380 result families today. Its README also states that the repository has "~42% top-line results formalized".

## Three kinds of verified

One column is labelled peer review, and it holds three different things. Coverage that treats them as synonyms misreads the year.

| What the review cells name | Rows | Share |
|---|---|---|
| A Lean formalization | 36 | 61.0% |
| An independent human reviewer or exposition | 24 | 40.7% |
| Neither | 17 | 28.8% |

Those categories overlap. Of the 59 rows, 18 name a Lean formalization and no human reviewer, 6 name a human reviewer and no Lean file, and 17 name nothing in either column.

The three are not the same claim. A Lean formalization is a proof term that typechecks against a statement written in the same file: it certifies that the derivation follows from the axioms the file imports. It says nothing on its own about whether the statement is the famous conjecture, whether the definitions match the standard ones, or whether any human can read the argument.

The Riemann proof is the case study because the community published the whole checklist. On 21 November the Lean FRO and the Mathlib Initiative issued a joint statement: "We have full confidence that Alpöge's proof of the Riemann Hypothesis is correct", and "We hereby certify that both the statement and the proof of the Riemann Hypothesis are correct." They then listed the four gates they had used, all satisfied:

- The statement is Mathlib's own `RiemannHypothesis`, vetted by Lean and number theory experts.
- The library compiles, with dozens of people reporting the same raw proof export.
- The theorem proved matches that statement, compared by two independent tools, `comparator` and `con-leche --compare`.
- The proof is valid, with an inert export checked by Lean's kernel, con-leche, con-ron and third-party checkers written in different languages. con-leche and con-ron ship with a formal proof, relative to set theory, that they cannot accept a false proof.

Kevin Buzzard of Imperial College London had phrased the first gate as a question in a blog post: "The first question which one has to ask when judging a PDF which comes with some Lean code is: 'what is the statement of the theorem in the Lean code, and does this correspond to the actual theorem statement'". Andrew Sutherland at MIT ran the independent compile: "The Lean proof has been compiled and independently rechecked by the Lean kernel with only the three standard axioms. Honestly the chance that anything is fishy here is approximately zero."

Michael Rubinstein's status page records the arithmetic of that check: 175,187 modules compile, five theorems depend only on Lean's three standard axioms, a replay through Lean's kernel accepted all of them, and the independent kernel nanoda checked 1,484,729 declarations with no type error. On 25 November Luke Sernau, with colleagues at Anthropic and Claude, posted a rewritten proof: 76,000 lines in a compact edition and 300,000 in a readable one. Rubinstein's 26 November run reports 794 modules compiling, the same five theorems on the same three axioms, and six kernels accepting the result, with the comparator printing "Your solution is okay!" after five hours.

The gate not yet passed is the human one. As of December, no complete human-readable account has been published in an academic journal, and the Wikipedia article's lead says none of the proofs have appeared in a peer-reviewed journal. What exists instead is exposition: Rubinstein's 265-page guide to the original proof specialised to the zeta function, and a 61-page outline of the shorter proof in fifteen steps, written with Claude, Codex and Gemini and revised on 11 December.

## What the ledger does not measure

None of this makes the table a quality score. It is a volunteer ledger, explicitly a dynamic list: it contains what contributors noticed and entered. The 59 rows cover results that got attention, which is not the same set as the results that hold.

Rows are not interchangeable either. The Navier–Stokes entry, dated 20 November, links a 79-page working paper and a Lean 4 formalization whose README counts about 2,270 files and 600,000 lines. It is a partial claim, for the equations without external force. Priority is disputed: the record notes that Tristan Buckmaster said an earlier advance of his and Alpöge's on the Euler equations had been leaked before OpenAI's 8 September announcement. The Yang–Mills row records that the existence portion was verified by an independent team led by David Gross while the mass gap problem remains unproven. The exponential time hypothesis row says the two companies proposed disproofs and that a team including the authors of the hypothesis plans to review the results.

The OpenAI repository is candid about its own tier. On 7 October, the day after the 722 manuscripts appeared, three were withdrawn because of a sign error that invalidated one argument and the construction two dependent papers used; 14 others were revised. An OpenAI spokesperson told Retraction Watch that roughly 50% of the results had been released unconfirmed. Alex Townsend of Cornell said OpenAI should have announced the Lean-verified manuscripts first. The README calls the collection "raw research data, rather than polished academic papers".

Mathematicians objected in print as well. On 11 September a declaration titled "A Severe Misalignment of AI in Mathematics", posted by Terence Tao and signed by Fields medallists, argued that treating unsolved problems as benchmarks for AI companies is "detrimental to the science of mathematics". *Science*'s award coverage acknowledged the same anxiety.

## How to read the next claim

A reader can take a five-question checklist from the Riemann case. Each question is cheap, and each has a published answer to compare against.

| Question | Where to look | What the Riemann proof showed |
|---|---|---|
| Is the statement the standard one? | Mathlib name and comparator output | `RiemannHypothesis`, vetted; matched by comparator and con-leche |
| Does the file compile? | Lean build log, re-run on a second machine | 175,187 modules compile; 794 after the rewrite |
| Which axioms does it rest on? | `#print axioms` | three standard axioms, no others |
| Do independent kernels accept it? | nanoda, lean4lean, con-leche, con-ron | six kernels; 1,484,729 declarations checked |
| Has a human written it down? | preprint or journal, plus exposition | not yet in a journal; two guides exist |

A sixth question applies to any bulk release: what share is formalized? For the OpenAI repository the answer is about 42%, and the README says not all results have an accompanying Lean formalization.

The tooling behind gates two to four is open source. Lean 4, Mathlib, comparator, con-leche, con-ron, nanoda and lean4lean are public projects, and the repository ships a Lean library, a formalization catalogue and Comparator instructions. A comparator run is not free, but it is measured in hours rather than months.

## What the year made available

On 20 November the Riemann proof was posted. On 21 November the Lean FRO and the Mathlib Initiative certified it after satisfying all four gates. On 25 November a rewritten proof was posted, more than 200 times shorter in its compact edition. On 26 November independent checks of the rewrite passed. Announcement, machine check, shorter proof, second check: six days, and the whole chain is public enough to repeat.

That sequence is the part worth taking to a department, a study group or an MSc project. The checking layer is now cheap and reproducible, and the expensive part has moved to exposition and to statement alignment. The work available to a reader without a cluster is concrete: a formalization that matches a Mathlib statement, a clean lemma library, an explanation of a 76,000-line development, a comparator run, a numerical sanity check, or the script above for auditing the ledger itself. None of it requires a model, and all of it sits inside the same public record the award describes.

The repository's README says the 752 manuscripts are best understood as raw research data rather than polished academic papers, and defers to the mathematical community on credit and precedence. The community's answer to that is the Lean FRO statement and the 175,187-module compile: whatever the credit dispute, anyone can run the check.

## Key takeaways

| # | Takeaway |
|---|---|
| 1 | *Science* named AI's transformation of mathematics its 2026 Breakthrough of the Year on 17 December, with two of nine runner-ups from Chinese teams |
| 2 | The ledger behind the claim: 59 entries from 16 July to 18 December 2026, running 4, 11, 7, 5, 12, 20 by month |
| 3 | The pace rose from 2.2 entries a week to 31 August to 7.2 a week in the last 30 days; 31 of 59 entries are dated on or after 19 November |
| 4 | 36 rows (61.0%) name a Lean formalization, 24 (40.7%) a human reviewer, 17 (28.8%) neither; 26 name OpenAI, 16 Anthropic, 6 Google, 13 no lab |
| 5 | The Riemann proof passed four community gates in one day: 175,187 modules compile, five theorems rest on three standard axioms, six kernels accept |

## References

- Tom Howarth, *Math's metamorphosis: 2026 Breakthrough of the Year*, Science 394 (6830), 17 December 2026 — [science.org](https://www.science.org/content/article/breakthrough-2026)
- *AI's math revolution named Science's 2026 Breakthrough of the Year, with Chinese advances among runners-up*, Xinhua, 18 December 2026 — [english.news.cn](https://english.news.cn/20261218/397b4de9370641eca25a9c02a5286116/c.html)
- *Science names AI's revolution in math 2026 Breakthrough of the Year*, Xinhua, 18 December 2026 — [english.news.cn](https://english.news.cn/20261218/fdc6af9fcacf4010a7fdff5ebd8ec900/c.html)
- *AI's transformation of mathematics named scientific Breakthrough of the Year by Science*, India Today, 18 December 2026 — [indiatoday.in](https://www.indiatoday.in/science/story/ais-transformation-of-mathematics-named-scientific-breakthrough-of-the-year-by-science-3063897-2026-12-18)
- Byeongku Lee, *Science names AI-led mathematics revolution 2026 Breakthrough of the Year*, DongA Science, 18 December 2026 — [dongascience.com](https://www.dongascience.com/en/news/81478)
- *List of mathematical discoveries made with artificial intelligence*, Wikipedia (section "After mid-2026", read 19 December 2026) — [en.wikipedia.org](https://en.wikipedia.org/wiki/List_of_mathematical_discoveries_made_with_artificial_intelligence)
- *Alpöge's proof of the Riemann hypothesis*, Wikipedia — [en.wikipedia.org](https://en.wikipedia.org/wiki/Alp%C3%B6ge%27s_proof_of_the_Riemann_hypothesis)
- *OpenAI bulk release of mathematical papers*, Wikipedia — [en.wikipedia.org](https://en.wikipedia.org/wiki/OpenAI_bulk_release_of_mathematical_papers)
- Lean FRO and Mathlib Initiative, *Lean verification of the Riemann Hypothesis*, 21 November 2026 — [leanprover-community.github.io](https://leanprover-community.github.io/blog/posts/riemann-hypothesis/)
- Michael Rubinstein, *Alpöge/Claude proof of the Generalized Riemann Hypothesis* (status page, checks of 21 and 26 November) — [math.uwaterloo.ca](https://www.math.uwaterloo.ca/~mrubinst/alpoge_claude_grh/)
- Clara Moskowitz, *The AI Riemann hypothesis proof is true, independent mathematicians confirm*, Scientific American, 21 November 2026 — [scientificamerican.com](https://www.scientificamerican.com/article/the-ai-riemann-hypothesis-proof-is-almost-certainly-true-independent-mathematicians-attest/)
- *OpenAI withdraws three preprints a day after releasing 722 manuscripts on unsolved math problems*, Retraction Watch, 8 October 2026 — [retractionwatch.com](https://retractionwatch.com/2026/10/08/openai-withdraws-preprints-722-manuscripts-unsolved-math-problems/)
- Anthropic, *Formalizing Fermat's Last Theorem*, September 2026 — [anthropic.com](https://www.anthropic.com/research/formalizing-fermats-last-theorem)
- OpenAI, *openai/math* repository README (752 manuscripts, 380 families, ~42% formalized; read 19 December 2026) — [github.com](https://github.com/openai/math)
- Terence Tao, *A Severe Misalignment of AI in Mathematics*, 11 September 2026 — [terrytao.wordpress.com](https://terrytao.wordpress.com/2026/09/11/a-severe-misalignment-of-ai-in-mathematics/)

## Related posts

- [Nine Fourths in the Footnotes: Reading the Matrix Multiplication Proof](/posts/nine-fourths-matrix-exponent/) — one manuscript from the same October release, read in full
- [The Best Checkpoint Is Not the Highest Score](/posts/best-checkpoint-not-highest-score/) — the same question of what a number certifies, applied to model selection
- [Twenty Questions Belonged to Someone Else: auditing a grounded assistant's three outcomes](/posts/twenty-questions-someone-else/) — counting what a claim's own record does and does not say
- [The Decay Already Did the Averaging: auditing weight averaging before you trust it](/posts/decay-already-did-the-averaging/) — a runnable audit of a modelling habit
- [The Channel, the Pipe and the Dataset: Reading MEST's First AI Cohort](/posts/mest-first-ai-cohort-three-layers/) — this week's other story, read by what each claim rests on
