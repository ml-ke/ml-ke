---
name: rebuttal-writing
description: "Answer reviewers point by point, with evidence links."
version: 1.0.0
author: Hermes Agent (adapted from Scodive/Paper-Agent-Skills, MIT)
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [academic-writing, peer-review, rebuttal, response-letter, revision]
    related_skills: [manuscript-evidence-revision, scholarly-writing-refiner, research-presentation-slides]
---

# Evidence-Based Rebuttal

## Overview

Turn a set of reviews into a point-by-point response where every factual reply is anchored to a
manuscript line and to evidence that actually exists. The failure mode to avoid is not rudeness —
it is claiming an experiment was run, or a change was made, when neither is true yet.

## When to Use

- Conference rebuttal window, journal "response to reviewers", or a revise-and-resubmit letter
- Co-authors disagree about which reviewer points are valid
- You need a tracked action list (what will be fixed vs what will not)

Don't use for:
- Actually editing the manuscript → `manuscript-evidence-revision` (it validates the edits)
- Polishing the English of an already-drafted reply → `scholarly-writing-refiner`

## Quick Start

Inputs: the manuscript (or revision), the reviews (verbatim, split by reviewer), and the evidence
(experiment records, new results, or an explicit statement that none exist).

Optional mechanical export, if the revision skill's runtime is installed:

```bash
P="$HOME/.hermes/skills/academic/manuscript-evidence-revision/scripts/paper_agent.py"
python3 "$P" rebuttal --paper paper.md --reviews reviews.txt --out runs/rebuttal-01
```

It copies the inputs and writes an `agent_task.md`; you still write `rebuttal.md` and `actions.json`
yourself. Without the tool, read the files directly — the workflow below is unchanged.

## Workflow

1. **Split reviews into atomic points.** One ID per point (`R1.1`, `R1.2`, `R2.1`), quoting the
   reviewer's own words verbatim. Never merge two complaints into one reply; never answer a point
   the reviewer did not make.
2. **Classify each point** before writing:

   | Class | Test | Reply shape |
   |---|---|---|
   | Misunderstanding | the paper already says this / the reviewer misread | quote the manuscript line, then state what will be clarified |
   | Valid flaw | they are right | acknowledge, state the fix, cite the revised location |
   | Missing evidence | the claim exists but support does not | either supply new results or soften/withdraw the claim |
   | Experiment request | needs work not yet done | say what was run and where, or commit + state the limitation honestly |
   | Presentation | clarity/structure | fix and say where |
   | Out of scope | cannot be done in this paper | explain why, offer a concrete pointer or future-work statement |

3. **Anchor every factual sentence.** Numbers get an experiment record ID; literature claims get a
   citation and (ideally) a quoted excerpt. If neither exists, the sentence does not go in.
4. **Track actions** in `actions.json` with state `proposed` → `not_run` → `completed` → `verified`.
   An action is `verified` only when the revised manuscript line exists and you read it.
5. **Draft the reply**, then trim: reviewers read it fast. One paragraph per point, first sentence
   = the answer ("We agree and have…", "We respectfully disagree because…").
6. **Cross-check the diff.** Every "we have revised Section 3.2" claim must appear in
   `changes.diff`/`git diff`. Delete any that does not.

## Reply Template

```
We thank the reviewers for their careful reading. Below, R1/R2 refer to Reviewer 1/2; line numbers
refer to the revised manuscript (changes marked in blue).

**R1.1** *<verbatim reviewer point>*
Response: <direct answer, 1–3 sentences>.
Change: <Section/line>, <what changed>. (<action ID>)

**R1.2** …
```

`actions.json`:

```json
{"actions": [
  {"id": "A1", "point": "R1.1", "type": "clarification",
   "state": "completed", "location": "manuscript.tex:214", "note": "added baseline definition"},
  {"id": "A2", "point": "R2.3", "type": "experiment",
   "state": "not_run", "location": null, "note": "robustness ablation; reported as limitation"}
]}
```

## Tone Rules

- First sentence = the position. Hedging comes after, never instead.
- Concede small things quickly; it buys credibility for the one point you contest.
- Contest method, not motive: "the comparison uses a different split, so the numbers are not
  comparable" — never "the reviewer misunderstood".
- No flattery, no apology loops, no "we are sorry for the confusion" more than once in the letter.
- Never disparage a cited baseline or another author's work.
- Do not promise score changes, acceptance, or that the response "should resolve" the concern.

## Gotchas

1. **Reporting planned work as done.** The most damaging rebuttal error. If the ablation was not run,
   write "we have not run X; we now state this as a limitation in Section 5".
2. **Reviewer line numbers drift.** Cite section names plus line numbers *of the revised file*, and
   re-check after the last edit.
3. **Answering the summary, not the points.** Reviewers often repeat a concern; address it once at
   the first occurrence, then cross-reference ("see R1.1").
4. **Length/format rules are venue- and year-specific.** Check the current call for the response
   window, character limit, and whether a PDF is required; never assume yesterday's rules.
5. **Unverified citations in the reply.** A reviewer can check a citation faster than you can fix
   it; read the source before citing it.
6. **Silent scope creep.** Promising an experiment you cannot finish in the window is worse than
   conceding the limitation.
7. **Two versions of the paper.** If new results are added mid-rebuttal, run the revision skill's
   `check` so the response letter and the manuscript do not diverge.

## Verification Checklist

- [ ] Every reviewer point has an ID, a verbatim quote, and a reply
- [ ] Every "we have revised/added/run" maps to a real diff line or a completed record
- [ ] Unrun work is labelled unrun, in both `rebuttal.md` and `actions.json`
- [ ] `actions.json` states match the manuscript as it stands now
- [ ] Response within the venue's length/format limit, checked from the current CFP
- [ ] Citation keys in the reply resolve in the bibliography
