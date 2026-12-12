---
name: manuscript-evidence-revision
description: "Revise a paper against real results; no invented numbers."
version: 1.0.0
author: Hermes Agent (vendors Scodive/Paper-Agent-Skills runtime, MIT)
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [academic-writing, revision, evidence, manuscript, reproducibility, latex]
    related_skills: [scholarly-writing-refiner, rebuttal-writing, research-presentation-slides, research-paper-writing]
---

# Manuscript Revision Against Evidence

## Overview

Revise a manuscript so that every claim is traceable to a supplied experiment record or source
excerpt — and so that planned, failed, or unrun work is *never* reported as a result. Two layers:

1. **Discipline** (always applies): claim status classification, evidence matching by method/dataset/
   split/metric/unit — not by number alone, and refusal to fill gaps with plausible text.
2. **Mechanical checking** (bundled tool): `scripts/paper_agent.py` snapshots inputs, chunks the full
   text, hands you a task file, then validates your edits, rejects invented numbers and unresolved
   citations, and writes a diff + check report.

The tool never calls a model and never fetches citations. **You** do the reading and writing; the
tool keeps you honest.

## When to Use

- Revising a draft (`.md`/`.txt`/`.tex`/text-layer `.pdf`) against `results.csv`, a JSON experiment
  log, and a `.bib`
- A reviewer or co-author claims a number/claim is unsupported and you must audit the whole paper
- Preparing an evidence appendix: which claims are supported, contradicted, or missing evidence
- Planning a paper from an idea while results do not exist yet (everything stays `[NEEDS_EVIDENCE]`)

Don't use for:
- Language polish alone → `scholarly-writing-refiner`
- Answering reviewers → `rebuttal-writing`
- Inventing or beautifying results — if the record says `planned`, the paper says planned

## Setup (once per machine)

```bash
SKILL_DIR="$HOME/.hermes/skills/academic/manuscript-evidence-revision"
python3 -m venv .paper-agent-venv                     # per project, next to the paper
.paper-agent-venv/bin/pip install -r "$SKILL_DIR/scripts/requirements.txt"   # PyYAML + PyMuPDF
.paper-agent-venv/bin/python "$SKILL_DIR/scripts/paper_agent.py" --help
```

PyMuPDF is only needed for PDF input; Markdown/TeX work with PyYAML alone.

## Workflow

### 1. Package the materials

```bash
SKILL_DIR="$HOME/.hermes/skills/academic/manuscript-evidence-revision"
.paper-agent-venv/bin/python "$SKILL_DIR/scripts/paper_agent.py" prepare \
  --paper paper.tex --experiments results.csv --references refs.bib \
  --out runs/review-01
```

Experiments: CSV (one metric per row) or `{"experiments":[…]}`. Every record needs `id` and
`status` ∈ completed | planned | not_run | running | failed; completed records need numeric `value`
and `metric`, and should carry `method`, `dataset`, `split`, `unit`, `seed`, `source`.

`prepare` writes: byte snapshots + SHA-256, `manuscript.txt` (full text, line-numbered index, PDF
page map), all chunks, the loaded skill files, baseline findings, `agent_task.md`, and
`response.schema.json`. Nothing is truncated by character count.

### 2. Read, judge, respond

Read `agent_task.md`, then **the whole manuscript including appendices and every chunk** — declare
every chunk ID you reviewed. Coverage is your statement; it is not proof you read it.

Write `response.json` in the run directory against the generated schema. Three things go in it:

**Suggestions** — severity, issue, recommendation, and evidence IDs. Anchor to manuscript lines.

**Claim reviews** — quote the actual original text and assign one status:

| Status | Meaning | Requires |
|---|---|---|
| `supported` | evidence matches the claim | a *completed* record or a source excerpt whose meaning you verified |
| `contradicted` | evidence says something else | the conflicting record/excerpt |
| `needs_evidence` | plausible but nothing supplied supports it | — (stays flagged) |
| `not_run` | text reports work that has not been done | a record with status planned/not_run/failed |
| `citation_identity_only` | the key resolves, the excerpt does not establish the claim | — |

**Edits** — inclusive whole-line replacements with exact original text, non-overlapping, typed
`editorial` | `evidence_correction` | `remove_unsupported` | `citation_fix`.

### 3. Apply and check

```bash
P=".paper-agent-venv/bin/python $SKILL_DIR/scripts/paper_agent.py"
$P apply --run runs/review-01 --response runs/review-01/response.json
$P check --run runs/review-01            # re-validate, replay edits, recompute findings
$P check --run runs/review-01 --fail-on-findings   # CI gate: exit 1 on findings
```

Exit codes: `0` = checks *executed*; `1` = findings/unsupported claims remain (with
`--fail-on-findings`); `2` = invalid materials, response, or snapshot drift.

Outputs in `runs/review-01/results/`: `revised.md`/`revised.tex`, `suggestions.md|json`,
`claim_evidence.json`, `changes.diff`, `checks.md|json`, validated `response.json`, `manifest.json`.
Originals are never overwritten; a second pass needs a new `--out` (or `apply --out …/revision-02`).

`outline --idea "…" --out runs/outline-01` and `draft --outline outline.json --out runs/draft-01`
export tasks for pre-results writing; results stay `null` or `[NEEDS_EVIDENCE]`.

## What `apply` Rejects

- unknown evidence IDs; stale original text; overlapping edits
- a claimed chunk not reviewed, or a missing chunk
- a newly introduced number that matches no completed record or cited excerpt (fraction↔percent
  conversion is checked by record unit)
- a new citation key absent from the bibliography
- a planned/failed record used as numerical evidence

## Gotchas

1. **A matching number is not support.** Check method, dataset, split, metric, and unit. 93% on a
   *validation* split does not support a sentence about the *test* split.
2. **Bibliographic identity is not citation support.** A resolvable key proves the paper exists, not
   that it says what you claim. Read the excerpt, or mark `citation_identity_only`.
3. **`check` passing is not scientific validity.** It catches numbers, keys, and line drift. It
   cannot judge causality, novelty, or whether the experiment was run as described.
4. **Statuses are user-reported.** `status: completed` is an assertion by whoever wrote the CSV; the
   tool does not execute or verify experiments. Say so in the report.
5. **PDF input is text-only.** Output is revised extracted text — tables, equations, and figures are
   not preserved. Inspect the original pages.
6. **Multi-file TeX must be flattened first** (`latexpand`, or manual `\input` expansion), and
   scanned PDFs need OCR before `prepare`.
7. **Do not hand-write the schema.** Generate it with `prepare`, then conform; the schema is
   authoritative and edits are line-indexed against `manuscript.txt`.
8. **Do not re-run into the same `--out`.** It refuses rather than silently overwriting — that is
   the intended safety, make a `review-02`.
9. **Mechanical checks are lexical.** Repeated values and stronger wording can slip through; read
   `claim_evidence.json` and `changes.diff` yourself before reporting success.
10. **Your own prose is not evidence, and a real number does not make a claim true.** A sentence can
    quote a genuine figure and still contradict the study's own analysis — importance rankings taken
    from a model the authors later rejected, or a "X dominates" claim that the ablation table
    reverses because the rival family scores higher on its own. Before rewriting any narrative
    sentence, open the artifact that *decides* the claim (ablation arms, per-group results, a
    clustering-aware recomputation) and re-derive it. The contradiction hides in the simplification
    written for a lay reader, not in the number.
11. **Power decides whether a null is `null` or `inconclusive`.** Check MDE and power before
    accepting a "no effect" label: the same test at ~15% power supports "we cannot tell", not "there
    is nothing there". Label claims of the same design and the same power consistently — a table that
    calls one `NULL` and its twin `INCONCLUSIVE` is a defect, not nuance.

## Verification Checklist

- [ ] `checks.md` read end-to-end, not just the exit code
- [ ] Every remaining `needs_evidence` / `not_run` / `citation_identity_only` item surfaced to the author
- [ ] `changes.diff` inspected: no math, macro, or `\cite{}` damage; no claim silently strengthened
- [ ] `revised.tex`/`revised.md` compiled or rendered once (if the paper is TeX, `latexmk` it)
- [ ] Limitations the review removed were restored or justified
- [ ] Report states what the tool did *not* verify (experiments, citation content, novelty)

## Provenance

Bundled runtime vendored from Scodive/Paper-Agent-Skills at commit
`b156955896f95fcb5c2ecfb0edbd277306b8a02b` (MIT). See `PROVENANCE.md`. Upstream docs:
`docs/advanced-usage.md` in that repo. The full revision contract is in
`references/revision-contract.md`.
