---
name: academic-literature-review
description: "Run a traceable review: search log, screening, matrix."
version: 1.0.0
author: Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [literature-review, research, openalex, citations, screening, synthesis]
    related_skills: [arxiv, grounded-citations, research-paper-writing, scholarly-writing-refiner, manuscript-evidence-revision]
---

# Academic Literature Review

## Overview

A review is a reproducible argument, not a pile of summaries. Three artifacts make it one:
a **search log** (query, database, date, counts), a **screening table** (why each record was
excluded), and an **extraction matrix** (one row per included study, one column per construct).
Synthesis happens across columns, never paper by paper.

`scripts/openalex_search.py` does the search step without an API key: it writes the matrix CSV,
a BibTeX file, and appends to a search log.

## When to Use

- Starting a paper and needing to know what already exists (and what does not)
- Systematic/scoping review with countable inclusion decisions
- Establishing a gap statement you can defend to a reviewer
- Building a bibliography that resolves and that you have actually read

Don't use for:
- Searching one paper's metadata → `arxiv`
- Verifying that a specific claim is supported by its source → `grounded-citations`
- Writing the paper body → `research-paper-writing` / `scholarly-writing-refiner`

## Workflow

### 0. Protocol first (half a page, written before searching)

State: question (PICO or "for X, what is known about Y, in Z setting"), databases, date window,
languages, inclusion criteria, exclusion criteria, and what counts as evidence. Fixing this after
seeing results is how reviews become cherry-picking.

### 1. Search

```bash
S="$HOME/.hermes/skills/academic/academic-literature-review/scripts/openalex_search.py"
python3 "$S" --query "sacred groves cultural ecosystem services" --from-year 2000 --limit 100 \
    --out lit/openalex.csv --bib lit/openalex.bib --log lit/search-log.jsonl \
    --mailto you@example.org
```

Run **several** queries: the concept in the field's own vocabulary, synonyms, and the local-language
term if any (e.g. *kaya*, *kaavu*). Add arXiv (`arxiv` skill) for preprints, Semantic Scholar for
citation chasing, PubMed for health, Geobib/Scopus on your machine if licensed. Snowball: forward and
backward citation chase on the 3–5 seed papers.

Every query goes in the log with date and count — that is what makes "we searched X on date Y and
found N" writable.

### 2. Deduplicate

Merge on DOI (`doi` column) first, then on normalised title (lowercase, strip punctuation) + year.
Keep the record with the most complete metadata; record which IDs merged.

### 3. Screen

| Stage | Decision | Record |
|---|---|---|
| Title/abstract | include / maybe / exclude | one-line reason for every exclude |
| Full text | include / exclude | exclusion reason tied to a protocol criterion |

Counts must reconcile: `screened = included + excluded + unavailable`. If they do not, fix the table
before writing the methods paragraph — reviewers check this arithmetic.

### 4. Extract into the matrix

| Column | Content |
|---|---|
| `id`, `citation`, `doi` | stable identifiers |
| `country`, `setting`, `scale` | where and at what grain |
| `design`, `n` | method and sample size |
| `data`, `period` | inputs and years |
| `constructs` | the variables you actually compare across studies |
| `findings` | one to three quantitative results with units |
| `limitations` | as stated by the authors, plus what you notice |
| `relevance` | high / medium / background, with a phrase on why |

Fill rows only from the **full text**. Abstract-only extraction is a known error source: splits,
sample sizes, and caveats are routinely absent from abstracts.

### 5. Synthesise

- Group by `constructs` and `design`, then order chronologically inside each group.
- Write one paragraph per theme: what is agreed, what conflicts, what is untested. A theme with one
  study is not a theme; say so.
- Report counts ("9 of 14 studies in East Africa report…"), not vibes.
- End with the gap in falsifiable terms: not "little is known" but "no study reports X for Y at Z
  grain, which is what this paper measures".

### 6. Verify before citing

Resolve every DOI; read the sentence you rely on in the source. Bibliographic identity is not
citation support — see `references` in `manuscript-evidence-revision`. Mark preprints as preprints,
and mark retracted work if a retraction notice appears.

## Gotchas

1. **"No studies found" ≠ "no studies exist."** Try synonyms, other spellings, other databases, and
   the field's older terminology before claiming a gap.
2. **Citation counts are not quality.** High-cited work can be old, contested, or off-topic; low-cited
   work can be the only study on your exact question.
3. **Predatory venues.** Check the journal is indexed where you expect; a DOI is not a credibility
   signal. Record the venue in the matrix so the pattern is visible.
4. **OpenAlex metadata is imperfect.** Author strings, venue names, and years have errors; fix the
   fields you quote in the paper. `type` is coarse — verify "article" vs "preprint".
5. **Scope creep.** A review that keeps growing never ships; the protocol's date window is the
   boundary, and anything after it is future work.
6. **Synthesis by paper.** "Smith did X. Jones did Y." is an annotated bibliography. If a paragraph
   names one study per sentence, rewrite across studies.
7. **Silent language bias.** Non-English literature is systematically missed; either search it or
   state the restriction.

## Verification Checklist

- [ ] Protocol written before the first search, unchanged or with changes logged
- [ ] `search-log.jsonl` has every query, date, and count
- [ ] Screen counts reconcile (`screened = included + excluded + unavailable`)
- [ ] Every included row filled from full text, not abstract
- [ ] Every DOI resolves; every reused claim read in the source
- [ ] Synthesis paragraphs compare across studies; gap statement is falsifiable
- [ ] BibTeX keys unique and matching in-text keys
- [ ] Preprint/retraction status noted where relevant
