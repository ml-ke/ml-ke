---
name: research-presentation-slides
description: "Turn a paper into a sourced talk storyboard and notes."
version: 1.0.0
author: Hermes Agent (adapted from Scodive/Paper-Agent-Skills, MIT)
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [presentation, slides, academic, conference, storyboard, speaker-notes]
    related_skills: [manuscript-evidence-revision, scholarly-writing-refiner, powerpoint, research-paper-writing]
---

# Research Presentation Storyboard

## Overview

Convert a paper into a slide-by-slide storyboard plus speaker notes, where every scientific claim
and every figure carries a source locator (page/line in the paper). The output is a **storyboard
document**, not a deck — build the deck (pptx/LaTeX beamer) after the narrative is settled.

## When to Use

- Conference talk, lab meeting, thesis defence, or grant pitch from an existing paper
- "Make slides from this paper" / "cut the 20-minute version to 10"
- Checking that a talk's claims are all actually in the paper

Don't use for: designing the visual theme (see `powerpoint`), or writing the paper itself.

## Workflow

### 1. Establish the constraints

Audience (specialists vs adjacent field), slot length, live vs recorded, and whether questions come
during or after. Record the assumption if the user does not give it.

Timing budget: **~1 slide per 60–90 s** for a technical talk. A 12-minute slot = 11–14 content
slides + title + acknowledgements, leaving 2 minutes for questions. A 20-minute slot = 16–20.

### 2. Export the manuscript (optional, mechanical)

```bash
P="$HOME/.hermes/skills/academic/manuscript-evidence-revision/scripts/paper_agent.py"
python3 "$P" slides --paper paper.pdf --out runs/slides-01
```

This copies the paper and writes `agent_task.md`. Without it, read the paper directly.

### 3. Build the arc

| # | Slide | Content | Notes |
|---|---|---|---|
| 1 | Title | title, authors, affiliations, venue | no humour slide unless the room is known |
| 2 | Problem | the real-world stake in one image or one number | why anyone outside the field should care |
| 3 | Gap | what existing work does not answer | one sentence per prior approach, no bibliography dump |
| 4 | Approach | the single idea of the paper | one diagram; the audience should leave with this |
| 5–7 | Method | only what is needed to trust the results | equations only if the audience derives them |
| 8–10 | Results | one message per slide | chart large, trend in the title, not in a caption |
| 11 | Ablations / robustness | what the result depends on | optional if time is short |
| 12 | Limitations | what the evidence cannot support | earns credibility; never skip |
| 13 | Contribution & future | what to remember, what comes next | mirrors slide 4 |
| 14 | Thanks / questions | contact, QR to paper+code | |

Fewer, denser slides lose more than a couple of extra slides cost.

### 4. Storyboard format

```
## Slide 8 — Result: proximity dominates, not spectra
Message: Cultural/access variables outrank spectral ones in every fold.
Visual: fig3_importance.png (paper p. 7, Fig. 3) — reuse as-is, crop legend only.
Bullets (speak, don't read):
  - dist_river 0.22, dist_village 0.18 vs spectral < 0.10
  - consistent across 5 folds
Source: paper.md:214-231
Notes (45 s): "The surprising part is not that access matters — it's that spectra barely do.
This is what replicates DeRoy et al. 2021, and it changes what data you need to collect."
Anticipated question: "Is this circular because villages are near rivers?" → backup slide B2.
```

### 5. Build the deck from the storyboard

Use `powerpoint` (python-pptx) or LaTeX beamer. Keep the storyboard as the source of truth and the
deck as generated output; when the talk changes, edit the storyboard first.

## Rules

- **One message per slide**, stated in the slide title ("Access, not spectra, predicts grove
  location") — not a label ("Results").
- **Reuse the paper's real figures.** Never fabricate or re-style data visuals; if a figure is
  missing, say so before the deck is built.
- **Keep units, baselines, uncertainty, and split qualifiers.** "+12%" without "on the validation
  split" is a claim the talk cannot defend.
- **Source locator for every claim and figure.** Page/line reference in the storyboard, even if it
  never appears on the slide.
- **Backup slides** for the three most likely hostile questions: sample bias, baseline fairness,
  cost/scale.
- **Accessibility**: minimum 20 pt body text, colour-blind-safe series, alt text on every image,
  contrast ≥ 4.5:1.

## Gotchas

1. **Writing slides as paragraphs.** If the audience reads, they stop listening; bullets are cues,
   the argument lives in the notes.
2. **Method before motivation.** Specialists tolerate it; everyone else checks out. Problem → gap →
   idea first.
3. **Inferring acceptance or talk length from the request.** A paper under review does not get an
   "accepted at X" slide.
4. **Claim inflation in the talk.** The talk may simplify but must not strengthen: "improves" does
   not become "solves".
5. **Overrunning.** Rehearse against the clock; cut a results slide before cutting limitations or the
   contribution slide.
6. **Reading the notes on screen.** Speaker notes are a crib, not a script; if a slide needs 150
   words of notes, it has two messages.

## Verification Checklist

- [ ] Slide count matches the slot at ~60–90 s/slide, rehearsal timed
- [ ] Every claim and figure has a paper locator in the storyboard
- [ ] No figure, number, or result that is absent from the paper
- [ ] Limitations slide present
- [ ] Backup slides for the three likely questions
- [ ] Text ≥ 20 pt, alt text set, contrast checked
