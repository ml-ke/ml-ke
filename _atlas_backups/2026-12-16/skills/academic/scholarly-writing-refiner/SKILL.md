---
name: scholarly-writing-refiner
description: "Polish academic English: grammar, voice, coherence, flow."
version: 1.0.0
author: Hermes Agent (adapted from Kimi "scholarly-writing-refiner", MIT)
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [academic-writing, editing, grammar, manuscript, journal, proofreading]
    related_skills: [manuscript-evidence-revision, rebuttal-writing, research-paper-writing, grounded-citations]
---

# Scholarly Writing Refiner

## Overview

Paragraph-by-paragraph polishing of English academic prose to journal standard, across five
dimensions: grammar, word choice, voice/tense, coherence, sentence structure. Output is always
**review + reasons + polished text** — never a silent rewrite, so the author keeps control of
their own claims.

The rules below are the operating core. Full rule tables live in `references/` and are loaded
only when you need them:

- `references/grammar-and-punctuation.md` — error checklist, punctuation, tense by section
- `references/word-choice.md` — colloquial→academic, vague→precise, redundancy, hedging
- `references/section-guides.md` — abstract/intro/related work/methods/results/discussion/conclusion, voice, transitions, sentence variety, field norms

## When to Use

- "Polish this paragraph / check the grammar / rewrite in academic English"
- Preparing a manuscript, thesis chapter, grant section, or response letter for submission
- Reviewer said "the writing needs work" and the author needs concrete, explained fixes
- Non-native-author cleanup: article use, tense drift, topic-comment structure, over-hedging

Don't use for:
- Fixing claims that are not supported by the data → `manuscript-evidence-revision`
- Answering reviewers → `rebuttal-writing`
- Making blog/marketing copy sound less AI-generated → `humanizer` (its voice rules are wrong for papers)

## Quick Start

Ask only for what changes the output; otherwise apply defaults.

| Input | Default if not given |
|---|---|
| Text (one or more paragraphs, or a file path) | required |
| Paper type (journal / conference / thesis / review) | journal article |
| Target venue + field | generic international journal; keep author's spelling variant |
| Focus (comprehensive / grammar only / word choice / coherence) | comprehensive |
| Variant | detect from the text; ask only if mixed (US: -ize, serial comma, period inside quotes; UK: -ise, period outside) |

## Hard Rules

1. **Never change technical meaning.** No new claims, numbers, citations, or hedges on facts.
2. **Minimal edit.** Word over sentence, sentence over paragraph. If a rewrite is unavoidable, say why.
3. **Uncertain ⇒ suggestion, not silent change.** Mark it `(suggested — verify)`.
4. **Defer to the author's terminology** unless it is clearly wrong (then give the standard term and a citation-free rationale).
5. **Honour "keep" markers.** Text the user marks as keep/fixed is not edited, only flagged.
6. **Never invent a citation, DOI, or number.** Vague reference ("some studies") gets flagged as "needs citation", not filled in.
7. **In `.tex`/`.md` files, never touch** math (`$…$`, `\[…\]`, `align`), macros, `\cite{}`/`\ref{}` keys, labels, or bibliography. Polish prose only; re-read the diff afterwards to confirm nothing inside math moved.
8. **Do not "AI-ify" the prose** — no em-dash chains, no "delve/leverage/robust tapestry", no bullet-ising an argument. Academic register is plainer than marketing copy, not fancier.

## Review Protocol

Work in this fixed order so later judgements rest on corrected text:

1. **Locate the section** (abstract/intro/methods/…) and load its section guide; section rules override general taste (e.g. past tense in Methods).
2. **Grammar sweep** — agreement, articles, tense, prepositions, clause structure, punctuation, parallelism. Purely mechanical fixes; no commentary needed beyond a list.
3. **Word choice sweep** — colloquialisms, imprecise modifiers, nominalisations, redundancy, collocation errors.
4. **Voice/tense sweep** — one person throughout ("we" vs "the authors" vs impersonal), section-appropriate tense, passive only where the object matters.
5. **Coherence sweep** — topic sentence present, one argument per paragraph, signal words correct (not "furthermore" for contrast), referents explicit ("this result", not "this").
6. **Sentence-structure sweep** — length variance, no 40+ word run-ons, no chains of 5-word sentences, no noun pile-ups.
7. **Rate and report** using the output format, then emit the polished paragraph.

## Output Format

For each paragraph, exactly this shape:

```
### Review

| Dimension | Rating | Key issues |
|-----------|--------|-----------|
| Grammar | OK / Needs work / Serious | one line |
| Word choice | … | … |
| Voice & tense | … | … |
| Coherence | … | … |
| Sentence structure | … | … |

### Changes
1. "original fragment" → "revised fragment" — rule/reason
2. …

### Polished
<full polished paragraph>
```

For a whole section or file: one table per paragraph but keep the numbering continuous; add a short
closing summary of recurring issues ("3× missing article before singular count nouns — pattern, not
one-off") and a fix-the-habit note. For >3 paragraphs, put the per-paragraph tables in a file
(`polish-<section>.md`) and keep the chat reply to the summary + the worst three examples.

## Highest-Frequency Fixes

| Symptom | Fix |
|---|---|
| "The results of the experiment shows" | subject is *results* → **show** |
| "We propose method to…" | singular count noun needs an article → **a method** |
| "Using the proposed method, the accuracy was improved." | dangling modifier → **Using … , we improved the accuracy.** |
| "The model performs well, it achieves 95%." | comma splice → semicolon or full stop |
| "Our method is more efficient." | incomplete comparison → **more efficient than X** |
| "can detect, classify, and is able to segment" | broken parallelism → **detect, classify, and segment** |
| "the model which we proposed" | restrictive clause → **that** |
| "in order to / due to the fact that" | **to / because** |
| "It can be seen that accuracy increases." | empty passive → **Accuracy increases.** |
| "this shows…" | unclear referent → **this result shows…** |

## Pitfalls

1. **Rewriting in your own voice.** The polished version must still sound like the same author. Keep their sentence rhythm where it works.
2. **Vocabulary inflation.** "utilize" for every "use", "leverage", "endeavour" — thes Britannica register, not clarity. Prefer the plain word unless the technical one is more precise.
3. **Over-hedging or over-claiming.** Social sciences need hedges ("may", "suggests"); CS/medicine need firm verbs for own results ("we show"). Match the field, not a global rule.
4. **Editing math or macros in LaTeX.** Run `git diff` after any file edit and scan for `\cite`, `$`, `\label`.
5. **Fixing grammar but not the logic gap.** If a paragraph leaps A→C, adding "Moreover" does not fix it; say the intermediate step is missing.
6. **Silent deletion of a limitation.** Limitations stay; they get better wording, not removal.
7. **Uniform sentence length.** A polished paragraph with eight 20-word sentences is still bad writing. Vary.
8. **Treating every journal rule as universal.** Serial comma, spelling variant, abbreviation rules are venue-specific — state which convention you applied.

## Verification Checklist

- [ ] Meaning preserved: every number, citation, and claim in the polished text exists in the original
- [ ] Every change listed with a reason; no unexplained rewrite
- [ ] Section-appropriate tense and person
- [ ] One variant (US or UK) used consistently
- [ ] For file edits: `git diff` read back, math/macros/citations untouched, file still compiles/renders
- [ ] No new citations, no filled-in vague references, no removed limitations

## One-Shot Recipes

**Single paragraph (chat):** identify section → 6 sweeps → output block above. Target ≤1 change per
sentence; if >60% of sentences change, say the paragraph may need restructuring, not polishing.

**Whole `manuscript.tex`:** `git checkout -b polish/<section>` → edit paragraph by paragraph with
`patch` → `git diff --stat` → re-read the diff for math/citation damage → report per-section tables
in `polish-<section>.md` → commit as one wording-only commit (`style: polish <section> wording`,
no content changes).

**Abstract trim to N words:** apply redundancy table (`references/word-choice.md`), convert
nominalisations to verbs, then cut whichever of background/limitations is least load-bearing —
never results or the contribution sentence.
