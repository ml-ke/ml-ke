# Revision contract (condensed from Paper-Agent-Skills)

Source: Scodive/Paper-Agent-Skills, `skills/academic-paper-writing/references/revision.md`, MIT,
commit `b156955896f95fcb5c2ecfb0edbd277306b8a02b`. The generated `response.schema.json` is always
authoritative over this summary.

## Inputs

| Material | Formats | Required fields |
|---|---|---|
| Manuscript | UTF-8 Markdown/text, single-file TeX, text-layer PDF | — |
| Experiments | JSON `{"experiments":[…]}` or CSV (one metric per record) | `id`, `status`; completed also `value`, `metric`. Recommended: `method`, `dataset`, `split`, `unit`, `seed`, `source` |
| References | JSON `{"references":[…]}` or BibTeX | `id`, `title`; JSON may add `excerpt` + `excerpt_source` (page/section/URL) |

- Absent or empty evidence is allowed and must be reported prominently.
- Never fill missing results with guessed values.
- External `source` locators are recorded, never fetched or executed. A locator is not a reproduction.
- BibTeX macros and string concatenation must be expanded before import.
- Bibliographic identity stays unverified; excerpts stay *supplied* evidence.

## Response

- All line coordinates refer to `manuscript.txt`, including PDF-extracted text.
- Read every chunk, appendices included; declare all reviewed chunk IDs.
- **Suggestions**: severity, issue, recommendation, evidence IDs.
- **Claim reviews**: quote the original text; status one of `supported`, `contradicted`,
  `needs_evidence`, `not_run`, `citation_identity_only`. `supported` requires a completed record or a
  source excerpt whose meaning *you* checked. If a substantive edit corrects or withdraws a flagged
  claim, set `resolved_by_edit` to that edit ID. A retained claim with missing evidence appears in
  the check report even without a matching suggestion.
- **Edits**: inclusive complete-line-range replacements with exact original-text match,
  non-overlapping, type `editorial` | `evidence_correction` | `remove_unsupported` | `citation_fix`.
  Every new number must match a cited completed result (fraction/percent conversion allowed by unit)
  or a cited source excerpt. A derived statistic needs its own explicit record with formula + inputs.

## Rejection conditions

Unknown evidence IDs · stale originals · overlapping edits · unreviewed or missing chunks ·
unresolved new citation keys · planned results used as numerical evidence.

## Checking

For simple numeric assertions the checker compares explicit experiment conditions with matching
records and reports conflicting fields. Ambiguity, implicit conditions, causality, and significance
require source review by the agent, which must disclose the uncertainty. Lexical checks can be
evaded by repeating values or strengthening wording — read `claim_evidence.json` and the diff.

## Outputs

`results/` holds revised Markdown/TeX, `suggestions.md|json`, `claim_evidence.json`, `changes.diff`,
`checks.md|json`, validated `response.json`, output hashes. `check` re-verifies snapshots, replays
edit application, and recomputes findings. Original inputs are never overwritten.

## Known limits

- PDF output = revised extracted text, not preserved layout. No OCR, no LaTeX compile, no external
  citation verification, no experiment execution.
- Multi-file TeX projects must be flattened before review.
- Coverage declarations are agent statements, not independent proof of reading.
