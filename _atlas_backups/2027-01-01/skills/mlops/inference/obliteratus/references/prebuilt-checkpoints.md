# Prebuilt abliterated / uncensored checkpoints — selection notes

## Ranking hierarchy (for "most powerful" questions)

1. Capability index of the original base (Artificial Analysis Intelligence Index) — compare originals, then
   confirm the edited build did not lose it (perplexity / KL / refusal-vs-capability checks).
2. Refusal behaviour vs original on one harness: OR-Bench-Hard declined counts (originals typically 13–38%,
   abliterated builds 0%) and lawful-prompt declined/cut-off counts.
3. Task retention: forced tool-call validity and multi-step agent task completion. Published 7-model run:
   91/91 tool checks, 126/126 agent tasks passed for abliterated builds.
4. Defensive security: CWE-bench is reported on originals — use it as a family signal, not a score for edits.
5. Downloads/likes: popularity only, never a power ranking.

Two independent aggregations to cross-check: `Offgrid-Research/awesome-abliterated-models` (README, MODELS.md,
CHECKPOINTS.md verified sizes, RANKINGS.md) and the Oathbreaker-AI Hugging Face blog
(`huggingface.co/blog/Oathbreaker-AI/...`). Fetch repo raw files with
`https://raw.githubusercontent.com/<owner>/<repo>/main/<FILE>.md` when page extraction is unavailable.

## Typical size classes (decimal GB)

- ~2.7–2.8T-param MoE, MXFP4: ~1.5–1.6 TB; IQ2 GGUF ~0.8 TB (large quality loss)
- ~750B, FP8 / BF16: ~750–780 GB; IQ1/IQ2 GGUF builds ~185–215 GB per quant
- ~760B, FP8: ~510 GB; Q2 GGUF ~365 GB
- ~57B total / 35B active MoE, BF16: ~114–137 GB; Q4 GGUF ~20 GB
- 26–27B, Q4 GGUF: ~14–17 GB

Download size is NOT runtime memory: 2T+ MoE at 4-bit needs ~1.6 TB of VRAM/unified memory; 500–780 GB
builds need 600–800 GB class hardware. Say this explicitly when the user talks about backing up or running them.

## Formats

- safetensors / FP8 / MXFP4: vLLM / SGLang serving, many shards; read the repo page for the shard list.
- GGUF (AtomicChat, mradermacher, huihui-ai, bboy3334): multi-quant repos — pick the quant file, never quote the
  repo total.
- MLX: Apple silicon only.
- Distill trap: `<FrontierModel>-<SmallModel>-...` ids edit the small model; confirm with `safetensors.total`.
- Gated mirrors need manual approval; duplicate ungated uploads usually exist under another namespace.

## Brief shape (landscape / backup questions)

1. Table: rank, family, params, weight size, best ungated builds, one-line why (benchmark number).
2. Negative findings: bases with no abliterated checkpoint, tracker-only repos, distills masquerading as big models.
3. Disk-fit math against the target drive: which pairs/sets fit together, which do not, what fits in the remainder.
4. One line on size ≠ VRAM, one line on licences/gating, one line on what is not installed locally.
5. Save the brief to the user's target folder (e.g. the backup drive root) and keep the chat reply to the table
   plus the fit and a single next-step offer.

## "Claude" and western jailbroken picks

- No Anthropic weights are open; every `Claude-4.x-Opus` repo on the Hub is a Qwen/Llama fine-tune or
  abliteration of a small model. Say so plainly, then offer the best genuine western build instead:
  OpenAI `gpt-oss-120b`/`20b` abliterated/uncensored (MXFP4-native, ~65 GB for 120B) or a Meta Llama
  abliterated build — check `safetensors.total` so a labelled distill isn't passed off as the frontier model.
- Recent frontier families may have NO abliterated checkpoint at all (only 4–9B distills carrying the name);
  search the repo id, confirm with the API, and report the gap rather than substituting.

## Backing up / mirroring the picks

- The local copies on external drives are the only quota-free, independent backup. HF-side mirrors — even
  server-side `hf repos duplicate` — count against the duplicating account's storage quota (free tier: ~1 TB
  public best-effort, 100 GB private; PRO: 10 TB). Size the mirror set against the quota before duplicating;
  keep the small models mirrored and record repo id + revision sha + size in a manifest so a deleted mirror
  can be restored with one `hf repos duplicate` command. Details: `huggingface-hub` skill
  (`references/long-download-queues.md`).
