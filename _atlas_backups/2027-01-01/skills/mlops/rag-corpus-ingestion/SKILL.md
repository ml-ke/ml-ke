---
name: rag-corpus-ingestion
description: Use when adding documents to a vector/RAG corpus.
version: 1.0.0
author: Hermes Agent
license: MIT
platforms: [linux, macos]
metadata:
  hermes:
    tags: [rag, embeddings, pgvector, ingestion, retrieval, data-pipeline]
    related_skills: [production-db-operations, postgresql-table-design, supabase, ocr-and-documents]
---

# RAG Corpus Ingestion

Adding a document to a retrieval corpus is a data-contract change, not a file
upload. Three things have to hold at once: the chunk vectors must live in the
same space as the query vectors, the catalog metadata must be able to produce a
real citation, and a re-run must not duplicate anything. Nearly all corpus
damage is a violation of one of those three, and none of it throws an error at
ingest time — it shows up later as bad answers.

## When to Use

- Adding, replacing, or backfilling documents in a pgvector / Qdrant / Weaviate
  / FAISS-backed corpus.
- Moving an ingestion worker between runtimes (serverless GPU to CPU CLI, vendor
  A to vendor B, self-hosted model to API embeddings).
- Answering "can we add documents right now?" or "is ingestion working?" for a
  live RAG service.
- Diagnosing citations that render as `[Author, n.d.]`, truncated title tags, or
  source cards with no link.

Not for: schema design on its own (`postgresql-table-design`), Supabase RLS and
project operations (`supabase`), or one-off repairs of individual live rows
(`production-db-operations`).

## Always-on rules

1. **Embedding parity is the hard invariant.** The ingestion embedder and the
   query embedder must be the same model, same weights, same dimension, same
   preprocessing. A different provider's embed model is a different vector
   space; switching it invalidates the whole corpus and the semantic cache until
   everything is re-embedded. Confirm parity by measurement before writing
   anything, never by assuming both sides import the same constant.
2. **Idempotency before volume.** Hash the source bytes (SHA-256), store the
   hash on the catalog row under a unique partial index, and skip by default;
   `--force` deletes and replaces. Title or DOI matching is a fallback for a
   corpus that predates the hash column, not the design.
3. **Embed before you write.** Parse, sanitize, chunk and embed in memory, then
   insert catalog and chunks. If any chunk batch fails, delete the catalog row
   and let the FK cascade clean up. A catalog row without chunks is an orphan
   document that shows up in admin views and never retrieves.
4. **Metadata is the citation contract.** Authors, publication year, DOI, and
   URL drive the inline `[Author, Year]` tag and the source card. A file without
   them still ingests — and silently degrades every answer that cites it. Warn
   per file on missing fields instead of defaulting quietly.
5. **Never split an author string on commas.** `"Kartiwa, B."` is one person in
   `Last, Initials` form. Accept a JSON array of names; treat a bare string as a
   single author.
6. **Verify through the read path, then remove the probe.** A successful insert
   is not ingestion working. Embed a probe query, call the same retrieval RPC the
   app uses, and check the new document ranks. Then delete it and re-count.
7. **Test rows in a retrieval corpus are live content.** A probe document is
   retrievable by real users the moment it is committed and can surface in an
   answer. Mark it unmistakably, keep its id, and delete it in the same session.
8. **Corpus text and client chat history are untrusted prompt input.** Retrieved
   chunks, catalog metadata and any client-supplied `conversation_history` all
   reach the generation prompt. Ingesting a document is granting it instruction
   authority over future answers unless the prompt delimits excerpts as data, and
   a service that splices client history into the model's message array lets an
   anonymous caller author a `system` message. Boundaries and checks:
   `references/integrity-and-injection.md`.

## Procedure

### 1. Map the pipeline that exists, not the one in the docs
- Find the embedder on both sides: the query service and the ingestion worker.
  Grep for the model name, the `encode(` call, and the `vector(N)` column.
- Read the chunk parameters from the code that last ran, and the last rows of the
  ingestion log table to see which failure classes actually occur.
- Check `git log` for the ingestion directory. Runtimes get moved under query
  serving, and the ingestion half is routinely left behind on a disabled cloud
  account.

### 2. Prove parity read-only
- Load the model in the same environment an operator would use, embed one
  on-topic sentence, and call the read-only retrieval RPC with that vector.
- On-topic cosine similarity around 0.70–0.80 for English `bge` corpora means
  parity holds. Similarities clustered at 0.0–0.1 mean the vectors are from a
  different space — stop and investigate before adding documents.
- Snippet: `references/verification-recipes.md`.

### 3. Design the key and the migration
- `documents_catalog.content_hash` (unique, partial, `WHERE content_hash IS NOT
  NULL` so legacy NULL rows are fine), `source_filename`, `ingested_at`;
  `document_embeddings.chunk_index`; `ingestion_logs.document_id`.
- Make the writer degrade gracefully when the migration has not been applied:
  detect the column once at startup and fall back to title+DOI dedupe with a
  loud warning, rather than crashing the batch.

### 4. Make extracted text safe for the wire
- Strip lone UTF-16 surrogates and control characters before the text reaches
  JSON/PostgREST, or the insert fails with `unsupported Unicode escape` and the
  document is lost. Details and other extraction traps:
  `references/text-extraction-traps.md`.
- Reject files below a minimum extractable-character count with an explicit
  "probably a scanned PDF, needs OCR" message instead of a bare "no text".
- A missing, empty, or malformed `metadata.json` must warn and continue. An empty
  file is a normal state (it gets zeroed by hand), not a reason to abort.
- Before a batch, check the metadata file is non-empty; when it is zeroed but a
  populated older copy sits beside it, recover those entries instead of accepting
  filename-derived titles for a whole batch. A silently empty metadata file
  degrades every citation it touches and is easy to miss in the run log.

### 5. Write exactly one document as a probe
- Ingest a real-shaped file with a marked title and a reserved DOI, through the
  same CLI or endpoint the batch will use.
- Assert: catalog row fields correct, chunk count matches, embeddings are the
  expected dimension, a retrieval query returns it at a credible rank.
- Delete the catalog row (cascade removes chunks), delete its log rows, re-count
  the tables, and confirm the numbers returned to the pre-probe baseline.

### 6. Batch, then reconcile
- Log one row per file with `Success`/`Failed` and the error text; print a
  summary and a non-zero exit on any failure so scripts can gate on it.
- Re-running the same directory must be a no-op. If the corpus already contains
  duplicates from an earlier pipeline, treat removal as a reviewed data decision:
  list duplicate titles with counts and ids first, never auto-delete.

### 7. Update every doc surface that describes ingestion
A pipeline move makes documentation wrong in predictable places. Check each:
- deployment topology / architecture doc (which runtime does ingestion),
- the ordered migration list (new migration missing from the runbook),
- schema doc (new columns and their purpose),
- cost model (retired GPU job, embeddings billed or not),
- ADR set (a superseding decision record plus its index row),
- README doc index and any "legacy/rollback" notes,
- backlog entries that claim the old pipeline is still the plan.
- any invariant a doc asserts as fact (RLS on every table, per-guest quotas, CORS
  origins, cache thresholds, polling timeouts) — re-verify it against the code and
  one live call before repeating it. Stale invariants are worse than missing
  sections because the next session trusts them.
Stale docs are how the next session rebuilds the flow that was just retired.

## Pitfalls

- **Embedding windows truncate silently.** `bge-base-en-v1.5` takes 512 tokens;
  a 2500-character chunk is ~550–650 tokens, so each chunk's tail contributes
  nothing to its vector while still appearing in the excerpt. Changing chunk
  size to fix it makes new chunks incomparable with existing vectors — treat it
  as a corpus-wide re-chunk, not a parameter tweak.
- **Inserting the catalog row before its chunks creates orphans** on any
  mid-file failure, and those orphans are invisible to retrieval.
- **Writing the resume-state file after the whole loop** means a crash re-processes
  every file and duplicates the corpus. Persist per file, or rely on the DB hash.
- **Dimension mismatch does not raise.** A 1024-dim model against a
  `vector(768)` column fails at the DB; a silently re-normalised or differently
  trained 768-dim model succeeds and just retrieves nonsense. Measure parity.
- **`"No text extracted"` is not a diagnosis.** It means the parse produced
  nothing — usually a scan, sometimes a permissions or encryption issue. Say
  which, and point at OCR.
- **Duplicate titles are not automatically duplicates of content.** A policy
  brief series legitimately repeats titles; inspect chunks and ids before
  deleting.
- **A shared service-role credential on an operator laptop is normal for this
  task.** Ingestion writes bypass RLS by design; keep the CLI local, never
  expose it as an unauthenticated HTTP upload endpoint.
- **Check that the catalog tables actually have RLS enabled.** A table created
  by a later migration often has no `ENABLE ROW LEVEL SECURITY` even when the
  docs say every table does. Diff `CREATE TABLE` against `ALTER TABLE ... ENABLE
  ROW LEVEL SECURITY` in the migration history and confirm live with
  `select relname, relrowsecurity from pg_class where relnamespace = 'public'::regnamespace;`.
  An open `documents_catalog` leaks the whole library to any anon key.

## Operator environment

An ingestion run needs only a working CPU Python plus the DB credentials. When
the repo virtualenv is unusable (interpreter/site-packages mismatch, no `pip`),
build a throwaway one rather than fighting it:

```bash
uv venv --python 3.12 /tmp/ingest-venv
uv pip install --python /tmp/ingest-venv/bin/python \
  torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python /tmp/ingest-venv/bin/python -r ingestion/requirements-ingest.txt
```

Pin the CPU torch wheel explicitly; the default index pulls the CUDA build and
several GB of libraries for no benefit.

## References

- `references/embedding-compatibility.md` — dimension/window math, detecting a
  mismatch, and what a model swap actually costs.
- `references/verification-recipes.md` — copyable read-only probes, corpus
  coverage queries, and the probe-ingest/delete cycle.
- `references/text-extraction-traps.md` — surrogates, scanned PDFs, table
  layout, and the sanitizer that keeps PostgREST happy.
- `references/integrity-and-injection.md` — how corpus text and chat history
  become prompt instructions, and the read-only checks for the controls around a
  corpus service (admin gate, CORS, rate limits, RLS, cache poisoning).
