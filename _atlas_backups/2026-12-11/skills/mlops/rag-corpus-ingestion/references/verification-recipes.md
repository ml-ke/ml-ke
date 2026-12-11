# Verification Recipes

Copyable checks for a pgvector/Supabase-style corpus. Adapt table and RPC names.
Everything here is read-only unless explicitly marked **WRITES**.

## 1. Corpus baseline

```python
sb.table("documents_catalog").select("id", count="exact").limit(1).execute().count
sb.table("document_embeddings").select("id", count="exact").limit(1).execute().count
```

Record the pair before any work. Every later step is judged against it.

## 2. Metadata coverage (citation quality)

Pull `id,title,authors,publication_year,doi,url_link` once and compute:

```python
total      = len(rows)
missing_a  = sum(1 for r in rows if not r.get("authors"))
missing_y  = sum(1 for r in rows if r.get("publication_year") is None)
missing_d  = sum(1 for r in rows if not r.get("doi"))
no_link    = sum(1 for r in rows if not r.get("doi") and not r.get("url_link"))
```

Missing authors/year is the direct cause of title-based citation tags and
`[Author, n.d.]` answers. Report the percentages; they explain user complaints
about citations better than any evaluation score.

## 3. Duplicate titles

```python
from collections import Counter
c = Counter(r["title"] for r in rows if r.get("title"))
[(t, n) for t, n in c.items() if n > 1]
```

Series reports share titles legitimately. Inspect chunk counts and ids before
proposing deletions; do not auto-delete.

## 4. Embedding parity (read-only)

```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("BAAI/bge-base-en-v1.5")
v = model.encode(["peatland hydrology carbon subsidence"], convert_to_numpy=True)[0]
print(len(v))  # must equal the column dimension
res = sb.rpc("match_documents_hybrid", {
    "query_text": "peatland hydrology carbon subsidence",
    "query_embedding": v.tolist(),
    "match_count": 3,
    "rrf_k": 60,
}).execute()
for row in res.data:
    print(round(row.get("rrf_score") or 0, 4), row["title"][:60])
```

On-topic cosine 0.70–0.80 = parity. Near-zero = wrong space. RRF scores are not
cosine and are not comparable across queries.

## 5. Probe ingest → verify → delete (**WRITES**)

The only proof that ingestion works. Use a marked title and a reserved DOI so the
row is unmistakable if anything goes wrong.

```python
# ingest via the real CLI/endpoint, then:
doc = sb.table("documents_catalog").select("*").eq("id", doc_id).execute().data[0]
assert doc["authors"] and doc["publication_year"] and doc["doi"]
chunks = sb.table("document_embeddings").select("id").eq("document_id", doc_id).execute().data
assert len(chunks) == expected_chunks

# retrieval sees it (top-5, low threshold)
hits = sb.rpc("match_documents", {
    "query_embedding": probe_vec.tolist(), "match_threshold": 0.3, "match_count": 5,
}).execute().data
assert any(h["document_id"] == doc_id for h in hits)

# cleanup + baseline restore
sb.table("ingestion_logs").delete().eq("filename", probe_filename).execute()
sb.table("documents_catalog").delete().eq("id", doc_id).execute()
assert sb.table("document_embeddings").select("id").eq("document_id", doc_id).execute().data == []
```

Delete the catalog row only — a FK `ON DELETE CASCADE` on the embeddings table is
what removes the chunks. Confirm it did.

## 6. Required-column detection

The writer must work before its migration is applied. Probe once at startup:

```python
def has_column(sb, table, col):
    try:
        sb.table(table).select(col).limit(1).execute()
        return True
    except Exception:
        return False
```

PostgREST returns `42703 column ... does not exist` for a missing column; treat
that as "feature off, warn, continue", not as a fatal error.

## 7. Readiness check to hand an operator

A `--verify-only` mode should print, without writing:

```
  database reachable: N documents / M chunks
  idempotency: content_hash column present | migration 012 not applied
  embedding model: <model> -> 768 dims
  hybrid retrieval RPC: ok (k row(s))
```

Exit non-zero on any failure so it can gate a batch script.
