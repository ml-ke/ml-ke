# Embedding Compatibility

Depth for the "embedding parity is the hard invariant" rule in SKILL.md.

## The three things that must match

| Property | Where it lives | What breaking it looks like |
|---|---|---|
| Model + weights | query service constant, ingestion worker constant | nonsense neighbours, similarities near 0 |
| Dimension | `vector(N)` column, cache table, every RPC signature | hard DB error on insert/RPC (the good failure) |
| Preprocessing | normalization, query instruction prefix, lowercase, truncation | mediocre-but-plausible results (the bad failure) |

A dimension mismatch is loud. A preprocessing mismatch is quiet: both sides
produce 768 floats, so every check passes and retrieval quality just drops.

## Common model windows

| Model | Dim | Max tokens | Notes |
|---|---|---|---|
| `BAAI/bge-base-en-v1.5` | 768 | 512 | English; `bge-large` is 1024; instruct variants expect a query prefix |
| `BAAI/bge-m3` | 1024 | 8192 | multilingual; different space from bge-base |
| `sentence-transformers/all-MiniLM-L6-v2` | 384 | 256 | classic small baseline |
| OpenAI `text-embedding-3-small` / `-large` | 1536 / 3072 | 8191 | API; supports dimension truncation, which changes the space |
| Mistral `mistral-embed` | 1024 | 8192 | API; not interchangeable with bge |

Confirm the actual values against the model card or `model.max_seq_length` /
`model.get_sentence_embedding_dimension()` in the installed library — the table
is a starting point, not evidence.

## Character-to-token arithmetic

English prose runs roughly **4 chars/token** (code and non-Latin scripts much
less). So:

- 2500-char chunk ≈ 550–650 tokens → **exceeds a 512-token window**.
- 2000-char chunk ≈ 450–520 tokens → borderline for 512.
- 1500-char chunk ≈ 330–390 tokens → safely inside 512.

`SentenceTransformer.encode` truncates to the window **silently**: the vector
describes only the head of the chunk while `chunk_text` stores all of it. This is
invisible in every log and only shows up as missed recall on facts located late
in long paragraphs.

Check the installed library's behaviour (`model.max_seq_length`) before assuming
a chunk size is safe, and do not "fix" it by shrinking chunks on a live corpus:
new chunks would be incomparable with existing vectors stored at the old size.
Handle it as a re-chunk + re-embed project.

## Instruction prefixes

Some retrieval models expect an asymmetric prefix at query time only (for
bge: `Represent this sentence for searching relevant passages: `). If the
corpus was embedded without it, adding it to queries changes the distribution
mid-corpus. Either both sides use the convention the corpus was built with, or
re-embed everything.

## Cost of a model swap

Budget the work, not the API bill:

1. New column or new table with the new dimension (`vector(1024)`), never an
   in-place `ALTER` of a populated column.
2. Re-embed every chunk (and the semantic cache, and any stored query vectors).
3. Dual-write or backfill while keeping the old column live, then cut the RPCs
   over and drop the old column.
4. Re-run retrieval evaluation before deleting the old vectors — "it ingests"
   is not evidence of equal or better retrieval.

Until step 4 passes, the swap has no upside and a corpus-wide outage risk.

## Detecting parity cheaply

Read-only probe (see `verification-recipes.md` for the runnable version):

1. Embed one on-topic sentence with the ingestion-side model.
2. Call the **existing** retrieval RPC with that vector.
3. On-topic English `bge` corpora: cosine ≈ 0.70–0.80. Cross-encoder rerank
   scores are a different scale and are not a substitute.
4. If everything lands at 0.0–0.1, the vectors are from another space. Stop.
