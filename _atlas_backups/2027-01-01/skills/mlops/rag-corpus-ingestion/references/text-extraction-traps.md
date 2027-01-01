# Text Extraction Traps

What goes wrong between a PDF/DOCX and a JSON insert, and the sanitizer that
prevents it. Depth for step 4 of SKILL.md.

## Lone surrogates break the insert, not the parse

Broken CID fonts and malformed ToUnicode maps make PyMuPDF emit unpaired UTF-16
surrogates (`U+D800`–`U+DFFF`). Python strings tolerate them; JSON encoders and
PostgREST do not:

```
{'message': 'unsupported Unicode escape sequence', 'code': '22P02'}
```

The file fails *after* parsing, so it looks like a database problem. Sanitize
before the text is chunked:

```python
import re
_SURROGATES = re.compile(r"[\ud800-\udfff]")
_CONTROL    = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

def sanitize_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _SURROGATES.sub("\ufffd", text)     # replacement char, keeps alignment
    text = _CONTROL.sub(" ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
```

A round-trip through `.encode("utf-8", "replace").decode("utf-8")` is a coarser
alternative; it also kills valid characters, so prefer the targeted regex.

## Scanned PDFs produce empty strings, not errors

`page.get_text()` returns `""` for image-only pages and for pages where the text
layer is a bitmap. Symptom: every page parses, the document has 0 characters.

- Threshold on **extracted characters**, not on page count: under ~200 chars for
a multi-page file means a scan.
- Fail with the remedy in the message: "only N characters extracted — probably a
scanned/image PDF that needs OCR before ingestion".
- OCR path: `ocrmypdf --skip-text in.pdf out.pdf`, then ingest the OCR'd copy.
- A single-page cover or a slide with one line is legitimately short — check page
  count before rejecting.

## PyMuPDF API move

`import fitz` is deprecated in newer releases; prefer `import pymupdf as fitz`
with a fallback so both old and new environments work:

```python
try:
    import pymupdf as fitz
except ImportError:
    import fitz
```

## DOCX and PPTX lose structure silently

- `python-docx` paragraphs drop table cell text (`doc.paragraphs` only). If the
  source uses tables for data, extract `doc.tables` too or the numbers vanish.
- `python-pptx` needs `if hasattr(shape, "text")`; grouped shapes are not
  traversed by the naive loop.
- Neither preserves reading order for multi-column layouts. For scientific PDFs
  with two columns, `get_text()` interleaves lines; that is acceptable for
  retrieval chunks, not for extracting a clean abstract.

## Encoding and newlines

- Read `.md`/`.txt` with `errors="replace"`; a single bad byte otherwise aborts a
  whole batch.
- Normalize `\r\n` before chunking so chunk sizes are comparable across sources.
- Collapse 3+ newlines to a blank line; fixed-size splitters otherwise spend
  chunk budget on whitespace from slide decks.

## Minimum viable parse contract

Every parser in the pipeline should return **one string** and raise a named
error otherwise. Keep the contract identical across formats so chunking, model
window math, and sanitization stay in one place instead of per-format branches.
