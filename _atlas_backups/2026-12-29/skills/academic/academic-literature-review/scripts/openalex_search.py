#!/usr/bin/env python3
"""OpenAlex literature search -> CSV matrix + BibTeX + reproducible search log.

No API key required. OpenAlex asks for a contact address; pass --mailto.

Examples
--------
python3 openalex_search.py --query "sacred groves remote sensing" --from-year 2015 --limit 50 \
    --out lit/openalex.csv --bib lit/openalex.bib --mailto you@example.org

python3 openalex_search.py --query "kaya forest Kenya" --limit 20 --json      # to stdout
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

API = "https://api.openalex.org/works"
FIELDS = [
    "openalex_id", "doi", "title", "year", "authors", "venue", "type",
    "cited_by", "is_oa", "landing_url", "abstract",
]


def fetch(url: str, retries: int = 3) -> dict:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "academic-literature-review/1.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode("utf-8"))
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
            if attempt == retries - 1:
                raise SystemExit(f"OpenAlex request failed: {exc}\nURL: {url}")
            time.sleep(2 * (attempt + 1))
    raise SystemExit("unreachable")


def deinvert(index: dict | None) -> str:
    """Rebuild an abstract from OpenAlex's inverted index."""
    if not index:
        return ""
    slots: list[tuple[int, str]] = []
    for word, positions in index.items():
        slots.extend((p, word) for p in positions)
    return " ".join(w for _, w in sorted(slots))


def bibkey(rec: dict) -> str:
    first_author = (rec["authors"].split(";")[0] or "anon").strip()
    surname = first_author.split()[-1] if first_author.split() else "anon"
    first = re.sub(r"[^A-Za-z]", "", surname).lower()
    word = re.sub(r"[^A-Za-z]", "", (rec["title"] or "untitled").split()[0]).lower()
    return f"{first or 'anon'}{rec['year'] or 'nd'}{word}"


def bib_escape(text: str) -> str:
    return (text or "").replace("{", "").replace("}", "").replace("&", r"\&").replace("%", r"\%")


def to_record(work: dict) -> dict:
    loc = work.get("primary_location") or {}
    source = (loc.get("source") or {}).get("display_name") or ""
    names = [a.get("author", {}).get("display_name", "") for a in work.get("authorships", [])]
    return {
        "openalex_id": work.get("id", ""),
        "doi": (work.get("doi") or "").replace("https://doi.org/", ""),
        "title": work.get("title") or work.get("display_name") or "",
        "year": work.get("publication_year") or "",
        "authors": "; ".join(n for n in names if n),
        "venue": source,
        "type": work.get("type") or "",
        "cited_by": work.get("cited_by_count", 0),
        "is_oa": (work.get("open_access") or {}).get("is_oa", False),
        "landing_url": loc.get("landing_page_url") or work.get("doi") or work.get("id", ""),
        "abstract": deinvert(work.get("abstract_inverted_index")),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--query", required=True, help="free-text search; supports AND/OR/quotes")
    ap.add_argument("--from-year", type=int, default=None)
    ap.add_argument("--to-year", type=int, default=None)
    ap.add_argument("--limit", type=int, default=25, help="max records (25 per page)")
    ap.add_argument("--out", type=Path, help="CSV path (default: stdout summary only)")
    ap.add_argument("--bib", type=Path, help="BibTeX path")
    ap.add_argument("--log", type=Path, help="append one JSON line per search for reproducibility")
    ap.add_argument("--mailto", default="anonymous@example.org", help="contact email for the polite pool")
    ap.add_argument("--json", action="store_true", help="print records as JSON to stdout")
    args = ap.parse_args()

    filters = []
    if args.from_year:
        filters.append(f"from_publication_date:{args.from_year}-01-01")
    if args.to_year:
        filters.append(f"to_publication_date:{args.to_year}-12-31")
    filters.append("type:article|review|preprint")

    records: list[dict] = []
    cursor = "*"
    while len(records) < args.limit:
        per_page = min(25, args.limit - len(records))
        params = {
            "search": args.query,
            "filter": ",".join(filters),
            "per-page": str(per_page),
            "cursor": cursor,
            "mailto": args.mailto,
        }
        data = fetch(f"{API}?{urllib.parse.urlencode(params)}")
        batch = data.get("results", [])
        if not batch:
            break
        records.extend(to_record(w) for w in batch)
        cursor = (data.get("meta") or {}).get("next_cursor")
        if not cursor:
            break
        time.sleep(0.2)

    records = records[: args.limit]

    if args.json:
        print(json.dumps(records, indent=2, ensure_ascii=False))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(records)

    if args.bib:
        args.bib.parent.mkdir(parents=True, exist_ok=True)
        with args.bib.open("w", encoding="utf-8") as fh:
            for rec in records:
                key = bibkey(rec)
                entry = "article" if rec["type"] in {"article", "review"} else "misc"
                fh.write(f"@{entry}{{{key},\n")
                fh.write(f"  title = {{{bib_escape(rec['title'])}}},\n")
                if rec["authors"]:
                    fh.write(f"  author = {{{bib_escape(rec['authors'])}}},\n")
                if rec["venue"]:
                    fh.write(f"  journal = {{{bib_escape(rec['venue'])}}},\n")
                if rec["year"]:
                    fh.write(f"  year = {{{rec['year']}}},\n")
                if rec["doi"]:
                    fh.write(f"  doi = {{{rec['doi']}}},\n")
                fh.write(f"  note = {{openalex:{rec['openalex_id'].rsplit('/', 1)[-1]}}},\n}}\n\n")

    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": "openalex",
            "query": args.query,
            "filters": filters,
            "requested": args.limit,
            "returned": len(records),
            "csv": str(args.out) if args.out else None,
            "bib": str(args.bib) if args.bib else None,
        }
        with args.log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    if not args.json:
        print(f"{len(records)} records")
        for rec in records:
            print(f"  {rec['year']}  {rec['title'][:88]}  [{rec['venue'][:30]}]")
        if args.out:
            print(f"csv: {args.out}")
        if args.bib:
            print(f"bib: {args.bib}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
