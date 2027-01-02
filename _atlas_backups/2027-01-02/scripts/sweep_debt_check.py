#!/usr/bin/env python3
"""sweep_debt_check.py — did the recent weekly sweeps leave their two required artifacts?

A weekly sweep is not complete until BOTH exist:
  ~/Dev/ATLAS-LEARNINGS/<date>.md   the dated report
  a dated entry for <date> in       ~/Dev/ATLAS-LEARNINGS/LESSONS.md

Twice the run ended with neither (2026-11-03 and 2026-12-08 — the second one
printed its own debt in the cron output while leaving the files unwritten), and
both times the next sweep only found it by listing the directory. This turns
that discovery into a pipeline step so the gap is visible in the pipeline
artifact on the next run instead of depending on someone noticing.

Reports on the last N Tuesdays before today (default 6). Exit 1 if any debt,
exit 0 when clean — both are "it measured"; the numbers are the evidence.

Usage: sweep_debt_check.py [--weeks N] [--date YYYY-MM-DD]
"""

import argparse
import datetime as dt
import pathlib
import re
import sys

OUT_DIR = pathlib.Path.home() / "Dev/ATLAS-LEARNINGS"
LESSONS = OUT_DIR / "LESSONS.md"


def tuesdays_before(day: dt.date, n: int) -> list:
    # weekday(): Monday=0 … Tuesday=1
    back = (day.weekday() - 1) % 7 or 7
    last = day - dt.timedelta(days=back)
    return [last - dt.timedelta(weeks=i) for i in range(n)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weeks", type=int, default=6)
    ap.add_argument("--date", default=None, help="treat this date as today")
    args = ap.parse_args()

    today = dt.date.fromisoformat(args.date) if args.date else dt.date.today()
    lessons_text = LESSONS.read_text(encoding="utf-8", errors="replace") if LESSONS.exists() else ""

    days = tuesdays_before(today, args.weeks)
    missing_report, missing_lesson = [], []
    print(f"weekly sweep debt check — today {today.isoformat()}, last {len(days)} Tuesdays")
    for d in days:
        iso = d.isoformat()
        report = OUT_DIR / f"{iso}.md"
        has_report = report.exists() and report.stat().st_size > 200
        has_lesson = re.search(rf"(?m)^#{{2,4}} .*{re.escape(iso)}", lessons_text) is not None
        if not has_report:
            missing_report.append(iso)
        if not has_lesson:
            missing_lesson.append(iso)
        print(f"  {iso}  report={'OK' if has_report else 'MISSING'}"
              f"  lesson={'OK' if has_lesson else 'MISSING'}"
              f"  bytes={report.stat().st_size if report.exists() else 0}")
    print(f"tuesdays_checked={len(days)} missing_report={len(missing_report)} "
          f"missing_lesson={len(missing_lesson)}")
    if missing_report or missing_lesson:
        print("DEBT: a completed sweep without a report + dated lesson block is the "
              "2026-11-03 / 2026-12-08 failure mode — write both before the next run.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
