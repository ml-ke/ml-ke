#!/usr/bin/env python3
"""atlas_weekly_pipeline.py — run the whole weekly skill pipeline as ONE command.

Why this exists
---------------
The pipeline was carried in prose (the cron prompt + the lesson bank): bridge ->
validate -> scan -> seam -> second opinion -> provenance -> oversight -> refs ->
routing -> venv. Prose steps get skipped when a run degrades under budget
pressure, and a skipped step leaves no artifact. Two documented incidents:
2026-11-03 ran `completed` with neither the `YYYY-MM-DD.md` report nor a lesson
block, and `skill_second_opinion.py` sat unwired for weeks ("run it by hand
until the job is edited") — a rule that never runs.

arxiv 2612.07398 (SkillRSI, Dec 2026) names the defect and the fix: successful
executions of the same task type follow a *highly consistent composition*, so
composition should be done once, at induction time, as a "prefab" — a slotted
procedure plus rules verified against real past trajectories. At run time the
agent only fills slots. This script is the prefab for the weekly sweep's
mechanical half: fixed order, per-step timeout, per-step artifact.

Design rules (each one is a paid-for lesson)
--------------------------------------------
* **A step that cannot start is ERROR, not clean.** A dead scanner reports
  silence, which reads exactly like a pass (venv orphaning, 2026-10-06).
* **Never trust `python3` on PATH.** Hermes tool upgrades prepend bundled
  interpreters that lack PyYAML; children are launched with an explicitly
  probed interpreter (2026-09-29).
* **Reporters exit 0, so exit code is not the signal.** Each step's key numbers
  are parsed into a verdict dict; the summary is the evidence.
* **Every step writes its full stdout/stderr to disk**, so a later reader can
  re-verify a number instead of trusting this summary.

Usage
-----
  ~/.hermes/scripts/atlas_weekly_pipeline.py              # full run
  ~/.hermes/scripts/atlas_weekly_pipeline.py --skip scan  # fast run
  ~/.hermes/scripts/atlas_weekly_pipeline.py --only scan,bridge --json

Outputs (always written, even on partial failure):
  ~/Dev/ATLAS-LEARNINGS/pipeline-YYYY-MM-DD.md
  ~/Dev/ATLAS-LEARNINGS/pipeline-YYYY-MM-DD.json
  ~/Dev/ATLAS-LEARNINGS/pipeline-logs/YYYY-MM-DD/<step>.log

Exit code is always 0 — this is a reporter, not a gate. Read STATUS to triage.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time

HOME = pathlib.Path.home()
SCRIPTS = HOME / ".hermes/scripts"
OPENCODE_SKILLS = HOME / ".config/opencode/skills"
HERMES_SKILLS = HOME / ".hermes/skills"
OUT_DIR = HOME / "Dev/ATLAS-LEARNINGS"


# --------------------------------------------------------------------------
# interpreter
# --------------------------------------------------------------------------
def pick_python() -> str:
    """First interpreter that can `import yaml` (bridge/validator need it)."""
    candidates = ["/usr/bin/python3", sys.executable, shutil.which("python3") or ""]
    for cand in candidates:
        if not cand or not pathlib.Path(cand).exists():
            continue
        try:
            probe = subprocess.run(
                [cand, "-c", "import yaml"], capture_output=True, timeout=30
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        if probe.returncode == 0:
            return cand
    return sys.executable  # last resort; children carry their own re-exec guard


PY = pick_python()
SKILLSPECTOR = HOME / ".hermes/venvs/skillsec/bin/skillspector"
SCAN_JSON = pathlib.Path("/tmp/skillspector-weekly.json")


# --------------------------------------------------------------------------
# verdict parsers — tolerant: return {} rather than raise on format drift
# --------------------------------------------------------------------------
def _num(pattern: str, text: str, default=None):
    m = re.search(pattern, text)
    return int(m.group(1)) if m else default


def parse_bridge(t: str) -> dict:
    return {
        "synced": len(re.findall(r"(?m)^\s*SYNCED\s", t)),
        "drift": _num(r"DRIFT(?:ED)?\D{0,20}(\d+)", t, 0),
        "missing": _num(r"MISSING\D{0,20}(\d+)", t, 0),
    }


def parse_validator(t: str) -> dict:
    return {
        "skills": _num(r"total skills:\s*(\d+)", t),
        "errors": _num(r"errors:\s*(\d+)", t),
        "warnings": _num(r"warnings:\s*(\d+)", t),
    }


def parse_scan(t: str) -> dict:
    """SkillSpector v2.9.x: findings live under per-skill `issues`."""
    if not SCAN_JSON.exists():
        return {"error": "no scan json"}
    try:
        data = json.loads(SCAN_JSON.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return {"error": "unparseable scan json"}
    skills = data if isinstance(data, list) else data.get("results") or data.get("skills") or []
    if isinstance(skills, dict):
        skills = list(skills.values())
    scanned = len(skills) or _num(r"scanned[: ]+(\d+)", t)
    flagged, findings, crit = 0, 0, 0
    for s in skills:
        if not isinstance(s, dict):
            continue
        issues = s.get("issues") or s.get("findings") or []
        if isinstance(issues, dict):
            issues = list(issues.values())
        if issues:
            flagged += 1
            findings += len(issues)
        sev = str(s.get("risk_severity") or "").upper()
        if sev in ("HIGH", "CRITICAL") and (s.get("risk_score") or 0) >= 50:
            crit += 1
    return {"scanned": scanned, "flagged": flagged, "findings": findings, "high_crit_skills": crit}


def parse_second_opinion(t: str) -> dict:
    return {
        "skills": _num(r"(\d+)\s+skill", t, 0),
        "findings": _num(r"findings?[: ]+(\d+)", t, 0),
    }


def parse_provenance(t: str) -> dict:
    return {
        "ok": _num(r"OK=(\d+)", t),
        "drifted": len(re.findall(r"(?m)^\s*DRIFTED\s", t)),
        "missing": len(re.findall(r"(?m)^\s*MISSING\s", t)),
        "ambiguous": len(re.findall(r"(?m)^\s*AMBIGUOUS\s", t)),
    }


def parse_tiers(t: str) -> dict:
    """Text mode only — `--tiers --json` emits manifest records, not tiers."""
    out = {}
    for tier, label in (("T3", r"T3 credential/privilege"), ("T2", r"T2 network-egress"),
                        ("T1", r"T1 local-exec"), ("T0", r"T0 instruction-only")):
        out[tier.lower()] = _num(rf"{label}\s+(\d+) skills", t)
    out["queue"] = _num(r"no recorded hash \((\d+)\)", t)
    return out


def parse_oversight(t: str) -> dict:
    return {
        "scanned": _num(r"skills scanned:\s*(\d+)", t),
        "tier1": _num(r"TIER 1[^:]*:\s*(\d+)", t),
        "tier2": _num(r"TIER 2[^:]*:\s*(\d+)", t),
    }


def parse_refs(t: str) -> dict:
    keys = ("OK", "CROSS-SKILL", "MIS-SCOPED", "ARCHIVED", "DANGLING", "ARCHIVED-XSKILL")
    return {k.lower().replace("-", "_"): _num(rf"{re.escape(k)}=(\d+)", t, 0) for k in keys}


def parse_routing(t: str) -> dict:
    return {"actionable_total": sum(int(x) for x in re.findall(r"actionable:\s*(\d+)", t))}


def parse_seam(t: str) -> dict:
    return {
        "shared_names": _num(r"names in more than one root\s*:\s*(\d+)", t),
        "identical": _num(r"byte-identical duplicates\s*:\s*(\d+)", t),
        "divergent": _num(r"DIVERGENT duplicates\s*:\s*(\d+)", t),
    }


def parse_venv(t: str) -> dict:
    return {
        "venvs": _num(r"venvs found:\s*(\d+)", t),
        "problems": _num(r"problems:\s*(\d+)", t),
    }


def parse_spec_lint(t: str) -> dict:
    # NOTE: the count key must NOT be called "error" — the status rule below treats a
    # string-valued "error" key as the "numbers unreadable" sentinel, so a count named
    # "error" made this step report ERROR on every run (2026-12-15, when it parsed 0).
    return {
        "scanned": _num(r"skills scanned:\s*(\d+)", t),
        "clean": _num(r"clean:\s*(\d+)", t),
        "warn": _num(r"WARN:\s*(\d+)", t),
        "errors": _num(r"ERROR:\s*(\d+)", t),
    }


def parse_debt(t: str) -> dict:
    """sweep_debt_check.py prints `missing_report=<n> missing_lesson=<n>`."""
    return {
        "tuesdays_checked": _num(r"tuesdays_checked=(\d+)", t, 0),
        "missing_report": _num(r"missing_report=(\d+)", t, 0),
        "missing_lesson": _num(r"missing_lesson=(\d+)", t, 0),
    }


def parse_cron_doctor(t: str) -> dict:
    """`hermes cron doctor` (read-only): 'found N issue(s) across M job(s)' / 'no issues'."""
    m = re.search(r"found\s+(\d+)\s+issue", t)
    return {"issues": int(m.group(1)) if m else (0 if "no issue" in t.lower() else None)}


# --------------------------------------------------------------------------
# steps
# --------------------------------------------------------------------------
STEPS = [
    dict(id="bridge", desc="Hermes -> OpenCode skill bridge sync",
         argv=[PY, str(SCRIPTS / "opencode_skills_bridge.py")], timeout=300, parse=parse_bridge),
    dict(id="validate-opencode", desc="frontmatter spec validation (opencode root)",
         argv=[PY, str(SCRIPTS / "skill_validator.py"), str(OPENCODE_SKILLS)], timeout=300,
         parse=parse_validator),
    dict(id="validate-hermes", desc="frontmatter spec validation (hermes root)",
         argv=[PY, str(SCRIPTS / "skill_validator.py"), str(HERMES_SKILLS), "--hermes"],
         timeout=300, parse=parse_validator),
    dict(id="spec-lint", desc="packaging defect lint (routing/bloat/portability)",
         argv=[PY, str(SCRIPTS / "skill_spec_lint.py"), str(HERMES_SKILLS)], timeout=300,
         parse=parse_spec_lint),
    dict(id="scan", desc="SkillSpector supply-chain scan (static, no LLM)",
         argv=[str(SKILLSPECTOR), "scan", str(OPENCODE_SKILLS), "--recursive", "--no-llm",
               "--format", "json", "--output", str(SCAN_JSON)], timeout=1500, parse=parse_scan),
    dict(id="second-opinion", desc="independent scanner over skills changed recently",
         argv=[PY, str(SCRIPTS / "skill_second_opinion.py"), "--days", "8"], timeout=900,
         parse=parse_second_opinion),
    dict(id="provenance", desc="SKILL.md hash vs recorded approval (AST07 update drift)",
         argv=[PY, str(SCRIPTS / "skill_provenance_check.py")], timeout=300,
         parse=parse_provenance),
    dict(id="provenance-tiers", desc="capability tiers T0-T3 by shipped code",
         argv=[PY, str(SCRIPTS / "skill_provenance_check.py"), "--tiers"], timeout=300,
         parse=parse_tiers),
    dict(id="oversight", desc="oversight-loosening directive lint",
         argv=[PY, str(SCRIPTS / "skill_oversight_lint.py")], timeout=300, parse=parse_oversight),
    dict(id="refs", desc="skill-relative pointer resolution",
         argv=[PY, str(SCRIPTS / "skill_reference_check.py")], timeout=300, parse=parse_refs),
    dict(id="routing", desc="routing collision (57-char description prefix)",
         argv=[PY, str(SCRIPTS / "skill_routing_collision_check.py")], timeout=300,
         parse=parse_routing),
    dict(id="seam", desc="cross-root shadowed/divergent copies",
         argv=[PY, str(SCRIPTS / "skill_root_seam_check.py")], timeout=300, parse=parse_seam),
    dict(id="venv", desc="tool venv liveness (dead scanner detector)",
         argv=[PY, str(SCRIPTS / "venv_integrity_check.py"), "--deep"], timeout=300,
         parse=parse_venv),
    dict(id="debt", desc="prior weekly sweeps missing a dated report or lesson block",
         argv=[PY, str(SCRIPTS / "sweep_debt_check.py")], timeout=60,
         parse=parse_debt),
    dict(id="cron-doctor", desc="cron fleet health (hermes cron doctor, read-only)",
         argv=[str(HOME / ".local/bin/hermes"), "cron", "doctor"], timeout=120,
         parse=parse_cron_doctor),
]


def run_step(step: dict, logdir: pathlib.Path) -> dict:
    started = time.time()
    record = {"id": step["id"], "desc": step["desc"], "argv": step["argv"]}
    try:
        # errors="replace": a child that prints a non-UTF-8 byte (mojibake in a data
        # file, charset-smuggled content) must not raise UnicodeDecodeError out of
        # run_step and abort every remaining step + the summary artifacts.
        proc = subprocess.run(step["argv"], capture_output=True, text=True,
                              errors="replace", timeout=step["timeout"])
        out = (proc.stdout or "") + (proc.stderr or "")
        record["rc"] = proc.returncode
    except subprocess.TimeoutExpired as exc:
        out = (exc.stdout or b"").decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        record["rc"] = "TIMEOUT"
    except UnicodeDecodeError as exc:
        out, record["rc"] = f"undecodable child output: {exc}", "ERROR"
    except OSError as exc:
        out, record["rc"] = f"launch failed: {exc}", "ERROR"
    record["elapsed_s"] = round(time.time() - started, 1)
    logpath = logdir / f"{step['id']}.log"
    logpath.write_text(out, encoding="utf-8")
    record["log"] = str(logpath)
    try:
        record["verdict"] = step["parse"](out)
    except Exception as exc:  # a parser bug must never hide the raw log
        record["verdict"] = {"parser_error": str(exc)}
    # A security scanner exits non-zero when it FINDS something — that is its job,
    # not a pipeline failure. Distinguish the two: a non-zero exit with a usable
    # verdict is FINDINGS; a non-zero exit with no verdict (or a parser "error"
    # key) is ERROR, which is the only case that means "this step did not measure".
    verdict = record["verdict"]
    has_value = any(v is not None and v != {} and v != [] for v in verdict.values())
    # A sentinel is a STRING-valued "error" (parsers return {"error": "no scan json"})
    # or any "parser_error". A numeric `errors` count is data, not a sentinel.
    sentinel = isinstance(verdict.get("error"), str) or "parser_error" in verdict
    if isinstance(record["rc"], str):  # "ERROR" (launch failed) or "TIMEOUT"
        record["status"] = "ERROR"
    elif sentinel:
        record["status"] = "ERROR"  # numbers unreadable == unmeasured
    elif record["rc"] != 0:
        record["status"] = "FINDINGS" if has_value else "ERROR"
    else:
        record["status"] = "OK"
    return record


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="comma-separated step ids to run")
    ap.add_argument("--skip", default="", help="comma-separated step ids to skip")
    ap.add_argument("--json", action="store_true", help="print the JSON summary only")
    args = ap.parse_args()

    only = {s.strip() for s in args.only.split(",") if s.strip()} if args.only else None
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    steps = [s for s in STEPS if (only is None or s["id"] in only) and s["id"] not in skip]

    today = dt.date.today().isoformat()
    logdir = OUT_DIR / "pipeline-logs" / today
    logdir.mkdir(parents=True, exist_ok=True)

    results, t0 = [], time.time()
    for step in steps:
        rec = run_step(step, logdir)
        results.append(rec)
        if not args.json:
            v = rec["verdict"]
            summary = " ".join(f"{k}={val}" for k, val in v.items() if val is not None)
            print(f"[{rec['status']:5}] {rec['id']:18} {rec['elapsed_s']:>7.1f}s  {summary}",
                  flush=True)

    summary = {
        "date": today,
        "python": PY,
        "elapsed_s": round(time.time() - t0, 1),
        "steps": results,
        "errors": [r["id"] for r in results if r["status"] == "ERROR"],
    }
    out_json = OUT_DIR / f"pipeline-{today}.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [f"# Skill pipeline — {today}", "",
          f"Interpreter: `{PY}` · total {summary['elapsed_s']}s · "
          f"{len(results) - len(summary['errors'])}/{len(results)} steps OK", "",
          "| step | status | time | verdict |", "|---|---|---|---|"]
    for r in results:
        v = " ".join(f"{k}={val}" for k, val in r["verdict"].items() if val is not None)
        md.append(f"| {r['id']} | {r['status']} | {r['elapsed_s']}s | `{v[:120]}` |")
    md += ["", "Full stdout per step: `" + str(logdir) + "/<step>.log`", ""]
    out_md = OUT_DIR / f"pipeline-{today}.md"
    out_md.write_text("\n".join(md), encoding="utf-8")

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"\nerrors: {summary['errors'] or 'none'}")
        print(f"artifacts: {out_md}  |  {out_json}  |  logs {logdir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
