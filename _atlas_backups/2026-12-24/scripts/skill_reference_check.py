#!/usr/bin/env python3
"""skill_reference_check.py — resolve the file pointers inside every SKILL.md.

Pipeline step 8 of the ATLAS weekly skill sweep. A skill's procedural value is
carried by the paths it names ("run `scripts/x.sh`", "see
`references/y.md`"); when a pointer does not resolve, the instruction becomes a
hunt, and the agent burns context searching for a file that was renamed,
moved into a sibling skill, or archived by the curator. SkillSeam (arxiv
2609.13321) measures that as the "dangling anchor" seam: +64% loaded tokens and
-3.1pp accuracy.

What it checks (skill-relative, the spec's own directories only):

    `references/...`  `scripts/...`  `templates/...`

`assets/` is intentionally NOT queued — skills routinely use it to name paths
inside a *project* the skill operates on (e.g. a blog repo's `assets/img/`),
not inside the skill directory, which makes it a false-positive factory.

Verdicts, in resolution order:
  OK          resolves relative to the skill directory
  MIS-SCOPED  absent locally, but a file with that basename exists elsewhere in
              the live library -> the pointer text is wrong, the capability is
              not. This is the common real bug (cross-skill reference written
              as if local).
  ARCHIVED    only exists under `.archive/` (curator prune). Point at it as
              archived or `hermes curator restore` — never leave it silent.
  DANGLING    nowhere on disk: an aspirational pointer, or the file was lost.

A second pass covers ABSOLUTE pointers (`~/Dev/…`, `/home/<user>/…`), the class
nothing was checking before 2026-12-08 even though a stale one breaks a skill
exactly like a dangling `references/x.md` (Ratchet calls it W103). Only paths
into trees this agent maintains (OUR_ROOTS: ~/Dev, ~/ProG, ~/.hermes/scripts,
~/.hermes/skills) are queued as ABS-MISSING; asset locations the user supplies,
runtime state that appears after auth, template tokens and other users' homes are
ABS-EXTERNAL/ABS-SKIPPED. `refcheck-allow.txt` holds documented exceptions with a
mandatory reason. First real run: 3 queued → 1 real bug (the `maps` skill
documented `~/.hermes/skills/maps/scripts/maps_client.py`, but it lives under
`productivity/`), 1 conditional (`cua-driver`), 1 own-file (`archive/`).

Always exits 0 — a reporter, not a gate. Reads only; never edits a skill.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

HOME = pathlib.Path.home()
LIVE_ROOTS = [HOME / ".hermes/skills", HOME / ".config/opencode/skills"]
ARCHIVE_DIRNAME = ".archive"
REQUIRED_DIRS = ("references", "scripts", "templates")

REF = re.compile(r"`((?:\./)?(?:references|scripts|templates)/[^`\s'\"]+)`")
CROSS_REF = re.compile(r"`([A-Za-z0-9][A-Za-z0-9._-]{2,}/(?:references|scripts|templates)/[^`\s'\"]+)`")
# Absolute pointers (`~/Dev/…`, `/home/<user>/…`) are the other half of the same
# seam: a skill that says "see ~/Dev/target/report-ssrf.md" is exactly as broken
# as a dangling `references/x.md` once that file is renamed — and unlike bundle
# files, nothing was ever checking them. Ratchet's W103 ("stale paths/scripts")
# names the class. Existence is checked on THIS host, so a path owned by another
# user or a documented runtime location is demoted, not queued.
ABS_REF = re.compile(r"`((?:~/|/home/[A-Za-z0-9._-]+/)[^`\s'\"]+)`")
# Only pointers into the trees this agent actually maintains are queued as
# broken. A skill legitimately names asset locations the user supplies
# (~/Downloads/x.tox), other-platform paths (~/Library/… on macOS) and runtime
# state that appears only after auth. Queueing those produced 30+ "missing"
# paths on the first real run — the over-flagging shape that makes a checker
# unfinishable. OUR_ROOTS is the fixable class.
OUR_ROOTS = ("Dev/", "ProG/", ".hermes/scripts/", ".hermes/skills/")
# Allowlist: paths that are correctly absent until a documented step creates
# them (`cua-driver skills install` links its pack). One `path  # reason` per
# line — the reason is mandatory so the entry is auditable, and an allowlist is
# how a pointer check stays a queue of real work instead of a permanent 3-item
# shrug. Ratchet ships the same idea as `.ratchet/ignore`.
ALLOWLIST_PATH = pathlib.Path(__file__).resolve().parent / "refcheck-allow.txt"
ABS_TEMPLATE = re.compile(r"[<>{}$*]|YYYY|\bN\b|\.\.\.")
TEMPLATE_TOKEN = re.compile(r"[<>{}$*]|YYYY|\.\.\.|\bN\b")
EXCLUDED_DIRS = {".archive", ".hub", ".git", ".gitignore", "__pycache__"}


def bodies(root: pathlib.Path):
    """Yield (skill_md_path, text) for discoverable skills under root."""
    for path in sorted(root.rglob("SKILL.md")):
        if any(part in EXCLUDED_DIRS for part in path.relative_to(root).parts):
            continue
        try:
            yield path, path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue


def basename_index(bases: list[pathlib.Path]) -> dict[str, list[pathlib.Path]]:
    """basename -> paths, over the given skill trees (live roots or archive trees)."""
    index: dict[str, list[pathlib.Path]] = {}
    for base in bases:
        if not base.is_dir():
            continue
        for sub in REQUIRED_DIRS:
            for d in base.rglob(sub):
                if not d.is_dir():
                    continue
                if any(part in EXCLUDED_DIRS for part in d.relative_to(base).parts):
                    continue
                for f in d.iterdir():
                    if f.is_file():
                        index.setdefault(f.name, []).append(f)
    return index


def owner_of(p: pathlib.Path) -> str:
    """Skill that ships this file: the path component just before its
    references/|scripts/|templates/ dir (p.parent.name would say 'references')."""
    parts = p.parts
    for i in range(len(parts) - 1, 0, -1):
        if parts[i] in REQUIRED_DIRS:
            return parts[i - 1]
    return p.parent.name


def rel_to_roots(p: pathlib.Path) -> str:
    for root in LIVE_ROOTS:
        try:
            return root.name + "/" + p.relative_to(root).as_posix()
        except ValueError:
            continue
    return str(p)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--root", action="append", help="override skill root (repeatable)")
    args = ap.parse_args()

    roots = [pathlib.Path(r).expanduser() for r in args.root] if args.root else LIVE_ROOTS
    live_index = basename_index(roots)
    arch_index = basename_index([r / ARCHIVE_DIRNAME for r in roots])
    live_names = {d.parent.name for r in roots if r.is_dir() for d in r.rglob("SKILL.md")
                  if not any(part in EXCLUDED_DIRS for part in d.relative_to(r).parts)}
    arch_names = {d.parent.name for r in roots if r.is_dir()
                  for d in (r / ARCHIVE_DIRNAME).rglob("SKILL.md")}

    rows = []
    counts = {"OK": 0, "CROSS-SKILL": 0, "MIS-SCOPED": 0, "ARCHIVED": 0, "DANGLING": 0,
              "PROJECT-REL": 0, "ARCHIVED-XSKILL": 0}
    for root in roots:
        if not root.is_dir():
            continue
        for skill_md, text in bodies(root):
            seen = set()
            for m in REF.finditer(text):
                raw = m.group(1)   # group(1) is the bare path; group(0) includes the backticks
                ref = raw.lstrip("./").rstrip(".,:;)")
                if ref in seen or TEMPLATE_TOKEN.search(ref):
                    continue
                seen.add(ref)
                local = skill_md.parent / ref
                if local.exists():
                    counts["OK"] += 1
                    if args.verbose:
                        rows.append({"skill": skill_md.parent.name, "ref": ref, "verdict": "OK",
                                     "resolved": rel_to_roots(local)})
                    continue
                name = pathlib.PurePosixPath(ref).name
                top = ref.split("/", 1)[0]
                ships_dir = (skill_md.parent / top).is_dir()
                elsewhere = [p for p in live_index.get(name, []) if p != local]
                archived = arch_index.get(name, [])
                # Prose-qualified cross-skill pointer: "<other-skill> skill's
                # `references/x.md`" names the owner in the same sentence, so the
                # token is correct as written and only the tokenizer is blind to
                # the qualifier. Report it, never queue it (rewriting third-party
                # prose to satisfy a detector is the wrong repair).
                line_start = text.rfind("\n", 0, m.start()) + 1
                prefix = text[line_start:m.start()][-120:]
                owners = {owner_of(p) for p in (elsewhere + archived)}
                qualified = any(o and o in prefix for o in owners)
                if qualified:
                    verdict, where = "CROSS-SKILL", [rel_to_roots(p) for p in elsewhere[:2]]
                elif not ships_dir and top != "references":
                    # `scripts/x` / `templates/x` in a skill that ships no such dir
                    # names a path in the PROJECT under work (repo runner, plugin
                    # root), not a bundle file. Informational, never queued.
                    verdict, where = "PROJECT-REL", []
                elif elsewhere:
                    verdict, where = "MIS-SCOPED", [rel_to_roots(p) for p in elsewhere]
                elif archived:
                    verdict, where = "ARCHIVED", [rel_to_roots(p) for p in archived]
                else:
                    verdict, where = "DANGLING", []
                counts[verdict] = counts.get(verdict, 0) + 1
                rows.append({"skill": skill_md.parent.name, "skill_path": rel_to_roots(skill_md),
                             "ref": ref, "verdict": verdict, "resolved": where})

    # Cross-skill pointers: `other-skill/references/x.md`. The intra-skill pass
    # never sees these (REF requires the path to START with references|scripts|
    # templates), yet this is the shape that silently breaks when the curator
    # archives a skill other skills point into. Only reported when the named
    # skill is absent from the live roots, present in .archive/, AND the exact
    # file still exists there — a three-way match that keeps it near-zero FP.
    for root in roots:
        if not root.is_dir():
            continue
        for skill_md, text in bodies(root):
            for m in CROSS_REF.finditer(text):
                target = m.group(0).strip("`")
                seg = target.split("/", 1)[0]
                if seg in live_names or seg not in arch_names:
                    continue
                hits = [p for p in (r / ARCHIVE_DIRNAME for r in roots if r.is_dir())
                        for p in p.rglob(pathlib.PurePosixPath(target).name)
                        if seg in p.parts and p.is_file()]
                if not hits:
                    continue
                counts["ARCHIVED-XSKILL"] = counts.get("ARCHIVED-XSKILL", 0) + 1
                rows.append({"skill": skill_md.parent.name, "ref": target,
                             "verdict": "ARCHIVED-XSKILL",
                             "resolved": [rel_to_roots(p) for p in hits[:2]]})

    # Absolute-path pointers, checked against this host's filesystem. Demotions
    # keep the queue honest: template tokens (`YYYY-MM-DD`), runtime state dirs
    # (a credential file that only exists after auth) and other users' homes are
    # reported, never queued — the 2026-11-17 calibration lesson is that a
    # pointer check which over-flags is a pointer check nobody finishes.
    abs_counts = {"ABS-OK": 0, "ABS-MISSING": 0, "ABS-EXTERNAL": 0, "ABS-SKIPPED": 0,
                  "ABS-ALLOWED": 0}
    allow = {}
    if ALLOWLIST_PATH.exists():
        for line in ALLOWLIST_PATH.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "  #" not in line:
                continue
            path, reason = line.split("  #", 1)
            allow[path.strip()] = reason.strip()
    abs_rows = []
    for root in roots:
        if not root.is_dir():
            continue
        for skill_md, text in bodies(root):
            seen = set()
            for m in ABS_REF.finditer(text):
                raw = m.group(1).rstrip(".,:;)]")
                if raw in seen:
                    continue
                seen.add(raw)
                if TEMPLATE_TOKEN.search(raw):
                    abs_counts["ABS-SKIPPED"] += 1
                    continue
                # An ellipsis is prose shorthand, not a path: "absolute pointers
                # (`~/Dev/…`, `~/.hermes/skills/…`)" was queued as ABS-MISSING
                # twice per skill root before this guard (measured 2026-12-23).
                if "…" in raw or "..." in raw:
                    abs_counts["ABS-SKIPPED"] += 1
                    continue
                path = pathlib.Path(raw).expanduser()
                rel_home = raw.replace("~/", "", 1) if raw.startswith("~/") else raw
                if path.exists():
                    abs_counts["ABS-OK"] += 1
                    continue
                if rel_home.startswith(OUR_ROOTS):
                    if raw in allow:
                        abs_counts["ABS-ALLOWED"] += 1
                        continue
                    abs_counts["ABS-MISSING"] += 1
                    abs_rows.append({"skill": skill_md.parent.name, "ref": raw,
                                     "verdict": "ABS-MISSING"})
                else:
                    abs_counts["ABS-EXTERNAL"] += 1  # asset/runtime/other-user path

    if args.json:
        print(json.dumps({"counts": counts, "findings": rows, "abs_counts": abs_counts,
                          "abs_findings": abs_rows}, indent=2))
        return 0

    print("=== skill reference check (intra-skill pointers) ===")
    print(f"roots: {', '.join(str(r) for r in roots)}")
    print(f"pointers checked: {sum(counts.values())}  |  " +
          "  ".join(f"{k}={v}" for k, v in counts.items()))
    for verdict in ("MIS-SCOPED", "ARCHIVED", "DANGLING", "ARCHIVED-XSKILL"):
        hits = [r for r in rows if r["verdict"] == verdict]
        if not hits:
            continue
        print(f"\n== {verdict} ({len(hits)}) ==")
        for r in sorted(hits, key=lambda x: (x["skill"], x["ref"])):
            suffix = "  ->  " + ", ".join(r["resolved"][:2]) if r["resolved"] else ""
            print(f"  {r['skill']:<42} {r['ref']}{suffix}")
    cross = [r for r in rows if r["verdict"] == "CROSS-SKILL"]
    if cross:
        print(f"\n== CROSS-SKILL ({len(cross)}) — owner named in the same sentence, not a finding ==")
        for r in sorted(cross, key=lambda x: (x["skill"], x["ref"])):
            print(f"  {r['skill']:<42} {r['ref']}")
    print("\nMIS-SCOPED = pointer text is wrong, capability exists elsewhere (qualify the path).")
    print("CROSS-SKILL = the prose already names the owning skill; tokenizer artifact, never queued.")
    print("ARCHIVED   = only in .archive/ (label it `ARCHIVED: curator restore first`).")
    print("DANGLING   = nowhere on disk (write the file or drop the claim).")
    print("\n== absolute pointers (machine paths, checked on this host) ==")
    print("  " + "  ".join(f"{k}={v}" for k, v in abs_counts.items()))
    if abs_rows:
        print("\n== ABS-MISSING (queued) — path does not exist on this host ==")
        for r in sorted(abs_rows, key=lambda x: (x["skill"], x["ref"])):
            print(f"  {r['skill']:<42} {r['ref']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
