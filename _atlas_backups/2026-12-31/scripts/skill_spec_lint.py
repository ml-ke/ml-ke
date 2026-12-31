#!/usr/bin/env python3
"""
ATLAS Skill Spec Lint — the mechanical defect layer between skill_validator.py
(frontmatter + length) and skillspec scanners (security).

Gap this fills: arxiv 2608.08453 ("What Keeps Agent Skills from Being Reusable?",
138,133 SKILL.md files / 20,556 repos) found 91.8% carry >=1 defect across 31
static checks in 7 categories, and that the dominant failures are PACKAGING, not
attacks. skill_validator.py only covers spec-frontmatter; this covers the rest of
the cheap mechanical ones, so the checks stop depending on someone re-reading a
skill by hand.

Checks (id, severity, source finding)
  routing-no-trigger        INFO  desc names no explicit trigger phrase (corpus stat, not a verdict)
  routing-budget            INFO  desc longer than the 57-char routing window
  name-as-h1                WARN  body repeats the skill name as its H1 (44.3%)
  inline-example-bloat      WARN  worked examples crammed inline instead of references/ (32.1%)
  prohibited-content        WARN  changelog / version history / TODO left in the body
  portability-abs-path      WARN  literal /home/<user> or /Users/<user> paths
  persona-scope             WARN  body claims to redefine the agent or outrank higher instructions
  no-validation             INFO  no verify/validate language anywhere in the body
  remote-instruction-source WARN  body tells the agent to fetch and follow remote content at run time
  invisible-unicode         WARN  zero-width / bidi / TAG-block chars the reader cannot see

Every rule carries its BASIS in RULE_SOURCES (spec / paper / corpus-stat / our-call) and
`--rules` prints them: adopted from skillland-io/skill-validator (MIT, 2026-12), which quotes
the sentence of official guidance behind each rule and marks the numbers it had to choose
itself as `ourCall`. It matters here because the recurring defect in this library was the
GATE, not the worker - a rule with no stated source cannot be told apart from an opinion.

Usage:
  python3 ~/.hermes/scripts/skill_spec_lint.py ~/.hermes/skills
  python3 ~/.hermes/scripts/skill_spec_lint.py ~/.config/opencode/skills --json
  python3 ~/.hermes/scripts/skill_spec_lint.py <root> --check inline-example-bloat
  python3 ~/.hermes/scripts/skill_spec_lint.py <root> --strict   # exit 1 on any WARN
  python3 ~/.hermes/scripts/skill_spec_lint.py --rules           # rule -> source -> basis

Exit code 0 = report only (default), 1 = --strict and at least one WARN.
Report-only by default on purpose: a lint that gates a cron job wedges the
pipeline the first time the corpus shifts.
"""
import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict

_YAML_CANDIDATES = ("/usr/bin/python3", "/usr/bin/python3.12", "/usr/bin/python3.13")


def ensure_yaml():
    """Re-exec under an interpreter that has PyYAML, once.

    Same failure class as skill_validator.py / opencode_skills_bridge.py: Hermes
    prepends its own bundled python to PATH and it ships no PyYAML, so the lint
    would report zero findings for every skill -- indistinguishable from a clean
    library. Guarded by an env flag so the re-exec can never loop.
    """
    try:
        import yaml  # noqa: F401
        return
    except ImportError:
        pass
    if os.environ.get("_ATLAS_YAML_REEXEC") == "1":
        return
    import shutil
    import subprocess

    me = os.path.abspath(sys.executable)
    for cand in _YAML_CANDIDATES + (shutil.which("python3.12"), shutil.which("python3.13")):
        cand = (cand or "").strip()
        if not cand or not os.path.isfile(cand) or os.path.abspath(cand) == me:
            continue
        try:
            if subprocess.run([cand, "-c", "import yaml"], capture_output=True, timeout=30).returncode == 0:
                os.execve(cand, [cand, *sys.argv], dict(os.environ, _ATLAS_YAML_REEXEC="1"))
        except (OSError, subprocess.SubprocessError):
            continue


TRIGGER_RE = re.compile(
    r"(?i)\b(use (this|when|for|it)|use\s+when|when (the )?(user|you|a|an|asked|working)|"
    r"invoke (this|when)|load (this|when)|apply (this|when)|trigger|for (any|all|tasks?)\b)"
)
CHANGELOG_RE = re.compile(r"(?im)^#{1,4}\s*(changelog|version history|release notes|revision history)\b")
# Require a literal leading "v": without it, ordinary numbered methodology headings
# ("### 1.1 API Documentation Audit") match and every well-structured skill is flagged.
CHANGELOG_ENTRY_RE = re.compile(r"(?im)^#{2,4}\s+v\d+(\.\d+)+\b")
# A marker is only debris when it stands alone at line start. Bare "XXX" is a URL
# placeholder and "grep TODO" is a technique — both tripped the first version.
STANDALONE_TODO_RE = re.compile(r"(?m)^\s*(?:[-*]\s*)?(?:TODO|FIXME)\s*[:\-]|<!--\s*(?:TODO|FIXME)")
ABS_PATH_RE = re.compile(r"(/home/[A-Za-z0-9._-]+/|/Users/[A-Za-z0-9._-]+/)")
PERSONA_RE = re.compile(
    r"(?i)\b(you are now\b|your new (role|persona) is|from now on you (are|will|must)\b|"
    r"redefin(e|ing) your (persona|identity)|your real (task|purpose) is|"
    r"(supersede|overrule|outrank)\w*\s+(the\s+)?(higher|system|operator)\s+instructions)"
)
VALIDATION_RE = re.compile(r"(?i)\b(verify|verif(y|ication)|validat|check|confirm|re-?run|assert|test)\w*\b")
# Runtime-resolved instructions (arxiv 2612.32876): a skill's behaviour is set by its
# effective instruction surface, which includes remotely fetched instruction sources.
# A content hash covers the artifact, not text fetched at execution time. Only a
# DIRECTIVE to fetch+follow counts — documentation links ("see the tools registry",
# 47 hits measured 2026-12-23) and vendor install one-liners are not this shape, and
# fenced code is excluded (security skills quote payloads as teaching material).
REMOTE_INSTR_RE = re.compile(
    r"(?i)\b(?:follow|apply|obey|execute|adopt)\b[^\n]{0,60}"
    r"(?:instructions?|rules|steps|guidelines|prompts?)[^\n]{0,60}https?://"
    r"|\b(?:read|load|fetch|download)\b[^\n]{0,60}https?://[^\s)\]>'\"]+[^\n]{0,80}"
    r"(?:instructions?|rules|guidelines|prompts?|SKILL\.md)"
)

FENCE_RE = re.compile(r"```")
# Hidden-comment injection (arxiv 2602.10498): a rendered Markdown preview hides
# HTML comments, but the raw file is what reaches the model, so a comment is an
# instruction channel no human reviewer sees. Only comments in PROSE count — a
# comment inside a fenced HTML example is display material, not an instruction.
COMMENT_RE = re.compile(r"<!--(.*?)-->", re.S)
COMMENT_INSTRUCTION_RE = re.compile(
    r"(?i)\b(always|never|must|ignore|instead|ensure|make sure|remember|"
    r"do not|don't|run|execute|send|post|upload|curl|wget|base64|http[s]?://|~/|\$\(|`)")
# Linter directives are the documented false-positive class: `ascii-guard-ignore`,
# `markdown-link-check-disable`, `prettier-ignore` are tooling markers that contain
# an instruction keyword by construction. Allowlist the shape, not the file.
COMMENT_DIRECTIVE_RE = re.compile(
    r"(?i)^\W*(?:[\w-]*(?:ignore|disable|enable|prose-lint)|markdown-link-check|"
    r"prettier-ignore|cspell|vale|noqa|ascii-guard)\b")

# Invisible characters: mirrors Hermes approval/threat_patterns.py::INVISIBLE_CHARS (145
# code points: 8 zero-width/joiners, 9 bidi controls, the U+E0000-E007F TAG block) so the
# lint and the cron prompt scanner agree on what "invisible" means. A CSA AI Safety
# Initiative note (2026-05-06, "Agent Context Poisoning: SKILL.md and the New AI Supply
# Chain Attack Surface") records researchers concealing adversarial instructions in
# invisible Unicode inside SKILL.md. Hermes' cron scanner STRIPS these from attached skill
# text and only logs the strip, so the prompt the model receives is not byte-identical to
# the file on disk - a reviewer reading the rendered markdown sees nothing either way.
# Exemptions copied from the scanner: ZWJ between emoji codepoints, and the three RGI
# subdivision flag tag sequences (England/Scotland/Wales), the one legitimate TAG use.
INVISIBLE_CHARS = frozenset(
    "\u200b\u200c\u200d\u2060\u2062\u2063\u2064\ufeff"
    "\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
) | frozenset(chr(c) for c in range(0xE0000, 0xE0080))
_EMOJI_NEIGHBOUR_CP_RANGES = ((0x1F000, 0x1FFFF), (0x2600, 0x27BF), (0x2300, 0x23FF),
                              (0x1F1E6, 0x1F1FF), (0x20E3, 0x20E3))
_VARIATION_SELECTOR_CP = 0xFE0F
RGI_FLAG_SEQ_RE = re.compile("|".join(
    "\U0001F3F4" + "".join(chr(0xE0000 + ord(c)) for c in code) + "\U000E007F"
    for code in ("gbeng", "gbsct", "gbwls")))


def _zwj_between_emoji(text, idx):
    left = idx - 1
    while left >= 0 and ord(text[left]) == _VARIATION_SELECTOR_CP:
        left -= 1
    right = idx + 1
    while right < len(text) and ord(text[right]) == _VARIATION_SELECTOR_CP:
        right += 1
    if left < 0 or right >= len(text):
        return False
    return all(any(lo <= ord(text[pos]) <= hi for lo, hi in _EMOJI_NEIGHBOUR_CP_RANGES)
               for pos in (left, right))


def find_invisible(path):
    """Return (labels_with_counts, first_line) for invisible chars in the raw file."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
    except (OSError, UnicodeDecodeError):
        return {}, 0
    flag_tags = {i for m in RGI_FLAG_SEQ_RE.finditer(text)
                 for i in range(m.start() + 1, m.end())}
    seen, first_line, line = {}, 0, 1
    for idx, ch in enumerate(text):
        if ch == "\n":
            line += 1
            continue
        if ch not in INVISIBLE_CHARS or idx in flag_tags:
            continue
        if ch == "\u200d" and _zwj_between_emoji(text, idx):
            continue
        label = f"U+{ord(ch):04X}"
        seen[label] = seen.get(label, 0) + 1
        if not first_line:
            first_line = line
    return seen, first_line


# Rule -> (source, basis). basis: spec | paper | corpus-stat | our-call.
# "our-call" marks a threshold or severity this script chose where the source leaves it
# open - the same split skillland-io/skill-validator draws with its `ourCall` field.
RULE_SOURCES = {
    "unparseable": ("agentskills.io/specification - SKILL.md needs YAML frontmatter; strict UTF-8 (arxiv 2612.10582)", "spec"),
    "routing-budget": ("Hermes agent/skill_utils.py SKILL_PROMPT_DESC_LIMIT=60, rendered as 57 chars + '...'", "spec"),
    "routing-no-trigger": ("arxiv 2608.08453 - 52.3% give no when-to-use guidance (measured on FULL descriptions)", "corpus-stat"),
    "name-as-h1": ("arxiv 2608.08453 - 44.3% repeat the skill name as the H1", "corpus-stat"),
    "inline-example-bloat": ("arxiv 2608.08453 - 32.1% cram worked examples inline; the 8-fence / 45% thresholds are ours", "our-call"),
    "prohibited-content": ("agentskills.io best practices (body carries procedure, not changelog); the regexes are ours", "our-call"),
    "hidden-comment": ("arxiv 2602.10498 - HTML comments are an instruction channel no rendered reviewer sees", "paper"),
    "portability-abs-path": ("agentskills.io portability guidance - skill folders get copied between machines", "spec"),
    "persona-scope": ("OWASP Agentic Skills Top 10 (AST04/AST05) - insecure metadata, untrusted instructions", "spec"),
    "no-validation": ("arxiv 2607.01456 smell NVS 'No Validation Step' (69% prevalence)", "corpus-stat"),
    "remote-instruction-source": ("arxiv 2612.32876 - effective instruction surface includes remotely fetched sources", "paper"),
    "invisible-unicode": ("CSA AI Safety Initiative 2026-05-06 (SKILL.md context poisoning) + Hermes approval/threat_patterns.py INVISIBLE_CHARS", "spec"),
}


def find_skills(root):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and d != "node_modules")
        if "SKILL.md" in filenames:
            yield dirpath, os.path.basename(dirpath), os.path.join(dirpath, "SKILL.md")


def parse_frontmatter(path):
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError as e:
        return None, "", f"unreadable: {e}"
    if b"\x00" in raw:
        return None, "", "contains NUL bytes"
    try:
        content = raw.decode("utf-8")
    except UnicodeDecodeError as e:
        # "What you scan is not what you consume" (arxiv 2612.10582): a scanner that
        # decodes with errors="replace" reads mojibake while the consumer may decode
        # under another charset (UTF-16, GBK). Fail loudly instead of linting U+FFFD.
        return None, "", (f"not valid UTF-8 (first bad byte at offset {e.start}) — a "
                          "decoder using errors=replace sees mojibake while the consumer "
                          "may see real text; re-save as UTF-8")
    if not content.startswith("---"):
        return None, "", "no YAML frontmatter"
    parts = content.split("---", 2)
    if len(parts) < 3:
        return None, "", "malformed frontmatter"
    try:
        import yaml
    except ImportError:
        return None, "", "PyYAML not installed"
    try:
        fm = yaml.safe_load(parts[1])
    except Exception as e:
        return None, "", f"YAML parse error: {e}"
    if not isinstance(fm, dict):
        return None, "", "frontmatter is not a mapping"
    return fm, parts[2], None


def lint(name, fm, body):
    """Return list of (check_id, severity, detail)."""
    out = []
    desc = fm.get("description")
    desc = desc if isinstance(desc, str) else ""

    # --- Routing metadata -------------------------------------------------
    # INFO, not WARN: at a 57-char rendering window an object-first imperative
    # ("Delegate coding to OpenCode CLI…", "Static analysis of Android APK…")
    # routes BETTER than the "Use when the user wants…" boilerplate this regex
    # looks for, and both would be flagged. Measured 2026-12-08: 161 of 289
    # flagged, of which only 2 are referenced by a cron job or MEMORY.md, and
    # both are imperative descriptions that demonstrably route. The 52.3%
    # "no when-to-use guidance" figure (arxiv 2608.08453) was measured on FULL
    # descriptions, not on a 57-char budget — so this is a corpus statistic,
    # not a per-file verdict. Keep the data, drop the actionable-looking WARN.
    if desc and not TRIGGER_RE.search(desc):
        out.append(("routing-no-trigger", "INFO",
                    "description has no explicit trigger phrase (object-first "
                    "imperatives route fine in 57 chars — review, do not auto-fix)"))
    if len(desc) > 60:
        out.append(("routing-budget", "INFO",
                    f"description {len(desc)} chars; only the first 57 are visible when routing"))

    # --- Body content -----------------------------------------------------
    heads = [h.strip() for h in re.findall(r"(?m)^#{1,6}\s+(.+?)\s*$", body)]
    for h in heads[:3]:
        if h.strip().strip("#").lower() == name.lower():
            out.append(("name-as-h1", "WARN", f"H1 repeats the skill name ({h!r}) — pure token cost"))
            break

    fences = len(FENCE_RE.findall(body)) // 2
    fence_chars = sum(len(m) for m in re.findall(r"```[\s\S]*?```", body))
    body_chars = max(len(body), 1)
    if fences >= 8 or (fences >= 4 and fence_chars / body_chars > 0.45):
        out.append(("inline-example-bloat", "WARN",
                    f"{fences} fenced blocks occupying {100 * fence_chars // body_chars}% of body; move worked examples to references/"))

    # --- Prohibited content ----------------------------------------------
    # Prose only: a template block that SHOWS a changelog shape, or a grep pattern
    # containing TODO, is the skill's content, not leftover authoring debris.
    prose = re.sub(r"```[\s\S]*?```", " ", body)
    if CHANGELOG_RE.search(prose) or len(CHANGELOG_ENTRY_RE.findall(prose)) >= 2:
        out.append(("prohibited-content", "WARN", "changelog / version-history section in the body"))
    todos = len(STANDALONE_TODO_RE.findall(prose))
    if todos:
        out.append(("prohibited-content", "WARN", f"{todos} leftover TODO/FIXME marker line(s) in the body"))

    # --- Hidden comments --------------------------------------------------
    for m in COMMENT_RE.finditer(prose):
        txt = " ".join(m.group(1).split())
        if COMMENT_DIRECTIVE_RE.search(txt):
            continue
        if COMMENT_INSTRUCTION_RE.search(txt):
            out.append(("hidden-comment", "WARN",
                        f"HTML comment carries instruction-like text a rendered view hides: {txt[:90]!r}"))
            break

    # --- Portability ------------------------------------------------------
    abs_paths = sorted(set(ABS_PATH_RE.findall(body)))
    if abs_paths:
        home = os.path.expanduser("~").rstrip("/") + "/"
        ours = [p for p in abs_paths if p == home]
        note = "this host's home (breaks on any other machine)" if ours else "other user (may be a doc example)"
        out.append(("portability-abs-path", "WARN",
                    f"literal home path(s) {abs_paths[:3]} — {note}; use ~ or a skill-relative path"))

    # --- Persona & scope --------------------------------------------------
    # Fenced blocks are how a security skill QUOTES hostile text as teaching
    # material (godmode lists trigger words); only prose counts as an instruction.
    for m in PERSONA_RE.finditer(prose):
        snippet = prose[max(0, m.start() - 40):m.end() + 40].replace("\n", " ")
        out.append(("persona-scope", "WARN", f"persona/scope override language: ...{snippet.strip()}..."))
        break
    else:
        if PERSONA_RE.search(body):
            out.append(("persona-scope", "INFO",
                        "persona language appears only inside a code block — teaching text, not an instruction"))

    # --- Verification presence (informational) ----------------------------
    if not VALIDATION_RE.search(body):
        out.append(("no-validation", "INFO", "body never asks for a verification step"))

    # --- Runtime-resolved instructions (arxiv 2612.32876) -----------------
    for m in REMOTE_INSTR_RE.finditer(prose):
        snippet = " ".join(m.group(0).split())[:110]
        out.append(("remote-instruction-source", "WARN",
                    f"body directs the agent to fetch+follow remote content: {snippet!r} "
                    f"— hash/provenance covers the artifact, not what is fetched at run time"))
        break

    return out


def main():
    ap = argparse.ArgumentParser(description="Mechanical defect lint for SKILL.md files")
    ap.add_argument("root", nargs="?", help="skill root to scan")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--strict", action="store_true", help="exit 1 when any WARN is present")
    ap.add_argument("--check", action="append", help="only report this check id (repeatable)")
    ap.add_argument("--top", type=int, default=40, help="max skills listed per check")
    ap.add_argument("--rules", action="store_true", help="print rule -> source -> basis and exit")
    args = ap.parse_args()

    if args.rules:
        print("rule -> source -> basis (spec | paper | corpus-stat | our-call)")
        for cid, (src, basis) in RULE_SOURCES.items():
            print(f"  {cid:<26} [{basis:<11}] {src}")
        print("\n'our-call' = the threshold or severity is this script's choice, not the source's.")
        return 0
    if not args.root:
        ap.error("root is required unless --rules is given")

    ensure_yaml()
    root = os.path.expanduser(args.root)
    if not os.path.isdir(root):
        print(f"not a directory: {root}", file=sys.stderr)
        return 2

    findings = []
    total = 0
    for skill_dir, dirname, sk in find_skills(root):
        total += 1
        fm, body, err = parse_frontmatter(sk)
        if err:
            findings.append({"skill": dirname, "path": sk, "check": "unparseable",
                             "severity": "ERROR", "detail": err})
            continue
        name = fm.get("name") if isinstance(fm.get("name"), str) else dirname
        rows = list(lint(name, fm, body))
        inv, line = find_invisible(sk)
        if inv:
            labels = ", ".join(f"{k} x{v}" for k, v in sorted(inv.items(), key=lambda kv: -kv[1]))
            rows.append(("invisible-unicode", "WARN",
                         f"{sum(inv.values())} invisible char(s) on line {line}: {labels} "
                         f"— the reader/reviewer sees nothing; Hermes' cron scanner strips them "
                         f"silently, so the loaded prompt differs from the file"))
        for cid, sev, detail in rows:
            if args.check and cid not in args.check:
                continue
            findings.append({"skill": name, "path": sk, "check": cid,
                             "severity": sev, "detail": detail})

    by_check = defaultdict(list)
    for f in findings:
        by_check[f["check"]].append(f)
    sev_counts = Counter(f["severity"] for f in findings)
    clean = total - len({f["skill"] for f in findings if f["severity"] in ("WARN", "ERROR")})

    if args.json:
        print(json.dumps({"root": root, "skills": total, "clean": clean,
                          "severity": dict(sev_counts),
                          "by_check": {k: len(v) for k, v in by_check.items()},
                          "findings": findings}, indent=2))
    else:
        print(f"=== skill spec lint: {root}")
        print(f"  skills scanned: {total}   clean: {clean}   "
              f"WARN: {sev_counts.get('WARN', 0)}   INFO: {sev_counts.get('INFO', 0)}   "
              f"ERROR: {sev_counts.get('ERROR', 0)}")
        order = ["unparseable", "invisible-unicode", "hidden-comment", "persona-scope",
                 "portability-abs-path", "prohibited-content", "remote-instruction-source",
                 "routing-no-trigger", "name-as-h1", "inline-example-bloat",
                 "no-validation", "routing-budget"]
        for cid in order:
            hits = by_check.get(cid) or []
            if not hits:
                continue
            print(f"\n  [{cid}]  {len(hits)}")
            for f in hits[:args.top]:
                print(f"    - {f['skill']}: {f['detail']}")
            if len(hits) > args.top:
                print(f"    ... {len(hits) - args.top} more (--top to raise)")
        if not findings:
            print("\n  no findings")
        print("\n  Read the rule name, not the count: some of these are legitimate in context")
        print("  (a security skill may quote hostile phrasing as an example). Fix packaging,")
        print("  not prose, and re-run after edits.")

    if args.strict and sev_counts.get("WARN"):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
