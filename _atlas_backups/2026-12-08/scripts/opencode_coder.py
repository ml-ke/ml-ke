#!/usr/bin/env python3
"""
opencode_coder.py — Run OpenCode on DeepSeek (the main key) with fallbacks.

Division of labor (Hermes/ATLAS architecture):
  - DeepSeek = planner, orchestrator, minor tasks, report writing (and the default
    OpenCode coding model too, on the same paid key)
  - OpenCode = external coding worker (heavy code implementation/refactoring)

Default model is MAIN_MODEL (env OPENCODE_CODER_MODEL, else deepseek/deepseek-flash) —
a real provider key that answers, no Zen free-tier probe before every run.

This wrapper:
  1. Runs `opencode run <prompt>` on MAIN_MODEL (workdir set via cwd — 2.x has no --dir)
  2. On failure (quota/key/model), tries the next model in PAID_FALLBACK
  3. --free: explicitly probe the Zen free tier instead (opencode_model_picker.py);
     only useful when an OpenCode Console API key is valid.

Usage:
  python3 opencode_coder.py "Implement X in repo Y" [--dir /path] [--file a.py -f b.py] [--json]
  python3 opencode_coder.py "Fix the bug in auth.py" --dir ~/Dev/project --file auth.py
  python3 opencode_coder.py --smoke           # self-test: one live call on MAIN_MODEL
  python3 opencode_coder.py "..." --free      # probe/use Zen free models instead
  python3 opencode_coder.py "..." --model <id>  # force one model, no probing

Returns: opencode stdout (or JSON events with --json). Exit 0 on success.
"""
import json
import os
import subprocess
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PICKER = os.path.join(SCRIPT_DIR, "opencode_model_picker.py")
CACHE = os.path.join(SCRIPT_DIR, ".opencode_models_cache")
CACHE_TTL = 3600 * 6  # 6 hours

# Preference order: best coding quality first. RE-TESTED live 2026-12-04 on @opencode/cli 2.4.4.
# Free-tier ids are renamed between major versions — refresh from `opencode models | grep -- -free$`
# after any opencode upgrade. Unknown ids here are harmless: find_working_models() orders by
# preference but keeps every model the picker actually verified live.
PREFERRED = [
    "opencode/mimo-v2.6-flash-free",
    "opencode/deepseek-v4.1-flash-free",
    "opencode/nemotron-3.5-lightning-free",
    "opencode/hy4-flash-free",
    "opencode/flint-40b-free",
    "opencode/iceman-free",
    "opencode/seaglass-alpha-free",
    "opencode/tidepool-alpha-free",
]

FAILURE_HINTS = [
    "Model is disabled",
    "No payment method",
    "This API key has expired",
    "model not found",
    "invalid model",
    "Insufficient quota",
    "rate limit",
    "429",
    "401",
    "402",
]

# Paid ids on the user's OWN provider key (config opencode.json) — used only when the
# whole Zen free tier is unreachable, which in practice means the Console key expired.
PAID_FALLBACK = [
    "deepseek/deepseek-flash",
    "deepseek/deepseek-v4-pro",
]

# Primary model. DeepSeek (paid, own key) is the main provider by explicit user decision —
# do not route coding work to Zen unless --free is passed.
MAIN_MODEL = os.environ.get("OPENCODE_CODER_MODEL", "deepseek/deepseek-flash")


def load_cache():
    if not os.path.exists(CACHE):
        return None
    age = time.time() - os.path.getmtime(CACHE)
    if age > CACHE_TTL:
        return None
    try:
        with open(CACHE) as f:
            return [l.strip() for l in f if l.strip()]
    except Exception:
        return None


def save_cache(models):
    try:
        with open(CACHE, "w") as f:
            f.write("\n".join(models))
    except Exception:
        pass


def find_working_models(force_fresh=False):
    if not force_fresh:
        cached = load_cache()
        if cached:
            return cached
    # Probe fresh
    try:
        r = subprocess.run(
            [sys.executable, PICKER, "--quick", "--json"],
            capture_output=True, text=True, timeout=400,
        )
        data = json.loads(r.stdout)
        working = data.get("working", [])
        # Reorder by preference
        ordered = [m for m in PREFERRED if m in working] + [m for m in working if m not in PREFERRED]
        save_cache(ordered)
        return ordered
    except Exception:
        return []


def with_paid_fallback(models):
    """When no Zen free model answers, fall back to the user's own provider key.

    Every Zen free model fails at once (1s each) when the OpenCode Console key expires —
    that is a dead credential, not nine dead models. The paid ids here ride the key already
    in ~/.config/opencode/opencode.json. Set OPENCODE_CODER_NO_PAID=1 to forbid spending.
    """
    if models or os.environ.get("OPENCODE_CODER_NO_PAID"):
        return models
    print(
        "[opencode_coder] no free Zen model answered (expired Zen key?) — falling back to paid "
        f"{', '.join(PAID_FALLBACK)}; set OPENCODE_CODER_NO_PAID=1 to disable",
        file=sys.stderr,
    )
    return list(PAID_FALLBACK)


def run_opencode(prompt, model, workdir, files, extra_args):
    # @opencode/cli 2.x dropped the --dir flag from `run`: set the directory via cwd instead,
    # otherwise the whole invocation dies with "Unrecognized flag: --dir".
    cmd = ["opencode", "run", prompt, "--model", model]
    for f in files:
        cmd += ["-f", f]
    cmd += extra_args
    print(f"[opencode_coder] using {model} in {workdir or os.getcwd()}", file=sys.stderr)
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=900, cwd=workdir or None)
        return r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired:
        return 124, "", "TIMEOUT"


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        sys.exit(2)

    if "--smoke" in args:
        # One real call on the main model — no Zen probe, no cache.
        code, out, err = run_opencode("Respond with exactly: MODEL_OK", MAIN_MODEL, None, [], [])
        if "MODEL_OK" in (out or ""):
            print("SMOKE_OK", MAIN_MODEL)
            sys.exit(0)
        sys.stderr.write((out or "") + (err or ""))
        print("SMOKE_FAIL", MAIN_MODEL)
        sys.exit(1)

    # Parse flags
    workdir = None
    files = []
    extra = []
    prompt_parts = []
    force_fresh = False
    want_free = False
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--dir" and i + 1 < len(args):
            workdir = args[i + 1]; i += 2; continue
        if a == "--file" and i + 1 < len(args):
            files.append(args[i + 1]); i += 2; continue
        if a == "--json":
            extra.append("--format"); extra.append("json"); i += 1; continue
        if a == "--fresh":
            force_fresh = True; i += 1; continue
        if a == "--free":
            want_free = True; i += 1; continue
        if a == "--model" and i + 1 < len(args):
            # force specific model
            models = [args[i + 1]]; i += 2
            prompt_parts.extend([])
            # mark forced — handled below
            _FORCED = [args[i - 1]]
            continue
        prompt_parts.append(a)
        i += 1

    prompt = " ".join(prompt_parts)
    if not prompt:
        print("ERROR: no prompt given", file=sys.stderr)
        sys.exit(2)

    # Resolve model list (forced or discovered)
    forced = None
    if "--model" in args:
        idx = args.index("--model")
        forced = args[idx + 1] if idx + 1 < len(args) else None

    if forced:
        models = [forced]
    elif want_free:
        models = with_paid_fallback(find_working_models(force_fresh=True))
        if not models:
            print("ERROR: no working free models found", file=sys.stderr)
            sys.exit(1)
    else:
        # DeepSeek on the user's own key is the main path: no Zen probe, no dead-key latency.
        models = [MAIN_MODEL] + [m for m in PAID_FALLBACK if m != MAIN_MODEL]

    # Try each model in order until success
    last_out = ""
    for model in models:
        code, out, err = run_opencode(prompt, model, workdir, files, extra)
        combined = (out or "") + (err or "")
        failed = code != 0 or any(h.lower() in combined.lower() for h in FAILURE_HINTS)
        if not failed:
            sys.stdout.write(out)
            sys.exit(0)
        last_out = combined
        # model failed — remove from cache so next run skips it
        cached = load_cache()
        if cached and model in cached:
            cached.remove(model)
            save_cache(cached)
        print(f"[opencode_coder] {model} failed ({code}); trying next...", file=sys.stderr)

    sys.stderr.write(last_out)
    print("ERROR: all models failed", file=sys.stderr)
    sys.exit(1)


if __name__ == "__main__":
    main()
