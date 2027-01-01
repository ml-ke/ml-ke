#!/usr/bin/env python3
"""Daily status for the HF jailbroken-model backup queue (no LLM needed)."""
import json, os, shutil, subprocess, time

AIB = "/run/media/pro-g/AI BACKUPS"
PCB = "/run/media/pro-g/PC BACKUPS"
BASE = {"AI BACKUPS": AIB, "PC BACKUPS": PCB}

def dirsize(p):
    tot = 0
    for root, _d, files in os.walk(p):
        for f in files:
            try:
                tot += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return tot

def human(n):
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or u == "TB":
            return f"{n:.1f} {u}" if u != "B" else f"{n} B"
        n /= 1024

try:
    manifest = json.load(open(os.path.join(AIB, "manifest.json")))
except Exception:
    manifest = []

def svc():
    try:
        return subprocess.run(["systemctl", "--user", "is-active", "hf-model-backup.service"],
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return "?"

lines = [f"HF model backup — {time.strftime('%Y-%m-%d %H:%M')} — service: {svc()}"]
total_done = total_size = 0
for m in manifest:
    base = BASE.get(m["drive"], AIB)
    d = os.path.join(base, "models", m["subdir"])
    sz = m.get("size_gb", 0)
    total_size += sz
    if os.path.exists(os.path.join(d, ".COMPLETE")):
        lines.append(f"  DONE    {m['subdir']}  ({sz:.0f} GB)")
        total_done += sz
    elif os.path.isdir(d):
        got = dirsize(d) / 1e9
        pct = 100 * got / sz if sz else 0
        lines.append(f"  {pct:5.1f}%  {m['subdir']}  ({got:.0f}/{sz:.0f} GB)")
        total_done += got
    else:
        lines.append(f"  queued  {m['subdir']}  ({sz:.0f} GB)")
lines.append(f"Total: {total_done/1000:.2f} / {total_size/1000:.2f} TB ({100*total_done/total_size:.1f}%)" if total_size else "")
for name, base in BASE.items():
    try:
        du = shutil.disk_usage(base)
        lines.append(f"{name}: {du.free/2**40:.2f} TiB free of {du.total/2**40:.2f}")
    except Exception:
        lines.append(f"{name}: not mounted")
qlog = os.path.join(AIB, "logs", "queue.log")
if os.path.exists(qlog):
    lines.append("queue.log tail: " + " | ".join(open(qlog, errors="ignore").read().splitlines()[-2:]))
print("\n".join(l for l in lines if l))
