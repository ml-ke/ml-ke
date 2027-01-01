# Long-running model backup queues (multi-TB, days–weeks)

Design: manifest -> systemd user service -> sequential resumable `hf download` per model -> Telegram pings -> daily status cron.

## 1. Plan capacity first

- Sum per-build sizes from the Hub API (`?blobs=true`, sum `siblings[].size`), split across drives so each stays <= ~85% full, and record the plan in `<drive>/manifest.json` (subdir, repo, revision sha, size_gb, drive, params).
- Distinguish *download size* from *runtime VRAM*: 500 GB+ FP8 builds cannot run on a workstation; the backup is an archive.
- Budget from the measured `hf` rate (8 workers), not a single-stream curl probe; quote the ETA to the user.
- Queue ascending by size so finished models accumulate early and the pipeline is validated on the cheapest model first.
- Check the target drive is genuinely empty before changing its filesystem; keep the partition label so automount paths stay stable.

## 2. systemd user unit

```ini
# ~/.config/systemd/user/hf-model-backup.service
[Unit]
Description=HF model backup queue
After=network-online.target
Wants=network-online.target

[Service]
Type=oneshot
ExecStart=/home/<user>/.local/bin/hf-backup-queue.sh
Restart=on-failure
RestartSec=120
TimeoutStartSec=infinity
Nice=10

[Install]
WantedBy=default.target
```

`systemctl --user daemon-reload && systemctl --user enable --now hf-model-backup.service`
Enable linger for the user (`loginctl enable-linger <user>`, needs admin) — without it the user manager stops at logout and takes the download with it.

Restart after editing the script: `systemctl --user restart --no-block <unit>` (a blocking restart waits for the oneshot to exit and the tool call times out). `hf download` resumes from the `.incomplete` files in `<dest>/.cache/huggingface/download/`.

## 3. Queue script shape

```bash
dl(){  # drive repo sha subdir
  local base="$1" repo="$2" sha="$3" sub="$4"
  local dest="$base/models/$sub"
  ensure_mount "$base" "$dev" || return 1     # udisksctl mount -b $dev, poll `mountpoint -q`
  [ -f "$dest/.COMPLETE" ] && return 0
  mkdir -p "$dest" "$base/logs"
  for attempt in 1 2; do
    HF_HOME="$base/.hf_home" hf download "$repo" --revision "$sha" \
        --local-dir "$dest" --max-workers 8 >> "$base/logs/<sub>.log" 2>&1 && {
      sync; touch "$dest/.COMPLETE"; hermes send --to telegram "HF backup: DONE $repo"; return 0; }
    sleep 30
  done
  hermes send --to telegram "HF backup: FAILED $repo"
}
```

- Keep `HF_HOME` on the same drive as `--local-dir` (avoids filling `/` with xet chunks).
- `du` on the destination is the progress signal; exFAT `du` lags — sample over >=60 s before calling a download stalled.
- Log DONE/FAIL lines to `<drive>/logs/queue.log` with ISO timestamps.
- Edit the script while it is NOT running, or restart the unit afterwards: bash reads a running script incrementally, so rewriting it mid-run can corrupt execution.

## 4. Daily status cron (script-only)

Create with the cron tool: `no_agent=true`, `script=<name>.py` under `~/.hermes/scripts/`, `deliver=telegram`, e.g. `every day at 8:35am`. The script prints: service state, per-model done/% from `manifest.json` vs directory size, free space per drive, last two `queue.log` lines. In no_agent mode stdout is delivered verbatim and empty stdout sends nothing.

## 5. Mirror/fork after the local copy

`hf repos duplicate <src> <ns>/<name> --private --exist-ok` is server-side (no local bandwidth; LFS may copy in the background, `files_copy_pending`). It needs a write token: `hf auth whoami` must show logged in, or `HF_TOKEN=hf_...` in the env file. A Hub MCP OAuth credential has read-only scopes (`openid profile read-mcp read-repos`) and cannot create repos; the MCP `hf_whoami` tool prints account + granted scopes + expiry. `hf auth login` (device flow) drops a usable OAuth token in `~/.cache/huggingface/token`, which `hf` picks up automatically.

### Quota math — a fork is NOT free storage

HF counts storage per account = large files (Xet) in your repos + git, same as an upload; the server-side
copy only saves your bandwidth. Plan tiers: Free = ~100 GB private hard cap, ~1 TB public best-effort;
PRO = 10 TB public + 1 TB private (add-ons per TB). Observed failure modes: `403 Private storage limit
reached` when the private cap is hit, and an account quota alert once the public total crosses 1 TB.

So budget before duplicating:
- Sum the chosen builds; if they exceed the quota, keep only the smallest/most valuable mirrors (e.g. the
  <=150 GB models) and leave multi-TB repos to the local drives — they are the real independent copy.
- Check per-repo results rather than trusting the loop: `duplicate` succeeds per repo and fails per repo;
  verify each mirror's file list and that its largest shard answers HEAD with the expected size.
- To trim: `hf repos delete <repo> --type model --yes` (no `--yes` ⇒ aborts at the prompt), then confirm the
  API URL returns 404 and recompute usage. Deletion is fast — the original repo stays public, so a mirror can
  be re-duplicated server-side in one command whenever quota allows.
- Keep a tiny public index repo (README table + `manifest.json` with repo id, revision sha, size, mirror
  status, and the restore commands) via `hf upload <ns>/<index> <folder> .` when the weights can't be mirrored.
- Options to state to the user when quota is the binding limit: stay within quota (mirror the small ones),
  upgrade (PRO 10 TB public / 1 TB private), or other hosts (ModelScope, B2/R2) — which need an upload, i.e.
  the same multi-day bandwidth problem.
