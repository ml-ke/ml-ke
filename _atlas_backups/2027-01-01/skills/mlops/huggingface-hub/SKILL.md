---
name: huggingface-hub
description: "HuggingFace hf CLI: search/download/upload models, datasets."
version: 1.0.0
author: Hugging Face
license: MIT
tags: [huggingface, hf, models, datasets, hub, mlops]
platforms: [linux, macos, windows]
---

# Hugging Face CLI (`hf`) Reference Guide

The `hf` command is the modern command-line interface for interacting with the Hugging Face Hub, providing tools to manage repositories, models, datasets, and Spaces.

> **IMPORTANT:** The `hf` command replaces the now deprecated `huggingface-cli` command.

## Quick Start
*   **Installation:** `curl -LsSf https://hf.co/cli/install.sh | bash -s`
*   **Help:** Use `hf --help` to view all available functions and real-world examples.
*   **Authentication:** Recommended via `HF_TOKEN` environment variable or the `--token` flag.

---

## Core Commands

### General Operations
*   `hf download REPO_ID`: Download files from the Hub.
*   `hf upload REPO_ID`: Upload files/folders (recommended for single-commit).
*   `hf upload-large-folder REPO_ID LOCAL_PATH`: Recommended for resumable uploads of large directories.
*   `hf sync`: Sync files between a local directory and a bucket.
*   `hf env` / `hf version`: View environment and version details.

### Authentication (`hf auth`)
*   `login` / `logout`: Manage sessions using tokens from [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
*   `list` / `switch`: Manage and toggle between multiple stored access tokens.
*   `whoami`: Identify the currently logged-in account.

### Repository Management (`hf repos`)
*   `create` / `delete`: Create or permanently remove repositories.
*   `duplicate`: Clone a model, dataset, or Space to a new ID.
*   `move`: Transfer a repository between namespaces.
*   `branch` / `tag`: Manage Git-like references.
*   `delete-files`: Remove specific files using patterns.

---

## Specialized Hub Interactions

### Datasets & Models
*   **Datasets:** `hf datasets list`, `info`, and `parquet` (list parquet URLs).
*   **SQL Queries:** `hf datasets sql SQL` — Execute raw SQL via DuckDB against dataset parquet URLs.
*   **Models:** `hf models list` and `info`.
*   **Papers:** `hf papers list` — View daily papers.

### Discussions & Pull Requests (`hf discussions`)
*   Manage the lifecycle of Hub contributions: `list`, `create`, `info`, `comment`, `close`, `reopen`, and `rename`.
*   `diff`: View changes in a PR.
*   `merge`: Finalize pull requests.

### Infrastructure & Compute
*   **Endpoints:** Deploy and manage Inference Endpoints (`deploy`, `pause`, `resume`, `scale-to-zero`, `catalog`).
*   **Jobs:** Run compute tasks on HF infrastructure. Includes `hf jobs uv` for running Python scripts with inline dependencies and `stats` for resource monitoring.
*   **Spaces:** Manage interactive apps. Includes `dev-mode` and `hot-reload` for Python files without full restarts.

### Storage & Automation
*   **Buckets:** Full S3-like bucket management (`create`, `cp`, `mv`, `rm`, `sync`).
*   **Cache:** Manage local storage with `list`, `prune` (remove detached revisions), and `verify` (checksum checks).
*   **Webhooks:** Automate workflows by managing Hub webhooks (`create`, `watch`, `enable`/`disable`).
*   **Collections:** Organize Hub items into collections (`add-item`, `update`, `list`).

---

## Bulk model backup & mirroring

*   **Local mirror (resumable):** `hf download <repo> --revision <sha> --local-dir <dir> --max-workers 8`. Re-run the same command to resume; `.cache/huggingface` inside the local dir holds only metadata. Pin `--revision` to the commit sha for reproducibility.
*   **Server-side fork:** `hf repos duplicate <src> <you>/<name> --private` copies git history + LFS/Xet **on the Hub** (no local bandwidth). LFS copy may complete in background (`files_copy_pending`). Needs a **write** token; an MCP OAuth credential is usually read-only (`read-mcp`/`read-repos`) and cannot create repos. `hf auth login` (device flow) stores a usable OAuth token in `~/.cache/huggingface/token` (`hf_oauth...`). **A server-side duplicate consumes YOUR storage quota** — the repo lands in your namespace and HF counts large files (Xet) + git per account exactly like an upload; only the bandwidth is saved. Free plan: ~100 GB private hard cap (`403 Private storage limit reached`) and ~1 TB public best-effort; PRO: 10 TB public + 1 TB private. Budget the mirror set against the quota *before* duplicating (e.g. keep the small mirrors, leave multi-TB repos to local drives) and prefer public unless the source is private.
*   **Deleting a mirror:** `hf repos delete <repo> --type model --yes` — without `--yes` it aborts at the confirmation prompt and exits non-zero. Verify by reading the repo's API URL back: it must now return 404 — then recompute the remaining total.
*   **Provenance without quota:** when weights don't fit the quota, publish a tiny public index repo (README table + `manifest.json`: repo id, revision sha, size, which models are mirrored, exact `hf repos duplicate` command to restore) via `hf upload <ns>/<index> <folder> .` — costs KBs and keeps the map; it is a pointer, not a copy.
*   **exFAT vs FAT32:** FAT32 (vfat) caps a file at 4 GiB — frontier safetensors shards are 4–14 GB, so a FAT32 drive fails mid-download. Format backup drives exFAT (`mkfs.exfat -n LABEL /dev/sdX1`).
*   **Throughput:** per-connection throttling is common; `hf` with 8 workers ran ~5x single-stream curl. Estimate ETA from measured MB/s, not a single-stream probe.
*   **Drive busy on unmount:** a process (or Hermes' own shell) whose cwd is on the mount keeps it busy. `cd` out of the mount in the tool shell first, list remaining holders with `fuser -m <mount>` (a file manager keeps a directory fd), then unmount. A lazy unmount `umount -l` detaches the path but the superblock stays busy. After the filesystem is recreated, `udisksctl mount -b /dev/sdX1` can report `wrong fs type` until `modprobe exfat` loads the kernel module; retry the mount afterwards.
*   **Multi-day queues:** a 2–3 TB backup outlives any chat session. Run it as a `systemd --user` oneshot with `Restart=on-failure` + `TimeoutStartSec=infinity` and linger enabled for the user, one model at a time, `.COMPLETE` marker per model, skip-if-complete on start, and a `udisksctl mount` self-heal before each model (the `/run/media/<user>/<LABEL>` path only exists while mounted). A blocking `systemctl --user restart <unit>` waits for the oneshot to exit — pass `--no-block` or the terminal call times out.
*   **Progress reporting:** `hermes send --to telegram "msg"` from inside the queue script for DONE/FAILED pings, plus a daily `no_agent` cron whose script prints manifest-vs-disk progress (empty stdout sends nothing).

Templates: `references/long-download-queues.md` (systemd unit, queue-script shape, status script).

## Advanced Usage & Tips

### Global Flags
*   `--format json`: Produces machine-readable output for automation.
*   `-q` / `--quiet`: Limits output to IDs only.

### Extensions & Skills
*   **Extensions:** Extend CLI functionality via GitHub repositories using `hf extensions install REPO_ID`.
*   **Skills:** Manage AI assistant skills with `hf skills add`.

---

## Researching the Hub without the CLI (raw HTTP API)

When `hf` / `huggingface_hub` is not installed, or you only need metadata, the public API answers everything
with plain `urllib` / `curl` — no auth needed for public repos.

*   **Search:** `https://huggingface.co/api/models?search=<terms>&sort=downloads|likes&direction=-1&limit=N`
    (or `?filter=<tag>`, e.g. `filter=abliterated`). `search=` matches id text, so `search=Qwen4 abliterated` works.
*   **Repo detail with sizes:** `https://huggingface.co/api/models/<owner>/<name>?blobs=true` gives
    `siblings[].size` (bytes per file), `safetensors.total` (exact param count), `gated`, `likes`, `downloads`,
    `createdAt`, `tags`.
*   **Repo download size** = sum of `siblings[].size`. Never quote a multi-quant repo (GGUF/MLX pack) total as
    the model size — sum only the specific quant files; one repo can hold 15 variants and read as 1.8 TB.
*   **HTTP 401 on a repo URL means gated / auth required, NOT missing.** Confirm existence from the search
    results; an id that appears in `search=` exists.
*   **Scan in ONE python script** (urllib, intermediate state dumped to JSON in scratch) run as a single
    terminal call. Looping `terminal("curl ...")` inside execute_code burns the 50-tool-call cap mid-scan and
    a timeout loses everything in memory. Print only the distilled table.
*   `downloads` / `likes` track popularity, not capability — for "which model is best" pair Hub metadata with
    an external benchmark source and compare against the originals.

Ready-made recipes: `references/hub-api-research.md`.