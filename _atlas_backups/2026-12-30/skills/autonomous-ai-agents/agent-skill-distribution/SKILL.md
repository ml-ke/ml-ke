---
name: agent-skill-distribution
description: "Install and sync skills across the agent harnesses."
version: 1.0.0
author: Hermes Agent
license: MIT
platforms: [linux, macos]
metadata:
  hermes:
    tags: [skills, distribution, harnesses, antigravity, opencode, vibe, install]
    related_skills: [hermes-agent, opencode, antigravity-principles, hermes-agent-skill-authoring]
---

# Distributing Skills Across Agent Harnesses

One skill corpus, four CLIs. This is the procedure for answering "add these skills to our
harnesses" without hand-copying files into four directories that then drift apart.

## When to Use

- The user names a skills repository and asks to add its skills to the harnesses (agy, Hermes,
  opencode, vibe).
- A skill exists in one harness but not the others, or behaves differently between them.
- `agy plugin list` does not show a plugin whose files are clearly on disk.
- You are about to hand-copy a `SKILL.md` into a second store — stop and use the installer.

## The four stores

| Harness | Path | Mode |
|---|---|---|
| Hermes | `~/.hermes/skills/<category>/<name>/` | copy, categorised |
| OpenCode | `~/.config/opencode/skills/<name>/` | copy, flat |
| Vibe | `~/.vibe/skills/<name>` | **symlink** to the real source |
| Antigravity (agy) | `~/.gemini/antigravity-cli/plugins/<plugin>/skills/` | copy, inside a plugin, **must be registered** |

Third-party skills live in a vendor repo (`~/ProG/venture-skills`) with a registry
(`registry/sources.json`) and two installers: `scripts/install-external.py` for curated external
repos, `scripts/deploy.py` for the repo's own authored skills. Both write provenance manifests, so
drift is detectable.

## Procedure

### 1. Check whether the skill is already installed

Diff before installing. Asking to "add a set of skills" frequently arrives for skills that are
already present, and a blind install hides that.

```bash
for s in skill-a skill-b; do
  echo -n "$s: "; [ -e ~/.hermes/skills/$s ] && echo present || echo MISSING
done
diff -r /tmp/clone/plugins/<plugin>/skills/<skill> ~/.hermes/skills/<skill>
```

A `diff` that shows only a trailing `*Vendored from ...*` provenance footer means the installed copy
is current. Report that instead of reinstalling.

### 2. Register the source, then install through the installer

Add the skill name to the relevant source's `include` list in `registry/sources.json`, then:

```bash
/usr/bin/python3 scripts/install-external.py --update --source <owner>/<repo>
```

Use an interpreter that actually has PyYAML — `/usr/bin/python3` on this machine, or a project venv.
A bare `python3` may resolve to the agent's own venv, which has no third-party packages, and the
installer fails at `parse_fm` with `ModuleNotFoundError: yaml`.

Never `cp -a` a skill into the stores by hand: you lose the provenance hash, the drift check, and
the agy registration.

### 3. Register the Antigravity plugin

Copying files into `~/.gemini/antigravity-cli/plugins/<plugin>/` does **not** make agy see them.
The directory can sit there fully populated while `agy plugin list` shows nothing — the harness reads
its registry, not the filesystem.

```bash
agy plugin validate ~/.gemini/antigravity-cli/plugins/ext-skills   # warnings only is fine
agy plugin install  ~/.gemini/antigravity-cli/plugins/ext-skills
agy plugin list | grep -A2 ext-skills
```

The plugin's `plugin.json` needs a `"version"` — Antigravity's marketplace ignores plugins without
one, and the failure is silent. Include `"version": "1.0.0"` in whatever writes that file.

### 4. Verify by reading each target back

```bash
# 1. provenance commit in the installed copy
grep -h "Vendored from" ~/.hermes/skills/<skill>/SKILL.md
# 2. all four targets present
for d in ~/.hermes/skills/<skill> ~/.config/opencode/skills/<skill> \
         ~/.vibe/skills/<skill> ~/.gemini/antigravity-cli/plugins/ext-skills/skills/<skill>; do
  [ -e "$d" ] && echo "OK  $d" || echo "MISSING $d"
done
# 3. agy actually registered it
agy plugin list | grep -A2 <plugin>
```

A clean installer exit code proves the script ran, not that the harness can see the skill. `agy
plugin list` is the only real proof for Antigravity.

## Pitfalls

- **`--check` is not always read-only.** Verify a flag's semantics before trusting it on an
installer doc; a "check" that stages and deploys leaves you believing nothing changed.
- **Vendored skills carry "do not edit here".** They are overwritten on the next installer run, so
lessons about a vendored skill belong in your own umbrella skill, not in the vendored `SKILL.md`.
- **Symlinked stores mirror the source.** Editing `~/.vibe/skills/<name>/SKILL.md` edits the vendor copy and propagates to every other harness that links it.
- **Harness-local Vibe skills are linked, not installed.** Vibe's own skills (e.g. `self-learning-loop`, `rs-pipeline-gotchas`) live only under `~/.vibe/skills/` and are absent from the vendor registry/installer; bridge them into Hermes with `ln -sfn ~/.vibe/skills/<name> ~/.hermes/skills/<name>`, then confirm the symlink resolves with `ls -la`.
- **Name collisions are skipped, not overwritten** by the installer, so a stale same-named skill
blocks the update while the command still exits 0. Read the per-skill line, not just the summary.
- **After any install, `git status` the vendor repo** — `sources.json` and the plugin manifests are
tracked files and should be committed deliberately.

## Reference files

- `references/store-layout-notes.md` — how the four stores differ in behaviour (flat vs categorised,
  symlinks, plugin bundles), the bundler basename-collision trap, per-import registration loss
  across agy upgrades, and the steps for adding a brand-new upstream source.
