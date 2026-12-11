# Store layout notes

Detail that only matters when debugging a distribution problem.

## How the stores differ in behaviour

- **Hermes** groups by category directory; two skills with the same basename in different
  categories collide when flattened into the agy/opencode plugin bundles (the bundlers dedupe by
  basename, first-wins). A skill installed under a new category may silently not appear in agy.
- **OpenCode** is flat and copy-based, so it drifts from Hermes unless the same installer writes
  both. It is the store to diff against when two harnesses disagree.
- **Vibe** symlinks. `readlink -f` each entry to learn whether a "missing" skill is actually a
  broken link to a deleted source.
- **Antigravity** loads skills from *plugins*, each with `plugin.json`. There are typically several:
  one per bundle (`hermes-skills`, `opencode-skills`, `venture-skills`, `ext-skills`). Each is
  imported separately, and an import can be lost across an agy upgrade while the files remain.
  Compare `~/.gemini/antigravity-cli/import_manifest.json` against `agy plugin list` — a plugin in
  the manifest but absent from the list is an unregistered import, fixable with `agy plugin install`.

## Bundler quirks

- The bundle builders `cp -a` each skill directory; they do **not** follow the Hermes category
  nesting, so a duplicated basename picks one silently.
- A skill body over 24,000 bytes is truncated at load time by the Antigravity validator. Long
  skills load partially with only a warning — check `agy plugin validate` output for "body is N
  bytes" lines if a skill behaves differently there than in Hermes.

## Adding a whole new upstream repo

1. Create a source entry in `registry/sources.json`: `repo`, `ref`, `license`, `why`,
   `include: [...]`, `exclude: [...]`.
2. `--dry-run` first; it reports `discovered N skills; selected M` — confirm M equals the include
   list you wrote.
3. Install with `--source <owner>/<repo>` so unrelated sources are untouched.
4. Record the license in `why`; the installer stamps the upstream commit into every installed file.
