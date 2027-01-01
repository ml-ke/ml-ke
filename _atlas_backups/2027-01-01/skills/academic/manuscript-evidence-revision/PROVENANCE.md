# Provenance

**Bundled runtime** (`scripts/paper_agent.py`, `scripts/runtime/paper_agent/`) is vendored unmodified
from:

- Repo: https://github.com/Scodive/Paper-Agent-Skills
- Commit: `b156955896f95fcb5c2ecfb0edbd277306b8a02b`
- Path: `skills/academic-paper-writing/scripts/`
- License: MIT (see the upstream `LICENSE`)

Vendored on 2026-12-07. Upstream version 2.0.0. Local-only changes: `__pycache__` removed, nothing
else edited.

To refresh: re-clone the repo, copy `skills/academic-paper-writing/scripts/` over this directory,
re-run `python3 scripts/paper_agent.py validate-skills`, then re-run the demo
(`examples/revision/demo.py`) before trusting the new copy.

**SKILL.md text** is written for this skill set and does not mirror upstream wording 1:1; the rules
(name of statuses, rejection conditions, exit codes) are copied exactly because they are the tool's
interface.
