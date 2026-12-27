---
name: blog-drafting
description: Draft and publish blog posts for the ML Kenya blog (Jekyll + Chirpy theme). Covers front matter, SVG cover images, code blocks, Mermaid diagrams, LaTeX math, admonitions, and deployment via GitHub Actions to ml.co.ke. Includes real-world Jekyll pitfalls and cross-link verification.
version: 1.1.0
metadata:
  hermes:
    category: creative
    related_skills: [writing-router, humanizer, topic-scouting, grounded-citations]
---

# Blog Drafting for ML Kenya

## Final pass (MANDATORY — read before committing)

Route with `writing-router`; finish every post with `humanizer` before the publish commit. The order is fixed: **fact-check protocol below FIRST, then the `humanizer` pass on the body prose.** Polishing an unverified draft means polishing it again after the facts change.

This applies to cron-published posts too — the cron has no user to ask, so the humanizer pass is the agent's own responsibility. The only exemption is a post whose body is pure tables/code with no prose.

**Out of scope for the humanizer pass — house formatting, leave as-is:**
- The ` — ` separator in `## References` / `## Related posts` lines. It is a house convention used across the whole corpus (~1,300 lines); rewriting it in a subset of posts splits the style between published posts.
- ` — ` inside a table cell that carries data, and the standalone `—` placeholder for an empty cell (it means "not applicable").

The humanizer pass targets **prose**, not footnotes and table punctuation. A correct pass produces a balanced diff that rewrites prose only: front matter, fenced code blocks, inline code, every link target and every numeric token must be **byte-identical** afterwards. Verify before committing — a pass that also "tidies" the reference block should have that part reverted (`git diff` the `## References` tail against `HEAD` and restore it).

**Emoji: decoration vs data.** Delete emoji used as decoration on a heading, bullet or line. Transliterate emoji that *encode data* in a table cell to their text equivalent — never delete them, never leave the cell blank: `✅`→Yes, `❌`→No, `🔴`→Critical, `🟡`→High, `🟢`→Low, `⚠️`→Partial, `☐`→No. A cell must never end up empty as a result (a blank Status column is data loss, not a style fix). Emoji inside fenced code blocks are untouched. A pass that leaves an empty table cell has gone too far and must be repaired.

**Region headings trip the title-case check via proper nouns (verified Oct 27, 2026).** A heading like `### Europe: Le Chonk gets its weights` or `### Africa: Kigali builds a one-stop AI agency` is flagged because the ordinary-noun test fires on any capitalised word after position 0 (`is_tell_word`). Phrase region headings so no proper noun sits mid-heading (`### Europe: Mistral ships a trillion parameters`, `### Africa: a one-stop AI agency for the region`); product nicknames and city names belong in the bullet, not the heading.

**Reference blocks are exempt at ANY heading level.** Some posts use `## References`, others `### References`; the checker excludes both. Do not rewrite the ` — ` separators there to reach the em-dash band — if a post only exceeds the band because of its reference list, that is a checker artifact, not a post defect.

**Gate it — do not trust that the pass happened.** Run the measured check before every publish commit:

```bash
python3 ~/.hermes/skills/creative/blog-drafting/scripts/check-prose-style.py _posts/<slug>.md
```

It scopes to body prose (excluding front matter, code fences and the reference blocks) and exits **non-zero** when a post is off the house band: >8 prose em dashes, any title-case heading, any emoji, or residual AI vocabulary. Band is calibrated on the live lane — posts that passed run 0-6 prose em dashes.

> ⚠️ **A mandate that is not measured gets skipped.** Measured Oct 6-9 2026: the lane landed at 0, 2, 1 and 0 prose em dashes after the humanizer mandate landed. On Oct 10 the outlier post `nigeria-maternal-health-multiplier` shipped with **24** — the pass had not run. Without the gate above, nothing detected it; the regression was only caught by an after-the-fact audit. Run the script, don't assume.

**Reference-post audit (2026-10-05):** a 10-post sweep cut prose em dashes from 26-42 to 2-6 per post, with front matter/code/links/numbers verified byte-identical. Corpus-wide the same sweep measured 2,693 em dashes and 257 fragmented headers across 134 posts — the pre-Sep-2026 series is the worst offender (one post carries 86 emoji and 60 em dashes) and is legacy.

## CRITICAL PITFALLS (read first)

### 0. Unparseable Front Matter Silently Breaks a Post (highest severity)

Invalid YAML in front matter does **not** fail the Jekyll build. It logs one line among hundreds (`Error: YAML Exception reading <file>: mapping values are not allowed in this context at line N`) and then publishes the post with **no title, no categories, no tags and no date**. With no date, Jekyll falls back to the file mtime — which on CI is the checkout time — so the post *pins itself to the top of the homepage forever* as an untitled card, and its permalink becomes the date-prefixed form (`/posts/YYYY-MM-DD-slug/` instead of `/posts/slug/`), silently orphaning every internal link that uses the slug form.

The trigger is an **unquoted value containing `: ` (colon + space)** — almost always the cover `alt` line:

```yaml
# ❌ BROKEN — parses as a nested mapping, whole front matter is discarded
image:
  alt: A shield from four quadrants: an AI eye, a CI/CD arrow

# ✅ CORRECT — quote the whole scalar
image:
  alt: "A shield from four quadrants: an AI eye, a CI/CD arrow"
```

Same rule for `title:` and any tag/category containing a colon.

**Symptom to recognise on the live site:** a card at the top of the homepage with an empty title, a date equal to the last deploy time, no categories, and a `last-modified`/posted date that keeps moving with each build. The body renders normally, which makes it look like a theme bug — it is not.

**Gate it — always, before committing a post:**

```bash
uv run --with=pyyaml python3 ~/.hermes/skills/creative/blog-drafting/scripts/check-frontmatter.py _posts .scheduled
```

It parses every front matter block with PyYAML, reports the exact offending line, and exits non-zero on unparseable YAML, a missing title, or a missing image `path`. Warnings (missing `date`/`categories`/`tags`) do not fail; Jekyll falls back to the filename date for those.

**Repairing a post that shipped broken:** quote the offending value, then check the permalink changed from `/posts/<date>-<slug>/` to `/posts/<slug>/`. If the old URL was live (even blank), leave a redirect stub: a root-level `.html` file with `layout: null`, `permalink: /posts/<date>-<slug>/`, a `<link rel="canonical">` and a `<meta http-equiv="refresh">` to the correct URL (see `redirect-2026-08-23-ai-automation-fintech-security-playbook.html` in the repo). Verify with a real build: the new URL must render the title and the old URL must serve the redirect.

> ✅ Verified Nov 25, 2026: the fintech prevention playbook had `alt: A shield ... quadrants: an AI eye, ...`, so it sat untitled at the top of the homepage for three months (posted date = every build time, `/posts/2026-08-23-…/`), while its three inbound links to `/posts/ai-automation-fintech-security-playbook/` 404'd. One pair of quotes restored the title, both category/tag pages, its Aug 23 slot in the fintech series, and all inbound links.

### 1. Future Dates Break the Build

Jekyll defaults to `future: false` in production mode. Posts with a date in the future are SILENTLY SKIPPED — the build continues but the post doesn't appear, and any `{% post_url %}` references to it will HARD-CRASH the build.

**Fix:** Always use a date that has already passed, or set `future: true` in `_config.yml`.

```yaml
# SAFE — date in the past
date: 2026-06-01 10:00:00 +0300

# DANGER — this post gets skipped and breaks all cross-links
date: 2040-01-01 10:00:00 +0300
```

**Cron-published posts:** Always use `00:00:00 +0300` (midnight EAT) instead of the cron's fire time. Jekyll builds at ~14:05 EAT, so midnight ensures the post date is always "yesterday" and won't be skipped.

```yaml
# SAFE for cron — midnight always in the past by the time the cron fires
date: 2026-06-03 00:00:00 +0300

# DANGER — if the build happens before 14:05, this post is "future" and skipped
date: 2026-06-03 14:05:00 +0300
```

### 2. Slug Conflicts with Existing Posts

Two posts with the same filename stem (different dates) generate the same permalink `/posts/:title/`. The later date WINS and overwrites the earlier one.

**Always check BEFORE creating:**
```bash
# List all existing posts
ls _posts/

# Check if your slug would conflict
ls _posts/*-your-proposed-slug.md
```

**⚠️ Glob-match gotcha:** The glob `*-your-slug.md` is greedy — it matches any filename ending in `-your-slug.md`, even if there's extra text before the dash. For example, checking slug `agent-observability` with `ls _posts/*-agent-observability.md` would also match `2026-06-01-ai-agent-observability.md` (whose real slug is `ai-agent-observability`, not `agent-observability`). To disambiguate, verify the actual slug:
```bash
# Extract all unique slugs from filenames for precise matching
ls _posts/ | sed 's/^[0-9-]*//; s/\.md$//' | sort | grep -xF 'your-proposed-slug'
# -xF matches the exact line (-x whole line, -F literal string)
# Returns nothing if the slug is truly unique
```

**⚠️ Self-match gotcha:** the `grep -xF` check above matches the file you JUST wrote (it is now in `_posts/`), so a brand-new unique slug reports "CONFLICT". Confirm by listing the actual matching files — only your own file should appear:

```bash
ls _posts/ | sed 's/^[0-9-]*//; s/\.md$//' | sort | grep -xF 'your-proposed-slug' | while read s; do ls _posts/*-$s.md; done
```

### 3. Liquid Syntax Inside Code Blocks

**An unknown `{% tag %}` anywhere, even inline code in a table cell, fails the build: `references/liquid-and-build-pitfalls.md`.** Python f-strings with `{{` / `}}` and JSON literals trigger Liquid syntax errors in Jekyll. These are warnings (not fatal), but can cause confusion.

**Fix:** Wrap problematic code blocks in `{% raw %}...{% endraw %}`:

```markdown
{% raw %}
```python
# f-string with literal braces
query = f"MATCH (n {{name: '{entity}'}})"
```
{% endraw %}
```

### 4. Pull Remote BEFORE Writing

The remote may have posts not in your local clone. Always `git pull` first and check `_posts/` for existing content before planning new posts.

```bash
git pull origin main
ls _posts/ | sort
```

### 5. Homepage Images Not Showing (LQIP / Lazy Loading)

If the homepage post previews show a blurry placeholder or blank space but not the real image:

1. **Hard refresh** (Ctrl+Shift+R) — browser cached old `//assets/` broken URLs from a prior incorrect `baseurl`
2. **Verify `baseurl: ""`** (not `"/"`) in `_config.yml` — the `/` produces `//assets/` protocol-relative URLs
3. **Chirpy uses `data-src` for lazy loading** — the real image URL is in `data-src`, not `src`. JavaScript in `home.min.js` swaps them via `document.querySelectorAll('article img[data-lqip="true"]')`. If the JS has an error, images stay blurry.
4. **Scrolling triggers loading** — IntersectionObserver detects viewport proximity

See `references/chirpy-image-troubleshooting.md` for full debugging walkthrough.

### 6. Pre-Written Scheduled Posts Sneak in `{% post_url %}` Tags

Posts authored by subagents (via `delegate_task` during batch creation) routinely contain `{% post_url %}` Liquid tags instead of markdown links. These tags HARD-CRASH the Jekyll build when they reference future-dated posts (see Pitfall #1).

**Always verify BEFORE committing batch posts:**

```bash
# Check ALL scheduled posts for forbidden post_url tags
grep -rn "post_url" .scheduled/
# Any match means the build will crash — fix before committing
```

**Fix (batch fix for all scheduled files):**
```bash
# Replace all post_url tags with their equivalent markdown links
# Pattern: {% post_url YYYY-MM-DD-slug %} → /posts/slug/
for f in .scheduled/*.md; do
  sed -i 's|{% post_url [0-9\-]*-\([-a-z0-9]*\) %}|/posts/\1/|g' "$f"
done
```

**Verification (run after any batch creation):**
```bash
# No post_url tags should remain
grep -rn "post_url" .scheduled/ && echo "❌ BUILD WILL CRASH — fix post_url tags" || echo "✅ No post_url tags found"
```

**⚠️ Scope the check to NEW files only (verified Aug 29, 2026).** Grepping the
WHOLE `_posts/` tree (`grep -rn "post_url" _posts/`) flags dozens of legacy tags
in older batch posts (Jun 2025/26 era). Those are harmless — they reference
existing past-dated posts and build fine. Only NEW posts and `.scheduled/`
files are actionable:
```bash
# Single gap-fill post: check just the file you wrote
grep -n "post_url" _posts/2026-08-29-your-new-post.md   # must return nothing
# Whole-tree grep is a false alarm generator — don't treat its hits as build blockers
```

### 7. GitHub Push Protection Blocks Secrets in History

GitHub secret scanning push protection blocks any push containing a detected credential (API key, PAT, token) — even if the secret is in an OLD commit, not the one being pushed. The error looks like:

```
remote: error: GH013: Repository rule violations found for refs/heads/main.
remote: - Push cannot contain secrets
remote:   - Supabase Personal Access Token
remote:     locations:
remote:       - commit: <sha>
remote:         path: some/old/file.md:57
```

**Fix with interactive rebase (single secret commit):**

```bash
# 0. If working tree is dirty (unstaged changes), stash first
git stash

# 1. Find how far back the secret commit is
git log --oneline

# 2. Rebase to edit the offending commit
GIT_SEQUENCE_EDITOR="sed -i 's/^pick <SHA>/edit <SHA>/'" \
  git rebase -i HEAD~<N>

# 3. Remove the secret: edit the file to redact the token value
#    Replace the actual token with ***redacted***
#    Then:
git add -A
git commit --amend --no-edit
git rebase --continue

# 4. Apply stashed changes (if any from step 0)
git stash pop

# 5. Force push (MANDATORY — amend rewrites history; regular push rejected)
git push --force-with-lease origin main
```

**Multiple secret commits (same secret in sequential backup commits):**

When ATLAS backups copy the same reference file day after day, the secret appears in multiple commits. You must redact EACH one via sequential rebases. After fixing commit N, the next push will reveal commit N+1:

```bash
# 1. Fix commit N (e.g., 128e889)
GIT_SEQUENCE_EDITOR="sed -i 's/^pick 128e889/edit 128e889/'" git rebase -i HEAD~3
sed -i 's/SECRET_VALUE/***redacted***/' path/to/file.md
git add -A && git commit --amend --no-edit && git rebase --continue

# 2. Push fails — reveals commit N+1 (e.g., aec1374). Fix it:
GIT_SEQUENCE_EDITOR="sed -i '2s/^pick/edit/'" git rebase -i HEAD~3
sed -i 's/SECRET_VALUE/***redacted***/' path/to/file.md
git add -A && git commit --amend --no-edit && git rebase --continue

# 3. Repeat until push succeeds.
```

**Prevention — kill the secret at source:** The secret is in a **skill reference file** under `~/.hermes/skills/`. The ATLAS backup script copies all skills daily, re-introducing the same secret into every new backup commit. To stop this permanently:

```bash
# Redact the token in the SOURCE skill file, not just the backup copy
sed -i 's/SECRET_VALUE/***redacted***/' ~/.hermes/skills/<category>/<skill>/references/<file>.md
```

Then fix all existing backup commits as above. Future backups will carry the redacted version.

**Edge case — dirty working tree from cron file move:** If the cron had already `mv`'d a file from `.scheduled/` to `_posts/` when push protection blocks, git sees the `.scheduled/` deletion as unstaged. `git stash` at step 0 handles this.

**Edge case — tracked .scheduled/ file cleanup:** After force push, the moved file still shows deleted-from-`.scheduled/` in the working tree (git tracked the old path). Commit the deletion:
```bash
git add -A
git commit -m "Clean up staged scheduled file for YYYY-MM-DD"
git push origin main
```

**Edge case — terminal output redaction of secrets:**

The Hermes terminal censors API keys in command output, replacing them with `***`. This means:
- `grep "sk-" file` shows nothing useful — the output is silently redacted
- `sed 's/sk-.../REDACTED/' file` may not match because you can't see the actual key
- `git show COMMIT:file | grep DEEPSEEK_API_KEY` shows `DEEPSEEK_API_KEY=***` even when the committed value is the real key

**Fix — verify actual bytes with `xxd` or Python binary I/O:**

```bash
# See the REAL bytes of the secret line (xxd never lies)
git show COMMIT:secret_file | sed -n 'LINEn'p | xxd

# Edit the file using Python binary I/O (bypasses terminal censorship entirely)
python3 -c "
with open('FILE', 'rb') as f:
    data = f.read()
# Write replacement bytes directly — no terminal display to censor
data = data.replace(b'OLD_SECRET_BYTES', b'***redacted***')
with open('FILE', 'wb') as f:
    f.write(data)
"
```

The Python binary I/O approach (`'rb'`/`'wb'`) writes the exact bytes you specify without any terminal display interfering.

**Edge case — competing background commits during rebase:**

Background cron jobs (e.g., ATLAS backup creating new commits) may push new git objects while you are in the middle of an interactive rebase. When you run `git rebase --continue`, the rebase engine picks up these new commits and replays them, potentially:
- Changing commit messages in unexpected ways
- Creating new commits interleaved with your amended ones
- Making it look like you amended the wrong commit (different message or author date)

**Symptoms:** After `git commit --amend --no-edit && git rebase --continue`, the amended commit shows a different message, date, or file list than expected.

**Recovery:**

```bash
# Before starting rebase, check for active background git operations
ps aux | grep git  # Are any cron jobs running?

# After rebase, verify the commit chain before force push
git log --oneline -10
# Ensure the amended commit is the right one (check its message, date, file list)

# If background commits interfered, restart clean:
# 1. Abort the current rebase
git rebase --abort
# 2. Check what new commits appeared
git log --oneline -10 --all
# 3. Re-do the rebase targeting the correct base
GIT_SEQUENCE_EDITOR="sed -i '1s/^pick/edit/'" git rebase -i <base-commit>
```

**Prevention:** Never commit backup dumps that contain credential stores or skill references embedding live tokens. The ATLAS backup script should verify it doesn't catch `.env` or credential files.

### 9. SVG Text with Ampersand (`&`) Breaks cairosvg

When authoring SVGs with `&` in text content (e.g., "e& UAE", "R&D"), cairosvg fails with `not well-formed (invalid token)` because `&` is an XML entity character.

**Fix:** Always escape `&` as `&amp;` in SVG text elements:

```xml
<!-- ❌ BROKEN — cairosvg parser error -->
<text>Core42 + e& UAE</text>

<!-- ✅ CORRECT -->
<text>Core42 + e&amp; UAE</text>
```

**Detection before commit:**
```bash
# Check all SVGs for unescaped ampersands in text (PCRE lookahead required)
grep -Pn '&(?!(amp|lt|gt|quot|apos|#))' assets/blog/*.svg
# Catches '& ' (space after) and '&"' (at end of attribute)
# Valid entities to ALLOW: &amp; &lt; &gt; &quot; &apos; &#...;
# ⚠️ The naive 'grep -n &[^a]' FALSE-FLAGS &lt; / &gt; (verified Sep 3 2026).
# A literal < or > in SVG text (e.g. zone label "OK <0.10") MUST be written
# as &lt; / &gt; — that is correct XML, not an escape bug. When text needs
# real angle brackets, entity-encode them and exclude them from the check.
```

### 9. Subagent-Written Posts Use `cover:` Instead of `image: path:` in Front Matter

When subagents (via `delegate_task`) write blog posts, they consistently use the wrong front-matter key for cover images. They write:

```yaml
cover: /assets/img/cover-slug.webp
```

But Chirpy requires the `image:` block format:

```yaml
image:
  path: /assets/img/cover-slug.webp
  alt: Description of the cover image
```

This means the cover will NEVER appear on the published post — no error, just a missing image.

**Always check and fix after batch delegation:**

```bash
# Find all posts using the wrong format
grep -rn "^cover:" _posts/ .scheduled/
# Any match means covers won't render — fix before committing
```

**Batch fix (converts `cover:` to `image: path:` with auto-generated alt text):**

```bash
for f in _posts/*.md .scheduled/*.md; do
  if grep -q "^cover:" "$f" 2>/dev/null; then
    slug=$(grep "^cover:" "$f" | sed 's/^cover: *//')
    alt_text=$(echo "$slug" | sed 's|/assets/img/||; s/\.webp//; s/-/ /g')
    python3 -c "
import re
with open('$f') as fh:
    content = fh.read()
content = re.sub(r'^cover: (.*)', r'image:\n  path: \1\n  alt: '\"$alt_text\"'', content, flags=re.MULTILINE)
with open('$f', 'w') as fh:
    fh.write(content)
"
    echo "Fixed: $f"
  fi
done
```

**Verification (run after any batch creation):**

```bash
grep -rn "^cover:" _posts/ .scheduled/ && echo "❌ Covers WILL be missing — fix before commit" || echo "✅ All posts use image: path: format"
```

### 11. Gap Filling / Backfill Posts: Write Directly to `_posts/`

**Detect the gap BEFORE writing (verified Aug 2026):** an empty `.scheduled/` makes the daily cron silently report "Nothing to do" — the blog stops publishing with no alert anywhere. After any idle stretch, run `git log --oneline -15` and `ls _posts/ | sort | tail` to find the last real post, then diff against today's date. Every missing calendar day needs a backfill post (weekends included — "make sure every day is accounted for" means each calendar day has a file).

**Why the queue empties early — the date-fix shift (verified Aug 26, 2026):** when the cron finds no file matching today's date, its catch-up branch takes the FIRST remaining `.scheduled/` file and rewrites its date to today (commit message `Publish (date-fixed): ...`). If the staged dates have a gap at the front (e.g. queue staged for Aug 24/26/27 but the cron runs Aug 23), each daily run consumes the next future-dated file **one day early**. The whole queue shifts forward, runs dry before the calendar says it should, and the blog hits an unplanned gap later. Reconstruct where staged posts actually landed:

```bash
git log --oneline | grep -E "Publish|Add post" | head -15   # "(date-fixed)" commits = shift in action
# Cross-reference editorial-calendar.md: a staged Aug-26 post published as Aug-24 means the shift is in play
```

**Decision rule when `.scheduled/` is empty:** the blog publishes daily ⇒ today's post is missing ⇒ gap-fill TODAY'S post directly to `_posts/` with today's date at `00:00:00 +0300` (safe — the cron runs at 14:05 EAT so it is never "future"). Pick the theme from the calendar's weekday rotation (Wed = AI Security, etc.), fact-check with 2+ sources, and annotate the calendar with a "publishing note" recording the actual dates so future sessions can reconstruct state.

**⚠️ Backfill anchor overlap check (verified Sep 1, 2026):** before writing a
backfill post for a calendar slot, confirm the proposed anchor was NOT (a)
consumed by an earlier date-fixed publish (the calendar's Aug 27
`mlops-regtech-model-governance` was actually published Aug 25 — re-writing it
would be a duplicate post) or (b) already the centerpiece of an existing post
(the Aug 28 proposal "tj-actions" was already covered by the Aug 21 CI/CD
post). Grep the anchor/topic across `_posts/` and skim the strongest hit's
front matter and headings before committing. If taken, keep the theme but pick
a fresh anchor — the Sep 1 backfill replaced tj-actions with CircleCI 2022,
Mercedes-Benz PAT leak, Toyota 2022, CISA May 2026, and GitHub's 39M-secrets
stat (all verified; banked in `references/ci-secrets-incident-bank.md`).

**⚠️ Topic-level overlap — not just anchors (verified Sep 2, 2026):** calendar proposals can collide with already-published sibling posts at the THEME level, not just the anchor. The Sep 2 proposal "AI red-teaming for financial LLM apps (OWASP LLM Top 10 walkthrough)" was ~the same scope as the Jun 8 `automated-red-teaming` post (generic tooling: Garak/PyRIT/DeepEval) and the Aug 24 `llm-security-financial-chatbots` post (defensive architecture mapped to OWASP LLM Top 10). Before writing, grep the sibling posts' headings, count their body words, and read their cover text labels; then pick a DIFFERENTIATED angle and state it in the intro. Sep 2's differentiation: the offensive red-team engagement for finance — real incident cases (Blue41/Bunq, Unit 42, Morris II), a finance-specific probe checklist, and a runnable naive-vs-tagged demo — vs. Jun 8's tooling and Aug 24's defense.

**The publishing note must also inventory days left UNPUBLISHED** (verified Aug 29, 2026): gap-fill covers today only — calendar days that were never staged (e.g. Aug 27-28) stay missing and need explicit listing so a future session knows the full gap, not just today's fix. Include: cover slug + `image.path`, the anchor/theme used, and a reminder that an empty `.scheduled/` silently stops the daily cron. **End the note with a concrete next-session action list** (which dates to backfill, which `.scheduled/` files to stage) — verified Aug 30, 2026: the note's action list ("backfill Aug 27/28, stage 2026-08-31 + Sep 1–7 queue") is what lets the next session act without re-deriving state.

When the blog has a date gap (no posts published for a period), do NOT use `.scheduled/` — the cron dates forward, so backdated posts never match today's date. Instead:

1. **Write directly to `_posts/`** with the actual past date of each event
2. Past dates work fine in Jekyll (only `future: true` checks block future dates)
3. Commit and push — the build includes them normally

```bash
# Write to _posts/ directly with the event's actual date
_posts/2026-07-16-deepseek-52b-chip.md   # Backdated to when news broke
```

The existing daily cron (publishes from `.scheduled/`) won't conflict — it only touches `.scheduled/` files.

### 11. Batch Post Writing via `delegate_task` Subagents

For 3+ posts in parallel, use `delegate_task` with each subagent writing a single post directly to `_posts/`. Rules:

- **Max 3 concurrent** (current `max_concurrent_children` limit)
- **Each subagent writes one file** to `_posts/` using the `file` toolset
- **Include full front matter** in each subagent's instructions
- **Always specify the existing directory** — subagents may think `_posts/` doesn't exist
- **Verify post-batch**: run the cross-link and `post_url` checks on all files
- **Batch 3+3** if more than 3 posts are needed (two sequential delegate_task calls)

The subagent prompt pattern:
```
context: Write the post file at ~/ProG/ml-ke/_posts/YYYY-MM-DD-slug.md with front matter.
Title: "..."
Categories: [...]
Tags: [...]
Cover: /assets/img/cover-slug.webp
Content covering these REAL stories: [...]
Write ~700-900 words. Use markdown links. Do NOT use {% post_url %} tags.
The directory _posts/ already exists. Just write the file.
toolsets: ["file"]
```

**House style:** main-agent editorial posts run ~900–1100 body words including tables/callouts; 700–900 is only the batch-subagent target. Do not force a dense incident post under 1000 words.

**Word-count bands (verified Sep 2, 2026; re-confirmed Sep 14, 2026):** the counting script counts markdown links as ONE token each and strips code fences, so table-, quote- and citation-heavy drafts land higher than they look while drafting — measure after the second draft, not the first, and expect two or three trim passes (the Sep 14 control-totals post went 2,438 → 1,978 → 1,867 → 1,759, shipping ~5% over band top on the Sep 4/Sep 12/Sep 13 density precedent). Fixes that keep every fact: delete rhetorical payoff sentences that repeat a table row, drop duplicated rows from the summary table, shorten reference titles, and compress "meaning/handling" table cells to the nouns. Prior calibration: recent incident/editorial siblings measured 1,074–1,421 body words (kyc-aml-automation-playbook 1,074; deepfake-fraud-financial-services 1,397; flutterwave-fraud-anatomy 1,421; ai-red-teaming-financial-llm-apps 1,360 prose / 1,580 with code). Code fences inflate the naive whitespace count by ~200+ tokens, so measure prose separately (strip python-fenced blocks before counting) and target the sibling band rather than the raw number. Trim strategy when over: keep every fact and citation; cut meta/transition sentences, tighten table cells, and strip redundant code comments — comments count as words. **Band figures = FULL-body counts (verified Sep 4, 2026):** the sibling-reported numbers reproduce exactly when counting body minus code fences INCLUDING headings, tables and the References list (`1,414` for the Sep 3 post with the same script used here). Measure the draft with that same method before trimming; the Sep 4 Daraja post shipped at 1,456 full-count (~2.5% over the 1,421 top) because it is quote- and citation-dense — acceptable when every fact is source-backed, but get under the band when the draft is prose-heavy. **⚠️ The absolute figures in this section are STALE — calibrate on live siblings, never quote them (verified Sep 16, 2026).** Measured with the same script as full body / code-fences-stripped: Sep 12 `fintech-outage-post-mortem` 2,328/1,675, Sep 13 `real-time-reconciliation-alerting` 2,475/1,718, Sep 14 `settlement-control-totals-break-aging` 2,583/1,759, Sep 16 `mcp-payments-attack-surface` 2,422/1,916. The shipped norm is now roughly **2,300–2,600 full / 1,670–1,920 code-excluded** — about double the 1,074–1,421 band quoted above, which calibrates to the Jun–Aug posts. Do NOT trim a staged incident post against the old numbers: on Sep 16 the publish run briefly planned to cut ~700 words from a draft the staging session had already justified (six incidents, three tables, 13 references) purely because the stale band said it was 70% over. **Rule: measure 2–3 of the most recent siblings FIRST; if the draft lands inside their range it is in band, whatever the absolute figure above says.**

**⚠️ Compare the CODE-EXCLUDED count when the block count differs (verified Nov 16, 2026).** A four-block
tutorial carries ~1,500 tokens of fenced code, so its full count can clear the sibling top by 10% while
the prose is well inside the band (measured: 4,902 full / 3,339 code-excluded against siblings at
3,788-4,431 full / 2,165-3,420 code-excluded). Trim the prose to the code-excluded band, then record both
figures and the block count in the publishing note instead of cutting the tutorial's runnable blocks to
reach a full-body number.

Calibrate first by running the count script on 2–3 live siblings so "in band" means the same thing the last session meant.

**⚠️ Re-calibrate the Tuesday lane every run (verified Sep 29, 2026).** Measuring recent Tuesday posts with the body-minus-front-matter script gives Sep 15 = 894, Sep 22 = 918, Sep 29 = 962 — the lane drifts up ~25–45 words per week, so the historical "~890, ≤900" target is already stale. Treat **900–970** as in band and do not force an eight-region, 19-link roundup under 950 words; trim against the newest sibling, not the figure quoted in this section. **Nov 24, 2026 data point (the lane has roughly doubled):** naive body words for the four most recent Tuesday posts measured 1,097 (Nov 3), 1,156 (Nov 10), 1,301 (Nov 17), 1,354 (Nov 24). Treat **1,100–1,350** as in band and trim against the newest sibling; the "~890, ≤900" figure is legacy from the Sep lane and will cause a pointless 400-word cut. The Nov 24 post landed 1,354 naive / 1,258 checker words with 15 unique source URLs, and shipped at +4% over its sibling on citation density.

**Oct 13, 2026 data point:** newest sibling Oct 6 = 970 naive body words; the shipped Oct 13 post landed at 990 naive (~2% over, accepted) after trimming 37 words from a 1,027 first draft. The prose-style checker reports a lower figure than the naive count (910 vs 990 on the same file) because it scopes to prose only, so compare like with like — use the naive count against siblings and the checker only for the in-band gate.

**⚠️ Every Tuesday post shares the slug `tuesday-ai-update`, so they all resolve to one permalink** (`/posts/tuesday-ai-update/`, `permalink: /posts/:title/` in `_config.yml`). The cron prompt mandates the `YYYY-MM-DD-tuesday-ai-update.md` filename, so the newest post silently overwrites the previous weeks' URL while their files stay in `_posts/`. Historical Tuesday posts are therefore NOT reachable at their own permalinks — do not link to an older Tuesday roundup by URL; the slug-uniqueness checks in Pitfall #2 will list all 10 files and that is expected, not a conflict to fix.

**⚠️ Verify who OWNS a scale figure, not just that it exists (verified Sep 28, 2026).** Search hits for a
number do not establish that the announcing organisation produced it. The Gates/Google farmer-AI coverage
repeatedly said "Google's AI agriculture models have already been deployed across 140 million hectares in
India"; the body-level sources (Hindu BusinessLine, Economic Times) show 140M hectares belongs to
**Terrastack**, a partner startup building on the ALU/AMED APIs. Aggregators and crypto/news desks
routinely re-attribute a partner's or customer's number to the funder or platform owner, because the
announcement is the story they are covering. Before publishing any scale figure: fetch the body, find the
noun the number attaches to (partner, customer, funder, regulator), and name that noun in the sentence.
When a low-quality secondary conflicts with a body-verified primary on attribution, the primary wins.

**⚠️ Verify the term you are about to attribute (verified Sep 20, 2026).** A widely used popular
name for repetition collapse is "sink state". It does not appear anywhere in the paper usually
assumed to have coined it (Welleck et al., arXiv:2002.02492 — `pdftotext | grep -c sink` returns
0); that paper's own vocabulary is *inconsistency of an incomplete decoding algorithm*. Before
naming a concept in a post, grep the PDF for your term and quote the paper's wording instead. Keep
"attention sink" for the separate softmax first-token artefact (Gu et al., arXiv:2410.10781).

**⚠️ Decoding / sampler claims need a local run, and the run needs a pinned artifact (Sep 20, 2026).**
For any post asserting what a sampler does, reproduce it: `llama-server -m model.gguf -c 2048 -t 4
--port 8099` then POST `/completion` with `temperature 0, top_k 1, n_probs 20` and compute token
counts, distinct-id ratios, longest periodic run, and truncated top-20 entropy in bits. Two traps:
(a) raw `/completion` prompts are NOT chat-templated, and routing the same content through
`/v1/chat/completions` can behave differently — state which path you used; (b) greedy decoding is
deterministic, so publish a sha256 of the output text and rerun the identical request to prove it.
Verified anchors, exact commands, artifact hashes and measured numbers are banked in
`references/decoding-loop-incident-bank.md`.

**⚠️ `web_extract` may be search-only in this environment (verified Sep 20, 2026).** It returns
"Brave Search (Free) is a search-only backend and cannot extract URL content" — use
`scripts/extract-web-text.py URL KEYPHRASE` (arXiv `/abs/` pages work well) and `curl` +
`pdftotext -layout` for PDFs, exactly as the fact-checking protocol below describes.

**`git commit --allow-empty` Does NOT Trigger GitHub Actions**

An **empty commit** (`git commit --allow-empty`) pushed to `main` does **not** trigger any workflow run. GitHub Actions silently ignores empty commits — they appear in the git history but produce zero workflow runs.

```bash
# ❌ THIS DOES NOT TRIGGER A WORKFLOW RUN
git commit --allow-empty -m "Retry deploy"
git push origin main
# → Commit is pushing, but no workflow appears in Actions API (zero check runs)
```

**Why this matters:** When the deploy step fails transiently (see "Post-Deploy Verification" for timing details), you can't re-trigger with an empty commit. And if `gh` CLI is not available and no GitHub PAT is configured, the API rerun endpoints are also unavailable.

**Fix — trigger with a tracked file change:**

```bash
# ✅ Create a small tracked file to force a real push event
echo "# Last rebuild: $(date -u +%Y-%m-%dT%H:%M:%SZ)" > .github/rebuild-trigger.txt
git add .github/rebuild-trigger.txt
git commit -m "Trigger: rebuild after transient deploy failure"
git push origin main

# Verify the workflow appears
curl -s "https://api.github.com/repos/ml-ke/ml-ke/actions/runs?head_sha=$(git rev-parse HEAD)" | \
  python3 -c "import sys,json; d=json.load(sys.stdin); print(f'{d.get(\"total_count\",0)} runs')"

# After the rebuild succeeds (or you no longer need it), clean up:
git rm .github/rebuild-trigger.txt
git commit -m "Cleanup: remove rebuild trigger file"
git push origin main
```

**Verification that the rebuild is running:**

```bash
# Check the latest workflow runs — look for your trigger commit's SHA
curl -s "https://api.github.com/repos/ml-ke/ml-ke/actions/runs?per_page=3" | \
  python3 -c "
import sys, json
for r in json.load(sys.stdin).get('workflow_runs', []):
    print(f'  {r[\"status\"]:10s} conclusion={r.get(\"conclusion\",\"-\") or \"-\":10s} sha={r[\"head_sha\"][:8]}')
  "
```

**Edge case — rebuild-trigger.txt in gitignore:** If `.gitignore` has rules catching `.txt` files under `.github/`, the trigger file won't be tracked. Use a differently-named marker like `.github/rebuild_trigger` (no extension) to be safe.

## Blog Structure

### Front Matter Template

Every post goes in `_posts/YYYY-MM-DD-title-with-dashes.md`. The slug (for markdown link references) comes from the filename stem — everything after the date. A post `_posts/2026-06-01-mlsecops-pipeline-security.md` gets slug `mlsecops-pipeline-security` and URL `/posts/mlsecops-pipeline-security/`.

```yaml
---
title: "Your Title: Subtitle Here"
date: YYYY-MM-DD HH:MM:SS +0300
categories: [Category1, Category2]
tags: [tag1, tag2, tag3, tag4]
math: true          # Enable for LaTeX equations
mermaid: true       # Enable for Mermaid diagrams
image:
  path: /assets/blog/cover-slug.svg
  alt: Description of cover image
---
```

**Categories used:** `Machine Learning`, `Math`, `Optimization`, `Data Science`, `Knowledge Graphs`, `AI Security`, `LLM`, `AI Engineering`, `AI in Africa`, `ML Ops`

**Chirpy theme behavior:** The `image.path` is displayed as the post's featured/cover image at the top of the post and in the card preview on the home page. Default size is 1200×630px (OG image ratio).

### GLOBAL COVERAGE MANDATE

When writing AI news or roundup posts, you MUST cover developments beyond Western companies (Claude, Gemini, OpenAI). The user explicitly requires coverage of:

- **Asia/China**: Moonshot, Z.AI, DeepSeek, Alibaba, Tencent, Baidu, Kling AI
- **Europe**: Mistral, Aleph Alpha, DeepL, Synthesia, ElevenLabs, EU AI Act
- **MENA**: G42/Core42, e& UAE, Saudi funds, Egyptian startups, Israel AI
- **Africa**: Google Africa AI Lab, Lelapa AI, Cue, ALX, local startups, policy
- **South America**: Brazil AI Plan, AI Summit Brazil, local players
- **Russia**: Yandex, Sber, GigaChat, sanctions workarounds
- **Western**: Include but do NOT allow to dominate the post

See `references/global-ai-roundup-format.md` for the full weekly roundup template.

### POST RULE: Always use markdown links, never `{% post_url %}` tags

**Do NOT use Jekyll `{% post_url %}` tags for cross-references.** The user prefers plain markdown links pointing to the permalink path:

```markdown
# ✅ CORRECT — markdown links
[MLSecOps: Securing the ML Pipeline](/posts/mlsecops-pipeline-security/)

# ❌ WRONG — Jekyll post_url tag
{% post_url 2026-06-01-mlsecops-pipeline-security %}
```

## SVG Cover Images

### CRITICAL: Design Unique Visual Metaphors

**Do NOT reuse the same visual style for different posts.** Every post needs a conceptually distinct cover. The old template-based generator produced covers that all looked the same (just neural networks, graph nodes, or vector matrices) — the user will reject this.

Each cover must answer: *"What is the ONE visual metaphor that best represents this post's unique angle?"*

| Post Topic | Appropriate Metaphor | Wrong Approach |
|-----------|---------------------|----------------|
| Self-evolving skills | Ouroboros/circular gear with self-arrows | Neural network nodes |
| Memory poisoning | Circuit board + brain + injection needle | Generic graph nodes |
| Science guardrails | Lab flask + shield + DNA helix | Neural network |
| Agent collusion | Two agents with hidden dashed connection | Single agent icon |
| Structured data injection | PDF/JSON/CSV file icons + piercing arrow | Danger triangle |
| Red teaming | Shield + 4 attack arrows from all directions | Single warning icon |
| Model watermarking | Fingerprint overlaid on network | Generic fingerprint |
| Benchmark poisoning | Leaderboard podium + contamination drip | Generic poison icon |
| Multimodal attacks | Audio wave + video player + text linked by chain | Neural network |
| Secrets management | Vault door + golden key + circuit traces | Generic lock icon |
| Deepfake / synthetic identity | Split face: solid "real" half vs. cyan wireframe mesh half (clip-path on circle), voice waveform, green ✓ vs red ✗ badges | Generic mask icon |
| KYC/AML automation playbook | Checkpoint conveyor: documents passing 5 gates (DOC→LIVENESS→WATCHLIST→MONITOR→RECON), one flagged red at WATCHLIST | Generic shield/lock icon |

**Design process (do this before writing SVG code):**
1. Identify the core concept of the post (what makes it different from others?)
2. Brainstorm 2-3 visual metaphors that represent that specific concept
3. Pick the ONE that best conveys the idea visually and has clear geometric forms
4. Never reuse a metaphor from a previous post — each must be its own visual identity
5. If two posts would naturally use the same metaphor (e.g., "agent" posts), find a differentiator (collusion = two agents + hidden connection, vs. single agent with tool icons)

**Reference library:** See `references/cover-metaphor-library.md` for the full catalog of 30 unique cover designs with their SVG structural patterns. Use this as inspiration for new covers — study the techniques (Bezier arrow paths, concentric circles, circuit traces, file icons, etc.) and apply them to new metaphors.

**Quick metaphor inventory (verified Sep 2, 2026):** before designing a cover, dump every live cover's text labels — they reveal each cover's angle/metaphor in one pass, and surface near-duplicate taglines:

```bash
grep -oE '<text[^>]*>[^<]*</text>' assets/blog/cover-*.svg | sed 's/<[^>]*>//g'
```

If a sibling cover's tagline already carries your proposed angle (e.g. the Aug 24 financial-chatbot cover says "transfer 500 to account 12345?" / "never let the model touch the money directly"), then both your post angle AND your cover metaphor need to differ from that sibling.

### Quick Generation (NOT recommended for new posts)

Use the helper script at `tools/generate_covers.py` ONLY for posts whose topic matches an existing template style (graph nodes, neural network, etc.). For most posts, hand-craft a unique SVG using the manual spec below.

### Manual Spec

Place cover images at `assets/blog/cover-<slug>.svg`.

**Design spec:**
- **Dimensions:** 1200×630 (OG standard ratio)
- **Style:** Dark gradient background (#0d1117 → #1a1a2e), geometric/abstract elements, clean typography
- **Logo placement:** Bottom-right corner: "ml-ke.github.io" text
- **Title text:** Post title centered, white/light gray, sans-serif, ~34px
- **Color palette:** Dark navy/charcoal bg, accent colors:
  - `#6bcf7f` green (graph, positive)
  - `#00d2ff` cyan (tech, vectors)
  - `#ff6b6b` red (danger, security)
  - `#ffd93d` yellow (warning, attention)
  - `#a78bfa` purple (neural, ML)
- **Elements:** Grid lines (opacity 0.03), geometric shapes, node/edge patterns
- **Inline SVG only** — no external asset dependencies

**SVG verification before committing:**
```bash
# Check for unescaped & in SVG text (cairosvg will reject these)
grep -Pn '>[^<]*&[^a]' assets/blog/cover-*.svg
# Also verify the WebP was generated
ls -la assets/img/cover-*.webp
```

## Editorial Calendar & Staged Queue

When the user asks to "create a schedule" for a topic mix (e.g. fintech, AI, cybersecurity, ML, analytics) anchored on reports of real incidents, three artifacts make the schedule self-executing:

1. **`editorial-calendar.md` at the repo root** (tracked) — markdown table: date × theme × anchor event × status. Rotate themes per weekday (e.g. Mon analytics, Tue AI roundup, Wed AI security, Thu ML, Fri cybersecurity, Sat fintech incident deep-dive, Sun prevention playbook). Keep a **verified events library** in the same doc (incident name, date, figures, 2+ source URLs) so future posts reuse fact-checked anchors instead of re-researching. **Agent-side anchor banks:** `references/ai-fraud-incident-bank.md` (deepfake/AI-fraud class) and `references/ci-secrets-incident-bank.md` (CI/CD secrets class) — mirror new verified anchors there too. For the **prompt/prefix-cache reuse** class (chained block hashing, layout order, alignment leaks, one-changed-token damage, capacity vs multi-tenant working set, hit-rate-to-cost models), reuse `references/prefix-cache-harness.md` (added Oct 4 2026) plus its measured anchors instead of re-running the experiments. For the **structured-output / constrained-decoding** class (token masks, GBNF, JSON-schema-to-grammar coverage vs cost, fail-open grammars, the stdlib mask-demo recipe), reuse `references/constrained-decoding-bank.md` (added Sep 21 2026) instead of re-deriving the JSONSchemaBench/XGrammar/llguidance figures. For the **probability-calibration / reliability-audit** class (reliability tables, ECE/MCE, Brier decomposition, Platt/temperature/isotonic scaling, threshold selection from probabilities), reuse `references/calibration-audit-harness.md` (added Oct 7 2026) — numpy-only harness, verified fixture numbers, the source list, and the Guo Table 1 column-order trap. For the **tokenizer-cost / vocabulary-efficiency** class (tokens per byte across vocabularies, the subword penalty on non-English text, small-vocabulary open model releases), reuse `references/tokenizer-cost-harness.md` (added Oct 8 2026) instead of re-deriving the tokens-per-byte measurement — it carries the recipe, verified fixture numbers, the determinism hash and the base-vs-instruct bpb trap. For the **latency / load-testing / SLO** class (coordinated omission, closed-loop versus open-loop generators, Tene's fill-in correction, M/M/1 p99 = ln(100)/(1−ρ) service times, replica-variance studies, SLO-to-utilization inversion, Tail-at-Scale fan-out), reuse `references/load-test-latency-harness.md` (added Oct 9 2026) — it carries the verified fixture numbers, the correction function and the utilization tables. For the maternal-health / frontline-worker decision-support class (Africa digital-health deployments, maternal burden figures, evaluated phone-based CDS, alert-load and precision arithmetic), reuse `references/maternal-health-digital-ai-bank.md` (added Oct 10 2026) — it carries the verified Nigeria Maternal Health Multiplier anchors, the PROMPTS RCT domain indices and 74c figure, the m-mama cost comparison, the WHO ANC/GSMA caveats, and the reusable PPV-plus-action-budget recipe. For the LLM/agent application-security class (prompt injection, excessive agency, AI-assistant compromise in financial flows), mirror verified anchors into `references/llm-agent-red-team-incident-bank.md` (Blue41/Bunq €0.02 memo attack, Unit 42 in-the-wild IDPI, Morris II, WithSecure refund bot). For the **agent tool layer** class (MCP servers, tool poisoning, rug pulls, over-scoped tool credentials, unauthenticated MCP endpoints, cross-tenant tool bugs), mirror verified anchors into `references/mcp-security-incident-bank.md` (added Sep 15 2026): postmark-mcp first malicious server, Invariant Labs tool poisoning/rug pull/shadowing, Supabase `service_role` RLS bypass, CVE-2025-49596 / CVE-2025-6514 / CVE-2026-27825 / CVE-2026-33032, Asana cross-tenant, the NSA CSI MCP guidance PDF (fetch it via `r.jina.ai` — raw curl returns a 470-byte stub) and the OWASP MCP Top 10 — and check the red-team bank first, since its flagship anchors are consumed (Blue41 = Sep 2, CoSnitch = Sep 9). For ML-theme (Thu) drift/monitoring posts, reuse the verified PSI threshold sources, differentiated-angle map and demo recipe in `references/psi-drift-monitoring-bank.md` (added Sep 3 2026) instead of re-deriving them. For the alerting / on-call class (paging a reconciliation or integrity queue — money SLIs, burn-rate triggering, dedup/grouping, page budgets, runbook tables, forced sweeps), reuse the "Alerting / on-call / money-SLI anchors" section of `references/fintech-outage-incident-bank.md` (added Sep 13 2026): RBI harmonised TAT (T+1 / INR 100/day suo moto), SRE Workbook Table 5-6 burn-rate ladder plus the duration-alert failure case, SRE Book 6h-per-incident / 2-per-shift page budget, Visa Smarter STIP, EPC SCT Inst 10-second hard timeline, and the seed-robust page-count demo recipe — and check the reconciliation siblings first (`reconciliation-analytics-fintech` = what to compare, `anomaly-detection-reconciliation` = what to look for, `fintech-outage-post-mortem` = what to count after), stating the alerting/on-call differentiation in the intro. For the outage / operational-resilience class (Sat Fintech — post-mortems, degraded-mode failure, replatforming risk), mirror verified anchors into `references/fintech-outage-incident-bank.md` (added Sep 12 2026): Visa Europe 2018 (5.2M failed txs, blocked failover), TSB 2018 (£48.65M fine, BAU only in Dec), M-Shwari Nov 2025 + Feb 2026 (restored ≠ reconciled), AWS us-east-1 Oct 2025 (DNS race condition, ~15h), Uptime Institute 2026 cost stats, and the DORA/CBK/PS21-3 reporting clocks — plus the stdlib stranded-value + CUSUM demo recipe with its seed-robust numbers. For the batch/settlement input-integrity and break-aging class (Mon Analytics — control totals, trailer records, break aging, unclaimed end-state), reuse `references/settlement-control-totals-bank.md` (added Sep 14 2026): ACH Batch/File Control Record fields and the Bacs Submission/Input Report, CBK KEPSS §11.2 finality + §11.3(b)(ii) error-recall-by-indemnity + §11.3(f) partial acceptance, the Citi $81T / Revlon / fat-finger and Deutsche Bank €28bn input-control incidents, UFAA unclaimed-asset figures for aged breaks, and the five-gate stdlib demo recipe with its honest-trailer gotcha. For the mobile-money/API-security class (Fri Cybersecurity — Daraja, M-PESA integration, aggregator/BaaS risk), mirror verified anchors into `references/daraja-api-incident-bank.md` (added Sep 4 2026): Safaricom v. East African Data Handlers (KES 20.3M), Constitutional Petition E095/2026 ruling (KES 9.9M), Quest Web guide, The Star scheme explainer, Daraja mechanics sources — directly reusable for the third-party API/BaaS playbook slot and future payment-API posts.

**⚠️ Verify weekdays against the real calendar (verified Sep 1, 2026):** before
extending the calendar, confirm each date's actual weekday (`date -d YYYY-MM-DD
+%A`). A past session wrote the Week 3 table assuming Sep 1, 2026 = Monday and
shifted the whole rotation — Sep 1 is actually a TUESDAY (owned by the AI
Update cron), so its "Tue Sep 2 = AI Update" landed on the real Wednesday, etc.
A one-day shift mislabels which days the cron owns and cascades theme/day
mismatches. Never hand-arithmetic weekdays; derive them from `date`.
2. **`.scheduled/` files for the next 2–4 days** — the daily cron publishes them automatically. Never stage a Tuesday (Tuesday AI Update cron owns it); leave later calendar days empty for future sessions to fill.
3. **Resume/verify recurring crons** — e.g. the Tuesday AI Update cron may be paused from an earlier decision; `cronjob action=resume` it so Tuesdays are covered by automation, and note the resume in the calendar.

Event-anchored posts follow the same formula: verified incident (2+ sources, links inline) → anatomy → "how we can do better" controls. Drop unverifiable claims rather than softening them (fact-checking protocol above).

## Content Conventions

**Math (LaTeX):** Enable `math: true` in front matter.
- Inline: `$E = mc^2$`
- Display: `$$\theta = \theta - \alpha \nabla J(\theta)$$`

**Code Blocks:** Language-tagged fenced blocks with syntax highlighting. If the code contains `{{` or `}}`, wrap in `{% raw %}...{% endraw %}` (see pitfall #3 above).

**Mermaid Diagrams:** Enable `mermaid: true` in front matter.
````
```mermaid
graph LR
    A[Start] --> B[End]
```
````

**Chirpy Admonitions:**
```
> **Title**
> Content here
{: .prompt-info }    # Blue info box
{: .prompt-tip }     # Green tip box
{: .prompt-warning } # Yellow warning box
{: .prompt-danger }  # Red danger box
```

**Post structure:**
1. Title (H2 `##`) — first heading after front matter
2. Intro paragraph with key concept (use `.prompt-info` callout)
3. Section body with code/math/diagrams
4. Conclusion with key takeaways table
5. References section
6. Related posts links (use markdown links like `[text](/posts/slug/)`)

**Series convention:**
- First post in series: ends with "**Next in this series:**" prompt
- Middle posts: cross-link to previous and next using `[text](/posts/slug/)`
- Final post: wrap-up summary table with links to ALL posts in series

### Cross-Link Verification

Before publishing, verify ALL `/posts/` markdown links point to existing posts:

```bash
# List all post slugs
ls _posts/ | sed 's/^[0-9-]*//' | sed 's/\\.md$//' | sort

# Check for broken /posts/ links — every slug must match an existing filename
grep -rn "/posts/" _posts/ | grep -oP "/posts/[^\"/)]+" | sort -u
# Verify each slug exists in _posts/
for slug in $(grep -rn "/posts/" _posts/ | grep -oP "/posts/\\K[^\"/)]+"); do
  if ! ls _posts/*-${slug}.md >/dev/null 2>&1; then
    echo "BROKEN: ${slug} has no matching _posts/ file"
  fi
done
```

The slug is everything after the date in the filename. A link like `/posts/mlsecops-pipeline-security/` requires a file `_posts/*-mlsecops-pipeline-security.md`.

## Fact-Checking Protocol (MANDATORY)

After drafting ANY blog post, run this verification checklist before publishing:

**Script locations:** all helper scripts mentioned below (extract-web-text.py,
verify-post-code.py, verify-scheduled-posts.sh) live in the SKILL directory
`~/.hermes/skills/creative/blog-drafting/scripts/` — the repo has NO `scripts/`
dir of its own (verified Sep 1, 2026). Invoke with the full path, e.g.
`python3 ~/.hermes/skills/creative/blog-drafting/scripts/extract-web-text.py URL KEYPHRASE`.

### Claim Verification

```
❌ "Could potentially lead to..." → NOT acceptable. Find a real case or remove.
✅ "On May 15, 2026, researcher X demonstrated Y against Z..." → BACKED by source.
```

| Check | Tool/Approach |
|-------|---------------|
| Code claims actually run? | Execute the code in the post; verify output matches |
| "Constant defined = checked"? | `grep -rn CONST_NAME src/` — definition ≠ enforcement |
| CVE exists and matches? | Verify on NVD (nvd.nist.gov) — don't trust secondary sources |
| Paper result is real? | Check arXiv version, citation count, reproducibility |
| API behavior documented? | Read the actual docs, don't infer |
| Attack demonstrated or theorized? | Only published/confirmed attacks go in (no hypotheticals) |
| Dates and version numbers? | Verify against changelogs and release tags |

**Verifying code blocks in a drafted post (verified Aug 31, 2026):** run the
EXACT blocks from the file, not a re-typed copy. `scripts/verify-post-code.py`
strips `{% raw %}` wrappers, extracts every ` ```python ` fence, py_compile-checks
and runs each, and prints stdout for diffing against output quoted in the post.

**⚠️ Each block runs IN ISOLATION (verified Sep 19, 2026).** The verifier writes
every fence to its own temp file and executes it in a fresh interpreter — there is
no shared namespace between blocks. A demo split across two blocks (`helpers` in
block 1, the call to them in block 2) fails with `NameError` on the second block
even though a reader pasting both into one REPL sees it work. Make every block
self-contained: repeat the small helper functions, or keep the demo in one block.

**⚠️ Run the command EXACTLY as published, including the flag that makes it exit (verified Sep 20, 2026).** A demo command copied from a working session can still be wrong once published: `llama-cli` without `-st` (or `-no-cnv`) drops into interactive conversation mode and blocks forever waiting on stdin, so a reader pasting the block hangs with no output. Every published command must be re-executed verbatim from the file — same quoting, same flags, no re-typing from memory — and must terminate on its own. Multi-line string arguments are a second trap: a `-sys "..."` continuation split across lines embeds newlines and indentation into the prompt and changes the output, so hoist long prompts into shell variables on one line each.

**⚠️ Verify the PROSE numbers, not just the code (verified Sep 24, 2026).**
`verify-post-code.py` proves the blocks run; it does NOT prove the numbers you quoted in prose
match stdout. Write a second checker: extract every ```python fence (after stripping `{% raw %}`),
run each in a fresh interpreter, and assert every figure claimed in the surrounding prose appears
in that block's stdout. On Sep 24 this caught a mislabeled benchmark row (an I/O block asserted
against speed-block claims) that a read-through would have missed, and confirmed all 15 measured
figures in a 5-block post. Also note the block ORDER in the file is what indexes the check, not the
order you wrote them.

**⚠️ Timing benchmarks: quote one run, state the range (verified Sep 24, 2026).** Wall-clock
numbers on a throttling laptop CPU vary 2-3x run to run. Publishing a single run's ratios is fine
ONLY if the post also states the observed spread across runs ("17x in this run; 5x-20x across six
comparisons; the ordering never flipped") and the block itself measures `best_of(..., reps=3)`.
Seeded recall/accuracy numbers do not move — never re-quote those from your memory either; re-run and
assert (see the prose checker above).

**⚠️ A block that PRINTED a timing figure cannot be quoted (verified Oct 11, 2026).**
`check-quoted-output.py` diffs each python fence's stdout against the next fence byte-for-byte, so any
block printing a raw rate or duration makes the post unverifiable — the same block re-run gives
different bytes. Fix: measure in the block, print a **bound or verdict** instead of the number, and
carry the measured spread in prose. The Oct 11 PII post printed
`"...sweeps the 90,000,000-value space on one core in under 3 minutes: True"` from `best_of(3)`
(rate moved 749,029 to 1,500,479 sha256/s between runs), while the post's prose gave the two-minute
range. Verified deterministic across repeat runs with `md5sum` before committing.

**⚠️ A closing fence matches the fence regex too — pair openers with closers, never `findall` (verified Oct 25, 2026).** The natural `re.finditer(r'(?m)^```(\w*)[ \t]*$')` hits the CLOSING ` ``` ` as a block with an empty language, so `zip(matches[0::2], matches[1::2])` is the only correct pairing: index 0/1 = first block, 2/3 = second. Splitting on the fence line instead yields phantom `''`-language blocks, and an `(i, blocks[i+1])`-style loop that unpacks `(lang, body)` will silently index the *body string* (`q[1]` = second character) and report `quoted_match=False` on a post whose output is in fact byte-identical. Verify against a known-good post before believing a FAIL: on Oct 25 three drafted posts all reported 0/N matches and were 8/8 identical once the pairing was fixed.

**⚠️ An aggregator's publication date is not the event's date (verified Dec 1, 2026).** Roundup posts re-report old deals as the week's news with no marker. A "Anthropic $7B Louisiana data center" item dated Nov 30, 2026 sat in two newsletters; the Hut 8 press release's own masthead reads **Posted 12.17.2025**, and the Reuters URL carried `2025-12-17`. Before treating a deal as fresh, open the company press release and read its own posted date, then cross-check one wire URL slug for the year. Same class as the scale-figure ownership trap below: the number is real, the date belongs to someone else.

**⚠** `check-quoted-output.py` only pairs UNTAGGED output fences (verified Oct 11, 2026).
corpus (Oct 9 and Oct 10 posts) tags quoted output as ` ```text `, which the script does not count, so
it reports "N runnable blocks, 0 quoted-output blocks" and `PASS` on a post whose numbers were never
checked — a silent false negative, not a real pass. When a post uses ` ```text `, run the pairing check
inline before committing: collect fences with `^```(\w*)$`, pair each `python` body with the next
`text` body in file order, execute the python one in a temp file and compare `stdout.strip()` to the
quoted text. Quote the result in the publishing note (e.g. "stdout matches quoted output
byte-for-byte, 2/2 blocks").

**⚠️ Posts that quote measurements in MARKDOWN TABLES have no `text` fence to pair at all (verified
Oct 14, 2026).** House style puts measured results in markdown tables, so a measurement-heavy post
can contain zero quoted-output fences and still be unverified — `check-quoted-output.py` reports
"N runnable blocks, 0 quoted-output blocks" and PASS either way. Write the figure check instead:
extract every ```python fence (in file order), run each in a fresh interpreter, and assert that
every figure appearing in that block's table and surrounding prose is a substring of that block's
stdout. Bank the count in the publishing note (e.g. "78 quoted figures asserted against fresh
stdout of their own block, 4/4 blocks OK"). Also hash each block's stdout twice: identical md5
across repeat runs is what makes re-quoting a seeded figure safe, and any block that PRINTS a
wall-clock number must be rewritten to print a bound or verdict instead.

**⚠️ A vendor's speed claim is a claim about their implementation, not the format (verified Sep 24,
2026).** "Hamming distance costs 2 CPU cycles" and "7x faster than angular distance" describe
hardware-popcount inside a C++/SIMD engine. The same operation in numpy (byte-wise XOR + popcount
over a separate array) measured **5x-20x SLOWER than the plain BLAS float32 matmul** it is supposed
to beat (`np.unpackbits` path: 37x-78x slower). `np.bitwise_count` (NumPy 2.0+) is 4x-8x faster
than `unpackbits` with byte-identical distances. Before repeating a performance claim, run the
benchmark on the stack the reader will copy — and publish the losing result when it loses.

**⚠️ `{% raw %}` goes on its OWN line, before the fence (verified Sep 19, 2026).**
Writing ` ```python {% raw %} ` puts the tag in the info string: Jekyll treats it as
part of the language token, and the verifier's ` ```python\n ` regex then misses the
block entirely (reports "No ```python blocks found" on a post full of them). House
convention — the form used in `_posts/2026-06-15-agent-fundamentals.md` — is:

````
{% raw %}
```python
... code ...
```
{% endraw %}
````

**Mechanically diff quoted output, don't eyeball it.** A tokenizer script that
pairs fences with `r"^```(\w*)\s*$"`, runs each tagged block, and asserts its stdout
equals an untagged block byte-for-byte catches whitespace drift that a visual check
misses. Note the naive `r"```\n(.*?)```"` regex starts matching at a code block's
CLOSING fence and captures the prose after it — pair fences by alternating
tokens instead.
For numpy/sklearn blocks invoke with
`uv run --with=numpy --with=scikit-learn python3 scripts/verify-post-code.py POST.md`.
**A verify FAILURE whose only error is `ModuleNotFoundError` is a wrong invocation, not a broken post**
(verified Nov 15, 2026): a finished post sat uncommitted for a full day because the checker reported
"FAILED: 1 block(s)" when the block simply needed numpy. Read the failure text before abandoning a
publish; if it is a missing module, re-run under `uv run --with=<pkg>` and confirm the quoted `text`
fences still pair with their own block before committing.
Quote program output verbatim from the actual run (e.g. `z-score flags: 1
line(s); distributed lines caught: 0`) — never paraphrase it. On Aug 31 this
confirmed the exact quoted z-score/Isolation Forest output (seed 42) before
commit.

### Resource Pipeline for Fact-Checking

1. **Google Scholar** (scholar.google.com) — search paper claims by exact title
2. **NVD / CVE** (nvd.nist.gov) — verify every CVE reference
3. **sophon.at/papers** — AI safety/security paper summaries
4. **arXiv** (arxiv.org) — check latest version, retractions, errata
5. **GitHub repo** — check closed issues, security advisories, commit history
6. **H1 Hacktivity / Bugcrowd disclosed** — verify disclosed bug reports exist
7. **OWASP LLM Top 10** (genai.owasp.org) — verify vulnerability classifications
8. **PortSwigger Research** (portswigger.net/research) — verify web/API attack details
9. **web_extract unavailable?** (search-only extract backend) — fetch the article with curl and strip tags in python to confirm exact figures in the body; search snippets are NOT enough for quoted numbers. Use `scripts/extract-web-text.py URL [KEYPHRASE]` (curl + tag-strip + phrase-context in one call). Recipe + verified figure bank: `references/ai-fraud-incident-bank.md`

   **JS-gated sources (verified Sep 1, 2026):** some primary pages (e.g. openai.com) return only "Enable JavaScript and cookies to continue" to curl — the fetch "succeeds" but the body is ~10KB of nothing. Don't waste retries on the primary; jump to curl-friendly secondary coverage that quotes it (TechCrunch, CNBC, SCMP, Artificial Lawyer, Disrupt Africa, TechAfrica News, Simon Willison's blog all work with a browser UA). The OpenAI/Hugging Face breach report was verified via TechCrunch's article quoting the report verbatim + simonwillison.net's Black Hat timeline — never via openai.com itself.

   **Roundup-source bot walls (verified Sep 22, 2026):** `datacenterdynamics.com` (403), `technology.org` (403), `investing.com` (403), `japantimes.co.jp` (403), `agbi.com` (405) all reject `extract-web-text.py`/curl even with a browser UA, and `globenewswire.com` press releases sometimes time out. This does NOT mean the source is unusable: cite the URL (it opens in a browser) and body-verify each figure against two or more curl-friendly mirrors of the same wire story — a Reuters item was confirmed through CNA + WHBL + IndexBox + the IDB press release before its 5.1% / −20.9% figures were published. Record snippet-level-only verification in the calendar's publishing note.

**Reddit bot-wall (verified Sep 4, 2026):** reddit.com returns HTTP 403 to
   curl even with a browser UA, `.json` endpoints and old.reddit.com redirect to
   a "Welcome to Reddit" shell, and the browser tool lands on a "Prove your
   humanity" wall — full thread text is NOT retrievable by any of the usual
   fetch paths (extract-web-text.py fails, browser fails). Don't burn retries.
   The search-result snippet (title + first ~2 lines of description) IS
   retrievable and quotable: cite the thread by title/URL and restrict claims
   to what the snippet shows — e.g. r/nairobitechies "MPESA API hack traced to
   one line": the team rotated consumer key/secret but losses recurred until
   traced to one line of their own code. Phrase conservatively ("a widely
   shared thread reported...") and never invent details the snippet doesn't
   contain. Note in the post + calendar that the thread was cited at snippet
   level (bot-walled).

   **PDF, cert-failing and 401 sources (verified Sep 14, 2026):** primary rulebooks and press releases are often PDFs — `extract-web-text.py` mangles them into "KEYPHRASE NOT FOUND". Download with `curl -sL --max-time 60 -o f.pdf URL && pdftotext -layout f.pdf f.txt` (poppler is installed) and grep the text file; this is how the CBK KEPSS rules were read. Sites with a broken cert chain (e.g. kenyanews.go.ke) fail the same script with `SSL: CERTIFICATE_VERIFY_FAILED` — prefix the URL with `https://r.jina.ai/` to fetch a markdown copy. reuters.com now returns **HTTP 401 to curl** even with a browser UA: cite the Reuters URL (it opens in a browser) but body-verify the figures from a curl-friendly outlet (CBS, Guardian, AFP/phys.org, university write-ups).

   **Extract script tips (verified Sep 2, 2026):** `extract-web-text.py` returns
   one context chunk around your keyphrase — re-run with different keyphrases to
   pull other parts of a long article (e.g. keyphrase "phishing" for impact,
   "recommend"/"layered" for mitigations). "KEYPHRASE NOT FOUND" just means pick
   another phrase, not that the page lacks the content. **Figure-consistency
   check:** trust the article BODY over its subtitle/teaser — Blue41's subtitle
   said "€0.01" while the body (and the whole attack chain) said €0.02.
   **Attribution when the primary anonymizes:** if the primary source keeps an
   entity unnamed (Blue41's "a leading European bank") and a secondary names it
   (Developers Digest → Bunq), attribute the name to the secondary source:
   "Developers Digest identified the bank as Bunq."

### Post-Deployment URL Verification (via curl)

```bash
# Verify a specific post exists at its permalink
curl -s -o /dev/null -w "%{http_code}" https://ml.co.ke/posts/SLUG/

# Check the homepage lists the latest posts
curl -s https://ml.co.ke | grep -oP "(?<=/posts/)[^\"'/]+" | sort -u
```

### Image Path Verification (MANDATORY)

**All post `image.path` values must end in `.webp`**, never `.png` or `.svg`. A `.png` path in front matter produces a 404 on the live site.

```bash
# Before every push — catch .png references in image paths
grep -n "path:.*\.png" _posts/*.md
# Should return NO matches (excluding lqip base64 or favicon/logo)
```

If you find any, fix them:
```bash
sed -i 's|\.png"$|.webp"|' _posts/FILENAME.md
# Or use the path pattern:
sed -i 's|/assets/img/\(.*\)\.png|/assets/img/\1.webp|' _posts/*.md
```

This also applies when delegating post writing to subagents — always verify the image extension in the returned file.

### Jekyll Build Test (if possible)

```bash
# Catches Liquid errors, broken post_url, future-date skips
cd ~/ProG/ml-ke
JEKYLL_ENV=production bundle exec jekyll build 2>&1 | grep -i "error|warning|liquid|future|skipping"
```

**If `bundle` is not installed, skip the local build — and do NOT read a stale
`_site/` as build evidence** (verified Sep 3 2026: `_site/` held only one old
post from a previous build and falsely suggested the new post was skipped).
The GitHub Actions build + Actions API are authoritative; locally, the static
checks (post_url tags, cover: keys, .png paths, cross-links, code-block
execution) are the substitute.

## Available Research Sources for New Content

- **Google Scholar**: scholar.google.com — search by paper title for latest version
- **sophon.at/papers**: sophon.at/papers — curated AI safety/security papers
- **CVE/NVD**: nvd.nist.gov — verify all CVE references
- **OWASP Gen AI**: genai.owasp.org — LLM vulnerability taxonomy
- **arXiv**: arxiv.org — latest ML security preprints
- **H1 Hacktivity**: hackerone.com/hacktivity — disclosed bug bounty reports
- **Bugcrowd Disclosed**: bugcrowd.com/bug-bounty-list — public writeups
- **PortSwigger Research**: portswigger.net/research — web security deep dives
- **The Hacker News**: thehackernews.com — AI breach coverage
- **Hugging Face API**: `curl -s https://huggingface.co/api/models/<org>/<name>` — `createdAt` and `lastModified` are the authoritative dates a weight release went public, and `downloads`/`likes`/`cardData.license` are quotable at check time. Secondary write-ups disagree on release dates (Nov 10 2026: one said weights landed 2 Nov, another 4 Nov); the API settled it at `2026-11-02T04:13:51Z`. Cite the API date, not the article's. **For release-analysis posts, also pull `cardData.language` and the `license:` tag from `tags`, and compare `createdAt` against the announcement date** (Nov 22 2026: Orange's "five Wolof models released 17 Nov" repos were public 9 Oct–16 Nov). Counts taken from prose descriptions drift — tiny-aya-earth's card lists 67 languages while write-ups said 101, and InkubaLM's metadata carries 6 codes for 5 African languages. Report what the artifact says, with the repository as the source.
- **FireTail AI Breach Tracker**: firetail.ai/ai-breach-tracker
- **MLSys/NVIDIA Technical Blog**: developer.nvidia.com/blog — ML engineering content

## Topic Scouting

For new post ideas, load the `topic-scouting` skill which covers:
- Scanning Google Scholar and sophon.at/papers for trending AI security research
- Tracking CVE publications for ML/AI vulnerabilities
- Monitoring Hacker News and The Register for AI breach incidents
- Identifying gaps in existing blog series coverage
- Cross-referencing OWASP LLM Top 10 updates for new vulnerability classes

## Deployment

### Direct Publishing (single post)

```bash
git pull origin main  # Always pull first — remote may have new posts
git add _posts/YYYY-MM-DD-title.md
git commit -m "Add post: Short title"
git push origin main
```

### Batch Publishing (10-day series via cron)

**⚠️ TUESDAY RULE: Never schedule posts for Tuesdays.** The Tuesday AI Update cron (job a658b981983a, fires 14:00 EAT) auto-generates a Global AI Roundup via web search. Any pre-written post on a Tuesday will collide with this. Move Tuesday-scheduled posts to Monday or Wednesday.

**Off-peak scheduling (since Aug 2026):** DeepSeek introduced peak/off-peak API billing (peak EAT 04:00–07:00 & 09:00–13:00, off-peak = half price after 13:00 EAT). All LLM-consuming crons must run AFTER 13:00 EAT: blog-poster at 14:05 EAT (`05 14 * * *`), tuesday-ai-update at 14:00 EAT (`0 14 * * 2`), weekly skills sweep 15:00 EAT, ATLAS daily sync 14:00 EAT.

For pre-written posts that should publish one per day:

1. Write all posts to `.scheduled/YYYY-MM-DD-slug.md` (one per day)
2. Stage all cover images and assets in a single commit
3. **`.scheduled/` files ARE tracked in git** — the cron will `mv` them to `_posts/`,
   and you must handle the resulting deletion (see cleanup step below)
4. Set up a cron job that fires daily at 14:05 EAT:

```
Schedule: 05 11 * * *  (= 14:05 EAT = 11:05 UTC)
Skills: blog-drafting
Deliver: origin,all
```

The cron moves one `.scheduled/` file matching today's date to `_posts/`, then
stages the new post (and implicitly the deletion from `.scheduled/` via
`git add -A`), commits, and pushes. If a day was missed, it publishes the
earliest remaining file as catch-up. After all files are published, it reports
"Series complete!" and stops.

**Pre-publish verification (MANDATORY before the publish commit):** The cron
must verify both that `post_url` tags are absent and that the cover WebP exists.
Use this corrected cron script template:

```bash
#!/usr/bin/env bash
# Cron publish script — safe against unstaged .scheduled/ deletions and missing covers
TODAY=$(date +%Y-%m-%d)
cd ~/ProG/ml-ke

# Pre-flight: auto-fix post_url tags in remaining scheduled posts (cron has no user to ask)
if grep -rn "post_url" .scheduled/ 2>/dev/null; then
  echo "FIXING: post_url tags found in .scheduled/ — batch converting to markdown links..."
  for f in .scheduled/*.md; do
    sed -i 's|{% post_url [0-9\-]*-\([-a-z0-9]*\) %}|/posts/\1/|g' "$f"
  done
  # Verify fix succeeded
  if grep -rn "post_url" .scheduled/ 2>/dev/null; then
    echo "ERROR: some post_url tags could not be auto-fixed — aborting"
    exit 1
  fi
  echo "FIXED: all post_url tags converted to markdown links"
fi

# Find today's scheduled post
MATCH=$(ls .scheduled/${TODAY}-*.md 2>/dev/null | head -1)

if [ -n "$MATCH" ]; then
  # Strip the full date prefix (YYYY-MM-DD-) to get the slug
  # sed 's/^[0-9]*-//' would only strip the year — must use [0-9-]* to remove all leading digits and dashes
  SLUG=$(basename "$MATCH" | sed 's/^[0-9-]*//; s/\.md$//')

  # Verify cover WebP exists (generate from SVG if not)
  if [ ! -f "assets/img/cover-${SLUG}.webp" ]; then
    if [ -f "assets/blog/cover-${SLUG}.svg" ]; then
      echo "Generating missing cover WebP from SVG..."
      uv run --with=cairosvg,with=pillow python3 -c "
import cairosvg, io
from PIL import Image
png = cairosvg.svg2png(url='assets/blog/cover-${SLUG}.svg', output_width=1200, output_height=630)
Image.open(io.BytesIO(png)).convert('RGB').save('assets/img/cover-${SLUG}.webp', 'WEBP', quality=85)
      "
    else
      echo "WARNING: No cover at assets/blog/cover-${SLUG}.svg either — proceeding without cover image"
    fi
  fi

  mv "$MATCH" _posts/
  # git add -A stages both the new _posts/ file AND the .scheduled/ deletion
  git add -A
  git commit -m "Publish: ${TODAY}-${SLUG}"
  git pull --rebase origin main
  git push origin main
  echo "PUBLISHED: ${TODAY}-${SLUG}"
  exit 0
fi

# No match for today — take first remaining, rewrite its date
FIRST=$(ls .scheduled/*.md 2>/dev/null | head -1)
if [ -z "$FIRST" ]; then
  echo "All posts published! Nothing to do."
  exit 0
fi

BASENAME=$(basename "$FIRST")
OLD_DATE=$(echo "$BASENAME" | grep -oP '^\d{4}-\d{2}-\d{2}')
SLUG=$(echo "$BASENAME" | sed "s/^${OLD_DATE}-//; s/\.md$//")

# Rewrite front matter date and rename file to today
sed -i "s/date: $OLD_DATE/date: $TODAY/" "$FIRST"
NEW_NAME=$(echo "$BASENAME" | sed "s/$OLD_DATE/$TODAY/")

# Verify cover WebP exists before moving
if [ ! -f "assets/img/cover-${SLUG}.webp" ]; then
  if [ -f "assets/blog/cover-${SLUG}.svg" ]; then
    echo "Generating missing cover WebP from SVG..."
    uv run --with=cairosvg,with=pillow python3 -c "
import cairosvg, io
from PIL import Image
png = cairosvg.svg2png(url='assets/blog/cover-${SLUG}.svg', output_width=1200, output_height=630)
Image.open(io.BytesIO(png)).convert('RGB').save('assets/img/cover-${SLUG}.webp', 'WEBP', quality=85)
    "
  fi
fi

mv "$FIRST" "_posts/$NEW_NAME"
git add -A
git commit -m "Publish (date-fixed): $NEW_NAME"
git pull --rebase origin main
git push origin main
echo "PUBLISHED (date-fixed): $NEW_NAME"
```

### Multi-Series Scheduling

For 20+ posts across multiple series, name files with sequential dates
spanning the full run. The cron treats them as one flat queue — it publishes
the file whose date matches today, regardless of which series it belongs to.

**Pattern:** One continuous date range across all series:
```
.scheduled/2026-06-15-agent-fundamentals.md        # Series A, post 1
.scheduled/2026-06-16-agent-memory-systems.md       # Series A, post 2
...
.scheduled/2026-06-21-agent-security.md              # Series A, post 7
.scheduled/2026-06-22-african-ai-landscape.md        # Series B, post 1
...
.scheduled/2026-07-04-ml-monitoring.md               # Series C, post 6
```

**Batch creation workflow (proven for 14 posts):**
1. Delegate each series to a parallel subagent via `delegate_task` (3 agents max)
2. Each subagent writes its posts (6–7 each) to `.scheduled/`
3. Add SVG covers via a 4th delegation (or include with posts)
4. **Run pre-publish verification** — `bash scripts/verify-scheduled-posts.sh` — this catches `{% post_url %}` tags, `cover:` format errors, missing WebP covers, and wrong image path extensions (see Pitfall #6 and #9)
5. Fix any issues found:
   - `{% post_url %}` tags → batch `sed` conversion
   - `cover:` in front matter → batch Python fix (see Pitfall #9)
   - Missing WebP covers → generate from SVG using `uv run --with=cairosvg...`
6. Commit all `.scheduled/` + `assets/blog/cover-*.svg` in one batch commit
7. The existing daily cron picks them up automatically starting with the earliest date

**IMPORTANT — cleanup after publish:** The old cron script did `git add "_posts/$BASENAME"` which missed the `.scheduled/` deletion. The **corrected script** above uses `git add -A` which stages both the new post and the deletion in one commit — no separate cleanup needed.

If you're using the old script pattern and get unstaged `.scheduled/` deletion: commit it:

```bash
git add -A
git commit -m "Clean up staged scheduled file for YYYY-MM-DD"
git push origin main
```

**If push protection blocks (secret in history):** See Pitfall #6 above. The dirty
working tree from the `mv` may require `git stash` before the rebase, and the
`.scheduled/` cleanup commit must follow the force push.

**Telegram delivery:** Use `deliver: origin,all` to notify both the current chat and Telegram (@Pro_Grammar254) on each publish.

**⚠️ SSH port 22 to github.com can be filtered on this host (verified Oct 14, 2026).** When
`git pull` or `git push` dies with `ssh: connect to host github.com port 22: Connection timed out`,
the remote is fine — GitHub's SSH endpoint on 443 still authenticates. Do NOT report a failed
publish and do NOT re-clone or touch credentials; re-run the git command with:

```bash
export GIT_SSH_COMMAND="ssh -o HostName=ssh.github.com -p 443 -o ConnectTimeout=20"
# then git pull --rebase / git push as usual
git ls-remote origin HEAD   # cheap reachability probe before a real push
```

There is normally no `~/.ssh/config` on this box, so pass the override per command or export it for
the session. Confirm local and remote HEADs match (`git rev-parse HEAD origin/main`) before assuming
remote commits are missing.

### Custom Domain Health Check

Before running post-deploy verification, check that the custom domain actually
resolves to the GitHub Pages blog. `ml.co.ke` has been observed in three
states:

| State | Symptom | Impact on Verification |
|-------|---------|----------------------|
| **Working** | Blog content served | All methods work |
| **Parked (Sedo)** | Registrar landing page | Homepage curl succeeds but shows parked content (false `grep` negatives) |
| **DNS not resolving** | `Could not resolve host: ml.co.ke` | **All DNS-based methods fail** — only Actions API works |

The domain has degraded over time (working → parked → unresolving). The
**Actions API is now the only reliable verification method** — use the
fallback as primary.

**PRIMARY (always works): verify via GitHub Actions API**

**GitHub's unauthenticated API rate-limits this host (verified Dec 1, 2026).** `curl api.github.com/.../actions/runs` returns HTTP 403 `API rate limit exceeded for <ip>` intermittently, which reads like a failed build if you only check the exit code. `gh` is authenticated as BongweKE here — prefer `gh run list --limit 3` (shows status, conclusion, commit subject, run id, duration), and treat a 200 on the live permalink as the authoritative check.

```bash
# PRIMARY (always works): verify via GitHub Actions API
curl -s "https://api.github.com/repos/ml-ke/ml-ke/actions/runs?per_page=1" | \
  python3 -c "import sys,json; r=json.load(sys.stdin)['workflow_runs'][0]; print('Build:', r['status'], r.get('conclusion') or '-', 'sha='+r['head_sha'][:8])"

# OPTIONAL (may fail if DNS is broken): quick check domain health
curl -svo /dev/null "https://ml.co.ke" 2>&1 | grep -q "Could not resolve" && \
  echo "⚠️  DNS broken — skip homepage checks" || \
  curl -s https://ml.co.ke | grep -c "jekyll-theme-chirpy\|Chirpy\|ml-ke\|Model Serving\|posts" || \
  echo "⚠️  No blog content detected — domain may be parked/offline"

# GitHub Pages user-site fallback (may 404 if CNAME is enforced)
curl -s -o /dev/null -w "GitHub Pages: %{http_code}" "https://ml-ke.github.io/"
```

If the custom domain is broken (parked or unresolving), the post IS still
published to the repo and the Actions build completes successfully — the site
just isn't reachable at the custom domain until DNS is fixed.

See `references/custom-domain-troubleshooting.md` for full diagnosis and fix
steps including the DNS state timeline and the "DNS not resolving" symptom.

### Post-Deploy Verification

**Use the Actions API as primary verification.** The custom domain `ml.co.ke`
may not resolve at all (see "Custom Domain Health Check" above). DNS-dependent
methods (homepage curl) are fallback-only.

```bash
# PRIMARY: Verify via Actions API (always works, even when DNS is broken)
curl -s "https://api.github.com/repos/ml-ke/ml-ke/actions/runs?per_page=3" | \
  python3 -c "
import sys,json
for r in json.load(sys.stdin).get('workflow_runs', []):
    print(f'  {r[\"status\"]:10s} conclusion={r.get(\"conclusion\") or \"-\":10s} sha={r[\"head_sha\"][:8]}')
"

# FALLBACK: Check homepage (only if DNS resolves — may fail silently)
curl -s https://ml.co.ke | grep -oP "(?<=/posts/)[^\"'/]+" | sort -u 2>/dev/null || \
  echo "Custom domain unreachable — Actions API verification above is authoritative"
```

### GitHub Pages Deployment Timing (CRON-KNOWN ISSUE)

GitHub Pages does NOT deploy instantly. After `git push`, the site needs:
- **~10-30s** for the GitHub Actions `pages-build-deployment` workflow to build and deploy
- **Additional seconds** for CDN propagation (Cloudflare/Cache)

**Direct permalink verification (`curl /posts/slug/`) will return 404** during this window, even though the push succeeded. The **homepage** (`curl -s https://ml.co.ke`) is served from the previous deployment and works immediately — use it as a canary.

**Recommended verification sequence (cron-safe, no false negatives):**

```bash
# 1. Verify push succeeded first (always works)
git log -1 --oneline

# 2. Check build status via GitHub Actions API (always works, DNS-independent)
#    The deployments API returns the PREVIOUS deployment until the build finishes.
#    Use actions/runs for real-time status with the correct head_sha.
curl -s "https://api.github.com/repos/ml-ke/ml-ke/actions/runs?per_page=3" | python3 -c "
import sys, json
for r in json.load(sys.stdin).get('workflow_runs', []):
    print(f'  {r[\"status\"]} conclusion={r.get(\"conclusion\") or \"-\"} sha={r[\"head_sha\"][:8]}')
" 2>/dev/null
# The latest run should show \"in_progress ...\" → \"completed success ...\"

# 3. Check the homepage (DNS-dependent — may silently fail if ml.co.ke unresolving)
curl -s https://ml.co.ke 2>/dev/null | grep -oP "(?<=/posts/)[^\"'/]+" | sort -u | grep -i "SLUG" || \
  echo \"Homepage check skipped — DNS may be broken, Actions API is authoritative\"
# If the slug is listed, the new deploy has reached the homepage CDN

# 4. Retry the direct permalink (may 404 for first ~45s)
for i in 1 2 3; do
  CODE=$(curl -s -o /dev/null -w \"%{http_code}\" \"https://ml.co.ke/posts/SLUG/\" 2>/dev/null)
  if [ \"$CODE\" = \"200\" ]; then
    echo \"✅ Post live at /posts/SLUG/ (attempt $i)\"
    break
  fi
  echo \"  Attempt $i: $CODE — waiting 15s...\"
  sleep 15
done
```

**What NOT to do:** Do NOT report a failure to the user or abort the cron if the initial `curl` to the direct permalink returns 404 — this is normal CDN propagation delay. Do NOT assume the homepage is reachable (DNS may be broken). The push succeeded, the Actions run will show "completed success", and that is the authoritative verification. The direct permalink 404 during the first ~45-75s is normal GitHub Pages CDN propagation delay.

**Key timing observations from production runs:**
- Build workflow status → "completed success": ~34-85s after push (varies with build load; heavier loads push toward the upper bound)
- Homepage listing updates: ~30-85s after push (same window as build success)
- Direct permalink returns 200: ~45-85s after push (CDN propagation tail)

**July 1, 2026 data point:** Build was still `in_progress` at 60s, hit `completed success` between 60-80s (~80s total). This is within the expected range for heavier build load days.

#### A `cancelled` run is NOT a failed publish — the ATLAS backup cron races this repo

The **ATLAS backup cron pushes to this same `ml-ke` repo** and fires around **14:05 EAT**, the exact
minute the blog cron finishes. GitHub cancels the in-progress workflow for a SHA as soon as a newer
commit lands on the branch, so a healthy publish routinely shows up as:

```
   Build and Deploy   completed  conclusion=cancelled sha=<your post commit>
   Build and Deploy   completed  conclusion=success   sha=<backup commit, 1 min later>
```

The `success` run is on a **descendant** of your post commit, so the Pages deployment includes the
post. Observed Sep 15, 2026 (post `632349f4` cancelled; backup `2e8438af` success 49s later) and
Sep 14 (`05e77fd5` cancelled → `94fed0b9` success).

**Correct verification when your own SHA shows `cancelled`:**

```bash
# 1. Is the post blob on origin despite the cancelled run?
git ls-tree origin/main _posts/YYYY-MM-DD-slug.md      # must print a blob line
# 2. Is the newest SHA's run a success?
curl -s "https://api.github.com/repos/ml-ke/ml-ke/actions/runs?per_page=3" | python3 -c "
import sys,json
for r in json.load(sys.stdin).get('workflow_runs',[]):
    print(f\"  {r['status']:10s} conclusion={str(r.get('conclusion')):9s} sha={r['head_sha'][:8]}\")
"
# 3. Authoritative check — the live permalink
curl -s -o /dev/null -w "%{http_code}\n" https://ml.co.ke/posts/SLUG/
```

Do **not** re-push a rebuild trigger, and do not report a publish failure, on a `cancelled` run alone.
Re-triggering for a transient `failure` is still correct (Pitfall #8); re-triggering for a
supersession `cancelled` just adds another commit to the race.

#### Retrying a Failed Deployment

If the deploy step fails (e.g., transient `actions/deploy-pages@v4` failure that resolves on retry):

1. **First try: `gh` CLI re-run (fastest)** — only works if `gh` is authenticated:
   ```bash
   gh run rerun <run-id> --failed
   ```

2. **Without `gh`: tracked file workaround** — see **Pitfall #8** above for the exact steps using `.github/rebuild-trigger.txt`.

3. **What NOT to do:**
   - `git commit --allow-empty` — silently produces zero workflow runs (Pitfall #8)
   - Reporting failure to the user — the build step succeeded; only the deploy step failed transiently

## Available Series

See `references/blog-series-list.md` for the current series lineup and publication status.

## Recurring Content: Daily Post Lane — positive AI stories & tutorials (since 2026-09-16)

The daily `blog-poster` cron no longer publishes a fintech/bank-hack **incident
rotation** — that schedule was retired by the user ("no more dark content"; the
NCBA-anchored incident pipeline and the AI Crime Watch series both stopped).
Every daily run now writes ONE **positive or useful** post:

- **Lane A — positive AI story**: one concrete, verified, recent (<=21 days)
good-news development (AI improving health/agriculture/education/accessibility,
research breakthroughs, open releases that help builders, African/Asian/European
wins). 2+ body-level sources; never crime, breach, fraud or outage material.
- **Lane B — AI/ML/ML-engineering tutorial**: a hands-on technique
(evaluation, RAG, fine-tuning, quantization, serving, drift monitoring, agents,
MLOps). The agent MUST run the code and quote stdout verbatim.

Rules that differ from the old rotation:
- **Skip Tuesdays** — `tuesday-ai-update` owns the day; the cron reports and stops.
- **Staged files still win**: if `.scheduled/` holds a file dated today, publish it
first (legacy queue) so nothing is orphaned; the self-contained lane only runs
when the queue has no match, which removes the old "queue ran dry -> silent
gap" failure mode.
- **Alternate lanes** and grep `_posts/` for the subject before writing —
repeat coverage is the #1 rejection reason.
- The AI Crime Watch crons are **paused**; do not create crime-series posts here.

## Recurring Content: Tuesday AI Update

A weekly Global AI Roundup publishes every Tuesday at 12:00 EAT. The cron job (ID: a658b981983a) researches AI news across all 7 regions and writes directly to `_posts/`. See `references/global-ai-roundup-format.md` for structure.

**Word budget (verified Sep 22, 2026):** the Tuesday prompt targets 600–900 body words. Calibrate on the two most recent Tuesday posts, measured with the Ref block INCLUDED: Sep 15 = 894 total (60 refs), Sep 8 = 893 (no refs). So the real target is **~890 total, ≤900**. A six-region roundup with 15–17 inline links lands 950–1,260 on the first two drafts; expect 3–4 trim passes and reach it by (a) collapsing the intro to 2 sentences that name the week's three headline items, (b) keeping the References list to 3–5 entries since every fact is already inline-linked, (c) trimming adverbs and "the week's …" framing rather than dropping facts, and (d) shortening the Spotlight to ~4 sentences ending on the unaudited/company-claim caveat. A 26%–40% overshoot is normal before trimming; never ship 1,000+ words on this lane.

First drafts routinely overshoot (~940). Count body words EXCLUDING front matter before committing — overshoot means trim, not ship:

```bash
python3 -c "
import re
with open('_posts/2026-09-01-tuesday-ai-update.md') as f: content = f.read()
body = re.sub(r'^---\n.*?\n---\n', '', content, flags=re.S)
print(len(re.findall(r'\S+', body)), 'words')
"
```

Trims that keep every fact: drop meta/transition sentences ("Here is the global roundup."), use `$84M`/`$1.2M` instead of "million", tighten redundant attributions ("a collaboration" not "a strategic collaboration"), remove closing meta notes (the "links are inline above" footer is not required).

## Content Strategy: News-to-ML Conversion

When a major business/infrastructure investment is announced (e.g., Dangote's $46B expansion), extract the ML angle by:
1. Identifying the company's data infrastructure (cloud, IoT, data lakes)
2. Finding comparable ML ROI from global peers
3. Calculating opportunity at the company's scale
4. Structuring as actionable ML opportunity areas with real code snippets

See `references/news-to-ml-angle.md` for the full pattern with the Dangote template.

## Image Optimization Pipeline (Hydroxide)

### The Problem

The blog's old `assets/BlogPhotos/` images were **5-6 MB each** at 2752×1536 resolution — 40 MB of images blocking page loads. Even SVGs have rendering overhead on some browsers. The Chirpy theme also does NOT natively optimize or resize images.

### The Pipeline

Three scripts in `tools/` form a complete optimization pipeline:

```
tools/generate_covers.py           # Step 0: Generate SVG covers (if starting fresh)
tools/optimize_images.py           # Step 1: Resize → WebP → LQIP
  ├── Resizes to max 1200px wide (LANCZOS)
  ├── Converts to WebP at quality 85
  ├── Generates LQIP (20px-wide WebP → base64 → .txt files)
  └── Output to /assets/img/ and /assets/img/lqip/
tools/update_frontmatter.py        # Step 2: Rewrite all _posts/ front matter
  ├── Sets image.path → /assets/img/<slug>.webp
  ├── Sets image.lqip → data:image/webp;base64,<encoded>
  └── Adds image.alt text
tools/add_alt_text.py              # Step 3: Fix alt text if stripped
```

### Results

| Metric | Before | After |
|--------|--------|-------|
| Format | PNG / SVG | WebP |
| Resolution | 2752×1536 | 1200×630 |
| Old images | 5-6 MB each | 60-128 KB each |
| New covers | 50-72 KB | 13-17 KB |
| Total page weight | ~40 MB | ~813 KB |
| Perceived load | White box while waiting | LQIP blurry preview instantly |

### LQIP Front Matter Format

Chirpy v7+ supports the `lqip` field in the post's `image:` front matter block. The value is a full data URI:

```yaml
image:
  path: /assets/img/post-slug.webp
  alt: Description of image
  lqip: data:image/webp;base64,UklGRnIAAABXRUJQVlA...
```

The LQIP is a 20px-wide WebP encoded as base64 and embedded directly in the page HTML. The Chirpy theme renders it as a CSS background before loading the real image, so the user sees a blurry preview instantly.

### Image Storage Convention

| Directory | Contains | Managed By |
|-----------|----------|------------|
| `assets/blog/` | Source SVGs (for regeneration) | `generate_covers.py` |
| `assets/img/` | Production WebP images | `optimize_images.py` |
| `assets/img/lqip/` | LQIP base64 text files | `optimize_images.py` |
| `assets/BlogPhotos/` | REMOVED — was 40MB of unoptimized originals | Delete on migration |

### Workflow for New Posts

```bash
# 1. Write the post to _posts/ or .scheduled/
# 2. Generate cover SVG at assets/blog/cover-<slug>.svg
# 3. Convert SVG to WebP (see "SVG → WebP Conversion" below)
# 4. Verify front matter image.path points to /assets/img/cover-<slug>.webp
# 5. Commit both the post and assets/img/cover-<slug>.webp
```

Or for a single new cover: manually place SVG in `assets/blog/`, then run the SVG→WebP conversion below.

### SVG → WebP Conversion (Without the Pipeline)

When the full pipeline isn't available (no Python tools venv), use `uv run --with=` to run cairosvg + Pillow without creating a disposable venv:

```bash
# Convert a single SVG to 1200×630 WebP (no temp venv needed)
uv run --with=cairosvg --with=pillow python3 -c "
import cairosvg, io, os
from PIL import Image
SLUG = 'cover-slug'  # change to your slug
png = cairosvg.svg2png(url=f'assets/blog/{SLUG}.svg', output_width=1200, output_height=630)
Image.open(io.BytesIO(png)).convert('RGB').save(f'assets/img/{SLUG}.webp', 'WEBP', quality=85)
print(f'Saved assets/img/{SLUG}.webp ({os.path.getsize(f\"assets/img/{SLUG}.webp\")/1024:.0f} KB)')
"
```

This is the same invocation used in the cron script — no venv management needed.

**Faster fallback — ffmpeg (verified Aug 2026):** if `uv`/cairosvg/Pillow aren't
handy, `ffmpeg` is usually already installed and converts SVG→WebP in one shot
(1200×630 output, no temp venv, no Python deps):

```bash
# Convert a single SVG to 1200×630 WebP — no cairosvg/PIL needed
ffmpeg -y -loglevel error -i assets/blog/cover-slug.svg \
  -vf "scale=1200:630" -c:v libwebp -quality 80 assets/img/cover-slug.webp
# Verify it's a real WebP: file assets/img/cover-slug.webp → "RIFF ... Web/P image, VP8 encoding"
file assets/img/cover-slug.webp
```

Test `ffmpeg -version` first; the SVG decoder is built in on most distro builds.
Use this as the primary one-liner, and the `uv run --with=cairosvg` variant when
ffmpeg isn't available.

Always verify the WebP exists at `assets/img/` before pushing. The front matter `image.path` must point to `/assets/img/cover-slug.webp` — not the SVG source at `assets/blog/`.

### Batch Cover Generation (multi-post backfills)

For 3–10 posts at once, don't hand-write N SVGs. Write ONE Python generator (e.g. `tools/gen_backfill_covers.py`) with a shared `base(title, subtitle, accent, elements)` template function and a per-slug dict of central-element SVG fragments — each post still gets a unique metaphor via its own element group + accent color. Then convert with an ffmpeg loop and amp-escape check:

```bash
python3 tools/gen_backfill_covers.py
for s in slug-a slug-b slug-c; do
  ffmpeg -y -loglevel error -i assets/blog/cover-${s}.svg \
    -vf "scale=1200:630" -c:v libwebp -quality 80 assets/img/cover-${s}.webp
done
grep -Pn '>[^<]*&[^a]' assets/blog/cover-*.svg   # amp-escape check BEFORE converting
```

Escape `&` as `&amp;` in every title/subtitle string inside the generator — unescaped ampersands in SVG text break cairosvg/ffmpeg (see Pitfall #9). This produced 7 verified unique covers for the Aug 2026 backfill in one pass.

## Asset Paths

| Directory | Use | Example |
|-----------|-----|---------|
| `/assets/img/` | **Production WebP images** (all posts should use this) | `gradient-descent.webp` |
| `/assets/img/lqip/` | LQIP base64 placeholder text files | `gradient-descent.txt` |
| `/assets/blog/` | SVG source files (for regeneration) | `cover-kg-embeddings.svg` |

All post `image.path` values should point to `/assets/img/<slug>.webp`.

### Chirpy Image Troubleshooting

If images don't appear on the homepage or show broken URLs, see `references/chirpy-image-troubleshooting.md` for:
- The `baseurl: ""` fix (protocol-relative `//assets/` bug)
- LQIP lazy-loading debugging (data-src swap)
- Browser cache busting
- Quick verification curl commands
