# Liquid and build pitfalls that stop the deploy

Companion to SKILL.md Pitfall #3. Read this before pushing a post that quotes a templating keyword.

## The two severities

| Input | Result | Does the deploy continue? |
|---|---|---|
| `{{` / `}}` inside a fenced code block (f-string braces, JSON) | `Liquid Warning: Liquid syntax error` | Yes, only noisy |
| An unknown `{% tag %}` anywhere in the file | `Liquid Exception: Liquid syntax error (line N): Unknown tag 'x'` + exit 1 | No, whole build fails |

Jekyll runs Liquid over the **entire document** before markdown: front matter, prose, table cells,
inline code spans and fenced blocks alike. Backticks are not an escape mechanism. A `{% tag %}` written
inside a markdown table cell will be executed as a tag.

## The incident (2026-12-07)

A tutorial quoted the TRL chat-template markers in a comparison table:

```markdown
| TRL `SFTTrainer` | ... | Chat template must carry `{% generation %}` / `{% endgeneration %}` ... |
```

Build output, at the END of a ~40-line Ruby backtrace that hides the cause:

```
Liquid Exception: Liquid syntax error (line 381): Unknown tag 'generation' in _posts/<slug>.md
```

## The fix

Wrap each tag in a raw block, inside the backticks. It renders as literal code and nothing leaks:

```markdown
`{% raw %}{% generation %}{% endraw %}`
```

Verified live: the page serves `<code>{% generation %}</code>`, and `grep 'raw %}'` on the rendered
HTML returns nothing.

## The pre-push gate

There is no Ruby on this box, so no local `jekyll build` is possible and this static check is the only
defence. Strip raw spans, then assert nothing Liquid-shaped remains:

```bash
python3 - <<'EOF'
import re
p = '_posts/YOUR-POST.md'
t = open(p).read()
t = re.sub(r'\{%\s*raw\s*%\}.*?\{%\s*endraw\s*%\}', '', t, flags=re.S)
tags = re.findall(r'\{%[^%}]*%?\}', t)
braces = re.findall(r'\{\{', t)
print('tags left:', tags)
print('braces left:', braces)
EOF
```

Both lists must be empty. A `{{`-only grep is not enough; that check passed on the post that failed the
build.

## Reading a failed run

`gh run view <id> --log-failed | grep -iE "error|liquid|exception" | grep -v "from /"` — filtering out
the Ruby `from /...` frames is what surfaces the one-line cause.
