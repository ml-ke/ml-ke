# Subject-overlap checks before writing a Lane post

Run all three before committing to a subject. Each one catches a different failure mode.

## 1. The grep must not be truncated

```bash
cd ~/ProG/ml-ke
grep -ril -E "<keyword-a>|<keyword-b>" _posts/ | wc -l      # count first
grep -ril -E "<keyword-a>|<keyword-b>" _posts/              # then read the whole list
ls _posts/ | grep -i "<keyword>"                            # and the slug form
```

`| head` on this grep hides the post that owns the subject. Verified Dec 5, 2026: `grep -ril
"minhash|dedup" _posts/ | head` printed ten incidental mentions and cut the list before
`2026-09-30-minhash-lsh-corpus-dedup.md`, whose entire subject was MinHash dedup. The near-duplicate
was caught only after a follow-up query asked for the slug directly, with a measurement harness
already built.

## 2. Read the closest hit, not just its title

```bash
grep -n "^#" _posts/<closest>.md        # section-level overlap
grep -n "^title:" _posts/<closest>.md
```

A sibling can own the subject at the section level while its title reads differently (e.g. an
eval-contamination post that contains a dedup section).

## 3. Write the differentiation sentence before writing the post

State, in one sentence, what the new post adds that no sibling has. If the sentence needs a qualifier
("a different angle on..."), the subject is probably consumed. When a subject is partly taken, fold
the usable material into a neighbouring post as one section instead of publishing a second piece on
it; the Dec 5 mixture-epochs post absorbed the dedup material as a `C_i` denominator section after the
MinHash post was found.
