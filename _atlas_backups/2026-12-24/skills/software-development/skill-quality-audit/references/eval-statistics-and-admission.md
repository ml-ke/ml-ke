# Eval statistics and skill admission

Step 5 prescribes with/without evals. Two 2026 audits (November) show that the *number* those evals
produce is usually uninterpretable unless you control for harness noise. This file is the recipe for
producing a defensible verdict from a handful of trials — which is all we ever have.

## Why a raw with/without delta is not evidence

**Source-level audit of SkillsBench (arxiv 2611.33943, 8,769 public trials, 1,531 paired
(configuration, task) cells; timeout trials scored as failures):**

- Two controlled-verified grader dependencies and one operational-definition gap accounted for
  **17% of summed lift** (68.4pp average on the affected cells); removing them drops mean lift from
  **17.6pp → 15.3pp**.
- Four tasks retained **placeholder skill directories** (empty skills scored as "with skill"), and
  OpenHands injects **48 built-in skills into 155 of 184 audited with-skill trajectories** — the
  "with skill" arm is frequently not the arm you think it is.
- **60% of cells have a zero baseline**, so a "loss" is arithmetically impossible there.
- At most three trials per condition, only per-task effects beyond roughly **24-30pp** are
  detectable. Raw loss counts therefore cannot identify harmed tasks.
- The decisive one: baseline-conditioned gates gain **1.7-2.8pp in offline replay**, still gain
  **3.5-6.1pp after permuting the condition labels**, and yield **no significant improvement on
  held-out trials (all upper bounds < 1pp)**. A gate tuned on the same trials it judges is fitting
  noise — and it *looks* like it works.

**What survives:** across 83 observable tasks the overall gain is genuine (30 tasks significantly
positive at 10% FDR, none significantly negative). Skills help on average; per-task gates built from
2-3 trials do not measure individual tasks.

## The three controls to run (cheap, in this order)

1. **Label-permutation control.** Keep the trials, flip which arm is "with skill", recompute the
   gate/score. A real effect collapses to ~0. If the permuted run still shows a gain, the gain is a
   scorer or harness artifact — fix that before reading the real number.
2. **Confirm the arms differ.** Assert the with-skill run actually loaded the skill body (log files
   read / scripts executed) and that the baseline arm did not inherit a bundled or auto-injected
   skill. Placeholder/empty skill dirs and host-injected skills are the two measured contaminators.
3. **Held-out before you look.** Write the acceptance task set (and the pass threshold) *before*
   running, then score once on it. Replay-selected thresholds do not transfer.

Report the shape, not a point estimate: `n trials per arm`, `delta`, `permutation delta`, `held-out
delta`, and the detection floor for that `n` (roughly 24-30pp at n ≤ 3 — state it).

## Admission is sequential: report evidence, not verdicts

arxiv 2611.40028 assembles a registry-grade gate: paired exam on **commit-reveal hidden variants**, a
**betting test with a futility margin**, **online e-value FDR control with alpha-spending over a
skill's resubmissions**, and a credential anyone can recompute from a released ledger. Measured:
**no betting test admits a skill from 10 paired units**, and online control admits **2.4 of 87
SkillsBench skills from 18**. The gate refused planted answer leaks, wrong instructions and placebos,
which is the behaviour that matters.

Practical translation for a single agent with no eval harness:

- With N < ~20 paired units the honest label is **"no evidence yet"** — never "this skill works".
  Say which of the three controls ran and which did not.
- Commit the held-out tasks (write them to `evals/` and hash them) *before* the first run, so a later
  "it works" cannot be a threshold chosen after seeing the results.
- Keep one ledger row per evaluated skill: date, N, delta, permutation delta, held-out result,
  verdict (`admitted` / `refused` / `unadmitted`). A skill's history of unadmitted claims is the
  signal that it is decorative.
- A negative result is the useful output: it is the only way to find the ~1-in-4 skills whose lift is
  zero or negative (ACES, arxiv 2608.20614: mean lift 0.213, positive in 72.8% of 947 paired cases;
  scan-vs-quality ρ = 0.14).

## Component ablation: what in a skill actually carries the lift (arxiv 2612.12725)

1,728 logged runs, Claude Haiku 4.5 + Sonnet 5 in Claude Code, 12 SWE-bench Lite issues + 12 seeded
QuixBugs repos, six conditions per task (full / omit-procedure / omit-examples / omit-validation /
omit-recovery / no skill):

- SWE-bench Lite resolve rate **30.6% → 88.9%** (Haiku 4.5), **80.6% → 100%** (Sonnet 5). The weaker
  model *with* a skill beat the stronger model *without*. Mechanism reported: the skill **pointed at the
  file that needs fixing** — information the agent lacked.
- On the seeded repos, whose issues already name the affected package, the skill had **no measurable
  effect** on success. Same finding as "Signal or Noise?" (2608.23067) from the other side: a skill that
  supplies nothing new is cost without lift, and a task set where the agent already knows the answer
  cannot show a skill's value.
- Removing any single section changed the pass rate by **≤6.9pp — unresolvable with 12 tasks**, while
  trajectory measures did separate sections (removing the procedure delayed the first edit to the target
  file most, p<0.001). Do not build a per-section ablation at N≤12 and call it a result; it is another
  instance of the detection floor below.
- Rule: judge a skill by the *information and ordered plan* it adds, and score the boundary condition
  (does the agent already know?) before the delta.

## Detection floor, quickly

For a paired pass/fail task with `n` trials per arm, the smallest detectable difference in pass rate
is roughly `2·sqrt(p(1-p)/n)` at one sigma, so n=2 gives ~±35pp, n=3 ~±29pp, n=10 ~±16pp, n=20
~±11pp (at p≈0.5). This is an order-of-magnitude floor for "should I believe this", not a test
statistic — the point is that n=2-3 cannot resolve the 5-15pp effects skills actually produce.
