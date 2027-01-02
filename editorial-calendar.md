# ML Kenya Blog — Editorial Calendar

**Purpose:** daily posts on **ml.co.ke** rotating through five themes — **Fintech, AI, Cybersecurity, ML, Analytics** — anchored on **reports of real incidents in actual systems**, each ending with "how we can do better." This converts news into durable engineering lessons (the blog's "news-to-ML conversion" pattern).

**Publishing mechanics:**
- Daily cron `blog-poster` (14:05 EAT) publishes one file per day from `.scheduled/YYYY-MM-DD-slug.md` (filename date = publish date).
- **Tuesdays are reserved for the Global AI Roundup** — generated automatically by the `tuesday-ai-update` cron (14:00 EAT, resumed Aug 2026). Never stage a post for a Tuesday.
- Gap-fill rule: if a day is missed, write directly to `_posts/` with the actual past date (see blog-drafting skill, Pitfall #11).
- Every post: front matter `image.path` → `/assets/img/cover-<slug>.webp` (SVG source in `assets/blog/`), no `{% post_url %}` tags, plain markdown links, verified incidents with 2+ sources.

**Theme rotation (weekly):**

| Day | Theme | Default anchor |
|-----|-------|----------------|
| Mon | Analytics / Data Science | reconciliation & fraud analytics |
| Tue | AI Update (cron) | global roundup, 7 regions |
| Wed | AI / AI Security | LLM security, AI-enabled defense |
| Thu | ML | fraud ML, model governance, MLOps |
| Fri | Cybersecurity | CI/CD security, insider threat, vendor risk |
| Sat | Fintech | incident deep-dive (like NCBA) |
| Sun | Fintech Security | prevention playbook / best practices |

---

## Week 1 — Catch-up series (published Aug 2026) ✅

| Date | Slug | Theme | Anchor |
|------|------|-------|--------|
| Aug 15 | reconciliation-analytics-fintech | Analytics | NCBA reconciliation + Flutterwave 2023 |
| Aug 16 | insider-threat-privileged-access-fintech | Cybersecurity | NCBA 3-min insider |
| Aug 17 | vendor-risk-fintech-contractors | Fintech | NCBA/Ronford + SolarWinds + 3CX |
| Aug 18 | tuesday-ai-update | AI Update | Global roundup |
| Aug 19 | ai-enabled-security-anomaly-detection | AI Security | NCBA counterfactual + PayPal/Stripe/Mastercard |
| Aug 20 | fraud-ml-mobile-money | ML | NCBA 70-account loophole |
| Aug 21 | cicd-security-control-fintech | Cybersecurity | NCBA + SolarWinds + tj-actions |
| Aug 22 | ncba-ghost-account-fraud | Fintech | NCBA incident anatomy |
| Aug 23 | ai-automation-fintech-security-playbook | Fintech Security | Prevention playbook |

**Publishing note (Nov 25, 2026):** the Aug 23 playbook shipped with an unquoted
`image.alt` containing `: ` (colon + space). Jekyll discarded the whole front matter
without failing the build, so the post published **untitled, undated and uncategorised**
— dated from the CI checkout time it rode the top of the homepage for three months, and
its permalink became the date-prefixed `/posts/2026-08-23-…/`, which 404'd the slug-form
links in `ncba-ghost-account-fraud`, `flutterwave-fraud-anatomy` and
`kyc-aml-automation-playbook`. Fixed by quoting the alt: the post now renders with its
title and tags and sits between `ncba-ghost-account-fraud` (Aug 22) and
`kyc-aml-analytics-african-fintech` (Aug 23), i.e. back in its intended slot at the end of
the NCBA arc. The old date-prefixed URL is now a redirect stub. Gate every publish with
`scripts/check-frontmatter.py` (wired into `verify-scheduled-posts.sh` as Check 5).

## Week 2 — Staged queue (`.scheduled/`)

| Date | Slug | Theme | Anchor / angle |
|------|------|-------|----------------|
| Aug 24 (Mon) | kyc-aml-analytics-african-fintech | Analytics | Digital-lending data scandals (Kenya 2023-24) → KYC/AML analytics pipelines |
| Aug 25 (Tue) | *(tuesday-ai-update cron)* | AI Update | — |
| Aug 26 (Wed) | llm-security-financial-chatbots | AI Security | OWASP LLM Top 10 + financial chatbot incidents → prompt-injection defenses |
| Aug 27 (Thu) | mlops-regtech-model-governance | ML | CBK/ODPC governance + MLOps model governance for fintech |
| Aug 28 (Fri) | *(empty — fill next session)* | Cybersecurity | proposed: secrets in CI / credential leaks (tj-actions, GitHub push-protection) |

**Publishing note (Aug 26):** the staged Week-2 queue was consumed one day early by the
catch-up cron (date-fixed publishes: `kyc-aml-analytics-african-fintech` → Aug 23,
`llm-security-financial-chatbots` → Aug 24, `mlops-regtech-model-governance` → Aug 25).
`.scheduled/` is now empty. Gap-fill on Aug 26:

| Date | Slug | Theme | Anchor / angle | Status |
|------|------|-------|----------------|--------|
| Aug 26 (Wed) | deepfake-fraud-financial-services | AI Security | Arup HK$200M deepfake CFO + UK voice-clone $243K + Group-IB 8,065 KYC injections + Sumsub Kenya 10% | ✅ published |
| Aug 29 (Sat) | flutterwave-fraud-anatomy | Fintech | Flutterwave 4 incidents / 14 months (Feb 2023 ₦2.9B → Apr 2024 ₦11B) | ✅ published |
| Aug 30 (Sun) | *(empty)* | Fintech Security | proposed: playbook — KYC/AML automation |
| Aug 31 (Mon) | anomaly-detection-reconciliation | Analytics | anomaly detection for reconciliation at scale (NCBA EOW catch + Flutterwave ₦11B threshold evasion + Danske/Teradata FPs) | ✅ published |

**Publishing note (Aug 29):** `.scheduled/` was still empty at the Aug 29 cron run
(14:05 EAT). Per gap-fill rule, `flutterwave-fraud-anatomy` was written directly to
`_posts/` with date `2026-08-29 00:00:00 +0300`, cover
`assets/img/cover-flutterwave-fraud-anatomy.webp` (SVG source in `assets/blog/`).
Facts verified against TechCrunch (Mar 5 2023), TechCabal (Mar 10 2023, May 16 2024),
Techpoint Africa, Techloy — full anchor expanded in the event library below.
Note: Aug 27 (Thu) and Aug 28 (Fri) remain UNPUBLISHED (no files were staged for
those days); the next gap-fill session should backfill them if daily continuity
matters. Future sessions: stage `.scheduled/` files again to keep the daily cron
fed — an empty queue silently stops publishing.

**Publishing note (Aug 30):** `.scheduled/` still empty at the Aug 30 cron run.
Per gap-fill rule, today's Sun (Fintech Security) slot was written directly to
`_posts/` with date `2026-08-30 00:00:00 +0300`:

| Date | Slug | Theme | Anchor / angle | Status |
|------|------|-------|----------------|--------|
| Aug 30 (Sun) | kyc-aml-automation-playbook | Fintech Security | Playbook: 5-checkpoint KYC/AML automation (Flutterwave trigger-limit bypass ₦11B, NCBA ghost accounts Ksh 57.5M, Group-IB 8,065 KYC injections, Danske/Teradata ML FP reduction) | ✅ published |

**Publishing note (Aug 31):** `.scheduled/` was still empty at the Aug 31 cron run
(14:05 EAT). Per gap-fill rule, today's Mon (Analytics) slot was written directly
to `_posts/` with date `2026-08-31 00:00:00 +0300`:

| Date | Slug | Theme | Anchor / angle | Status |
|------|------|-------|----------------|--------|
| Aug 31 (Mon) | anomaly-detection-reconciliation | Analytics | Anomaly detection at scale: NCBA caught only by EOW reconciliation (70 ghost accts, 260 txs, Ksh 57.5M, Jun 6-14 2025) + Flutterwave Apr 2024 ₦11B kept below trigger limits + Danske/Teradata 1,200 FPs/day → 50% cut. Verified Python demo (seed 42): z-score catches spike (z≈44.7) but 0/12 distributed days; Isolation Forest on entity-day aggregates catches 12/12 + spike (115/11,462 flags, ~0.9% FP) | ✅ published |

Cover: `assets/img/cover-anomaly-detection-reconciliation.webp` (SVG source
`assets/blog/cover-anomaly-detection-reconciliation.svg`, radar/sonar lock-on
metaphor — distinct from the Aug 15 "two ledgers" reconciliation cover). All
code blocks executed and outputs verified (scikit-learn, seed 42). Facts
verified: NCBA event library, TechCabal (May 16 2024) for Flutterwave,
Teradata case study + Fintech Futures for Danske (1,200 FPs/day, 99.5% not
fraud, 50% FP reduction).

**Still UNPUBLISHED: Aug 27 (Thu, ML) and Aug 28 (Fri, Cybersecurity)** — no
files were ever staged for those days. `.scheduled/` remains empty: the daily
cron will silently report "Nothing to do" tomorrow (Sep 1) unless files are
staged. **Next session actions:** (1) backfill Aug 27 + Aug 28 directly to
`_posts/` if daily continuity matters (proposed anchors: Aug 27 = MLOps/regtech
model governance exists → use ML model monitoring/drift instead; Aug 28 =
secrets in CI / credential leaks — tj-actions, GitHub push protection); (2)
stage `.scheduled/2026-09-01-*.md` … Sep 7 queue per Week 3 table (Mon Sep 1 =
CBK bank-fraud statistics → fraud-trend analytics; **never stage Tue Sep 2** —
Tuesday AI Update cron owns it); (3) confirm `tuesday-ai-update` cron remains
active for Sep 2.

Cover: `assets/img/cover-kyc-aml-automation-playbook.webp` (SVG source
`assets/blog/cover-kyc-aml-automation-playbook.svg`, "checkpoint conveyor"
metaphor). Facts verified against the event library + incident bank (2+ sources
each). **Still UNPUBLISHED: Aug 27 (Thu), Aug 28 (Fri), Aug 31 (Mon)** — Aug 31
(Mon, Analytics: "anomaly detection for reconciliation at scale") has no staged
file either. `.scheduled/` remains empty: the daily cron will silently report
"Nothing to do" tomorrow unless files are staged. Next session: backfill Aug 27/28
and stage `.scheduled/2026-08-31-*.md` + Sep 1–7 queue.

**Publishing note (Sep 1):** `.scheduled/` still empty at the Sep 1 cron run
(14:05 EAT). Sep 1 is a **Tuesday** — the `tuesday-ai-update` cron (14:00 EAT)
published `2026-09-01-tuesday-ai-update.md` today, so today is covered. Per the
Aug 31 note's action list, **Aug 28 (Fri, Cybersecurity) was backfilled** directly
to `_posts/` with date `2026-08-28 00:00:00 +0300`:

| Date | Slug | Theme | Anchor / angle | Status |
|------|------|-------|----------------|--------|
| Aug 28 (Fri) | secrets-in-ci-credential-leaks | Cybersecurity | Secrets in CI: CircleCI Dec 2022/Jan 2023 (malware → session-cookie theft → customer env vars/tokens/keys exfiltrated; "rotate all secrets"), Mercedes-Benz PAT in public repo (Sep 29 2023, unrestricted access to GitHub Enterprise; DB strings/cloud keys/SSO passwords), Toyota 2022 (5-yr exposure), CISA "Private-CISA" repo May 2026 (GitHub GovCloud keys, PATs, plaintext passwords; secret-scanning-disable guide), GitHub 39M secrets leaked 2024, push protection GH013 block on THIS repo (rebase+redact+force-push) | ✅ published |

Cover: `assets/img/cover-secrets-in-ci-credential-leaks.webp` (SVG source
`assets/blog/cover-secrets-in-ci-credential-leaks.svg`, "leaking pipeline"
metaphor: golden key falls through a crack in the BUILD stage into an EXPOSED
pool, green PUSH PROTECTION shield on the right — distinct from the Aug 21
pipeline-gate and Jun 12 vault-door covers). Facts verified: circleci.com
incident report + Malwarebytes; BleepingComputer + RedHunt Labs (Mercedes);
Krebs on Security + Dark Reading + The Register (CISA); GitHub Blog +
SecurityWeek + BleepingComputer (39M stat). 1,012 body words.

**Still UNPUBLISHED: Aug 27 (Thu, ML)** — the only remaining gap. The calendar's
original Aug 27 topic (mlops-regtech-model-governance) was consumed by the
date-fixed publish on Aug 25, so the backfill needs a fresh ML topic (e.g.
model drift/monitoring for fraud models — PSI, data quality gates). `.scheduled/`
remains empty — the daily cron will silently report "Nothing to do" tomorrow
(Sep 2) unless files are staged.

**⚠️ Week 3 weekday correction:** the table below was written assuming Sep 1 =
Monday, but **Sep 1, 2026 is a Tuesday**. Correct rotation for the staging queue:
Wed Sep 2 = AI Security, Thu Sep 3 = ML, Fri Sep 4 = Cybersecurity, Sat Sep 5 =
Fintech, Sun Sep 6 = Fintech Security, Mon Sep 7 = Analytics. Never stage
Tuesdays (Sep 8/15/22/29) — the Tuesday AI Update cron owns them.

**Next session actions:** (1) backfill Aug 27 (Thu, ML — fresh topic, NOT
mlops-regtech-model-governance which is published Aug 25); (2) stage
`.scheduled/` files for Sep 2 (Wed, AI Security) through Sep 7 (Mon, Analytics)
per the corrected rotation above — an empty queue silently stops the daily
cron; (3) keep `tuesday-ai-update` cron active (it owns all Tuesdays).

**Publishing note (Sep 2):** `.scheduled/` was still empty at the Sep 2 cron run
(14:05 EAT). Per gap-fill rule, today's Wed (AI Security) slot was written
directly to `_posts/` with date `2026-09-02 00:00:00 +0300`:

| Date | Slug | Theme | Anchor / angle | Status |
|------|------|-------|----------------|--------|
| Sep 2 (Wed) | ai-red-teaming-financial-llm-apps | AI Security | Red-teaming financial LLM apps: Blue41/Bunq €0.02 SEPA-memo indirect prompt injection (Apr 2026; DD identified Bunq, 20M+ customers), Unit 42 in-the-wild IDPI incl. unauthorized-transaction intents (Mar 2026), Morris II RAG email-assistant worm (2024), WithSecure refund-bot refusal bypass; OWASP LLM Top 10 2025 checklist + runnable naive-vs-tagged demo | ✅ published |

Cover: `assets/img/cover-ai-red-teaming-financial-llm-apps.webp` (SVG source
`assets/blog/cover-ai-red-teaming-financial-llm-apps.svg`, "poisoned SEPA memo
→ LLM → human-approval gate" metaphor: paper transfer slip with red payload
pill + red-team probe reticle, money path diverging to a blocked `refund_tx`
tool call — distinct from the Jun 8 shield+4-arrows cover and the Aug 24
chat-UI cover). Facts verified: blue41.com case study + Developers Digest
(Bunq attribution, attack chain); unit42.paloaltonetworks.com (in-the-wild
intents, 22 techniques); arXiv:2403.02817 + IBM Think (Morris II); WithSecure
Labs publications page. Code block executed — output verified
(naive EXECUTED vs tagged BLOCKED; base64/wordmix evade marker filters).
1,360 prose words (1,580 with code).

**⚠️ Week 4 weekday correction:** the Week 4 table below lists "Sep 8 (Mon)" —
Sep 8, 2026 is actually a **TUESDAY**, owned by the AI Update cron. Shift the
Week 4 rotation by one day: Tue Sep 8 = AI Update, Wed Sep 9 = AI Security
(LLM data-exfiltration via indirect prompt injection), Thu Sep 10 = ML,
Fri Sep 11 = Cybersecurity, Sat Sep 12 = Fintech, Sun Sep 13 = Fintech
Security, Mon Sep 14 = Analytics.

**Publishing note (Sep 3):** `.scheduled/` was still empty at the Sep 3 cron run
(14:05 EAT). Per gap-fill rule, today's Thu (ML) slot was written directly to
`_posts/` with date `2026-09-03 00:00:00 +0300`:

| Date | Slug | Theme | Anchor / angle | Status |
|------|------|-------|----------------|--------|
| Sep 3 (Thu) | fraud-model-drift-monitoring | ML | Fraud models rot quietly: PSI on the score distribution (OK <0.10 / WATCH 0.10–0.25 / RETRAIN >0.25, credit-scorecard convention), monthly score-creep demo (seed 42: Jan PSI 0.000 → Apr 0.121 WATCH → May 0.344 RETRAIN → Jun 1.223; 50–70 band ~9% → ~44% of live population), feature fill-rate gates (device_id 99.4% → 93.1% FAIL while score stays in-band) — anchored to Flutterwave Apr 2024 ₦11B sub-trigger adaptation and NCBA ghost accounts as *adversarial population drift*, NOT per-line anomalies (differentiated from Aug 31 anomaly post and Jul 11 ml-monitoring post) | ✅ published |

Cover: `assets/img/cover-fraud-model-drift-monitoring.webp` (SVG source
`assets/blog/cover-fraud-model-drift-monitoring.svg`, "population creep"
metaphor: dashed cyan EXPECTED (TRAIN) curve + red ghost curves creeping right
month-over-month into a LIVE (JUN) curve, PSI zone ruler OK/WATCH/RETRAIN with
needle at PSI 1.22, FILL-RATE GATE panel with device_id 93% ✗ GATE: FAIL —
distinct from #30 ml-monitoring dashboard, #33 anomaly radar, #29 CI/CD
pipeline). Facts verified: TechCabal + Techpoint + Business Insider Africa
(Flutterwave ₦11B, 5 institutions, 4 days, sub-trigger amounts); NCBA event
library (70 accounts, 260 txs, Ksh 57.5M, 8 days); Teradata/Fintech Futures
(Danske 1,200 FPs/day, 99.5% not fraud); PSI threshold convention via Fiddler
AI, Coralogix, and Yildirim/ResearchGate. Code executed — output quoted
verbatim (PSI zone table + Jun band contributions + fill-rate gate). 1,414
prose words (excluding code).

**Still UNPUBLISHED: Aug 27 (Thu, ML)** — the only remaining calendar gap.
`.scheduled/` remains empty: the daily cron will silently report "Nothing to
do" tomorrow (Sep 4) unless files are staged. **Next session actions:**
(1) backfill Aug 27 (Thu, ML — fresh topic, NOT mlops-regtech-model-governance,
published Aug 25); (2) stage `.scheduled/` files for Sep 4 (Fri, Cybersecurity:
M-PESA/Daraja API security), Sep 5 (Sat, Fintech: Sidian Bank deep-dive),
Sep 6 (Sun, Fintech Security: third-party API/BaaS playbook), Sep 7 (Mon,
Analytics: CBK fraud statistics) per the Week 3 table — or gap-fill each day
directly as this session did; (3) never stage Tue Sep 8 (AI Update cron owns
it) and apply the Week 4 correction when staging Sep 9+; (4) keep
`tuesday-ai-update` cron active.

**Publishing note (Sep 4):** `.scheduled/` was still empty at the Sep 4 cron run
(14:05 EAT). Per gap-fill rule, today's Fri (Cybersecurity) slot was written
directly to `_posts/` with date `2026-09-04 00:00:00 +0300`:

| Date | Slug | Theme | Anchor / angle | Status |
|------|------|-------|----------------|--------|
| Sep 4 (Fri) | mpesa-daraja-api-pitfalls | Cybersecurity | Mobile money API security: 4 "open joints" of Daraja integration — (1) leaked consumer key/secret (Quest: leaked creds "can be exploited to initiate unauthorized transactions"; GitHub 39M secrets 2024; r/nairobitechies rotation-didn't-help case), (2) trusted/insider access (Safaricom v. EADH KES 20.3M 2016-era aggregation suit; Constitutional Petition E095/2026 — High Court KES 9.9M ruling, rogue-employee defense rejected), (3) spoofed STK pushes + fake confirmations (unsolicited BETGR8_CS push; The Star scheme explainer, verify via 456), (4) callback/timestamp/sandbox-prod hygiene — verified Python demo (STK password prefix + 1-min replay window; forged ResultCode 0 callback REJECTED vs genuine FULFIL) | ✅ published |

Cover: `assets/img/cover-mpesa-daraja-api-pitfalls.webp` (SVG source
`assets/blog/cover-mpesa-daraja-api-pitfalls.svg`, "payment rail with numbered
open joints" metaphor: merchant server ↔ Daraja gateway on a dashed cyan rail,
red attack arrows at joints 1/2/3 = LEAKED SECRET / FAKE CALLBACK / SPOOFED
PUSH, green shield on the DARAJA side — distinct from the Aug 28 CI-pipeline
leak cover and the Jun ml-secrets vault cover). Facts verified: tech-ish.com
(Feb 6 2020, reporting Business Daily) for EADH; Techweez (May 18 2026) +
Nairobi Wire (Apr 22 2026) for E095/2026; Quest Web guide; The Star (Mar 27
2025); Reddit threads cited only at snippet level (bot-walled); Koda School +
KenZobe for Daraja mechanics. Code block executed — output quoted verbatim.
1,456 prose words (excluding code).

**Still UNPUBLISHED: Aug 27 (Thu, ML) and Sep 5 (Sat, Fintech: Sidian Bank
2025 incident deep-dive)** — Sep 6 was covered by today's gap-fill (note
below); `.scheduled/` remains empty, so the daily cron will silently report
"Nothing to do" tomorrow (Sep 7) unless files are staged. **Next session
actions:** (1) backfill Sep 5 (Sidian Bank — verified anchors already in the
event library: MKU student charged with Sh7.8M theft, kenyainsights + tuko)
and Aug 27 (fresh ML topic, NOT mlops-regtech-model-governance, published Aug
25) directly to `_posts/` if daily continuity matters; (2) stage or gap-fill
Sep 7 (Mon, Analytics: CBK bank-fraud statistics); (3) never stage Tue Sep 8
(AI Update cron owns it) and apply the Week 4 weekday correction when staging
Sep 9+; (4) keep `tuesday-ai-update` cron active.

**Publishing note (Sep 6):** `.scheduled/` was still empty at the Sep 6 cron run
(14:05 EAT). Per gap-fill rule, today's Sun (Fintech Security) slot was written
directly to `_posts/` with date `2026-09-06 00:00:00 +0300`:

| Date | Slug | Theme | Anchor / angle | Status |
|------|------|-------|----------------|--------|
| Sep 6 (Sun) | aggregator-baas-security-playbook | Fintech Security | Playbook: third-party API & BaaS integration security — "the middleman problem." Differentiated from Sep 4 (direct Daraja rail joints): the layer ABOVE the rail. Cases: Evolve Bank & Trust LockBit breach (Jul 2024: 7,640,112 notified per Maine AG filing; phishing-click entry Feb 9 2024, detected May 29 2024 — ~4 months dwell; Affirm/Wise/Bilt customers impacted; BleepingComputer + TechCrunch), Juspay processor breach (Aug 18 2020, old unrecycled AWS access key; 3.5 crore records + portion of 10-crore user metadata w/ plaintext emails; Business Today + CPO Magazine), Synapse middleware collapse (Ch.11 Apr 22 2024; trustee McWilliams: $265M balances vs $180M held = $85M shortfall; 100k+ customers locked out; CNBC + CFPB + Fortune), Kenya echo = EADH KES 20.3M aggregator suit (cross-link) + CBK Third-Party Agents Guideline 2016 clause 5.1.6 (verbatim: institution "responsible for assessing the adequacy of controls of outsourced activities"). Eight-gate playbook table (layer map → diligence → contract → credential lifecycle → HMAC webhook auth → daily two-ledger reconciliation → kill switch → edge red-teaming) + verified Python demo (HMAC forged-vs-genuine webhook; ledger diff) with verbatim output | ✅ published |

Cover: `assets/img/cover-aggregator-baas-security-playbook.webp` (SVG source
`assets/blog/cover-aggregator-baas-security-playbook.svg`, "opaque middleman"
metaphor: YOUR APP (green, the only audited layer) and BANK/RAIL (faint,
out of reach) on either side of a dashed red AGGREGATOR / BaaS black box
with a red ? and breach arrows labeled phishing click / unrecycled key;
money rail disappears into the box and reappears at the bank; green
VERIFY THE EDGES chip (HMAC) + cyan RECONCILE THE MIDDLE chip (ledger diff)
— distinct from the Sep 4 numbered-rail-joints cover and the Aug 30
checkpoint-conveyor cover). Facts verified at body level: BleepingComputer
(7,640,112, Maine AG filing; phishing-click entry; Feb 9 2024 initial access,
detected May 29 2024; Affirm/Wise/Bilt), TechCrunch (LockBit ransomware),
CNBC (trustee report: $265M vs $180M = $85M shortfall, 100k+ locked out),
CFPB (Ch.11 Apr 22 2024), Fortune (management removed, Mercury suits),
Business Today (Aug 18 2020 detection; 3.5 crore records; masked card data +
plaintext-email user metadata; remediation: key refresh, 2FA, IAM), CPO
Magazine (old unrecycled AWS access key; ~100M records circulating), CBK
guideline PDF clause 5.1.6 (verbatim). Code executed — output quoted
verbatim. 1,471 full-body words (minus code fences).

**Publishing note (Sep 7):** `.scheduled/` was still empty at the Sep 7 cron run
(14:05 EAT). Per gap-fill rule, today's Mon (Analytics) slot was written directly
to `_posts/` with date `2026-09-07 00:00:00 +0300`:

| Date | Slug | Theme | Anchor / angle | Status |
|------|------|-------|----------------|--------|
| Sep 7 (Mon) | cbk-fraud-trend-analytics | Analytics | CBK Financial Sector Stability Report 2024 (pub. Sep 2025) Table 14 read as an analytics dataset: reported cyber-fraud cases 173 → 353; exposed KSh 680.9m → 1,963.2m (×2.9); actual loss KSh 412.5m → 1,594.4m (×3.9); recovery only ×1.4 (268.4m → 368.8m). Mix shift: mobile banking = 50.8% of 2024 loss (KSh 810.7m, +344% from 182.4m), card ×16.9 (15.6m → 263.3m on 24 cases), identity ×6.1 (32.6m → 199.1m), online-banking cases 19 → 106 with flat loss. Key derived ratio: loss/exposure conversion 60.6% → 81.2%; identity conversion flipped 14.6% → 97.9% (attempts fell, losses sextupled — control-failure signal) while card fell 96.6% → 59.9% (~40% clawed back = reversal machinery). Severity/case 2.38m → 4.52m (×1.9). Late-night Fri/Sat pattern (BD). Insider half: TechCabal Utawala/Ruiru shadow call-centres + BFIU, KCB fired 34 (25 Kenya), Equity 1,200+ show-cause, Absa blocked 306m/lost 169m, CBK notes AI employee monitoring, NCBA ghost-account cross-link | ✅ published |

Cover: `assets/img/cover-cbk-fraud-trend-analytics.webp` (SVG source
`assets/blog/cover-cbk-fraud-trend-analytics.svg`, "midnight heist clock"
metaphor: clock face near 23:55 with a red arc over the Fri/Sat 23:00–03:00
attack window, next to 2023-vs-2024 loss bars (412 → 1,594) and channel chips
MOBILE 50.8% / CARD ×16.9 / IDENTITY ×6.1 / conversion 61% → 81% — no clock or
dial metaphor exists in the cover library). **Primary-source fact check:** all
Table 14 figures verified directly against the CBK FSSR PDF (the report's prose
paragraph says "153 in 2023" but Table 14 totals 173 → 353 — outlets split on
which to quote; the table's 173 is authoritative for the channel breakdown and
is what the post uses). Coverage corroborated by Business Daily ×2, TechCabal,
TechTrends KE, Money254. Code executed — output quoted verbatim. 1,499
full-body words (minus code fences).

**Still UNPUBLISHED: Aug 27 (Thu, ML) and Sep 5 (Sat, Fintech: Sidian Bank
2025 incident deep-dive)** — `.scheduled/` remains empty, so the daily cron
will silently report "Nothing to do" tomorrow (Sep 8) unless files are staged.
**⚠️ Sep 8 is a TUESDAY — never stage it (AI Update cron owns it).** **Next
session actions:** (1) backfill Sep 5 (Sidian Bank — verified anchors already
in the event library: MKU student charged with Sh7.8M theft, kenyainsights +
tuko) and Aug 27 (fresh ML topic, NOT mlops-regtech-model-governance,
published Aug 25) directly to `_posts/` if daily continuity matters; (2) stage
or gap-fill Sep 9 (Wed, AI Security: LLM data-exfiltration via indirect prompt
injection) onwards per the Week 4 rotation below; (3) keep `tuesday-ai-update`
cron active.

**Publishing note (Sep 8):** Sep 8 is a **Tuesday** — the `tuesday-ai-update` cron (14:00 EAT) published `2026-09-08-tuesday-ai-update.md` today, so today is covered and nothing was staged for the blog-poster. Per the Sep 7 note's action list, **Sep 5 (Sat, Fintech: Sidian Bank) was backfilled** directly to `_posts/` with date `2026-09-05 00:00:00 +0300`:

| Date | Slug | Theme | Anchor / angle | Status |
|------|------|-------|----------------|--------|
| Sep 5 (Sat) | sidian-bank-mule-heist | Fintech | Sidian Bank Sh7,882,845 heist (Jan 11 2025) mule anatomy: two charge waves — trio (Nangole/Odidi JKUAT/Ochieng Thika TTI, Aug 25 2025, SPM Onsarigo) + Collins Mutuma (MKU, Oct 27 2025, CM Onyina) — same incident date/amount "jointly with others not before court"; documented dispersal: DTB 471,302 (Karoki victim leg), I&M 458,313, National Bank 451,346 (Kericho Tractor Centre victim), M-Pesa 113,220 + 169,900 onward; named legs = Sh1,494,181 (~19% of pot); vector NOT publicly established (stated honestly); entry vector unproven → focus on first-hop/fan-out/pass-through detection; runnable fan-out heuristic demo (verified output verbatim) + new-beneficiary gap analysis; 1,481 full-body words | ✅ published |

Cover: `assets/img/cover-sidian-bank-mule-heist.webp` (SVG source `assets/blog/cover-sidian-bank-mule-heist.svg`, "one bank, many buckets" metaphor: red siphon leaves SIDIAN BANK building into a FIRST HOP SPLIT box under a green targeting reticle, four colored pipes fanning into DTB/I&M/NATIONAL BANK/M-PESA wallet chips with the charge-sheet amounts, dashed gray ~Sh6.4M "not tied to named accounts" branch — no manifold/split metaphor exists in the cover library; distinct from Aug 22 ghost-account, Aug 29 hub-frozen, Sep 4 numbered-joints, Sep 7 clock covers). Facts verified at body level: tuko.co.ke + Bizna Kenya (charge-sheet quote, counts s.317/s.268(1)+275/POCAMLA 4(a), bail), Kenya Insights (bypassed-multiple-layers, laundering framing), Kahawatungu (count 2: Karoki Sh471,302 to DTB), Nairobi Wire + Education News Kenya (trio legs, bail 300k/1M, Sep 3 mention), Wikipedia (K-Rep→Sidian 2016). Code executed — output quoted verbatim (4 flags; plain bank-to-bank first hops NOT flagged → new-beneficiary rule gap analysis).

**Still UNPUBLISHED: Aug 27 (Thu, ML)** — the only remaining calendar gap. `.scheduled/` remains empty: the daily cron will silently report "Nothing to do" unless files are staged. **Next session actions:** (1) backfill Aug 27 (Thu, ML — fresh topic, NOT mlops-regtech-model-governance, published Aug 25) directly to `_posts/` if daily continuity matters; (2) stage or gap-fill Sep 9 (Wed, AI Security: LLM data-exfiltration via indirect prompt injection) onwards per the Week 4 rotation below; (3) keep `tuesday-ai-update` cron active (it owns all Tuesdays, incl. Sep 15/22/29).

**Publishing note (Sep 9):** `.scheduled/` was still empty at the Sep 9 cron run
(14:05 EAT). Per gap-fill rule, today's Wed (AI Security) slot was written
directly to `_posts/` with date `2026-09-09 00:00:00 +0300`:

| Date | Slug | Theme | Anchor / angle | Status |
|------|------|-------|----------------|--------|
| Sep 9 (Wed) | llm-data-exfiltration-prompt-injection | AI Security | LLM data exfiltration via indirect prompt injection — differentiated from Jun 1 prompt-injection post (Slack AI / CVE-2024-5184 / Copilot cross-repo case studies) and Sep 2 red-teaming: THIS post owns the four exfiltration CHANNELS. (1) LINK a human clicks: Rehberger (wunderwuzzi) M365 Copilot 2024 — email body encoded as Unicode Tag chars (U+E0000–E007F, "ASCII smuggling") inside a benign-looking clickable URL; disclosed HITCON CMT 2024. (2) FETCH that auto-runs: Varonis CoSnitch (CVE-2026-24301) Copilot Personal — undocumented `autorun=1` + `q` executes attacker prompt on page load; queries already-authorized connected apps, exfils via built-in URL fetch to webhook; found via meta-hacking; reported Dec 2025, patched Aug 18 2026; preceded by Reprompt (CVE-2026-24307); parallels Rehberger CVE-2026-24299 (memory writes/deletions). (3) DIAGRAM with hyperlink: Adam Logue M365 Copilot Mermaid "login button" carrying hex-encoded tenant data (blog Oct 21 2025; reported Aug 2025; patched by removing interactive hyperlinks from rendered Mermaid; Register Oct 24 2025; Cursor IDE sibling Aug 2025). (4) MEMORY persistence: CoSnitch finding 3 + CVE-2026-24299 — retrieved pages write standing instructions into memory store. Controls table (render-no-network, two-way tool gating, egress anomaly detection, least privilege, memory write policy, channel red-teaming) + runnable Unicode-tag/beacon triage demo, output quoted verbatim | ✅ published |

Cover: `assets/img/cover-llm-data-exfiltration-prompt-injection.webp` (SVG source `assets/blog/cover-llm-data-exfiltration-prompt-injection.svg`, "four exfil pipes" metaphor: poisoned document with red dashed invisible-payload line → LLM chip → LINK (red) / FETCH (cyan) / DIAGRAM (yellow) pipes carrying byte cubes into an attacker dish, MEMORY (purple) self-loop labelled "persists" — no pipe/beacon metaphor exists in the cover library; distinct from Sep 2 memo-gate and Jun 1 covers). Facts verified at body level: The Hacker News (Aug 18 2026) + Varonis blog + Dark Reading + Cybersecurity News (CoSnitch CVE-2026-24301/24299/24307, autorun=1 + q, meta-hacking, patch date, no in-wild exploitation); embracethered.com primary + Infosecurity Magazine (Rehberger ASCII smuggling); adamlogue.com (Oct 21 2025) + The Register (Oct 24 2025) + CSO Online (Logue Mermaid fix). Code executed via verify-post-code.py — output quoted verbatim. 1,499 full-body words (minus code). New verified anchors mirrored into `llm-agent-red-team-incident-bank.md` (§5–7).

**Still UNPUBLISHED: Aug 27 (Thu, ML)** — the only remaining calendar gap. `.scheduled/` remains empty: the daily cron will silently report "Nothing to do" unless files are staged. **Next session actions:** (1) backfill Aug 27 (Thu, ML — fresh topic, NOT mlops-regtech-model-governance, published Aug 25) directly to `_posts/` if daily continuity matters; (2) stage or gap-fill the corrected Week 4 rotation for Sep 10 (Thu, ML: graph ML for fraud rings), Sep 11 (Fri, Cybersecurity: PAM/JIT for fintech), Sep 12 (Sat, Fintech: outage post-mortems), Sep 13 (Sun, Fintech Security: real-time reconciliation playbook), Sep 14 (Mon, Analytics: control totals & break detection — the table's "Sep 8 (Mon)" row shifts here); (3) never stage Tuesdays (Sep 15/22/29 — AI Update cron owns them); (4) keep `tuesday-ai-update` cron active.

**Publishing note (Sep 10 & Sep 11 — backfilled 2026-09-11 late evening):** the
`blog-poster` cron (137b7dcf653c) **FAILED on both days with no post written** — the
morning runs died on a provider error (`HTTP 401`, invalid API key, for the ATLAS sync
job on Sep 10; `HTTP 402: Insufficient Balance` for all four LLM-consuming jobs on Sep
10–11). Both missing days were gap-filled manually in one session, per the gap-fill rule
(no `.scheduled/` staging — the queue was empty):

| Date | Slug | Theme | Anchor / angle | Status |
|------|------|-------|----------------|--------|
| Sep 10 (Thu) | graph-fraud-ring-detection | ML | "Fraud Rings Are a Graph Problem" — the transaction graph as the detection unit. Anchors: Europol EMMA 9 (Dec 5 2023 — 1,013 arrests in 26 countries, 10,759 mules + 474 recruiters, 2,800+ banks, >€100M exposed, €32M prevented); Operation Jackal IV (Nov 2025–Jun 2026 sweep, 58 arrested / 263 suspects / 22 countries, BBC Aug 25 2026; South Africa 39 arrests, $2.67m seized, 257 accounts blocked); Cifas Fraudscape 2026 (444,000+ NFD cases in 2025, >1,200/day, £2.4bn prevented, SIM swaps +38%). Method: hard links (phone/card/ID → union-find components) vs soft links (device/cookie/IP → clustering) per arXiv:2512.19061 (25M → 7.7M nodes, coverage doubled); Louvain for "fraud islands"; directed cycle detection for layering; GNN layer (arXiv:2411.05815, Elliptic 203,769 nodes / 234,355 edges / 4,545 illicit ≈2%); precision caution (Aite-Novarica ~90% of declines legitimate). Runnable networkx demo: two rings surface through two different doors, shared-device-only cluster lands at REVIEW not FLAG | ✅ published |
| Sep 11 (Fri) | sim-swap-otp-interception-mobile-banking | Cybersecurity | "The Number Is the Password" — the identity layer above the rail (distinct from Sep 4's Daraja joints and Sep 6's aggregator layer). Kenyan anchor: **DTB v Safaricom**, High Court at Machakos, Justice Asenath Ongeri, **June 18 2026** — KES 4,418,601 taken after a Feb 6 2022 SIM swap via an M-PESA agent, **60:40 → Safaricom KES 2,630,000 / DTB KES 1,788,601**, upholding the Mavoko Chief Magistrate ruling (Hon. R.W. Gitau, Mar 2024); quote "a bank cannot hide behind a customer's PIN…". Carrier numbers: Safaricom CCSO Nick Mulila (The Star, Nov 6 2024) — "about 40 fraudulent swaps out of about 750K swaps", ~28,000 swaps/day; INTERPOL African Cyberthreat Assessment 2026 (SIM-swap +327% in 2025, 123,000+ fraudulent SIMs, ~US$3.8m). Global: SEC @SECGov X hack (Jan 9 2024, BleepingComputer); Scattered Spider AA23-320A + MGM ~$100m + Urban 10 years/§13m restitution (Krebs); 0ktapus (169 domains, 5,441 MFA-code records); WindRelay/SpyNote NFC relay (Aug 2026, Malwarebytes). Standards: NIST SP 800-63B PSTN restriction, CISA FIDO/number-matching, FCC rules in force Jul 8 2024. Runnable 30-line step-up gate: PIN-only rule releases all KES 4,418,601; signal-count gate (re-bind age + new beneficiary + crowding the daily limit) holds every transaction | ✅ published |

Covers: `assets/img/cover-graph-fraud-ring-detection.webp` (SVG source in `assets/blog/`,
"ring inside the mesh" metaphor: dim cyan transaction mesh, one 4-account red ring closed
around a shared DEV node with a money loop, a greyed weak same-IP link marked FP, and a
right-hand panel contrasting PER-ACCOUNT SCORE = FLAGGED: NONE with RING/GRAPH SCORE =
4 accounts — distinct from the KG/GNN covers) and
`assets/img/cover-sim-swap-otp-interception-mobile-banking.webp` ("SIM leaves the phone"
metaphor: handset with un-delivered OTPs, SIM card detached and re-bound at a carrier
desk, code rerouted into an attacker handset, bank auth panel showing PIN ✓ / OTP ✓ /
number re-bound 2 days ago / MFA PASSED — money released, plus the 60:40 liability chip
— first SIM/identity cover in the library).

**⚠️ Topic deviation (Sep 11):** the Sep 9 note proposed "Cybersecurity: PAM/JIT for
fintech". That lane is already owned by the Aug 16 `insider-threat-privileged-access-fintech`
post (tags: pam, ueba, privileged-access), so a PAM/JIT sibling would have duplicated it.
Substituted the mobile-identity lane (SIM swap / OTP interception / account takeover),
which no existing post covers.

**Root cause + fix (the two-day outage):** deepseek key `****efc0` was rejected
(401) on Sep 10, then the account hit `HTTP 402: Insufficient Balance` on Sep 10–11.
Re-verified 2026-09-11 23:2x EAT: current key (`****4ac8`) returns
`is_available: true`, balance $9.74, and a live chat completion — the cron LLM path is
healthy again. **⚠️ Fragility:** only one provider key is configured for the whole agent
(`fallback_providers: []`), so a single balance/auth failure stops EVERY LLM-consuming
job at once (blog-poster, tuesday-ai-update, ATLAS sync, AI Crime Watch, weekly sweep).
Consider a second provider key + a fallback chain.

**Still UNPUBLISHED: Aug 27 (Thu, ML)** — the only calendar gap older than this backfill.
`.scheduled/` remains empty. **Next session actions:** (1) stage or gap-fill Sep 12 (Sat,
Fintech: outage post-mortems), Sep 13 (Sun, Fintech Security: real-time reconciliation
playbook), Sep 14 (Mon, Analytics: control totals & break detection — the table's "Sep 8
(Mon)" row shifts here); (2) never stage Tuesdays (Sep 15/22/29 — the AI Update cron owns
them); (3) keep `tuesday-ai-update` active; (4) consider the Aug 27 backfill (fresh ML
topic — NOT `mlops-regtech-model-governance`, published Aug 25) if daily continuity
matters.

## Week 3 — Proposed (Sep 2–7, corrected weekdays)

| Date | Theme | Proposed topic |
|------|-------|----------------|
| Sep 2 (Wed) | AI Security | AI red-teaming for financial LLM apps — ✅ published as `ai-red-teaming-financial-llm-apps` (see note above) |
| Sep 3 (Thu) | ML | Model drift & monitoring for fraud models (PSI, data quality) — ✅ published as `fraud-model-drift-monitoring` (see note above) |
| Sep 4 (Fri) | Cybersecurity | Mobile money API security: M-PESA/Daraja integration pitfalls — ✅ published as `mpesa-daraja-api-pitfalls` (see note above) |
| Sep 5 (Sat) | Fintech | Sidian Bank 2025 incident (verified reporting) deep-dive — ✅ published as `sidian-bank-mule-heist` (Sep 8 backfill; see note above) |
| Sep 6 (Sun) | Fintech Security | Playbook: third-party API & BaaS integration security — ✅ published as `aggregator-baas-security-playbook` (see note above) |
| Sep 7 (Mon) | Analytics | CBK bank-fraud statistics → analytics of fraud trends — ✅ published as `cbk-fraud-trend-analytics` (see note above) |

## Week 4 — Proposed (Sep 8–14)

| Date | Theme | Proposed topic |
|------|-------|----------------|
| Sep 8 (Mon*) | Analytics | Control totals & break detection in settlement systems (→ shift to Mon Sep 14 per weekday correction) |
| Sep 9 (Tue*) | AI Update | Global AI Roundup — actual Tue Sep 8, published by AI Update cron as `2026-09-08-tuesday-ai-update` |
| ~~Sep 10 (Wed*)~~ → **Sep 9 (Wed)** | AI Security | LLM data-exfiltration via indirect prompt injection — ✅ published as `llm-data-exfiltration-prompt-injection` (see Sep 9 note below) |
| Sep 11 (Thu) | ML | Graph ML for fraud rings (transaction graph clustering) |
| Sep 12 (Fri) | Cybersecurity | Privileged access management: JIT/PAM for fintech |
| Sep 13 (Sat) | Fintech | Global fintech outage post-mortems (e.g. major card outages) |
| Sep 14 (Sun) | Fintech Security | Playbook: real-time reconciliation + alerting |

---

## Event library (verified anchors for future posts)

- **NCBA Bank Rwanda (Jun 2025)** — contractor abuse of live backend access; 70 ghost accounts, 260 txs, Ksh 57.5M / USD 446k; caught by EOW reconciliation. Sources: kenyainsights.com, 254news.co.ke, nairobitimez.co.ke, courthelicopter.ke, businessdailyafrica.com.
- **Flutterwave (Feb 2023 – Apr 2024)** — 4 unauthorized-transfer incidents in 14 months. Feb 2023: ₦2.9B (~$4.2M) moved in 63 txs across 28 accounts (TechCrunch), spread to 107 accounts in 27 banks (court petition dated Feb 20, 2023, TechCabal); hundreds of accounts frozen; merchant-key/social-engineering theory; Flutterwave denied hack. Mar 2023: ₦550M to ~107 accounts in 27 banks (court docs). Oct 2023: ₦19B (~$24M) via unauthorized POS-merchant txs, ~6,000 holders across 35 banks; court order ~Mar 2024 to recover $24M. Apr 2024: ₦11B ($7M; insider says ≥₦20B/$13.5M) to 5 institutions over 4 days, undetected because deposits kept below fraud-check trigger limits; Mareva injunction Feb 2024; no customer funds lost per Flutterwave. Kenya: Jul 2022 ARA froze KSh 6.2B (~$52.5M) in 62 accounts (money-laundering allegations); allegations withdrawn Feb 2023. Sources: TechCrunch (Mar 5 2023), TechCabal (Mar 10 2023; May 16 2024), Techpoint Africa (Mar 5 2023; Feb 6 2023), TechCabal (Aug 30 2022), Techloy.
- **SolarWinds (2020)** — Orion build pipeline compromise; ~18,000 orgs. Source: CISA AA20-352A.
- **3CX (2023)** — trojanized Desktop App updates. Sources: CISA alert (Mar 30, 2023), Mandiant.
- **tj-actions/changed-files (2025)** — CVE-2025-30066; retroactive tag rewrite exposed CI/CD secrets. Sources: GitHub Advisory GHSA-mrrh-fwg8-r2c3, CISA (Mar 18, 2025), Wiz.
- **Sidian Bank (Jan 2025 heist; charges Aug/Oct 2025)** — Sh7,882,845 siphoned from customer accounts Jan 11 2025; two charge waves, same incident: trio Nelson Christiano Nangole, John Oboni Odidi (JKUAT), Phostine Hesbon Ochieng (Thika TTI) charged Aug 25 2025 (SPM Geoffrey Onsarigo; legs: I&M 458,313 / National Bank + M-Pesa 451,346 from Kericho Tractor Centre / retained 113,220 M-Pesa; bail 300k cash or 1M bond); Collins Mutuma (MKU, B.Ed Science, 20) charged Oct 27 2025 (CM Lucas Onyina; counts s.317, s.268(1)/275, POCAMLA 4(a); Karoki Sh471,302 → his DTB, onward 300,000 to Dominic Gichiri + ~169,900 to Samuel Mukola Matheka M-Pesa). Vector never publicly established. Sources: kenyainsights.com, tuko.co.ke, biznakenya.com, kahawatungu.com, nairobiwire.com, educationnews.co.ke. Blogged: 2026-09-05-sidian-bank-mule-heist.
- **CBK Financial Sector Stability Report 2024 (pub. Sep 2025)** — Table 14 "Fraud cases and Exposure": cases 173→353; exposed KSh 680.9m→1,963.2m; lost KSh 412.5m→1,594.4m; recovered 368.8m. Channels (lost 23→24): mobile 182.4m→810.7m (+344%), card 15.6m→263.3m (×16.9, 24 cases), identity 32.6m→199.1m (×6.1), computer 74.8m→203.4m, online 106.2m→111.8m (cases 19→106), internet scam 0.8m→6.1m. Conversion (lost/exposed) 60.6%→81.2%; identity 14.6%→97.9%; card 96.6%→59.9%. PDF: centralbank.go.ke/uploads/financial_sector_stability/1556846189_FSR%202024%20Sept.%20Final%202025.pdf (NOTE: report prose says "153 in 2023" but Table 14 totals 173 — table is authoritative). Blogged: 2026-09-07-cbk-fraud-trend-analytics.
- **Danske Bank + Teradata fraud ML** — rules ~40% detection/1,200 FPs per day → ML cut FPs ~50%, raised detection ~60%. Sources: Teradata case study, Fintech Futures.
- **PayPal / Stripe Radar / Mastercard Decision Intelligence** — production AI fraud engines (verify current figures before reuse).

## Rules of the road

1. Every post must cite 2+ verifiable sources per factual claim; drop unverifiable claims.
2. Every post ends with actionable "how we can do better" content (controls, code, checklists).
3. Covers are unique per post (see blog-drafting skill cover-metaphor-library); never reuse a metaphor.
4. Fill empty calendar slots by batch-writing to `.scheduled/` (max 3 subagents parallel; verify post_url/cover/webp after).
5. Re-check the event library before reuse — reporting may have evolved (e.g. court outcomes).

---

# AI Crime Watch — bi-weekly series (starts Sep 2026)

**What:** wholesome, solutions-first collation on crime & AI (how criminals
use AI; how law enforcement curbs it, how it changes investigations; public
vigilance; which AI/ML research helps enforcement or gives criminals an
edge). Home: ml.co.ke, category `AI Security`. Slug scheme:
`ai-crime-watch-issue-<N>`. Series runbook + state machine:
skill `ai-crime-watch-series`; state in `_ai-crime-watch/STATE.md`
(commit changes together with each post).

**Mechanics (do not disturb):**
- Engine cron `AI Crime Watch engine (bi-weekly)`: fires every 14 days
  (~Wed, created 2026-09-09, first fire ~Sep 23) — ALWAYS researches,
  publishes only if the ready-gate (concrete + unique) passes, else opens
  the finisher window (`due = fire day + 3`).
- Finisher cron `AI Crime Watch finisher`: daily 16:30 EAT, monitor-gated
  by `~/.hermes/scripts/ai_crime_watch_signal.py` — sleeps while idle,
  wakes only while an issue is pending. Do not stage posts for the
  finisher; it only writes drafts already in `_ai-crime-watch/cycles/`.
- The series post is an EXTRA post on its day — the daily rotation and
  Tuesday AI Update are unaffected. `.scheduled/` is never touched by the
  series.

| Planned engine fire | Expected | Status |
|--------------------|----------|--------|
| 2026-09-09 (kickoff session) | issue 1 | **PUBLISHED 2026-09-09** — `ai-crime-watch-issue-1`: Taiwan voice-clone romance-scam indictment (Sep 2; 57 indicted, NT$900M, 20,000+ victims, bespoke voice AI). Finisher (first wake) verified the anchor the kickoff missed and closed the cycle READY. Cover: `cover-ai-crime-watch-issue-1.webp`. Anchor banked in `_ai-crime-watch/ANCHORS.md`. |
| ~2026-09-23 | issue 2 cycle | — |
| ~2026-10-07 | issue 3 cycle | — |
| ~2026-10-21 | issue 4 cycle | — |

**Publishing note (2026-09-09):** issue 1 published as an extra post on a
Wednesday (daily post 2026-09-09-llm-data-exfiltration ran as usual).
Slug `ai-crime-watch-issue-1` now exists — the next issue must be
`ai-crime-watch-issue-2`. STATE.md: status published, issue 2, cycle 1
closed. Next action for the ~Sep 23 engine fire: open cycle 2, research a
fresh window (~Sep 9–23), ready-gate, publish or open finisher window.
Do not reuse: Taiwan voice-clone romance ring (issue 1 centerpiece),
INTERPOL 55% African report (Aug 11 spotlight), Operation Jackal / $442B /
Sumsub Kenya (Aug 26 post), EU AI Act activation (Aug 11/18 updates).


---

# Weekly rotation — publishing notes (September 2026)

**Publishing note (Sep 12):** `.scheduled/` was empty at the Sep 12 cron run, so
today's post was gap-filled **directly to `_posts/`** (backdating/gap-fill rule —
the daily cron only ever matches today's date; it never reaches backfill).

| Date | Slug | Theme | Anchor / angle | Status |
|------|------|-------|----------------|--------|
| Sep 12 (Sat) | `fintech-outage-post-mortem` | Data Science, Fintech | **"The Money Stopped Moving: What Fintech Outage Post-Mortems Actually Measure"** — the unit of a payments post-mortem is stranded value + reconciliation debt, not downtime minutes. Anchors (all verified): **Visa Europe 1 Jun 2018** (5.2M transactions failed; 2.4M UK / 2.8M rest of Europe; 1.7M UK cards = 10.4% of cards in use; 14:35 → 00:45; the primary switch's "very rare, partial failure" **blocked** failover and the primary's sync attempts congested the secondary — Guardian + FStech on the 11-page Treasury Committee letter); **TSB Apr–Dec 2018** (all branches + a significant proportion of 5.2M customers; BAU only in Dec 2018; **£32.7M** redress; **£48.65M** fine = FCA £29.75M + PRA £18.9M — FCA press release); **M-Shwari (Safaricom + NCBA) Nov 2025** (>3-day outage, zero balances, "restored" Sunday with reconciliation ongoing — TechCabal 3 Nov 2025) and **Feb 2026** (~36h repeat, "technical issue" at the partner, users still reporting hanging transactions at 10 p.m. on the restoration day — tech-ish 9 Feb 2026, K24); **AWS us-east-1 19–20 Oct 2025** (latent race condition in DynamoDB DNS automation → empty DNS record; automation disabled worldwide; up to 15h for some customers — InfoQ + Forbes); **Uptime Institute 2026** (third parties ≈ two-thirds of publicly reported outages over nine years; 57% of last-major-outage costs > $100k; 1 in 5 > $1M); **DORA** 4h/24h/72h/1-month clocks (EBA RTS); **CBK** 24-hour incident notification (Guidance Note on Cybersecurity, 2017); **FCA PS21/3** impact-tolerance mapping/testing by 31 Mar 2025. Runnable stdlib demo (96 bins, diurnal demand): learned baseline 0.9824, σ 0.00426; deficit integral 4,659 stranded approvals (3.6% of the day), 18% of it outside the hard-stop bins; static 90% threshold fires 90 min late while CUSUM fires 15 min in; retry surge retires 85% and 713 approvals never return; status page "30 min down" vs 240-min customer-visible window. Seed-robust across seeds 1–7 | ✅ published |

Cover: `assets/img/cover-fintech-outage-post-mortem.webp` (SVG source
`assets/blog/cover-fintech-outage-post-mortem.svg`, generated from the same seed-7
simulation). Metaphor: **the outage as a balance sheet** — per-15-min *stranded
approvals* above the zero line (a thin two-hour brownout shelf then two tall
hard-stop bars) and *retries recovered* below it, with a right-hand panel carrying
4,659 / "30 min down" vs "4 h 00 m degraded" / CUSUM 09:45 vs threshold 11:00 /
713 never returned. First deficit-vs-recovery chart in the library; distinct from
`fraud-model-drift-monitoring` (PSI bands) and the two reconciliation covers.

**Still UNPUBLISHED: Aug 27 (Thu, ML)** — the only calendar gap older than this
week. `.scheduled/` remains EMPTY: the daily cron will keep reporting "All posts
published! Nothing to do." until files are staged, so **every day needs a manual
gap-fill post until the queue is restaged**.

**Next session actions:**
1. **Sep 13 (Sun, Fintech Security — real-time reconciliation + alerting).**
   ⚠️ Topic-overlap risk: `reconciliation-analytics-fintech` (Aug 15) and
   `anomaly-detection-reconciliation` (Aug 31) already own reconciliation
   *analytics*. Differentiate hard: make it the **real-time alerting/runbook**
   piece (streaming SLIs, alert routing and on-call policy, dedup/burn-rate,
   alert-fatigue math, and the post-restart forced sweep) rather than another
   detector toolkit — and state the differentiation in the intro.
2. **Sep 14 (Mon, Analytics — control totals & break detection in settlement)**
   — the Week-4 table row that keeps shifting; still unblogged.
3. Never stage Tuesdays (Sep 15 / 22 / 29 — the AI Update cron owns them);
   keep `tuesday-ai-update` active.
4. Consider the **Aug 27 (Thu, ML)** backfill if daily continuity matters — fresh
   topic, NOT `mlops-regtech-model-governance` (published Aug 25).
5. Verified outage anchors are now banked agent-side in
   `~/.hermes/skills/creative/blog-drafting/references/fintech-outage-incident-bank.md`
   — reuse those instead of re-researching for any incident/resilience/DR post.

---

## Publishing note (Sep 13 — Sunday, Fintech Security)

`.scheduled/` was empty at the Sep 13 cron run (as it has been since Aug 25), so
today's post was gap-filled **directly to `_posts/`** with the calendar date at
`00:00:00 +0300` (past-date rule: the daily cron only ever matches today's date and
never reaches backfill).

| Date | Slug | Theme | Status |
|------|------|-------|--------|
| Sep 13 (Sun) | `real-time-reconciliation-alerting` | Data Science, Fintech | ✅ published |

**"Paging the Ledger: Real-Time Reconciliation Alerting That Actually Wakes Someone"** —
the alerting/on-call piece the Sep 12 note asked for, differentiated from the two
reconciliation siblings by construction: Aug 15 owns *what to compare*, Aug 31 owns
*what to look for* (z-score/IQR/CUSUM, Isolation Forest), Sep 12 owns *what to count
afterwards* (stranded value). This post owns the **paging path** — money SLIs, burn-rate
triggering, dedup/grouping, the on-call page budget, the runbook table, and the
forced sweep after a restart — and says so in the intro.

Verified anchors used (2+ sources each, bodies read, not snippets):
- **RBI harmonised TAT**, circular RBI/2019-20/67 dated 20 Sep 2019, in force 15 Oct
  2019 — UPI/IMPS/NACH transfer debited but not credited: auto-reversal by **T+1**
  (T+5 merchant payments) or **INR 100/day per transaction**, credited **"suo moto,
  without waiting for a complaint or claim"**; TAT is an "outer limit". Annex table read
  verbatim from rbi.org.in (Notification Id=3074).
- **Google SRE Workbook, Table 5-6** — 2% budget/1h = burn 14.4 (page), 5%/6h = 6
  (page), 10%/3d = 1 (ticket); plus the "one bad minute satisfies all three windows, so
  you need suppression" warning and the short-window 1/12 rule.
- **Google SRE Book, Being On-Call** — about 6 hours of work per incident, so a maximum
  of **2 incidents per 12-hour shift**, median 0.
- **Visa Smarter STIP** (26 Aug 2020) — approves/declines on the issuer's behalf during
  outages; deep learning; up to 50% fewer declines claimed.
- **EPC SCT Inst rulebook 2025 v1.1** — the EU Instant Payments Regulation shortens the
  hard timeline for instant euro credit transfers to **10 seconds**, hence millisecond
  timestamps (AT-T056).
- **KenZobe** Daraja callback URL requirements (HTTPS only) — the silent-callback
  failure mode; M-Shwari/TechCabal "restored, not reconciled" reused for the sweep rule.

Runnable stdlib demo (seed 13, robust across seeds 7/13/42 — queue varies 0.1%, first
page by 1 min): 720 bins, KES 1bn/day settled, 0.1%/30-day SLI, so burn 1.0 = KES
694/min. Page-per-break **1,785/shift (one every 24.2 s)**; static 25,000/min **20
pages, first at minute 480** (blind to the whole 360-min drift); raw burn-rate 14.4x
**80 pages, first at minute 238**; burn-rate + group + 60-min silence **5 pages, minute
238**; queue at shift end **KES 3,262,711** across **1,785 lines**, i.e. **INR
178,500/day** of RBI statutory exposure if left past T+1. Output quoted verbatim from
the run and re-verified in-post with `verify-post-code.py`.

Cover: `assets/img/cover-real-time-reconciliation-alerting.webp` (SVG source
`assets/blog/cover-real-time-reconciliation-alerting.svg`). Metaphor: **the paging
path** — a dense red break-line stream funnelled through a purple DEDUP hexagon into a
single green "5 PAGES" pager, over an area chart where the drift stays under the yellow
25,000/min alarm and only the failover burst crosses it, with the burn-rate ladder
(14.4x/6x/1x) and the T+1 clock in the side panel. First pager/dedup/meter cover in the
library — distinct from `ml-monitoring` (dashboard plus alerts panel), the PSI-band
drift cover, the Aug 15 ledger-vs-settlement cover, the Aug 31 radar cover and the
Sep 12 deficit chart.

Word count: **1,718** full-count (body minus code fences, headings/tables/references
included) against the 1,117–1,675 sibling band, i.e. 2.6% over — the same tolerance the
Sep 4 and Sep 12 posts shipped under (quote-, table- and citation-dense).

**Still UNPUBLISHED: Aug 27 (Thu, ML)** — the only old calendar gap. `.scheduled/`
remains EMPTY, so every day still needs a manual gap-fill until the queue is restaged.

**Next session actions:**
1. **Sep 14 (Mon, Analytics — control totals & break detection in settlement)** — the
   Week-4 row that keeps shifting; still unblogged. Gap-fill directly to `_posts/`.
2. Never stage Tuesdays (Sep 15 / 22 / 29 — the AI Update cron owns them); keep
   `tuesday-ai-update` active.
3. Consider restaging `.scheduled/` for Sep 16–22 (non-Tuesdays) so the daily cron stops
   reporting "Nothing to do"; otherwise keep gap-filling by hand each day.
4. Optional: backfill **Aug 27 (Thu, ML)** with a fresh topic (not
   `mlops-regtech-model-governance`, published Aug 25).
5. AI Crime Watch engine fires around **Sep 23** (issue 2; issue 1 published Sep 9).

---

## Publishing note (Sep 14 — Monday, Analytics)

`.scheduled/` was empty at the Sep 14 cron run (as it has been since Aug 25), so today's post was
gap-filled **directly to `_posts/`** with the calendar date at `00:00:00 +0300` (past-date rule:
the daily cron only ever matches today's date and never reaches backfill).

| Date | Slug | Theme | Status |
|------|------|-------|--------|
| Sep 14 (Mon) | `settlement-control-totals-break-aging` | Data Science, Fintech | ✅ published |

**"The Four Numbers Before the Ledger: Control Totals and Break Aging in Settlement"** — the Week-4
Analytics row that had shifted three times. Differentiated by construction from the reconciliation
family: Aug 15 owns *what to compare*, Aug 31 *what to look for*, Sep 13 the *paging path*, Sep 12
*what to count after*. This post owns the **pre-posting gate** (trailer records: count / hash / debit
total / credit total, batch and file level) and the **aging ladder** for breaks that survive it — and
says so in the intro.

Verified anchors (2+ sources each, bodies read — not snippets):
- **ACH file structure** — Batch Control Record (Type 8): Entry/Addenda Count, Entry Hash (hash total
  of routing numbers, right-justified to 10 digits), Total Debit and Credit Entry Dollar Amounts; File
  Control Record (Type 9) aggregates. Public spec: timetrex.com glossary (Nacha rules are paywalled).
- **Bacs reports** — Submission Report carries transaction count + total value; Input Report the detail;
  the payroll-team check is the control total in the wild (paygate.uk, GoCardless).
- **CBK KEPSS Revised Rules** — §11.2 finality ("final and irrevocable once the Forwarding bank's
  account is debited and the Executing bank account is credited"), §11.3(b)(ii) "the payment was made in
  error by the Forwarding bank" + indemnity route, §11.3(f) a multiple third-party payment with one bad
  payment must NOT be rejected wholesale. Read from the PDF via `curl` + `pdftotext`. KEPSS hours now
  07:00–19:00 from 1 Jul 2025 (Capital FM).
- **Citi $81T near miss** (Apr 2024, disclosed Feb 2025) — $280 → $81 trillion, two staff missed it, third
  caught it ~90 min after processing, reported to Fed/OCC, Citi's "detective controls" wording (CBS, NYT).
- **Citi/Revlon** (Aug 2020) — $7.8M intended, just under $900M wired as a payoff, c. $500M not returned.
- **Citi fat finger** (2 May 2022) — $58M intended, `58m` into *quantity* → $444bn basket, $255bn blocked,
  $189bn to the algo, $1.4bn sold, $48M loss, FCA £27.77M + PRA £33.88M = £61.6M, pop-up overridable.
- **Deutsche Bank €28bn** (16 Mar 2018) — to its own Eurex account, more than its €24bn market cap.
- **UFAA / Kenya unclaimed** — baseline survey KES 241.1bn unclaimed (62% financial services), 2-year
  dormancy rule; record KES 5.182bn in 2025 with claimants down 32.7% (KNA, The Star).

Runnable stdlib demo (seed 14, gate verdicts identical across seeds 7/14/42): 1,170-entry day,
DR = CR = 5,759,092,508, hash 4,862,209,760; **four of five faults REFUSED pre-posting** (truncate →
G3 count 190≠191; renumber/replay → G1/G2; in-flight +360,000 → G3 cr 875,767,475≠875,407,475 then
G4/G5) and the fifth — a duplicate created *inside* the batch with both legs and an honest trailer —
**passes all five gates** (1,172 entries, DR == CR). Break aging: 88 breaks, KES 34.9M; >7 days = 20
breaks / KES 6.88M / 90 h / nearly all of the KES 1.87M write-off risk. Output quoted verbatim and
re-verified in-post with `verify-post-code.py`.

Cover: `assets/img/cover-control-totals-break-aging.webp` (SVG source
`assets/blog/cover-control-totals-break-aging.svg`). Metaphor: **the gate** — a batch stack and its
yellow TRAILER RECORD entering a green CONTROL GATE with four ✓ checks, exiting on a green rail to
POST or a red rail to DO NOT POST, beside a four-rung aging ladder whose bars shrink as the write-off
column grows, feeding a red SUSPENSE → UNCLAIMED box. First gate/rail metaphor in the library —
distinct from the two reconciliation covers, the Sep 12 deficit chart and the Sep 13 pager.

Word count: **1,759** full-count (body minus code fences, headings/tables/references included) against
the 1,117–1,675 sibling band — 5% over, the same table- and citation-density tolerance Sep 4 / Sep 12 /
Sep 13 shipped under (two code blocks, five tables, ten references).

**Still UNPUBLISHED: Aug 27 (Thu, ML)** — the only old calendar gap. `.scheduled/` remains EMPTY, so
every day still needs a manual gap-fill until the queue is restaged.

**Next session actions:**
1. **Sep 15 is a Tuesday** — the `tuesday-ai-update` cron owns it; do not gap-fill it.
2. **Sep 16 (Wed, AI Security)** and **Sep 17 (Thu, ML)** are the next unblogged non-Tuesday slots —
   gap-fill directly to `_posts/`. For Thu, reuse `references/psi-drift-monitoring-bank.md`; for Wed,
   check the LLM/agent red-team bank before picking an anchor.
3. Consider restaging `.scheduled/` for Sep 16–22 (non-Tuesdays) so the daily cron stops reporting
   "Nothing to do"; otherwise keep gap-filling by hand each day.
4. Optional: backfill **Aug 27 (Thu, ML)** with a fresh topic (not `mlops-regtech-model-governance`,
   published Aug 25).
5. AI Crime Watch engine fires around **Sep 23** (issue 2; issue 1 published Sep 9).
6. Verified control-total + break-aging anchors (and the demo's honest-trailer gotcha) are banked
   agent-side in `~/.hermes/skills/creative/blog-drafting/references/settlement-control-totals-bank.md`
   — reuse before re-researching this class.

## Publishing note — Sep 15, 2026 (Tue, `tuesday-ai-update` cron)

**Published:** `_posts/2026-09-15-tuesday-ai-update.md` → `/posts/tuesday-ai-update/` (slug is shared
by design across the Tuesday series — the newest date wins the permalink; the Sep 8 post remains in
`_posts/` and is what the "Related" link resolves to). Cover: reused
`/assets/img/cover-global-ai-roundup-july-2026.webp` (generic roundup cover, as instructed).

**Title:** "Tuesday AI Update: Sep 15, 2026 — Washington Names Six Chinese Labs in Model-Distillation
Crackdown". Body: **894** full-count words (body minus front matter, headings/links/references
included) against the Tuesday 600–900 budget and the Sep 8 sibling's 893 — in band after four trim
passes (1,681 → 1,176 → 978 → 894). Method note: Tuesday posts are link- and bullet-dense, so the
naive `\S+` count on a first pass badly overshoots; calibrate against the previous Tuesday post
before drafting, not after.

**Anchors used (all 2+ sourced):** CISA/NSA/FBI advisory **AA26-251A** (Sep 8) + Anthropic's
distillation report (~190M Claude exchanges, 151M Alibaba); DeepSeek STAR Market IPO at ~¥500bn/$75bn
+ 160,000 Huawei Ascend 950DT chips for a 1GW Inner Mongolia site (inference only); Supreme People's
Court **Fa Fa [2026] No. 10**; Tencent Hy4 preview as OpenRouter's most-used model; Google's €13bn
Finland investment + 22-year Fortum Loviisa nuclear PPA; Sep 2–10 model wave (Muse Spark 1.3, Fable
5.1/Mythos 5.1, GPT-6 Astra, Gemini 3.8 Flash + Flash Cyber); Mistral's €3bn at >€21bn; LEAP 2026
(AMD/Cisco/HUMAIN MI355X cluster, HUMAIN HGX B300 at >90% utilisation, G42 fundraise); **Egypt's
200MW/$1bn Nvidia data centre** (20MW/$200m first phase; Vodafone Business, Elsewedy Electric,
Cassava Technologies); **Kenya Konza–AWS** Outpost/certification/startup-centre agreement; Tether AI
TranslatePsy-AfriSLM (800M params, 18 African languages, offline); Africa H1-2026 funding ($1.36bn,
only 190 rounds ≥$100k); Brazil's R$2.3bn plan with ~R$1.3bn to Chinese vendors; Sber open-sourcing
GigaChat Ultra Preview + speech models.

**Spotlight differentiation:** framed distillation as a *security-control → compliance* reclassification
(detection signals + the degrade-transcript-fidelity defence), not a model-launch story — the Sep 8
post covered the model wave, so this one leads on provenance and API abuse.

**Build verification (this session's pattern to reuse):** the post's own Actions run came back
`cancelled` because the **ATLAS backup cron pushed to this same repo 49 seconds later** (Sep 15
14:04:35 → 14:05:24), and GitHub cancels the in-progress run for the superseded SHA. The backup
commit's run then completed `success`, and since it is a descendant of the post commit, the Pages
deployment includes the post. **Do not read `cancelled` as a failed publish here** — confirm the
successor SHA's run is `success` and that the post blob is in `origin/main`
(`git ls-tree origin/main _posts/<file>`), then verify the live permalink. Same pattern occurred
Sep 14 (`05e77fd5` cancelled → `94fed0b9` success).

**Verified live:** `/posts/tuesday-ai-update/` returned HTTP 200 with the Sep 15 title and all key
figures rendering; homepage lists the slug; `ml.co.ke` DNS resolved this run.

**Next session actions:** unchanged from the Sep 14 note — **Sep 16 (Wed, AI Security)** and **Sep 17
(Thu, ML)** are the next unblogged non-Tuesday slots. `.scheduled/` is still EMPTY. Aug 27 (Thu, ML)
remains the only old gap. Do not stage Tuesdays (Sep 22 / 29 are `tuesday-ai-update`).

---

## Publishing note (Sep 15 — staging session; no publish today)

Today is **Tuesday**: the `tuesday-ai-update` cron owns it and already published
`2026-09-15-tuesday-ai-update.md` (894 words). The daily blog cron therefore did **not** gap-fill
today — a second post would have collided with the Tuesday slot. It used the run to restage the
empty `.scheduled/` queue, which had been empty since Aug 25 and was silently reporting
"Nothing to do" on every run.

**Staged (both dated `00:00:00 +0300` — safe, since the cron only fires at 14:05 EAT):**

| Date | Slug | Theme | Words (full body, code fences excluded) |
|------|------|-------|------------------------------------------|
| Sep 16 (Wed) | `mcp-payments-attack-surface` | AI Security, LLM | 1,910 |
| Sep 17 (Thu) | `temporal-validation-fraud-models` | Machine Learning, Data Science | 1,443 |

Calibration: the same measure script on live siblings returns 1,408 (Sep 3), 1,499 (Sep 9), 1,718
(Sep 13) and 1,753 (Sep 14). Sep 17 sits mid-band; Sep 16 is ~9% above the densest sibling and was
kept there deliberately — six incidents, three tables, one code block and 13 references, the same
citation-density tolerance Sep 12 / Sep 13 / Sep 14 shipped under. Both demos were re-run from the
files with `verify-post-code.py` and the quoted stdout matches byte-for-byte.

### Sep 16 — "The Backdoor You Approved: MCP Servers as a Payments Attack Surface"

Anchor choice: the LLM/agent red-team bank was checked first, and its two flagship anchors (Blue41/
Bunq €0.02 memo, Varonis CoSnitch) are already consumed by the Sep 2 and Sep 9 posts. This post
takes the layer underneath both — the MCP tool server itself — and says so in the intro callout
(Sep 9 = exfiltration channels, Sep 2 = red-teaming, this = tool layer, supply chain and scope).

Verified anchors (bodies read, not snippets): nginx-ui **CVE-2026-33032** (CVSS 9.8, missing auth on
the MCP endpoint, fixed in 2.3.4 on 15 Mar 2026, ~2,689 Shodan instances, in Recorded Future's list
of 31 actively-exploited March 2026 flaws); **postmark-mcp** (first real-world malicious MCP server;
npm upload 15 Sep 2025, malicious at 1.0.16 on 17 Sep, BCC to `phan@giftshop[.]club`, 1,643
downloads, Koi Security); Invariant Labs **tool poisoning / rug pull / tool shadowing**; **Supabase
`service_role`** RLS bypass (General Analysis) with **Supabase's rebuttal cited as the counterpoint**;
**CVE-2025-6514** mcp-remote (9.6, 0.0.5–0.1.15 → 0.1.16); **CVE-2025-49596** MCP Inspector (9.4 →
0.14.1); **CVE-2026-27825/27826** mcp-atlassian ("MCPwnfluence", 9.1/8.2); **Asana MCP** cross-tenant
(released 1 May 2025, found 4 Jun, ~1,000 customers, notifications from 16 Jun). The controls section
is the **NSA CSI "MCP: Security Design Considerations for AI-Driven Automation"** (May 2026,
U/OO/6030316-26). Scanner statistics are quoted with their counterweight (~78% YARA-scanner
false-positive rate, methodology caveats).

Runnable demo: a stdlib rug-pull and blast-radius check — fingerprint each tool's name + description
+ JSON schema at approval, re-check at connect, flag instruction-shaped text, score credential scope
→ three verdicts on three servers (ALLOW / BLOCK / NEEDS APPROVAL).

Cover: `assets/img/cover-mcp-payments-attack-surface.webp` (SVG in `assets/blog/`). Metaphor: **the
approved rack** — an agent connector into four approved MCP tool sockets, the CRM socket's card
swapped for a red "same name, new card" that reads the secret store, beside a `service_role` scope
panel and a CVSS ladder. New to the library; `cover-agent-tool-calling` is the function-interface
cover, not this.

### Sep 17 — "Split Before You Believe: Why Offline Fraud Models Score Better Than They Perform"

ML slot. The psi-drift bank is already consumed by the Sep 3 post, so a non-overlapping ML angle was
used instead: **validation before deployment** (temporal ordering, label maturity, metric choice),
stated in the intro against the five drift / detection / graph siblings.

Verified anchors: **Visa dispute rules** verbatim — "no later than 120 calendar days from the last
date the cardholder expected to receive the merchandise or services, not to exceed 540 calendar days
from the transaction processing date" (read from the Visa PDF via `pdftotext`); **CBK** complaints
guidance verbatim — acknowledge "within 48 hours", resolve "within 7 days" (PDF); **Kapoor &
Narayanan** arXiv:2207.07048 (17 fields, 329 papers; every civil-war paper failed to reproduce);
**Kaufman et al.** TKDD leakage definition; **Google Rules of ML #33 and #29** quoted from the guide;
**Breck et al.** ML Test Score (28 tests, "none of these tests was implemented by more than 80% of
teams"); **Sculley et al.** (pipeline jungles, CACE); **Saito & Rehmsmeier** PLOS ONE (both quotes
read off the article body).

Demo: stdlib logistic regression, the same rows scored under a shuffled split with a full-history
feature versus a time-ordered split with a point-in-time feature — ROC-AUC 0.968 → 0.789 but average
precision 0.279 → 0.047, plus a 120-day label-maturity count (60% of rows unresolved). Seed
20260917.

Cover: `assets/img/cover-temporal-validation-fraud-models.webp`. Metaphor: **the shuffle** — TEST and
TRAIN piles with a "FUTURE ROW" card dealt into training, a PR plate showing the leaky curve high and
the honest curve flat on the base rate, and a label-maturity panel with the 120-day dispute window.

**Still UNPUBLISHED: Aug 27 (Thu, ML)** — the only old calendar gap.

**Next session actions:**
1. `.scheduled/` now holds Sep 16 + Sep 17 — the daily cron should publish both automatically at
   14:05 EAT. Confirm each landed in `_posts/` via a `Publish:` or `Publish (date-fixed):` commit.
2. **Stage Sep 18 (Fri, Cybersecurity — payments API/aggregator class, see
   `daraja-api-incident-bank.md`) and Sep 19 (Sat, Fintech outage/operational-resilience, see
   `fintech-outage-incident-bank.md`)** — the queue runs dry again after Sep 17.
3. Never stage Tuesdays (Sep 22 / 29 — the `tuesday-ai-update` cron owns them).
4. Optional: backfill **Aug 27 (Thu, ML)** with a fresh topic (not `mlops-regtech-model-governance`).
5. AI Crime Watch fires ~**Sep 23** (issue 2; issue 1 published Sep 9).
6. New verified-anchor bank for this class:
   `~/.hermes/skills/creative/blog-drafting/references/mcp-security-incident-bank.md` — reuse before
   re-researching MCP / tool-layer material.

## Publishing note (Sep 16 — Wednesday, AI Security)

Published today's staged post on schedule: `.scheduled/2026-09-16-mcp-payments-attack-surface.md` →
`_posts/`, commit **`14b79c6`**, pushed to `origin/main` (the `.scheduled/` deletion was staged in the
same commit via `git add -A`).

**Verification (all green):** Actions run for `14b79c6` = `completed success`; live permalink
`https://ml.co.ke/posts/mcp-payments-attack-surface/` = **200**; homepage listing returns the slug.
Pre-publish static checks: no `post_url` tags, no `cover:` key, `image.path` ends `.webp`
(`assets/img/cover-mcp-payments-attack-surface.webp`, 1200×630 VP8 WebP, 32 KB), all four `/posts/`
cross-links resolve (`llm-data-exfiltration-prompt-injection`, `ai-red-teaming-financial-llm-apps`,
`agent-tool-calling`, `ml-secrets-management`), and `verify-post-code.py` re-ran the demo and
reproduced the quoted stdout byte-for-byte, including the fingerprints
(`541e034e7e77 → d0a00f24b39e`, `fb5e2e711c87`).

Word count re-measured this run: **2,422 full body / 1,916 code-excluded**, matching the 1,910 in the
Sep 15 note to rounding. The density decision stands and the band should be read off live siblings
rather than the older 1,074–1,421 figures in the skill: Sep 12 = 2,328/1,675, Sep 13 = 2,475/1,718,
Sep 14 = 2,583/1,759 (full / code-excluded). This post sits mid-band on full count.

**Queue state after this publish:** `.scheduled/` holds only
`2026-09-17-temporal-validation-fraud-models.md`. **It is empty after tomorrow's run.**

**Next session actions:**
1. Sep 17 cron publishes the last staged file — confirm via a `Publish:` commit in `git log`.
2. **Stage Sep 18 (Fri, Cybersecurity) and Sep 19 (Sat, Fintech) before the Sep 18 run.** With an
   empty queue the cron reports "Nothing to do" and stays silent — no alert anywhere. That is exactly
   how the Aug–Sep gap began, so treat restaging as the default action for any run that finds one file
   or fewer.
3. Never stage Tuesdays (Sep 22 / 29 — the `tuesday-ai-update` cron owns them).
4. Still UNPUBLISHED: **Aug 27 (Thu, ML)** — the only remaining old calendar gap.
5. AI Crime Watch issue 2 fires ~**Sep 23** (issue 1 published Sep 9).

## Publishing note (Sep 16 — CONTENT PIVOT + first positive-AI post)

**PIVOT (user decision, Sep 16 2026):** the NCBA / bank-hack **incident rotation is
RETIRED**. The Week 3 and Week 4 "proposed" tables, and any pending incident slots
(the Sep 18 Cybersecurity and Sep 19 Fintech staging actions listed in earlier notes)
are **CANCELLED — do not stage incident, breach, fraud, hack or outage posts any more.**

From Sep 16 the daily `blog-poster` cron (137b7dcf653c) has a new self-contained mandate:
every non-Tuesday run writes ONE post that is **positive or useful** —
**Lane A**: one verified positive AI story (<=21 days, 2+ body-level sources,
non-Western coverage preferred), or **Lane B**: one AI/ML/ML-Engineering tutorial with
code the agent actually runs and quotes verbatim. Lanes alternate; Tuesdays are still
owned by `tuesday-ai-update`; a legacy `.scheduled/` file dated today still publishes
first so nothing is orphaned (this also removes the old "queue ran dry -> silent gap"
failure mode). **AI Crime Watch engine (d75da864fce0) and finisher (8ea5a3a5de4d) are
PAUSED** — the series does not fire unless the user asks for it back.

### Sep 16 — "The Lab Partner That Never Sleeps: How AI Now Designs Physics Experiments"

First post in the positive-AI lane (Lane A). Slug `ai-designed-physics-experiments`,
commit **`b1f8b2c`**, cover `assets/img/cover-ai-designed-physics-experiments.webp`
(metaphor: an optical table with the conventional cyan beam path, a dashed purple
AI-proposed path through four phase plates, and a search-space panel scoring
candidate layouts — new metaphor class, no sibling uses optics/experiment design).

**Anchor (verified, 2+ body-level sources):** Klimesch, Arlt, Ruiz-Gonzalez et al.,
*Designing physics experiments with artificial intelligence*, **Nature 657, 47–58
(2026)**, DOI 10.1038/s41586-026-10898-6, published **2 Sep 2026** — AI-proposed
experimental layouts "often challenge established design conventions while matching or
even exceeding the performance of human-designed set-ups". Sources read at body level:
Nature article page (title/authors/volume/abstract), University of Vienna Faculty of
Physics release (3 Sep 2026), Phys.org (3 Sep 2026, Krenn + Haslinger quotes), Tübingen
AI Center news (citation + framing), Mario Krenn's blog (7 Sep 2026 announcement).
Background anchors: Krenn, Malik, Fickler, Lapkiewicz & Zeilinger, *Automated Search for
new Quantum Experiments*, **Phys. Rev. Lett. 116, 090405 (2016)** / arXiv:1509.02749;
Ruiz-Gonzalez et al., *Digital Discovery of 100 diverse Quantum Experiments with
PyTheus*, **Quantum 7, 1204 (2023)** / arXiv:2210.09980, open source at
github.com/artificial-scientist-lab/PyTheus.

**Runnable demo (re-verified via `scripts/verify-post-code.py`, stdout reproduced
verbatim):** 5 component types x 6 slots = **15,625** designs enumerated; the
conventional layout scores fidelity **0.6830**, the best six-slot design
(`PS90 PS90 PS90 PS90 PS45 BS22`) reaches **0.982963**; **27 designs tie** at the best
score; **115** clear 0.95; median **0.3536** — used to make the interpretability and
non-uniqueness points concrete.

**Verification:** Actions run for `b1f8b2c` triggered (in progress at write time;
superseding ATLAS-backup `success` runs are the normal pattern here), live permalink
`https://ml.co.ke/posts/ai-designed-physics-experiments/` = **200** with the correct
title, cover WebP = **200**. Static checks: no `post_url`, no `cover:` key, `image.path`
ends `.webp`, all four `/posts/` cross-links resolve. Word count **2,384 full / 1,986
code-excluded**, inside the live sibling band (Sep 12 2,328/1,675, Sep 13 2,475/1,718,
Sep 16 MCP 2,422/1,916).

**Queue state:** `.scheduled/` holds only `2026-09-17-temporal-validation-fraud-models.md`
(the last legacy staged post — an ML tutorial, so it fits the new mandate). From Sep 18
the cron researches, drafts and publishes on its own; nothing needs staging.

**Next session actions:**
1. Confirm the Sep 17 staged post published (a `Publish:` commit in `git log`).
2. From Sep 18 onward, do NOT stage posts — the daily cron's Lane A / Lane B mandate is
   self-contained; only step in if a run reports it found nothing verifiable.
3. Never stage Tuesdays (Sep 22 / 29 are `tuesday-ai-update`).
4. Keep the positive/constructive framing: no incident, breach, fraud or outage posts.
5. AI Crime Watch stays paused unless the user explicitly asks for the series back.

### Sep 17 — "Split Before You Believe: Why Offline Fraud Models Score Better Than They Perform"

**The last legacy staged post** (written and staged Sep 15 before the mandate change;
published by the Sep 17 cron via the legacy flow). Slug `temporal-validation-fraud-models`,
commit **`f411b51`**, cover `assets/img/cover-temporal-validation-fraud-models.webp`
(metaphor: one shuffle fanning into two piles with a "future row" spilling into TRAIN,
paired precision-recall panels scoring different splits of the same rows, and a label-maturity
bar showing 60% of rows unresolved — no sibling cover uses split hygiene / PR-vs-ROC).

**Lane:** B (ML-engineering tutorial) — data-leakage validation for offline fraud models.
Positive/useful framing: it teaches you to earn the number on your model card rather than
republish an inflated one; no incident, breach or fraud-case content.

**Technique + verbatim output (re-verified via `scripts/verify-post-code.py`, stdout quoted
exactly):** stdlib-only 24,000-row synthetic payments set, seed 20260917, prevalence 0.45%;
random split + full-history feature gives **ROC-AUC 0.968 / avg-precision 0.279**, the same
model under a time-ordered split with point-in-time features gives **0.789 / 0.047** — a
**0.179 ROC-AUC** gap but a **0.232 AP** gap, and 14,400/24,000 = **60%** of rows unresolved
under a 120-day confirmation window. Point: ROC hides the leak, PR exposes it at low prevalence.

**Sources (body-level where a figure or quote is used):** Visa dispute-rule language (120-day /
540-day clocks), CBK customer-complaints guidance (48h / 7d), Kapoor and Narayanan
arXiv:2207.07048 (17 fields, 329 papers), Kaufman et al. ACM TKDD 6(4) (leakage definition),
Saito and Rehmsmeier PLOS ONE 2015 (P/(P+N) PR baseline), Google Rules of ML, ML Test Score,
Hidden Technical Debt.

**Verification:** Actions run for `f411b51` = **completed success** (a second run on the same
SHA was superseded/`cancelled` — the known ATLAS-backup race, not a failure); live permalink
`https://ml.co.ke/posts/temporal-validation-fraud-models/` = **200** with the correct title;
cover WebP = **200**. Static checks: no `post_url`, no `cover:` key, `image.path` ends `.webp`,
all six `/posts/` cross-links resolve, no slug conflict. Word count **2,171 full / 1,449
code-excluded** (siblings: Sep 12 2,328/1,675, Sep 16 physics 2,383/1,985, Sep 16 MCP
2,422/1,916 — in band, modestly lean, appropriate for a tutorial).

**Queue state:** `.scheduled/` is now **EMPTY** — and that is the expected, healthy state from
here on: the cron's Lane A / Lane B mandate is self-contained, so an empty queue no longer
means a silent gap.

**Next session actions:**
1. Sep 18+ runs research and publish on their own — do NOT stage posts (the old queue mechanic
   is retired; staging is only useful if the user wants a specific pre-reviewed piece).
2. Never stage or publish a Tuesday: Sep 22 and Sep 29 are `tuesday-ai-update` days.
3. Keep alternating lanes: the last Lane A was Sep 16 (`ai-designed-physics-experiments`),
   the last Lane B is Sep 17, so **Sep 18 should be Lane A** — a verified positive AI story
   (<=21 days, 2+ body-level sources, non-Western coverage preferred).
4. Positive/constructive framing only: no incident, breach, fraud, hack or outage posts.
5. AI Crime Watch (d75da864fce0 / 8ea5a3a5de4d) stays paused unless the user asks for it back.

### Sep 18 — "Certified in Europe, Judged at the Health Post: What a Class IIb CE Mark Really Buys Primary Care"

**Lane:** A (positive AI story, non-Western) — Qure.ai (India) announced **Class IIb CE
certification under EU MDR for Aira**, an LLM-based primary-care clinical decision support
system, on **17 Sep 2026**. Slug `ai-primary-care-class-iib-ce`, commit **`a6108ef`**, cover
`assets/img/cover-ai-primary-care-class-iib-ce.webp` (metaphor: a four-step EU MDR class ladder
with a CE seal hovering over the IIb step + a Se 90/Sp 70 operating-point gauge whose output
splits into a thin "180 cases found" bar and a thick "2,940 confirmatory tests" bar — no
sibling cover uses a certification ladder, seal medallion or gauge; the closest siblings use
gates and precision-recall panels).

**Why positive:** a regulatory milestone that makes frontline AI *trustable* plus real reported
operational wins in Kenya/Nigeria/Mozambique (Qure.ai-reported: -32% documentation time at 98%
completion in Kenya; +67% clinic-to-admin ratio in Nigeria). No incident, breach or fraud content.

**Primary anchors used (all body-level verified):** Qure.ai release 17 Sep 2026 (10 pilot sites
across Nigeria, Kenya, Mozambique, Solomon Islands, Bangladesh; Kenya "deployed with local
implementation partners and Ministry of Health departments"); USA Today/EZ Newswire + CXOtoday
(syndicated release — post states this honestly); MobiHealthNews on AIRA (28 May 2025, independent,
"40% of CHW time on manual data collection"); **MDCG 2025-6** (EU Commission FAQ — MDAI is high-risk
under AI Act Art. 6(1) if it is a device/safety component AND subject to notified-body conformity
assessment); **AI Act Art. 113(c)** (Art. 6(1)/Annex I from 2 Aug 2028, Annex III from 2 Dec 2027);
EU MDR Rule 11 class ladder (TrustedTraceMed); WHO TB screening TPP (90% sensitivity / 70%
specificity minimum, tbksp.who.int); **Sci Rep 2025 PMC12215708** (12 CAD vs 11 radiologists, 774
chest X-rays, South African National TB Prevalence Survey — source of every sensitivity/specificity
pair in the demo; Lunit AUC 0.902, qXR overlapped radiologists); KEMSA + The Star (80 AI X-ray units
to 43 counties, 13 Oct 2025); The Standard (Amref KES 154.4m / $1.2m CAD programme, Global Fund);
PPB MDSW guideline + healthbusiness.co.ke (Dr Ahmed Mohamed, risk-based framework, IEC 62304 /
ISO 14971, post-market surveillance).

**Verification:** code block re-run via `scripts/verify-post-code.py` — output quoted in the post
**matches stdout verbatim** (2% prevalence row: WHO floor 180/2940/20, 5.8%, 56, 16.3;
India-youngest 150/725/50, 17.1%, 67, 4.8). Static checks clean: no `post_url`, no `cover:` key,
`image.path` ends `.webp`, all four `/posts/` cross-links resolve, slug unique. Actions run for
`a6108ef` = **completed success** (no supersession this time). Live permalink
`https://ml.co.ke/posts/ai-primary-care-class-iib-ce/` = **200** with correct title (took ~60s of
CDN propagation); cover WebP = **200**. Word count **2,548 full / 2,330 code-excluded** (siblings
Sep 16 physics 2,383/1,985; Sep 16 MCP 2,422/1,916; Sep 13 2,475/1,718; Sep 17 2,171/1,449) —
above the code-excluded band only because the post carries a single short code block; full-body
count sits inside the sibling range.

**Next session actions:**
1. **Sep 19 should be Lane B** (alternating) — a hands-on AI/ML tutorial with code you run and
   quote verbatim. Last Lane B was Sep 17 (`temporal-validation-fraud-models`).
2. Never publish on a Tuesday: **Sep 22** and **Sep 29** are `tuesday-ai-update` days.
3. `.scheduled/` is EMPTY and that is the healthy state — the Lane A/B mandate is self-contained;
   do NOT stage posts. Only step in if a run reports it found nothing verifiable.
4. Grep `_posts/` for the subject before writing: the AI-in-Africa series (Jul) already covers
   broad healthcare/agriculture/education/fintech surveys — take a narrow, specific angle.
5. Positive/constructive framing only; AI Crime Watch (d75da864fce0 / 8ea5a3a5de4d) stays paused.

### Sep 19 — "The Denominator Is the Metric: Auditing a RAG Retriever Before You Blame the Model"

**Lane:** B (AI/ML tutorial) — last Lane B was Sep 17, last Lane A was Sep 18, so the alternation
held. Slug `rag-recall-at-k-denominator`, commit **`740310b`**, cover
`assets/img/cover-rag-recall-at-k-denominator.webp` (metaphor: three denominator bars of shrinking
length — 12 truly relevant, 8 judged, 5 capped at k — feeding three different "recall@5" values
0.417 / 0.500 / 0.800, beside a ranked top-5 list with four green hits; no sibling cover uses
a fraction panel, denominator bars or a cutoff arithmetic, so it is a new visual identity).

**Why useful (positive/useful mandate):** a teachable measurement technique, not an incident. The
post gives readers four IR metrics in standard-library Python, three ways Recall@k inflates without
anyone lying, and a copy-paste audit function that refuses to report a recall figure without |Rel|,
k, label coverage and a dedup count. No crime, breach, fraud, outage or hack material.

**Differentiation (checked before writing):** no sibling covers RAG *evaluation*. `rag-low-resource-african-languages`
(Aug 2) builds retrieval; `kg-llm-rag` (Jun 1) compares RAG architectures; `evaluating-llms-african-use-cases`
(Aug 7) is model-level benchmarks via lm-eval-harness; `rag-security-attacks` (Jun 1) is attacks.
The measurement layer was a genuine gap.

**Primary anchors (all body-level verified):** RAGAS arXiv 2309.15217 and ARES arXiv 2311.09476
(abstracts — reference-free metrics; lightweight fine-tuned judges + prediction-powered inference
from "a few hundred" annotations across eight KILT/SuperGLUE/AIS tasks, robust to domain shift);
**RAGBench arXiv 2407.11005** ("LLM-based RAG evaluation methods struggle to compete with a
finetuned RoBERTa model on the RAG evaluation task", 100k examples, five industry domains, TRACe);
**BEIR arXiv 2104.08663** (18 datasets, 10 systems, BM25 "a robust baseline", re-ranking best
zero-shot "at high computational costs"); **Buckley/Dimmick/Soboroff/Voorhees, *Information
Retrieval* 10:491–508 (2007)** via the Springer abstract **and** the NIST PDF (pooling: unjudged
assumed nonrelevant; a constant-size pool "represents an increasingly small" sample; judgment sets
"can be biased in that they favor relevant documents that contain topic title words"); **123ofAI
recall@k guide** (Precision@K divides by K, Recall@K divides by |Rel|; partial labels ⇒ overestimate);
**Evidently AI** (P/R at K cannot see ordering; NDCG = DCG/IDCG, 1.0 = ideal); **CIRAL** — HF dataset
card (English queries + Hausa/Somali/Swahili/Yoruba qrels in TREC format) and SIGIR '24 DOI
10.1145/3626772.3657884 pp. 293–302; **Judging the Judges**, IJCNLP 2025 (position consistency via
swapped prompts, primacy/recency-preferring judges — read from the PDF body); **Future AGI** RAG
metrics guide (0.7+ narrow / 0.5+ broad faithfulness, 0.8+ recall at k=20, "Target kappa is 0.6 or
higher"); **Pinecone** rerankers/two-stage retrieval; **The Neural Base** (stage-1 recall@k must be
>95% or reranking cannot compensate). ACM's DL page is JS-gated — CIRAL was verified via the HF
dataset card + citation block instead.

**Verification:** both code blocks re-run via `scripts/verify-post-code.py`; a separate tokenizer
script confirmed each block's stdout equals a quoted output block **verbatim** (block 1 = 32 lines
/ 1122 chars, block 2 = 11 lines / 887 chars). Numbers in the prose and in the cover SVG match
stdout exactly (0.500 vs 0.800 for `q_broad`; mean 0.625 vs 0.700; judged 0.500 vs true 0.417;
R@10 = 1.000 vs R@5 0.667/0.500; reorder: MRR 1.000 → 0.333, nDCG@5 0.811 → 0.481; dupe: 3
positional hits vs 2 distinct). Static checks clean: no `post_url`, no `cover:` key, no `.png`
image path, no `{{` Liquid hazard, slug unique, **6/6 `/posts/` cross-links resolve**. Actions run
for `740310b` = **completed success** (no supersession this time); live permalink
`https://ml.co.ke/posts/rag-recall-at-k-denominator/` = **200 at ~70s** with the correct title and
the code output rendered; cover WebP = **200**; listed on the homepage. Word count **3,647 full /
2,511 code-excluded** (siblings: Sep 18 2,548/2,330; Sep 17 2,171/1,449; Sep 16 2,383/1,985). The
full count is high only because this post carries ~1,140 words of code across two blocks; the
code-excluded count sits ~8% over the sibling top, after four trim passes from an initial 2,914.

**Next session actions:**
1. **Sep 20 = Lane A** (alternating; last Lane A was Sep 18 `ai-primary-care-class-iib-ce`) — one
   verified positive AI story, ≤21 days old, 2+ body-level sources, non-Western coverage preferred.
2. Never publish on a Tuesday: **Sep 22** and **Sep 29** are `tuesday-ai-update` days.
3. `.scheduled/` is EMPTY and that is the healthy state — do NOT stage posts.
4. Grep `_posts/` slugs **and headings** for the subject before writing; RAG *evaluation* is now
   consumed, so a future RAG post must take a different layer (chunking strategy, embedding
   selection, or reranker training).
5. Blog-drafting skill patched this session: code blocks in a post are executed **in isolation** by
   `scripts/verify-post-code.py` (no shared namespace) — keep each block self-contained — and
   `{% raw %}` must sit on its own line *before* the fence, never on the fence line.

---

## Publishing note — 2026-09-20 (Lane A, positive AI story)

**Post:** `_posts/2026-09-20-translatepsy-afrislm-offline-translation.md` — *Nineteen Languages, One
Download: Reading the TranslatePsy-AfriSLM Release Past the Headline*. Cover
`assets/img/cover-translatepsy-afrislm-offline-translation.webp` (metaphor: a handset whose screen is
a grid of 19 language-code chips, a dashed cloud behind it struck through in red and labelled "NO
UPLINK NEEDED", and a size ladder comparing 21-35 MB per-pair Nano with the 641 MB Q4 SLM and its
1.05 GB peak RSS; no sibling cover uses a handset chip-grid, a crossed-out cloud or a size ladder).

**Lane:** A — one verified positive development, ≤21 days old, non-Western focus. Chosen because the
last two posts were Lane B tutorials (Sep 17 `temporal-validation-fraud-models`, Sep 19
`rag-recall-at-k-denominator`); last Lane A was Sep 18.

**Story:** Tether AI Research (QVAC) released the open TranslatePsy-AfriSLM family on 2 Sep 2026 —
19 Sub-Saharan African languages, Apache-2.0 weights on Hugging Face, EMNLP 2026 main-conference
paper (arXiv:2608.18655), plus TranslatePsy-AfriNano (8 languages, 17M-43M params, 21-35 MB/pair)
and TranslatePsy-EuroNano (9 languages, 90 directions). Positive/useful framing: offline on-device
translation for users the cloud never reached.

**Why useful (positive/useful mandate):** no crime, breach, fraud, outage or hack material. The post
gives a verified release inventory + licence split (weights Apache-2.0, synthetic data CC BY-NC 4.0,
raw open-source mix unreleased), the GSMA 2026 connectivity case for offline, a reproducible local
benchmark, and a reusable metric-aware way to read a "beats models 100x larger" claim.

**Differentiation (checked before writing):** no sibling covers machine translation. `swahili-nlp`
(Jun 23) is Swahili tooling, `low-resource-nlp` (Jul 9) is the data problem, `rag-low-resource-african-languages`
(Aug 2) builds retrieval, `fine-tuning-african-language-llms` (Aug 4) fine-tunes, `evaluating-llms-african-use-cases`
(Aug 7) benchmarks LLMs, `edge-ai-mobile-african-markets` (Aug 5) is the device class. Translation
*release + deployment sizing* was an uncovered layer; the intro callout states it.

**Primary anchors (all body-level verified):** arXiv 2608.18655 v2 (abstract, Table 3 SSA-COMET,
Table 25 significance deltas and p-values, Figure 9 prompt template, §5.2 96% filtering at 0.530 vs
0.528 SSA-COMET / 1.76B vs 44.93B tokens, Limitations: no human evaluation / dialect
under-representation / synthetic provenance); tether.io release page (19 language names, 0.8B beats
Qwen3.5-122B-A10B + TranslateGemma-27B + NLLB-3.3B on FLORES-200/BOUQuET/SMOL); Hugging Face model
cards (`TranslatePsy-AfriSLM-0.8B` Apache-2.0 full-parameter SFT of Qwen/Qwen3.5-0.8B, `AfriNano`
96.24% of NLLB-200 accuracy, 56.7x smaller, 3.53x lower peak RAM, Marian/Bergamot, `AfriNano` =
8 languages) plus the HF API listing (25 qvac repos, real file sizes); Crypto Briefing 2 Sep 2026
(21-35 MB per pair); iAfrica 8 Sep 2026; GSMA *State of Mobile Internet Connectivity 2026* via
Capital Ethiopia 20 Sep 2026 (25% SSA using mobile internet, 66%/820M usage gap, 9%/110M coverage
gap, handset 76% of poorest-quintile income, sub-$100 shipments -36%) and Nairametrics 17 Sep 2026
(3.1bn global usage gap, Nigeria ~140M); benchmark provenance FLORES-200 arXiv:2207.04672, BOUQuET
arXiv:2502.04314, SMOL arXiv:2502.12301.

**Original verification this session (not copied from the release):** downloaded the Q4_K_M GGUF
(672,329,792 bytes) from `qvac/TranslatePsy-AfriSLM-0.8B-Q4-GGUF`, fetched `llama.cpp` build `b11062`,
and ran five directions on CPU only (4 threads, no GPU, greedy). Verbatim excerpt — en→sw:
`Mvua zimeanza mapema mwaka huu, na wakulima wanahitaji kujua ni mbegu gani wanapaswa kupanda.`
(`[ Prompt: 100.1 t/s | Generation: 28.7 t/s ]`; repeat runs 91-103 / 25.9-28.8). Peak RSS 1.05 GB
(`/usr/bin/time -v`). Honest edge cases recorded in the post: `haina haja` agreement slip in the
en→sw sentence with `Juni 2027` preserved, and the sw→ha zero-shot greeting staying Swahili
(`Karibu` rather than `Barka da zuwa`), consistent with the paper's OOD caveats.

**Verification:** code block re-run via `scripts/verify-post-code.py` — stdout equals the quoted
output byte-for-byte; the published bash command was re-executed with `-st` and exits cleanly
(without `-st` llama-cli hangs in conversation mode — fixed before publishing). Static checks clean:
no `post_url`, no `cover:` key, no `.png` image path, no Liquid `{{`, slug unique (self-match
confirmed), **6/6 `/posts/` cross-links resolve**, cover WebP = 29.8 KB VP8 1200x630. Word count
**2,810 full / 2,464 code-excluded** (siblings: Sep 19 3,647/2,511; Sep 18 2,548/2,330; Sep 17
2,171/1,449) — inside the live band after one trim pass from 2,878/2,532.

**Next session actions:**
1. **Sep 21 = Lane B** (alternate): one hands-on AI/ML tutorial, code executed and stdout quoted
   verbatim, one code block per concept kept self-contained.
2. Never publish on a Tuesday: **Sep 22** and **Sep 29** are `tuesday-ai-update` days; the cron
   must report and stop.
3. `.scheduled/` is EMPTY and that is the healthy state — do NOT stage posts.
4. Consumed and closed: Tether TranslatePsy-AfriSLM release, offline/on-device translation sizing,
   GSMA SOMIC 2026 connectivity figures. A future African-NLP post must take another layer
   (speech/ASR, dialect coverage, or a human-evaluation harness for MT).
5. New reusable asset: `assets/blog/cover-translatepsy-afrislm-offline-translation.svg` shows the
   handset-chip-grid + crossed-cloud + size-ladder pattern (chips generated programmatically) —
   reuse the generator approach for future "what fits on a device" posts, not the metaphor.

---

## Publishing note — 2026-09-20 (EXTRA post, user-requested: repetition-collapse tutorial)

The user supplied a forensic log from their own coding-agent session (Gemini-family CLI,
non-reasoning "Medium" configuration): at 21:11:36 UTC on 2026-09-19 the model emitted the
token `" shame"` **2,537 consecutive times / 15,222 bytes**, zero tool calls, `thinking: null`,
ending only at the output-token cap; the user then respawned and switched to a reasoning
configuration, which diagnosed an Ahem-font `RenderFlex` overflow and completed the task. They
asked for the science behind the failure plus a blog post, with a **foolproof reproduction that
actually works**. Published as an EXTRA post on top of the cron's own Lane A post
(`2026-09-20-translatepsy-afrislm-offline-translation`) — precedent: two posts on one date
(Sep 9, Sep 16).

| Date | Slug | Theme | Status |
|------|------|-------|--------|
| Sep 20 (Sun) | `inconsistent-decoding-repetition-collapse` | AI Engineering / ML (Lane B-style tutorial) | ✅ published |

**Title:** "Inconsistent by Construction: Reproducing and Catching a Repetition Collapse".
Commit **`1799a49`**. Cover `assets/img/cover-inconsistent-decoding-repetition-collapse.webp`
(SVG in `assets/blog/`; metaphor: **stuck record** — a needle locked in one groove, beside the
6-token lane `' k' 'azi' ' ya' ' k' 'uf' 'anya' × 41`, a blocked `{"tool"...}` chip, and a
sampler-belief panel with p(top-1) 0.291→0.994 and H 3.13→0.05 bits — no sibling cover uses a
record/groove, a token-chip lane or a probability/entropy meter pair).

**All numbers are locally reproduced, CPU-only (4 threads, no GPU), on pinned artifacts:**

| Run (greedy, temp 0, top-k 1) | Tokens | Distinct ids | Longest periodic run | EOS | p(top-1) | H(top-20) |
|---|---|---|---|---|---|---|
| `qvac/TranslatePsy-AfriSLM-0.8B-Q4-GGUF` translation prompt, cap 256 | 256 | 0.035 | 246 = 6 × 41 | no | 0.291 → 0.994 | 3.13 → 0.05 bits |
| same model, `shame` prompt, cap 256 | 256 | 0.023 | 247 = 2 × 123 | no | 0.192 → 0.968 | 3.18 → 0.22 bits |
| repeat-penalty 1.10 / 1.30 | 93 / 37 | 0.796 / 1.000 | none | yes | 0.291 → 0.119 / 0.166 | 3.13 → 3.79 / 3.16 |
| DRY 0.8 / base 1.75 / len 2 | 54 | 0.537 | 5 | yes | 0.291 → 0.244 | 3.13 → 3.18 |
| `bartowski/Llama-3.2-1B-Instruct-GGUF` JSON tool-call task, cap 384 | 379 | 0.066 | 13 tool calls, **1 unique** (335/367 dup 12-grams) | after array closed | — | — |
| same, repeat-penalty 1.30 | 70 | 0.729 | 3 objects, 3 unique, 1 unparseable (`/lib/.../LandingPage.dart`) | yes | — | — |
| same, DRY 0.8 (then 2.0 / len 1) | 379 (then 384 cap) | 0.066 (then 0.151) | 1 unique (then 13 unique, 99/372 dup 12-grams) | same as greedy (then cap) | — | — |

Greedy runs are **deterministic**: byte-identical sha256 on rerun (`fe022903217efd0b` for the
translation collapse, `df95d9fcc088bde4` for the `shame` trace at cap 48). Artifact shas:
afrislm `4af8ee1d…e560afc` (672,329,792 bytes), Llama-3.2-1B `6f85a640…5611df83` (807,694,464 bytes).
The published guard `LoopWatch` (periodicity, exact match) fires at token **20 of 2,537**
(0.8%, 2,517 recoverable), at token 30 of the 246-token local collapse, and produced **0 false
alarms over 26,478 word-tokens** of blog prose at `min_reps=5 / min_tokens=20` (3, 2, 2 alarms at
3/12, 4/16, 4/24 — all on genuinely periodic quoted program output).

**Science anchored body-level (not snippets):** Welleck et al., *Consistency of a Recurrent
Language Model With Respect to Incomplete Decoding* (EMNLP 2020, arXiv:2002.02492 — definition of
inconsistency + Theorem 3.4, read from the PDF; note the term is **not** "sink state", and the
word "sink" does not appear in that PDF at all); Holtzman et al. ICLR 2020 (arXiv:1904.09751);
Olsson et al. (arXiv:2209.11895); Su et al. NeurIPS 2022 (arXiv:2202.06417); **Gu et al. ICLR 2025
(arXiv:2410.10781)** — attention sinks are first-token key biases caused by softmax
normalisation, which **corrects** the popular "the repeated tokens become an attention sink"
explanation the incident report offered; Keskar et al. CTRL §4 (arXiv:1909.05858 — the penalty
formula and "θ ≈ 1.2 … θ = 1 is equivalent to" no penalty, read from the PDF); Weidmann et al.,
DRY (arXiv:2608.22761, 24 Aug 2026 — 47% suffix-extension reduction, placebo control, adopted by
llama.cpp/ExLlamaV2/text-generation-webui); Li et al. ICLR 2024 (arXiv:2402.12875 — CoT as serial
computation, the reason a reasoning respawn behaves differently).

**Verification (all green):** both published code blocks re-run from the file via
`scripts/verify-post-code.py` and their stdout matches the quoted output byte-for-byte; the bash
download/serve recipes and both `curl` recipes were executed verbatim; static checks clean (no
`post_url`, no `cover:` key, no `.png` path, 4/4 `/posts/` cross-links resolve, slug unique);
Actions run for `1799a49` = **completed success**; live permalink
`https://ml.co.ke/posts/inconsistent-decoding-repetition-collapse/` = **200** with the correct
title, the 2,537 figure and the code output rendering; cover WebP = **200** (40,630 bytes).
Word count **3,654 full / 2,822 code-excluded / 2,206 prose-only** (siblings: Sep 19 3,647/2,511,
Sep 20 Lane A 2,810/2,464, Sep 18 2,548/2,330) — full count is in band; the code-excluded figure
runs ~12% over the densest sibling because the post carries **six tables** (626 table tokens vs
394 for the Sep 19 RAG post). Trimmed from 4,395/3,547 in three passes without dropping a fact.

**New reusable asset:** `~/.hermes/skills/creative/blog-drafting/references/decoding-loop-incident-bank.md`
— papers, exact commands, artifact hashes, sampler settings and the measured loop/legality numbers,
so a future decoding/agent-failure post does not re-derive them.

**Next session actions:**
1. **Sep 21 = Lane B** (hands-on AI/ML tutorial) for the daily cron — the alternation is unchanged
   by today's extra post; the cron's last Lane A was Sep 20 (`translatepsy-afrislm-offline-translation`).
2. Never publish on a Tuesday: **Sep 22** and **Sep 29** are `tuesday-ai-update` days.
3. `.scheduled/` stays EMPTY (healthy) — the Lane A/B mandate is self-contained; do not stage.
4. Consumed and closed: greedy/beam inconsistency, induction-head copying, representation
   anisotropy, attention-sink corrections, CTRL repeat penalty, DRY, and the locally reproduced
   collapses on both models. A future post in this area must take a new layer (e.g. constrained
   decoding/grammar-based tool-call generation, KV-cache compression effects, or speculative
   decoding's interaction with loops).
5. AI Crime Watch (`d75da864fce0` / `8ea5a3a5de4d`) stays paused.

---

## Publishing note — Sep 21, 2026 (Lane B tutorial)

**Published:** `_posts/2026-09-21-constrained-decoding-token-mask.md` — "The Mask Is the Contract: What
Grammar-Constrained Decoding Actually Guarantees" (categories AI Engineering / Machine Learning, 8 tags).
Commit **`ba510fc`**; Actions run for that SHA = **completed success**; live permalink
`https://ml.co.ke/posts/constrained-decoding-token-mask/` = **200** on the second retry (~60 s after push)
with the title, the quoted program output and the cover rendering; cover WebP
`assets/img/cover-constrained-decoding-token-mask.webp` = **200** (37,282 bytes, 1200x630 VP8), SVG source
at `assets/blog/cover-constrained-decoding-token-mask.svg` (mask-plate / stencil metaphor: die-cut windows
over a token stream, -inf marks on the blocked chips, state graph, output panel).

**Lane:** B (hands-on AI/ML tutorial). The calendar's own next-session list assigned Sep 21 = Lane B; the
last Lane A was Sep 20 (`translatepsy-afrislm-offline-translation`), so the alternation is preserved. This
is also the "new layer" the Sep 20 note asked for: the post is about the *mask* (grammar-constrained
decoding), not about repetition collapse, and it is differentiated in the intro from
`agent-tool-calling` (what to declare) and `inconsistent-decoding-repetition-collapse` (what
unconstrained decoding drifts into).

**Bodies of evidence, all read at body level:** JSONSchemaBench arXiv:2501.10868v3 (declared vs empirical
coverage definitions; LM-only empirical coverage 0.90 GlaiveAI → 0.38 GitHub Medium → 0.13 GitHub Hard →
0.21 JSONSchemaStore; Guidance GitHub Hard 0.60/0.41, XGrammar 0.69/0.28; failure taxonomy Outlines
42/16/8, Llamacpp 37/18/7, XGrammar 3/5/38, Guidance 25/7/1; Table 2 TPOT medians with the LlamaCpp
backend — LM only 15.40–16.68 ms, Guidance 6.37–9.47 ms, Llamacpp 27.22–29.98 ms, Outlines 30.33–46.57 ms;
GCT Outlines 3.48–8.05 s; Table 3 HF backend Guidance 35.88–44.21 ms vs XGrammar 65.20–66.78 ms);
llama.cpp `grammars/README.md` (GBNF syntax, token matching `<[token-id]>` / `!<token>`, the `x{0,N}` vs
`x? x? ...` slowness warning, the `item-age` range alternation for minimum 0 / maximum 150, and the
schema-is-NOT-injected-into-the-prompt note); `grammars/json.gbnf`; llama.cpp issue **#19051** (opened
2026-01-23, closed 2026-03-09 as *stale*, labels bug-unconfirmed — fail-open on grammar parse failure, 200
OK with unconstrained text); XGrammar arXiv:2411.15100 (MLSys 2025, context-independent prechecking,
persistent stack, up to 100x); llguidance README (~50 µs CPU/token at 128k vocab, integrations: vLLM
0.8.2, SGLang 0.4.4, llama.cpp b4613, Chromium, OpenAI JSON Schema, v1.0.0 Jun 2025); trie automata
arXiv:2608.12574 (0.65 µs vs 5.8 µs per step, 219 vs 7.5 req/s at batch 256, sub-100 ms compile to
K=10,000); zeroentropy constrained-decoding explainer for the -inf masking description.

**Code actually executed (three self-contained stdlib blocks, each run in isolation):** a token mask for
`{"name": str<=12, "age": int 0..150}` against an interpolated token trigram — masked lane **1000/1000
parseable and closed**, 520/1000 with a corpus name, mask overruled the model's top token on **9,202/25,450
steps (36%)**, cache **64 distinct states / 99.75% hits**; the range enumeration (151/1110 = 13.6%,
51/1000 fixed-width, `151` unreachable, `15`→`{0}`, `150`→none); and the unsatisfiable-mask walk (strict
`151` → Stalled, substitute → `150`, `200` → dead end both ways). `verify-post-code.py` = all blocks ran;
a pairing script confirmed each block's stdout equals the quoted block **byte-for-byte**. The two `bash`
blocks are quoted from the project's GBNF guide and marked as documented usage — no llama.cpp binary or
GGUF exists on this host, so they were not executed and no output is attributed to them.

**Word count:** 4,672 full / **2,714 code-excluded**. Siblings measured with the same script: Sep 17
2,171/1,449, Sep 18 2,548/2,330, Sep 19 3,647/2,511, Sep 20 Lane A 2,810/2,464, Sep 20 decoding 3,636/2,793.
Code-excluded is inside that range; the full count runs above the siblings because this post carries three
fenced program listings plus their outputs (~1,960 tokens), which is the tutorial's substance. Five trim
passes took it from 4,935/2,957 without dropping a fact.

**New reusable asset:** `~/.hermes/skills/creative/blog-drafting/references/constrained-decoding-bank.md`
— the verified coverage/efficiency/failure figures, the GBNF snippets, the fail-open issue, engine
integration facts and the demo recipe, so a future structured-output post does not re-derive them.

**Next session actions:**
1. **Sep 22 is a Tuesday** — `tuesday-ai-update` owns the day; skip the daily lane, do not stage a post.
2. **Sep 23 = Lane A** (positive AI story, non-Western preferred). Last Lane A was Sep 20, so the
   alternation resumes there; grep `_posts/` slugs and headings before writing.
3. `.scheduled/` stays EMPTY (healthy) — the lane mandate is self-contained; nothing to stage.
4. Consumed by this post: constrained decoding / token masks / GBNF / JSON-schema-to-grammar coverage and
   efficiency, the fail-open class, range-compilation cost. Adjacent layers still open for a future Lane B:
   KV-cache compression effects, speculative decoding's interaction with loops, jump-forward decoding,
   tool-call grammar generation from framework signatures.
5. AI Crime Watch (`d75da864fce0` / `8ea5a3a5de4d`) stays paused.

---

## Publishing note — Tuesday AI Update, Sep 22 2026

**Published:** `_posts/2026-09-22-tuesday-ai-update.md` (slug `tuesday-ai-update`, live at
`/posts/tuesday-ai-update/`, HTTP 200 verified). Actions run for `4b7a0e7` = **success**.
Cover: `/assets/img/cover-global-ai-roundup-july-2026.webp` (generic roundup cover, WebP confirmed).
**Word count:** 918 full / 868 code-excluded (no code blocks). Siblings: Sep 15 894, Sep 8 893 — ~2% over
band top on the citation-density precedent (17 external links, 6 regions).

**Title:** "Tuesday AI Update: Sep 22, 2026 — Claude Now Leads 26% of Anthropic's Own R&D".
**Week covered:** Sep 15–21, 2026. Anchors used (all body-verified via `extract-web-text.py` or two+
independent snippets): Anthropic R&D Automation Index (Sep 17, 26% / 30k agents / 1-in-47,000 blocked);
Z.ai GLM-5.3 Infra Agent on 100,000+ Chinese accelerators (Sep 17, dense-feedback method, ox-alpha
confirmed); Alibaba DAMO RADAR open-sourced Apache 2.0 (Sep 18, 146 findings, AUC 0.913, *Science* paper);
OpenAI Sponsored Agents (Sep 16); Grok 4.7 (Sep 21); AI Energy Management Alliance (Sep 16, Google 1GW
reducible demand — verified); EU transparency Code of Practice signatories; US clears 70,000 chips for
G42/HUMAIN + Humain IPO prep/$2.5bn fund; Russia's first AI law (Sep 1); Africa (Egypt–Intel 1M/yr,
22 On Sloane KUMii + R1bn, Askya, Janguru $25m, Synapse $13m, Aeon $1m, DFC $155m WIOCC, Ethiopia
hydropower, Cape Town Equinix protests/2.2GW); IDB LatAm figures (Sep 21, 5.1% GDP / −20.9% wages,
verified against 4 outlets).

**Not used / deliberately skipped:** South America had no other week-fresh item; LatAm-GPT and Brazil's
supercomputer plan are older (Aug). Reddit and JS-gated primaries (globenews wire, investing.com) were
snippet-level only — figures cross-confirmed across CNA/WHBL/IndexBox before use.

**Next session actions:**
1. **Sep 23 = Lane A** (positive AI story, non-Western preferred) — Sep 22 was Tuesday-owned, so the
   daily-lane alternation resumes at Lane A. Grep `_posts/` slugs and headings before writing.
2. `tuesday-ai-update` resumes **Sep 29**; do not stage a Tuesday file.
3. `.scheduled/` stays EMPTY (healthy) — the self-contained lane needs nothing staged.
4. External-link note: `datacenterdynamics.com`, `technology.org`, `investing.com`, `japantimes.co.jp`
   return 403/405 to curl (bot walls) — cite them, but body-verify figures via a curl-friendly mirror.

---

## Publishing note — Daily lane (Lane A), Wed Sep 23 2026

**Published:** `_posts/2026-09-23-goalkeepers-2026-ai-equity-pledge.md` (slug `goalkeepers-2026-ai-equity-pledge`,
live at `/posts/goalkeepers-2026-ai-equity-pledge/`). Cover: `/assets/img/cover-goalkeepers-2026-ai-equity-pledge.webp`
(new metaphor: 40/40/10/10 allocation bar with a magnifier over the 10% data slice + four outcome chips; no sibling
reuse). **Word count:** 2,541 full / 2,402 code-excluded — inside the live sibling band (Sep 16 2,383/1,985,
Sep 18 2,548/2,330, Sep 20 2,810/2,464, Sep 14 2,583/1,759).

**Lane:** A (positive AI story). Selected because the last two daily posts were Lane B tutorials (Sep 21
constrained-decoding, Sep 20 inconsistent-decoding) and Lane A is the alternating choice. Not a Tuesday.

**Story:** Gates Foundation commits at least US$1 billion over two years to widen AI access, announced
**September 14, 2026** with the 10th annual Goalkeepers Report *Make This Matter: AI, Equity, and the Choice We
Can't Delay*. Split ~40% education / 40% health / 10% agriculture / 10% digital foundation.

**Sources (body-level verified):** gatesfoundation.org press release (primary, dated Sep 14); the
2026 Goalkeepers Report **PDF** (primary — fetched with curl + `pdftotext -layout`, all figures grepped:
p.22 language gap <6% English vs >60% Yoruba, >90% English training data, 1B/7B "illustrative" endnote, p.17
one doctor per ~2,000 people in SSA vs <200 high-income / >2M extra doctors, p.28 the four tools); Benton
Institute (40/40/10/10 split + endnote caveats); Ghana Business News/GNA (split, second source); CIO Africa
(Sep 15); Innovation Village Vol 23. Independent evidence for the Kenya number: University of Birmingham news
(26 Jun 2026) + *Nature Medicine* cluster-randomised trial (9,600+ patients, 16 clinics, no significant change
in 14-day treatment failure, 2.2% vs 2.0%) and *Nature Health* safety paper (10 Mar 2026: 3.4% hallucinations,
7.8% actively harmful recommendations, 62% documentation unmodified).

**Code:** one stdlib power-calculation block (`statistics.NormalDist`), extracted from the file and run with
`verify-post-code.py`; quoted stdout diffed programmatically byte-for-byte → MATCH. Key numbers: at a 2.0%
control event rate, detecting a 30/20/10/5% relative drop needs 14,566 / 34,676 / 146,287 / 600,267 patients
(two-arm, before cluster design effect). Post states these are the author's own two-proportion calculation.

**Verification:** no `post_url` tags, no `cover:` key, no `.png` image paths; all four `/posts/` cross-links
resolve (ai-primary-care-class-iib-ce, translatepsy-afrislm-offline-translation, rag-recall-at-k-denominator,
fine-tuning-african-language-llms). Cover SVG has no bare `&` (only the valid `&lt;` entity). WebP confirmed
1200×630 VP8.

**Deliberately avoided:** Tether TranslatePsy-AfriSLM (consumed Sep 20), African Next Voices / tokenizer-tax
(themes already covered Jun 23 `swahili-nlp` and Aug 4 `fine-tuning-african-language-llms`), CommonLingua
(April 2026 — outside the 21-day window), Nairobi AI Forum (Feb 2026 — too old), and Penda Health's regulatory
class IIb angle (consumed Sep 18). Differentiation stated in the intro: this post reads the **evidence level**
of the four headline numbers, not the funding announcement itself.

**Next session actions:**
1. **Sep 24 = Lane B** (tutorial) — the daily-lane alternation resumes at Lane B after today's Lane A. Grep
   `_posts/` slugs and headings before writing; open Lane B space noted by earlier notes: KV-cache compression,
   speculative decoding, jump-forward decoding, tool-call grammar generation.
2. `tuesday-ai-update` resumes **Sep 29**; do not stage a Tuesday file.
3. `.scheduled/` stays EMPTY (healthy) — the self-contained lane needs nothing staged.
4. Bot-wall note for future sessions: `undp.org` press releases return 403 to `extract-web-text.py`, and
   `devex.com` returns 403; `gatesfoundation.org` press releases work fine; primary PDFs (Goalkeepers report)
   fetch cleanly with `curl -sL` + `pdftotext -layout`.

---

## Publishing note — Daily lane (Lane B tutorial), Thu Sep 24 2026

**Published:** `_posts/2026-09-24-embedding-compression-audit.md` (slug `embedding-compression-audit`,
live at `/posts/embedding-compression-audit/`). Cover: `/assets/img/cover-embedding-compression-audit.webp`
(new metaphor: ONE 384-dim vector rendered three times at falling precision — float32 cell grid, int8
coarse blocks, a 1-bit packed row — beside a measured recall panel; no sibling reuse). **Word count:**
4,035 full / 2,780 code-excluded, inside the live sibling band (Sep 23 2,541/2,402, Sep 21 4,672/2,714,
Sep 19 3,647/2,511) at 2.4% over the band top on the Sep 4/Sep 12 density precedent.

**Lane:** B (tutorial). Sep 23 was Lane A (Goalkeepers), so the alternation resumed here. Not a Tuesday.
Chosen from the open Lane B space the previous note listed (KV-cache compression, speculative decoding,
jump-forward decoding, tool-call grammar generation) — deliberately NOT another decoding post, since
Sep 20/21 covered repetition collapse and grammar-constrained decoding.

**Technique:** quantizing embeddings (int8 scalar, 1-bit sign, dimension truncation) and measuring what
each costs — recall@10 against exact float32 ground truth, plus the shortlist oversampling factor needed
to recover it. Five runnable blocks: memory arithmetic (stdlib), the recall measurement (numpy),
bytes-moved-per-query (stdlib), a speed benchmark (numpy), and a reusable `audit(embeddings)` function.

**Measured anchors (all from local runs on this host; reproducible, seeded):** 384 dims = 1536 B float32 /
388 B int8+scale / 52 B 1-bit+norm (29.5x once the norm is stored, vs the 32x codebook figure); a 16 GB
node holds 10.4M / 41.2M / 307.7M vectors respectively. Single-stage recall@10 on a 10k clustered corpus:
float32 1.000, int8 0.965, 1-bit 0.516, first-96-dims 0.758, first-192-dims 0.826, ground-truth
stability 0.988. Shortlist recall by oversampling: 10k docs 1x 0.516 / 2x 0.872 / 5x 1.000; 100k docs
1x 0.119 / 2x 0.207 / 10x 0.667 / 25x 0.995 / 50x 1.000. I/O at 100M vectors: 153.6 GB scanned per
query for float32 vs 5.2 GB for the bits (0.260 s at 20 GB/s); 25x shortlist reads 375 KB of float32
rows or 95 KB of int8.

**⚠️ Reusable finding — the speed claim inverts in numpy.** Packed Hamming search in numpy was 5x-20x
SLOWER than the plain BLAS float32 matmul across six comparisons (`np.bitwise_count` path) and 37x-78x
slower with `np.unpackbits`. The published "2 CPU cycles" / "7x faster than angular" figures come from
engines with hardware popcount in C++/SIMD, not from byte-wise numpy. `np.bitwise_count` (NumPy 2.0+)
is 4x-8x faster than `unpackbits` with byte-identical distances. Bank this for any future "is X faster"
claim: measure the implementation, not the format.

**Sources (body-level verified):** huggingface.co/blog/embedding-quantization (threshold at 0, 32x, "2 CPU
cycles", Yamada et al. rescore, ~92.5% without / ~96% with rescoring, MRL 93.1% @12x / 95.8% @3x);
qdrant.tech quantisation guide (SQ 4x, BQ up to 32x "centered vector distributions", PQ 64x, TurboQuant
bit depths, `rescore: true` + `oversampling: 2.0` in the documented request example); Vespa
"Embedding Tradeoffs, Quantified" (~1B hamming/s, ~7x, 32x storage, rescore modes); Vespa
"Matryoshka and Binary vectors" (post-rescore retention 95-96%); arXiv 2608.19388 (VecDB @ VLDB 2026,
+8% PQ / +18% SQ from non-uniform bit allocation); numpy.org bitwise_count 2.0 manual page. The sbert.net
quantization page is cited as the library recipe but was unreachable from this host (network flake) — no
figure is attributed to it.

**Verification:** no `post_url` tags, no `cover:` key, no `.png` image paths; all 7 `/posts/` cross-links
resolve (rag-recall-at-k-denominator, vllm-llm-serving, model-serving-101, agent-memory-systems,
self-hosting-open-weight-llms, edge-ai-mobile-african-markets, mlops-constrained-environments); slug
unique; `verify-post-code.py` -> "OK: all blocks ran"; a claim-checker re-ran every block and asserted
each number quoted in the prose appears in fresh stdout (all 5 passed); cover SVG parses as XML with no
bare `&`, WebP confirmed 1200x630 VP8 (35 KB).

**Next session actions:**
1. **Sep 25 = Lane A** (positive AI story, non-Western preferred) — alternation resumes after today's
   Lane B. Grep `_posts/` slugs and headings before writing.
2. `tuesday-ai-update` resumes **Sep 29**; do not stage a Tuesday file.
3. `.scheduled/` stays EMPTY (healthy) — the self-contained lane needs nothing staged.
4. Open Lane B space still unclaimed: KV-cache compression, speculative decoding, learned sparse
   retrieval (SPLADE), cross-encoder reranker latency budgets, agent tool-call grammar generation.
5. Reusable measurement recipes now banked in this note: seeded clustered-corpus recall harness, the
   ground-truth stability gate (nudge queries 1% before trusting any recall number), the oversampling
   sweep, and the numpy popcount-vs-BLAS benchmark.

## Publishing note — Daily lane (Lane A, positive AI story), Fri Sep 25 2026

**Published:** `_posts/2026-09-25-mimo-v26-open-release-builders.md` (slug `mimo-v26-open-release-builders`,
live at `/posts/mimo-v26-open-release-builders/`, commit `676cab4`). Cover:
`/assets/img/cover-mimo-v26-open-release-builders.webp` (new metaphor: ONE family drawn as three nested
checkpoint boxes — 1.02T / 309B / 9.4B — beside a GRPO ring whose arcs are sized by the published cost
split, rollout 43.8% / training 43.5% / grader 12.7%, with a green "MIT weights" badge; no sibling reuse).
**Word count:** 2,705 full / 2,580 code-excluded — inside the live sibling band on the full count
(Sep 23 2,541/2,402, Sep 20 2,810/2,464, Sep 18 2,548/2,330) and ~5% over the code-excluded top on the
Sep 4/Sep 12/Sep 14 density precedent.

**Lane:** A (positive AI story, non-Western). Sep 24 was Lane B (embedding-compression audit), so the
alternation resumed here. Not a Tuesday. `.scheduled/` was empty (healthy).

**Story:** Xiaomi MiMo released the MiMo-V2.6 series on 22 Sep 2026 under MIT — MiMo-V2.6-Pro-RL
(1.02T total / 42B activated), MiMo-V2.6-Flash-RL (309B / 15B), and MiMo-V2.6-Distill-Qwen-9B (9.41B SFT
of Qwen3.5-9B) — plus ~7k verifier-backed RL environments, an end-to-end RL framework and a composable
mini-harness. Angle chosen to avoid sibling overlap: not the scale race ([kimi-k3-china-open-source]) and
not on-device translation ([translatepsy-afrislm-offline-translation]), but the SIZE LADDER + the
PUBLISHED LOOP (environments, verifiers, RL cost, GRPO baselines).

**Verified anchors (primary):** HF API + HEAD probes — all three repos `license=mit`, safetensors totals
1,024.22B / 310.76B / 9.41B, downloads 42,062 / 20,473 / 6,652, Q4_K_M blob 5,841,049,120 bytes (5.84 GB).
Technical report PDF (`MiMo_V2_6_technical_report.pdf`, pdftotext): batch 1,568 prompts x G=16 = ~25K
sequences/step at 2.7-3.7B tokens/step (~110K-150K tokens/sequence); RL cost $2.6M Pro / $0.9M Flash;
Pro cost split rollout 43.8% / training 43.5% / grader 12.7%; DeepSWE v1.1 avg@3 58.4->72.6 (Pro) and
48.7->65.7 (Flash); MoE router frozen during RL; Table 4 SFT mixture 77.4B total / 27.2B loss-bearing
(Code 23.2 / Cyber 11.0 / General 22.0 / Visual 21.2); Table 5 released envs ~3k code (executable tests),
~1k cyber (rule checks), ~1k general (rubric judging), ~2k visual (visual grading) + ~1k music tasks;
Table 6 all 11 evals improve from the SFT checkpoint under GRPO (SWE-bench Verified 61.1->66.2, Terminal
Bench 2.1 37.1->52.8, MiMo Cyber mini 31.3->47.0, OfficeQA Pro 19.5->24.8, Toolathlon 35.2->38.0,
Visual Coding mini 64.0->72.4); multi-harness RL improved all 21 dataset-harness pairs, 1.8-9.3 pp on
MiMo Code Bench mini across seven harnesses. Secondary: SiliconANGLE (Artificial Analysis index 46.32,
AutomationBench 53.1 vs Opus 5 50.3, Terminal Bench 2.1 89.9 vs 89.1, ProgramBench 26.5 vs 37.0, GDPval
1673 vs 1708, pricing $0.14/$0.28 Flash, $0.435/$0.87 Pro, UltraSpeed $4.35/$8.70, OpenRouter 1.05M
context); TestingCatalog (21 Sep X tease, RL run summary, prices cross-check).

**⚠️ Reusable caution — the `†` count matters.** Five of the eleven Table 6 rows were initially described
as "internal benches"; only FOUR carry the dagger (MiMo Code / Cyber / General / Visual mini). Count the
footnote markers in the source table before writing the caveat sentence, not from memory.

**⚠️ Reusable caution — HF resolve-CDN can be throttled while the API is fast.** A range request to the
GGUF resolve URL measured ~3.2 KB/s from this host, and the 5.84 GB checkpoint could not be pulled in the
publishing window, so this post publishes NO local inference/throughput number and says so in a
`.prompt-warning` callout. Sizes were still verified via the API blob index plus a HEAD request
(200, content-length=5841049120). Bank the pattern: when a download is not feasible, verify metadata and
publish the limitation explicitly rather than quoting a throughput figure you did not measure.

**Verification:** no `post_url` tags, no `cover:` key, no `.png` image paths; all 6 `/posts/` cross-links
resolve (kimi-k3-china-open-source, translatepsy-afrislm-offline-translation, self-hosting-open-weight-llms,
vllm-llm-serving, mlops-constrained-environments, rag-recall-at-k-denominator); slug unique; cover SVG has
no bare `&`, WebP confirmed 1200x630 VP8 (29 KB) and serves 200 on the live site; `verify-post-code.py` ->
"OK: all blocks ran" (the stdlib HF probe; its stdout is quoted verbatim in the post). Actions API: run for
`676cab4` = completed success; permalink HTTP 200 on first attempt; homepage lists the slug.

**Next session actions:**
1. **Sep 26 = Lane B** (tutorial). Open space: KV-cache compression, speculative decoding, learned sparse
   retrieval (SPLADE), cross-encoder reranker latency budgets, agent tool-call grammar generation, or an
   eval-harness post that reuses the MiMo released-environments idea as a case study.
2. `tuesday-ai-update` resumes **Sep 29**; do not stage a Tuesday file.
3. `.scheduled/` stays EMPTY — the self-contained lane needs nothing staged.
4. New reusable anchor bank for this lane: MiMo-V2.6 release facts (above) + the "publish the loop"
   pattern (environments + verifiers + cost breakdown + tiny starter checkpoint) for future open-release
   posts; pair it with the HF-API licence/size probe block, which is stdlib-only and re-runnable.

---

## Publishing note — 2026-09-27 (Sun)

**Post:** `_posts/2026-09-27-kv-cache-quantization-long-context.md` — slug `kv-cache-quantization-long-context`,
permalink https://ml.co.ke/posts/kv-cache-quantization-long-context/ , commit `3f258ef`.

**Lane:** B (tutorial / ML-engineering measurement). Sep 25 was Lane A, so B was next by alternation.
Not a Tuesday. `.scheduled/` was EMPTY (healthy).

**Technique:** sizing a KV cache from model geometry, then measuring its two independent failure modes —
storage-axis quantization (K per-channel vs per-token, V per-token) and accumulator precision over a long
contraction dimension — with three runnable blocks (one stdlib, two numpy).

**Verified anchors (body-level):**
- vLLM "The State of FP8 KV-Cache and Attention Quantization" (Apr 22 2026): 128k NIAH 91% BF16 -> **13% FP8**,
  recovered to **89%** by two-level accumulation (flash-attention#104); root cause = imprecise FP32 accumulation
  in Hopper FP8 Tensor Cores once the contraction dimension passes ~100K (also hit in DeepSeek-V3 training,
  Fig 7(b)); reasoning cost 1-2 pts avg (Qwen3-30B-A3B-Thinking-2507, lowest recovery 97%), 0.7 pts on
  Qwen3.5-27B (99% AIME25); per-token KV cost 54% of BF16 best case; sliding-window FP8 ITL slope 96% of BF16,
  break-even >700k tokens; flags `--kv-cache-dtype fp8` and `--kv-cache-dtype-skip-layers sliding_window`;
  head_dim>128 prefill still behind BF16; MRCR tracks baseline to 128k up to 1M prompts.
- vLLM TurboQuant study (May 11 2026): FP8 is the recommended default (2x capacity, negligible loss; 2.6x burst
  throughput on 4xH100 for Llama-3.3-70B); k8v4 only 2.4x and not worth the throughput loss; 4bit-nc practical;
  k3v4-nc/3bit-nc "meaningful accuracy drops" on reasoning and very long context.
- SOTAAZ (Sep 15 2026, A100 80GB, Qwen3-8B Q4_K_M 4.68 GiB, mainline 69320fe): q8_0 matches f16 perplexity and
  cuts the 32K cache by **2.1 GiB**; prefill -3%/-4%, generation -6%; decode at 64K depth = **55% of f16**
  (q4_0 50%); `q5_1` and `K q8_0/V q4_0` silently ran prefill on CPU at **43 / 62.7 tok/s**.
- llama.cpp discussion #20969 (corrected figures): 128K ctx, Nemotron-3-Nano-30B-A3B — KV buffer 768 -> 408 MiB
  (q8_0, -47%) -> 216 MiB (q4_0, -72%); prompt throughput unaffected; generation at ~110K 38.0 -> 25.0 -> 24.0 tok/s.
- KIVI (ICML 2024, arXiv 2402.02750): K per-channel, V per-token, 2-bit, 2.6x less peak memory, up to 4x batch,
  2.35-3.47x throughput. KVQuant (NeurIPS 2024, arXiv 2401.18079): <0.1 ppl degradation at 3-bit; 1M ctx on one
  A100-80GB, 10M on 8 GPUs; ~1.7x speedup. H2O (NeurIPS 2023, arXiv 2306.14048): 20% heavy hitters, up to 29x/29x/3x
  throughput vs DeepSpeed ZeRO-Inference / HF Accelerate / FlexGen, latency -1.9x.
- Model geometry from Hub `config.json` (Llama-3.1-8B 32/8/128, Qwen3-8B 36/8/128, Mistral-7B 32/8/128,
  gpt-oss-20b 24/8/64 + sliding_window 128, Llama-2-7B 32/32/128).

**Own measurements (all quoted verbatim from fresh runs):** sizing table (128/144/48/512 KiB per token; 16.0 GiB at
128k for Llama-3.1-8B); needle flips at a 0.5-logit margin **1/200 at 8-bit, 155/200 at 4-bit, 198/200 at 3-bit,
200/200 at 2-bit**; K per-channel beats per-token at 8 and 4 bits but flips at 2 bits; V per-token wins at every
width; a flat 131,072-token distribution sums to **0.001953** in a bf16 accumulator vs 1.000000 in fp32 and
1.000000 two-level; ULP floors 8,388,608 / 1,024 / 256 tokens.

**Word count:** 3,457 full / 2,398 code-excluded — inside the live sibling band (Sep 23 2,541/2,402,
Sep 25 2,713/2,588) on the code-excluded count, with the full count above them because of three code blocks.

**Verification:** no `post_url`, no `cover:` key, no `.png`; all 5 `/posts/` cross-links resolve; slug unique;
cover SVG has no bare `&`; WebP confirmed 1200x630 VP8 (32 KB) and serves 200; `verify-post-code.py` ->
"OK: all blocks ran"; a second checker paired every ```python fence with its quoted ```text block and asserted
**byte-for-byte equality of stdout** on a fresh run (3/3 exact) — do this every time, it is stronger than
"the code runs". Actions: run for `3f258ef7` = completed **success** (not superseded); permalink 200 on the
first attempt; homepage lists the slug.

**⚠️ Unpublished day — a real gap.** **Sep 26 (Sat) has NO post**: nothing was committed between the Sep 25
calendar note (`40a17d0`) and this run, so the blog's daily run has a hole. Backfill it (weekends included)
with a Lane A positive story, dated `2026-09-26 00:00:00 +0300`, written **directly to `_posts/`** (the
`.scheduled/` queue dates forward and cannot backfill). Candidate Lane A anchors surfaced this run, both
needing body-level verification and a topic-overlap check against the Sep 18 health-AI and Sep 23 Goalkeepers
posts before use: (a) Africa Health-Tech Accelerator 2026 cohort call, Africa CDC / Africa Health ExCon,
18 Sep 2026; (b) State of Open Source AI v1.1 (Sept 2026) on-device crop-diagnosis work in East Africa.
Also re-check whether Sep 26's absence indicates a failed/skipped cron run, not just an empty queue.

**Reusable cautions for the next session:**
1. **Test the mechanism, not a plausible proxy.** The first accumulator model here summed a *weighted* average
   (terms shrinking as 1/n), which measured **no error growth with context at all** (bf16 rel-L2 5.98e-03 at
   2k vs 4.20e-03 at 256k) — the opposite of the published failure. The effect only appears when you test the
   accumulator's dynamic range against **equal** terms. A null result on a synthetic model means go back to the
   mechanism, not that the published failure is wrong.
2. **Validate arithmetic against somebody's published measurement.** Our formula predicted a 2.115 GiB saving on
   Qwen3-8B's 32K cache at q8_0; the A100 test measured 2.1 GiB. Cheap credibility for a sizing claim — do it
   whenever a third-party number can sanity-check your own table.
3. **Label a simulation as a simulation** in the intro and again beside the output, and hedge with the source's
   own wording ("model of the accumulator, not Hopper silicon"). Keep the vendor's measured number as the anchor.
4. Banked in the skill at `blog-drafting/references/kv-cache-quantization-bank.md` — reuse instead of re-deriving.

**Next session actions:**
1. **Sep 28 = Lane A** (last three: Sep 25 A, Sep 26 missing, Sep 27 B). Grep `_posts/` for the subject first.
2. **Backfill Sep 26** to `_posts/` with the actual past date (see above) — do this before or with tomorrow's post.
3. `tuesday-ai-update` owns **Sep 29**; do not stage a Tuesday file.
4. `.scheduled/` stays EMPTY — the self-contained lane needs nothing staged. An empty queue is healthy here;
   only a missing *current-day* post is a gap.
5. System `python3` (3.14) has **no numpy** — run every numpy demo with `uv run --with=numpy python3`. Blocks
   should still each import their own dependencies and stay self-contained (the verifier runs them isolated).

---

## Publishing note — 2026-09-28 (Lane A) + 2026-09-26 backfill (Lane A)

**Two posts in one commit** (`b0f7db7`): today's scheduled Lane A post, plus the Sep 26 backfill the Sep 27
note asked for. The Sep 26 hole is now closed; the blog has no missing calendar day between Sep 18 and Sep 28.

**Post 1 — 2026-09-28 — `gates-google-farmer-ai-stack`** (Lane A, positive)
- Anchor: Gates Foundation + Google, 18 Sep 2026 — AI agricultural tooling scaled from 50M to 200M
  smallholder farmers across Sub-Saharan Africa and South Asia, $100M combined funding plus Google
  engineering support. Primary: gatesfoundation.org press release (fetched at body level); Google's own
  blog post (22 Sep, body level); secondaries: The Hindu BusinessLine (6 Sep, ALU/AMED + Terrastack +
  CarbonFarm + geoAI4stats, body level), cryptobriefing (delivery design), completeaitraining.
- Differentiation stated in the intro vs the crowded agriculture shelf: Jun 27 `ai-for-agriculture`
  (disease detection/yield), Jul 30 `ai-africa-agriculture-climate`, Aug 3 `ai-industrial-scale-dangote`,
  Sep 23 `goalkeepers-2026-ai-equity-pledge` (reading the funding numbers). This post is the delivery
  stack: sub-metre field boundaries, ALU ramp into Kenya/Uganda/Ghana/Rwanda/Zambia/Nigeria, 40+ language
  datasets, TomorrowNow forecasting, CGIAR seed work.
- **Fact-check catch worth reusing:** the widely repeated "140 million hectares" figure is **Terrastack's**
  platform built on the ALU/AMED APIs, not a Google deployment count (cryptobriefing states it loosely;
  Hindu BusinessLine and Economic Times attribute it to Terrastack). Published with the correct owner.
- Also published: Google's own lead describes the existing ALU-based system as "looking backwards"
  (historic crop identification with confidence), so the forecasting promise rides on TomorrowNow — a
  different component. Keep that separation in any future agriculture post.
- Word count: 2,282 full / 2,120 code-excluded (live band 2,330–2,588 code-excluded; landed ~9% under the
  low end — acceptable, but the band's low end is now ~2,330, not the 1,074–1,421 figures in the skill).

**Post 2 — 2026-09-26 — `alphagenome-atlas-variant-map`** (Lane A, backfill)
- Anchor: DeepMind **AlphaGenome Atlas**, 8 Sep 2026 — predictions for 9 billion single-nucleotide
  variants, 1-petabyte dataset (>30× the AlphaFold Database), new AVI ranking score. Primary: DeepMind
  blog (body level); secondaries: HPCwire/AIwire (body level — 22% more non-coding associations across
  54,000+ UK Biobank participants; the DNM1 splice-site variant with the Broad Institute/GREGoR Consortium,
  later validated; free for research, commercial via Google Cloud "coming soon"), Nature news, MarkTechPost,
  resultsense. Model architecture details verified from the *Nature* AlphaGenome paper body (1 Mb input,
  5,930 human tracks, 11 output types, 131-kb chunks, distillation on mutationally perturbed sequences).
- Differentiation: no prior genomics post exists (grep for genome/alphagenome/variant effect returned
  nothing). Written as a mechanism explainer, not a press summary: the significance wall, the grouping
  mechanism, and the transferable "precompute → distil to a ranking number → test in informed groups"
  pattern (ties back to Sep 24 `embedding-compression-audit` and Sep 16 `ai-designed-physics-experiments`).
- Word count: 2,848 full / 2,479 code-excluded — inside the live band.

**Verification (both posts):** no `post_url`, no `cover:` key, no `.png` image paths; all 7 `/posts/` links
resolve; slug uniqueness confirmed against `_posts/`; both covers hand-drawn (no reuse — plot mosaic with
detected vs invisible boundaries; variant-score matrix with magnifier, no helix, since
`cover-automated-science-guardrails.svg` already owns the DNA-helix metaphor); SVG amp check clean; both
WebP confirmed 1200x630 VP8 (33 KB / 22 KB); `verify-post-code.py` → "OK: all blocks ran" for both, and a
second checker asserted **byte-for-byte equality of stdout** against the quoted ```text blocks (1/1 exact
each). Actions: run for `b0f7db7d` in progress at check time; post blobs confirmed on origin.

**Citations at snippet level only (note for future sessions):** `sciencedirect.com` returns 403 to curl
(both AJHG items) and `hpcwire.com` returns 403 to raw curl but worked via `extract-web-text.py`. The
AJHG papers are cited as further reading only — no findings are quoted from them. The SKAT claim is
phrased as a pointer, not a measured comparison.

**Next session actions:**
1. **Sep 29 = `tuesday-ai-update` cron owns the day** — do not stage or write a Tuesday post.
2. **Sep 30 = Lane B** (tutorial): last three are Sep 26 A, Sep 27 B, Sep 28 A.
3. `.scheduled/` stays EMPTY — self-contained lane needs nothing staged. Both posts this run were written
   directly to `_posts/` (Sep 26 backfilled with its own past date, never via the queue).
4. numpy demos: `uv run --with=numpy python3` (system python3 has no numpy). Keep every block
   self-contained — the verifier runs each fence in an isolated interpreter.
5. **Reusable caution:** before quoting any scale figure from secondary coverage, check who owns it
   (the 140M-hectare case). Secondary aggregators routinely re-attribute a partner's number to the funder.

## Publishing note — 2026-09-30 (Lane B tutorial)

**Post — 2026-09-30 — `minhash-lsh-corpus-dedup`** (Lane B, tutorial)
- Lane check: last three substantive posts were Sep 26 (A), Sep 27 (B), Sep 28 (A) → Sep 30 = **Lane B**.
  `.scheduled/` was EMPTY (legacy queue retired; the self-contained lane needs nothing staged), so the post
  went straight to `_posts/` with today's date at `00:00:00 +0300`.
- Technique: MinHash + LSH near-duplicate dedup for corpus and eval hygiene, measured end to end on a
  purpose-built 350-row corpus with exact Jaccard-on-5-grams ground truth (120 distinct rows, 30 verbatim
  copies, 200 edited near-copies at 0.5%/2%/5%/10%/20% substitution).
- Measured numbers (seeded, deterministic; re-verify with the post's own blocks):
  61,075 pairs → **233 candidates (0.38%)** at 14×8 (threshold 0.72), recall@0.8 1.000 / precision 0.712;
  signature-estimate filter → recall 0.964 / precision 0.982; 10×10 (0.79) 194 candidates 0.970/0.830;
  16×4 (0.50) 403 candidates 1.000/0.412; hash sweep 64 rows → 0.916, 112 → 0.964, 256 → 0.976;
  clustering → 40 duplicate groups, **96 of 350 rows dropped (27.4%)**.
- Block 2: 13-gram eval/train contamination gate — verbatim leak scores 1.000 (flagged), a one-word change
  collapses to 0.143, a rephrase scores 0.000. Cited as the tripwire, with the paraphrase blind spot stated.
- Sources, all body-verified: Lee et al. [arXiv 2107.06499](https://arxiv.org/abs/2107.06499) (1% verbatim,
  61-word sentence >60,000×, 10× less memorisation, >4% validation overlap); Kandpal et al.
  [2202.06539](https://arxiv.org/abs/2202.06539) (10× duplication → ~1,000× regeneration); The Pile
  [2101.00027](https://arxiv.org/abs/2101.00027) (28% OpenWebText2 / 26% Common Crawl, "several hundred
  thousand years", datasketch MinHashLSH at J=0.5); FineWeb [2406.17557](https://arxiv.org/abs/2406.17557)
  (112 hashes / 14 buckets × 8, ≥75% target, published probabilities 56/77/92/98.8% at s=0.7–0.85);
  GEM 2026 review [2026.gem-main.50](https://aclanthology.org/2026.gem-main.50/) (55 studies, 6–40%
  inflation, no consistently reliable detector, instruction-tuning blind spot, Outstanding Paper);
  Alrashed & Orabona [2512.18834](https://arxiv.org/abs/2512.18834) (states SlimPajama removed 49% of
  RedPajama); `datatrove` source (defaults, `index_folder` reuse semantics, `5ng_14bs_8hs` folder naming);
  Milvus [MINHASH_LSH docs](https://milvus.io/docs/minhash-lsh.md) (O(n²) infeasibility framing — fetched
  via `r.jina.ai` after the plain URL returned a 302 loop).
- **Fact-check catches worth reusing:** (a) "Milvus 2.6" appears only in the vendor blog snippet, not in
  the docs body → the version number was dropped rather than asserted; (b) the 49% SlimPajama figure is
  NOT in the SlimPajama paper itself — it is attributed in the post to the 2026 KAUST paper that states it;
  (c) a controlled S-curve probe on my own hash families drifted from the textbook banding formula
  (splitmix rows ran above it, affine rows below at mid similarity) → the post publishes the formula as a
  design target plus the corpus-level measurements, and states the independence caveat. **Open thread:**
  a measured S-curve vs hash-family comparison is a candidate Lane B post once the construction is pinned.
- Word count: 3,866 full / **2,330 code-excluded** (live band 2,279–2,782) → in band.
- Verification: `verify-post-code.py` → "OK: all blocks ran"; a second checker asserted byte-for-byte
  stdout equality against BOTH quoted ```text blocks; no `post_url`, no `cover:` key, no `.png` image paths;
  all 4 `/posts/` links resolve; slug unique; cover SVG amp-check clean; WebP 1200×630 VP8, 33 KB.
  Timings published as ranges across three runs (full script 22.0–22.2 s; brute force 0.89 s / 61,075 pairs;
  signatures 4.66 s / 350 rows) with the 1M-row extrapolations labelled as arithmetic.
- Actions: run for `2921190e` queued at first check; post blob confirmed on origin; permalink
  `https://ml.co.ke/posts/minhash-lsh-corpus-dedup/` returned **200** after ~75 s (404s are normal CDN lag).
- **Next session actions:**
  1. Oct 1 = **Lane A** (positive story): last three are Sep 28 A, Sep 30 B → alternate back to A. Needs a
     concrete, body-verified good-news item ≤21 days old, non-Western preferred.
  2. `.scheduled/` stays EMPTY — do not stage; the self-contained lane is the pipeline now.
  3. There is no positive-AI anchor bank yet. Consider creating
     `references/positive-ai-incident-bank.md` (health/agriculture/education/accessibility wins with 2+ body
     sources each) so Lane A days stop starting from a cold search.


## Publishing note — 2026-10-01 (Lane A positive story)

**Post — 2026-10-01 — `who-prequalification-cad-tb-ai-screening`** (Lane A, positive/useful)
- Lane check: last three substantive posts were Sep 28 (A), Sep 30 (B) → Oct 1 = **Lane A**. `.scheduled/` was
  EMPTY (legacy queue retired), so the post went straight to `_posts/` with today's date at `00:00:00 +0300`.
- Story: **WHO expanded its prequalification programme for medical devices on 25 September 2026 to include
  computer-aided detection software for TB screening (CAD-TB)** — the first digital health technology to enter a
  list UN agencies, donors and ministries procure from. Same announcement transferred condoms/IUD prequalification
  from UNFPA to WHO and moved male circumcision devices into the general framework.
- Differentiation stated in the intro (topic-overlap rule): Sep 18 `ai-primary-care-class-iib-ce` read one company's
  EU Class IIb CE mark; Jul 26 `ai-african-healthcare` surveyed where tools run. This post covers the procurement
  gate + post-go-live monitoring, and its practical checklist is a *monitoring* list (after go-live), not the
  Sep 18 pre-signature procurement list.
- Verified facts and figures (all body-fetched): WHO release body including Dr Sylvie Briand quote, "70% of
  countries report inadequate or weak regulatory systems", MMC ~60% HIV risk reduction, PQ list audience;
  WHO MDV prequal page (CAD-TB as "pathfinder", March 2021 guidelines first AI software in a WHO TB guideline,
  TSS performance criteria); WHO 11 Jun 2025 write-up (2024 open call, FIND independent validation platform, TAG
  review, **six products** approved, ages 15+ only, confirmatory testing required, Dr Tereza Kasaeva quote);
  NEJM AI prospective multi-site validation (1,910 analysed, 36% HIV+, 11% TB+, TB AI **87%/70%** at
  high-sensitivity threshold vs radiologists 76%/82%, neither met the 90% WHO sensitivity target); Nigeria
  community programme in BMC Global and Public Health (9,585 screened, 3,166 flagged 33.0%, 1,336 presumptive,
  1,123 sputum 84.1%, 204 Xpert+ , 194 started 95.1%, 2,367 CVD/CRD findings with only **12% referral
  completion**); PLOS Digital Health version comparison (12,890 CXRs; CAD4TB 0.823→0.903, qXR 0.872→0.906 across
  one version step; older versions missed the WHO TPP); IJTLD Sep 2026 meta-reanalysis (**incorporation bias**:
  86% (83–90) symptom-positive vs 94% (92–96), pooled difference 6% (4–8)); WHO TB fact sheet + Global TB Report
  2025 factsheet PDF (10.7M fell ill, 8.3M diagnosed, ~2.4M missed, African Region 25% of new cases, Nigeria 4.8%).
- Code: two stdlib-only blocks, both executed from the file — (1) Nigeria cascade read-out (21.3 confirmed per
  1,000 screened, NNS 47); (2) audit sizing — Wilson CIs by audit size (20/30/50/100/200 confirmed cases) plus
  **83 cases** needed to detect a 90%→80% sensitivity drop at 80% power; a 30-case audit cannot separate 70% from
  95%. Quoted ```text blocks match stdout byte-for-byte.
- Word count: 3,265 full / **2,686 code-excluded**. Measured the last seven siblings with the same script:
  Sep 23 2,402 · Sep 24 2,782 · Sep 25 2,588 · Sep 26 2,479 · Sep 27 2,398 · Sep 28 2,279 · Sep 30 2,330.
  Live band ≈ 2,280–2,780, so 2,686 is in band (no trim pass needed). **Recalibrate on this list next time —
  the "2,300–2,600" figure now circulating is narrow.**
- Verification: `verify-post-code.py` → "OK: all blocks ran"; no `post_url`, no `cover:` key, no `.png` image
  paths; all 4 `/posts/` links resolve; slug unique; cover SVG amp-check clean; WebP 1200×630 VP8, 31 KB.
- Actions: run for `593dffe` queued at first check; post blob confirmed on origin (`git ls-tree origin/main`).
- **Next session actions:**
  1. Oct 2 = **Lane B** (tutorial): last substantive posts are Oct 1 A, Sep 30 B → alternate back to B. Must run
     its code and quote stdout; keep every block self-contained (isolated interpreter).
  2. `.scheduled/` stays EMPTY — the self-contained lane is the pipeline; an empty queue is now normal, not a gap.
  3. Positive-AI anchors are now banked in the skill at
     `references/positive-ai-incident-bank.md` (added today: WHO PQ/CAD-TB, Meta AI Academy Kenya, African Next
     Voices, Tanzania SAFARI AI ultrasound, Kenya smart classrooms, Butterfly gestational-age AI, AI Diagnostics
     R85m round) — start Lane A days there before searching cold.
  4. Health/life-science posts are now dense in the last two weeks (Sep 18, Sep 26, Oct 1). For the next Lane A
     day prefer agriculture, education, accessibility, energy or open-release anchors from the bank.

## Publishing note — 2026-10-02 (Lane B tutorial)

**Post — 2026-10-02 — `speculative-decoding-acceptance-rule`** (Lane B, useful/tutorial)
- Lane check: last two substantive posts were Sep 30 (B) and Oct 1 (A) → Oct 2 = **Lane B**. `.scheduled/` was
  EMPTY (legacy queue retired), so the post went straight to `_posts/` with today's date at `00:00:00 +0300`.
- Technique: **speculative decoding end-to-end** — the acceptance identity `beta = sum_x min(p, q)`, the
  capped-geometric tokens-per-pass formula, the gamma/cost-ratio speedup surface, a real draft/target audit on a
  small corpus, and the batching failure modes. Differentiation stated in the intro: Sep 27 `kv-cache-quantization`
  is the memory lever, Sep 21 `constrained-decoding-token-mask` shapes which tokens are legal — this one is the
  decode-loop latency lever. Only *passing mentions* of speculative decoding exist elsewhere (Sep 25 MiMo spec
  table, Aug 1 self-hosting), so no topic collision.
- Code (3 stdlib-only blocks, all executed from the file; output quoted verbatim):
  1. Losslessness harness — acceptance identity 0.8806 measured vs 0.8800 predicted; tokens/target pass 3.9387 vs
     3.9356 at gamma=4; TV to p 0.00144 (speculative) vs 0.00552 (plain AR baseline); chi-square 2.18, 5 dof,
     p = 0.824 (incomplete-gamma routine included so no SciPy needed). Seeded → byte-identical across reruns.
  2. Speedup surface — best gamma per (alpha, c); the losing region (alpha 0.40, c 0.50 → 0.93x at gamma=1,
     0.33x at gamma=8); the same alpha at c = 0.05 → 1.42x, i.e. cost ratio dominates acceptance.
  3. Real-corpus draft audit — 297-token corpus, unigram draft beta 0.706 / observed 0.717 vs bigram draft beta
     0.798 / observed 0.791 (580 trials), implied 1.38x vs 1.55x at c = 0.3.
- **Bug caught by an assertion (worth reusing):** the first version of block 3 read context counts from the wrong
  n-gram table, so the conditional distributions summed > 1 and `sum min(p,q)` exceeded 1.0 — nonsensical speedups.
  The fix is the printed `assert abs(sum(dist) - 1) < 1e-9` on every position; keep that assert in any future
  acceptance-measurement code.
- Sources (all body-fetched, not snippet-level): Leviathan et al. arXiv:2211.17192 (Algorithm 1, identity, formula,
  2-3x T5-XXL); Chen et al. arXiv:2302.01318 (2-2.5x Chinchilla 70B); Chordiya 2026 arXiv:2607.17283 (1.61x at
  K=6, acceptance 69.7% → 37.8%, 3 of 5 configs decelerate, chi-square 162.5, dof 200, p 0.976, ~9,200 tokens);
  Zhang et al. EMNLP 2026 Findings arXiv:2510.22876 v4 (ragged-tensor silent corruption; EXSPEC 3x at batch 8,
  95% exact match); EAGLE-3 arXiv:2503.01840 (6.5x single stream, 1.38x throughput at batch 64 in SGLang);
  PyTorch/IBM Hitchhiker's Guide (paged-attention change for batched verification, 2x/3x in internal production);
  vLLM speculative-decoding docs (method table, `--speculative-config` schema, ngram/suffix keys, TLI
  `use_heterogeneous_vocab`, lossless-guarantee tests, "medium-to-low QPS" framing, pipeline-parallel
  incompatibility, per-request acceptance metrics); llama.cpp `docs/speculative.md` (`--spec-type`,
  `--spec-draft-n-max` default 3, `--spec-synth-rates` with the "not valid model output" warning); LM Studio
  0.3.10 blog (same-family benchmark tables 29.65 → 50.91 tok/s, 2.43x code-only, rejection warning).
- Word count: 3,916 full / **2,460 code-excluded**. Sibling calibration with the same script: Sep 26 2,848/2,479 ·
  Sep 27 3,457/2,398 · Sep 28 2,441/2,279 · Sep 30 3,866/2,330 · Oct 1 3,265/2,686. Code-excluded is mid-band;
  full is at the top because this post carries three code blocks.
- Verification: `verify-post-code.py` → "OK: all blocks ran"; no `post_url`, no `cover:` key, no `.png` image
  paths; all 6 `/posts/` links resolve; slug unique; cover SVG amp-check clean (only valid entities); WebP
  1200×630 VP8, 40 KB.
- Actions: run for `f125cff7` **completed success** (no cancelled/superseded run this time); post blob confirmed on
  origin; `https://ml.co.ke/posts/speculative-decoding-acceptance-rule/` returned **200** on the 4th attempt
  (~60 s; the first three 404s are normal CDN lag).
- **Next session actions:**
  1. Oct 3 = **Lane A** (positive story): last two are Oct 1 A, Oct 2 B → alternate back to A... note the sequence
     Oct 1 A, Oct 2 B means Oct 3 = A. Start from the skill's `references/positive-ai-incident-bank.md` before
     searching cold, and prefer agriculture / education / accessibility / energy anchors since health and
     life-science posts are dense (Sep 18, Sep 26, Oct 1).
  2. `.scheduled/` stays EMPTY — the self-contained lane is the pipeline; an empty queue is normal, not a gap.
  3. New reusable asset from today: the losslessness harness and the `sum min(p,q)` assert are the template for any
     future inference-optimization post that claims "same output, faster" (candidate follow-ups: MTP heads,
     Medusa-style tree drafting, or speculator *training* for a same-family pair).

## Publishing note — 2026-10-03 (Lane A, positive story)

**Post — 2026-10-03 — `african-sign-language-avatar-data`** (Lane A, positive/useful)
- Lane check: Sep 30 (B), Oct 1 (A), Oct 2 (B) → Oct 3 = **Lane A**. `.scheduled/` EMPTY (normal; legacy queue
  retired). Written directly to `_posts/` at `2026-10-03 00:00:00 +0300`.
- Story: **Signvrse (Kenya)** — expansion beyond Kenya into Rwanda, Uganda and South Africa, plus the start of
  two-way translation work, demoed at **Unstoppable Africa 2026** (New York, 21 Sep 2026). Hook is 12 days old
  (inside the 21-day window). Chose accessibility per the bank's "prefer agriculture/education/accessibility/energy"
  note — health/life-science is dense (Sep 18, Sep 26, Oct 1).
- Differentiation: no prior post covers sign language or assistive AI (`grep -il` found only a passing TTS mention
  in `ai-african-creative-industries`). Nearest siblings named in the intro/related links:
  `translatepsy-afrislm-offline-translation` (offline byte budget) and `african-ai-communities` (corpus ownership).
  Angle = **corpus + byte/latency budget + comprehension evaluation**, not the avatar demo.
- Sources (all body-fetched): GABI Unstoppable Africa 2026 programme page; Birr Metrics 22 Sep 2026; UN *Africa
  Renewal*; RAENG winner news 16 Oct 2025 + 2025 cohort profile; People Daily (NGEC statement, 23 Sep 2026);
  TechCabal 21 Aug 2025; blog.google (Google.org SSA cohort); DeepMind SL2T 12 Aug 2026; iAfrica (ZeroBionic /
  UKZN / Arusha Technical College / UNDP HAIDI); arXiv 2508.05358; JMUI 19 (2025) Imashev et al.; Disrupt Africa;
  KNBS 2019 census.
- **Attribution cautions recorded (reuse on any future Signvrse post):** Google has NOT disclosed the amount
  allocated to Signvrse (per Birr Metrics); the **US$2M** figure is Savatia's own, reported by UN *Africa Renewal* —
  the post states it as the founder's figure. And the corpus numbers are different units: **2,300+ signs** (RAENG)
  vs **20,000+ captured sequences** (TechCabal); both are published with their units.
- Code: two stdlib blocks, executed from the file, quoted output verified byte-for-byte:
  (1) interpretation-coverage arithmetic → 6.0 min interpreted teaching/student/week, 300:1 ratio, **3,834 FTE
  interpreter posts** for one hour each per week across the census group, and the **12.4x** gap between the census
  hearing-disability count (153,361; 0.32%) and the KDHS 4% self-report (1,902,572);
  (2) landmark byte budget (MediaPipe Holistic 543 landmarks × 3 coords) → **3.64 GB** to collect 20,000 sequences
  at float16, 0.42 GB vocabulary, **0.21 GB** delta-encoded (49% reduction).
- Word count: 3,204 full / **2,664 code-excluded**. Sibling calibration, same script: Sep 26 2,848/2,479 · Sep 27
  3,457/2,398 · Sep 28 2,441/2,279 · Sep 30 3,866/2,330 · Oct 1 3,265/2,686 · Oct 2 3,916/2,460 → in band.
- Verification: `verify-post-code.py` → "OK: all blocks ran"; no `post_url`, no `cover:` key, no `.png` paths;
  all 4 `/posts/` links resolve; slug unique; cover SVG amp-check clean; WebP 1200×630 VP8, 31 KB (text rendering
  confirmed by a bright-pixel sample = 3.86%).
- Commit `c3cf747`.
- **Next session actions:**
  1. Oct 4 = **Lane B** (tutorial): Oct 2 B, Oct 3 A → Oct 4 = B. Must run its code and quote stdout; keep every
     block self-contained (each fence runs in a fresh interpreter).
  2. `.scheduled/` stays EMPTY — an empty queue is normal, not a gap.
  3. **Bank update done this session:** `references/positive-ai-incident-bank.md` now carries the Signvrse anchor
     (marked USED 3 Oct 2026) plus the new Lane A material: ZeroBionic (Kenya robotic-arm interpreter, offline,
     3D-printed), UKZN SASL→English, Arusha Technical College LINGUA Africa Tanzanian-SL open datasets, UNDP HAIDI
     co-design-as-funding-condition, and the NGEC 23 Sep 2026 figures (153,361; 4% KDHS).
  4. Next Lane A day: agriculture / education / energy anchors from the bank (accessibility now used).

## Publishing note — 2026-10-04 (Lane B, AI/ML engineering tutorial)

**Post — 2026-10-04 — `prompt-prefix-cache-order-cost`** (Lane B, useful)
- Lane check: Oct 2 (B), Oct 3 (A) → Oct 4 = **Lane B**. `.scheduled/` EMPTY (normal; legacy queue retired).
  Written directly to `_posts/` at `2026-10-04 00:00:00 +0300`.
- Technique: **prefix/prompt-cache reuse as a function of prompt layout** — chained block hashing, block
  alignment, positional damage from one changed token, cache capacity vs multi-tenant working set, and the
  cost model on published rates. Runnable throughout in stdlib Python (hashlib + itertools only).
- Why this lane and topic: the reuse side of the cache had **zero prior coverage** (`grep -ril "prefix cach"`
  found only the `vllm-llm-serving` flag list and one mention in `self-hosting-open-weight-llms`), while the
  representation side is already covered by `kv-cache-quantization-long-context` and the price side by
  `deepseek-v4-peak-offpeak-pricing`. Differentiation stated in the intro callout; related links point at all
  three siblings, and there is no topic-level overlap with `rag-recall-at-k-denominator` (metric denominators).
- Measured results (quoted verbatim from the run; every block re-executed from the file):
  layout A volatile-early 176/2,180 tok reused (8.1%), B static-first 2,000/2,180 (91.7%), C timestamp-in-system
  0 (0.0%); cost per 1,000 requests on deepseek-flash off-peak $0.327 / $0.301 / $0.036; alignment leak 12 tok
  per request at a 2,012-token prefix; one changed token → reuse 0 (token #3) vs 1,984 (#1995); shared-cache
  capacity 512 blocks → 0.0% hit vs 640 blocks → 90.2% (4 tenants × 136 blocks = 544 needed); TTL cold-share
  sensitivity $0.033 → $0.180 per 1,000 requests from 0% → 50% cold.
- Sources (all body-fetched, not snippet-level): Anthropic *Prompt caching* (cumulative hash, tools→system→
  messages, 20-block lookback, max 4 breakpoints, 1.25x write / 0.1x read, 5m + 1h TTL);
  platform.openai.com *Prompt caching* (KV tensors, full rendered prefix must match, "discounted up to 95%",
  `prompt_cache_key`, `prompt_cache_options.ttl` 30m on GPT-5.6+, in_memory ~5-10 min on earlier models,
  `cached_tokens` / `cache_write_tokens`); api-docs.deepseek.com *Context Caching* (on-disk, full-match prefix
  units, persistence at request boundaries / common-prefix detection / fixed intervals) and *Models & Pricing*
  (deepseek-flash off-peak hit $0.003 vs miss $0.15 per 1M; peak 01:00-04:00 and 06:00-10:00 UTC);
  docs.vllm.ai *Automatic Prefix Caching* (parent-hash + block tokens + extra hashes, "we only cache full
  blocks", SHA256 for multi-tenant at 100-200ns/token); arXiv:2312.07104 SGLang (RadixAttention, up to 6.4x
  throughput); arXiv:2309.06180 PagedAttention.
- **Attribution caution recorded:** the 30x-50x cache-hit spread is derived from *today's* DeepSeek page
  (flash 50x, v4-pro 30x); the Sep 2026 `deepseek-v4-peak-offpeak-pricing` post used older rates ($0.007 vs
  $0.22). Re-check the pricing page before reusing either figure.
- Word count: 3,906 full / **2,372 code-excluded** (sibling calibration, same script: Oct 1 3,265/2,686 ·
  Oct 2 3,916/2,460 · Oct 3 3,204/2,664) → in band.
- Verification: `verify-post-code.py` → "OK: all blocks ran"; a paired-fence checker
  (`check_quoted_output.py`) confirmed all 3 quoted output blocks match stdout byte-for-byte; no `post_url`,
  no `cover:` key, no `.png` paths; all 5 `/posts/` links resolve; slug unique; cover SVG amp-check clean
  (only the hash-chain note text, no bare `&`); WebP 1200×630 VP8, 51 KB, ink present in all six render bands
  (title/lane1-3/cost/foot).
- Commit `bb41a8d`.
- **Next session actions:**
  1. Oct 5 = **Lane A** (positive story): Oct 3 A, Oct 4 B → Oct 5 = A. Start from
     `references/positive-ai-incident-bank.md`; accessibility was used Oct 3, so prefer agriculture /
     education / energy anchors.
  2. `.scheduled/` stays EMPTY — an empty queue is normal, not a gap.
  3. New reusable asset from today: the block-level `PrefixCache` harness (chained SHA256 keys, full blocks,
     LRU) plus the paired-fence output checker in the session scratch — the harness is the template for any
     future inference-cost post that claims a hit rate or a saving (candidate follow-ups: multi-turn agent
     loops where the working set grows each turn; KV-block budget sizing under `--gpu-memory-utilization`;
     verifying a gateway does not inject a timestamped system message).

## Publishing note — 2026-10-05 (Lane A, positive AI story)

**Post — 2026-10-05 — `africa-enterprise-ai-decisioning`** (Lane A, positive)
- Lane check: Oct 3 (A), Oct 4 (B) → Oct 5 = **Lane A**. `.scheduled/` EMPTY (normal; legacy queue retired).
  Written directly to `_posts/` at `2026-10-05 00:00:00 +0300`.
- Anchor: **Synapse Analytics US$13M Series A** (closed 15 Sep 2026) — Egypt-founded, now ADGM-incorporated,
  led by Partech with Algebra Ventures and Silicon Badia; US$17M total since 2018. Angle:
  **decisioning infrastructure a regulated lender installs inside its own perimeter and operates itself**
  (on-premises / private or public cloud / sovereign cloud / air-gapped) plus **policy backtesting** — not
  "an AI funding round". Differentiation stated in the intro callout against `ai-african-fintech` (use-case
  layer), `kyc-aml-analytics-african-fintech` (identity/monitoring pipelines) and
  `mlops-regtech-model-governance` (governance rules).
- Why this lane/anchor: agriculture was used 28 Sep and health three times (18/26 Sep, 1 Oct), so the bank's
  "prefer agriculture / education / energy" note was satisfied by taking a *financial-infrastructure* milestone
  instead; the round is 20 days old (inside the ≤21-day window) and has 6+ independent body-fetched sources.
- Sources (all body-fetched, not snippet-level): Disrupt Africa 15 Sep; WeeTracker 14 Sep; Techawk 15 Sep;
  iAfrica 19 Sep ("one of the largest disclosed AI rounds on the continent this year"); Empower Africa 15 Sep;
  **EnterpriseAM Egypt 15 Sep — the CEO interview, the richest source** (nine-month close, prior rounds,
  secondary sales, board seats, ADGM incorporation, Egypt H1 2026 US$142M −29% on Magnitt figures);
  Innovation Village; Konsulteer; Disrupt Africa Q3 report 5 Oct 2026; ICTworks 14 Sep (reporting BusinessDay's
  interview with Digital Africa CEO Grégoire de Padirac).
- **Vendor-claim caveats recorded:** the US$200M lending supported and "up to 40%" NPL reduction appear only in
  Disrupt Africa and are **the company's own figures** — labelled as such in the post. The "headquartered in Abu
  Dhabi" line is Empower Africa's, attributed to it; EnterpriseAM independently confirms the ADGM incorporation.
- Measured results (quoted verbatim; block re-executed from the file with `verify-post-code.py`): deterministic
  synthetic backtest, 5,000 applications — V1 44.3% approved / 5.60% defaults (reasons SCORE_BELOW_CUTOFF=2054,
  DTI_ABOVE_LIMIT=731); V2 43.4% / 5.81% (1845, 985); carve-out adds 209 approvals at 13.88% defaults;
  route-1 tightening alone 39.2% / 4.95% (−254 approvals vs V1). The teaching point: the "widen the door"
  policy **narrowed** total approvals when replayed as a whole.
- Word count: 3,174 full / **2,633 code-excluded** (sibling calibration, same script: Oct 1 3,265/2,686 ·
  Oct 3 3,204/2,664) → in band.
- Verification: `verify-post-code.py` → "OK: all blocks ran"; paired-fence checker confirmed stdout
  byte-identical to the quoted `text` block; all 18 prose figures asserted present in that stdout; no
  `post_url`, no `cover:` key, no `.png` image paths; all 4 `/posts/` links resolve; slug unique; SVG XML
  well-formed and amp-check clean (no bare `&`, angle-bracket inequalities avoided in cover text); WebP
  1200×630 VP8, 48 KB, ink present in all six render bands.
- Commit `7fa2d38`; Actions run for that SHA `completed success`; live permalink `/posts/africa-enterprise-ai-decisioning/`
  returned **200** on the first attempt; cover WebP live (200, 48,086 bytes, matching local).
- **Next session actions:**
  1. Oct 6 = **Lane B** (tutorial): Oct 4 B, Oct 5 A → Oct 6 = B. Must run its code and quote stdout; keep every
     block self-contained (each fence runs in a fresh interpreter).
  2. `.scheduled/` stays EMPTY — an empty queue is normal, not a gap.
  3. **Bank update done this session:** `references/positive-ai-incident-bank.md` gained a section 10 with the
     Synapse anchor (marked USED 5 Oct 2026), the African-tech funding Q3 2026 figures, and the
     "AI-native = under 2% of H1 2026 funding" statistic.
  4. Next Lane A day: agriculture / education / energy anchors from the bank; the ALA + MBZUAI "AI for Africa"
     bootcamp (1 Oct 2026, Johannesburg, ~30 secondary-school students) is a fresh education candidate that
     still needs a second body-level source before use.

## Publishing note — Tuesday AI Update, Oct 6 2026

**Post — 2026-10-06 — `tuesday-ai-update`** (Tuesday lane; `tuesday-ai-update` cron owns Tuesdays)
- Written directly to `_posts/2026-10-06-tuesday-ai-update.md` at `2026-10-06 00:00:00 +0300`.
  Slug `tuesday-ai-update` is shared by every Tuesday post (established pattern, later date wins the
  permalink). `.scheduled/` EMPTY (normal, not a gap). Cover reused:
  `/assets/img/cover-global-ai-roundup-july-2026.webp`.
- Title: "Tuesday AI Update: Oct 6, 2026 — Anthropic's S-1 Leaks as the US–China Gap Narrows to 3%".
- Week covered: **Sep 29 – Oct 5, 2026**. Regions: Western, China, Europe, MENA, Africa, South America.
- Anchors (all body-fetched or verified against a second curl-friendly source):
  Anthropic's leaked draft S-1 (Reuters/CNN, 28–29 Sep: $4.6bn 2025 revenue, $8bn operating loss,
  $518bn compute commitments, $11.5bn Q2 revenue, ~80 of 261 pages of risk factors, mid-Nov Nasdaq
  target near $2tn); the White House "Joint Commitment on Frontier Responsibilities" (30 Sep, six labs,
  just over 300 words, no enforcement); OpenAI DevDay Dots on GPT-6 Astra + GPT-6.1 Sol (29 Sep);
  Google's limited-release Gemini 4 Argon (30 Sep, Fairwind/vetted defenders only); DeepSeek's ~$12bn
  round led by Tencent and CATL (Bloomberg, 6 Oct, ahead of an early-2027 listing); Moonshot's final
  private round at ~$50bn (6 Oct); Bloomberg Intelligence's record-low 3% US–China LiveBench gap
  (4 Oct, V4.1 Flash 81.1 vs Anthropic 83.4); Mistral's Mensch cybersecurity claim at Ai Everything
  Abu Dhabi (6 Oct, no benchmark or model named); Microsoft + UAE CSC + Core42 MDASH rollout for UAE
  government (30 Sep) and Copilot for 35,000 Abu Dhabi government staff; World Bank Africa Economic
  Update "Building AI Readiness" (6 Oct, 4.3% growth vs 4.1% in April, Dabalen on low-cost on-device
  applications, 0.6% of global data-centre capacity); Nigeria's Build 2026 conference (Abuja, 21–22 Oct);
  Satlyt's $8m seed for in-orbit AI with a Nairobi African HQ (Gemma run on orbit hardware);
  AI Week LATAM 2026 (29 Sep – 3 Oct, 4,000+ trained, 400 NVIDIA DLI slots, IDB's 68% figure).
- Word count: **970 full-body** (same script, incl. headings and References) vs live Tuesday siblings
  Sep 29 = 957 · Sep 22 = 918 · Sep 15 = 894 → in band.
- Humanizer pass applied to prose only; front matter, links and numeric tokens unchanged; em dashes in
  body prose 5 (References ` — ` separators left as house convention).
- Verification: no `post_url`, no `cover:` key, no `.png` image paths, no internal `/posts/` links to
  resolve, cover WebP present. 403/401 on Bloomberg / Forbes / investing.com / Reuters fetches is the
  known bot-wall — each of those figures was body-verified through a curl-friendly mirror.
- Commit `f9f2216` pushed; the run for that SHA shows `cancelled` (ATLAS-backup race), successor run
  `267c659a` = **success**; live permalink `/posts/tuesday-ai-update/` returned **200** and served the
  new title and body strings.
- **Next session actions:**
  1. **Oct 7 = Lane B** (tutorial) — Oct 5 was Lane A, and Oct 6 was Tuesday-owned, so the alternation
     resumes with B. Must run its code and quote stdout verbatim.
  2. `.scheduled/` stays EMPTY — an empty queue is normal, not a gap.
  3. `tuesday-ai-update` owns **Oct 13**; do not stage or write a Tuesday post.

## Publishing note — Lane B tutorial, Oct 7 2026

**Post — 2026-10-07 — `probability-calibration-risk-scores`** (Wednesday, Lane B tutorial)
- Written directly to `_posts/2026-10-07-probability-calibration-risk-scores.md` at
  `2026-10-07 00:00:00 +0300`. Slug `probability-calibration-risk-scores` verified unique.
  `.scheduled/` EMPTY (normal, not a gap). No legacy staged file was present.
- Title: "Your Model's 0.9 Is Not a 90% Chance: Calibrating Risk Scores Before You Set the Threshold".
- Lane check: Oct 5 = Lane A (Egypt decisioning round), Oct 6 = Tuesday-owned ⇒ Oct 7 = Lane B,
  matching the previous session's own next-session note.
- Topic gap check: no prior post on probability calibration, reliability diagrams, ECE, Brier
  decomposition or Platt/temperature scaling. The `calibrat*` hits in `_posts/` are all
  quantization calibration (TFLite/edge posts). Nearest siblings, all differentiated and
  cross-linked: `rag-recall-at-k-denominator` (retriever audit), `fraud-model-drift-monitoring`
  (PSI drift), `temporal-validation-fraud-models` (splits), `embedding-compression-audit`.
- Technique: reliability table + ECE/MCE + intercept/slope (weak calibration) + Murphy Brier
  decomposition, then three fixes measured on one dataset (intercept shift, temperature scaling,
  Platt scaling). Runs on numpy alone — no sklearn or tokenizer install needed to reproduce.
- Demo harness (deterministic, seed 11, n = 60,000): `risk_data()` builds a true logit process
  `-2.9 + 1.4·z`, then a shipped score `1.6·logit_true + 0.35·N(0,1) + 0.9` (overconfident spread,
  level roughly right). Calibrator fitted on the first half, evaluated on the second.
- **Measured results (quoted verbatim from real stdout, verified byte-identical):**
  raw ECE 3.12% / MCE 28.87% / equal-mass ECE 3.13% / Brier 0.0749 / ROC-AUC 0.8179; top bin
  predicts 96.1% and delivers 77.9%; 0.90 cut flags 269 of 60,000 at 72.1% precision; 300-row
  recompute of ECE gives 6.35%; intercept b = −0.626, slope a = 0.613; intercept-only shift
  c = −0.015 changes ECE to 3.11%; temperature T = 1.259 gives ECE 2.69% but level +2.28 points;
  Platt gives ECE 0.34%, level +0.01, Brier 0.0720, AUC unchanged; Murphy
  0.0005 − 0.0145 + 0.0860 = 0.0720.
- Sources (all fetched at BODY level): Guo et al. 2017 arXiv:1706.04599 (abs page + PDF via
  `pdftotext`); Kumar/Liang/Ma 2019 arXiv:1909.10155; Van Calster et al. 2019 BMC Medicine
  (open access, curl-friendly); Van Calster et al. 2016 via the BMC article and PubMed record;
  van den Goorbergh et al. 2022 arXiv:2202.09101 PDF (intercepts −4.5 at a 1% event fraction,
  repaired to −0.07…0.03); Murphy 1973 J. Appl. Meteorol. 12(4) 595–600; scikit-learn calibration
  docs (isotonic/1,000-sample guidance, ties versus AUC).
- **Trap caught during fact-check:** Guo's Table 1 column order is
  Uncalibrated | Hist. Binning | Isotonic | BBQ | Temp. Scaling | Vector | Matrix. The CIFAR-100
  ResNet-110 row is 16.53% uncalibrated, **2.66% histogram binning, 1.26% temperature scaling** —
  the first draft credited 2.66% to temperature scaling. Read the header row before quoting a column.
- Word count: **3,711 full / 2,344 code-excluded**, against live siblings measured the same way
  (Oct 4 `prompt-prefix-cache-order-cost` 3,890/2,356; Oct 2 `speculative-decoding-acceptance-rule`
  3,902/2,446; Sep 30 `minhash-lsh-corpus-dedup` 3,855/2,319) ⇒ in band.
- Humanizer pass applied to prose only (2 prose em dashes left); front matter, code, links and
  numeric tokens unchanged. Prose-number checker confirmed every measured figure appears in its
  block's stdout; the only unmatched tokens are external-source figures and punctuation artefacts.
- Cover: new metaphor (reliability diagram — dashed diagonal, red raw curve sagging below it,
  green calibrated curve on it, cyan 0.90 threshold marker, four stat chips). No sibling cover
  mentions calibration or reliability; `&`-escape check clean. `assets/img/cover-…webp` is a real
  1200×630 WebP, 31.5 KB.
- Verification: 3/3 python blocks ran clean (`verify-post-code.py`), quoted outputs byte-identical
  to fresh stdout, all four `/posts/` cross-links resolve, no `post_url` tags, no `cover:` key, no
  `.png` image paths, no `{{` Liquid hazards.
- Commit **f234596** pushed; the Actions run for that SHA = **completed success** (no cancellation
  race); live permalink `/posts/probability-calibration-risk-scores/` returned **200** after ~60s
  and serves the new title, the ECE line and a reliability-table row; homepage lists the slug.
- Reusable material banked in
  `~/.hermes/skills/creative/blog-drafting/references/calibration-audit-harness.md`.
- **Next session actions:**
  1. **Oct 8 = Lane A** (positive AI story) — Oct 7 was Lane B, so the alternation resumes with A.
     Needs a verified (≤21 days) non-Western good-news development with 2+ body-level sources.
  2. `.scheduled/` stays EMPTY — an empty queue is normal, not a gap.
  3. `tuesday-ai-update` owns **Oct 13**; do not stage or write a Tuesday post.

## Publishing note — Lane A positive AI story, Oct 8 2026

**Post — 2026-10-08 — `morena-open-african-language-model-tokenizer`** (Thursday, Lane A positive AI story)
- Written directly to `_posts/2026-10-08-morena-open-african-language-model-tokenizer.md` at
  `2026-10-08 00:00:00 +0300`. Slug verified unique. `.scheduled/` EMPTY (normal, not a gap).
  `git pull origin main` at 14:05 EAT found no staged file dated today.
- Title: "The Tokenizer Was the Point: Measuring MORENA, an Open 1.5B Model for 12 African Languages".
- Lane check: Oct 7 = Lane B ⇒ Oct 8 = Lane A, matching the previous note's own action list.
- Story: Vambo AI (South Africa, founded April 2023 by Chido Dzinotyiwei and Isheanesu Misi)
  released **MORENA on 18 September 2026** — 20 days before this post — an Apache-2.0 model trained
  from scratch for 12 African languages (ChiShona, Kiswahili, Hausa, Yorùbá, Igbo, isiZulu, isiXhosa,
  Kinyarwanda, Setswana, Afrikaans, isiNdebele, Nigerian Pidgin) plus English and French. Tech report
  "MORENA: An African Foundation Model" (Misi, Vambo AI, Sept 2026).
- **Differentiation (three open multilingual releases now covered in three weeks):** Sep 20
  `translatepsy-afrislm-offline-translation` = offline translation models on a laptop; Sep 25
  `mimo-v26-open-release-builders` = Chinese frontier release with a published RL loop; Oct 8 MORENA =
  a from-scratch African foundation model whose **tokenizer economics** are the story. No prior post
  covers MORENA, Vambo, or tokens-per-byte vocabulary cost (the only `tokenization` cover label in
  `assets/blog/` belongs to `swahili-nlp`, a classifier pipeline). Stated in the intro.
- Verified facts: base 1.408 bits/byte mean of 12, lowest of 26 models measured (Lugha-Llama-8B 1.423,
  gemma-3-12b-it 2.159); instruct 1.441; FLORES+ chrF++ En→5 African 45.8 vs MADLAD-400-3B 37.8 and
  Lugha-Llama-8B 36.8; 28 layers × 2048, GQA 16/4, SwiGLU 6144, RoPE θ=500,000, 4,096 context,
  65,536-entry vocab; 251.7B pretrain + 63B mid-train = 315B tokens, 12,661 A100 GPU-hours; mixture
  moved 24.8% → 39.1% → 50.2% African (14.8% → 31.0% → 41.6% machine-translated); 8 HF checkpoints
  (1.5B base/instruct, 0.5B mini, 0.2B nano, GGUF f16/Q8_0/Q4_K_M, plus a community MLX 4-bit quant).
- **Trap caught:** TechRadar quoted **1.408 bpb** but the same figure is the **base** checkpoint; the
  instruct card says **1.441**. Both are quoted with their checkpoint named — do not merge them.
- **Own measurement (the post's core contribution):** the released tokenizer.json (4.7 MB) run against
  GPT-4o `o200k_base` and GPT-4 `cl100k_base` on parallel Wikipedia extracts (Nairobi en/sw, Najeriya
  ha, Nàìjíríà yo, frozen as literals). MORENA vocab 65,536 / o200k 200,019 / cl100k 100,277.
  Penalty vs English — Swahili 1.03 / 1.33 / 1.87; Hausa 0.98 / 1.43 / 1.79; Yoruba 0.96 / 1.91 / 2.52;
  means 0.99x / 1.56x / 2.06x. Honest note in the post: MORENA is fractionally *worse* on English
  (0.232 vs 0.212 tpB) because its vocabulary is a quarter the size — the win is the flat penalty.
  Derived: a 4,096-token window holds ~17,067 bytes of Swahili under MORENA vs ~10,343 under cl100k.
  Block is deterministic (sha256 of stdout `1eba253c…` stable across runs).
- Sources (body-level): TechRadar 23 Sep 2026; Disrupt Africa 7 Oct 2026 (Misi quotes); HF model cards
  `vamboai/morena-1.5b-base` + `-1.5b-instruct` (raw README); HF collection `vamboai/morena`;
  Streamlinefeed 30 Sep 2026 (developer-reported-benchmark + machine-translation caveat); vambo.ai.
- Word count: **2,866 full / 2,500 code-excluded**, against siblings measured the same way
  (Sep 20 translatepsy 2,810/2,464; Sep 25 MiMo 2,713/2,588; Oct 1 WHO 3,255/2,676) ⇒ in band.
- Humanizer pass applied to prose only: prose em dashes 17 → 0; fragmented header at "How to apply
  this release" rewritten to two sentences. Verified afterwards: all 5 internal `/posts/` links and
  12 reference lines intact, every numeric token from the quoted stdout still present, code block
  re-run with byte-identical output, front matter untouched.
- Cover: new metaphor (continuous Swahili byte bar → 65,536 tokenizer gate → chunky tokens, beside
  comparative cost bars 0.99x/1.56x/2.06x and 12 language chips). No sibling cover uses a cost-bar
  comparison. `&`-escape check clean, XML valid, geometry check 0 off-canvas / 0 overlaps;
  `assets/img/cover-…webp` is a real 1200×630 WebP, 38.7 KB.
- Verification: `verify-post-code.py` — 1/1 block ran clean, stdout byte-identical to the quoted
  output. No `post_url` tags, no `cover:` key, no `.png` image paths, no `{{` Liquid hazards,
  `{% raw %}`/`{% endraw %}` balanced.
- Commit **cf11499** pushed. Actions run for that SHA: `in_progress` at +20s (recorded below).
- Reusable material banked in
  `~/.hermes/skills/creative/blog-drafting/references/tokenizer-cost-harness.md` (new).
- **Next session actions:**
  1. **Oct 9 = Lane B** (AI/ML/ML-engineering tutorial) — Oct 8 was Lane A, so the alternation resumes
     with B. Pick a technique not already covered; run the code and quote stdout verbatim.
  2. `.scheduled/` stays EMPTY — an empty queue is normal, not a gap.
  3. `tuesday-ai-update` owns **Oct 13**; do not stage or write a Tuesday post.
  4. If the MORENA theme recurs, reuse `references/tokenizer-cost-harness.md` instead of re-deriving
     the tokens-per-byte measurement.

**Post — 2026-10-09 — `load-test-latency-coordinated-omission`** (Friday, Lane B — AI/ML/ML-engineering tutorial)
- Written directly to `_posts/2026-10-09-load-test-latency-coordinated-omission.md` at
  `2026-10-09 00:00:00 +0300`. Slug verified unique (no prior slug contains `load-test` or `latency`);
  `.scheduled/` EMPTY (normal, not a gap). `git pull origin main` at 14:05 EAT found no staged file dated
  today; `git pull --rebase` before push was a no-op.
- Lane check: Oct 8 = Lane A (MORENA) ⇒ Oct 9 = Lane B, matching the previous note's own action list.
- Title: "Your Load Test Lied About the Tail: Coordinated Omission and the Utilization Budget Behind p99".
- Technique + own measurements (4 blocks, all executed, stdout byte-identical to what the post quotes):
  a closed-loop generator, an open-loop arrival stream and Tene's fill-in correction over one 500 ms freeze
  (raw p99 10.0 ms, max 507.5, 1 of 450 samples >100 ms; corrected p99 445.0 ms with n 450→490 and 33 >100 ms;
  naive "lagged" variant p50 510.0 ms with 370 >100 ms; open loop p99 500.0 ms with 164 of 450 (36%) >100 ms and
  a 40-arrival backlog draining in 2.0 s at 80% utilization). Then M/M/1 measured against the closed form
  (p99 9.28 / 15.47 / 23.26 / 47.08 / 92.22 service times at ρ = 0.50/0.70/0.80/0.90/0.95 versus
  ln(100)/(1−ρ) = 9.21/15.35/23.03/46.05/92.10, with the ρ=0.98 row failing honestly at a mean of 53.695 vs
  50.000), a 30×20,000-request replica study (p99 spread 1.57× at ρ=0.80, 2.37× at 0.90, 2.83× at 0.95),
  the SLO→utilization inversion (ρ ≤ 0.539 for a 10× p99, 0.770 for 20×, 0.908 for 50×) and the fan-out
  arithmetic (1 − 0.99^100 = 0.6340; 0.0001 per replica to hold 1% overall).
- Differentiation: no post in `_posts/` covers load-test methodology, coordinated omission, queueing theory or
  utilization ceilings (`load test` appeared once, inside `ml-cicd`; `queueing`, `little's law`, `coordinated
  omission`, `TTFT` at topic level: zero). Nearest siblings are retrieval evaluation
  (`rag-recall-at-k-denominator`) and serving architecture (`vllm-llm-serving`), both linked as related posts;
  the angle here is measurement rigour, not architecture.
- Sources (body-level): k6 "Open and closed models" + "Constant arrival rate" docs; Tene, ACM Queue 2013
  (URL cited though the page 403s to curl, cross-verified through the k6 docs, the Today Software Magazine
  write-up and the BTW paper); HdrHistogram README (`recordValueWithExpectedInterval()`); Friedrich/Wingerath/
  Ritter, BTW 2017 PDF (their 1,000 ops/s + 1 s hiccup Cassandra fixture, intended > open finding);
  Wikipedia M/M/1; TU/e lecture notes `h4.pdf` (sojourn exponential with parameter μ(1−ρ)); Dean & Barroso,
  CACM 2013 (63% fan-out); Google SRE ch.21 and ch.22; NVIDIA Perf Analyzer load-modes doc; NVIDIA NIM metrics;
  Anyscale serving metrics; vLLM metrics; DigitalOcean inference trilemma.
- Word count: **3,706 full / 2,712 code-excluded**, against Oct siblings measured the same way (Oct 5
  3,154/2,613; Oct 7 3,711/2,344; Oct 8 2,866/2,500; Oct 1 3,255/2,676) ⇒ at the live band top (~1.3% over
  Oct 1's 2,676, with 15 references and 3 tables). Trimmed twice: 4,060/3,066 → 3,838/2,844 → 3,706/2,712.
- Verification: `verify-post-code.py` — 4/4 blocks ran, each stdout byte-identical to the quoted ```text output
  (re-diffed programmatically after the prose trims). No `post_url` tags, no `cover:` key, no `.png` image paths,
  all 5 internal `/posts/` links resolve, no `{{` Liquid hazards.
- Cover: new metaphor (latency histogram whose tail bars are dashed red outlines, a "p99 cut" divider, and two
  generator panels contrasting one request in flight with a six-deep queue). Checked against the full 1,439-line
  cover-label dump: no sibling uses a histogram, a queue or a p99 motif. XML valid, `&`-escape clean, 18 text
  boxes with 0 overlaps and 0 off-canvas elements; `assets/img/cover-…webp` is a real 1200×630 VP8 WebP, 25.3 KB.
- Commit **20705b2** pushed. Actions run for that SHA: `completed success` (no cancellation this run). Live
  permalink https://ml.co.ke/posts/load-test-latency-coordinated-omission/ returned HTTP 200 on the first attempt;
  cover WebP 200; homepage lists the slug.
- Reusable material banked in
  `~/.hermes/skills/creative/blog-drafting/references/load-test-latency-harness.md` (new).
- **Next session actions:**
  1. **Oct 10 = Lane A** (positive AI story, ≤21 days old, 2+ body-level sources, non-Western preferred).
  2. `.scheduled/` stays EMPTY — an empty queue is normal, not a gap.
  3. `tuesday-ai-update` owns **Oct 13**; do not stage or write a Tuesday post.
  4. If a latency/SLO theme recurs, reuse the fixture, the correction function and the utilization tables in
     `references/load-test-latency-harness.md` instead of re-running the twelve-second 2M-arrival table.

**Post — 2026-10-10 — `nigeria-maternal-health-multiplier`** (Saturday, Lane A — positive AI story)
- Written directly to `_posts/2026-10-10-nigeria-maternal-health-multiplier.md` at
  `2026-10-10 00:00:00 +0300`. Slug verified unique (`grep -xF` on the slug list returned nothing;
  no prior slug contains `maternal` or `multiplier`). `.scheduled/` EMPTY — `git pull origin main` at
  14:05 EAT found no staged file dated today, and no file is orphaned.
- Lane check: Oct 8 = Lane A (MORENA), Oct 9 = Lane B (load test) ⇒ Oct 10 = Lane A, matching the
  previous note's own action list. Saturday is not the Tuesday-owned day; no collision with
  `tuesday-ai-update` (next owned day **Oct 13**).
- Title: "The Bottleneck Is Adoption, Not Innovation: Reading Nigeria's AI Maternal Health Multiplier".
- Story: on **22 Sep 2026** the Gates Foundation and MTN Group Foundation announced the **Nigeria
  Maternal Health Multiplier** at Semafor's Next 3 Billion event on the sidelines of UNGA 81 —
  ~US$25M anchor over four years (2026-2030, direct + in-kind) against three 2030 targets: 500,000
  women, 5,000 frontline health workers, 500 primary health care facilities. Three components:
  AI-enabled phone-based decision support, affordable smartphones/data, facility connectivity.
  First market Nigeria; complements MAMII (launched Nov 2024, Gates-funded, midwifery-led, 33 states,
  172 LGAs, ~2.9M women in scope, under independent LSTM evaluation).
- Why it is Lane A (positive + non-Western): a concrete, funded African digital-health deployment with
  named ministers and a telco at the table, verified against four independent outlets; the post's
  angle is that two of the three components are distribution and civil works, not a model.
- Differentiation: nearest siblings are `ai-primary-care-class-iib-ce` (Sep 18 — CE-mark/regulatory
  threshold arithmetic) and `goalkeepers-2026-ai-equity-pledge` (Sep 23 — Gates $1B equity pledge).
  Neither covers maternal health, a telco-delivered deployment, or service-delivery targets; both are
  linked as related posts. Also linked: `who-prequalification-cad-tb-ai-screening`,
  `probability-calibration-risk-scores`, `ai-african-healthcare`. `grep -ril maternal _posts/`
  returned only incidental mentions in five posts, none on this topic.
- Sources (all body-level, not snippets): Gates Foundation release (22 Sep 2026 — targets, components,
  Tijani/Pate/Mupita/Suzman quotes); MTN Group release (23 Sep dateline); Fortune (four-year, $25M,
  three-part structure, 59% ANC figure); Punch Healthwise (Sep 23, $25m framing, minister quotes);
  Business AM Live (UNGA 81 sidelines); BBC (29% of 2023 global maternal deaths, ~75,000/year, one
  death every seven minutes, one in 100 lifetime risk, 121,000 midwives for 218M, 5% health budget vs
  15% Abuja target); WHO 2016 ANC guideline (minimum eight contacts); WHO 2019 digital-interventions
  guideline ("not a substitute for functioning health systems"); GSMA Mobile Economy Africa 2026
  (63% usage gap, ~1bn people); Vatsa et al., PLOS Medicine cluster RCT via PMC11835334 (40 facilities,
  8 counties, 6,139 participants, per-domain ITT indices, 74c per participant, self-reported outcomes,
  not powered for health outcomes); Munishi et al., PLOS Glob Public Health 2023 (989 referrals,
  69.9% community transport, $170.40 vs $472 per completed referral); Shayo et al., BMJ Open 2024
  (dispatch centre, facility pre-notification, reimbursement); Nigeria Health Watch, Pharmacy News
  Nigeria, Federal Ministry of Health (14 Sep 2026 incentives), LSTM evaluation page for MAMII.
- Attribution discipline applied: the release's "250 times higher than Western Europe" is an
  attributed *lifetime-risk* framing, explicitly labelled as the announcement's own and paired with
  Nigeria's MMR (>1,000 per 100,000, WHO Africa "extremely high" band) when a rate is needed.
- Own measurements (2 blocks, both executed, stdout byte-identical to the quoted ```text output
  verified with the repo's code verifier): target arithmetic (100 women per worker, 1,000 per
  facility, 0.10 facilities per worker, $50.00 per woman, $12.50 per woman-year, and $50.00/$62.50/
  $83.33/$125.00 per woman at 100/80/60/40% realised reach against a 67.6x-168.9x PROMPTS 74c
  multiple); alert-load and precision arithmetic (4,000 contacts per worker-year, 14.29 per day, a
  35.0% escalation ceiling inside a 5/day action budget, and PPV of 26.9%/15.5%/8.4% at 90/90/80%
  specificity against 2% prevalence — 3.7 to 15.0 alerts per true case).
- Word count: **3,187 full / 2,840 code-excluded**, measured the same way against the Oct siblings
  (Oct 1 3,255/2,676; Oct 3 3,183/2,643; Oct 5 3,154/2,613; Oct 8 2,866/2,500) ⇒ inside the live
  full-body band and ~5% over the code-excluded top, with 16 references and 3 tables. Trimmed twice:
  3,796/3,449 → 3,220/2,873 → 3,187/2,840 (cut meta sentences, compressed reference descriptions,
  removed one duplicated m-mama quote).
- Verification: `verify-post-code.py` — 2/2 blocks ran, quoted output matches (re-checked after the
  trims). No `{% post_url %}` tags, no `cover:` key, no `.png` image paths, all 5 internal `/posts/`
  links resolve, no `{{` Liquid hazards.
- Cover: new metaphor (a phone handset with a two-way helpdesk screen at the centre of three link
  paths into stacked participant cards for mothers / frontline workers / facilities, each tagged with
  the delay it attacks, plus a mast with signal arcs and a struck-through "one-way broadcast" arrow
  replaced by a "two-way helpdesk" one). Checked against the cover-label dump: no sibling uses a
  handset hub, link fan or delay tags. XML well-formed, `&`-escape clean, 21 text boxes with 0
  off-canvas elements, rendered-pixel spot checks confirm all three card fills, the screen and the
  mast arcs; `assets/img/cover-nigeria-maternal-health-multiplier.webp` is a real 1200x630 VP8 WebP,
  35.3 KB.
- Commit **1944e48** pushed. Actions run for that SHA: `completed success` (no cancellation this run).
  Live permalink https://ml.co.ke/posts/nigeria-maternal-health-multiplier/ returned HTTP 200 on the
  second attempt (first was the normal 404 propagation window); cover WebP 200; homepage lists the slug.
- Reusable material banked in
  `~/.hermes/skills/creative/blog-drafting/references/maternal-health-digital-ai-bank.md` (new).
- **Next session actions:**
  1. **Oct 11 = Lane B** (AI/ML/ML-engineering tutorial) — Oct 10 was Lane A, so the alternation resumes
     with B. Pick a technique not already covered; run the code and quote stdout verbatim.
  2. `.scheduled/` stays EMPTY — an empty queue is normal, not a gap.
  3. `tuesday-ai-update` owns **Oct 13**; do not stage or write a Tuesday post.
  4. If an African digital-health theme recurs, reuse the verified PROMPTS/m-mama/ANC/GSMA figures and
     the maternal-burden anchors in `references/maternal-health-digital-ai-bank.md` instead of
     re-fetching the PLOS RCT or the Gates release.

## Publishing note — Lane B tutorial, Oct 11 2026

- Slug: `2026-10-11-pii-redaction-recall-and-reversible-pseudonyms.md` (Lane B, AI/ML engineering tutorial).
  Oct 10 was Lane A, so the alternation resumed with B as the Oct 10 note predicted.
- Topic: two measured halves of a PII redaction pipeline — detection (per-type span-level recall on a
  labelled fixture) and transformation (offset-safe masking, then two audits of what a "de-identified"
  release actually protects). Chosen because a `grep -ril "redact|pseudonymis|anonymis|PII"` sweep
  returned only incidental mentions in fourteen security posts and no heading-level coverage anywhere:
  it is the corpus-hygiene slot nobody had written. Related-post differentiation stated in the intro
  against `minhash-lsh-corpus-dedup` (corpus filter), `ml-secrets-management` (credential vault) and
  `rag-recall-at-k-denominator` (metric denominators).
- Own measurements (2 blocks, both stdlib-only, both re-run through the post's fences with stdout
  diffed byte-for-byte against the quoted output — PASS on both):
  1. Detection and masking on a 15-record / 13-span fixture (7 phone layouts, 2 traps). Day-one
     regexes: recall 0.385, precision 0.625, 8 of 13 spans missed, 3 false positives. Validators
     (Luhn, Kenyan MSISDN prefix+length, digit-run boundary, spelled-out-email recogniser): 13 of 13,
     0 false positives. Forward masking damaged 11 of 15 records and left 8 labelled spans in the
     output (`Card <C<PHONE>ed KES 2,300.`); end-backwards with merged spans damaged 0 and left 0.
  2. Reversibility and uniqueness: a 200,000-value candidate register reversed 24 of 24 subject IDs
     from a plain SHA-256 release and 0 of 24 from an HMAC release; keyed tokens keep 25 same-subject
     event pairs joinable where per-event surrogates keep 0; uniqueness on (county, sex, DOB) is 98.4%
     at 5,000 rows, 25.3% at 500,000 rows, and 3.2% at 5,000 rows with a year-level birthday.
  **Timing caveat:** the sha256 sweep printed only a conservative verdict line, because
  `check-quoted-output.py` needs byte-identical stdout and the laptop rate moved 2x between runs
  (749,029 to 1,500,479 sha256/s, best of three passes per run). The spread is stated in the post's
  prose, not in the block. Reuse that pattern for any timing claim: measure in the block, print a
  bound, quote the spread in prose.
- Verified anchors (all body-level, not snippets): PIIBench arXiv:2604.15776 (10 corpora, 2,369,883
  sequences, 3.35M mentions, 48 types, all 8 systems span F1 < 0.14, best Presidio 0.1385 with zero
  recall on most types); Mind the Gap arXiv:2609.03464 (7 shift categories, encoder vs rule-based vs
  LLM failure modes); RECAP arXiv:2510.07551 (weighted recall 0.605 vs 0.362 NER vs 0.437 zero-shot
  LLM, 300+ types, 13 locales); Presidio `docs/supported_entities.md` (per-entity methods, checksums
  and RFC-822 validation, credit card 12-19 digits); NIST SP 800-122 §4.2.3-4.2.4 fetched as PDF and
  read with `pdftotext -layout` (de-identified vs anonymized, hashing, the separate-system condition,
  the HIPAA footnote on codes derived from the PII itself); Kenya Data Protection Act Cap. 411C s.2
  definitions of anonymisation and pseudonymisation plus s.4 territorial scope; GDPR Recital 26;
  Sweeney 2000 (87% = 216M of 248M on ZIP+gender+DOB; 53% city, 18% county) and Golle 2006, which
  disagrees on the same census data (61%/63%) — both quoted, which is the post's honesty anchor.
- Cover: new metaphor (a support note with mask blocks and two traps left alone, an offset ruler whose
  forward-splice panel shows `<C<PHONE>ed` in red against the end-backwards `charged` in green, and a
  release column of hash tokens with a magnifier over one). Checked against the cover-label dump: no
  sibling uses masks, a ruler or a hash column. XML well-formed, `&`-escape clean (only intended
  `&lt;`/`&gt;` entities, confirmed with the lookahead regex), rendered-pixel spot checks find all five
  accent colours, `assets/img/cover-pii-redaction-recall-and-reversible-pseudonyms.webp` is a real
  1200x630 VP8 WebP, 47.6 KB.
- Word count: **4,120 full / 2,592 code-excluded**. Code-excluded sits inside the live sibling band
  (Oct 9 2,712; Oct 2 2,446; Oct 4 2,356) and the newest Lane B sibling's prose body is 2,712 against
  this post's 2,592. Full-body is 5.6% over the top sibling (Oct 2 3,902) because this post carries
  two runnable harnesses (code+quoted output 1,520 tokens against Oct 2's 1,456 and Oct 9's 994) — in
  band on the code-excluded axis and marginally over on the full-body axis, trimmed twice from
  4,425/2,897.
- Verification: no `{% post_url %}` tags, no `cover:` key, no `.png` image paths, all five internal
  `/posts/` links resolve, `check-prose-style.py` PASS (0 prose em dashes, 0 title-case headings,
  0 emoji), quoted output byte-identical to stdout for both blocks.
- Commit **ebfbd35** pushed; Actions run for that SHA `completed success` (no cancellation this run).
  Live permalink returned HTTP 200 on the third attempt (first two were the normal propagation
  window), cover WebP 200, homepage lists the slug.
- **Next session actions:**
  1. **Oct 12 = Lane A** (positive AI story, <=21 days old, 2+ body-level sources). Oct 11 was Lane B,
     so the alternation resumes with A.
  2. `.scheduled/` stays EMPTY — an empty queue is normal, not a gap.
  3. `tuesday-ai-update` owns **Oct 13**; do not stage or write a Tuesday post.
  4. If a data-privacy or data-quality theme recurs, reuse the fixture shape, the Luhn/MSISDN/boundary
     validators and the two audits from this post's blocks rather than re-deriving them, and remember
     the timing-claim pattern above.

## Publishing note — 2026-10-12 (Monday)

- **Slug:** `2026-10-12-africa-outbreak-early-warning-network` — "Africa's Outbreak Radar Reached 44 of
  47 States: Reading What the Expansion Buys". **Lane A** (positive AI story). Oct 11 was Lane B, so the
  alternation resumed with A as planned.
- **Story:** WHO AFRO's October 2026 *Health Emergency Intelligence and Surveillance* report (EIOS at 44
  of 47 Member States; speech-to-text radio mining and machine-learning signal classification added;
  126 signals in 2025, median one day detection-to-verification, ~74% of outbreaks detected within seven
  days) read against the peer-reviewed 2025 evaluation it inherited, plus the political layer (New York
  Call to Action, 25 Sep 2026; PDX launched March 2026; Voyage Sante+; Bangui Communiqué; 10-country MoU
  signed Aug 2026 at the 76th Regional Committee).
- Why this angle and not the announcement: a `grep` sweep of `_posts/` found no heading-level coverage of
  epidemic intelligence, event-based surveillance or signal detection anywhere in the corpus. Nearest
  siblings differentiate in the intro — `who-prequalification-cad-tb-ai-screening` (Oct 1, procurement
  gate), `nigeria-maternal-health-multiplier` (Oct 10, alert load and PPV for frontline CDS),
  `ai-primary-care-class-iib-ce` (Sep 18, regulatory mark). This post's measured axis is different: the
  two-denominator problem (a signal existing at all versus arriving before the notification), the
  timeliness tail, and crude-versus-adjusted source effects.
- **Own measurements (2 blocks, both stdlib-only, both re-run through the post's fences with stdout
  diffed byte-for-byte against the quoted output — PASS on both):**
  1. Rebuilt the evaluation's yearly table from its raw counts: per-year detection proportion,
     sensitivity and harmonic mean, plus totals. Reproduces the published 81.0% / 47.4% / 59.8% exactly;
     two per-year harmonic cells land 0.1 point off the paper's table (2018 55.8 vs 55.7, 2021 61.3 vs
     61.4) because the paper rounds inputs first — that discrepancy is stated in the post rather than
     hidden. Headline trend: detection proportion +11.8 points 2018-2023, sensitivity +3.2.
  2. Crude early-detection rate per source type from the paper's Table 2 counts: Webnews 66.9%, Medical
     50.3%, NGO 55.6%, Radio/TV 77.8% (n=9), Social media 35.7%, all 58.5%. Used to make the crude-versus-
     adjusted point (social media crude worst, adjusted AOR 3.45) and the nine-event-cell warning.
- Verified anchors (body-level, not snippets): WHO AFRO *Health Emergency Intelligence and Surveillance —
  quarter three report 2026* (all eight report figures on its own key-message list); WHO AFRO *Public
  health intelligence 2026*; Williams GS, Koua EL et al., *BMC Public Health* 25:857 (2025) read from
  PMC11877865 (646 events; 306/217/123; detection proportion, sensitivity, harmonic mean; Table 2 source
  and language mix; Table 3 median 0 days with IQR −4 to +5 and the per-hazard IQRs; Table 4 adjusted ORs
  1.76 / 3.45 / 0.57 / 2.73 / 2.35); Medialdea Carrera R et al., *BMC Proceedings* (PMC12442272) for
  >100 Member States, ~4,500 trained, ~50% first-detected; WHO AFRO news item on the 25 Sep 2026 UNGA
  dialogue; WHO EIOS initiative page; Streamline's 12 Oct 2026 read (the source that states explicitly
  the report's figures do not isolate the effect of machine learning) and The Peninsula (27 Sep 2026) as
  the curl-friendly second passes for the PDX/Call-to-Action claims.
- **Cover:** new metaphor, checked against the full label dump — no sibling uses a member-state tile grid,
  a radio-to-text chain or a detection clock. 47 tiles (44 lit, 3 dashed red), mast plus waveform into
  transcribed text lines, and a timeline axis from day −6 to +14 with the median marker at 0, the IQR bar
  −4 to +5 and a hatched region past day 7. XML well-formed, `&`-escape clean (no entities needed),
  rendered-pixel spot check finds all five accent colours, `assets/img/cover-africa-outbreak-early-warning-network.webp`
  is a real 1200x630 VP8 WebP, 48.6 KB.
- **Word count: 3,113 full / 2,780 code-excluded** — inside the Lane A sibling band on both axes
  (full: Oct 5 3,154 / Oct 10 3,137; code-excluded: Oct 10 2,790 / Oct 5 2,613). Trimmed once from
  3,175 / 2,842 by cutting meta sentences and payoff clauses, keeping every figure.
- **Verification:** no `{% post_url %}` tags, no `cover:` key, no `.png` image paths, all five internal
  `/posts/` links resolve, `check-prose-style.py` PASS (0 prose em dashes, 0 title-case headings, 0
  emoji), `verify-post-code.py` all blocks ran, `check-quoted-output.py` reports the known false negative
  on `text`-tagged fences so the pairing check was run inline instead: 2/2 blocks match stdout
  byte-for-byte and every prose figure in each block's section appears in that block's stdout.
- Commit **53892e7** pushed; Actions run for that SHA `completed success` (no cancellation this run).
  Live permalink HTTP 200 on the fourth attempt (~60s propagation), cover WebP 200.
- **Next session actions:**
  1. **Oct 13 is a TUESDAY** — `tuesday-ai-update` owns it. Do not write or stage a post for Oct 13.
  2. **Oct 14 = Lane B** (tutorial: runnable code, quoted stdout), then alternate. Lane A siblings run
     3,113-3,154 full / 2,613-2,790 code-excluded.
  3. `.scheduled/` stays EMPTY — an empty queue is normal, not a gap.
  4. Reusable for any future surveillance, monitoring or alerting post: the reproduction block in this
     post (per-year rate table from raw counts) and the crude-versus-adjusted source block are generic
     shapes, and the reference set above covers event-based surveillance without re-fetching WHO AFRO.

## Publishing note — 2026-10-14 (Wednesday, Lane B tutorial)

- **Slug:** `2026-10-14-filtered-vector-search-pool-sizing` — "Your WHERE Clause Ate the Recall:
  Sizing the Candidate Pool Behind Filtered Vector Search". **Lane B** (tutorial, 4 runnable blocks,
  seeded numpy, stdout verified). Oct 12 was Lane A and Oct 13 is the Tuesday cron, so the
  alternation resumed with B.
- **Technique:** the filter/index interaction in filtered vector search. A vector index ranks
  candidates by distance only; a predicate applied afterwards keeps a hypergeometric $m \cdot s$ of
  them. The post measures the collapse, derives the pool size that fixes it, and derives the
  selectivity at which an exact scan of the matching rows is the cheaper plan.
- **Differentiation (checked before writing):** a `grep` sweep found zero heading-level coverage of
  ANN index mechanics anywhere in `_posts/` (`hnsw` appeared once, in passing, in the Sep 24
  embedding-compression post; `ivf`, `ef_search`, `tombstone`, `approximate nearest` never).
  Nearest siblings are differentiated in the intro: `rag-recall-at-k-denominator` (Sep 19, the
  metric's denominator), `embedding-compression-audit` (Sep 24, recall under bit packing).
- **Sources (body-level, not snippets):** pgvector README (the `ef_search 40` / 10% / "only 4 rows"
  quote, iterative index scans, `max_scan_tuples`); AWS Database Blog pgvector 0.8.0 on Aurora
  ("overfiltering", "might return fewer results than expected, or even none at all"); Patel et al.,
  ACORN, SIGMOD 2024, arXiv 2403.04871 (pre-filter $O(sN+k)$ at perfect recall vs post-filter
  $O(\log n + k/s)$ and the $O(n)$ worst case, predicate clustering, `s_min` pre-filter fallback);
  Gollapudi et al., Filtered-DiskANN, WWW 2023 (PDF fetched, abstract read); Shi/Cai/Zheng,
  *FANNS: A Unified Benchmark*, arXiv 2509.07789 (filter-then-search recommendation for very low
  selectivity); Amanbayev/Tsan/Dang/Rusu, *Filtered ANN in Vector Databases*, arXiv 2602.11443
  (Global-Local Selectivity, the suboptimal-plan finding, IVFFlat-vs-HNSW at low selectivity,
  guidelines 1/3/6/8); Milvus *Filtered Search* docs (iterative filtering).
- **Own measurements (4 blocks, all stdlib+numpy, every block re-run from the post's own fences in a
  fresh interpreter):**
  1. 50,000 unit vectors, 64 dims, 300 queries, six tenants from 50% to 1%: recall@10, rows returned
     and empty-result rate at pools of 40/100/400/1000. A 1% tenant returns 0.43 rows at `m=40` with
     65% of queries empty; the 10% case reproduces the vendor's "4 rows".
  2. Hypergeometric pool sizing (bisection over $P(X \ge k)$, log-gamma binomials): 95% pools per
     selectivity, measured recall 0.990-0.995, multiplier over $k/s$ of 1.55-1.56 at $k=10$ falling
     to 1.15 at $k=100$, and the crossover $s^{*} = \sqrt{k/N}$ = 1.4142% against 1.7889% with the
     95% pool. Measured crossover sits between the 1.0% and 2.0% rows.
  3. Correlated filter: the same 500 rows pushed within ~10 degrees of one topic direction (mean
     cosine 0.98). Recovery needs a pool of ~17,283 rows (35% of the index) versus 500 rows for an
     exact scan; local-prevalence/selectivity falls from 0.94 to 0.22.
  4. A `choose_plan()` helper printing the recommendation for 5 (rows, k, selectivity) triples,
     including two at 5M rows.
- **Verification:** no `{% post_url %}` tags, no `cover:` key, no `.png` paths, all three internal
  `/posts/` links resolve. `check-prose-style.py` PASS (0 prose em dashes, 0 title-case headings,
  0 emoji). `verify-post-code.py` all 4 blocks ran. Every block's stdout is byte-identical across
  repeat runs (md5 compared twice; no timings printed, so re-quoting is safe). The Sep-20 pairing
  script would report its known false negative here (no `text` fences), so the figure check was run
  instead: 78 quoted figures asserted against fresh stdout of their own block, 4/4 blocks OK.
- **Word count: 4,214 full / 2,878 code-excluded** against Lane B siblings 3,706-4,120 full /
  2,344-2,712 code-excluded (Oct 11 4,120/2,592; Oct 9 3,706/2,712; Oct 7 3,711/2,344). 2.3% over
  on the full axis; 6% over on code-excluded after two trim passes (4 code blocks, 5 tables and 7
  references push the token count that the metric still counts), accepted on the Sep 4 quote-density
  precedent and recorded here rather than trimmed further.
- **Cover:** new metaphor, checked against the full label dump (112 covers): a hopper of candidate
  dots falling through a mesh stamped `WHERE tenant = F`, a thin trickle of survivors below, and a
  tight purple blob of the filtered rows far from the query star on the right (`local prevalence /
  selectivity = 0.22`). No sibling uses a mesh, a funnel or a candidate-pool metaphor
  (`sieve`/`funnel`/`mesh` = 0 hits). `&`-escape clean, XML well-formed, rendered-pixel spot check
  finds all five accent colours in their regions, `assets/img/cover-filtered-vector-search-pool-sizing.webp`
  is a real 1200x630 VP8 WebP, 41 KB.
- Commit **90839a2** pushed with `GIT_SSH_COMMAND="ssh -o HostName=ssh.github.com -p 443"` — port 22
  to github.com times out on this host right now (verified: `ssh -T git@github.com` times out,
  `ssh -T -p 443 git@ssh.github.com` authenticates as BongweKE), and there is no `~/.ssh/config`.
  Actions run for that SHA was `in_progress` at +20s.
- **Next session actions:**
  1. **Oct 15 = Lane A** (positive AI story, 2+ body-level sources), then alternate.
  2. `.scheduled/` stays EMPTY — an empty queue is normal, not a gap.
  3. If port 22 is still blocked for git, reuse the 443 SSH command above rather than retrying
     `git pull` on 22.
  4. Reusable for any future retrieval/indexing post: the hypergeometric `min_pool`/`p_min` pair, the
     local-prevalence-divided-by-selectivity diagnostic and the `choose_plan` helper are generic
     shapes, and the reference set above covers filtered ANN without re-fetching the papers.

## Publishing note — 2026-10-15 (Thursday, Lane A positive AI story)

- **Post:** `2026-10-15-tanzania-retina-screening-trial.md` — "The Model Was Not the Intervention:
  Reading Tanzania's Retina Screening Trial". Cover: `/assets/img/cover-tanzania-retina-screening-trial.webp`
  (source `assets/blog/cover-tanzania-retina-screening-trial.svg`).
- **Lane choice:** Oct 14 was Lane B, so today alternated to Lane A. `.scheduled/` was empty.
- **Story:** AI-supported diabetic retinopathy screening randomised controlled trial across 24 hospitals
  in Tanzania (*The Lancet Global Health*, 13 Oct 2026). Attendance at the central eye clinic within
  8 weeks among participants with true referable retinopathy rose from 18.2% (85/467) to 35.9% (157/437),
  OR 2.52 (1.86–3.42); time to presentation 10.9 vs 36.9 days.
- **Angle / differentiation:** the primary endpoint was a *pathway* metric (attendance), not model accuracy;
  the randomised contrast bundles an immediate result + automated triage + face-to-face counselling in the
  photography room; the control arm landed at 18.2% against a design assumption of 42%, and the AI arm's
  35.9% still sat below the 56% the trial was powered to detect. Stated explicitly in the intro against the
  Oct 1 WHO-PQ post (procurement gate), Oct 10 Nigeria maternal post (adoption arithmetic) and Oct 12
  outbreak post (coverage vs earliness). Overlap check: `retinopathy` appeared only in passing in
  `african-ai-landscape` and `constrained-environment-ai` (mDROID); zero heading-level coverage.
- **Sources (body-level):** Lancet Global Health article via ScienceDirect (Table 2 outcomes, Table 3
  diagnostic performance, statistical-analysis and procedures sections, fetched through `r.jina.ai`);
  LSHTM news release (via `r.jina.ai`); Medical Xpress write-up (full body); BMJ Open 2024;14:e075055
  design paper (PMC10824006) for the primary-outcome definition, the 42%/33% powering assumptions and the
  "not powered for treatment uptake or visual outcomes" limitation; ISRCTN18317152.
- **Fetch notes:** LSHTM direct = HTTP 403 and ScienceDirect direct = HTTP 403 (both fine via `r.jina.ai`);
  Diabetes Care 49(8):1451 and PubMed 42267948 are JS-gated. Treatment of the Diabetes Care head-to-head
  evaluation is **URL-citation only** — no figure from that paper is quoted in the post body.
- **Own measurements (2 blocks, stdlib only, each re-run from the post's own fences in a fresh interpreter):**
  1. Design arithmetic: 263 per group needed for the outcome comparison; 266 referable / 0.225 prevalence
     gives 1,183 per arm / 2,366 total against the published 2,364 (rounding only). Prints the observed
     18.2% control against the assumed 42%, and 35.9% against the 56% design target.
  2. Constant-hazard fit to the four published attendance points: AI 5.41%/week (weeks 1–8) then 3.05%/week
     (weeks 9–16); standard 2.48% then 1.67%; hazard ratio 2.18 then 1.83; 91.8% of the AI arm's eventual
     16-week attendance arrived inside 8 weeks. Labelled in-post as a fit to four aggregate points, not a
     reanalysis.
- **Verification:** no `{% post_url %}` tags, no `cover:` key, no `.png` paths, all four internal `/posts/`
  links resolve. `check-prose-style.py` PASS (0 prose em dashes, 0 title-case headings, 0 emoji).
  `verify-post-code.py` both blocks ran. Both `text`-tagged output fences paired inline against fresh stdout
  byte-for-byte, 2/2 blocks; md5 identical across repeat runs (`99569e45…`, `3acf9fe1…`), no timings printed
  so re-quoting is safe.
- **Word count: 2,967 full / 2,692 code-excluded** against Lane A siblings 2,866–3,183 full / 2,500–2,790
  code-excluded (Oct 12 3,113/2,780; Oct 10 3,137/2,790; Oct 8 2,866/2,500; Oct 3 3,183/2,643). In band on
  both axes after one word removed; no trim pass needed.
- **Cover:** new metaphor checked against the 113-cover label dump — a retina (fundus) with vessel branches,
  optic disc and lesion dots at left, a purple SELENA+ "offline, about 30 seconds" tag, and two diverging
  pathways: cyan straight to 10·9 days / 35·9%, dashed yellow looping out to 36·9 days / 18·2% with the
  label "design assumed a 42% baseline". No sibling uses an eye/fundus/vessel metaphor
  (`retina`/`fundus`/`vessel`/`eye` = 0 hits in the dump). `&`-escape clean, XML well-formed; the WebP is a
  real 1200×630 VP8 file, 35 KB.
- Commit **7739c8b** pushed with `GIT_SSH_COMMAND="ssh -o HostName=ssh.github.com -p 443"` — port 22 to
  github.com still times out on this host.
- **Next session actions:**
  1. **Oct 16 = Lane B** (AI/ML/ML-engineering tutorial with runnable code and quoted stdout), then alternate.
  2. `.scheduled/` stays EMPTY — an empty queue is normal, not a gap.
  3. Port 22 for github.com is still filtered; reuse the 443 SSH command above rather than retrying `git pull`.
  4. Reusable for future clinical-validation/trial posts: the two-proportion sample-size identity
     (per-group n → ÷ assumed prevalence → recruitment total) and the constant-hazard conversion-rate fit on
     an 8-week/16-week attendance pair are generic shapes, and the source set above covers this trial without
     re-fetching.

## Publishing note — 2026-10-17 (Saturday, Lane A positive AI story)

- **Post:** `2026-10-17-morocco-darija-speech-stack.md` — "Same Script, Fifty-One Answers:
  What Morocco's Open Darija Release Actually Solves". Cover: `/assets/img/cover-morocco-darija-speech-stack.webp`
  (source `assets/blog/cover-morocco-darija-speech-stack.svg`, 1200x630 VP8, 25.8 KB).
- **Lane choice:** Oct 16 was Lane B (`annotator-agreement-before-you-train`), so today alternated to
  Lane A. `.scheduled/` was EMPTY, which is normal, not a gap.
- **Story:** Morocco's Ministry of Digital Transition and Administrative Reform released, on Tuesday
  29 September 2026, two open-source tools built with Mistral: `mistralai/LIDstral-Arabic` (51-class
  Arabic-script language/dialect classifier: fastText OVA + 64-unit LayerNorm MLP over 144 features +
  per-class isotonic; Darija F1 88.67 vs 72.65 LahjatBERT ALDi CL, 71.28 GlotLID v3; 84,870 eval
  examples) and `mistralai/Voxtral-Mini-4B-Realtime-Arabic` (~4.4B BF16 streaming ASR, CER 8.82% at
  480 ms over seven Arabic benchmarks, offline sibling 7.91%, ISMA + "Darija in the Wild" co-developed
  with MTNRA, `normalization.py` published). Both Apache 2.0.
- **Angle / differentiation:** not another "open multilingual text release" (Oct 8 MORENA, TranslatePsy)
  and not a corpus post (Oct 3 sign language) — this one is audio-in and the contribution is the
  *evaluation frame*: dialect ID as a pre-ASR routing gate, the CER normaliser as the number that makes
  CER comparable, and the always-51-classes limitation as the argument for abstention. The shipped
  `classify.py` also carries a hand-built Saudi-vs-Gulf margin feature, which is quoted in-post.
- **Sources (body-level):** HF model cards for both checkpoints (full README, fetched with curl; card
  YAML parsed for the 46 language codes / 16 Arabic varieties); Morocco World News (Sep 29); TechReview
  Africa (Sep 29); Ecofin Agency (Oct 1 — release date, "potential integration avenues rather than
  large-scale operational deployments" caveat, Apache 2.0 lineage); OrcaRouter teardown (vendor-claim
  audit, no independent evaluation, BF16 only); iAfrica (partnership context).
- **Own measurement (this is the differentiator):** downloaded the full 1.07 GB fastText bundle plus the
  62 KB MLP and 21 KB isotonic pickle, built a Python 3.12 venv (`fasttext-wheel==0.9.2`,
  `numpy==1.26.4`, `scikit-learn==1.4.0`, `torch 2.6.0+cpu`), and ran 10 hand-labelled probes through
  `ArabicLID.predict`. Results: 8/10 exact label matches. Darija card example → Morocco 0.952 (card's
  illustrative value 0.9523); MSA 0.730 and 0.698; Egypt 0.859; Saudi_Arabia 0.440 (lowest in-scope,
  the confusion the hard-coded feature targets); Persian 0.980; Urdu 0.993; Swahili 0.949; out-of-scope
  inputs: English → Sindhi 0.889, Latin-script Darija → Wolof 0.146. Two repeat runs byte-identical
  (`md5 b048df7e87ca90c255ab0b9a078758f7`), no timings printed, so every quoted figure is re-checkable.
  CLI path also re-run verbatim from the published bash fence (`classify.py --text ...` → Morocco 0.9466).
- **Verification:** no `{% post_url %}` tags, no `cover:` key, no `.png` paths, all five internal
  `/posts/` links resolve. `check-prose-style.py` PASS (0 prose em dashes, 0 title-case headings,
  0 emoji). `verify-post-code.py` reports "No python blocks" (the post ships a bash fence plus a results
  table, so no python fence to execute). All 28 confidence figures and 10 returned labels in the results
  table were asserted against the saved probe stdout: 0 missing.
- **Word count: 3,154 full / 3,060 code-excluded** against Lane A siblings 2,866-3,183 full /
  2,500-2,790 code-excluded (Oct 15 2,966/2,691; Oct 12 3,113/2,780; Oct 10 3,137/2,790; Oct 8
  2,866/2,500). Full-body is in band; code-excluded runs ~10% over the sibling top because the 10-row
  probe table counts as prose. Accepted on the precedent of the Sep 14 citation-dense post; trimmed
  ~350 words across four passes to get there.
- **Cover:** new metaphor checked against the cover label dump — a classifier "rack" of eight labelled
  slots (Morocco lit at 0.95, Algeria/Tunisia/MSA/Egypt/Urdu/Persian/Sudan dim), four input tokens
  converging on it, and a streaming ASR panel with a waveform, a "480 ms delay" tag and the four real
  numbers (Darija F1 88.67 / baseline 72.65, CER 8.82 / 7.91). No sibling uses a rack/slot/switchboard
  metaphor. XML well-formed, `&`-escape clean, WebP verified as 1200x630 VP8.
- Commit **0d646f3** pushed with `GIT_SSH_COMMAND="ssh -o HostName=ssh.github.com -p 443"`; port 22 to
  github.com still times out on this host, and `git pull` showed a remote commit (`fa16a72`) that the
  rebase absorbed cleanly.
- **Next session actions:**
  1. **Oct 18 = Lane B** (AI/ML/ML-engineering tutorial with runnable code and quoted stdout).
  2. `.scheduled/` stays EMPTY; that is normal.
  3. **Oct 16's publishing note was never appended to this calendar** (the post exists at
     `_posts/2026-10-16-annotator-agreement-before-you-train.md`). Backfill its note if the queue is
     being audited.
  4. Reusable for future Arabic-language / MENA posts: the LIDstral bundle is still at
     `~/.hermes/cache/scratch/lidstral/` (1.07 GB) with a working `.venv` and `probe.py`, so a follow-up
     measurement does not need the download again. Delete it if the scratch cache is being pruned.
  5. The `classify.py` Saudi-vs-Gulf margin feature and the "always assigns one of 51 classes" limitation
     are the two anchors to reuse for any future dialect-ID or voice-routing post.

## Publishing note: 2026-10-18

- **Post:** `_posts/2026-10-18-semantic-cache-threshold-precision.md` — "The Cache Was Confident and
  Wrong: Choosing a Semantic Cache Threshold You Can Defend". Cover:
  `/assets/img/cover-semantic-cache-threshold-precision.webp` (source
  `assets/blog/cover-semantic-cache-threshold-precision.svg`, 1200x630 VP8, 38.3 KB).
- **Lane choice:** Oct 17 was Lane A (Morocco Darija release), Oct 16 Lane B, so today alternated back
  to **Lane B** (tutorial). `.scheduled/` EMPTY, which is normal.
- **Why this topic:** semantic (answer) caching had no post in the corpus. Nearest siblings are
  Oct 4 prefix-cache (computation reuse, not answers) and Oct 14 filtered vector search (retrieval
  recall, not served-answer precision); the intro differentiates all three explicitly.
- **Technique:** threshold selection for a semantic cache, measured on a 12-intent solar-home-system
  support FAQ: 24 true paraphrases + 14 danger queries (11 near-misses whose answers are not in the
  index + 3 personalisation queries). `BAAI/bge-small-en-v1.5` via fastembed; `Xenova/ms-marco-MiniLM-L-6-v2`
  cross-encoder tested as a second gate.
- **Own measurements (the differentiator), all deterministic — md5 `8b2d598b868d9ac94b3c8e4b9173f0a6`
  for the 8-section analysis and `f2a5f4ec877713d0a78b6e259843fc76` for the normalisation demo, two
  runs each):**
  - Global sweep: 0.70 serves 24/24 paraphrases and **12/14 wrong answers**; 0.80 serves 23/24 with 3
    wrong; 0.92+ has 0 wrong but keeps only 11/24. `para_wrong` is 0 at every threshold — the fixture
    never misrouted a paraphrase to a sibling, so every error is outward drift to an uncached question.
  - Global window is empty: lowest correct-pair score 0.7005 (`return_window`) vs highest wrong-pair
    score 0.9102 (`credit_check`). Per-intent fit: 22/24 + 2/14 wrong (89.5%) vs 18/24 + 1/14 at a
    global 0.85.
  - Personalisation: "how much credit do I have left now" scores 0.9102 against a correct entry and is
    served at 0.85 with someone else's balance. No score-based gate can separate identical wording.
  - Cross-encoder as verifier: paraphrase logits median −0.26, min −10.55; the worst confusion
    ("pay with cash instead of mpesa") scores +1.05. At τ=0 recall falls 22→12/24. Negative result:
    a generic MS MARCO reranker is not an answer-equivalence check.
  - Normalisation: fastembed returns unit norm; with a non-normalising store the same pair reads
    cosine 0.8340/dot 2.0851 and cosine 0.8081/dot 2.0202 — both clear a 0.85 dot gate.
  - Break-even rule derived and checked against the table: cache pays only while served-answer error
    rate p < 1/λ. 0.70 needs λ<3; 0.80 = 8.7; 0.82 = 12.0; 0.85 = 19.0. Savings at λ=1/10% danger =
    900 per 1k; at λ=8/37% danger = −1,590.
- **Sources (body-level):** arXiv 2411.05276 (GPT Semantic Cache: 8,000 QA pairs, all-MiniLM-L6-v2,
  threshold 0.8, 2,000 generated tests, GPT-4o Mini judging each hit, hit 61.6–68.8%, positive hit
  >97%); arXiv 2502.03771 vCache (ICLR 2026; static thresholds give no formal guarantee; 12.5× hit /
  26× lower error); InfoQ 2025-11-14 banking case (1,000 real queries, 7 bi-encoders, 99% false
  positives at 0.7, sub-5% only with a six-layer stack); Redis 2025-02-04 embedding study (labelled
  pairs, confusion matrices, 5 models); bge-small-en-v1.5 model card (384 dims, 512 tokens, MTEB 62.17).
- **Verification:** no `{% post_url %}`, no `cover:` key, no `.png` paths, no `{{`/`{%` in the body,
  all four `/posts/` links resolve. `check-prose-style.py` PASS (2 prose em dashes, 0 title-case
  headings, 0 emoji). `verify-post-code.py` "OK: all blocks ran" (2 blocks). Both python blocks
  reproduce their quoted `text` output **byte-for-byte** (3,415 and 204 chars) via an inline pairing
  check — note `check-quoted-output.py` reports "2 runnable blocks, 0 quoted-output blocks" because it
  only pairs UNTAGGED output fences, the known false negative for this house style. 48 measurement
  figures asserted against the quoted stdout (44 direct, 4 derived and checked by parsing the sweep
  rows).
- **Word count: 4,197 full / 2,600 code-excluded** against the live Lane B siblings (Oct 16
  4,650/2,668; Oct 14 4,214/2,878; Oct 11 4,120/2,592; Oct 9 3,706/2,712). In band on both measures.
- **Cover:** new metaphor checked against the label dump — a mail-sorter shelf of cache slots with the
  CREDIT LEFT slot pulled and stamped WRONG, plus a score axis showing the empty window (correct pairs
  from 0.7005, wrong pairs to 0.9102). No sibling uses a sorter/pigeonhole or a stamped card.
  XML well-formed, `&`-escape clean, WebP 1200x630 VP8 verified.
- Commit **245706f** pushed with `GIT_SSH_COMMAND="ssh -o HostName=ssh.github.com -p 443"`; port 22 to
  github.com still times out. Build for 245706f completed **success**; permalink returned 200 on the
  sixth retry (~90 s, normal CDN tail).
- **Next session actions:**
  1. **Oct 19 = Lane A** (one verified positive AI story, 2+ body-level sources, <=21 days old).
  2. `.scheduled/` stays EMPTY; that is normal, not a gap.
  3. Reusable artifacts for any future cache/retrieval post: `~/.hermes/cache/scratch/semcache/`
     holds `final.py` (8-section analysis), `norm.py`, `pair_check.py` and the frozen outputs
     (`outF.txt`, `n1.txt`). Re-run with `uv run --with=fastembed --with=numpy python3 final.py`;
     the fastembed models stay in the HF cache.
  4. Reusable anchors: the 0.7005/0.9102 empty-window pair, the 0.9102 identical-wording
     personalisation case, and the "MS MARCO median −0.26 vs worst confusion +1.05" negative result.

## Publishing note — 2026-10-22 (Lane A: positive AI story)

- **Post:** `_posts/2026-10-22-sorghum-pangenome-genomic-selection.md` — "44,000 Seeds, One Open
  Map: What the Dryland Sorghum Pangenome Changes for Breeders". Commit **6471bf0**.
- **Lane:** A (positive AI story). Preceding non-Tuesday post (Oct 18) was Lane B, so this alternates.
  Story is <=21 days old (announced 15 Oct 2026) and non-Western in framing (ICRISAT India + African
  dryland germplasm).
- **Story:** Google DeepMind + Google.org (AI Collaborative for Food Security) + ICRISAT + HudsonAlpha
  + UW Dept of Genome Sciences will build an open-access sorghum genetic atlas from a representative
  sample of a genebank holding >44,000 sorghum accessions from 90+ countries, plus a three-year
  postdoctoral fellowship at ICRISAT (DeepMind's first in India and first outside the UK); scope
  extends to chickpea, groundnut and pigeon pea. No dataset, licence or release date — the post says
  so plainly and treats it as a design argument, not a shipped artifact.
- **Differentiation:** AlphaGenome (Sep 26) is a human variant atlas; the Gates/Google post (Sep 28)
  is the advisory layer; this is the genomics/breeding layer. Stated in the intro.
- **Sources (body-level):** ICRISAT pressroom release adapted from the Google blog (partners, >44,000
  samples / 90+ countries, 3-year fellowship, "first outside the UK", chickpea/groundnut/pigeon pea,
  Ramanan + Blade + Odeny quotes); Global Agriculture 16 Oct (independent corroboration of the same
  numbers); Business Standard 15 Oct (date); ICRISAT genebank page (129,000 accessions, 11 crops,
  144 countries, 80.8% landraces, repatriation 55,399 accessions, 1.61M samples to 150 countries,
  regional genebanks Niamey/Bulawayo/Nairobi); Morris et al. Nature 11 Mar 2026 (33-genome pangenome,
  BTx623, PAV/CNV/SV quote, 1,984 resequenced lines, 693 georeferenced African/Asian cultivars, SRN39,
  SC 283, CSM-63, RTx430, BTx642); phys.org/Danforth 12 Mar 2026 (33 genomes + 1,984 resequencing);
  Khalifa & Eltahir, Frontiers 2023 (SSA 24.5 Mha, 0.9 t/ha vs 2.5 t/ha global, 70.6% in six countries,
  46.3/43.2/40.9 Mha); PMC training-population optimization 2019 (drivers of predictive ability).
- **Measured demo (both blocks run from the file):** synthetic panel, 600 accessions, three landrace
  groups, 400 core SNPs + 36 accessory genes, 20 + 8 causal, heritability 0.7. Accessory genome carries
  **33.9%** of genetic variance, so a reference-only panel caps at **r = 0.813**. Ridge/GBLUP results:
  random 5-fold **0.738 vs 0.793**; leave-one-landrace-group-out **0.294 vs 0.625**; training-size sweep
  0.540/0.583, 0.560/0.565, 0.696/0.744, 0.755/0.815. Derived gaps quoted in prose (0.055, 0.043,
  0.005, 0.048, 0.060) recomputed and checked.
- **Verification:** no `{% post_url %}`, no `cover:` key, no `.png` path, no `{{`; all four `/posts/`
  links resolve. `check-prose-style.py` PASS (2,384 prose words, 0 prose em dashes, 0 title-case
  headings, 0 emoji). `verify-post-code.py` "OK: all blocks ran" (2 blocks). stdout of both python
  blocks matches its quoted ```text fence **byte-for-byte** (182 and 642 chars) via an inline pairing
  check, and both were run twice with identical md5 (block1 `24da2a69…`, block2 `1fe35365…`).
  14 quoted figures asserted against fresh stdout. Word count **3,477 full / 2,663 code-excluded**
  against Lane A siblings Oct 17 3,154/3,060, Oct 15 2,966/2,691, Oct 12 3,113/2,780 — in band.
- **Cover:** new metaphor checked against the label dump: an open genebank seed drawer feeding a
  branching pangenome graph, with a flat single-reference line beneath and two proportional accuracy
  bars (0.74 / 0.79) under a dashed 0.81 ceiling. No sibling uses a drawer, seed packets or a branching
  graph. XML well-formed, `&`-escape clean, WebP 1200x630 VP8 33 KB verified with `file`.
- **Publish:** pushed with `GIT_SSH_COMMAND="ssh -o HostName=ssh.github.com -p 443"` (port 22 still
  blocked); all three blobs confirmed on `origin/main` via `git ls-tree`.
- **Next session actions:**
  1. **Oct 19 and Oct 21 are unpublished** (the last posts before this one are Oct 17, Oct 18 and the
     Oct 20 Tuesday roundup). Backfill both: Oct 19 = Lane B tutorial, Oct 21 = Lane A story, checking
     `_posts/` for subject overlap first.
  2. `.scheduled/` remains EMPTY — that is the current design, not a gap.
  3. Reusable demo artifacts: `~/.hermes/cache/scratch/sorg/` holds `block1.py`, `block2.py` (the exact
     published blocks), `out_b2_1.txt`. Run with `OMP_NUM_THREADS=1 uv run --with=numpy python3
     block2.py` — single-threaded takes seconds, default BLAS threads take ~2 minutes on this laptop.
  4. Genomic-selection anchors banked here: 0.738/0.793 random-fold pair, 0.294/0.625 group-holdout
     collapse, the 33.9% → 0.813 ceiling rule, and the 33-genome / 1,984-line Nature pangenome numbers.

## Publishing note — 2026-10-24 (Lane B: tutorial)

- **Post:** `_posts/2026-10-24-hybrid-retrieval-rank-fusion.md` — "Fuse Ranks, Not Scores: Combining
  BM25 and Dense Retrieval" (categories Machine Learning, AI Engineering). Commit `5e7877b`.
- **Lane choice:** the two posts before this one were Lane A (Oct 22 sorghum pangenome, Oct 17 Darija
  speech stack), so today ran Lane B. Tuesday guard not triggered (Oct 24 is a Saturday).
- **Differentiation (checked before writing):** `rag-recall-at-k-denominator` (Sep 19) covers how to
  measure one retriever; `filtered-vector-search-pool-sizing` (Oct 14) covers the ANN candidate pool;
  `semantic-cache-threshold-precision` (Oct 18) covers a similarity cutoff. None of them covers how two
  retrievers are merged, and no post in `_posts/` used the terms RRF, rank fusion or reranking as a
  subject. Angle stated in the intro.
- **Technique:** build a 61-document farm-advisory KB with BM25 (Lucene defaults, k1=1.2, b=0.75) plus a
  deterministic concept-overlap "dense" stand-in, 30 labelled queries in three classes (literal,
  paraphrase, mixed), then compare bm25 / dense / raw score sum / min-max convex combination / RRF at
  k=0,10,60. Includes an alpha-tuning experiment and a normalisation-window check.
- **Sources (body-level):** Cormack, Clarke & Büttcher SIGIR 2009 PDF (k=60 near-optimal, "the choice was
  not critical", Table 1 MAP .2072/.2145/.2098 at k=0/60/500, 4-5% average gain, sign tests);
  Bruch, Gai & Ingber arXiv:2210.11934 PDF (RRF parametric, "NDCG swings wildly as a function of RRF
  parameters", Table 2 MS MARCO NDCG 0.309/0.441/0.425, Table 3 (5,5)=0.435 and (10,4)=0.451 vs
  (60,60)=0.425, eta_Lex>eta_Sem helps MS MARCO and reverses on HotpotQA, tuned RRF generalises poorly
  out-of-domain); Elastic RRF docs (rank_constant default 60, rank_window_size >= size, truncation rule);
  Azure AI Search RRF page (1/(rank+k), k=60); OpenSearch normalization processor (min_max default, l2
  ratio preservation); Weaviate fusion-algorithms blog (relativeScoreFusion default from 1.24); Lucene
  BM25Similarity javadoc (k1/b defaults and the idf formula).
- **Honest framing kept in the post:** the semantic retriever is a stand-in, not a real embedding model,
  and the post says so twice. The tuned-alpha failure is labelled a query-mix shift, explicitly
  distinguished from the dataset shift Bruch et al. study, where their finding runs the other way.
- **Measured demo (all figures from the published blocks):** bm25 R@10 0.73 / MRR 0.658, dense 0.57 /
  0.459; raw sum 0.80 / 0.690; min-max a=0.5 0.83 / 0.742; rrf k=0 0.83 / 0.744; rrf k=10 0.589;
  rrf k=60 0.572. Score scale bm25 3.33-13.24 vs dense 0.12-0.78. Tuned alpha 0.7 on paraphrase-heavy
  dev (0.706) collapses to 0.233 on literal traffic. Normalisation window 10 vs 50 flips top-1 on
  6 of 30 queries.
- **Verification:** no `{% post_url %}`, no `cover:` key, no `.png` path, no `{{`; all five `/posts/`
  links resolve; slug unique. `verify-post-code.py` "OK: all blocks ran" (3 blocks). All three python
  blocks match their quoted ```text fences byte-for-byte (451 / 435 / 1028 chars) and re-run with
  identical md5 (`244ee2b4`, `50c3e26e`, `9e8dcb11`). 49 quoted figures asserted against fresh stdout of
  their own block, 3/3 blocks OK. `check-prose-style.py` PASS (2,525 prose words, 0 prose em dashes,
  0 title-case headings, 0 emoji). Word count **2,794 code-excluded** against siblings Oct 22 2,663 /
  Oct 18 2,600 / Oct 16 2,668 / Oct 14 2,878 — in band.
- **Cover:** new metaphor checked against the full label dump: two ranked columns (lexical bars, semantic
  nodes) feeding a fusion block with `1/(k + rank)`, then one merged top-4 with a document raised from
  rank 4+3 to rank 1. No sibling uses ranked lists, braids or a merge block. XML well-formed, `&`-escape
  clean, WebP 1200x630 VP8 32 KB verified with `file`.
- **Publish:** pushed with `GIT_SSH_COMMAND="ssh -o HostName=ssh.github.com -p 443"` (port 22 still
  blocked); all three blobs confirmed on `origin/main` via `git ls-tree`; Actions run for `5e7877b`
  completed **success** (not superseded); `https://ml.co.ke/posts/hybrid-retrieval-rank-fusion/` returned
  **200** on the first attempt, and the served HTML contains the title, `rrf k=60`, `0.572`, `1.15x` and
  the cover path.
- **Next session actions:**
  1. **Oct 19, Oct 21 and Oct 23 remain unpublished** (posts exist for Oct 17, 18, 20, 22 and now 24).
     Backfill Oct 19 = Lane B, Oct 21 = Lane A, Oct 23 = Lane B, checking `_posts/` for subject overlap
     first; do not reuse the hybrid-retrieval angle.
  2. `.scheduled/` is still EMPTY — that is the current design, not a gap.
  3. Reusable demo artifacts: `~/.hermes/cache/scratch/hyb/` holds `final1.py`, `final2.py`, `final3.py`
     (the three published blocks, in file order) plus `bruch.pdf`/`bruch.txt` and `out1/out2/out3.txt`.
     Pure stdlib, no numpy, single-threaded, runs in under a second.
  4. Retrieval-fusion anchors banked here: the k=60 1.15x floor, the k=0 10.00x ceiling, the
     6-of-30 window flip rate, and the Bruch Table 3 triple (0.425 / 0.435 / 0.451).

## Publishing note — 2026-10-25 (Sunday, Lane A: positive AI story)

- **Slug:** `kenya-ai-academy-offline-first` — "Small AI by design: ten Kenyan startups and the offline-first constraint"
- **Lane:** A. Previous post (Oct 24) was Lane B (`hybrid-retrieval-rank-fusion`), so the alternation rule put a story post here.
- **Story:** the inaugural Meta x This Is Digital **AI Academy Kenya Pitchathon**, The Social House, Lavington, Nairobi, Friday 16 October 2026. 426 applications, 10 finalists across health, education/assistive tech, commerce, legal and tax. Winners: **Neural Labs Africa** (NeuralSight tele-radiology, Tom Kinyanjui) and **Me-Nasoma** (documents and web pages to audio in local languages, Oscar Karuga), US$5,000 each (~KSh 645,000; combined KSh 1.3 million) plus Meta ad credits and a pitch slot at Meta's Regional AI Summit, Istanbul, 24 November 2026.
- **Angle chosen (differentiation):** the cohort as a map of constraints (connectivity, power, language, billing unit) rather than a funding story. Deliberately NOT the Aug 5 `edge-ai-mobile-african-markets` on-device tooling angle and NOT the Sep 23 Goalkeepers/AI-equity angle; the technical spine is store-and-forward queue policy, which no sibling covers.
- **Sources (all body-fetched, not snippet-level):** Capital FM (426 applications, $5,000 each, Muyonga quote, the sustainability caveat); The Standard (founder names Tom Kinyanjui / Oscar Karuga, Public First 81% figure, sector split); TechMoran (cohort product list, judge panel, Istanbul date); TechTrends KE (Oct 15 pre-event cohort descriptions); Business Tech Africa (applications built on Meta open models/tools). Context on the World Bank AI Infrastructure and Readiness Initiative: Techeconomy, billionaires.africa, Business Day (12,000 Nvidia GPUs). Attribution checked against each body; the 81% figure is labelled a Public First survey commissioned by Meta, not a forecast.
- **Measured demo (figures as published):** stdlib store-and-forward model, 240 referrals over a 90-day trace, outages clustered in 2-hour blocks. At 55% link time: nightly 20.2 h median / 64.5 h p90 / 43% over 24 h; retry 0.5 / 4.5 / 0%; graded 0.0 / 3.5 / 0%. At 35%: 38.2 / 134.0 / 66% vs 1.8 / 8.2 / 1%. At 20%: 69.8 / 184.0 / 79% vs 4.8 / 16.5 / 3%, graded 3.8 / 15.8 / 2%. Post twice labels this an arithmetic model with stated assumptions, not a measurement of NeuralSight.
- **Verification:** no `{% post_url %}`, no `cover:` key, no `.png` path, no unescaped `{{`; all five `/posts/` links resolve; slug unique. `verify-post-code.py` = "OK: all blocks ran". Quoted ```text fence matches stdout byte-for-byte (588 chars, stdout md5 `5143788b8481`, repeat runs identical). 23/23 quoted figures asserted against fresh stdout. `check-prose-style.py` PASS (2,443 prose words, 0 prose em dashes, 0 title-case headings, 0 emoji). Word count **2,614 code-excluded** against Lane A siblings Oct 22 2,663 / Oct 15 2,691 / Oct 12 2,780 — in band.
- **Cover:** new metaphor (clinic with a local queue of three studies -> broken dashed link labelled "NO SIGNAL" + "link up 35% of the time" -> hub monitor with a checked report). Label dump confirmed no sibling uses a queue/offline-gap/handoff composition. XML well-formed, `&`-escape clean, WebP 1200x630 VP8 20 KB via `file`.
- **Publish:** commit `8fdcbc9`, pushed `3462ee0..8fdcbc9` on the default remote (port 22 worked this run). Local and remote HEAD match; both blobs confirmed on `origin/main` via `git ls-tree`.
- **Next session actions:**
  1. **Oct 19, Oct 21 and Oct 23 remain unpublished** (files exist for Oct 17, 18, 20, 22, 24, 25). Backfill Oct 19 = Lane B, Oct 21 = Lane A, Oct 23 = Lane B, grepping `_posts/` for subject overlap first.
  2. `.scheduled/` is still EMPTY — current design, not a gap; the daily lane is self-contained.
  3. Do NOT repeat the Kenya pitchathon angle: the cohort list, the 426-to-10 funnel and the $5,000 figures are now consumed. A follow-up worth writing after 24 November is what the two winners did at the Istanbul summit.
  4. Reusable demo artifact: `~/.hermes/cache/scratch/pitch/queue_model.py` (stdlib, deterministic, prints the three-policy table plus the 35% verdict line).

## Publishing note — 2026-10-25 (backfill run: Oct 19, Oct 21, Oct 23)

Three calendar days were missing because the scheduler was down on Oct 21 and Oct 23 (no
execution rows at all) and the Oct 19 `blog-poster` run died on a connection error. All three
are now published, backdated to their own day at `00:00:00 +0300` per the gap-fill rule.
Wrote directly to `_posts/`, `.scheduled/` untouched. Every day from Sep 1 to Oct 25 now has
a file.

| Date | Slug | Lane | Subject | Words (code-excl.) |
|------|------|------|---------|--------------------|
| Oct 19 (Mon) | `kenya-civil-service-ai-course` | A | Kenya's eLITI launch at KSG: 2,730 registered / 1,239 completed the UNESCO-Oxford course (45.4%), plus a calibrated completion model | 2,710 |
| Oct 21 (Wed) | `paired-eval-significance` | B | Gating an eval comparison: per-item pairing, McNemar, paired bootstrap, MDE/sample size, flaky-item detection | 2,846 |
| Oct 23 (Fri) | `retry-that-charged-twice` | B | Idempotency keys and retry budgets for LLM calls; timeout as an ambiguous result; backoff schedule; dedupe-store race | 2,840 |

**Lane note:** the pre-gap plan (in the Oct 24 note) had Oct 19 as Lane B, which would have made
it three tutorial days in a row against the published Oct 18 (B) and left the story lane thin.
Oct 19 was therefore written as Lane A, Oct 21 and Oct 23 as Lane B, which keeps the published
sequence B(18) A(19) B(21) A(22) B(23) B(24) A(25) — one adjacent repeat at Oct 23/24.

**Sources (body-fetched by the drafting agents; the Kenya numbers, UNESCO page, Stripe reference and Miller arXiv record re-checked here):**
- Oct 19: Citizen Digital (2,730 total learners incl. public and private sectors, 1,239 completed,
  DG Prof. Nura Mohamed, skills-gap mapping mandate), TechAfrica News (eLITI remit, Kenya Development Learning Centre 2003
  lineage, 1,239 UNESCO-Oxford graduates), three UNESCO pages (12-hour duration, free, joint
  Saïd Business School certificate, SPARK-AI alliance of 50+ training organisations, UN DESA 2024
  figures: fewer than half of countries, 21% on ethical use). Kenya's public-service headcount,
  MOOC completion benchmarks and the ict.go.ke AI strategy targets were dropped for lack of a
  body-level source rather than softened.
- Oct 21: Miller arXiv:2411.00640 (paired-SE formula, Eq. 9 power equation, 969-item worked
  example), Dror et al. ACL 2018 (McNemar description, 180-paper significance survey), Dietterich
  1998 (cited for the preference claim only, via Raschka's STAT 451 notes), Berg-Kirkpatrick 2012
  (paired bootstrap), Biderman et al. 2024 (small-eval uncertainty).
- Oct 23: Stripe idempotent-requests reference (saved response includes 500s, 24-hour pruning,
  parameter comparison, concurrent-conflict rule), Envoy `RetryBudget` proto (`budget_percent`
  default 20%, `min_retry_concurrency` default 3), AWS Builders' Library + Brooker on full jitter,
  RFC 9110 §9.2.2, Google SRE book, Google Cloud retry guidance, openai-python retry/timeout docs,
  OpenAI error codes, Anthropic errors, OpenAI cookbook. Twelve references, all body-fetched.

**Verification (all re-run by the publishing session, not taken from the drafting agents):**
- `verify-post-code.py`: `OK: all blocks ran` on all three (1, 4 and 3 python fences).
- Quoted-output pairing: every python block re-executed in a fresh interpreter and its stdout
  diffed byte-for-byte against the ` ```text ` fence that follows it — **8/8 identical**; each
  block run twice with identical stdout md5, so no figure in these posts came from a timing run.
- Figure assertions (by the drafting agents, reported): Oct 21 — 105 figures checked, 97 matched
  in their own block, 8 in an earlier block by design (summary tables), 0 unmatched; Oct 23 — 43.
- `check-prose-style.py`: PASS on all three (prose em dashes 0/0/0, title-case headings 0,
  emoji 0; prose words 2,508 / 2,601 / 2,585).
- Covers: three new metaphors — a 21×13 dot grid of 273 squares with 124 lit plus a twelve-hour
  tick dial; an accuracy axis with one 95% interval wider than the point estimate plus a rug of
  twenty draws; a ledger with the same request entering twice vs once through a keyed store.
  Text-label dump checked for collisions; all three converted with ffmpeg and `file` reports
  WebP 1200x630 (32 KB / 24 KB / 39 KB).
- Cross-links: 4 / 5 / 4 `/posts/` links, all resolve; slugs unique; no `{% post_url %}`, no
  bare `cover:` key, no `.png` image path.
- Publish: commits `f754eec`, `4f3734a`, `586ce42` pushed as `5016378..586ce42`; local and remote
  HEAD match; all three permalinks returned **200** without a retry and the served HTML carries
  the title and cover path.

**Next session actions:**
1. Nothing outstanding for October: Sep 1 – Oct 25 is gap-free. Oct 26 (Mon) is the next empty
   slot, and Oct 27 is a Tuesday owned by `tuesday-ai-update` — do not stage a post there.
2. Do not reuse these three subjects: the eLITI cohort numbers, eval-significance statistics and
   LLM retry/idempotency are now consumed.
3. AI Crime Watch engine and finisher remain paused (since Sep 16) — deliberately, per the
   "no more dark content" mandate. Do not resume them to fill a gap.
4. Reusable demo artifacts: `~/.hermes/cache/scratch/evalstat/` (fixture + figure checker),
   `~/.hermes/cache/scratch/` retry sim from the Oct 23 run.

---

## Publishing note: 2026-10-26 (Mon)

| Date | Slug | Lane | Subject | Words (code-excl.) |
|------|------|------|---------|--------------------|
| Oct 26 (Mon) | `contamination-checks-before-you-trust-a-score` | B | Benchmark contamination before trusting a fine-tune score: the 13-gram gate measured (n sweep, false alarms at scale), the paraphrase/translation blind spot, and contamination-adjusted scoring with CIs | 2,753 |

**Lane:** B (tutorial). The previous post (Oct 25, `kenya-ai-academy-offline-first`) was Lane A, so
alternation put a tutorial here. Tuesday guard not triggered (Oct 26 is a Monday). `.scheduled/` was
empty, so the self-contained lane ran; the post was written directly to `_posts/`.

**Differentiation (checked before writing):** `eval-benchmark-poisoning` (Jun 10) treats contamination
as an attack and lists three forms of leaderboard gaming; `minhash-lsh-corpus-dedup` covers intra-corpus
near-duplicate removal. This post owns the build-time measurement: the detector's operating
characteristics (false-alarm and recall curves against n), the paraphrase/translation blind spot measured
on the same eval item, and the clean-vs-dirty subset arithmetic with a confidence interval. Stated in the
intro so a reader can tell the three apart.

**Sources (body-fetched this session, not snippet-level):**
- Touvron et al., Llama 2, Appendix A.6 (arXiv:2307.09288): token-level contamination rule (>10-token
  n-grams, skipgram budget of four tokens, no first-10 or trailing mismatches), clean <20 percent and
  dirty >=80 percent subset definitions, the two-condition test ("It is insufficient evidence ... if only
  one of these were true"), and Table 51 figures used in the post (MMLU-Overall 70B clean 68.0 on 11,862
  items vs dirty 78.2 on 1,536; HellaSwag 70B 80.0 vs 92.2; MMLU-Humanities 7B 40.8 vs 56.9).
- Yang et al., arXiv:2311.04850: GPT-3 13-gram and GPT-4 50-character provenance, MMLU 7B 45.3 to 88.5,
  13B 54.8 to 85.9 / 89.9, GSM-8K 28.7 to 95.3, HumanEval CodeLlama-7B 32.9 to 67.7 and 100 on the test
  set, the translated (Chinese) condition 100 / 91.1 / 74.3, HumanEval overlap in The Stack 18.9 percent,
  StarCoder-Data 15.9, CodeAlpaca 12.8, RedPajama-Data 8.53, and the multiple-choice false-positive
  discussion.
- Zhang et al., arXiv:2410.08385 (abstract): 30 developers documented, 9 report train-test overlap
  (4 release training data, 5 publish methodology and statistics).
- Marin / Open Athena data-pipeline post: the 13-gram, 50-percent-share-per-paragraph rule, quoted with
  its own caveat ("catches obvious copies, but misses paraphrases and some embedded examples").
- arXiv:2406.04244 (survey) for the 13-gram and 50-character thresholds.

**Verification (all re-run by this session):**
- `verify-post-code.py`: `OK: all blocks ran` (3 python fences, stdlib only).
- Quoted output: all three python blocks re-executed in a fresh interpreter and diffed byte-for-byte
  against the following ` ```text ` fence — **3/3 identical**, each block run twice with identical
  stdout md5, so no figure came from a timing run.
- Prose figure checks done by hand against the block stdout plus the paper bodies; the two "clean items
  still flagged" at n=13 were inspected and are same-stem near-duplicates (106/151 and 108/154 characters
  shared), which the post states rather than calling them false alarms.
- `check-prose-style.py`: PASS (prose em dashes 0, title-case headings 0, emoji 0).
- Cover: new forensic span-matching metaphor (two document cards, a character-span ruler, a 50-character
  rule marker; long cyan span for the verbatim copy, three scattered purple fragments for the paraphrase).
  Label dump checked against siblings; `&` escaped; ffmpeg output verified as WebP 1200x630, 27 KB.
- Cross-links: 4 `/posts/` links, all resolve; slug unique; no `{% post_url %}`, no bare `cover:` key, no
  `.png` image path.
- Publish: commit `c335728` pushed `0b058d8..c335728`; `git ls-tree origin/main` shows both blobs; Actions
  run for `c335728a` **completed success**; `https://ml.co.ke/posts/contamination-checks-before-you-trust-a-score/`
  returned **200 on the first attempt** and the served HTML carries the title tag, the cover path and the
  code.

**Next session actions:**
1. Oct 26 is now filled; Sep 1 through Oct 26 is gap-free. Oct 27 is a Tuesday owned by
   `tuesday-ai-update` — do not stage a post there. Oct 28 (Wed) is the next free slot, Lane A (story).
2. Do not reuse this subject: the 13-gram gate, the rephrased-sample results and the contamination-adjusted
   scoring are consumed. Adjacent-but-open topics in the same family: benchmark decontamination at the
   tokenizer level, deduplicating a benchmark's own near-duplicate stems, and contamination in
   machine-translated African-language eval sets.
3. Reusable demo artifacts: `~/.hermes/cache/scratch/contam/` (`d1.py` gate sweep, `d2.py` operating
   characteristics, `d3.py` adjusted scoring, plus `yang.txt` / `llama2.txt` / `survey.txt` extracted
   text and `out1/2/3.txt` captured stdout).
4. AI Crime Watch engine and finisher remain paused (since Sep 16) per the "no more dark content" mandate.

## Publishing note — 2026-10-28 (Wednesday, Lane A: positive AI story)

| Field | Value |
|---|---|
| Date | 2026-10-28 (Wed) |
| Slug | `open-weights-tb-screening-front-line` |
| Lane | A (positive AI story) |
| Story | Open foundation models (MedGemma, MedSigLIP, HeAR) behind TB screening: ~40 facilities in six countries, 25,000+ clinician-reviewed chest radiographs, 45-second turnaround, an offline deployment four kilometres underground at Mponeng, and Indonesia's 50-million-a-year national programme |
| Cover | `assets/blog/cover-open-weights-tb-screening-front-line.svg` → `assets/img/cover-open-weights-tb-screening-front-line.webp` (29 KB, 1200x630) |
| Words | 3,544 naive body / 2,654 prose (checker) — inside the Oct 22-26 sibling range (2,919-3,955 naive) |

**Lane choice:** Oct 26 (`contamination-checks-before-you-trust-a-score`) was Lane B and Oct 27 was the
Tuesday roundup, so alternation put Lane A here. Tuesday guard did not trigger (Oct 28 is a Wednesday).
`.scheduled/` was empty, so the self-contained lane ran and the post was written directly to `_posts/`.

**Differentiation (checked before writing):** the topic area has three siblings and the post was framed
against all three. `who-prequalification-cad-tb-ai-screening` (Oct 1) owns the procurement gate, the WHO
list and version drift. `tanzania-retina-screening-trial` (Oct 15) owns the randomised trial whose
endpoint was attendance, not accuracy. `ai-primary-care-class-iib-ce` (Sep 18) owns what one Class IIb
certificate transfers to a health post. This post owns the deployment-and-capacity question: what an
open-weights distribution model changes, the per-study unit economics, and the memory/throughput
arithmetic that decides the hardware. Stated in the intro. MedGemma, MedSigLIP and Nexus AI had no prior
coverage in `_posts/` (grepped).

**Sources (body-fetched this session, not snippet-level):**
- Google Research, "Bringing foundational models to the front lines of TB screening" (23 Oct 2026, the
  recency anchor for this post): six countries, ~40 facilities, 90+ clinicians, 25,000+ radiographs,
  under-45-second turnaround, 3,000 free screenings against a 10,000/year goal, Mponeng deployment,
  MedGemma 4B/27B variants and 10M+ downloads, MedSigLIP 400M+400M two-tower, HeAR trained on 300M+
  audio segments, Indonesia's 50-million-a-year goal, CE MDR class IIb, ISO 13485, FIND agreement.
- Streamlinefeed (2 Sep 2026), "Nexus bets AI chest screens can fill Africa's radiologist void": the
  $0.70/$0.62 per-study and $7,000-per-modality pricing, CE certification December 2025, 460,000+
  radiographs in development and validation, Lancet Digital Health AUC 0.897 / 89.1 percent at a 0.5
  threshold / highest sensitivity among 12 products, NEJM AI Lusaka 87 percent sensitivity and 70 percent
  specificity against the best of ten radiologists at 84/68, the radiologist-density figures, and the
  conflicting >50,000-scans-across-~47-sites cumulative count.
- Google, "MedGemma is helping global healthcare providers deliver better care" (23 Sep 2026): the
  Indonesia fine-tuning description, DawaMom in Zambia (3,500+ women), Crane AI in Uganda, Visilant in
  India (50,000+ patients), AIIMS Delhi pilots.
- Google Africa, "Meet the Pretoria team..." (16 Jun 2026): two parallel models, heatmaps and contours,
  entire-offline operation, Cameroon/Vietnam pilots under Stop TB Partnership.
- WHO Global TB Report 2025 fact sheet (1.23 million deaths in 2024, 10.7 million fell ill) and the
  MedGemma/MedSigLIP model cards (variant list, 448x448, 64 text tokens, 400M+400M encoders).
- Techpoint Africa feature and the Nexus Intelligence product page for the vendor-side corroboration.

**Unresolved discrepancy, stated in the post:** Google's 23 Oct post says 25,000+ radiographs evaluated by
90+ clinicians at ~40 facilities; Streamlinefeed's 2 Sep profile says 50,000+ X-rays across ~47 sites. The
second predates the first, so they are not snapshots of the same measure. The post treats 25,000 as the
clinician-reviewed figure and 50,000 as the platform's cumulative claim, and says so. Do not "fix" this to
one number without a primary that reconciles them.

**Verification (all re-run by this session):**
- `verify-post-code.py`: `OK: all blocks ran` (2 python fences, stdlib only, each in its own interpreter).
- Quoted output: both blocks re-executed twice in fresh interpreters, stdout byte-identical across runs
  and byte-identical to the following ` ```text ` fence — **2/2 match** (the pairing check is the inline
  one from the skill, not `check-quoted-output.py`, which does not count tagged `text` fences). No block
  prints a wall-clock measurement, so nothing in the post depends on a timing run.
- Prose figures asserted against block stdout: 6.94 and 1.59 images/s, 720/1800/80 images per hour,
  35/313/14 devices, 5,760/640/14,400 images per shift, 8.0/4.0/2.0 GB for the 4B model, 54/27/13.5 GB
  for 27B, 2.30 GB per million embeddings at dim 1152 in fp16 (and the 23 GB ten-million figure derived
  from it). The dimension rows are parametric because the MedSigLIP model card does not publish the
  projection width, which the post states.
- `check-prose-style.py`: PASS (prose em dashes 0, title-case headings 0, emoji 0; review-only hits
  `actually` x3, `streamline` x3, `only` x3 — the first two are ordinary words in this post, the third is
  the plain English "not only").
- Cover: new metaphor (mine shaft cross-section with depth ruler, portable detector plus offline inference
  box at the working face, no-uplink marker, three stacked model cards with a dashed weight path into the
  shaft, per-study price badge). Label dump checked against siblings before designing; `&` escape check
  clean; ffmpeg output verified as WebP 1200x630, 29 KB.
- Cross-links: 5 `/posts/` links, all resolve; slug unique; no `{% post_url %}`, no bare `cover:` key, no
  `.png` image path.
- Publish: commit `7e2fd2b` pushed `3fb0ece..7e2fd2b`; `git ls-tree origin/main` shows both the post blob
  and the cover WebP; the Actions run for `7e2fd2bb` **completed success**; the permalink
  `https://ml.co.ke/posts/open-weights-tb-screening-front-line/` returned **200 on the fourth attempt
  (~60s)** and the served HTML carries the title tag, the cover path and the body text.

**Next session actions:**
1. Oct 28 is filled and Sep 1 through Oct 28 is gap-free except Tuesdays (owned by `tuesday-ai-update`).
   Oct 29 (Thu) is the next free slot and alternation puts **Lane B (tutorial)** there.
2. Do not reuse this subject: open-weights TB screening, the Nexus deployment record and the two capacity
   tables are consumed. Adjacent-but-open topics in the same family: calibration of an open medical
   encoder on a new population, DICOM quality gates before inference, and post-market drift monitoring for
   a certified model.
3. Reusable demo artifacts: `~/.hermes/cache/scratch/tbpost/` (`b1.py` capacity math, `b2.py` footprint
   math, `o1.txt`/`o2.txt` captured stdout, `paircheck.py` the fence-pairing verifier, plus `tb.html`,
   `tbg.md`, `medg.md`, `nexus.md`, `src-*.md` extracted source text).
4. AI Crime Watch engine and finisher remain paused (since Sep 16) per the "no more dark content" mandate.

## Publishing note — 2026-11-01 (Sunday, Lane A: positive AI story)

| Field | Value |
|---|---|
| Slug | `2026-11-01-human-support-dosage-ai-farm-advice` |
| Lane | A — positive AI story (non-Western lead: Kenya + Uganda, with a Benin study) |
| Story | iSDA's 2025 short-rains cohort study, published 21 October 2026: 605 farmers weighed by crop cut across Meru, Tharaka Nithi (Kenya) and Bulambuli, Sironko (Uganda), with the same AI advisory product delivered at three levels of human support. Yield ratios 1.00 unsupported, 1.56 with a trained lead farmer, 2.29 with an iSDA technician |
| Cover | `assets/blog/cover-human-support-dosage-ai-farm-advice.svg` → `assets/img/cover-human-support-dosage-ai-farm-advice.webp` (31 KB, 1200x630) |
| Words | 3,820 naive body / 3,054 code-excluded (sibling band 2,919–3,916 naive); prose checker 2,851, 0 em dashes |
| Commit | `22c35da` — "Add posts: AI farm advice support dosage (Nov 1) + IVF index sizing backfill (Oct 29)" |

**Lane choice:** Oct 29 (`ivf-index-sizing-recall-budget`) was Lane B and Oct 28
(`open-weights-tb-screening-front-line`) was Lane A, so alternation put Lane A on Nov 1.
Tuesday guard did not trigger (Nov 1 is a Sunday). `.scheduled/` was empty, so the
self-contained lane ran and the post was written directly to `_posts/`.

**Differentiation (grepped before writing):** the agriculture shelf already holds three posts.
`gates-google-farmer-ai-stack` (Sep 28) owns the delivery and reach stack of the Google–Gates
plan; `sorghum-pangenome-genomic-selection` (Oct 22) owns upstream breeding; `kenya-ai-academy-offline-first`
(Oct 25) owns the offline-first product constraint. Virtual Agronomist, iSDA and "extension
worker" had zero prior coverage. This post owns the *support-dosage* question: the human tier is
the treatment variable, and the margin gain sets the ceiling on what a tier may cost.

**Sources (body-fetched this session, not snippet-level):**
- iSDA, "How Much Human Support Does AI Advice Need?" (21 Oct 2026) — the whole study: arm sizes
  214/197/194, crop cuts of 10 m by 10 m scaled by 100, the 1.56 and 2.29 ratios, nitrogen
  28/47/54 kg/ha, the Uganda sunflower and Kenya maize gross margins, and the explicit caveat that
  the sorghum and maize margin gaps "could have been chance". Full body captured at
  `~/.hermes/cache/scratch/isda/post.txt`.
- iSDA, "The Data Beneath the Harvest" (17 Aug 2026) — the earlier blended average, "eight cohort
  analyses ... an average 52% yield increase", which is the number this post argues should be
  replaced by per-tier reporting.
- Kenya Meteorological Department, December 2025 monthly forecast — Meru at **28.7%** of long-term
  mean rainfall for November 2025 (`pdftotext`, line 206).
- Ministry of Agriculture and Livestock Development, Agriculture Extension Manual (2025) —
  "the extension agent-to-farmer ratio is 1:1,380" against a proposed 1:600 (`pdftotext` line 451).
- New Vision, extension services feature — "current ratio ... is 1:1,800, whereas the recommended is
  1:500", quoting MAAIF's ministerial policy statement.
- Frontiers in Artificial Intelligence (2026), GenAI use among extension agents in Benin — 240
  agents, six districts, GenAI use positively associated with advisory performance, attitude
  negatively associated with behavioural intention, cross-sectional and single-item caveats.

**Verification (all re-run by this session):**
- `verify-post-code.py`: `OK: all blocks ran` (2 python fences, stdlib only).
- Quoted output: both blocks re-executed in fresh interpreters, stdout md5 stable across runs
  (`5615556c…`, `75da48e4…`) and byte-identical to the following ` ```text ` fence — **2/2 match**,
  via the fence-pairing verifier (a closing fence matches the fence regex too, so pair openers with
  closers; `findall` misindexes here).
- Prose figures: 30 asserted against the stdout of the block that produced them (605, 1.47, 19, 26,
  233/439/628, 206/395/278, 158/436, 10.84, 15.19, 4.35, 2.3x, 3.6x, and the power table). No block
  prints a wall-clock number, so nothing depends on a timing run.
- One overclaim was caught and fixed in review: an earlier draft said the model "delivers less than
  half" of the supported yield; 1.56/2.29 is 0.68, so the sentence was rewritten to quote the two
  ratios directly instead of a derived percentage.
- `check-prose-style.py`: PASS (prose em dashes 0, title-case headings 0, emoji 0; review-only
  `only` x5).
- Cover: new metaphor (a field balance weighing an advice card against a maize cob, a three-rung
  support ladder, a yield-ratio bar pair, a crop-cut stamp and a support-cost ceiling badge). Label
  dump checked against siblings first; an earlier pass had the ladder labels overlapping the rail
  and the stamp overlapping the balance base, both repositioned. `&` escape check clean, XML parses,
  ffmpeg output verified as WebP 1200x630, 31 KB.
- Cross-links: 4 internal `/posts/` links, all resolve; slug unique; no `{% post_url %}`, no bare
  `cover:` key, no `.png` image path.
- Publish: `cf189f3..22c35da` pushed; `git ls-tree origin/main` shows both post blobs and the cover
  WebP; the Actions run for `22c35da` **completed success**; both permalinks returned **200** and the
  served HTML carries the title tags and cover paths.

**Backfill folded into this run (Oct 29):** `2026-10-29-ivf-index-sizing-recall-budget.md` and its
cover were sitting **untracked** in the working tree, so the Oct 29 post had never been published.
It was verified before committing: style PASS (2,360 words), and all 4 python fences run with
`uv run --with=numpy` with all 4 quoted ` ```text ` outputs byte-identical. Only its calendar note
was missing. That gap is now closed.

**Days still unpublished, to be honest about the gap:**
1. **Oct 30 (Friday)** and **Oct 31 (Saturday)** have no posts. The lane rotation would put Lane A
   on Oct 30 and Lane B on Oct 31, but both dates are now in the past, so they are backfills, not
   scheduled posts. Every calendar day since Oct 28 is otherwise accounted for.
2. Neither date may reuse the support-dosage study (consumed here), the TB open-weights deployment
   (Oct 28), or the IVF sizing demo (Oct 29).
3. Next-session actions: (a) backfill Oct 30 with a Lane A story, (b) backfill Oct 31 with a Lane B
   tutorial, (c) only then stage the Nov 2–8 queue in `.scheduled/`, leaving Tuesday Nov 3 and
   Tuesday Nov 10 to the `tuesday-ai-update` cron.
4. Reusable artifacts: `~/.hermes/cache/scratch/isda/` (`b1.py` ratio/ceiling/staffing arithmetic,
   `b2.py` power arithmetic, `o1.txt`/`o2.txt` captured stdout, `paircheck.py`, plus `post.txt`,
   `dbh.txt`, `benin.txt`, `kmd.txt`, `ke-ext.txt` extracted sources).
5. AI Crime Watch engine and finisher remain paused (since Sep 16) per the "no more dark content"
   mandate.


---

**Publishing note (2026-11-01, backfill of Oct 30 and Oct 31).** Both missing days are now closed,
and the reason they were missing is recorded in `executions.db` rather than guessed: `blog-poster`
(job `137b7dcf653c`) failed on Oct 30 with `TimeoutError: Cron job 'blog-poster' idle for 0s
(limit 600s)` and ended `unknown` on Oct 31 with `Scheduler restarted after this execution's owner
exited before finishing`. Neither fire produced a post, so both dates needed real backfills.

| Date | Slug | Lane | Anchor / angle | Status |
|------|------|------|----------------|--------|
| Oct 30 (Fri) | `open-weights-download-cost` | A, positive | Mistral Large 4 weights published 29 Oct: what the artifact costs to own | published |
| Oct 31 (Sat) | `passk-eval-reliability` | B, tutorial | pass@k versus pass^k, task-cluster intervals, and eval sizing | published |

**Oct 30, `2026-10-30-open-weights-download-cost.md`** (3,531 body words, style PASS, 0 prose em
dashes). The event is the 29 Oct weights release, not the 6 Oct launch that the Oct 13 and Oct 27
Tuesday roundups already covered, and the angle is deliberately the download side rather than
capability: every artifact size in the post was measured by summing the Hugging Face API's file
sizes on 1 Nov (FP8 checkpoint 1,060.6 GB, NVFP4 610.1 GB, GGUF Q4_K_M 634.8 GB, Q2_K 380.7 GB,
IQ2_XXS 297.7 GB, unsloth UD-IQ1_S 233.0 GB, BF16 2,098.9 GB), and the hardware-fit table is
arithmetic on published accelerator capacities. Licence read from the repo's `LICENSE` (modified
MIT; MaaS carve-out; internal use and embedded end-user features exempt), architecture read from
`config.json` (72 layers, 128 routed experts with 4 active, 512-value latent KV, 1,048,576 context).
Two verified discrepancies are recorded in the post: the card says 3,800 training GPUs against
CNBC's 4,000, and 49B routed parameters against the launch coverage's 52B (52B includes embeddings
and output). Cover: `cover-open-weights-download-cost.webp`, a size-ladder metaphor with measured
values, no neural-net cliche.

**Oct 31, `2026-10-31-passk-eval-reliability.md`** (3,893 full / 2,658 excluding code, style PASS,
0 prose em dashes, 4 python blocks). Written by a drafting subagent, then verified in the parent:
all four fences re-executed in a fresh interpreter each, stdout byte-identical to the quoted
` ```text ` blocks (md5 `108cad6c`, `5f83b7d5`, `05fa2b78`, `ec7d8f67`, stable across repeat runs),
`verify-post-code.py` `OK: all blocks ran`, and every quoted figure re-checked against a fresh PDF
fetch of the four sources (τ-bench 2406.12045: pass^k definition, "<50%" and "pass^8 <25%" in
retail, ">60% average task success", "at least 3 trials per task", 115 retail / 50 airline tasks,
v1 17 June 2024; AI Agents That Matter 2407.01502: the "scientifically meaningless methods such as
retrying" sentence, author list, AlphaCode 0%→15%→30%; Adding Error Bars 2411.00640: DROP
9,622/588, 1.34 vs 0.44 at ratio 3.05, the pooled-SE and `E[σ²]/K` quotes; Codex 2107.03374:
equation 1, the Figure 3 "numerically stable" script, "results in a consistent underestimate" and
"doesn't fully close even when n > 5k"). Two child errors were caught by that audit and fixed
before commit (a 1.8x claim that is 3.3x, and "four doublings of compute" where 16→1,024 is 64x).
Abadie 2022 and Efron 1979 are cited at reference-list level only, carrying no quantitative claim,
and are flagged as such in the child's report.

**Lane derivation** is from what shipped, not from a plan: Oct 28 A, Oct 29 B, Nov 1 A, so Oct 30
= A and Oct 31 = B. Neither backfill reuses the support-dosage study, the TB deployment, the IVF
demo, or any earlier anchor.

**State after this run:** every calendar day from Sep 16 (when the positive/tutorial lane started)
through Nov 1 now has a post. `.scheduled/` remains empty by design, because the daily cron is
self-contained since Sep 16 and writes its own post when the queue is empty. Nov 2 is the next
`blog-poster` fire (14:05 EAT) and Nov 3 belongs to `tuesday-ai-update`, so no queue staging is
needed and staging one would risk a duplicate.

**Nov 2, `2026-11-02-chunk-boundary-damage-rag.md`** (Lane B tutorial, 4,387 full body words /
2,622 excluding code, style PASS with 0 prose em dashes, two python blocks). Lane derivation: Nov 1
was Lane A (human-support dosage), Oct 31 was B, so today alternated back to B. Subject: what a chunk
boundary destroys in a RAG index. New measurement rather than a re-quote: the corpus is the blog's own
161 posts (2,485,607 characters, 621,688 o200k tokens, 4.00 characters per token), with atoms defined
as fenced blocks, whole tables, table rows and figure-bearing prose sentences. Headline results, all
reproducible from the post's first block: a 400-character fixed window keeps 19.8% of fenced blocks,
8.0% of tables and 54.0% of figure sentences, and answers 54.5% of 200 lexical probes; 800 characters
(the 200-token size Chroma measured as best) gets to 48.8% / 35.0% / 76.9% and 78.5%; fences-and-tables-
protected sentence packing gets 100% / 100% / 100% and 97.5% at 1.00 duplication. The budget sweep
(400-2,400 characters) shows size before boundary: 30.3% of all code survives at 400, 89.1% at 2,400.
External anchors, each body-verified: Chroma "Evaluating Chunking Strategies" (9% recall spread, the
200-token recursive result, the 800/400 Assistants default scoring lowest), Anthropic contextual
retrieval (35% / 49% / 67%, chunk boundaries listed first), Lost in the Middle (arXiv 2307.03172),
Pinecone's chunking guide, and LangChain `TextSplitter` defaults read from source (`chunk_size=4000`,
`chunk_overlap=200`, `length_function=len`). Verification: both python fences re-run in a fresh
interpreter, stdout byte-identical to the quoted ` ```text ` blocks (2/2), `verify-post-code.py` "OK:
all blocks ran", quoted-output pairing checked inline because the post uses tagged output fences.
Cover: `assets/blog/cover-chunk-boundary-damage-rag.svg` -> `assets/img/cover-chunk-boundary-damage-rag.webp`
(25 KB, 1200x630, verified with `file`), metaphor is a document column cut by two dashed chunk seams
with one sentence sliced across a seam, not a neural-net or shield cliche.

**State after this run:** every calendar day from Sep 16 through Nov 2 has a post. `.scheduled/`
remains empty by design (the daily cron is self-contained). Nov 3 is a Tuesday, owned by
`tuesday-ai-update`; the next `blog-poster` fire is Nov 4 and should alternate to Lane A (positive AI
story, recent <=21 days, 2+ body-level sources). No queue staging is needed and staging one would risk
a duplicate. Reusable artifact for a future chunking/RAG post: the atom-survival script in this post
runs in about 12 s on the corpus and needs no third-party packages except `tiktoken` for the
characters-per-token conversion.

**Nov 4, `2026-11-04-gemma-for-teachers-africa.md`** (Lane A positive AI story, 3,988 naive body
words / 3,173 excluding fences, style PASS with 0 prose em dashes, 3,988 measured before any trim
against Lane A siblings measured the same day: Oct 22 3,477, Oct 25 2,919, Oct 28 3,544, Nov 1 3,820,
so the post ships 4.4% over the top sibling on the fact-dense precedent). Lane derivation: Nov 2 was
Lane B (chunk boundaries), Nov 1 Lane A, so Nov 4 alternated back to A. Anchor: the 4 November 2026
Google Africa blog announcement that Fab AI will lead a cohort of local innovators in Kenya, Ghana and
South Africa building classroom tools on open Gemma models, jointly funded by Google.org and the Gates
Foundation with compute credits from Google DeepMind. Verified figures: first phase targeted at up to
500 teachers and 15,000 students, stated ceiling above 2 million learners, publication of datasets,
evaluation suites and open models promised; Google.org's 3 November post puts the wider round at over
$9.5M across five organisations (CUNY CITE, Fab AI, Krause Center for Innovation, Teaching Lab
Coherence OS, 1EdTech Global); AI Educator Series expands from South Africa with SACE, then Nigeria,
Kenya and Ghana in 2027 with Ubuntu Hub. Evidence base is the Sierra Leone trial in the DeepMind
technical report (May 2026), re-read from the PDF: 12 government junior secondary schools in Port Loko
District, 9 weeks 6 Oct to 5 Dec 2025, 48 classrooms, N=1,763 students aged 13+, balanced panel 1,423,
24/24 cluster split, pre-registered AEARCTR-0016651; ITT +0.258 SD (95% CI [0.027, 0.488], p=0.029),
+0.016 SD per hour (CI [0.002, 0.031]), +0.380 SD treatment-on-treated at 12 hours (CI [0.040, 0.719]),
heterogeneity +0.195 SD per baseline SD (CI [0.074, 0.315]); 69.0% of 871 treatment students reached
12 hours, treatment average about 15 hours; baseline reading about -1.35 SD in both arms; attrition 124
of a 1,547 baseline sample with 214 entrants. Gemma 4 facts from the model card and docs memory table
(Apache 2.0, five sizes E2B/E4B/12B/26B A4B/31B, 128K small / 256K medium context, mobile builds via
LiteRT-LM; E2B 11.4/5.7/2.9/1.1/0.84 GB across BF16/SFP8/Q4_0/mobile/mobile-text-only). Fab AI's seven
education benchmarks are cited from its own leaderboard pages. Verification: both python fences re-run
in fresh interpreters, stdout byte-identical to the quoted ```text blocks (2/2, md5 27a5c0b8 and
b7e25235, block 1 deterministic across repeat runs), `verify-post-code.py` "OK: all blocks ran", every
/posts/ link resolved against _posts/, no post_url tags, no `cover:` key, image path ends .webp. Cover:
`cover-gemma-for-teachers-africa.webp` (34 KB, 1200x630, `file`-verified), metaphor is a shared tablet
split into five learner slots beside a phonics ladder and a memory bar, no neural-net cliche. Sources at
body level: Google Africa blog (primary, same-day, no independent coverage existed at publish time),
Google.org products blog, DeepMind technical report PDF, Stanford SCALE repository entry for the trial,
Gemma 4 model card, Fab AI benchmark pages.

**State after this run:** every calendar day from Sep 16 through Nov 4 now has a post; Nov 3 was the
Tuesday roundup and today's Lane A closed the gap. `.scheduled/` is empty by design. The next
`blog-poster` fire is Nov 5 and should alternate to Lane B (tutorial, runnable code, quoted stdout).
Reusable artifact for a future education/early-reading post: the decodability scorer in
`_posts/2026-11-04-gemma-for-teachers-africa.md` is stdlib-only, runs in milliseconds, and accepts any
cumulative scope-and-sequence plus passage pair, so a follow-up post on multilingual phonics (Kiswahili
syllable structure, for instance) can reuse it instead of rebuilding the matcher. Do not repeat the
"Sierra Leone Guided Learning" anchor, the Gemma device-memory arithmetic, or the Fab AI benchmark
inventory in the next Lane A slot; the 500-teacher cohort's own eval-suite release is the obvious
follow-up when it lands.

**2026-11-05 — Lane B (tutorial), `lora-rank-budget`.** Lane derivation: Nov 4 was Lane A
(`gemma-for-teachers-africa`), Nov 3 the Tuesday roundup, Nov 2 Lane B, so today alternated back to B.
Topic: LoRA's two budgets, rank and coverage. No prior LoRA/PEFT fine-tuning tutorial existed in the
corpus (grep for `lora|fine.tun` only returned mentions inside roundups and incident posts), so this
fills a real curriculum gap rather than re-cutting a covered topic. Three self-contained blocks, all
stdlib/numpy, all executed: (1) parameter and optimizer arithmetic computed from the published
Qwen3-8B and Qwen3-0.6B `config.json` files (4096/36 layers/8 KV heads/12288 FFN, and
1024/28/8/3072, vocab 151,936, untied and tied), yielding 8.191B and 0.537B totals, 3,833,856 params
for rank 8 over q,v (0.05%), 21,823,488 all-linear (0.27%), 0.35 GB of optimizer state at a 16
bytes/trainable convention against 131.1 GB for the same accounting on the full model; (2) planted
rank-8 recovery, error 0.8684 at r=1, 0.5011 at r=4, 0.2827 at r=6, 0.0000 at r=8, trained update's
singular values reproducing the planted spectrum with zeros behind it; (3) rank-8 core plus 3%
full-rank detail, r=4 0.5334, r=8 0.1020, r=16 0.0791, unconstrained 0.0000, with update energy
outside the planted subspace 0.20/0.29/0.70/1.31%. Figures verified body-level in the PDFs, not from
snippets: LoRA Table 6 (WikiSQL 73.4 at r=1 vs 73.5 at r=64 for {Wq,Wv}; MultiNLI 91.3 vs 91.4) and
the GPT-2 E2E peaks at r=16 validation loss / r=4 BLEU; QLoRA appendix A.1 ("LoRA r is unrelated to
final performance if LoRA is used on all layers", all-linear required to match 16-bit, alpha
proportional to learning rate); Biderman et al. 2024 (perturbation rank 10-100x higher than typical
adapters, ranks 16-64 insufficient for code, rank 256 all modules, LR range 5e-5 to 5e-4); Shuttleworth
et al. 2025 intruder dimensions; Park 2026 threshold r(r+1)/2 > KN collapsing to 1 for binary; PEFT docs
for default targets, zero-init B, and `lora_alpha/r` with the sqrt(r) rank-stabilized variant; Unsloth
guide for practitioner rank/alpha ranges; Raschka for the 33% memory / 39% runtime QLoRA trade. Post
shipped 3,788 full body words / 2,682 code-excluded, inside the Nov 2 (4,454/2,689) and Oct 31
(3,886/2,651) sibling band; prose-style checker PASS at 0 prose em dashes, 0 title-case headings, 0
emoji; `check-quoted-output` pairing run inline (the post tags output as ```text) reports 3/3 blocks
byte-identical, md5 a2fdd3ff / 6daf2bcc / 8fbaddde reproduced on a second run; `verify-post-code.py`
"OK: all blocks ran". Cover `cover-lora-rank-budget.webp` (26.7 KB, 1200x630, `file`-verified): a frozen
weight slab beside two thin adapter plates with a rank dial and an error curve flattening above zero, no
neural-net cliche. Commit 28442f6.

**State after this run:** every calendar day from Sep 16 through Nov 5 now has a post; `.scheduled/` is
empty by design. Next `blog-poster` fire is Nov 6 and should alternate to Lane A (one verified positive
AI story, <=21 days old, 2+ body-level sources, non-Western preferred). Do not re-run the LoRA rank
topic; banked follow-ups if a Lane B slot needs one: (a) an rsLoRA/alpha sweep measured on the same
synthetic harness (the scaling lemma is already in the post), (b) a QLoRA 4-bit adapter quality ladder
if a GGUF plus llama.cpp build is available locally, (c) a coverage ablation (attention-only vs MLP-only
vs all) using the same planted-subspace machinery. The synthetic harnesses are cheap to re-run and
deterministic, so any follow-up should reuse them rather than re-deriving.

**2026-11-06 — Lane A (positive story), `crop-model-seven-countries`.** Lane derivation: Nov 5 was Lane B
(`lora-rank-budget`) and Nov 4 Lane A, so the day alternated back to A. Story: on 3 November 2026 the UNDP
AI Hub for Sustainable Development and DeepLeaf (Casablanca, Morocco) launched an AI foundation model for
food security, built on DeepLeaf's African-developed model already validated in Kenya, Morocco and Italy;
local agritech startups in Italy, Morocco, Tunisia, Kenya, Ghana, Tanzania and Rwanda will build on the one
shared model, data shared by consent, open components returned as digital public goods. Differentiation:
not another "AI helps farmers" piece, and not a repeat of Nov 1 (`human-support-dosage-ai-farm-advice`) or
Oct 22 (`sorghum-pangenome-genomic-selection`) — the angle is what a published 96 percent field-validated
accuracy has to survive when the same weights meet seven different disease mixes (prevalence-adjusted
precision, prior shift, operating-point choice, and audit sizing). Body-level sources: the UNDP Rome
release of 3 Nov (fetched through `r.jina.ai`, the live URL 403s to curl), a second UNDP Rome readout
confirming the foundational model was opened for local founders and that it "now reaches millions of
farmers", the UNA Boulder write-up (96 percent, under three seconds, hub compute figures), The Next Africa
interview (80 crops, 1,000+ disorders, Hassad 35,000 farmers, Grupo Versa 200,000, Crédit Agricole du Maroc),
and the IRCAI Top 100 entry (55+ crops, 800 anomaly types). The 55+/80 crop and 800/1,000 disorder figures
disagree across sources and the post says so, attributing each. Four self-contained stdlib blocks, all
executed: (1) prevalence table at sensitivity 0.92 / specificity 0.97 giving accuracy 0.969 at 2 percent
prevalence against precision 0.385, and 0.958 against 0.911 at 25 percent; (2) planted six-class Gaussian
model with exact integration, accuracy 0.908 to 0.941 when the local mix is applied while viral precision
falls 0.873 to 0.774 and nutrient precision 0.804 to 0.676, then 0.946 after prior correction with viral
recall 0.87 to 0.81 and nutrient 0.75 to 0.66; (3) threshold sweep at 5 percent prevalence, the 0.80
precision constraint catching only 22.7 percent of cases (77.3 percent missed) and the sensitive setting
costing KES 135,908 per 1,000 plants at an assumed KES 400 a confirmation; (4) power arithmetic needing 182
confirmed cases per class to detect a 7-point recall drop, 6,067 photos at 3 percent prevalence, 42,469
photos across seven separate audits. Post shipped 4,241 full body words / 3,191 code-excluded, inside the
Nov 1 (3,820/3,054) and Nov 4 (3,988/3,173) sibling band; prose-style checker PASS at 0 prose em dashes,
0 title-case headings, 0 emoji; `check-quoted-output.py` PASS 4/4 byte-identical; a separate prose-figure
assertion checked 29 quoted figures against fresh stdout (PASS) and all four blocks hashed stable across
two runs (d8941df1 / 5a2d39fe / db757dac / 1e2db194). Cover `cover-crop-model-seven-countries.webp`
(37 KB, 1200x630, `file`-verified): one weight slab with a "96% accuracy, measured somewhere else" stamp
on the left, a dashed border with KE MA IT TN GH TZ RW gates in the middle, seven stacked class-mix bars on
the right. Commit 562f725; Actions run for that SHA completed success; permalink 200 on first check.

**2026-11-07 — Lane B (tutorial), `model-cascade-escalation-budget`.** Lane derivation: Nov 6 was Lane A
(`crop-model-seven-countries`) and Nov 5 Lane B, so the day alternated back to a tutorial. Technique:
cascade routing sized by the escalation rate, not by model choice — cheap model answers first, a
reliability score decides what pays for the big model. Differentiation: not calibration (Oct 7), not
paired eval statistics (Oct 21), not the semantic cache (Oct 18), not download cost (Oct 30); the angle is
the escalation budget plus what the stop rule's discrimination is worth, measured as random versus
confidence versus oracle at one matched cost. Body-level sources (both PDFs fetched and grepped, not
snippets): FrugalGPT arXiv:2305.05176 — section 3 for `g(q,a)` in [0,1] and the threshold router with the
budget-constrained mixed-integer formulation, HEADLINES at 0.857/$33.1 versus 0.872/$6.5 (80 percent cut,
1.5 points up), Table 3 at 98.3 / 73.3 / 59.2 percent for the cost of matching the best individual model,
and MPI of 6 percent (HEADLINES) / 13 percent (COQA) for cheap-model complementarity; RouteLLM
arXiv:2406.18665v4 (ICLR 2025) — the alpha cost threshold in 3.2, PGR/APGR/CPT definitions, Table 6 at
3.66 and 2.49 (MT-Bench, 95 percent of GPT-4 quality), 1.41 and 1.14 (MMLU), 1.49 and 1.27 (GSM8K),
appendix D for $24.7 versus $0.24 per million tokens, Table 7 for router overhead (BERT $3.19 per million
requests at 69.62 req/s). Four self-contained stdlib blocks, all executed: (1) escalation-to-cost table
(10 percent costs 11.0, 20 percent 21.0, 100 percent 101.0) and the break-even gains (+0.990 if an error
costs 100 cheap queries, +0.198 at 500); (2) planted traffic (`d = u**2`, cheap 0.763 / strong 0.906) at a
20 percent budget giving random 0.792 (PGR 0.200), confidence 0.824 (0.426), oracle 0.932 (1.183, above
strong-alone through complementarity); (3) scorer-noise sweep needing 16.7 / 17.2 / 20.0 / 25.1 percent
escalation to hold 0.815, plus the fixed-threshold drift from 20.4 percent and 0.825 down to 14.4 percent
and 0.806 under a 1.3x recalibration; (4) per-million-query bill of $24,700 / $240 / $4,439 and $24,940
for run-both-then-decide, with router overhead at 0.0129 percent of the strong bill. Post shipped 3,863
full body words / 2,747 code-excluded, inside the Oct 31–Nov 5 sibling band (3,788–4,454 / 2,651–2,689;
2.2 percent over the code-excluded top, accepted as citation-dense). prose-style checker PASS at 0 prose
em dashes, 0 title-case headings, 0 emoji; `check-quoted-output.py` not applicable because the post uses
`text` fences, so the inline pairing check was run instead and confirmed 4/4 byte-identical;
`verify-post-code.py` ran all four blocks clean. Cover `cover-model-cascade-escalation-budget.webp`
(23.7 KB, 1200x630, `file`-verified): a funnel of queries hitting a red gate at the neck, 83 percent
deflected into the cheap bin at $240 per million, 17 percent falling through into the big-model chamber at
$4,439 per million, with strong-alone $24,700 below. Commit 0e6b015; Actions run for that SHA completed
success; permalink 200 on attempt 4 (~50s of CDN propagation); cover WebP served 200 at 23,690 bytes.

**2026-11-08 — Lane A (positive story), `words-in-enzymes-out-protein-design`.** Lane derivation: Nov 7 was
Lane B (`model-cascade-escalation-budget`), Nov 6 Lane A, Nov 5 Lane B, so the day alternated back to a
positive story, which matches the previous note's instruction. Story: two independent groups crossed into
functional de novo protein design within a month. Pinal (Westlake University, *Nature*, DOI
10.1038/s41586-026-11205-z): a 16B-parameter model that designs proteins from natural-language prompts,
trained on 1.7 billion synthetically annotated protein-text pairs built from 135 million sequences, two
modules (T2struct then SaProt-T), four tasks (fluorescent protein, PET hydrolase, alcohol dehydrogenase,
metabolic H-protein), H-protein raised product titre 1.7-fold over native *E. coli* in a CO2-fixation
pathway without iterative optimisation. De novo proteases (Institute for Protein Design, University of
Washington, two *Nature* papers on 14 October 2026, DOIs 10.1038/s41586-026-11167-2 and
10.1038/s41586-026-11143-w): RFdiffusion variant keeps the zinc or cysteine catalytic core and designs the
pocket and scaffold, 13 of 69 cysteine designs cut their target (19 percent), 36 percent of 135 zinc
designs cut theirs, refinement made the best zinc protease cut 30x faster, and designed proteases cleaved
full-length TDP-43 (ALS), amyloid-beta fragments and serum amyloid A, with no human trials. Differentiation:
first protein-design post on the blog (siblings cover genomics, not design: Sep 26 AlphaGenome, Oct 22
sorghum pangenome), and the angle is the published hit rate plus its denominator, not the headline.
MORENA was considered and rejected as already covered on Oct 8; CommonLingua rejected as April 2026 (too
old for the 21-day window); a Nigeria MAZU op-ed rejected as Sep 27 and opinion-grade.
Body-level sources: three Nature abstract pages fetched and quoted (numbers above come from the abstracts,
not secondaries), plus phys.org (16 and 8 November), C&EN (20 October) and Ars Technica (14 October) for
the mechanism description. Four self-contained stdlib blocks, all executed: (1) Wilson 95 percent intervals
on all four ratios, cysteine [0.114, 0.296] overlapping fluorescent [0.006, 0.172], which is the post's
central point; (2) generation funnel, 50,000 generated to 29 tested = 0.058 percent of the batch, $2,320
versus $4,000,000 at an assumed $80 per construct (1,724x), and tests-for-one-hit of 66 / 9 / 12 / 6; (3)
proteome window arithmetic, 1,245 / 62 / 3.1 / 0.155 / 0.008 chance matches by site length, cysteine
frequency 2.17x rarer than uniform; (4) budget from the interval, $30,080 to $1,040 per working design on
the 29-design result (28.9x spread) and $1,600 to $320 on the 20-design result (5.0x). Post shipped 4,195
full body words / 3,400 code-excluded, inside the Nov 1 to Nov 6 full band (3,820 to 4,241) and 6.5 percent
over the code-excluded top (3,191), accepted because this draft carries more prose and less code than its
siblings. prose-style checker PASS at 0 prose em dashes, 0 title-case headings, 0 emoji;
`check-quoted-output.py` PASS 4/4 byte-identical; `verify-post-code.py` ran all four blocks clean; a
separate prose-figure assertion matched 38 of 39 quoted figures against fresh stdout, the miss being
"1,245" printed as `1245.000` (thousands separator only). Cover
`cover-words-in-enzymes-out-protein-design.webp` (25,150 bytes, 1200x630, `file`-verified VP8): a prompt
card on the left naming one protein, a dashed arrow into a chain of eight amino-acid beads, a blade landing
on a single highlighted bond with the chain split into two fragments, and three stat panels (13 of 69, 36
percent, 1 of 29). Commit cf25e60; Actions run for that SHA completed success; permalink 200 on the first
check; cover served 200 at 25,150 bytes.

**State after this run:** every calendar day from Sep 16 through Nov 8 now has a post; `.scheduled/` is
empty by design. Next `blog-poster` fire is Nov 9 and should alternate to Lane B (tutorial). Do not repeat
the crop-diagnostics, teacher-model, cascade-routing or protein-design topics. Banked Lane B follow-ups if
that slot needs one: (a) the same cascade harness with a learned router scored on pre-call features (mean
log-prob, answer length, retrieval score, self-consistency) measured against the confidence baseline, (b)
enforcement of a hard escalation-budget cap and the quality cost of the cap, (c) writing the escalated set
back out as a fine-tuning corpus and measuring the escalation rate falling across successive cheap-model
versions.

**2026-11-09 — Lane B (tutorial), `annotation-budget-language-classifier`.** Lane derivation: Nov 8 was
Lane A (`words-in-enzymes-out-protein-design`), Nov 7 Lane B (`model-cascade-escalation-budget`), Nov 6
Lane A (`crop-model-seven-countries`), and the Nov 8 note said this slot should alternate to Lane B.
Gap check: no prior post covers annotation budgets, learning curves or active learning; a grep of slugs
and headings for `active learning|annotation budget|label budget|uncertainty sampling` returned nothing.
Nearest siblings are `annotator-agreement-before-you-train` (how many annotators and how well they agree,
not how many items), `low-resource-nlp`, `fine-tuning-african-language-llms` and
`morena-open-african-language-model-tokenizer`; the tutorial's angle is the budget measurement itself, so
the intro names those siblings' scope and does not repeat them.

Anchors. (1) arXiv 2609.37882, Vangala, Guda, Peddi and Vangala, *How Many Labels Does a Language Need?*,
submitted 29 Sep 2026, body-fetched as HTML and sliced locally (the extract script returns page-head for
this URL, so it was curled and tag-stripped into scratch). Verified body figures: char n-gram TF-IDF plus
linear SVM on two cores and 7 GB, 28 language-task pairs over MasakhaNEWS (16 languages) and AfriSenti
(12); 100 labels reach 72 percent of full-data macro-F1 and 400 reach 90 percent; raw n95 median 800 with
range 200 (chiShona) to the full training set (Tigrinya, Oromo, Rundi, Lingala, Luganda), fitted n95 median
575 with most languages between 400 and 900; sentiment still improving at full size in 11 of 12; pooling
adds 0.20 macro-F1 at 25 target labels for news (up to 0.43 for Lingala) and 0.08 for sentiment, decays to
zero by 800 labels, hurts at full size in 9 of 16 news and 8 of 12 sentiment languages, and 25 target labels
plus pooled data match 100 to 400 monolingual; zero-shot transfer recovers a median 13 percent (news) and
4 percent (sentiment) of the floor-to-full gap; monolingual training 0.1 to 6 seconds per language versus
18 to 53 seconds pooled; MasakhaNEWS few-shot at about 93 percent of full performance from ten examples per
label with a large model and pattern-exploiting training, which the paper phrases as "40 labels and a GPU
or 400 labels and a laptop". The paper explicitly did not study active learning, which is the gap this post
fills. (2) Findings of EACL 2026, Dossou, Arous, Durand and Cheung, *Active Learning with Non-Uniform Costs
for African Natural Language Processing*, pages 6644-6656, abstract body-verified: annotation costs vary
with task complexity, annotator expertise and data availability, most AL frameworks assume uniform costs,
KnapsackBALD combines BatchBALD with a 0-1 knapsack objective and beats seven baselines across three cost
scenarios on MasakhaNEWS, with the gap widening as cost imbalance grows. (3) Settles survey and modAL docs
for the least-confident/margin/entropy definitions.

Fixture and measured results (stdlib only, deterministic, md5 stable across repeat runs). Synthetic
five-class news corpus, skewed priors 30/25/20/15/10, 16 percent label noise in train, clean 150-document
test, 84 percent background words, char-3gram multinomial NB. Full-data macro-F1 0.880, majority-class floor
0.092. Curve: 25 labels 0.375 (42.7 percent of full), 50 0.586, 100 0.690 (78.4), 200 0.833 (94.8), 400 0.878
(99.9); marginal gains +0.314, +0.144, +0.045. Power-law fit a=1.058, b=3.293, c=0.49, rmse 0.015, fitted
n95 = 245, with the asymptote above 1.0 noted in the post as a short-curve artifact rather than a result.
Active learning at budget 100 from a 20-label seed, three seeds: random 0.751 (spread 0.097), least-conf
0.797 (0.018), margin 0.738 (0.029), balanced 0.803 (0.041); no strategy clears random's own seed spread, so
the post publishes the null result and sells the two effects that do hold, variance reduction and class
coverage (smallest class 6 labels under least-confidence versus 12 under random and balanced). Transfer:
unrelated-root source recovers 14.9 percent of the gap, close to the paper's 13 percent median, and adds
+0.145 / +0.129 / +0.030 at 25 / 100 / 400 target labels; shared-root source scores 0.908 alone, 103.7
percent of the gap, which the post frames as a leakage alarm rather than a win.

Verification. prose-style checker PASS: 2,034 prose words, 0 prose em dashes, 0 title-case headings, 0 emoji.
`check-quoted-output.py` PASS 3/3 blocks byte-identical; `verify-post-code.py` ran all three blocks clean;
a separate assertion matched 53 of 53 quoted figures against fresh stdout of their own block. Full body
4,230 words, code-excluded 2,165, inside the Nov 5 to Nov 8 full band (3,788 to 4,454) and below the
code-excluded band because this draft is code-heavy at three full harnesses; humanizer pass applied to prose
only with fences diffed byte-identical afterwards. No `post_url`, no `cover:` key, no `.png` paths, all four
`/posts/` links resolve. Cover `cover-annotation-budget-language-classifier.webp` (27,406 bytes, 1200x630,
VP8, `file`-verified): a five-point learning curve on log axes with a dashed 95-percent line, an n95 marker
at 245, and a chip stack showing least-confidence leaving the smallest class at 6 of 100 against random's 12.
Commit 65fc560; Actions run for that SHA went in_progress to completed success (~110s); permalink 200 and
cover WebP 200 on the first check.

**State after this run:** every calendar day from Sep 16 through Nov 9 has a post; `.scheduled/` is empty by
design. Next `blog-poster` fire is Nov 10 and should alternate to Lane A (positive story). Do not repeat the
label-budget/active-learning subject. Banked Lane B follow-ups if that slot needs one later: (a) cost-aware
acquisition with heterogeneous label prices, using the EACL KnapsackBALD paper as the anchor and pricing a
health label against a sports label; (b) language-tagged or upweighted pooling, since the paper's pooled
setting mixes languages without weighting; (c) stopping criteria compared against the fitted n95 with more
budget points per curve.

**2026-11-11 — Lane A (positive story), `ai-classroom-evidence-base`.** Lane derivation: Nov 9 was Lane B
(`annotation-budget-language-classifier`), Nov 8 Lane A (`words-in-enzymes-out-protein-design`), Nov 7 Lane
B (`model-cascade-escalation-budget`), and Nov 10 was the Tuesday cron, so this slot alternated to Lane A.
Gap check: no prior post covers the education causal-evidence corpus or trial power; slugs and headings
grepped for `tutor|classroom|randomized controlled trial` returned nothing on either subject. Nearest
siblings are `gemma-for-teachers-africa` (Nov 4, one teacher-facing deployment read design by design),
`paired-eval-significance` (Oct 21, gating a single comparison) and `goalkeepers-2026-ai-equity-pledge`
(Sep 23, reading four numbers in a funding announcement). The intro names the Nov 4 sibling and states the
differentiation: corpus-level replication and the minimum detectable effect, not one trial's design.

Anchor. SCALE Initiative at Stanford, *The Evidence Base on AI in K-12: A November 2026 Review*, published
10 November 2026, Walker, Fesler, Martinez Claeys, Agnew and Loeb, DOI 10.26300/80wn-ca81, body-fetched as
HTML and sliced locally (the extract script returns the page head for early keyphrases, so the appendix was
pulled with study-specific keyphrases). Verified body figures: 20 papers in the March review to 52 now, +32,
window October 2025 to June 2026; five new U.S. K-12 student-facing studies against none in March; the
authors' own "should not be treated as broadly generalizable across U.S. K-12 settings". Appendix table
entries quoted verbatim: Bastani et al. 2025 (about 1,000 Turkish high school students, four 90-minute
sessions, 48 and 127 percent practice gains, 17 percent unassisted-exam drop, guardrails mitigating);
Kosmyna et al. 2025 (55 participants, 83 against 11 percent unable to quote their own essay); Fischer et al.
2025 (334 German students, 25-minute session); Blasco and Charisi 2025 (122 students, Belgium and Spain);
LearnLM and Eedi 2025 (165 Year 9-10 students, five UK schools, seven weeks); Ferman et al. 2021 (about
19,000 Brazilian students, 178 schools); Wang et al. 2025 Tutor CoPilot (700+ tutors, 1,000 students, 4 p.p.,
p<0.01, 9 p.p. for lowest-rated tutors, about $20 per tutor per year); Demszky et al. 2025 TeachFX (369
teachers, +20 percent focusing questions, no effect on student talk or reasoning); Roy et al. 2024 (259
teachers, 68 English schools, 25 minutes a week, 31 percent); Kim et al. 2021 (234 tutors, 2,220 South
Korean students); Sungu et al. 2026 (193 teachers, 2,816 students, grades 5-12 in Turkiye, one semester, no
change in average exam scores, motivation and confidence down, scores down for students of lower-performing
teachers); Kreijkes et al. 2026 (344 Year 10 students in England, note-taking beat AI-only, chatbot rated
most helpful); Mahinpei et al. 2026 (11 TAs, 88 undergraduates, +11 p.p. feedback likelihood). Cross-checks:
the Bastani SSRN PDF was downloaded and grepped, confirming 48 / 127 / 17 percent, four 90-minute sessions,
"about fifty 9th, 10th, and 11th-grade classes, comprising nearly 1000 students" and the 0.054 degradation;
the Liu et al. EdWorkingPaper 26-1598 abstract confirmed 2,379 undergraduates, 30 instructors, -0.37 SD
grades and -0.90 SD LMS participation; the Eedi 1,179-student ten-school trial and its 14-versus-19 problems
per session came from EdTech Innovation Hub quoting Google's technical report.

Measurements. One stdlib block implements the cluster-RCT variance, the 80-percent-power minimum detectable
effect and effect-size-to-percentile conversion; it runs in 0.02s, prints a deterministic table and its md5
was identical across two runs. Headline outputs: 0.422 SD at 20 clusters per arm with ICC 0.20 and m=30;
356 schools per arm (712 total, 21,360 students) to detect 0.10 SD at the same ICC; 2,848,000 dollars at
4,000 per school; percentile 64.4 for +0.37 SD and 35.6 for -0.37 SD.

Verification. prose-style checker PASS: 2,958 prose words, 0 prose em dashes, 0 title-case headings, 0 emoji.
`verify-post-code.py` ran the single block clean; the pairing check executed the python fence in a fresh
interpreter and matched the `text` fence byte-for-byte, with 14 quoted figures asserted as substrings of that
stdout. Full body 3,876 words, code-excluded 3,302, inside the measured sibling band (full 3,544 to 4,241;
code-excluded 2,916 to 3,390 across Oct 28, Nov 1, Nov 4, Nov 6, Nov 8 and Nov 9). Humanizer pass applied to
prose only. No `post_url`, no `cover:` key, no `.png` paths, all four `/posts/` links resolve. Cover
`cover-ai-classroom-evidence-base.webp` (29,760 bytes, 1200x630, VP8, `file`-verified) is a funnel plot: 26
studies clustered around a green dashed no-effect line that widens with imprecision, one red estimate at
-0.37 SD, and three panels (20 to 52 papers, 0.42 SD at a 20-school pilot, 356 schools per arm for 0.10 SD).
Commit 19861a9; Actions run for that SHA went in_progress to completed success; homepage lists the slug;
permalink 200 and cover WebP 200 at 29,760 bytes.

**State after this run:** every calendar day from Sep 16 through Nov 11 has a post; `.scheduled/` is empty by
design. Next `blog-poster` fire is Nov 12 and should alternate to Lane B (tutorial). Do not repeat the
education-evidence or trial-power subject. Banked Lane B follow-ups if that slot needs one: (a) sizing an
evaluation harness for a paid annotator panel with heterogeneous label prices, using the EACL KnapsackBALD
paper from the Nov 9 note; (b) a power calculator for A/B tests on retrieval quality where the unit of
randomisation is the query, not the document, measured against a paired bootstrap; (c) a stopping rule for
fine-tune comparisons that spends the eval budget on the smallest detectable difference rather than a fixed
item count.

## Publishing note — 2026-11-12 (Thursday, Lane B: AI/ML engineering tutorial)

Slot and lane. Nov 11 was Lane A (`ai-classroom-evidence-base`), Nov 10 the Tuesday cron, Nov 9 Lane B
(`annotation-budget-language-classifier`), so this slot alternated back to Lane B. `.scheduled/` was empty;
no legacy staged file. Slug and headings grepped for `propensity|point-in-time|bootstrap|retrieval` first:
`paired-eval-significance` (Oct 21) gates one comparison, `passk-eval-reliability` (Oct 31) covers what a
score means across attempts, `rag-recall-at-k-denominator` covers the metric's denominator, and
`temporal-validation-fraud-models` (Sep 17) covers leakage from random splits. None covers the *label*
quality of a click log, so the intro names all four and states the differentiation. A first candidate
(a point-in-time feature-join tutorial) was dropped after reading the Sep 17 post, which already walks
through point-in-time features as part of its leakage demo.

Subject. Debiasing click-log relevance estimates with inverse propensity weighting: the position-based
click model, the naive-versus-IPS estimator comparison, why more traffic does not remove bias, propensity
floors (clipping) as a bias-variance decision, where the propensity profile comes from, and how much a
misspecified profile costs. Ends on the CIKM 2026 click-versus-LLM-annotation result and on the
positivity limit (documents never displayed cannot be scored from clicks).

Sources, all body-fetched (PDFs downloaded and read with `pdftotext -layout`, not snippet-level).
Joachims, Granka, Pan, Hembrooke and Gay, SIGIR 2005 — Cornell PDF; Table 2 gives 73.9 / 82.6 percent for
abstracts one and two before a click on link three, 90.6 percent on the diagonal at rank one and 4.3 percent
for rank six, plus the quoted "click substantially more often on the first than on the second link, while
they view the corresponding abstract with almost equal frequency". Joachims, Swaminathan and Schnabel,
WSDM 2017 (arXiv:1608.04468) — position-based propensity model, the `p_r > 0` condition, clipping to trade
bias for variance with cross-validated tau, the "misspecification is conservative" paragraph, and the live
arXiv search-engine result (87 wins / 48 losses / 83 ties against Prod, two-tailed sign test p = 0.001,
seven days of randomized interventions at landmark rank 1). Wang, Bendersky, Metzler and Najork, SIGIR 2016
— uniform permutation for a small fraction of end users, email profile b1 about 0.40 against b4 about 0.15,
with the second corpus flatter. Ai, Bi, Guo and Croft, SIGIR 2018 (arXiv:1804.05938) — swap-based propensity
estimation and the quoted objection that randomized product rankings "may hurt the user experience". Yu,
Bi, Guo, Liu, Wang, Yin and Cheng, CIKM 2026 (arXiv:2511.06635) — click-supervised models better on
high-frequency queries, LLM-annotation models better on middle- and low-frequency ones, hybrid
frequency-aware multi-objective training best at every band.

Measurements. Four stdlib-only blocks, each self-contained, 8 seeds, no wall-clock output.
(1) 120 documents / 3,000 queries: naive rho 0.845, NDCG@10 0.901, RMSE 0.253, bias -0.150; IPS 0.869 /
0.981 / 0.186 / -0.021; naive estimate correlates with the incumbent's own score at +0.396 against +0.077
for true relevance, IPS +0.251; 11 of 120 documents never shown. (2) Volume sweep 300 to 19,200 queries:
naive RMSE 0.260 to 0.250 and bias flat at -0.149/-0.150, IPS RMSE 0.268 to 0.152. (3) Propensity floor:
RMSE 0.186 (none), 0.171 (0.2), 0.163 (0.3), 0.172 (0.4), 0.186 (0.5) with bias growing monotonically to
-0.085. (4) Profile misspecification p**gamma: RMSE 0.253 / 0.198 / 0.186 / 0.479 at gamma 0 / 0.5 / 1 / 1.5,
bias flipping to +0.144 at 1.5, and gamma = 0 reproducing the raw click rate exactly (asserted True).

Verification. Prose-style checker PASS: 2,768 prose words, 0 em dashes, 0 title-case headings, 0 emoji.
`verify-post-code.py` ran 4/4 blocks clean; a fence-pairing check (index 0/1, 2/3, …) confirmed every
Python fence's stdout matches the following `text` fence byte-for-byte, 4/4, and 29 quoted figures were
asserted as substrings of their own block's stdout. Cover `cover-click-log-propensity-debiasing.webp`
(31,694 bytes, 1200x630, VP8, `file`-verified) is a ten-slot list with examination bars shrinking down the
page, 1/p weight badges, and equal bars after weighting. No `post_url`, no `cover:` key, no `.png` path,
all five `/posts/` links resolve. Commit 0cdc422.

**State after this run:** every calendar day from Sep 16 through Nov 12 has a post; `.scheduled/` is empty
by design. Next `blog-poster` fire is Nov 13 and should alternate to Lane A (positive AI story). Do not
repeat the click-propensity subject. Banked Lane A follow-ups if the slot needs one: (a) an Africa/Asia
open-weight release from the last three weeks with a body-verified model card and licence read; (b) the
WHO/health-procurement or screening angle, checking `who-prequalification-cad-tb-ai-screening` and
`tanzania-retina-screening-trial` first; (c) a Kenyan or Nigerian AI deployment with a published
evaluation, differentiated against `ai-african-education` and `ai-african-healthcare`.

## Publishing note — 2026-11-13 (Friday, Lane A: positive AI story)

Slot and lane. Nov 12 was Lane B (`click-log-propensity-debiasing`), Nov 11 Lane A, Nov 10 the Tuesday
cron, so this slot alternated back to Lane A. `.scheduled/` was empty; no legacy staged file. Grepped
`_posts/` for the subject first: the lab's launch appears only as a line item in the Jul 27 roundup and
`africa-ai-spring` (which repeated the "15 startups / equity-free funding" framing), and Satlyt's $8M
seed was covered in the Oct 6 and Oct 20 Tuesday roundups. No post had covered the cohort selection
itself, so the differentiation is stated in the intro: this is a reading of the list, not a funding item.

Subject. The first Google Africa Applied AI Lab cohort, announced 11 November 2026: ten startups from
thousands of applications across 45+ countries, sorted into four clusters by the constraint each removes
(rails: Smile ID, Termii, Vendy; interfaces: AethexAI, Intron, Viamo; physical economy: Agrails, Tolbi;
edge: Crane AI Labs, Satlyt), then two analytical sections: the undisclosed money (no cheque size, VC
partners partly already on cap tables) and a measured on-device memory budget for the "offline on an
affordable phone" claim.

Sources, all body-fetched with `extract-web-text.py` or curl+tag-strip (not snippet-level):
Google Africa Blog cohort post (10 names, 45+ countries, thousands of entries, Gemini/Gemma, four VCs,
December demo day, Accra); the `labs.google` programme FAQ (Gemini/Gemma/Veo pre-release access, no equity
for participating, material-use and in-person demo-day commitments, mid-Sep to early-Dec window, terms
differ per team, "zero-to-one commercialisation platform", the five thematic futures); tech-ish (Satlyt
owns no satellites, multi-satellite sharing not yet shown in orbit as of October, IPRS/eCitizen/BRS on
Smile ID's Kenya page, Termii in Google for Startups Accelerator Africa Class 10, "mostly access" framing,
no disclosed funding amount or second cohort); TechBooky ("should not be described as ten funded deals of
a known size"); AmCham Ghana ($37M commitment, Accra AI Community Center launched July 2025); Launch Base
Africa 3 Nov dataset (about 30 AI-labelled deals, ~$93M disclosed, median ~$1.9M, average ~$4.5M, no pure
AI Series B/C, Healthleap ~41%, Ventures Platform and Norrsken22 listed as AethexAI backers).

Measurements. One stdlib block, self-contained, deterministic (md5 identical across repeat runs), no
wall-clock output: the 4-bit weight arithmetic (0.5625 B/param incl. fp16 scale per 32 weights) and KV
cache per token across four size classes and two RAM budgets. Headline numbers: 2B 4-bit = 1,073 MiB
weights, 132.8 MiB KV per 1k tokens, 3,486 tokens at 1.5 GiB and 11,197 at 2.5 GiB; 4B 8-bit = 4,053 MiB
and fits nowhere; int8 KV halves per-token cost (68.0 KiB, so ~6,972 tokens in the same 463 MiB).

Verification. Prose-style checker PASS: 3,031 prose words, 0 em dashes, 0 title-case headings, 0 emoji
(siblings measured 2,768 and 2,958, so the post is in the current band). `verify-post-code.py` ran 1/1
block clean; fence-pairing check (indices 0/1) confirmed the python fence's stdout matches the following
`text` fence byte-for-byte. Cover `cover-google-africa-applied-ai-lab-cohort.webp` (27,288 bytes,
1200x630, VP8, `file`-verified) is a graticule with ten tiles in four labelled columns, generated by
`tools/gen_cover_applied_ai_cohort.py`; no unescaped ampersands. No `post_url`, no `cover:` key, no
`.png` path, all five `/posts/` links resolve. Commit 5bd5c92.

**State after this run:** every calendar day from Sep 16 through Nov 13 has a post; `.scheduled/` is empty
by design. Next `blog-poster` fire is Nov 14 and should alternate to Lane B (tutorial). Do not repeat the
cohort-reading angle or the on-device memory-budget arithmetic. Banked Lane A follow-ups: (a) the Smart
Africa/FAO Innovate Africa Challenge III winner (Farmerlifeline Technologies, Kenya, US$50,000, announced
Nov 13) if agriculture has not been covered twice already (`human-support-dosage-ai-farm-advice`,
`crop-model-seven-countries`); (b) Enza Capital's $21M first close on the AI Africa Fund; (c) a review of
what the ten cohort companies ship by the December Accra demo day, which is the natural follow-up to this
post.


## Publishing note — 2026-11-15 (Sunday, Lane A: positive AI story)

Slot and lane. Nov 14 was Lane B (`distillation-target-logit-budget`), Nov 13 Lane A, Nov 12 Lane B, so
this slot alternated back to Lane A. `.scheduled/` empty, no legacy staged file. Differentiation stated
in the intro: the Nov 13 post read the Google Applied AI Lab cohort and its "undisclosed money"; this
post uses the same venture dataset only as context and is about fund mechanics, the arithmetic between a
committed dollar and a deployed one.

Subject. Enza Capital's $21m first close on a $60m AI Africa Fund (hard cap $80m), announced 11 November
2026: three states of venture money (committed, called, deployed, reserved), the ten-year fee and opex
drag, first-cheque counts at the fund's own sweet spot, the follow-on reserve recomputed from the firm's
measured 12-of-23 follow-on rate, the one realised exit (Netcare/Quro, R121m for 55.88%, diluting to
46.74%) priced against the $1.1m seed, and the market it is fishing in (AI at 3.9% of 2026 African
startup funding; disclosed AI funding down 90.6% from $170m in 2025 to $16m in H1 2026).

Sources, all body-fetched with `extract-web-text.py` (not snippet-level): Disrupt Africa 13 Nov 2026
(terms, cheque range, 49 companies, Mompi, Quro exit, no LP named); Launch Base Africa 11 Nov 2026
(Windows, Enza Capital III LP, the $93m/30-deal/median $1.9m AI dataset, the 60%-of-global-VC framing,
no large US VC leading an African AI round); TechBuild Africa (independent third write-up, same terms);
Disrupt Africa Sept 2023 ($58m Fund II, 48 investments); enza.capital FAQ (first check $250k-$5m, sweet
spot $500k-$2m, Growth Capital to $20m/company, follow-on into 12 of 23 from Fund I); 1752.vc on Carta's
fund economics (median 2% fee, 75th pct 2.5%, 5-year investment period, 3.4% opex for $1-10m funds);
Launch Base Africa Dec 2025 (Quro deal anatomy: R121m, closed June 2025, 55.88% to 46.74% after ESIP, the
2021 seed); Scommerce/`Africa: The Big Deal` ($2.4bn Jan-Oct 2026, -12%, equity +5%, debt -33%, 343
rounds). The one tension found and stated in the post: the November write-ups call the Quro stake
"controlling", and the December anatomy shows it dilutes below 50%, so the post says both.

Measurements. One stdlib block, deterministic (identical md5 across repeat runs, no wall-clock output):
fee drag on $21m under three schedules ($4.20m fees + $0.71m opex = $16.09m investable, $8.04m primary
after a 50% reserve), first-cheque counts at $0.25m/$0.75m/$1.5m for the first close (32.2/10.7/5.4) and
at the $60m target (91.9/30.6/15.3), the reserve ratio implied by a 52.2% follow-on rate (34.3% at 1x,
25.5% at 2x), and the market ratios (3.9% share, 0.65x, 11.1x, 1.31x, 90.6% fall, $12.7m Quro value at
11.6x its seed). All five `text` fences are byte-identical substrings of that block's stdout.

Verification. Prose-style checker PASS: 2,858 prose words, 0 em dashes, 0 title-case headings, 0 emoji
(siblings measured 2,768 / 3,031 / 3,181, so in band). `verify-post-code.py` 1/1 block clean. No
`post_url`, no `cover:` key, no `.png` path, all four `/posts/` links resolve. Cover
`cover-enza-first-close-arithmetic.webp` (23,792 bytes, 1200x630, VP8, `file`-verified) is a
committed-capital bar split into fee/opex/reserve/primary slices above an 84-slot cheque grid with 11
lit; no unescaped ampersands. Commit da403ac.

**Nov 14 backfill (found and fixed this run).** The Nov 14 post (`distillation-target-logit-budget`) was
written but never committed: `git status` showed it plus its SVG/WebP/generator untracked, and origin had
no 11-14 post. Its code verification had "failed" only because the checker was run without numpy
(`ModuleNotFoundError: No module named 'numpy'`). Re-run under `uv run --with=numpy`, both blocks pass and
each of its two `text` fences matches its own block's stdout. Committed and pushed as 04677cf. Lesson:
a verify failure whose only error is a missing third-party module is a wrong invocation, not a broken
post; re-run under `uv run --with=...` before abandoning a publish.

**State after this run:** every calendar day from Sep 16 through Nov 15 has a published post; origin HEAD
= da403ac; `.scheduled/` is empty by design. Next `blog-poster` fire is Nov 16 (Monday) and should
alternate to Lane B (tutorial). Do not repeat fund mechanics, the fee-drag model, or the distillation
target angle. Banked Lane A follow-ups: (a) the Smart Africa/FAO Innovate Africa Challenge III winner
(Farmerlifeline Technologies, Kenya, US$50,000, announced Nov 13) if the agriculture lane has room after
`crop-model-seven-countries`; (b) what the Google Applied AI Lab cohort ships by the December Accra demo
day, which would close the loop on the Nov 13 post; (c) a body-verified read of any named Enza LPs if a
second close is announced before the 2027 final close.


## Publishing note — 2026-11-16 (Monday, Lane B: AI/ML engineering tutorial)

Slot and lane. Nov 15 was Lane A (`enza-first-close-arithmetic`), Nov 14 Lane B, so this slot alternated
back to Lane B. `.scheduled/` empty, no legacy staged file. Differentiation: the corpus already carries
validation and metric posts (`temporal-validation-fraud-models` = split strategy, `contamination-checks` =
benchmark contamination, `paired-eval-significance` = comparison statistics, `probability-calibration` =
thresholds). None of them covers feature-construction leakage, and nothing in `_posts/` mentioned target
encoding at all before this post (verified by grep for "target encoding", "target-encoding", "KIVI"-style
siblings).

Subject and technique. Target encoding of a high-cardinality level column: the self-inclusion term (a
row's own label enters its feature with weight 1/n_c), why the "1% is negligible" intuition fails at a
2% base rate, the two distinct bugs (self-inclusion in training rows; test rows encoded with their own
labels) and the four numbers that name which one you have, why shrinkage reduces but never removes the
leak, and what scikit-learn's cross-fitting already does. Written as a payments book (merchant_id,
30,000-50,000 transactions) rather than a generic tabular demo.

Sources, all body-fetched (extract-web-text.py), none snippet-level: scikit-learn `TargetEncoder` API
reference (cross-fitting, unseen levels -> target mean, `smooth="auto"`); scikit-learn user guide §8.3
(shrinkage formulas, the "fit does not use any cross fitting ... discouraged" warning, the exact
`fit_transform` vs `fit` asymmetry); scikit-learn example *Target Encoder's Internal Cross fitting*
(50,000 rows: raw 0.0049896314219659565/0.004577621581464908, with cross-fitting
0.8000184677460299/0.7927845601690924, without 0.858486250088675/0.6338211367110548, plus the
"unique identifiers ... should generally be removed" framing); Pargent et al. 2022 via the arXiv abstract
(regularized target encoding best across five algorithms); Micci-Barreca 2001 (smoothing origin — ACM
page is 403 to curl, so cited through scikit-learn's own reference entry and the DOI); MetricGate
*Pitfalls of Target Encoding* June 2026 (leave-one-out + m-estimate recipe); MetricGate *Data Leakage*
April 2026 (target encoding on the full frame listed as train-test contamination); Iakubovskyi, Medium
18 Aug 2026 (50,000 noise IDs, 5-fold CV AUC 0.996 against 0.649 on fresh data).

Measurements. Four `python` blocks, numpy only, each self-contained with its own helpers, all seeded and
deterministic (identical md5 across repeat runs), no wall-clock output. Block 1: naive AUC by rows/level
1/2/5/20/100 = 1.0000/0.9898/0.9601/0.8595/0.6881, fresh-row AUC 0.5004/0.5003/0.5081/0.5031/0.5062,
mean self-weight 1.00/0.50/0.20/0.05/0.01. Block 2: in-sample 0.9639, out-of-fold 0.4969, fresh from
train map 0.5000, fresh self-encoded 0.9582. Block 3 (log-normal popularity, 1,951 levels, median 13,
max 938, 10.0% of levels <=2 rows holding 0.6% of rows): noise naive 0.7407 -> 0.6912 as m goes 0 -> 500
while noise OOF stays 0.4882-0.4940, and the informative column's OOF falls 0.9203 -> 0.8944. Block 4:
`audit_encoding` returns LEAK for the noise column (0.7528/0.5143/0.5009, unseen 0.2%) and ok for the
informative one (0.9347/0.9180/0.9204). Two off-block checks that back prose claims: the between-level SD
of level means at 100 rows/level and a 2% base rate is 0.01427 (so 1/n_c = 0.01 is ~70% of the spread),
and with equal counts the encoding order at m=0 and m=500 is identical (shrinkage is rank-preserving when
counts are homogeneous).

Verification. `check-quoted-output`-style pairing check: 4/4 python blocks ran and their stdout matched the
four ` ```text ` fences byte-for-byte. `verify-post-code.py` under `uv run --with=numpy`: all blocks OK.
Prose-style checker PASS: 3,044 prose words, 0 em dashes, 0 title-case headings, 0 emoji. Word count:
4,902 naive / 3,339 code-excluded — the code-excluded figure sits inside the live sibling band (Nov 14
3,420, Nov 12 2,980, Nov 9 2,165), and the full count is above the 4,431 sibling top only because this
post carries four runnable blocks (1,563 tokens of code) against the siblings' one to two; the rule in the
skill is to compare code-excluded counts when code volume differs. No `post_url`, no `cover:` key, no
`.png` path, all five `/posts/` links resolve. Cover `cover-target-encoding-leakage-audit.webp` (34,066
bytes, 1200x630, VP8, `file`-verified): a merchant-row grid with one tile wired back into itself by a
dashed red loop labelled "its own label, weight 1/n_c", beside AUC bars at 0.96 in-sample and 0.50 on
fresh rows, with the four numbers printed underneath. No unescaped ampersands; text widths checked for
overflow against the 1200px canvas (one strip was split into two lines after the check).

Publish. Commit ddc0ff1, pushed over `ssh.github.com:443`; local and origin HEAD match. Actions run
completed success for ddc0ff11; live permalink https://ml.co.ke/posts/target-encoding-leakage-audit/
returns 200 and the rendered page contains the title, the 0.9639/0.5000 figures, `merchant_id`, the
Micci-Barreca reference and the cover asset.

**State after this run:** every calendar day from Sep 16 through Nov 16 has a published post; origin HEAD
= ddc0ff1 (plus the ATLAS backup commits that land at the same minute); `.scheduled/` is empty by design.
Next `blog-poster` fire is Nov 17 (Tuesday) — owned by `tuesday-ai-update`, so the daily lane should skip.
Then Nov 18 (Wednesday) should alternate back to Lane A (positive story). Banked Lane A follow-ups carried
forward: (a) the Smart Africa/FAO Innovate Africa Challenge III winner (Farmerlifeline Technologies,
Kenya, US$50,000, announced Nov 13) if the agriculture lane has room after `crop-model-seven-countries`;
(b) what the Google Applied AI Lab cohort ships by the December Accra demo day; (c) a body-verified read
of any named Enza LPs if a second close is announced. Do not repeat target encoding, the four-number audit
or the leakage arithmetic.

## Publishing note — 2026-11-17 (Tuesday: weekly AI update lane)

**2026-11-17 — `tuesday-ai-update`. Title: "Tuesday AI Update: 17 November 2026 — Compute gets a passport".**
Lane derivation: Nov 9 was Lane B, Nov 10 Tuesday roundup, Nov 11-16 alternated A/B. This is the
`tuesday-ai-update` cron's own slot. Cover reused as instructed: `/assets/img/cover-global-ai-roundup-july-2026.webp`
(no new SVG this week; the Tuesday prompt pins the generic cover).

**Angle.** Seven regions, one thesis: the US export-control architecture became the week's real story.
Anchor is the Commerce/BIS interim final rule published Monday 16 Nov (licence required for AI chips and
servers going to data centres anywhere that may supply compute to China or the D+5 group; 12M TPP threshold
≈ 750 H100/H200; Malaysia, Singapore, Indonesia, Thailand and Brazil added; 90-day compliance for existing
operators; brokers and go-betweens in scope). Supporting arcs: Pax Silica / San Francisco Declaration signed
by the UAE plus Australia, India, Israel, Japan, South Korea, Qatar, Singapore and the UK (Sunday, in SF);
the Megaspeed raid in Indonesia with empty racks; Anthropic's S-1/A price range ($70-78, 825M Class A, ANT,
pricing 18 Nov, ~$1.02T on 13.09B shares vs ~$1.41T fully diluted); California AG's suit against OpenAI (80
loss-of-control incidents, unfair competition + public nuisance, SF superior court); Huang's 12 Nov
resignation with Colette Kress as interim; Qwen4-Max (2.4T MoE / 71B active / 1M ctx / $1.50-$4.50, hosted
only); Tencent Hy4 Flash (224B total / 12B active / $0.07 per M input); DeepSeek's 16 Nov free-tier caps
citing compute; the first EU AI summit in Dublin on 13 Nov; Ramaphosa's Silicon Valley pitch; Africa funding
$2.4bn YTD vs $2.7bn; Brazil's R$46.3m Prisma programme and Cerebras' >30MW São Paulo lease; Russia's 66MW
vs 199MW Moscow-region build and the loss of ~3% of Yandex cloud customer data.

**Never repeated from Nov 10:** Fable/Mythos 5.2, Kimi K3.1, the Paris children's charter, the Abu Dhabi
OpenAI deals, TICON/Adesina/Senegal hub. G42 Europe & UK was checked and dropped — the launch is June 2025,
not this week. Mistral ML4 was dropped: the release feed carries the 3,800-Grace-Blackwell detail but no
publication date I could body-verify, so it is not in the post.

**Verification.** Every figure body-verified with `extract-web-text.py` against the linked article (TechCrunch,
Guardian, MarkTechPost, Endurance Capital, Moscow Times, Business Day, The National, Intelligent CIO,
BNamericas, Euronews, DEV Community, kingy.ai, BenchLM). DataCamp returned 403 and was replaced by
MarkTechPost for Qwen4-Max. No code blocks in this post, so no runnable-output check applies. Prose-style
checker PASS: 1,234 prose words, 0 em dashes, 0 title-case headings, 0 emoji. Naive body count 1,301 against
the two live Tuesday siblings at 1,097 (Nov 3) and 1,156 (Nov 10) — 12.5% over the newest sibling, accepted
for a seven-region roundup carrying 15 external links. No `post_url`, no `cover:` key, no `.png` path; both
`/posts/` links (`google-africa-applied-ai-lab-cohort`, `enza-first-close-arithmetic`) resolve.

**State after this run:** origin HEAD = 061092f plus the ATLAS backup commits that land at the same minute.
`.scheduled/` remains empty by design. Next `blog-poster` fire is Nov 18 (Wednesday) — should alternate back
to Lane A (positive story). Banked Lane A follow-ups carried forward: (a) the Smart Africa/FAO Innovate Africa
Challenge III winner (Farmerlifeline Technologies, Kenya, US$50,000, announced Nov 13); (b) what the Google
Applied AI Lab cohort ships by the December Accra demo day; (c) a body-verified read of any named Enza LPs if
a second close is announced. Do not repeat the export-control angle, Qwen4-Max or the Anthropic S-1 arithmetic
in next Tuesday's roundup unless there is a genuinely new filing or rule.


## Publishing note — 2026-11-18 (Wednesday: Lane A, positive research story)

**2026-11-18 — `unified-particle-simulator-six-materials`. Title: "Six Materials, One Architecture: What a Unified
Simulator Actually Unifies".** Lane derivation: Nov 12, 14 and 16 were Lane B (tutorials), Nov 11, 13 and 15 were
Lane A, Nov 17 was the Tuesday roundup, so the daily lane alternated back to Lane A. Banked follow-ups considered and
dropped: the Farmerlifeline / Smart Africa Innovate Africa Challenge III win (Kenya, US$50,000, announced 13 Nov)
because the agriculture lane already carries the Oct 22 sorghum pangenome, Nov 1 farm-advice dosage and Nov 6
crop-model seven-country posts; the Google Applied AI Lab cohort angle was published 13 Nov. Chosen instead:
WorldParticle, the MIT/UBC unified particle simulator, news peg [MIT News, 9 Nov 2026](https://news.mit.edu/2026/single-ai-model-simulates-many-substances-behavior-1109)
(paper arXiv:2605.15305, May 2026, scheduled for ACM SIGGRAPH Asia).

**Angle.** The headline reads as one model for six materials; the paper trains six models, one per dynamics category.
The post reads the claim at architecture level (shared Lagrangian particle representation, predictor/corrector step,
token-merge hierarchy), documents the memory ceiling, and runs its own rollout-horizon experiment showing a model
ranking flip between 200 and 800 steps (5-term 1.7315 vs 9-term 0.7839 at h=200; 6.5885 vs 10.8525 at h=800).

**Verification.** arXiv abstract and HTML v4 (per-category training, Table 1 values, 8xA100 training, ~50,000-particle
memory limit, cloth 200-to-250-frame extrapolation, fluid ~7,000 training particles tested denser, baselines
GNS/DeepLagrangian/Neural Operator, ablations, divergence-free regulariser); MIT News 9 Nov (100x protein claim,
particle merging, six phenomena); BioEngineer.org 14 Nov (team, SIGGRAPH Asia venue). TechXplore returned 403 and was
not used. Both code blocks executed with `uv run --with=numpy`; quoted `text` fences match stdout byte-for-byte (2/2,
md5 stable across reruns). Prose gate PASS: 3,092 prose words, 0 em dashes, 0 title-case headings, 0 emoji. Naive body
3,752 / code-excluded 3,179 against the Nov 11-16 siblings at 3,664-4,902 full / 3,107-3,420 code-excluded. No
`post_url`, no `cover:` key, no `.png`; both `/posts/` links resolve. Cover: `assets/blog/cover-unified-particle-simulator-six-materials.svg`
(three material glyphs feeding a four-level token-merge cascade), WebP 1200x630 at 41 KB.

**State after this run.** Commit a781400, pushed over `ssh.github.com:443`; local and origin HEAD match. Actions
"Build and Deploy" completed success for a7814004; live permalink
https://ml.co.ke/posts/unified-particle-simulator-six-materials/ returns 200 with title, cover asset, prompt-info
callout, both python blocks and MathJax present. `.scheduled/` remains empty by design.

**Next-session actions.** (a) Nov 19 (Thursday) should alternate to Lane B (tutorial). Candidates not yet covered: turn
this post's rollout-horizon demo into a reusable evaluation harness (sweep horizons, report per-seed spread), or an
evaluation piece on per-horizon reporting for learned simulators. Do not repeat target encoding, the distillation logit
budget, click-log propensity or the WorldParticle architecture. (b) Open Lane A follow-ups: Farmerlifeline deployment
outcomes after the US$50,000 grant (not the award itself), what the Google Applied AI Lab cohort ships by the December
Accra demo day, and any named Enza LPs if a second close is announced. (c) If Thursday reuses the rollout harness, keep
the single-seed caveat and report min/max across seeds rather than one run.

## Publishing note — 2026-11-19 (Thursday: Lane B, tutorial)

**2026-11-19 — `rollout-horizon-seed-sweep-harness`. Title: "Report the Horizon You Ship: A Seed Sweep Harness
for Rollout Evaluations".** Lane derivation: Nov 12, 14 and 16 were Lane B (tutorials), Nov 11, 13 and 18 were
Lane A, Nov 17 was the Tuesday roundup, so the daily lane alternated back to Lane B. Also closes the first item of
the Nov 18 note's next-session list: turn that post's single-seed rollout demo into a reusable harness with per-seed
spread. Slug checked unique (`grep -xF`), no sibling covers Duffing, seed sweeps or horizon sweeps.

**Technique.** A 3-block harness on a damped Duffing oscillator (RK4 at dt=0.005, cached reference): least-squares
one-step maps fitted on 8 data seeds, swept over horizons 50/200/800/3200, evaluated on a shared 6-IC set, with
paired differences and a seeded 10,000-resample percentile bootstrap, then a `verdict` gate (interval excludes zero
at the horizon, same winner at every reliable horizon, winner holds at the ship horizon). Measured: one-step RMSE
identical to six decimals for both maps (0.000055); marginal seed spread grows 8.6% → 44.8% with horizon; the ridge
variant loses 0/8 seeds at both ends yet "wins" 7/8 at H=200 with a CI spanning zero; `ls8-WINS` at 2/4 horizons vs
`ls64-WINS` at 4/4. Mechanism block confirms the analytic crossover: measured slopes 0.999 (bias) and 0.546 (noise)
against predicted 1 and 0.5, measured crossover between H=400 and H=1600 for a predicted H*=(sigma/b)^2=400.

**Verification.** Seven body-verified anchors: The Well [arXiv:2412.00568](https://arxiv.org/abs/2412.00568) (PDF read
with pdftotext; verbatim CNextU-net one-step advantage dissipating, Table 2 vs Table 3 mismatch, VRMSE mean-predictor
= 1.0), [arXiv:2605.29283](https://arxiv.org/abs/2605.29283) (8 dynamics / 25 regimes / 60,000 measurements),
[arXiv:2605.26324](https://arxiv.org/abs/2605.26324) (rho=0.635, CI [0.621,0.649]),
[arXiv:2108.13264](https://arxiv.org/abs/2108.13264), [arXiv:1909.03004](https://arxiv.org/abs/1909.03004),
[arXiv:1709.06560](https://arxiv.org/abs/1709.06560), [arXiv:2503.07329](https://arxiv.org/abs/2503.07329). All three
code blocks executed with `uv run --with=numpy`; quoted `text` fences byte-identical to stdout 3/3; 33 prose figures
asserted against their own block's stdout (9/9, 8/8, 16/16); block 3 md5 885681e78878ff5f6b7794eae5c370cd stable
across reruns; no timing figures printed. Prose gate PASS: 2,884 prose words, 0 em dashes, 0 title-case headings,
0 emoji. Naive band: 4,468 full / 3,109 code-excluded against Nov 11-18 siblings at 3,664-4,902 full / 2,980-3,420
code-excluded. No `post_url`, no `cover:` key, no `.png`; all four `/posts/` links resolve. Derived arithmetic in
prose re-checked: 1.72% (stated 1.7), 3.17% (stated 3), 44.9% (stated 45), 50 steps at dt=0.005 = 0.25 s.
Cover: `assets/blog/cover-rollout-horizon-seed-sweep-harness.svg` (two mean curves sharing one origin, crossing under
a yellow marker, eight faint per-seed curves), WebP 1200x630 at 19.6 KB.

**State after this run.** Commit 7354477 on top of the ATLAS backup 8874eae, pushed over `ssh.github.com:443`
(port 22 still filtered); local and origin HEAD match. Actions "Build and Deploy" completed success for 7354477a;
permalink https://ml.co.ke/posts/rollout-horizon-seed-sweep-harness/ returns 200 with title, cover, prompt-info
callout, 3 python blocks and MathJax; cover WebP 200 at 19,634 bytes. `.scheduled/` remains empty by design.

**Next-session actions.** (a) Nov 20 (Friday) alternates to Lane A (positive story). Open Lane A follow-ups from the
Nov 18 note are still unused: Farmerlifeline deployment outcomes after the US$50,000 grant (not the award itself),
what the Google Applied AI Lab cohort ships by the December Accra demo day, and any named Enza LPs if a second close
is announced. (b) Do not repeat the Duffing harness, target encoding, the distillation logit budget, click-log
propensity or the WorldParticle architecture. (c) If a later post reuses this harness, the reusable parts are the
cached reference, the shared IC set and the `verdict` gate; the Duffing system is illustrative only.

## Publishing note — 2026-11-22 (Sunday: Lane A, positive story)

**2026-11-22 — `wolof-five-sizes-orange-release`. Title: "Wolof in Five Sizes: What Orange's Open-Weight Release Actually Gives You".**
Lane derivation: Nov 19 was Lane B (tutorial), Nov 18 Lane A, so the daily lane alternated back to Lane A. Subject
checked against the corpus before writing: no sibling covers Wolof model releases, licensing ladders or Orange;
the nearest neighbours are `morena-open-african-language-model-tokenizer` (tokenizer design, Sep 30 material),
`fine-tuning-african-language-llms` (general pipeline) and `translatepsy-afrislm-offline-translation` (release
reading). Differentiation stated in the intro and carried throughout: repository dates vs announcement date, the
size-dependent recipe, the licence ladder across five African-language releases, and deployment sizing from real
configs plus third-party Q4_K_M files.

**What the post argues.** Orange published five Qwen3-based Wolof checkpoints (0.6B/1.7B/4B/8B/14B) on 17 Nov 2026
under CC-BY-NC-SA 4.0 with commercial use by separate terms. HF API creation dates are 9 Oct (8B), 14 Oct (4B, 14B)
and 16 Nov (0.6B, 1.7B), so the repositories predate the release by up to five weeks. The card's 1.7B aggregate table
shows Wolof understanding 0.04 to 0.22 and generation -0.04 to 0.22 against the base, paid for with function calling
0.61 to 0.24 and instruction following 0.50 to 0.25 (false-positive tool calls). Human arena: 12 annotators, 9 tasks x
100 samples, Elo 1051 for the 8B against Gemini-2.5-flash 1112 and 1093 for pro, with Wolof quality within 8 and 4
points respectively. Deployment sizing computed from configs: 0.6B 0.81 GiB, 1.7B 1.47, 4B 2.89, 8B 5.25, 14B 9.01
resident at a 4k context. Licence ladder: MORENA Apache-2.0, InkubaLM and tiny-aya-earth CC-BY-NC-4.0, Oolel-v0.1
undeclared.

**Verification.** Body-verified primaries: orange.com press release (full text incl. the Javaid and Haidara quotes,
the 60-organisation coalition and the six-language roadmap: Lingala, Swahili, Darija, Mooré, Dioula), arXiv:2610.20824
(fetched as HTML and converted; abstract, Section 5, Table 3 narrative, Table 4 arena, appendix E.3 tokenization with
the 0.35 to 0.39 result, appendix F stage-by-stage with the 14B merge 0.47 vs DPO 0.42), the 1.7B and 14B HF model
cards (SFT/DPO tables, licence section, limitations), HF API for repo dates/downloads/param counts/licenses,
TechAfrica News 18 Nov, EdTech Innovation Hub 24 Sep for the Gates coalition, pdfinfo for the 53-page report.
Figures attributed to their owners: 23M speakers comes from the paper (citing Mbaye et al. 2025), download counts are
"at check" on 22 Nov, quantities are GiB throughout. Caught during checking and fixed: tiny-aya-earth language count
(card metadata lists 67, not 101), the licence tally (one commercial, three non-commercial, one undeclared), and a
false "MORENA is the newest" claim.
Both python blocks executed with plain `python3`; quoted `text` fences byte-identical to stdout 2/2 and deterministic
across reruns. Prose gate PASS: 3,156 prose words, 0 em dashes, 0 title-case headings, 0 emoji. Naive band: 3,666 full
/ 3,343 code-excluded against Nov 11-19 siblings at 3,680-4,902 full / 2,980-3,420 code-excluded. No `post_url`, no
`cover:` key, no `.png`; all five `/posts/` links resolve. Cover:
`assets/blog/cover-wolof-five-sizes-orange-release.svg` (five crates of rising size, a dashed NC licence seal, an
evaluation manifest card), WebP 1200x630 at 26.7 KB.

**State after this run.** Commit 4b966fd on top of the ATLAS backup 4416fcb, pushed over `ssh.github.com:443` (port 22
still filtered); local and origin HEAD match; both the post blob and the cover WebP confirmed on origin.

**Gap inventory — two calendar days missing.** `_posts/` runs 1-19 Nov continuously, then 22 Nov. There is NO post for
**Friday 20 November** or **Saturday 21 November**; the daily cron did not produce them. Today's run published one post
only by design, so those two days remain unfilled and need backfill files written directly to `_posts/` with their own
dates (the daily cron dates forward and cannot fill them).

**Next-session actions.** (a) Backfill Nov 20 and Nov 21 as two files in `_posts/`: 20 Nov Lane A (candidates not yet
covered: Orange's own lineage to Lingala/Swahili/Darija, an Aya/tiny-aya update if one ships, or the coalition's first
published benchmark set) and 21 Nov Lane B (candidates: a multilingual tokenizer fertility harness comparing Qwen3's
151,936-token vocabulary against a Wolof-extended one, since this post measures the 0.04 the paper left on the table
but does not run it; or a quantisation-quality check of the released Q4_K_M files). (b) Do not repeat Wolof-specific
licensing, the Duffing horizon harness, target encoding, the distillation logit budget, click-log propensity or the
WorldParticle architecture. (c) If a Swahili or Lingala checkpoint from the same Orange programme appears, it is the
strongest follow-up anchor available: same documentation quality, East African relevance.

## Publishing note — 2026-11-23 (Monday: Lane B, tutorial)

**2026-11-23 — `speculative-decoding-draft-cost`. Title: "Who Pays for the Draft: A Break-Even Harness for Speculative Decoding".**
Lane derivation: Nov 22 was Lane A (Orange Wolof release), so the daily lane alternated to Lane B. Subject checked against
the corpus first: no sibling covers speculative decoding, acceptance rates or draft-cost arithmetic (grep for
"speculative decod", "draft model", "acceptance rate", "kv cache" returned no match in `_posts/`). Nearest neighbours are
cost/latency posts (`model-cascade-escalation-budget` Nov 7, `load-test-latency-coordinated-omission` Oct 9) and
measurement-harness posts (`rollout-horizon-seed-sweep-harness` Nov 19, `target-encoding-leakage-audit` Nov 16); the
differentiation is stated in the intro and carried through: the published speedup formula has three inputs, published
tables assume the draft is free, and two of the three inputs are measurable with the standard library.

**What the post argues.** (1) Theorem 3.8 of arXiv:2211.17192 reproduces its own Table 1 to two decimals
(largest gap 0.00x), and the same six rows collapse when the draft is priced: alpha 0.9 / gamma 10 falls 6.86x to 4.57x at
c=0.05 and 2.29x at c=0.20. (2) The accept rule must resample from norm(max(0, p-q)): measured TV distance 0.0018 for the
exact rule against 0.1230 for the "resample from p" shortcut, both at identical acceptance 0.651 (= E[min(p,q)] 0.650).
(3) Break-even is not a 60-70 percent threshold: minimum alpha is 0.17 at gamma 4 / c 0.05 and 0.72 at gamma 8 / c 0.30;
best gamma at alpha 0.7 / c 0.2 is 3 (1.58x). (4) Measured with a lookup drafter on two pinned corpora, first-token
acceptance runs 0.018-0.046 on prose and 0.192-0.531 on Python source, but coverage is 16.1 percent on code, so the
end-to-end ratio tops out at 1.10x (prose at c=0.10 is 0.74-0.97x, i.e. slower than no speculation). (5) The constant-alpha
assumption fails on measurement: P(token 1) 0.531 against P(token 2 | token 1) 0.028, so the geometric model predicts 0.81
accepted tokens at gamma 2 where the drafter delivers 0.55. (6) Theorem 3.11's operations column reproduces exactly
(1.53/1.58/1.23/1.63/1.11/1.60): at alpha 0.9 / gamma 10 a 4.57x latency gain costs 1.68x the arithmetic per token, which
is a capacity loss on a compute-bound server. (7) Leviathan Table 2 supplies the empirical clincher: a T5-large draft
accepts 0.82 and delivers 1.7x while a T5-small draft accepts 0.75 and delivers 3.4x.

**Verification.** Body-level primaries: arXiv:2211.17192 and arXiv:2302.01318 fetched as PDFs and read with
`pdftotext -layout` (Equation 1, Theorem 3.8, Corollary 3.9, Definition 3.10, Theorem 3.11, Table 1 both columns,
Table 2, the "c was always less than 0.05" sentence); llama.cpp `docs/speculative.md` read from raw.githubusercontent
(ngram-simple description, EAGLE-3 hidden-state sentence, DFlash/DSpark block diffusion, `--spec-draft-n-max`,
`--spec-draft-p-min`); arXiv:2510.22876v3 read as HTML (realignment cost up to 40 percent of computation, and the
"batching cannot recover what does not exist at the single-sequence level" quote). Corpus artifacts pinned by hash:
`big.txt` sha256 fa066c7d... and the four CPython v3.12.3 stdlib files concatenated sha256 4c903ac4... (v3.12.3 tag, not
the moving 3.12 branch). Every python block is stdlib-only and was executed; `check-quoted-output.py` reports 6 runnable
blocks, 6 quoted-output blocks, stdout byte-identical for all six. Repeat runs give identical stdout for all blocks
(blocks 2-6 are seeded or deterministic; block 2 uses `random.Random(20261123)`). Prose gate PASS: 2,922 prose words,
0 em dashes, 0 title-case headings, 0 emoji. Naive band: 5,170 full / 3,139 code-excluded across 6 code blocks. The
code-excluded figure is inside the Nov 11-22 sibling band (3,109-3,343); the full figure is ~5 percent over the sibling
top (4,902) because a six-block tutorial carries ~2,030 tokens of fenced code, the Nov 16 precedent for comparing
code-excluded counts when the block count differs. No `post_url`, no `cover:` key, no `.png`; all four `/posts/` links
resolve. Cover: `assets/blog/cover-speculative-decoding-draft-cost.svg` (draft ribbon t1-t4 with one rejected token
falling to the residual resample, a TARGET PASS beam, and the 2.95x-versus-3.69x price tag), WebP 1200x630 at 29.6 KB.

**State after this run.** Commit fea2b97 pushed over `ssh.github.com:443` (port 22 filtered); local and origin HEAD match;
post blob and cover WebP confirmed on origin via `git ls-tree origin/main`. Build status recorded below by the run.

**Gap inventory — two calendar days still missing.** `_posts/` runs 1-19 Nov, then 22 Nov and today. There is still NO
post for **Friday 20 November** or **Saturday 21 November**; today's run published one post by design. Both need backfill
files written directly to `_posts/` with their own dates.

**Next-session actions.** (a) Backfill Nov 20 as Lane A (candidates: Orange's stated roadmap to Lingala, Swahili, Darija,
Moore and Dioula if a checkpoint appears; otherwise a fresh positive African or Asian AI deployment story, verified to
body level with two sources). (b) Backfill Nov 21 as Lane B: the quantisation-quality check of the released Q4_K_M files
is still unused, and it pairs naturally with this post (measure whether the quantised target changes acceptance, since
quantisation moves p and therefore alpha). (c) Do NOT repeat: the draft-cost arithmetic, the residual-resample TV
demonstration, the coverage-times-acceptance result, the operations column, target encoding, the Duffing horizon harness,
the distillation logit budget, click-log propensity or the Wolof licensing ladder. (d) Tuesday 24 November is owned by
the `tuesday-ai-update` cron; do not stage anything for it.

## Publishing note — 2026-11-25 (Wednesday: Lane A, positive AI story)

**2026-11-25 — `naps-nigeria-plot-level-crop-map`. Title: "Satellites Guess, Agents Confirm: Nigeria's Crop Map Starts With Ground Truth".**
Lane derivation: Nov 23 was Lane B (speculative decoding), Nov 24 was the Tuesday roundup, so the daily lane returned to Lane A. Subject checked against the corpus first: no sibling covers NAPS, Jigawa, OCP Africa or Ground Truth Analytics (grep for `jigawa`, `NAPS`, `OCP Africa` matched only unrelated files). Nearest neighbours are the agriculture posts: `gates-google-farmer-ai-stack` (Sep 28, the advisory delivery stack), `crop-model-seven-countries` (Nov 6, cross-border priors), `human-support-dosage-ai-farm-advice` (Nov 1, the PROMPTS-style dosage question) and `ai-for-agriculture` (Jun 27, crop disease detection). Differentiation stated in the intro: those asked whether a model transfers or how much human support advice needs; this asks what it takes to verify a label on the ground, and treats the model as the cheap part.

**What the post argues.** (1) The published sequence is the interesting fact: baseline land-cover map in month two, crop maps next, five-day monitoring from ~January 2027, validation report in month five, platform handover in month six. Land cover before crop type is the right order because a crop classifier inherits every error in the mask beneath it. (2) The scale arithmetic bounds the claims: 11 of Jigawa's 27 LGAs is 40.7 percent, 59 communities across 25 agents is 2.36 communities per agent, a full sweep every five days is 11.8 visits/day or 0.47 per agent per day, and at least 14 five-day cycles elapse before the 31 January 2027 milestone. That is a stratified audit, not a census. (3) A second measured block prices the error bar: 196 plots for +/-7 pp, 385 for +/-5 pp, 1068 for +/-3 pp at 95 percent; 59 communities at 12 plots each supports 708 reference plots, enough for one statewide +/-5 pp estimate and not enough for +/-3 pp, and reaching +/-7 pp in all 12 zone-by-crop strata needs about 40 plots per community. (4) The dry season is the tutorial and the rainy season is the exam: clear skies and discrete irrigated blocks now, cloud cover and intercropping later, so a dry-season result cannot answer the national in-season question. (5) The durable product is the verified parcel-to-owner record that supports lending and insurance, not the yield forecast, and that record is personal data needing an access-control design before lenders are wired in.

**Verification.** Body-level sources, all fetched with `extract-web-text.py`: Punch 17 Nov (25 agents, 59 communities, 11 of 27 LGAs, four agricultural zones, month-by-month deliverables, committee membership, committee papers ref PFSCU/OVP/NAPS/PSC/001), Leadership (16 Nov committee meeting, 18 Nov Dutse training, Phase One to April 2027, five-day refresh), Independent 24 Nov (MoU date and place, the PFSCU and JATA quotes, five-day refresh wording), Blueprint 19 Jul and ThisDay 19 Jul (Mohammed VI Polytechnic University signing, Sen. Ibrahim Hassan Hadejia, phased deployment across 15 priority states, food inflation above 40 percent y/y in early 2025, the Moon quotes on in-season monitoring). Sentinel-2 10 m band specification cited for the resolution claim. One discrepancy flagged in the post rather than smoothed: Punch (17 Nov) describes 25 trained agents as already deployed on 16 Nov, while Leadership and Independent date the Dutse training to 18 Nov.

**Verification results.** Both python blocks are stdlib-only, run clean under `verify-post-code.py`, and each quoted `text` fence matches its block's stdout byte-for-byte (2/2, checked with explicit fence pairing, four fences = python/text/python/text). Both blocks are deterministic (repeat-run md5 identical), and neither prints a wall-clock figure. 13 figures asserted against fresh stdout. Front matter 0 errors (`check-frontmatter.py`), no `post_url`, no `cover:` key, no `.png`, all five `/posts/` links resolve. Prose gate PASS: 2,779 prose words, 0 em dashes, 0 title-case headings, 0 emoji. Naive band 3,382 full / 2,976 code-excluded, against Lane A siblings at 3,544-4,241 full and 2,916-3,202 code-excluded: inside the code-excluded band and 162 under the full-band floor, accepted rather than padded. Cover `assets/blog/cover-naps-nigeria-plot-level-crop-map.svg` is a new metaphor (parcel mosaic with cultivated/fallow/under-review fills, a satellite inference wedge, a ground-agent verification glyph and a five-step cadence strip), WebP 1200x630 at 32 KB, regenerated after a first pass whose parcel fills probed too dark.

**State after this run.** Commit `ba9f946` pushed over ssh.github.com:443; local and origin HEAD match; post blob and cover WebP confirmed on origin via `git ls-tree origin/main`. Build and permalink results recorded in the run report.

**Gap inventory — two calendar days still missing.** `_posts/` now runs 1-19 Nov, 22-25 Nov. There is still NO post for **Friday 20 November** or **Saturday 21 November**, and today's run published one post by design rather than widening scope to two extra fact-checked backfills.

**Next-session actions.** (a) Backfill Nov 20 as Lane A and Nov 21 as Lane B, written directly to `_posts/` with their own past dates (the cron only dates forward). (b) For Nov 21, the quantisation-quality check of Orange's released Q4_K_M files is still unused and now pairs with two neighbours: `speculative-decoding-draft-cost` (quantisation moves p, hence alpha) and this post (a quantised classifier changes the label distribution the field audit is measuring). (c) Do NOT repeat: NAPS itself, the ground-truth cadence argument, the plot-budget arithmetic, the dry-versus-rainy-season framing, the parcel-to-owner credit argument. (d) Tuesday 1 December belongs to `tuesday-ai-update`; stage nothing for it. (e) If PFSCU publishes the month-two baseline land-cover map or the month-five validation report, that is the strongest follow-up anchor available for this theme.

## Publishing note — 2026-11-26 (Thursday: Lane B, tutorial)

**2026-11-26 — `four-bits-and-a-half`. Title: "Four Bits and a Half: Reading GGUF Blocks and Measuring What Rounding Costs".**
Lane derivation: Nov 25 was Lane A (NAPS crop map), so the daily lane returned to Lane B. Subject checked against the
corpus first: no sibling covers GGUF block layouts or per-block reconstruction error (grep for `gguf`, `Q4_K`, `Q4_0`,
`block` in headings matched only passing mentions in `kv-cache-quantization-long-context`, `embedding-compression-audit`,
`open-weights-download-cost`, `wolof-five-sizes-orange-release` and `gemma-for-teachers-africa`). Differentiation stated in
the intro: the KV post measured cache precision, the embedding post measured vector compression, the Wolof and Gemma posts
priced memory and fit; this one measures what the weight rounding itself does, at both the tensor and the next-token level.

**What the post argues.** (1) "4-bit" is a layout, not a size: Q4_0 is 18 bytes per 32 values (4.5 bpw) and Q4_K is 144
bytes per 256 values (4.5 bpw), the same 0.5-bit overhead spent differently. (2) The published `stories15M-q4_0.gguf` is
6.015 bpw, not 4.5, because llama-quantize leaves 13 norm tensors at F32 and the output projection at Q8_0; on a 15M model
that is a third of the compression, on an 8B model it is 1.6 percent of parameters. (3) Measured over 14,690,304 weights:
per-tensor int4 0.42091 relative Frobenius, Q4_0 0.12954, Q4_K 0.09200, Q5_0 0.07094, Q6_K 0.02570, Q8_0 0.00825. (4) A
decomposition shows the win is the affine map, not extra bits: per-32 affine at 5.0 bpw gives 0.09102, Q4_K gets the same
0.09200 at 4.5 bpw. (5) The uniform-quantiser prediction d/sqrt(12) lands within 2 percent on the ffn gate and 7 percent on
attn_q but misses the token embedding by 26 percent, which is why embeddings top every worst-tensor column. (6) numpy
forward pass on a 37-token prompt: mean KL 8.1623 (int4), 0.2666 (Q4_0), 0.1665 (Q4_K), 0.0087 (Q6_K), 0.0006 (Q8_0); the
published file flips the top token from " She" to " He" at 14.06 against 13.09. (7) Output projection only: Q4_0 0.2980,
Q8_0 0.2662, F32 0.2666, so the builder's high-precision output default is measurable and float32 beyond Q8_0 is not.

**Verification.** Artifacts pinned by size and hash: `stories15M.gguf` 98,357,920 bytes sha256 61b50d45... and
`stories15M-q4_0.gguf` 19,077,344 bytes sha256 66967fbe... from `ggml-org/models`, a 15M Llama-2-architecture model trained
on TinyStories (karpathy/llama2.c). Layout facts read from `ggml-common.h` (`QK_K 256`, `K_SCALE_SIZE 12`, the four
`static_assert` sizes and the "Effectively 4.5 / 6.5625 bits per weight" comments) and the 8B bpw table from
`tools/quantize/README.md`. QLoRA, AWQ, SmoothQuant and GPTQ claims taken from their arXiv abstracts, fetched and read.
Decoder validated against llama.cpp's own blocks: 99.96 percent of elements bit-identical, the 84 differing elements off
by one or two steps. All three python blocks ran under `verify-post-code.py` with `uv run --with=gguf --with=numpy`;
explicit fence pairing confirms 3/3 quoted `text` outputs byte-identical to stdout, and repeat runs give identical md5
(no wall-clock or random figures are printed). Front matter 0 errors; no `post_url`, no `cover:` key, no `.png`; all five
`/posts/` links resolve. Prose gate PASS: 3,002 prose words, 0 em dashes, 0 title-case headings, 0 emoji. Naive band
5,144 full / 3,208 code-excluded with 3 code blocks, against the Nov 16-23 Lane B siblings at 4,902-5,170 full and
3,139-3,339 code-excluded: in band on both counts. Cover `assets/blog/cover-four-bits-and-a-half.svg` is a new metaphor (a
16-rung level ladder with true values snapping down to the nearest rung, beside the Q4_0 18-byte and Q4_K 144-byte budget
bars, both 4.5 bpw), WebP 1200x630 at 37 KB.

**State after this run.** Commit `1dd0086` pushed over port 22; local and origin HEAD match; post blob and cover WebP
confirmed on origin via `git ls-tree origin/main`. Build and permalink results recorded in the run report.

**Gap inventory — two calendar days still missing.** `_posts/` now runs 1-19 Nov, 22-26 Nov. There is still NO post for
**Friday 20 November** or **Saturday 21 November**.

**Next-session actions.** (a) Backfill Nov 20 as Lane A and Nov 21 as Lane B, written directly to `_posts/` with their own
past dates (the cron only dates forward). (b) The quantisation topic is now consumed at the block-layout level; a follow-up
would have to move to a different layer (imatrix calibration on a real corpus, or activation-aware scaling) rather than
re-measuring Q4_0 against Q4_K. (c) Do NOT repeat: the 18/144-byte budget arithmetic, the 0.5-bit overhead decomposition,
the d/sqrt(12) check, the per-tensor-int4 collapse, the output-projection sweep, NAPS, the draft-cost arithmetic, target
encoding, the rollout-horizon harness or the Wolof licensing ladder. (d) Tuesday 1 December belongs to
`tuesday-ai-update`; stage nothing for it.

## Publishing note — 2026-11-27 (Friday: Lane A, positive/open-release story)

**2026-11-27 — `litmusbench-chemistry-benchmark-audit`. Title: "A Chemistry Exam You Can Audit: Reading LitmusBench v0.2
Before You Trust a Score".** Lane derivation: Nov 26 was Lane B (four-bits-and-a-half), so the daily lane returned to
Lane A. `.scheduled/` was empty, so this is a self-contained lane run, not a legacy staged publish. Subject checked
against the corpus first: `grep -ril "litmus|chembl" _posts/` matched only a passing mention in
`ml-secrets-management`; no sibling covers a chemistry benchmark. Differentiation stated in the intro and in the
audit-one section: the Oct `contamination-checks-before-you-trust-a-score` post measured shared word spans between
training text and eval items (has the model seen this text), while this post audits provenance records (has the model
seen this measurement), plus the grader rules and a marginal floor.

**Anchor.** NVIDIA announced Nemotron for Science at SC26 in Chicago on 16 November 2026: Nemotron 3.5 Super VL
(120B total / 12B active, Mamba-2 + Transformer, C-RADIO encoder, 1M context, OpenMDW-1.1, four H100s or two GB200s for
BF16), LitmusBench v0.2 and RLVR post-training recipes on NeMo Gym. Named users in the release: Argonne, Jülich,
Lila Sciences, Terray Therapeutics, Therna. What is actually new is the dataset and the recipes, not the model: the
Hugging Face API dates the model repository to 2026-10-12, three weeks before the announcement.

**What the post measures (all from the published files, no vendor numbers reused).** 47,118 train / 2,056 test
questions, 49,174 total, 64 MB. 138 distinct `property` strings in the file against the card's stated 126. 29 distinct
answer-format regexes in the test split, busiest three at 133 / 128 / 90. Split audit at the provenance-record level:
27,208 distinct source records in train (chembl 21,670 / biogen 2,562 / expansionrx 2,976), 1,955 in test, **0 overlap,
0 in every one of the five question families**. Grader mix: 672 `exact` (rounded-integer), 1,176 `abs_window`,
85 `rel_window`, 123 with no rule in the file (118 booleans + 5 floats, inherited from the harness default). Median
absolute tolerance is 0.234 of that property's interquartile range; 12 distinct absolute tolerances from 1e-06 to 0.3;
ratio range 0.0 to 0.569. Marginal floor: per-property train median scores **21.52 percent** on the 1,933 rows the file
grades explicitly (416/1,933); per family 8.2 (`tier1_rdkit`), 17.6 (`tier2_rdkit`), 28.8 (`tier5_admet_analog`),
30.1 (`tier5_admet_direct`); global median 14.54; constant zero 10.66; always-true on the 118 booleans 56.8. Schema
delta v0.1 → v0.2: 8 fields dropped, 6 added, and v0.1 carries no `match` field at all (0 of 482 rows) against 1,933
of 2,056 in v0.2.

**Verification.** Body-level sources: NVIDIA newsroom press release (16 Nov, Ian Buck quote, Argonne and Jülich, DGX
Spark), the Hugging Face dataset card for v0.2 (row counts, licences, 126-property claim, Sept 2 creation date), the v0.1
card (5,232 / 482, ChEMBL only, CC-BY-4.0), the NeMo Gym `benchmarks/litmus-bench` README (subset table 1,000 / 598 /
358 / 100, five rollouts, 131,072 vs 8,192 output tokens, SHA-256 prepare check), the `litmus_agent` verifier README
(`REWARD_RULES`, `exact` = rounded integer, float default `isclose`), CASRAI (16 Nov, matching quotes), XenoSpectrum
evidence review (17 Nov, model release date and the partner-reported results). All four python blocks are stdlib-only,
run clean under `verify-post-code.py`, and each quoted `text` fence matches its block's stdout byte-for-byte (4/4, checked
with explicit open/close fence pairing because the post uses `text` fences). Determinism: repeat runs give identical
md5 for all four blocks (blk1 `ec1488de`, blk2 `c5a5482c`, blk3 `6680fce8`, blk4 `7f93dafb`) after fixing a set-iteration
ordering wobble in blk2; no block prints a wall-clock or random figure. Blocks were re-run from an empty cache to prove
the download path works (52 s total). Front matter 0 errors; no `post_url`, no `cover:` key, no `.png`; all five
`/posts/` links resolve. Prose gate PASS: 2,513 prose words, 0 em dashes, 0 title-case headings, 0 emoji. Naive band
3,722 full / 2,730 code-excluded with 4 blocks, against Lane A siblings at 3,382-3,752 full and 2,976-3,343
code-excluded: inside the full band, 8 percent under the code-excluded floor because this post's code is heavier than
theirs, accepted rather than padded. Cover `assets/blog/cover-litmusbench-chemistry-benchmark-audit.svg` is a new
metaphor (three grader strips each showing a tolerance band around a true-value tick with an accepted guess, a split
audit seal, and a floor panel with the three family bars), WebP 1200x630 at 36 KB.

**State after this run.** Commit `a9b5a24` pushed; local and origin HEAD match; post blob and cover WebP confirmed on
origin via `git ls-tree origin/main`. Build and permalink results recorded in the run report.

**Gap inventory — two calendar days still missing.** `_posts/` now runs 1-19 Nov and 22-27 Nov. There is still NO post
for **Friday 20 November** or **Saturday 21 November**.

**Next-session actions.** (a) Backfill Nov 20 as Lane A and Nov 21 as Lane B, written directly to `_posts/` with their
own past dates (the cron only dates forward). (b) For Nov 21, the quantisation-quality check of Orange's Q4_K_M files is
still unused and now has three neighbours to differentiate against: `speculative-decoding-draft-cost`,
`four-bits-and-a-half` and this post. (c) Do NOT repeat: the LitmusBench counts, the provenance-record split audit, the
0.234-of-IQR tolerance statistic, the 21.52 percent floor or the per-family floors, NAPS, the draft-cost arithmetic,
target encoding, the rollout-horizon harness, the Wolof licensing ladder or the GGUF block budget. (d) The strongest
follow-up on this theme would be a training-side companion (fine-tune a small model on the train split and report the
gap over the 21.52 percent floor), not a re-read of the same file. (e) Tuesday 1 December belongs to `tuesday-ai-update`;
stage nothing for it.

---

## Publishing note — Saturday 28 November 2026

**Published:** `_posts/2026-11-28-weak-supervision-labeling-function-audit.md` — "Three Rules and a Ballot Box:
Auditing Labeling Functions Before You Train". Commit `d982a91`, pushed to `main`. Cover
`assets/blog/cover-weak-supervision-labeling-function-audit.svg` (new metaphor: three rule cards dropping chips into
a ballot box, a dashed link between the two chips that share a token, and an audit panel reading 0.61 coverage /
0.910 against 0.746 / 2.54x joint error), WebP 1200x630 at 29 KB.

**Lane:** B (tutorial). Lane derivation: Nov 26 was Lane B (`four-bits-and-a-half`) and Nov 27 was Lane A
(`litmusbench-chemistry-benchmark-audit`), so the daily lane returned to B. `.scheduled/` was empty, so this is a
self-contained lane run, not a legacy staged publish. Not a Tuesday (Saturday), so no guard trip.

**Subject check before writing.** `grep -ril` for `weak supervision`, `labeling function` and `snorkel` across
`_posts/` returned no hits, so programmatic labeling was uncovered. Nearest siblings and the stated differentiation:
`annotation-budget-language-classifier` (Nov 9) asks which rows to pay humans for under active learning;
`annotator-agreement-before-you-train` (Oct 16) asks whether two humans agree; `minhash-lsh-corpus-dedup` (Sep 30) is
corpus-level duplication. This post audits the machine rules themselves: per-rule coverage and accuracy, vote-count
strata, correlated-failure structure, gold-sample weighting, and label-free accuracy estimation.

**What the post measures (all from its own code, stdlib only, seed 7, 1,200 synthetic tickets).**
8 keyword rules over a 40%-refund corpus. Coverage 0.152-0.440; L4_double_charge accuracy **0.317**, worse than
chance; L2/L3 at 0.581/0.578. Majority vote covers **731 rows (0.609)** at **0.833** against a 0.602 majority-class
baseline. Vote-count strata are non-monotonic (0.873 / 0.793 / 0.865 / 0.843 / 0.625 / 0.667 for 2-7 voters).
Unanimous rows **389 at 0.910**, conflicted **342 at 0.746**. Joint failure over the independent product: L2-L3
**2.54x**, L1-L4 1.97x, L5-L8 1.73x, L6-L7 2.42x. Gold sample: 120 rows gives L4 25 votes and a CI of [0.20,0.55];
weighted vote **0.812** against counting's **0.842** on the shared 702 rows, and at 600 gold the weighted vote reaches
**0.849** and wins. Triplet estimator: independent trio within 0.059 of truth; the correlated trio estimates B2 at
**0.964** against a true 0.248, with the independence check at **9.12x**.

**Verification.** Body-level sources: Snorkel VLDB paper (label matrix definition, tie-vote example, 2.8x/45.5% user
study, 2.16-point optimizer), DryBell (three Google tasks, tens of thousands of hand labels, 52% F1 gain), FlyingSquid
(triplet closed form, `a_i := E[v_i Y]` scaled accuracy), the 2022 PWS survey (label-model / end-model workflow,
keyword-rule LF class), Zhu et al. 2023 (all WSL methods fail without clean validation, eight WRENCH datasets), Arize
glossary (correlated-failure quote), Snorkel analysis docs (`get_label_buckets`). Author list of 2305.17442 checked on
the PDF (Zhu, Shen, Mosbach, Stephan, Klakow) after an initial mis-attribution to "Shu". All four python blocks are
stdlib-only, run clean under `verify-post-code.py`, and each quoted `text` fence matches its block's stdout
byte-for-byte (4/4, explicit open/close fence pairing). Determinism: two runs per block gave identical md5
(b1 `7849438f`, b2 `8840aa45`, b3 `78868dca`, b4 `c294075f`); no block prints a wall clock or a random figure.
Front matter 0 errors; no `post_url`, no `cover:` key, no `.png`; all four `/posts/` links resolve. Prose gate PASS:
2,330 checker words, 0 em dashes, 0 title-case headings, 0 emoji. Naive band 4,404 full / 2,597 code-excluded with
4 code blocks, against Lane B siblings at 3,722-5,170 full and 2,165-3,224 code-excluded: inside both.

**Gap inventory — two calendar days still missing.** `_posts/` runs 1-19 Nov and 22-28 Nov. There is still NO post for
**Friday 20 November** or **Saturday 21 November**.

**Next-session actions.** (a) Backfill Nov 20 as Lane A and Nov 21 as Lane B, written directly to `_posts/` with their
own past dates. (b) For Nov 21, the quantisation-quality check of Orange's Q4_K_M files is still unused, with three
neighbours to differentiate against. (c) Do NOT repeat: the LF coverage/accuracy table, the 0.910-versus-0.746
unanimity split, the 2.54x joint-error ratio, the 120-versus-600 gold weighting crossover, the 9.12x independence
check, LitmusBench counts, the draft-cost arithmetic, target encoding, the rollout-horizon harness, the Wolof
licensing ladder or the GGUF block budget. (d) The strongest follow-up on this theme is the label model that repairs
correlation: a dependency-aware estimator on the same fixture, reporting what modelling the L2/L3 edge buys over the
2.54x-broken flat vote. (e) Tuesday 1 December belongs to `tuesday-ai-update`; stage nothing for it.

---

## Publishing note — Sunday 29 November 2026

**Published:** `_posts/2026-11-29-eu-kenya-data-adequacy-ai-factories.md` — "First in Africa: What the EU–Kenya Data
and Compute Deal Opens". Commit `ff4dd94`, pushed to `main`. Cover
`assets/blog/cover-eu-kenya-data-adequacy-ai-factories.svg` (new metaphor: a stamped adequacy document feeding a
3,000 km dashed cable through an eligibility turnstile into three GPU racks, side caption "Kenya is not on that
list"), WebP 1200x630 at 24 KB.

**Lane:** A (positive story). Derivation: Nov 26 Lane B, Nov 27 Lane A, Nov 28 Lane B, so the daily lane returned to
A. `.scheduled/` was empty, so this is a self-contained lane run. Not a Tuesday, so no guard trip.

**Subject check.** Only a one-line mention in the Sep 29 Tuesday roundup; no post covers data adequacy, AI Factories,
EuroHPC access terms or the Digital Dialogue. Nearest neighbours and the stated differentiation:
`kenya-civil-service-ai-course` (domestic skills pipeline), `goalkeepers-2026-ai-equity-pledge` (donor pledges),
`wolof-five-sizes-orange-release` (a model release). This post reads the legal and eligibility documents, then prices
the envelope.

**Anchors (all body-verified).** EC news 24 Nov (roadmap, AI Factories partnerships, 3,000 institutions); EC joint
press statement 16 Nov (talks since 2024, mutual arrangement, first EU–Africa, research/BPO/digital-services
benefits); TechAfrica 25 Nov; Tech-ish 25 Nov (€10M attributed to PS John Tanui, KES 1.4bn, 3,000 km aerial fibre,
400 communities, Blue-Raman extension, adequacy precedents and the mid-2027 estimate); HapaKenya 26 Nov (five
pillars, Digital Product Passport — flagged in the post as single-source). EuroHPC access modes page and Terms of
Reference v3 31/03/2026 §2 (eligibility = established in a Member State or associated country; free of charge for AI
SMEs; Playground / Fast Lane ≤50,000 GPU-hours / Large Scale). EC AI Factories policy page (19 factories, 13
antennas, 9 new AI supercomputers, more than triple capacity). Horizon Europe list of participating countries v4.2
07.10.2026: 23 associated countries, and Kenya appears only in the low/middle-income funding list — the post's key
finding, and the reason the €10M partnership is framed as a route rather than access. EC adequacy page (Art. 45
procedure, 16 countries/territories + EPO = 17 decisions, Brazil among the sixteen). ODPC registration regulations
2021 (in force 14 July 2022). Lambda H100 at 4.59 USD/GPU-hour. ECB EUR/USD 1.0957 on 27 Nov.

**Measured (own code, deterministic).** EUR 10M = USD 10,957,000 = 2,387,146 H100 GPU-hours at 4.59 USD/h = 47.7 Fast
Lane allocations. Pre-train at 6ND FLOPs and 40% of peak: 2B/2B tokens 16.9 GPU-hours; 7B/10B 294.9; 70B/100B
2,949.1; 70B/1T 294,910.7 (12.354% of envelope). Even split: 25 teams 95,486 h (87.2/day), 50 teams 47,743 h
(43.6/day), 100 teams 23,871 h (21.8/day). Two runs gave identical stdout (md5 `f94acec8f5e6fb47b88ac224fae5a4a6`);
the quoted `text` fence matches stdout byte-for-byte (1/1 block, explicit opener/closer pairing); no block prints a
wall clock.

**Verification.** Front matter 0 errors; no `post_url`, no `cover:` key, no `.png`; all five `/posts/` links resolve;
prose gate PASS (2,828 checker words, 0 em dashes, 0 title-case headings, 0 emoji). Naive 3,444 full / 3,164
code-excluded with one code block, against Lane A siblings at 3,382-3,722 full and 2,730-3,343 code-excluded: inside
both.

**Gap inventory.** There is still NO post for **Friday 20 November** or **Saturday 21 November**. November otherwise
runs 1-19 and 22-29.

**Next-session actions.** (a) Backfill Nov 20 as Lane A and Nov 21 as Lane B, written directly to `_posts/` with their
own past dates; the Orange Q4_K_M quantisation-quality check is still unused for the Nov 21 slot. (b) Do NOT repeat:
the eligibility-line finding, the 2.39M GPU-hour conversion, the 16-versus-17 adequacy count, the antenna map, or the
€10M attribution. (c) A genuine follow-up for 2027 is the draft adequacy decision itself (EDPB opinion text) and any
tender for the open-access facility. (d) Tuesday 1 December belongs to `tuesday-ai-update`; stage nothing for it.

---

## Publishing note — Monday 30 November 2026

**Published:** `_posts/2026-11-30-padding-tax-batch-shape.md` — "The Padding Tax: What Your Batch Shape Actually
Bills You For". Commit `2c48eb1`, pushed to `main`. Cover
`assets/blog/cover-padding-tax-batch-shape.svg` (new metaphor: four padded token bars out to one dashed tensor width
against a side-by-side packed buffer with no grey cells), WebP 1200x630 at 30 KB.

**Lane:** B (tutorial). Derivation: Nov 27 Lane A, Nov 28 Lane B, Nov 29 Lane A, so the lane returned to B.
`.scheduled/` was empty, so this is a self-contained lane run. Monday, so no Tuesday guard trip.

**Subject check.** No prior post covers batch padding, sequence packing, seat idling or per-iteration scheduling.
Nearest neighbours and the stated differentiation: `four-bits-and-a-half` (weight-side memory budget),
`ivf-index-sizing-recall-budget` (retrieval sizing), `load-test-latency-coordinated-omission` (latency measurement),
`hybrid-retrieval-rank-fusion` (BM25 plus dense fusion, which is the only place BM25 appears). This post measures
the batch shape itself: padding on prefill and idle seats on decode.

**Anchors (body-verified).** Krell et al. arXiv:2107.02027 abstract (up to 50% padding in common datasets, 89% on
GLUE-cola at width 128, 2x BERT phase-2 speedup, cross-contamination avoidance); HF padding-free docs page
(`DataCollatorWithFlattening`, `return_flash_attn_kwargs`, the linear-attention caveat for Qwen3-Next); HF packing
blog (2x on FLAN, 1.4x on OrcaMath, 8x A100-80G); Kundu et al. arXiv:2407.09105v4 (dynamic padding versus packing);
NVIDIA TensorRT-LLM IFB page (packed tensors required, plus the footnote that padding single-token generation steps
to max input length wastes the machine).

**Measured (own code, deterministic).** Six blocks, all md5-identical across two runs; 6/6 python-to-text pairs
byte-identical with explicit opener/closer pairing. Key numbers: chat trace 5,000 requests, 1,223,960 real tokens,
means 245; fixed 4096 wastes 94.0%, arrival order at 32 wastes 80.4%, length-sorted 3.8%. Document trace wastes
21.5% (arrival) against 0.3% (sorted). Spread sweep 33.2% at CV 0.20 up to 86.3% at CV 3.45. One 1,500-token request
among 31 short ones: 48,000 slots for 2,275 tokens, 95.3%. Cap 256 truncates 30.1% of requests and loses 35.2% of
tokens at 38.0% padding; cap 512 truncates 10.2%, loses 16.1%, 59.8% padding. Sorting grid: 0.6% at 5,000 queued and
batch 4, against 70.1% at 64 queued and batch 32. Packing: 299 micro-batches (the ceil floor), 99.9% fill, 5.10x
fewer slots, one bin holding a single 4,096-token request. Seat idling: static batch 82.6% idle against 13.1% with
per-iteration refill. No block prints a wall clock.

**Verification.** Front matter 0 errors; no `post_url`, no `cover:` key, no `.png`; all four `/posts/` links resolve;
external links 5 unique; prose gate PASS (2,358 checker words, 0 em dashes, 0 title-case headings, 0 emoji). Full
3,662 / code-ex 2,594 across 6 blocks, against Lane B siblings at 3,722-5,160 full and 2,597-3,224 code-ex: inside
band on the code-ex measure, 1.6% under the full-count low end.

**Gap inventory.** There is still NO post for **Friday 20 November** or **Saturday 21 November**. November otherwise
runs 1-19 and 22-30.

**Next-session actions.** (a) Backfill Nov 20 as Lane A and Nov 21 as Lane B, written directly to `_posts/` with their
own past dates; the Orange Q4_K_M quantisation-quality check is still unused for the Nov 21 slot. (b) Lane A has a
fresh unclaimed story: Amini's Soma-1X Lite (25 Nov 2026, 2B open weights, ten African languages, 84.7 on olmOCR-Bench
and 84.37 on OmniParse-Bench, 86.53 with a multi-pass harness) — verify the model card and the Hugging Face API dates
before publishing, and differentiate from `wolof-five-sizes-orange-release`. (c) Do NOT repeat: the 80.4% arrival
figure, the 299-micro-batch floor, the 82.6% seat-idle figure, the CV sweep, or the truncation pair. (d) Tuesday 1
December belongs to `tuesday-ai-update`; stage nothing for it.

---

## Publishing note, Wednesday 2 December 2026

**Slug:** `2026-12-02-soma-1x-lite-sovereign-document-ai` — Lane A (positive AI story).
`.scheduled/` was empty, so this is a self-contained lane run. Wednesday, so no Tuesday guard trip.
Lane alternation: the last three non-Tuesday posts were tutorial (Nov 28), story (Nov 29), tutorial (Nov 30), so
today was due Lane A.

**Subject check.** Grepped `_posts/` for `soma-1x`, `amini`, `wolof`, `retinopathy`: no prior post covers Amini or
Soma-1X Lite (the only hit for "amini" is an incidental mention in the 24 Nov roundup). Nearest neighbours and the
stated differentiation: `wolof-five-sizes-orange-release` (five checkpoints and a licence seal; today's cover and
angle are scan-to-rows, not licence), `tanzania-retina-screening-trial` (clinical RCT evidence, not document AI),
`low-resource-nlp` (language coverage generally), `weak-supervision-labeling-function-audit` (label quality, not
extraction). Today's angle is the engineering reality behind the release: error budget and review-gate design.

**Anchors (body-verified, not snippet).** Amini technical blog (84.7 olmOCR-Bench; 84.37 OmniParse-Bench, 86.53 with
multi-pass, tables +5.0; 2.90% mean CER, best in 7 of 10 languages, 435 held-out pages, ten African languages;
SFT + RLVR; 15,000 pages/hour on one RTX PRO 6000; $0.22 per 1,000 pages; tables as HTML, maths as LaTeX; GGUF for
llama.cpp/Ollama). Hugging Face API + model card (`createdAt` 2026-11-25T06:16:03Z, `license:apache-2.0`,
`base_model` Qwen/Qwen3.5-2B with `base_model_relation: finetune`, 13 language tags of which exactly ten are
African: sw yo ha wo ln xh af rw ny sg). TechCabal 25 Nov (Clinton Oduor: 435 pages, 2.9% lowest of five models,
confidence scores and human-in-the-loop review, CPU/offline capable; 2019 Africa Open Data Index from Open Knowledge
International, 420 datasets across 30 countries, only 14.5% machine-readable; founded 2022). SMBtech 30 Nov (Barbados
R.O.A.D. programme, Grannum and Minister Reid quotes, Central African Republic next, ~10% of frontier cost).
BusinessTech Africa (the honest caveat that confidence scores need checking; Botswana Ministry of Minerals and Energy
and the Kanzi platform). APO Africa Newsroom press release (Kallot quote, Barbados dateline, 25 Nov).

**Measured (own code, deterministic).** Two blocks, both md5-identical across two runs (block 1
`f39b3ea1c7d1a353d87b2303889a0540`, block 2 `1a60d64950a9626674c78a2cb723e8a5`); 2/2 python-to-text pairs
byte-identical. Block 1: 2,500-char page carries 72.5 wrong characters at 2.90% CER and P(>=1 error) rounds to
100.0000% at every page length tested; 40-char key record carries 1.16 expected errors; $0.22 per 1,000 pages,
$220 and 66.7 hours per million pages. Block 2 (field-level review gate, 50,000 synthetic fields, 85/15 easy-hard,
seed 42): baseline field error 7.70%, residual 4.88% at a 5% review budget (37% cut), 2.77% at 10% (64%), 1.60% at
15% (79%), 1.47% at 25% (81%) — the knee sits at the 15% hard-tail share. No block prints a wall clock.

**Verification.** Front matter 0 errors (190 files checked); no `post_url`, no `cover:` key, no `.png`; all five
`/posts/` links resolve; prose gate PASS (2,881 checker words, 0 prose em dashes, 0 title-case headings, 0 emoji);
humanizer pass applied (five "actually" reduced to two, one meta opener cut). Full 3,359 / code-ex 3,073 across two
blocks, against Lane A siblings at 3,382-3,722 full and 2,730-3,164 code-ex: inside band on the code-ex measure,
23 words (0.7%) under the full-count low end. Cover `assets/blog/cover-soma-1x-lite-sovereign-document-ai.svg` to
`assets/img/...webp`, 25,106 bytes, 1200x630 VP8, no unescaped ampersands. Build run 46868687610 succeeded, live
permalink 200, cover 200 with matching byte size.

**Gap inventory.** Still NO post for **Friday 20 November** or **Saturday 21 November**. November otherwise runs 1-19
and 22-30, and December now runs 1-2.

**Next-session actions.** (a) Backfill Nov 20 (Lane A) and Nov 21 (Lane B) directly to `_posts/` with their own past
dates; the Orange Q4_K_M quantisation-quality check is still unused and is a good fit for the Nov 21 slot. (b) The
Soma-1X Lite story is now CONSUMED — do not re-run it, and do not repeat the 7.70%/1.60% gate figures or the 72.5
errors-per-page figure. (c) Fresh unclaimed Lane A candidates to consider next: Sakana Sawara's December 2026
pre-training start (announced target 2027 weights), Google Africa Applied AI Lab's first cohort, the Lancet Global
Health Tanzania retinopathy RCT follow-up coverage. (d) Friday 4 December is open for either lane; nothing is staged.

---

## Publishing note, Thursday 3 December 2026

**Slug:** `2026-12-03-conformal-triage-coverage-guarantee` — Lane B (tutorial).
`.scheduled/` was empty, so this is a self-contained lane run. Thursday, so no Tuesday guard trip.
Lane alternation: the last non-Tuesday post (2 Dec) was Lane A, so today was due Lane B.

**Subject check.** `grep -ril conformal _posts/` returned nothing: no prior post covers conformal prediction. Nearest
neighbours and the stated differentiation: `probability-calibration-risk-scores` asks whether the probabilities are honest
(ECE, Brier, Platt, isotonic); today's post takes the scores as given and asks what a threshold promises about mistakes,
which is a different object (set-valued coverage, expected-risk control). `passk-eval-reliability` and
`paired-eval-significance` cover aggregate metric failure; `model-cascade-escalation-budget` shares the budget arithmetic
but routes between model sizes rather than deciding release. Differentiation stated in the intro and in Related posts.

**Technique.** Split conformal prediction, then conformal risk control on a release threshold, then the pooled-versus-classwise
(Mondrian) failure under prevalence shift, with adaptive conformal inference named as the drift fix in prose only.

**Anchors (body-verified, not snippet).** Angelopoulos and Bates, arXiv:2107.07511 — the band
`1-a <= P(Y in C) <= 1-a + 1/(n+1)`, `q_level = ceil((n+1)(1-alpha))/n` with `method='higher'`, the `p >= 1-qhat` set
construction, the definition of marginal coverage, and the covariate-shift section (fetched from the arXiv HTML v6).
Angelopoulos, Bates, Fisch, Lei and Schuster, arXiv:2208.02814 — abstract: control of the expected value of any monotone
loss, tight up to O(1/n), worked examples bounding false negative rate, graph distance and token-level F1.
Gibbs and Candès, arXiv:2106.00170 — the exact recursion `alpha_{t+1} := alpha_t + gamma(alpha - err_t)` with
`err_t = 1{Y_t not in C_t(alpha_t)}`, and `gamma = 0.005` in their experiments. Li et al., arXiv:2605.20956 (v1, 20 May 2026) —
NSCLC retrospective pilot, target event prevalence ~23%, pooled threshold dominated by non-event patients, prevalence
correction moves the release boundary while marginal coverage stays stable, classwise branch as a scarcity diagnostic.
Kwon and Kim, Scientific Reports 16:10016, published 20 Feb 2026 — 49.6% (ID) and 46.7% (OOD) error reduction on retained
cases at 80% coverage, near-perfect NPV at a 95% sensitivity target, Mondrian variant narrows the sex coverage gap to
1.4 percentage points. MAPIE docs — group-conditional sets, risk control, calibration.

**Measured (own code, deterministic).** Three blocks, each md5-identical across two runs (block 1
`d9d030c640cb9b998cc11b8b6e08fee4`, block 2 `a4ae9de6d9160db52fb21f90a0eb0a2d`, block 3 `ab36f28d1d3f16f5a5977f0f07efb09d`);
3/3 python-to-text pairs byte-identical. Block 1: mean coverage 0.953 / 0.903 / 0.804 at nominal 0.95 / 0.90 / 0.80, per-split
ranges 0.931-0.969, 0.861-0.930, 0.765-0.852, mean set size 1.81 / 1.44 / 1.09, class range at alpha=0.10 of 0.886-0.931;
held-out run qhat 0.788317, cutoff 0.211683, coverage 0.897, 62% singletons, no empty or full sets. Block 2: alpha sweep
0.02/0.05/0.10/0.20 gives avg FNR 0.0207/0.0503/0.1013/0.1988 at auto-release 0.458/0.760/0.855/0.894, with 0.465-0.535 of
splits landing above budget; volume-target baselines at 90% and 95% run at 0.2249 and 0.5953. Block 3: pilot 15% prevalence,
450 events, pooled qhat 0.0426 vs event qhat 0.2461; pooled event coverage 0.744/0.743/0.757 (FNR 0.256/0.257/0.243) with
marginal 0.895/0.867/0.848; classwise event coverage 0.866/0.873/0.884 with marginal 0.890/0.890/0.892 and review rate
0.132/0.264/0.399 against 0.113/0.224/0.341. No block prints a wall clock.

**Verification.** Front matter 0 errors (191 files checked, 2 pre-existing warnings on unrelated files); no `post_url`, no
`cover:` key, no `.png` path; all five `/posts/` links resolve; prose gate PASS (2,311 checker words, 0 prose em dashes,
0 title-case headings, 0 emoji); humanizer pass applied (one "not just" construction rewritten, one "order of magnitude"
claim corrected to "nearly six times" after checking 0.2461 against 0.0426, one wrong "first two columns" reference fixed).
Full 3,373 / code-ex 2,600 across three blocks, against tutorial siblings at 3,662-5,170 full and 2,594-3,224 code-ex:
inside band on the code-ex measure. Cover `assets/blog/cover-conformal-triage-coverage-guarantee.svg` to
`assets/img/...webp`, 26,384 bytes, 1200x630 VP8, no unescaped ampersands. Build run 47093507963 succeeded, live permalink
200 with the title and the 25.6% figure present, cover 200 with matching byte size.

**Gap inventory.** Still NO post for **Friday 20 November** or **Saturday 21 November**. November otherwise runs 1-19 and
22-30, and December now runs 1-3.

**Next-session actions.** (a) Backfill Nov 20 (Lane A) and Nov 21 (Lane B) directly to `_posts/` with their own past dates;
the Orange Q4_K_M quantisation-quality check is still unused and still fits the Nov 21 slot. (b) The conformal story is now
CONSUMED — do not re-run it, and do not repeat the 0.744/0.256 pooled figures, the 0.0426/0.2461 quantile pair, the 22.49%
volume-target figure or the 0.861-0.930 coverage spread. (c) Fresh unclaimed Lane A candidates: Sakana Sawara's December 2026
pre-training start (announced target 2027 weights), Google Africa Applied AI Lab's first cohort, the Lancet Global Health
Tanzania retinopathy RCT follow-up coverage. (d) Friday 4 December is open for either lane; nothing is staged.

## Publishing note, Friday 4 December 2026

**Post.** `2026-12-04-thirteen-languages-call-queue-vela-launch.md` — Lane A, non-Western positive story.
Botlhale AI (South Africa) launched Vela 4.0, in-call agents and speech APIs for thirteen languages at
Workshop17 Watershed, Cape Town on 27 November, with a second launch in Johannesburg on 3 December.
The angle is the one the launch material does not give you: what a thirteen-language list actually covers,
and how many utterances it takes to trust a per-language error rate.

**Sources (body-level, verified).** BusinessTech Africa, 3 Dec 2026 — product scope (Vela 4.0, agents,
ASR/TTS/translation APIs), the 13-language claim, founded 2019 by Thapelo Nthite, Grindstone cohort 10
(2022/23), and the explicit non-disclosure of pricing, performance specifications and customer names.
The Open Letter — Vela's origin as post-call analytics, the code-switching/noisy-line design goal,
the South African AI Awards multilingual category, Innovation City 2025, ~150,000 contact-centre jobs
in 2024, and the "nine in ten" quote. Company page `botlhale.ai/speech-apis` — the twelve African
languages plus English (SA); the site still headlined Vela 3.0 at check time.
Statistics South Africa, Census 2022 Statistical Release P0301.4 (downloaded, `pdftotext -layout`),
Tables 2.8 and 2.9 — national and provincial home-language distribution.
Bisani and Ney, ICASSP 2004 — bootstrap significance for ASR evaluation.

**Measured (own code, stdlib only).** Two blocks, each md5-identical across two runs
(`bd8a7344ccd8f5f023e379bddd3a2cd7`, `688f3206b4d1f3aac3e94aaa6111b2d2`); 2/2 python-to-text pairs
byte-identical. Block 1: list coverage 97.8% nationally, 89.1% for the ten African official languages
alone, English home language 8.7% (so 91.3% speak something else at home), residual Shona 1.2% /
Chichewa 0.3% / Portuguese 0.2% / Khoi-Nama-San 0.01% / sign 0.02% / Other 0.4%; per-province coverage
96.3% (Gauteng) to 99.4% (Free State). Block 2: 545 utterances for a +/-3 point interval at 15% WER,
385 at 10%, 4.9-point half-width and 7.4-point minimum detectable gap at n=200, pool sizes from 2,234
(isiZulu) to 45,417 (Shona), and 38 isiNdebele utterances inside a 2,234-utterance random pool.
19 prose figures asserted against fresh stdout, none missing. No block prints a wall clock.

**Verification.** Front matter 0 errors (192 files, 2 pre-existing warnings elsewhere); no `post_url`,
no `cover:` key, no `.png` path; all four `/posts/` links resolve; prose gate PASS (2,486 checker words,
0 prose em dashes, 0 title-case headings, 0 emoji); humanizer pass applied (four prose rewrites, no
change to front matter, fences, links or numbers). Coverage 3,417 full / 2,609 code-excluded across four
fences, against the four most recent siblings at 3,359-3,666 full and 2,600-3,343 code-excluded: in band.
Cover `assets/blog/cover-thirteen-languages-call-queue-vela-launch.svg` to `assets/img/...webp`,
29,882 bytes, 1200x630 VP8, no unescaped ampersands. Commit `c845da2`, build run 47322804620 succeeded,
live permalink 200 with the title and the 97.8% figure present, cover 200 at matching byte size, homepage
listing the slug.

**Gap inventory.** Still NO post for **Friday 20 November** or **Saturday 21 November**. November
otherwise runs 1-19 and 22-30; December runs 1-4.

**Next-session actions.** (a) Backfill Nov 20 (Lane A) and Nov 21 (Lane B) directly to `_posts/` with
their own past dates; the Orange Q4_K_M quantisation-quality check is still unused and still fits the
Nov 21 slot. (b) The Vela/Botlhale angle is CONSUMED — do not re-run it, and do not repeat the
97.8 / 89.1 / 96.3 / 99.4 coverage figures, the 545-utterance, 4.9-point and 7.4-point sample-size
trio, or the Shona 1.2% residual decomposition. (c) Fresh unclaimed Lane A candidates: Sakana Sawara's
December pre-training start (announced target 2027 weights), the Lancet Global Health Tanzania
retinopathy RCT follow-up. (d) Saturday 5 December is open for either lane; nothing is staged.

---

## Publishing note — 2026-12-05 (Saturday, Lane B tutorial)

**Post.** `_posts/2026-12-05-one-percent-mix-eight-passes.md`, slug
`one-percent-mix-eight-passes`, title "One Percent of the Mix, Eight Passes of the Corpus".
Technique: mixture weights → effective epochs (`e_i = p_i·T/C_i`), temperature flattening, coverage
`1 - exp(-e)`, and the four-epoch repetition finding. Lane alternation respected: Dec 2 Lane A
(Soma-1X), Dec 3 Lane B (conformal), Dec 4 Lane A (Vela), Dec 5 Lane B (this post).

**Why this subject.** The first candidate was MinHash/LSH dedup; `grep` found
`_posts/2026-09-30-minhash-lsh-corpus-dedup.md` already owning that subject, so the dedup material was
folded into this post as one section (the `C_i` denominator) instead of re-published. Checked the
`_posts/` corpus for overlap on mixture weights, effective epochs, DoReMi, loss masking, feature
hashing and language-ID thresholds before writing: no dedicated sibling for any of them.

**Sources (body-verified).** Muennighoff et al., *Scaling Data-Constrained Language Models*,
arXiv:2305.16264 — up to 4 epochs of repeated data gives negligible loss change, decay beyond; 400
runs, up to 900B tokens and 9B parameters. Xie et al., *DoReMi* arXiv:2305.10429 — 280M proxy → 8B,
+6.5 points, 2.6x fewer steps. Penedo et al., *FineWeb* arXiv:2406.17557 — 15T tokens from 96
snapshots; 5-grams with 112 hashes in 14 buckets of 8; global dedup removed up to 90% of
base-filtered data from the oldest crawls, left 4T tokens, gave little improvement. Penedo et al.,
*FineWeb2* arXiv:2506.20920 (PDF, `pdftotext -layout`) — per-language global MinHash, cluster-size
metadata, Tang et al. upsampling weights 3/5/8/10 and the paper's argument against them.

**Measured (own code, stdlib only).** Two blocks, each md5-identical across two runs
(`1199c372…`, `da6d477a…`); 2/2 python-to-text pairs byte-identical. Block 1: 40B-token fixture,
epochs 0.04 / 0.03 / 0.10 / 2.67 / 8.00; α sweep 0.5 → Wolof 3.60 epochs at a 0.004 weight; the same
1% weight spans 8.00 to 0.01 epochs across corpus sizes; billed vs covered 1→0.63, 4→0.98, 8→1.00.
Block 2: 400,000 i.i.d. draws, realized shares 0.7004 / 0.1500 / 0.1001 / 0.0393 / 0.0102, never-seen
0.966 / 0.970 / 0.905 / 0.075 / 0.002 against Poisson 0.966 / 0.970 / 0.905 / 0.073 / 0.000, and
11 of 6,250 batches carrying an in-batch repeat (epoch permutation 0).

**Verification.** Front matter 0 errors (193 files, 2 pre-existing warnings elsewhere); no `post_url`,
no `cover:` key, no `.png` path; all three `/posts/` links resolve; `verify-post-code.py` OK on both
blocks; prose gate PASS (2,555 checker words, 0 prose em dashes, 0 title-case headings, 0 emoji).
Cover `assets/blog/cover-one-percent-mix-eight-passes.svg` → WebP 26,496 bytes, 1200x630 VP8, no
unescaped ampersands. Word count 3,499 full / 2,729 code-excluded across four fences, against the four
most recent siblings at 3,359-3,666 full and 2,594-3,073 code-excluded: in band. Commit `cb407e9`,
build run 47513268757 succeeded, live permalink 200 with the 96.6 figure present, cover 200 at the
same byte size, homepage listing the slug.

**Gap inventory.** Still NO post for **Friday 20 November** or **Saturday 21 November** (unchanged).

**Next-session actions.** (a) Sunday 6 December is Lane A (last two: Dec 4 Lane A, Dec 5 Lane B, so 6
Dec should be Lane A by strict alternation; Dec 6 is a Sunday, so the positive-story lane fits). (b)
Fresh unclaimed Lane A candidates: Sakana Sawara's December pre-training start, the Lancet Global
Health Tanzania retinopathy RCT follow-up, any first-week-of-December African open-model or health-AI
release with two body-level sources. (c) Lane B subjects still unclaimed after this post: loss-mask
correctness for SFT packing, feature-hashing collision damage, language-ID threshold sweeps. (d) The
mixture angle is now CONSUMED — do not repeat the 0.04 / 2.67 / 8.00 epoch trio, the 0.966 never-seen
figure or the 11-of-6,250 in-batch duplicate result.

## Publishing note — 2026-12-06 (Sunday, Lane A positive open-release story)

**Post.** `_posts/2026-12-06-cellgemma-residual-perturbation-screen.md`, slug
`cellgemma-residual-perturbation-screen`, cover `assets/blog/cover-cellgemma-residual-perturbation-screen.svg`
→ `assets/img/cover-cellgemma-residual-perturbation-screen.webp` (35,730 bytes, 1200x630 VP8).

**Lane check.** Dec 4 Lane A (Vela launch), Dec 5 Lane B (mixture epochs), so Dec 6 is Lane A by strict
alternation. Not a Tuesday, so no guard conflict. Grepped `_posts/` for cellgemma (no hits) and confirmed
the slug is unique (`grep -xF` returned nothing). Calendar's own "next-session" suggestion to follow the
Lancet Global Health Tanzania retinopathy RCT was STALE: `2026-10-15-tanzania-retina-screening-trial.md`
already covers that trial. Do not re-open that anchor.

**Story.** Google DeepMind's CellGemma, released 1 December 2026, Apache 2.0 open weights on
Hugging Face (`google/cellgemma-e4b`, lastModified 2026-12-01T13:21:17Z, 14,517 downloads / 607 likes at
check time; repo createdAt 2026-09-27 is staging, not the release). 4.5B effective / 8B total, Gemma 4 E4B
base, 19,881 gene tokens on a 262,144 base vocabulary (282,025 total, checks out), 16K context, 10
per-dataset ExpressionDecoders. Trained on 564M single-cell profiles / ~500B tokens; fine-tuned on 10
datasets, 15,905 perturbations, 235 cell lines, 20 tissue lineages.

**Angle taken.** The residual formulation (`y = max(0, x_ctrl + Δ̄) + δ_res`) as the thing that explains
both the benchmark numbers and the failure modes, plus an audit of which of the 32 published splits are
separable. Not a "new SOTA model" post: the body argues the advantage over mean shift is modest on the
aggregate metrics (Normalized Recovery 0.466 vs 0.389; Benchmark Score 0.818 vs 0.794) and large only on
unseen-perturbation splits. Rhaister's 0.516 Normalized Recovery on narrow coverage is named as the
counter-example.

**Sources (body-verified).** Technical report PDF (18MB, `pdftotext -layout`, 7,053 lines) —
storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf; model card at gemma.ai AND the HF README
(same text, includes the full 32-row table); Google launch blog fetched via `r.jina.ai` (raw blog.google is
JS-gated to curl, MarkTechPost returned 0 chars); cbirt secondary for the compound/line detail, which the
report confirms at lines 316-319 (NVP-BHG712 across all three thyroid lines, CAR T killing in B-CPAP and
IHH-4, marimastat and DMH-1 in B-CPAP only, five compounds to the bench).

**Measured (own code, stdlib only).** Two blocks, each md5-identical across repeat runs
(`949b27e4…`, `78f17342…`); 2/2 python-to-text pairs byte-identical (inline pairing check, because
`check-quoted-output.py` reports "0 quoted-output blocks" on ```text fences — known false negative).
Block 1 (floor arithmetic): 31.9% / 33.5% / 34.7% of 20,000 genes floored, 2.4% / 5.2% / 7.9% of the 8,953
expressed genes pushed to zero. Block 2 (table audit): 32 splits, naive mean 0.427 vs 0.286, gap 0.141,
7 splits inside the combined error bars, 20 clearing twice the bars, family means 0.230 cross-study down
to 0.065 unseen donor/cell type.

**Verification.** Front matter 0 errors (194 files, 2 pre-existing warnings elsewhere); no `post_url`, no
`cover:` key, no `.png` path, no `{{`/`{%`; all three `/posts/` links resolve; `verify-post-code.py` OK on
both blocks; prose gate PASS (2,568 checker words, 0 prose em dashes, 0 title-case headings, 0 emoji).
Word count 3,607 full / 2,744 code-excluded across four fences, against Dec 2-5 siblings at 3,359-3,499
full and Dec 5 at 2,729 code-excluded: in band on the code-excluded figure, ~3% over on full.
Commit `add3295`, push confirmed with local and origin HEAD identical.

**Gap inventory.** Still NO post for **Friday 20 November** or **Saturday 21 November** (unchanged).

**Next-session actions.** (a) Monday 7 December is Lane B (last two: Dec 5 B, Dec 6 A, so 7 Dec = B).
(b) Unclaimed Lane B subjects: loss-mask correctness for SFT packing, feature-hashing collision damage,
language-ID threshold sweeps, per-dataset decoder calibration on top of a foundation model.
(c) Lane A candidates not yet used: Sakana Sawara pre-training start (still only a commitment, needs one
more body-level source before it can carry a post), DeepLeaf's FAO Innovation Award 2026 (MENA, but the
agriculture slot is crowded by Nov 6 and Nov 25 — differentiate or skip), Neural Labs Africa's Meta summit
prize (too thin alone). (d) CellGemma anchors now CONSUMED: the 48.9/32.7/30.8 Pearson figures, the
0.466/0.389 and 0.818/0.794 aggregates, the GPNMB CAR T story, the 19,881-token vocabulary, and the
7-of-32 / 20-of-32 separability counts. Do not re-quote them as new.


## Publishing note — 2026-12-07 (Monday, Lane B tutorial)

**Post.** `_posts/2026-12-07-packed-batch-three-masks.md`, slug `packed-batch-three-masks`, cover
`assets/blog/cover-packed-batch-three-masks.svg` → `assets/img/cover-packed-batch-three-masks.webp`
(31,286 bytes, 1200x630 VP8). Cover metaphor: one token rail carrying two documents, with three mask
panels above it (block-diagonal attention, position numbers restarting at the seam, prompt cells greyed
out plus one dashed seam cell). No sibling uses a stacked three-panel mask diagram; the Nov 30
padding-tax cover is the same object seen from the serving side (pad bars vs a packed row), and the
post's opening paragraph states that difference.

**Lane check.** Dec 5 Lane B, Dec 6 Lane A, so Dec 7 is Lane B by alternation, which also matched the
"next-session" plan in the Dec 6 note. Not a Tuesday. Slot `packed-batch-three-masks` was free
(`grep -xF` empty). Grepped `_posts/` for packing/mask/SFT/loss first: the only neighbour is
`2026-11-30-padding-tax-batch-shape.md`, which covers inference-side batch shape, not the training-side
mask set, so the angle here is the three masks and the loss denominator, not throughput.

**Technique.** Sequence packing for SFT, taught as three independent masks (attention segments,
position ids, labels) plus a four-assertion equivalence check. Three runnable blocks, each self-contained
and numpy-only (`uv run --with=numpy`):
1. Packing arithmetic on 400 synthetic prompt/completion examples — 0.8% padding vs 45.5%/56.0% for
   padded batches of 4/16, 44.1% prompt tokens, three denominators (208,896 / 206,916 / 115,886),
   1.80x cost of dividing by pack slots, per-pack supervised share 16.8-88.7% (5.3x spread).
2. A one-head attention toy model: masked pack equals the unpacked run at `0.00e+00`; with the segment
   mask off document B's loss falls 0.2628 nats, 0.888 of B[0]'s attention mass points into A, TV
   distance 0.3504, argmax flips 8 to 21; the seam target costs 3.2093 nats.
3. A collator audit harness run against four variants: correct (4/4 PASS), `no_seg` (gap 2.58e-01),
   `global_pos` (gap 6.79e-02), `seam_labels` (3 seam targets at 3.4716 nats, invisible to per-document
   loss). The order-invariance assertion is named as the cheapest position-id detector.

**Sources (body-verified).** Krell/Kosec/Perez/Fitzgibbon arXiv:2107.02027 abstract (50% padding claim,
89% at GLUE-cola/128, 2x BERT phase-2, mathematical equivalence); Kundu et al. arXiv:2407.09105 abstract
plus HTML body (per-example masking added in transformers 4.44 per abstract, 4.43 per body — the post says
so); transformers `DataCollatorWithFlattening` docstring + source (`batch["labels"] += [separator_id] +
labels[1:]`, `separator_id=-100`, per-sequence `position_ids`, `position_ids_start` trap for RoBERTa-like
models); TRL SFT docs (`packing`, `assistant_only_loss`, `completion_only_loss` default for
prompt-completion); NeMo packed-sequence docs ((sum s_i)^2 vs sum s_i^2, cu_seq_lens, 10x FLOPs / 6x time,
micro batch = 1, global batch reduced by sequences per pack); Axolotl config reference (`sample_packing`,
`pad_to_sequence_len` default true under packing, `pad_to_multiple_of`, `fa_varlen_kwargs_in_collator`).

**Measured.** 3 python blocks, 3 `text` fences, paired inline (the `check-quoted-output.py` script does
not count `text` fences) — 3/3 stdout byte-identical to the quoted block, md5 stable across repeats
(`1cf4e46c`, `228990f8`, `5311cdda`). No timing figures printed, so the fences stay re-runnable.

**Verification.** Front matter 0 errors (195 files, 2 pre-existing warnings elsewhere); no `post_url`, no
`cover:` key, no `.png` path; all four `/posts/` links resolve; prose gate PASS (2,393 checker words, 0
prose em dashes, 0 title-case headings, 0 emoji); word count 4,032 full / 2,565 code-excluded across six
fences, against Dec 3 at 2,600 and Dec 5 at 2,729 code-excluded (the full figure is high only because this
post carries ~1,470 words of fenced code, which is the code-excluded comparison case).

**Build failure and fix (new pitfall).** The first push (`24efaa0`) FAILED the build:
`Liquid Exception: Unknown tag 'generation' in _posts/2026-12-07-packed-batch-three-masks.md:381`. The
literal `{% generation %}` sat inside inline code in a markdown TABLE CELL, not a fenced code block, so
Pitfall #3's fence guidance did not catch it. Fix: wrap each marker in `{% raw %}...{% endraw %}` inside
the backticks; the page now renders `<code>{% generation %}</code>` with no raw leakage. Static check that
generalises to any future post: strip `{% raw %}...{% endraw %}` spans, then assert no `{%` or `{{`
remains anywhere in the file (code fences included — Jekyll runs Liquid over fences too). The skill's
Pitfall #3 has been extended with this case and with a check of `{%`, not just `{{`.

**Commit / deploy.** `24efaa0` (post + SVG + WebP) → build failed; `43d12da` (raw-tag fix) → run
47849885498 `completed success` in 1m44s; `https://ml.co.ke/posts/packed-batch-three-masks/` returns 200
with the title, the 0.8% figure and the 2.58e-01 table line present, and the homepage lists it.

**Corpus-wide finding (not fixed, do not change unilaterally).** `_config.yml` line 12 has an EMPTY
`timezone:`, so the Actions runner builds in UTC and every post's displayed date is one day EARLIER than
its filename: this post shows `Dec 6, 2026`, CellGemma shows Dec 5, one-percent-mix shows Dec 4. The
convention (midnight EAT) is what the corpus does, so nothing is broken by this post; the fix is a single
`timezone: Africa/Nairobi` line, but it would shift the displayed date of all ~195 posts, so it needs an
explicit decision rather than a cron-run edit.

**Gap inventory.** Still NO post for **Friday 20 November** or **Saturday 21 November** (unchanged from
the Dec 6 note).

**Next-session actions.** (a) Tuesday 8 December belongs to the `tuesday-ai-update` cron — do not stage.
(b) Wednesday 9 December is Lane A; unclaimed Lane A candidates: Sakana Sawara pre-training start (still
needs a second body-level source), DeepLeaf FAO award (agriculture slot crowded by Nov 6/Nov 25), Neural
Labs Africa Meta prize (thin). Prefer a fresh non-Western release or deployment over these three.
(c) Unclaimed Lane B subjects: per-dataset decoder calibration on a foundation model, language-id
threshold sweeps (`annotation-budget-language-classifier` is adjacent — check overlap first), KV-cache
eviction policies, checkpoint-selection under noisy eval. (d) Anchors CONSUMED by this post: the Krell
2021 padding/89% figures, the transformers 4.44/4.43 version conflict, `separator_id=-100`,
`position_ids_start`, NeMo's (sum s_i)^2 complexity and 10x/6x claims, and all measured numbers above
(0.8%, 44.1%, 1.80x, 5.3x, 0.888, 0.2628, 2.58e-01, 6.79e-02, 3.4716). Do not re-quote them as new.

---

## Publishing note — Tuesday 8 December 2026 (`tuesday-ai-update` cron)

**Published:** `_posts/2026-12-08-tuesday-ai-update.md` → https://ml.co.ke/posts/tuesday-ai-update/
(shared permalink, newest file wins; older Tuesday files stay in `_posts/` and remain unreachable at
their own URLs, as expected). Cover reused: `/assets/img/cover-global-ai-roundup-july-2026.webp`.
Build `48046568753` was `cancelled`; ATLAS backup `48046788992` (descendant) deployed it. Live permalink
returns 200 with the title, both categories and the body text.

**Length:** 1,568 naive body words / 1,434 checker words, 0 prose em dashes, 0 title-case headings,
0 emoji (`check-prose-style.py` PASS). That is +14% on the 1 December sibling (1,374 naive). Accepted
because the week carried seven regions plus a 250-word encryption Spotlight; if the lane is to come back
to ~1,375, cut a region bullet or the market-reaction paragraph, not the Spotlight caveats.

**Coverage:** encryption/PQC joint statement + NSA warning (Spotlight), DeepSeek release policy and
Qwen4-35B-A3B / MiniMax M4 (China), AI Act prohibition 9 live 2 Dec and the Paris eight (Europe),
Core42 Compass One + Khazna 200MW (MENA), Kenya ODPC AI guidance + stalled AI Bill + funding drop
(Africa), GigaChat 4 (Russia), Brazil's 2.3bn reais (Latin America), Amazon Ergo + Gemini Live + Anthropic
India lab (Western). Every figure body-verified via `extract-web-text.py`; Reuters was 401 to curl, so its
claim is attributed from the TNW body, which quotes the same Bloomberg reporting.

**Anchors now consumed** (do not re-quote as new): the four DeepSeek risk areas and seven-member ethics
committee, "first half of 2027" migration date, Prince's "post-AI standards" line, the bitcoin 14%/10.9%/
$52,702 move, prohibition 9's 2 Dec 2026 date, Annex III 2 Dec 2027 and Annex I 2 Aug 2028, the €150bn
Paris figure, 200MW of Stargate UAE, Kenya's KES 5 million ceiling and 72-hour clock, GigaChat 4's 708bn,
Brazil's 2.3bn reais, and the $170M→$16M Africa funding drop (also used in the 1 Dec post).

**Known issue unchanged:** `_config.yml` still has an empty `timezone:`, so the post renders as
`Dec 7, 2026`. Corpus-wide and pending an explicit decision; not touched here.

**Next-session actions.** (a) Wednesday 9 December is Lane A — grep `_posts/` before picking an anchor.
(b) Tuesday 15 December is owned by this same cron; nothing to stage. (c) If the encryption story develops
(published methods, an actual algorithm break), it warrants its own post rather than another roundup bullet.

---

## Publishing note — Wednesday 9 December 2026 (Lane A, positive research story)

**Post.** `_posts/2026-12-09-nine-fourths-matrix-exponent.md`, slug `nine-fourths-matrix-exponent`, live at
https://ml.co.ke/posts/nine-fourths-matrix-exponent/ (canonical slug, no collision). Cover
`assets/blog/cover-nine-fourths-matrix-exponent.svg` -> `assets/img/cover-nine-fourths-matrix-exponent.webp`
(24,922 bytes, 1200x630 VP8). Metaphor: the multiplication-tensor grid on the left (indices i, j, k with
the red product entry), a dashed tripod whose three unit arms share one label `l` at rate 8/3, and the
exponent axis on the right with 3.000 / 2.807 / 2.371055 and a red 2.25 floor. Label dump before design
showed no sibling cover with 9/4, omega, tripod or an exponent axis; the Nov 30 padding-tax cover is the
nearest neighbour (tensor widths) and the post's opening paragraph is about kernels, not the tripod.

**Lane check.** Dec 6 Lane A, Dec 7 Lane B, Dec 8 Tuesday (roundup cron), so Dec 9 is Lane A by
alternation and matches the Dec 7 note's plan. Not a Tuesday. `.scheduled/` empty, so no legacy file.
Anchor came from the Dec 7 note's "prefer a fresh non-Western release or deployment" caveat being
overridden by a stronger technical story: the 24 Nov OpenAI preprint was the most substantive,
best-documented positive item in the 21-day window, and it is the first post in the corpus on algebraic
complexity (grep for Strassen/matrix-multiplication returned only optimisation-around-matmul posts).

**Story.** OpenAI preprint, 24 November 2026, 111 pages: `omega_F = 9/4` over every field in formal
arithmetic circuits, with a lower bound of `ceil(n^(9/4)/2)` multiplication or division gates. Upper bound
was OpenAI's 2 October preprint (over C) plus Amanov-van den Berg-Zuiddam (every field, after Lu). New
material is the lower bound, proved by showing that a strict saving below 9/4 compresses tensor powers
enough to violate Theorem 2.2, a volume lower bound for testing t independent lists for duplicates. The
first superlinear circuit lower bound for a non-trivial problem was noticed by Or Zamir (Tel Aviv) and Ryan
Williams (MIT), not by the authors; New Scientist 4 Dec carried the story, OpenAI did not comment, Dan
Roberts posted "we knew" on X.

**Sources (body-verified).** Preprint PDF downloaded and `pdftotext -layout` read (abstract, sections
1.1-1.5, 2.1-2.3, references 5/11/35/36/39/41-45/50/53, sigma < 1/2 on p.14). New Scientist article via
`extract-web-text.py` (quotes from Williams and Zamir, byline Matthew Sparkes, 4 Dec, modified 7 Dec).
arXiv:2611.09716 abs page (Dogan-Lysikov-Sakabe-Walter exposition, submitted 6 Nov, upper bound only).
Repository: `CONTENTS.md` (736 manuscripts, 376 result families), `lean/ComparatorChallenges/MatrixExponent.lean`
(gates constant/input/add/sub/mul, cost 1, no division gate, three `sorry`-stubbed theorems = the challenge),
`lean/OAI/LinearAlgebra/SpectralBooks/ExactExponent.lean` (solution, no `sorry`, proves from imported lemmas),
`ComparatorChallenges/MatrixExponent.json` (permitted axioms) and `README.md` (comparator command). dev.to
audit of 25 Nov cited for the negative finding (no named expert review, no word-RAM answer) with explicit
attribution.

**Measured.** 2 python blocks, 2 `text` fences; stdout byte-identical to the quoted blocks, 2/2, and md5
stable across repeat runs (`7ccfc816`, `10fa6284`). `verify-post-code.py` OK. No timing figures printed.
Key numbers quoted in prose all come from the paper (9/4, n^(9/4)/2, 2.371055, 2.258, max{ab,bc,ca,(abc)^(3/4)},
alpha in [1/2,2/3], 2.5n^2-3n, 3n^2-o(n^2), 2n^2-ceil(log2 n)-1) or from the demo (40, 82, 5, 23, 11586, 512/19683/262144).

**Word count.** 4,000 full / 3,354 code-excluded across 2 runnable blocks, against Dec 2 at 3,359/3,073,
Dec 4 at 3,417/2,609 and Dec 6 at 3,607/2,744. That is +11% full on the top sibling and +6% code-excluded,
accepted because the post carries three tables and two demos and every paragraph does work; trimmed ~200
words from the first draft. Prose gate PASS (3,160 checker words, 0 prose em dashes, 0 title-case headings,
0 emoji). Front matter 0 errors (197 files, 2 pre-existing warnings elsewhere); no `post_url`, no `cover:`
key, no `.png` path; all four `/posts/` links resolve; no `{%` or `{{` outside `{% raw %}` spans.

**Commit / deploy.** `55868f2` (post + SVG + WebP), run 48289257917 `completed success` in 2m12s;
permalink returns 200 with title, both categories, the 9/4 and 2.371055 strings, and the cover WebP 200;
homepage lists the slug. This note is a second commit.

**Anchors now consumed** (do not re-quote as new): 9/4 and n^(9/4)/2, the 2 October upper bound, 2.371055,
2.258, sigma < 1/2, the tripod ratio 6/(8/3), 736 manuscripts / 376 families, Blaser 2.5n^2-3n, Landsberg
3n^2, Landsberg-Michalek 2n^2-ceil(log2 n)-1, crossovers 40/82, ceil values 5/23/11586, (abc)^(3/4) rows,
the Williams "black hole" quote, the Zamir 1%->5% quote, Roberts' "we knew", and the Lean cost-model mismatch.

**Known issue unchanged.** `_config.yml` has an empty `timezone:`, so this post renders as `Dec 8, 2026`.
Corpus-wide, pending an explicit decision; not touched here.

**Gap inventory.** Still NO post for Friday 20 November or Saturday 21 November (unchanged since the Dec 6 note).

**Next-session actions.** (a) Thursday 10 December is Lane B: unclaimed tutorial subjects are per-dataset
decoder calibration on a foundation model, language-id threshold sweeps (check overlap with
`annotation-budget-language-classifier`), KV-cache eviction policies, checkpoint selection under noisy eval.
(b) Tuesday 15 December belongs to `tuesday-ai-update`; do not stage. (c) Two backfills (20/21 Nov) remain
owed. (d) The OpenAI Math Release series is now a lane of its own: the same reference list cites an ETH-is-false
paper (25 Oct), circuit lower bounds for Hamiltonian cycle and the permanent (24 Nov) and Euclidean geometry in
the asymptotic spectrum (24 Nov). Any of those could carry a future Lane A post, but each needs body-level
verification from its own PDF and a check of whether its Lean challenge differs from its prose.

## Publishing note — 2026-12-10 (Thursday, Lane A)

**Post.** `_posts/2026-12-10-kenya-health-ai-sandbox-audit.md`, "A Sandbox Before the Ward: Kenya's
Health AI Testbed and the Audit It Needs". Cover `assets/blog/cover-kenya-health-ai-sandbox-audit.svg`
→ `assets/img/cover-kenya-health-ai-sandbox-audit.webp` (35 KB, 1200x630, ffmpeg render verified).
Lane A, chosen because the last three days ran B on 5, 7 and 9 December (A last used 6 December).
`.scheduled/` was empty, so this is a direct-to-`_posts/` day with today's date at `00:00:00 +0300`.

**Story.** On 3 December 2026 PS for Medical Services Dr Ouma Oluga met a Google DeepMind delegation
(Catherine Pollard, Director of Impact; Pascal Mwele, Google Cloud) and discussed a proposed **Kenya
Health AI Sandbox** to test and evaluate AI before wider adoption, with four priority areas: maternal
and newborn health, clinical decision support, disease surveillance, commodity supply chain. Primary
source is the MoH notice (posted 5 Dec). The angle is deliberately not "DeepMind in Kenya": it is the
evaluation design, because a sandbox is a sampling decision before it is a model decision.

**Sources body-verified.** health.go.ke (primary, full readout); KBC 3 Dec (Christine Muchira); Radio
Kaya 3 Dec (Athuman Luchi, carries the "before wider adoption" wording); The Star 7 Dec (Eunice
Magwambo: PROMPTS operating numbers, MMR 355/100k, 30,400 stillbirths, 15/1,000, >40% intrapartum);
Kenyans.co.ke 25 Aug (DHA seven tenders, Taifa Care RMNCAH platform, FHIR audit requirement); PLOS
Medicine PMC11835334 (PROMPTS cluster RCT, re-read this run); npj Digital Medicine s41746-026-03111-5
(249 physicians, Kenya +18pp, published 9 Sep — used only with its own caveats); ict.go.ke (AI Strategy
2025-2030); ODPC Guidance Note on Processing of Health Data (purpose limitation, DPIA threshold); OECD.AI
(CA Kenya regulatory sandbox).

**Rejected candidates, to save a future session the search.** Tanzania DR screening Lancet RCT (already
the Oct 15 post); Accra Applied AI Lab Demo Day 9 Dec (the Nov 13 post already covers that cohort);
Nature subseasonal forecast / probabilistic bias correction (published Oct, outside the 21-day window);
npj multi-country physician RCT (9 Sep, outside the window, used as supporting evidence only);
AIRF pan-African AI education (9-13 Nov, outside the window); Orange Wolof models (Nov 22 post);
UTA/SITAS-IL $40M ag consortium 9 Dec (verifiable but a US-university announcement).

**Measured.** 2 python blocks, 2 `text` fences; stdout byte-identical to the quoted blocks, 2/2
(md5 stable on repeat runs). `verify-post-code.py` OK. No timing figures printed. A second one-off
calculation outside the post: two-proportion sample size for a 15.0 → 13.5 per 1,000 stillbirth rate at
80% power, two-sided 5% = 98,001 births per arm (quoted as "about 98,000"). Prose gate PASS (3,089
checker words, 0 prose em dashes, 0 title-case headings, 0 emoji). Front matter 0 errors (198 files,
2 pre-existing warnings elsewhere); no `post_url`, no `cover:`, no `.png` path; all four `/posts/` links
resolve; no `{%` or `{{` outside raw spans.

**Word count.** 3,853 full / 3,379 code-excluded across 2 runnable blocks, against Dec 5 at 3,499,
Dec 6 at 3,607, Dec 7 at 4,040 and Dec 9 at 3,999. In band, no trimming needed.

**Commit / deploy.** `85ac8e6` (post + SVG + WebP). Build pending at note-writing time; permalink check
follows in the report.

**Anchors consumed** (do not re-quote as new): the 3 Dec MoH-DeepMind meeting and its four priority
areas; the seven DHA tenders of 25 Aug; PROMPTS ITT indices (0.06-0.09 SD across five domains, danger
sign care seeking p=0.096); 3M mothers, KSh 96 per enrollee, 10,000 queries/day, 90% self-reported care
receipt; MMR 355/100k, ~5,000 deaths a year, 30,400 stillbirths, 15/1,000, >40% intrapartum; the 249-
physician Kenya +18pp result as a *controlled-condition* figure; 149 danger signs / 1,490-7,450 audited
messages / 1.7%-13.7% Wilson interval; 98,000 births per arm.

**Gap inventory.** Still NO post for Friday 20 November or Saturday 21 November (unchanged since the
Dec 6 note).

**Next-session actions.** (a) Friday 11 December is Lane A by rotation? No — the last three runs were
B on 5/7/9 and A on 10, so 11 December should be Lane B: unclaimed tutorial subjects are per-dataset
decoder calibration on a foundation model, language-id threshold sweeps (check overlap with
`annotation-budget-language-classifier`), KV-cache eviction policies, checkpoint selection under noisy
eval. (b) Tuesday 15 December belongs to `tuesday-ai-update`; do not stage. (c) Two backfills (20/21 Nov)
remain owed. (d) The Kenya sandbox is a live thread: if a protocol, budget or MoU is published, that is a
follow-up Lane A post with the same measurement frame, not a re-description of the meeting.

## Publishing note — 2026-12-11 (Friday, Lane B tutorial)

**Post.** `_posts/2026-12-11-best-checkpoint-not-highest-score.md`, slug
`best-checkpoint-not-highest-score`, title "The Best Checkpoint Is Not the Highest Score". Cover
`assets/blog/cover-best-checkpoint-not-highest-score.svg` → `assets/img/cover-best-checkpoint-not-highest-score.webp`
(25 KB, 1200x630, from `tools/gen_cover_checkpoint_1211.py`). `.scheduled/` was empty, so the
self-contained lane ran; nothing was orphaned.

**Lane B — technique.** Selection bias when a training script keeps the checkpoint with the highest eval
score. Two numpy-only simulations: 2,000 runs of five selection rules over 16 checkpoints on a 300-item
eval set, then a 3x3 sweep of eval size × candidate count. Differentiated from `paired-eval-significance`
(Oct 21, gating a two-system comparison) in the intro: this is one model across many checkpoints, and the
cost is split into regret (what you ship) and exaggeration (what you report).

**Measured anchors** (reproduced from the published blocks, deterministic md5):

- naive argmax over 16 checkpoints: 0.50 pp regret, +2.31 pp reported-true, correct 20.8%; one-SE
  earliest: 1.10 pp regret, 8.5%, 2.41 epochs early; two eval passes: 0.37 / +1.53 / 24.1%; split-half:
  0.72 regret but +0.01 reported-true; top-3 plus a fresh 4n set: 0.29 / +0.58 / 28.0%.
- Sweep (300 runs per cell): exaggeration 4.40 pp (100 items, 16 checkpoints) down to 1.07 pp (1,000
  items, 16 checkpoints); 1 SE at p=0.835 is 3.71 / 2.14 / 1.17 pp for 100 / 300 / 1,000 items; paired
  1 SE between adjacent epochs 2.38 pp against 3.03 pp unpaired.
- One-off arithmetic outside the blocks: E[max of 16 iid normals] = 1.768 (40,000 draws); n = 10,586 for
  a 1 pp gap at 95% with two independent samples.
- Worked example (worst of 2,000 runs): epoch 4 at 0.860 observed against 0.795 true; 1-SE window of nine
  candidates; confirmation at n=3,000 picks epoch 10 at 0.851 (95% CI 0.837-0.863), true 0.835.

**Verification.** 3 python blocks, 3 `text` fences; stdout byte-identical to the quoted blocks, 3/3 via
the inline pairing check (the fences are tagged `text`, so `check-quoted-output.py` reports "0
quoted-output blocks"). md5 stable across repeat runs; no timing figures printed. `verify-post-code.py`
OK. Prose gate PASS (2,690 checker words, 0 prose em dashes, 0 title-case headings, 0 emoji). Front
matter 0 errors (199 files, 2 pre-existing warnings elsewhere); no `post_url`, no `cover:`, no `.png`
path; all four `/posts/` links resolve.

**Word count.** 4,117 full / 2,968 code-excluded across 3 runnable blocks, against Dec 5 at 3,499, Dec 6
at 3,607, Dec 7 at 4,040, Dec 9 at 3,999 and Dec 10 at 3,853. 1.9% over the full-body top of that range
and inside it on the code-excluded measure; accepted under the citation-dense precedent.

**Sources** (body-level): Cawley & Talbot, JMLR 11:2079; Varma & Simon, BMC Bioinformatics 7:91 (null-set
demonstration, 18.5% / 38%); glmnet `cv.glmnet` (`lambda.1se`); Brown, Cai & DasGupta, Statist. Sci.
16(2):101; Recht et al., arXiv:1902.10811 (3%-15% CIFAR, 11%-14% ImageNet); Dodge et al., arXiv:1909.03004;
HF Transformers `TrainingArguments` (`load_best_model_at_end`, `metric_for_best_model` default `loss`).

**Commit / deploy.** `cb5bc25` (post + SVG + WebP + generator). Build queued at note-writing time;
permalink check follows in the report.

**Gap inventory.** `.scheduled/` is empty and has been since 17 Sep. Still NO post for Friday 20 or
Saturday 21 November.

**Next-session actions.** (a) Saturday 12 December is Lane A: a positive story inside the 21-day window,
grep `_posts/` before choosing. (b) Tuesday 15 December belongs to `tuesday-ai-update`; do not stage.
(c) The two November backfills are still owed. (d) Remaining unclaimed tutorial subjects: per-dataset
decoder calibration, language-id threshold sweeps (check `annotation-budget-language-classifier`),
KV-cache eviction policies, checkpoint averaging/EMA as a variance reducer.

## Publishing note — 2026-12-12 (Saturday, Lane A story)

**Post.** `_posts/2026-12-12-terrabase-protein-catalogues.md`, slug `terrabase-protein-catalogues`,
title "Half a Percent of the Headline: What Mandrake's TerraBase Actually Ships". Cover
`assets/blog/cover-terrabase-protein-catalogues.svg` → `assets/img/cover-terrabase-protein-catalogues.webp`
(30 KB, 1200x630, from `tools/gen_cover_terrabase_1212.py`). `.scheduled/` was empty, so the
self-contained lane ran; nothing was orphaned.

**Lane A — story.** Mandrake Bio (Bengaluru) released four protein-family catalogues from its TerraBase
database on Hugging Face under CC BY 4.0 on 10 December 2026: Cas9, recombinases (tyrosine + large
serine), reverse transcriptases, cytochrome P450s. Asia/India, open data for builders, no incident
material. Differentiated from `crop-model-seven-countries` (Nov 6, a shared agri model crossing borders)
by reading the download itself rather than a deployment claim.

**Why this one.** Candidate scan first surfaced Neural Labs Africa's Meta Startup-of-the-Year win
(Istanbul, 4 Dec) and DeepLeaf's FAO Innovation Award (3 Dec) — both already covered on 25 Oct and
6 Nov respectively, so both were rejected as repeat coverage before writing. The TerraBase release had
no prior mention and ships an artifact that can be measured.

**Measured anchors** (all reproduced from the published blocks; md5 stable across runs):

- Released total 5,450,466 proteins, 0.494% of the 1,102,877,376 representative records in the company
  blog; 1.467 GB compressed across four `.jsonl.gz` files; 269.1 bytes per record; full set extrapolates
  to 296.8 GB. Family sizes: P450 3,052,712 / TSR 1,675,181 / LSR 283,214 / Cas9 227,539 / RT 211,820.
- Cluster ladders (published): 30% clusters 1,935 Cas9, 9,565 RT, 39,901 TSR, 3,365 LSR, 46,206 P450
  (P450 over the 2,414,704 heme-intact records). Sum 100,972 lineages over 4,812,458 ladder records =
  47.7 rows per lineage; Cas9 alone 117.6 rows per lineage, RT 22.1.
- Cas9 file audit: 227,539 records, all distinct; RuvC-I motif 132,906 (58.41%); GLDIG+GLDLG 77.4% of
  calls; motif-absent subset p10 874 / p90 1,714 against motif-present 1,047 / 1,483; tier Q 132,677;
  `metadata.domain` present for only 31,886 (14.0%) because the ENA metagenome side omits it.
- RT file audit: 211,820 records, all distinct; mean/median length 462.0/431; motif C 182,743 (86.3%);
  12,370 at or above 800 aa; tier Q/B 178,541/33,279; domain complete (bacteria 184,353, Virus 25,758,
  archaea 1,454, Provirus 255); 262.6 bytes per record.
- Card comparisons quoted as published: Cas9 ≥800 aa 226,873 vs CRISPR-Cas Atlas 86,629 (2.62x), 30%
  1,883 vs 350 (5.38x); viral RT 0.71x at 90% and 0.73x at 85% against Zheng 2025; P450 heme-intact
  16.1x against P450Atlas's 149,994; proMGE totals declared non-comparable (5 families vs 2).
- Company-only claims, labelled as such: 500,052-record sample with 59.4% no UniRef50 match / 81.7% no
  UniRef90 match; 4.9x / 3.9x / 4.7x at 100/90/50% identity; TOI's 192-candidate recombinase generation
  test at 48 vs 6 computational passes, with lab validation pending.

**Verification.** 3 python blocks, 3 `text` fences; stdout byte-identical to the quoted blocks, 3/3 via
the inline pairing check (fences tagged `text`, so `check-quoted-output.py` would report 0 pairs).
`verify-post-code.py` OK. Prose gate PASS (2,574 checker words, 1 prose em dash, 0 title-case headings,
0 emoji). Front matter 200 files / 0 errors (2 pre-existing warnings elsewhere). No `post_url`, no
`cover:`, no `.png` path; all five `/posts/` links resolve. MMseqs2 clustering was NOT re-run — every
cluster figure is attributed to the card.

**Word count.** 3,554 full body, against Dec 10 at 3,853, Dec 6 at 3,607 and Dec 4 at 3,417. In band.

**Sources** (body-level): The Hindu 10 Dec; Times of India 10 Dec; The Hindu BusinessLine 10 Dec; UNI
11 Dec; the HF dataset card + Cas9/RT METHODS and BENCHMARKS; Mandrake's TerraBase blog; Ruffolo et al.
Nature 645:518 (Atlas comparator); Steinegger & Söding Nat Biotechnol 35:1026 (MMseqs2).

**Commit / deploy.** `14490ca` (post + SVG + WebP + generator); build and permalink check in the report.

**Gap inventory.** `.scheduled/` is empty and has been since 17 Sep. Still NO post for Friday 20 or
Saturday 21 November.

**Next-session actions.** (a) Sunday 13 December is the prevention/useful lane: pick Lane B unless the
last two posts are both tutorials, in which case a second Lane A story; grep `_posts/` first.
(b) Tuesday 15 December belongs to `tuesday-ai-update`; do not stage. (c) The two November backfills are
still owed (20/21 Nov). (d) Unclaimed tutorial subjects: per-dataset decoder calibration, language-id
threshold sweeps (check `annotation-budget-language-classifier`), KV-cache eviction policies, EMA
checkpoint averaging, and now a protein-sequence tokenizer/encoder cost post, which the TerraBase files
would support.

## Publishing note — 2026-12-13 (Sunday, Lane B tutorial)

**Post.** `_posts/2026-12-13-kv-cache-eviction-policy-audit.md`, slug `kv-cache-eviction-policy-audit`,
title "Who Survives the Squeeze: auditing a fixed KV cache budget". Cover
`assets/blog/cover-kv-cache-eviction-policy-audit.svg` → `assets/img/cover-kv-cache-eviction-policy-audit.webp`
(33 KB, 1200x630, hand-written SVG via `ffmpeg`; new metaphor, a gate narrowing into a 96-slot tray with a
chute dropping the instruction block, distinct from the Sep 27 tape/bar-chart cover). `.scheduled/` was
empty, so the self-contained lane ran; nothing was orphaned.

**Lane B — tutorial.** KV-cache eviction policy auditing: six policies (sliding window, sink+window,
cumulative mass, single-step mass, random, structural protection) at one 96-slot budget, measured as
per-segment retention rather than sequence accuracy. Algorithm lane, no incident material. Differentiated
in the intro from `kv-cache-quantization-long-context` (Sep 27, bytes per value and the accumulator) and
`vllm-llm-serving` (Jul 10, PagedAttention allocation): this post is about *which* tokens survive, not
how many bytes they take or where they are stored.

**Measured anchors** (all from the post's own blocks; numpy, seed 11 / seed 5, md5 stable across repeat
runs):

- Signal diagnosis (100 contexts): sink block 2.53x uniform mass per token, answer 5.73x, instruction
  block 0.99x; median instruction rank 515 of 1024, answer rank 1 of 1024.
- Policy table (60 contexts, budget 96 of 1024 = 9.4%): window 0/0/0 answer/instr/joint with 75% tail;
  streaming 0/0/0 with 100% sinks and 72% tail; heavy-hitter 100/0/0 with 100% sinks; last-step 98/26/22;
  random 8/10/0; protected 100/100/100.
- Budget sweep: unprotected joint 0/0/0/2 percent at 9/16/25/38 percent retention (instruction column
  0/1/4/23), protected 100/100/100/100 at every budget.
- Paper figures quoted as published: H2O 20% heavy hitters, up to 29x/29x/3x over DeepSpeed
  ZeRO-Inference, HF Accelerate, FlexGen; StreamingLLM four initial tokens, 4M tokens, 22.2x; SnapKV
  3.6x generation / 8.2x memory at 16K, 380K on one A100-80GB; TOVA 1/8 cache, 4.8x; protection study
  F1 <= 0.064 unprotected, 69-90% of ceiling recovered with 10% reserved per boundary at 13% retention,
  position-0 sink ~75% of prefix mass, other boundary tokens ~0.41x uniform.

**Verification.** 3 python blocks, 3 untagged output fences: `check-quoted-output.py` reports 3/3
byte-identical (run under `uv run --with=numpy`), `verify-post-code.py` OK. Prose-figure asserter: 24
figures from prose/tables matched their own block's stdout, determinism re-checked. Prose gate PASS
(2,535 checker words, 0 prose em dashes, 0 title-case headings, 0 emoji). Front matter 201 files /
0 errors (2 pre-existing warnings elsewhere). No `post_url`, no `cover:`, no `.png` path; all four
`/posts/` links resolve. Prior-block numbered args: the sweep's quoted 16% row printed 1% on the post's
own block (the scratch version consumed an extra rng draw), so the quote was corrected to the file's
stdout before commit.

**Word count.** 3,906 full body / 2,695 code-excluded, against siblings Dec 11 4,117/2,968, Dec 9
3,999/3,353, Dec 7 4,040/2,573. In band on both measures with three code blocks.

**Sources** (body-level): arXiv 2306.14048 abs (H2O); arXiv 2309.17453 PDF + abs (StreamingLLM, ICLR
2024); arXiv 2404.14469 abs (SnapKV); arXiv 2401.06104 abs (TOVA); arXiv 2605.18053 abs (protection
study, 18 May 2026); arXiv 2510.00231v2 PDF via `pdftotext -layout` (pitfalls, revised 13 May 2026);
llama.cpp `tools/server/README.md` raw for `--keep` and `--swa-full`.

**Commit / deploy.** `6bb7d42` (post + SVG + WebP). Build 49105952546 completed success at 1m27s;
`/posts/kv-cache-eviction-policy-audit/` 200 on first attempt; homepage lists it; cover WebP serves 200.

**Gap inventory.** `.scheduled/` still empty. Still NO post for Friday 20 or Saturday 21 November.

**Next-session actions.** (a) Monday 14 December: Lane A story (last two posts are Dec 12 Lane A and
Dec 13 Lane B, so alternate to Lane A); grep `_posts/` for the candidate first. (b) Tuesday 15 December
belongs to `tuesday-ai-update`; do not stage. (c) The two November backfills are still owed (20/21 Nov).
(d) Unclaimed tutorial subjects after this post: per-dataset decoder calibration, language-id threshold
sweeps (check `annotation-budget-language-classifier`), EMA checkpoint averaging, protein-sequence
tokenizer/encoder cost (TerraBase files would support it), and prefix-cache hit-rate accounting.

## Publishing note: 2026-12-14 (Lane A, positive AI story)

**Post.** `2026-12-14-genai-for-good-corpus-before-chatbot.md`, "The Corpus Before the Chatbot:
Reading the Three GenAI for Good Winners" — slug `/posts/genai-for-good-corpus-before-chatbot/`,
cover `assets/blog/cover-genai-for-good-corpus-before-chatbot.svg` + WebP, categories [AI in Africa,
AI Engineering].

**Lane/story.** Lane A. IEEE Spectrum's 7 December 2026 progress report on the first IEEE/ITU GenAI
for Good Challenge winners: AgriConnect Lesotho (Keletso, district-curated agronomy RAG, maize and
beans, 14 extension workers / two districts pilot), Innov8AI (ASante, The Gambia, ministry-curated
NCD guidance), PolisenseAI (MEWA, Bangladesh, Bengali voice/SMS drought and weather advice).
Winners were announced July 2026; the post states that date and treats the December report as the
news hook (Spectrum `datePublished` 2026-12-07T19:00:01Z, verified in page metadata).
Angle: the corpus owner and the answerability gate, differentiated from the Aug 2 language-RAG post
and the Sep 19 recall@k post (both linked). One toy stdlib block reproduces the district metadata
filter, the score threshold, the citation field, and the ablation showing a filterless Maseru maize
query ties 4-4 with the Leribe maize chunk and returns `leribe-maize`.

**Sources** (body-level): IEEE Spectrum 7 Dec 2026 (Pepitone) — winners, all three prototypes,
Lesotho/Gambia/Bangladesh numbers, Galdos/Thamae quotes; ITU challenge page — launch 7 Oct 2025,
300+ / 79 countries / 80+ experts / 9 finalists, two phases, open-sourcing, timeline; IEEE HT
first-edition page — three use cases, UN partners, "transition ownership"; ITU GENIE.AI page —
hybrid RAG, OPEA, GovStack, Apache 2.0; Jobe et al. eClinicalMedicine 2023;64:102226 (LSHTM PDF) —
47.0% prevalence, 54.7% awareness (45.3% unaware), 32.5% treated, 10.0% controlled, n=9,171 aged 35+;
FAO Lesotho family-farming page — 80% smallholder food share; WFP Lesotho — nearly half below food
poverty line; World Today News 14 Dec 2026 as a cross-check re-report; RAGAS arXiv:2309.15217.

**Verification.** Prose gate PASS (3,082 checker words, 0 prose em dashes, 0 title-case headings,
0 emoji). Front matter 202 files / 0 errors (2 pre-existing warnings elsewhere). `verify-post-code.py`
OK; 1 python block + 1 `text` fence paired inline, stdout byte-identical, deterministic across repeat
runs; prose figures asserted against stdout (3 of 4 answerable, 4 chunks / 2 districts, scores 4/4/3/1,
escalation row). No `post_url`, no `cover:`, no `.png` path; all five `/posts/` links resolve.

**Word count.** 3,819 full body / 3,326 code-excluded / 3,082 checker, against siblings Dec 10
3,853/3,378/3,089, Dec 12 3,554/2,893/2,574, Dec 4 2,486 checker. In band on all three measures.

**Commit / deploy.** `a78bf4c` (post + SVG + WebP). Build 49272956044 completed success at 1m37s;
`/posts/genai-for-good-corpus-before-chatbot/` 200 on first attempt; homepage lists it; cover WebP 200;
title tag correct.

**Gap inventory.** `.scheduled/` still empty. Still NO post for Friday 20 or Saturday 21 November.

**Next-session actions.** (a) Tuesday 15 December belongs to `tuesday-ai-update`; do not stage.
(b) Wednesday 16 December: Lane B tutorial (last post was Dec 14 Lane A). Unclaimed subjects:
per-dataset decoder calibration, language-id threshold sweeps (check `annotation-budget-language-classifier`),
EMA checkpoint averaging, prefix-cache hit-rate accounting, a grounded-answer audit harness that scores
answerable-with-source / wrong-scope / escalation rates against a labelled set (the GenAI for Good post
names these as the measures to report; a runnable version would be the fitting follow-up). (c) The two
November backfills are still owed (20/21 Nov).

---

## Publishing note — Tuesday 15 December 2026 (`tuesday-ai-update` cron)

**Published:** `_posts/2026-12-15-tuesday-ai-update.md` → https://ml.co.ke/posts/tuesday-ai-update/
(shared permalink, newest file wins). Cover reused: `/assets/img/cover-global-ai-roundup-july-2026.webp`.
Commit `4629a65`; build `49525670697` completed **success** at 1m39s (the ATLAS backup run on
`49525326519` was cancelled, superseded by this commit). Live permalink 200, title tag correct, body
text present ("Voxtral Mini 4B"), verified after the build.

**Length:** 1,697 naive body words / 1,397 checker words, 0 prose em dashes, 0 title-case headings,
0 emoji (`check-prose-style.py` PASS). Siblings for calibration: Dec 8 = 1,565 naive / 1,431 checker;
Dec 1 = 1,374 / 1,277. Naive is higher only because the reference list has 19 entries (7 last week);
checker words land 2% under the newest sibling.

**Coverage:** GPT-6.3 Astra persistent mode + pricing (Spotlight), DeepSeek-V4.1-Flash-1214 on Nvidia +
Huawei Ascend 950DT, DeepSeek $250bn IPO and Huawei's 1M Ascend shipments (China), Macron's Mistral
funding plea and the €15M vulnerability-remediation Grand Challenge (Europe), Meta Muse across six
Gulf states (MENA), EAC AI strategy, Morocco's planned law, Mistral/Morocco Darija model and the
African Youth Survey (Africa), Brazil's INIA in Recife (Latin America), Nvidia's 14.04% of LTN
Compute (South Asia), Astra ratings, Anthropic's cryptography policy ban, 17 states' unemployment
portals and NYT v SpaceXSI + Time person of the year (Western). Russia skipped: nothing fresh and
non-criminal surfaced this week.

**Verification notes.** Front matter check: 203 files / 0 errors (2 pre-existing warnings elsewhere).
All 19 URLs are inline-linked and status-checked: 200 for 12; 403 for thenewstack/Guardian (fetched
successfully earlier via `extract-web-text.py`), 401 for the two Reuters links (standard hostile
bot response, citations kept), 000 for time.com/kenyanews.go.ke/arabnews.com (TLS/timeouts); Time's
POTY confirmed via time.com slug + Reuters/BBC search results, Arab News content confirmed by Khaleej
Times and cryptobriefing mirrors, KNA extracted successfully before commit. No `post_url`, no
`cover:`, no `.png` path.

**Anchors now consumed** (do not re-quote as new): Astra's 24-hour persistent mode, 67.3%
Terminal-Bench 4.1, $4.40 vs Fable 5.2's $49.98 per task, $8/$40 and 1.05M context, the Critical
cyber / High bio-chem-self-improvement ratings, 17 states / 7 portals offline, Anthropic's 8 Dec
cryptography prohibition, DeepSeek 61.1% / 39.2% / 83.3 OSWorld / Kimi 68.2% / Opus 5.5 66.4%,
Huawei's 1M Ascend units and Eric Xu's supply remark, Macron's "our best hope", the €15M ECCC
challenge, Meta Muse's six Gulf markets, EAC 2026-2031 strategies + €28M EU programme, Morocco's
three-tier law, Voxtral's 480ms / 8.82% CER / Apache 2.0, the 4,901-person survey (35%, Rwanda 57%,
Kenya 39%, Nigeria 28%, Chad 13%), Brazil's R$120.65M INIA, and Nvidia's $24M LTN stake.

**Next-session actions.** (a) Wednesday 16 December is Lane B (tutorial) — grep `_posts/` for the
subject before writing; `.scheduled/` is empty. (b) Two November backfills (20/21 Nov) are still owed.
(c) Tuesday 22 December belongs to this cron, do not stage.

---

## Publishing note — Wednesday 16 December 2026 (Lane B tutorial)

**Published:** `_posts/2026-12-16-twenty-questions-someone-else.md` →
https://ml.co.ke/posts/twenty-questions-someone-else/
Cover: `assets/blog/cover-twenty-questions-someone-else.svg` → `/assets/img/cover-twenty-questions-someone-else.webp`
(3x3 disposition matrix + risk-coverage curve; 33.6 KB WebP, `file` verified 1200x630 VP8).
Commit `10a60a9`, build `49783355751` completed **success** at 1m51s. Live permalink 200, title tag
correct, body text present, homepage lists the slug, cover WebP 200.

**Lane and subject.** Lane B (tutorial) — the follow-up the Dec 14 note named. A labelled-set audit
harness for a grounded answer assistant with three outcomes (answer with a source / escalate / abstain):
the three-way confusion matrix, per-stratum rates, the AbstainQA binary scorecard for comparison, a
confidence-calibration table, and a Wilson-bounded risk-coverage sweep with the sample size a budget
needs. Differentiation: Dec 14 read the contract, this one measures it; Apr 11 (checkpoint) covers the
estimator optimism the Wilson bound corrects; Nov 7 (cascade routing) is escalation to a bigger model,
not to a person.

**Number bank (all reproducible from the three blocks; md5 of each block's stdout stable across runs,
python→text pairing verified byte-for-byte, 3/3).** 220 items = 120 in_scope / 60 out_of_scope /
40 no_source. Confusion: answer row 108/0/12, escalate row 20/34/6, abstain row 12/6/22. wrong-scope
rate 0.333; escalation recall 0.567. Binary cells A=96 B=12 C=44 D=68; R-Acc 0.686, A-Acc 0.745,
ER 0.236, A-F1 0.708. Calibration bands: 0.50-0.60 n=6 acc 0.000 gap +0.576; 0.60-0.70 n=12 gap
+0.647; 0.70-0.80 n=13 gap +0.753; 0.80-0.90 n=64 acc 0.828 gap +0.021; 0.90-1.00 n=45 acc 0.956 gap
-0.017; all n=140 conf 0.840 acc 0.686 gap +0.154. Sweep: 0.70 kept 122 cov 0.555 risk 0.213 ub 0.280;
0.80 109/0.495/0.119/0.180; 0.90 45/0.205/0.044/0.126; 0.92 31/0.141/0.000/0.080; 0.95 17/0.077/0.000/
0.137. Budgets: 5% None, 10% (0.92, 31, 0.141), 15% (0.94, 20, 0.091). Clean rows needed: 59 / 29 / 19.
Wrong-scope confidences 0.725-0.917, 2 above 0.90.

**The fixture is synthetic and the post says so twice** — the numbers come from a SPEC table of label
decisions, not a deployed system. Do not re-quote them later as measurements of a real assistant.

**Length:** 4,104 naive body words / 2,663 code-excluded / 2,358 checker words, 6 fences (3 python +
3 text), 0 prose em dashes, 0 title-case headings, 0 emoji. Siblings for calibration: Dec 13 =
3,906 naive / 2,695 code-excluded / 2,535 checker; Dec 11 = 4,117 / 2,968 / 2,690; Dec 14 = 3,819 /
3,326 / 3,082. In band on code-excluded and naive.

**Verification.** `check-frontmatter.py` (uv + pyyaml): 204 files, 0 errors, 2 pre-existing warnings.
No `post_url`, no `cover:`, no `.png` path. Five `/posts/` links resolve. `verify-post-code.py`: all
3 blocks ran. All quoted figures asserted against their own block's stdout (one token, 0.092, was
never quoted). No bundle on the host — local Jekyll build skipped per skill; Actions was the check.

**Sources (8).** AbstainQA (arXiv:2402.00367), Wen et al. survey (arXiv:2407.18418), SQuAD 2.0
(arXiv:1806.03822), ALCE (arXiv:2305.14627), RAGAS (arXiv:2309.15217), Geifman & El-Yaniv
(arXiv:1705.08500), Wilson 1927 (DOI 10.1080/01621459.1927.10502953, redirects to T&F), IEEE Spectrum
7 Dec 2026. Abstracts fetched at body level via `extract-web-text.py`; the A/B/C/D cell definitions
were read from the AbstainQA HTML of the metric formulas.

**Gap inventory.** `.scheduled/` still empty. Still NO post for Friday 20 or Saturday 21 November.

**Next-session actions.** (a) Thursday 17 December: Lane A (positive story) — the lanes have
alternated for the last four days (Dec 13 tutorial, Dec 14 story, today tutorial), so tomorrow is the
story lane; grep `_posts/`
for the subject first and prefer non-Western coverage with 2+ body-level sources within 21 days.
(b) The two November backfills (20/21 Nov) are still owed. (c) Tuesday 22 December belongs to
`tuesday-ai-update`; do not stage. (d) Unclaimed Lane B subjects if a future slot needs one: EMA
checkpoint averaging, per-dataset decoder calibration, prefix-cache hit-rate accounting.

---

## Publishing note — Thursday 17 December 2026 (Lane A story)

**Published:** `_posts/2026-12-17-mest-first-ai-cohort-three-layers.md` →
https://ml.co.ke/posts/mest-first-ai-cohort-three-layers/
Cover: `assets/blog/cover-mest-first-ai-cohort-three-layers.svg` →
`/assets/img/cover-mest-first-ai-cohort-three-layers.webp` (three stacked slabs for channel / pipe /
dataset, plus the 29 → 7 → 3 funnel; 37.2 KB WebP, `file` verified 1200x630 VP8, no unescaped `&`).
Commit `234e4d4`, build run `50040614339` completed **success** at 1m54s. Live permalink 200 (second
attempt after one 404 during propagation), `<title>` reads "The Channel, the Pipe and the Dataset:
Reading MEST's First AI Cohort | ML Kenya Blogs", body text present, homepage listing confirmed by
the 200, cover WebP returns 200.

**Lane and subject.** Lane A (positive story, Africa) — MEST Africa closed the first cohort of its AI
Startup Program on 14 December 2026 and invested US$100,000 pre-seed equity each in Omaya Care,
Rodium AI and Afriklang. Angle: three different layers of the AI stack and none of them the model
layer. Differentiation from siblings: Dec 14 read a reviewed-corpus challenge (GenAI for Good),
Oct 17 read a ministry speech release (Darija), Nov 22 read Orange's open Wolof weights; this one
reads a programme's layer selection and tests each company's published claims.

**Number bank (all from body-level pages, fetched 17 Dec 2026).** Cohort: 29 founders (West and East
Africa) → 7 ventures incubated → 3 funded; US$100,000 each = US$300,000 pre-seed equity; 7 months
training (Jan–Jul) + 4 months incubation (Sep–Dec); MEST programme page says "up to $100,000";
Class of 2026 seven: Skan Africa, Omaya Care, Rodium AI, Afriklang, DIGBA Technologies, Urbans
Africa, CyberPlug. Rodium: 200+ models, OpenAI-compatible `api.rodiumai.io/v1`, mobile money (Orange,
MTN, Wave, Airtel), 5.5% platform fee included in listed prices, RODI 1:1 XOF, min top-up ~500 /
~20,000 RODI, credits never expire. Afriklang catalogue: 7 shipping (Luganda, Ewe, Fulfulde, Hausa,
Wolof, Twi, Yoruba), 17 pilot, 12 mission = 36 named; spec: WAV 16 kHz + JSON, ≥95% IAA, licence+SLA,
4–8 week custom lead time; morebranches reports 1,000+ speakers/annotators across 120 languages.
Benchmark (vendor, June 2026): 1,000 Wolof comments, 8 LLMs zero-shot temp 0; 90.0 F1 macro
human-validated vs 45.0 Phi-4 best, 19.4 Claude Opus 4.8 worst; polarity inversions 22.8–43.7%;
emotion 85.0 IAA vs 3.6–12.9, five of six score 0 F1 on ≥3 of 7 emotions; $30 per 1,000 comments.
Context: Launch Base Africa 14 Dec — seed deals ~81% below 2021 peak; Africa AiPreneur Prize
(applications 15 Dec–22 Jan 2027, Kigali 22 Mar 2027, $200k cash + $100k compute).

**Own measurement (code block).** OpenRouter `/api/v1/models` read 17 Dec 2026, counts frozen into
the block: 472 models, 65 provider prefixes, 185 open-weight (39.2%), 133 added in 90 days (28.2%),
44 in 30 days (9.3%), 24 carry `expiration_date` (5.1%, all future; earliest 28 Dec 2026), 446
positively priced / 17 zero / 9 unpriced, median prompt $0.50 per 1M (p25 $0.14), cheapest $0.02
(qwen/qwen4-35b-a3b), dearest $30.00 (openai/gpt-5.5-pro, $180 completion), median context 1,000,000,
241 (51.1%) at ≥1M. Derived: 1.48 new entries/day, 319 days to replace. 5.5% fee: $0.001 / $0.028 /
$1.650 per 1M tokens at those three prices. Block stdout md5 `9019b06dd2ba4cc350f8dfb29a6a7c1f`
identical across repeat runs; python→text fence pairing verified byte-for-byte (1/1 block); all
listed figures asserted against stdout.

**Length.** 3,711 naive body words / 3,436 code-excluded / 3,090 checker words, 4 fences (1 python +
1 text, wrapped), 0 prose em dashes, 0 title-case headings, 0 emoji. Siblings: Dec 16 4,094 / 2,653;
Dec 14 3,819 / 3,326; Dec 12 3,554 / 2,893. Naive in band; code-excluded ~3% over the top.

**Verification.** `check-frontmatter.py` (uv + pyyaml): 205 files, 0 errors, 2 pre-existing warnings.
No `post_url`, no `cover:`, no `.png` path; six `/posts/` links resolve. `verify-post-code.py`: block
ran. `check-prose-style.py`: PASS. No bundle on the host — Actions was the check.

**Sources (11 URLs delivered).** meltwater.org MEST AI Startup Program; techlabari (14 Dec);
techmoran (15 Dec); 3news roundup (17 Dec); morebranches (16 Dec); techbooky (15 Dec);
omayacare.com; rodiumai.io + /pricing; afriklang.com + /about + /benchmark; OpenRouter models API;
launchbaseafrica.com anti-herd (14 Dec); cassavatechnologies.com Africa AiPreneur. Body-level only;
the 120-language figure is attributed to morebranches, not stated as fact.

**Gap inventory.** `.scheduled/` still empty. Still NO post for Friday 20 or Saturday 21 November
(owed backfills).

**Next-session actions.** (a) Friday 18 December: Lane B tutorial — the lanes have alternated
(Dec 16 tutorial, today story), so tomorrow is the tutorial lane; unclaimed subjects: EMA checkpoint
averaging, per-dataset decoder calibration, prefix-cache hit-rate accounting. (b) The two November
backfills (20/21 Nov) are still owed. (c) Tuesday 22 December belongs to `tuesday-ai-update`; do not
stage. (d) Watch for a published number from any of the three funded ventures (escalation completion
from Omaya; a named customer or corpus size from Afriklang; monthly billings in RODI from Rodium).

## Publishing note — 2026-12-19 (Saturday, Lane A positive story)

**Published:** `_posts/2026-12-19-ai-math-breakthrough-year-fifty-nine-rows.md` →
https://ml.co.ke/posts/ai-math-breakthrough-year-fifty-nine-rows/
Cover: `assets/blog/cover-ai-math-breakthrough-year-fifty-nine-rows.svg` →
`/assets/img/cover-ai-math-breakthrough-year-fifty-nine-rows.webp` (six-bar ledger 4/11/7/5/12/20
beside a check panel listing 175,187 modules, five theorems on three axioms, 17.4M → 76,000 lines;
33.4 KB WebP, `file` verified 1200x630 VP8, amp-escape check clean). Commit `1d17324`, build run
`50480541592` completed **success** in 1m55s. Live permalink 200 on first attempt, `<title>` reads
"Fifty-Nine Rows and Three Axioms: Reading AI's Breakthrough Year in Mathematics | ML Kenya Blogs",
H1 matches, body markers (175,187 / 61.0% / entries per month) present, cover WebP returns 200.

**Lane and subject.** Lane A (positive story, global) — *Science* named "the AI revolution in math"
its 2026 Breakthrough of the Year on 17 December 2026 (Tom Howarth, Science 394(6830):1290-1291, DOI
10.1126/science.aep0959); two of nine runner-ups are Chinese advances (BESIII glueball evidence;
nuclear clocks, Europe/China). Angle: read the ledger the claims are logged in — the Wikipedia
"List of mathematical discoveries made with artificial intelligence" table — count its 59 rows
(16 Jul-18 Dec 2026) by month, pace, lab and type of verification, then read the four-gate Lean
verification chain for the Riemann proof. Differentiation: Dec 9 read one OpenAI manuscript in full
(matrix multiplication 9/4); Dec 17 read an African accelerator cohort; this reads the year's
summary claim as a ledger with a runnable audit. Lanes alternated (18 Dec tutorial → today story).

**Number bank (body-level pages fetched 18-19 Dec 2026).** Science quotes: "September marked the
start of a blizzard of landmark proofs". Claim list: Riemann hypothesis 20 Nov (167 years, Alpöge,
Anthropic, four-page personal-site post, RH + GRH for Dirichlet L-functions); Navier-Stokes
Millennium claim (OpenAI, 8 Sep); ETH refutations by OpenAI and Anthropic (27-year-old); 722
manuscripts in one evening, 3 withdrawn within a day. Wikipedia table: 59 rows, first 16 Jul, last
18 Dec, span 155 days; monthly 4/11/7/5/12/20; rate 15 in 47 days (2.2/wk), 44 in 109 days (2.8/wk),
31 in 30 days (7.2/wk), 20 in 18 days (7.8/wk); busiest day 12 Dec with 10; 4 days with >=3; labs
OpenAI 26 (44.1%) / Anthropic 16 (27.1%) / unnamed 13 (22.0%) / Google 6 (10.2%), 2 two-lab rows;
unnamed = 10 "Unreleased internal model" + 2 "Internal models" + 1 "Unknown"; review cells: Lean 36
(61.0%), human reviewer 24 (40.7%), neither 17 (28.8%), lean-only 18, reviewer-only 6. "Before
mid-2026" = 14 bullets back to Feb 2021. Lean FRO + Mathlib joint statement 21 Nov: "We have full
confidence...", "We hereby certify that both the statement and the proof of the Riemann Hypothesis
are correct."; four gates (Mathlib `RiemannHypothesis` statement; compiles; comparator + con-leche
--compare; kernel + con-leche/con-ron/independent checkers, inert export). Rubinstein page: 175,187
modules compile; five theorems on three standard axioms; nanoda checked 1,484,729 declarations;
25 Nov Luke Sernau rewrite 76,000 lines compact / 300,000 readable; 26 Nov: 794 modules, six
kernels, "Your solution is okay!" after five hours; expository 265-page guide + 61-page outline
(v1.5.15, 27 Nov, revised 11 Dec, 15 steps, written with Claude, Codex, Gemini). Buzzard quote and
Sutherland quote via Scientific American (21 Nov). Retraction Watch (8 Oct): 722 preprints / 372
topics on 6 Oct; 3 withdrawn 7 Oct for a sign error; 14 revised; spokesperson ~50% released
unconfirmed; Townsend (Cornell) quote. OpenAI README (fetched 19 Dec): 752 manuscripts / 380
families, "~42% top-line results formalized", "raw research data, rather than polished academic
papers"; CONTENTS counts by commit verified via gh api: 722 (Oct 6) → 721 (Oct 26) → 722 (Nov 24) →
730 (Nov 25) → 736 (Dec 5) → 748 (Dec 12) → 752 (Dec 15). Fields 35 distinct (first-listed), number
theory 8 / complexity theory 6 / analytic number theory 4 (this count stayed OUT of the post; prose
names fields without numbers). Declaration 11 Sep "A Severe Misalignment of AI in Mathematics"
(mathandai.org; signatory counts conflict across sources 25/26/28 — post names no count).

**Own measurement (code block).** 59 tuples (date, LLM column, review flags) parsed from the
MediaWiki API wikitext of the "After mid-2026" section on 19 Dec 2026, frozen into the block;
stdlib only. Stdout md5 `83e4410e36cf4ac5a51bdac218c90c46`, 30 lines, identical across repeat runs;
python→untagged fence pairing byte-for-byte (1/1 block); every figure quoted in prose/tables
asserted against that stdout.

**Length.** 3,701 naive body words / 2,852 code-excluded / 2,469 checker words; 4 fences (1 python
+ 1 untagged, python wrapped in raw/endraw). Siblings: Dec 17 3,711 / 3,436 / 3,090; Dec 14 3,819 /
3,326 / 3,082; Dec 12 3,554 / 2,893 / 2,574; Dec 10 3,853 / 3,378 / 3,089. In band on all three
measures. `check-prose-style.py`: PASS, 0 prose em dashes, 0 title-case headings, 0 emoji (humanizer
pass run after fact-check: 6 sections rewritten, incl. mechanical "first/second/third" enumeration).

**Verification.** `check-frontmatter.py` (uv + pyyaml): 207 files, 0 errors, 2 pre-existing warnings.
No `post_url`, no `cover:` key, no `.png` path; five internal `/posts/` links resolve (one naive grep
hit was the external leanprover-community URL path, not an internal link). `verify-post-code.py`:
block ran. `check-quoted-output.py`: PASS byte-for-byte. No bundle on host — Actions was the check.

**Sources (15 URLs delivered).** science.org breakthrough-2026; Xinhua ×2 (18 Dec); India Today
(18 Dec); DongA Science (18 Dec); Wikipedia: list of mathematical discoveries, Alpöge's proof of the
Riemann hypothesis, OpenAI bulk release of mathematical papers; leanprover-community blog post;
math.uwaterloo.ca Rubinstein status page; Scientific American (21 Nov); Retraction Watch (8 Oct);
anthropic.com formalizing Fermat's Last Theorem; github.com/openai/math README; terrytao.wordpress.com
declaration. Science.org, Tao's blog, PubMed and xenaproject all returned 403/JS-gate to curl; quotes
taken from the joint statement, SciAm and Xinhua, with the 403 sources cited by URL only.

**Gap inventory.** `.scheduled/` empty. Still NO post for Friday 20 or Saturday 21 November (owed
backfills). No publishing note exists for 18 December (`decay-already-did-the-averaging`, Lane B
tutorial) — the file is in `_posts/` and the Dec 17 note points at it.

**Next-session actions.** (a) Sunday 20 December: Lane B tutorial (lanes alternate; today story) —
unclaimed subjects: per-dataset decoder calibration, prefix-cache hit-rate accounting, or a
statement-alignment/Comparator demo reusing today's gates without repeating them. (b) Write the
missing 18 Dec note or fold its figures into the 20 Dec note. (c) The two November backfills
(20/21 Nov) are still owed. (d) Tuesday 22 December belongs to `tuesday-ai-update`; do not stage.
(e) Watch for a published account of the Riemann proof in a journal or a full human exposition
(Rubinstein's guides were still preprints as of 19 Dec), and for the OpenAI repo's formalized share
(42%) moving.

## Publishing note — 2026-12-21 (Monday, Lane B tutorial)

**Post.** `_posts/2026-12-21-empty-seats-spilled-tokens.md` — "Empty Seats and Spilled
Tokens: auditing a mixture-of-experts router". Cover: `assets/blog/cover-empty-seats-spilled-tokens.svg` →
`assets/img/cover-empty-seats-spilled-tokens.webp` (1200x630, 35 KB). Lane B (lanes alternate: 19 Dec
was Lane A, 18 Dec Lane B). Slug unique. Commit `9ff987d`, build and deploy `completed success`
(run 50788480945), permalink live at https://ml.co.ke/posts/empty-seats-spilled-tokens/ with the
cover webp present and the card on the homepage.

**Technique.** The router's capacity budget: padding versus spill. Three self-contained blocks,
stdlib (1, 3) and numpy (2), fixed seeds. Block 1: capacity arithmetic (cf 1.0/1.25/1.5/2.0 → 0.0 /
20.0 / 33.3 / 50.0% padding at a 256 fair share) and drop rate by router popularity spread (spread 0:
1.7% at cf 1.0, 0.0% at 1.25; spread 0.5 / top expert 7.4x fair: 35.6 / 28.1 / 22.9 / 16.8%; spread
1.0 / 13.7x: 58.6 / 53.5 / 49.0 / 42.8%). Block 2: loss-free sign-bias update on 16,384 tokens, 64
experts, k=4, spread 0.6 — u=0.0 tail MaxVio 5.782 / 40.6% drop; u=0.001 5.264 / 32.1%; u=0.005
3.135 / 9.5%; u=0.02 band at step 66, tail 0.112 / 1.8%; u=0.05 band at 26, tail 0.163 / 3.1%;
u=0.2 never in band, 0.449 / 9.6%; no-skew floor 0.080 / 1.3%; gap 1.34 → predicted 67/27/1340 steps;
14.3T tokens at 15,360x4K = 227,292 steps, bias budget 227, final 500B = 7,947 steps. Block 3:
1.8% per layer → 19.2 / 34.7 / 65.5 / 89.7% at 12/24/60/128 layers; budgets 0.18% (60 layers, 90%),
0.08% (128, 90%), 0.02% (60, 99%); 1% hypothetical 45.3% at 60 layers. Sources all PDF-read at body
level: Switch Transformers 2101.03961 (eq 3, Table 1: Switch-Base cf 2.0/1.25/1.0 = -1.554/-1.553/
-1.561, 72.8/65.0/62.8h, 860/910/1000 ex/s; "typically < 1%" dropped; MoE-Base 840→790), Mixtral
2401.04088 (8 experts, K=2, 47B/13B, variable-size matmuls, EP load balancing), Loss-Free Balancing
2408.15664 (Algorithm 1, u=0.001, Table 2 1B 9.56/0.72 vs 9.50/0.04, 3B 7.97/0.52 vs 7.92/0.04,
MaxVio eq 4, historical-bias causality note), DeepSeek-V3 2412.19437 (671B/37B, 1 shared + 256
routed, 8 activated, sigmoid affinity, gamma 0.001 then 0.0, alpha 0.0001, node limit 4 of 8 nodes,
"does not drop any tokens", batch 15,360 x 4K).

**Verification.** `check-prose-style.py` PASS (3,229 checker words, 0 prose em dashes, 0 title-case
headings, 0 emoji; humanizer pass ran after fact-check: 6 prose edits, incl. a wrong "bottom three
lines" pointer once the 1% hypothetical lines were added and a misleading active-parameter takeaway).
`check-frontmatter.py` (uv + pyyaml): 208 files, 0 errors. No `post_url`, no `cover:`, no `.png`
path, five `/posts/` links resolve, no Liquid `{{`. `verify-post-code.py` under
`uv run --with=numpy`: all 3 blocks ran. `check-quoted-output.py`: 3 runnable / 3 quoted blocks,
byte-for-byte match, PASS (block stdout md5 b1 9b36f89e892757a5750154aa13591496, b2
9f55470e87e1b74bbd3b8749082ec52a, both identical on repeat runs before the two derived lines were
added).

**Length.** 4,121 naive body words / 3,354 code-excluded / 3,229 checker words; 6 fences (3 python,
3 untagged quoted output; each python wrapped in raw/endraw on its own line). Siblings: Dec 19
3,700/2,851, Dec 18 4,691/2,810, Dec 17 3,711/3,436, Dec 16 4,094/2,653, Dec 14 3,819/3,326. In band
on both measures.

**Gap inventory.** `.scheduled/` is empty. Sunday 20 December has NO post and no publishing note
(owed backfill; the 19 Dec note planned a Lane B tutorial for it, which this run effectively
delivered a day late under today's date, so 20 Dec remains a genuine gap). Friday 20 and Saturday 21
November are still owed.

**Next-session actions.** (a) Tuesday 22 December belongs to `tuesday-ai-update`; do not stage.
(b) Backfill Sunday 20 December (Lane B, unclaimed subjects: per-dataset decoder calibration, RoPE
theta/context scaling, gradient-accumulation token weighting) or record it as a deliberate skip.
(c) The two November backfills (20/21 Nov) are still owed. (d) Wednesday 23 December: Lane A positive
story, 2+ body sources, non-Western preferred; candidates seen 21 Dec while searching (unverified):
Google MedGemma 2 open release 3 Dec 2026, Ant Group health-model weights open 23 Nov 2026, Disrupt
Africa's "12 African startups that stood out in 2026" (21 Dec), 10 African AI health startups seeking
$2.8M. (e) MoE follow-ups if the topic returns: expert-parallel node imbalance metrics, or a
capacity-factor audit against a real published config; the harness currently models a static
relationship, not a learned router.

## Publishing note — 2026-12-23 (Wednesday, Lane A positive story)

**Post.** `_posts/2026-12-23-medgemma-2-four-gigabytes-of-medicine.md` — "Four Gigabytes of
Medicine: MedGemma 2 on a Phone and the African Benchmark Column". Cover:
`assets/blog/cover-medgemma-2-four-gigabytes-of-medicine.svg` → `assets/img/cover-medgemma-2-four-gigabytes-of-medicine.webp`
(1200x630, 26 KB). Lane A (19 Dec Lane A, 21 Dec Lane B, so Lane A). Slug unique. Commit `515e2c3`;
both post blobs on origin (`git ls-tree origin/main`). The Tuesday cron's
`_posts/2026-12-22-tuesday-ai-update.md` was sitting uncommitted in the working tree (not on origin),
so it was committed and pushed first in its own commit `6543b57` — yesterday's roundup would otherwise
have been lost, and prose-style passed on it (1,840 naive body words, which is over the Tuesday lane's
1,100-1,350 band; not this run's post, left as written).

**Story.** Google Research put MedGemma 2 into GA on 3 Dec 2026 (weights public on Hugging Face 1 Dec,
10:30:53 UTC 26B / 10:29:45 UTC E4B; model card release history dates both 3 Dec). Built on Gemma 4:
26B MoE (25.2B on the card, 25,805,936,206 in safetensors, 3.8B active) plus dense E4B (~8B / 4.5B
effective). New: native tool calling (FHIR, SQL, Python), grounding with citations, audio dictation in
the 4B only. Differentiated from the Oct 28 TB-screening post (distribution economics, MedGemma 1.5 in
Indonesia) by taking the successor release and three audits: file-size math, the quoted relative gains,
and the AfriMed-QA column. Covers: 4.69 GB LiteRT-LM `.litertlm` matches llama.cpp Q2_K_XL 3,717.1 MB
+ mmproj 990.4 MB = 4.71 GB within 0.3%; 2.0000 bytes/param for both repos; card inference memory
1.124x/1.126x the weight file; 8 of 8 quoted relative gains reproduce; the imaging table shows the
previous 4B beating the new 4B on 4 of 6 rows (MIMIC-CXR 89.5 vs 86.3, PathMCQA 70.0 vs 63.3,
US-DermMCQA 73.5 vs 68.5, MS-CXR-T 65.7 vs 65.1); AfriMed-QA 68.3 at 4B vs 66.9 Gemma 4 E4B against
the 2024 benchmark paper's 40-60% sub-10B band; both Google repos `gated: auto` under HAI-DEF Terms,
not Apache 2.0.

**Sources (all body-level).** Google Research blog 3 Dec; blog.google 3 Dec; Google Developers Blog
"Bringing Health AI to the Edge" 8 Dec; HAI-DEF model card (revised 17 Dec); HAI-DEF Terms; HF API for
google/medgemma-2-26B-A4B-it, google/medgemma-2-E4B-it, litert-community/medgemma-2-e4b-it-litert-lm,
unsloth GGUF repos, ggml-org GGUF (param counts, byte totals, tree sizes, gated flag, download
counters, all read 23 Dec); arXiv 2411.15640 (AfriMed-QA, submitted 23 Nov 2024, v4 22 Sep 2025, ACL
2025 best social impact paper; 0.17 Gemma-2B to 0.79 GPT-4o; <10B clustered 40-60%; >60% of expert
MCQs from West Africa); Nature Medicine 32:3695-3704, 6 Oct 2026 (open access, 51k accesses);
MarkTechPost 4 Dec (second source for HAI-DEF terms vs Apache 2.0, 25.2B/3.8B, 30 layers, 128 experts).
Trap avoided: MarkTechPost reports EHRQA-FHIR 38.0 for MedGemma 1.5 4B where the model card says 58.0
— primary wins. Documentation inconsistency left standing in the post: card 25.2B vs 25.8B safetensors.

**Verification.** `check-prose-style.py` PASS (3,182 checker words, 0 prose em dashes, 0 title-case
headings, 0 emoji; humanizer pass ran after fact-check — removed the "worth X" tic, cut ~270 words,
deleted a fragmented heading lead-in and the ambiguous "two rows out of roughly forty" claim, replaced
a rounded 0.7 GB with figures that appear in stdout). `check-frontmatter.py` (uv + pyyaml): 210 files,
0 errors. No `post_url`, no `cover:`, no `.png` path, four `/posts/` links resolve, no Liquid `{{`.
`verify-post-code.py`: all 2 python blocks ran. `check-quoted-output.py`: 2 runnable / 2 quoted blocks,
byte-for-byte match, PASS (block stdout md5 b1 a7090f2aa1dc8d5b7a9756bc21f8ed68, b2
3f83b2558c7a9c2d5d8f6ae3c6170a9d, identical on repeat runs). 47 prose figures asserted against their
own block's stdout, 0 missing. SVG amp-escape check clean. ffmpeg → WebP verified 1200x630 RIFF VP8.

**Length.** 4,282 naive body words / 3,514 code-excluded / 3,182 checker words; 4 fences (2 python,
2 untagged quoted output; each python wrapped in raw/endraw on its own line). Siblings: Dec 19
3,700/2,851, Dec 21 4,121/3,354, Dec 17 3,711/3,436, Dec 18 4,691/2,810, Dec 16 4,094/2,653.

**Gap inventory.** `.scheduled/` is empty. Still owed backfills: Sunday 20 December (no post, no note),
Friday 20 and Saturday 21 November. DECISIVE NOTE for future sessions: the Tuesday cron wrote its
2026-12-22 file but never committed it; check `git status` for untracked `_posts/` files after each
run, since an uncommitted file is invisible to the site and to the next session's `git log`.

**Next-session actions.** (a) Thursday 24 December: Lane B tutorial (Lane A used today, Lane B was 21
Dec; alternate to Lane B) — unclaimed subjects: per-dataset decoder calibration, RoPE theta/context
scaling, gradient-accumulation token weighting, GGUF quant-size-versus-KLD measurement. (b) Backfill
Sunday 20 December and the two November days, or record them as deliberate skips. (c) If the health-AI
thread returns: MedGemma 2 26B MoE quants on one 24 GB GPU, MedASR vs 4B dictation on Kenyan-accented
audio if a dataset exists, and the HAI-DEF terms text as a procurement checklist.

---

## Publishing note — Thursday 24 December 2026

**Post.** `2026-12-24-average-of-averages-gradient-accumulation.md` — "The Average of Averages Is Not
the Mean: what gradient accumulation did to a token loss". Lane B (tutorial), slug
`average-of-averages-gradient-accumulation`, cover `assets/blog/cover-average-of-averages-gradient-accumulation.svg`
→ `assets/img/cover-average-of-averages-gradient-accumulation.webp` (37.6 KB, RIFF VP8 1200x630).

**Subject.** Gradient accumulation of a token-level loss: the mean of per-batch means is not the sum
of losses over the sum of tokens. Unclaimed subject (grep for "gradient accumulation" in `_posts/`
returned nothing before this post). Differentiated from the Nov 30 padding/packing post (batch shape
and padding cost, inference-side) and the Dec 18 weight-averaging post (EMA/SWA/model soups).

**Sources (all body-level).** HF blog *Fixing Gradient Accumulation*, 16 Oct 2024 (the correct-loss
rule, the ForCausalLMLoss patch, bnjmn_marie credit); Unsloth blog *Bug Fixes in LLM Training*
(the G-times-too-large derivation, denominator as culprit, LoRA L2 sweep 0.0068 floor, 0.0196 →
0.0286); HF docs *Gradient accumulation* (num_items_in_batch, shifted-label counting, loss_is_scaled_for_ga,
the "doesn't improve throughput" line); transformers PR #34191 (version threshold 4.46.0, make
test-convergence in the PR checklist); Mueller, gradient_accumulation_part2 (prefetch the window,
remainder window, the [[0],[0,1],[0,1,2],[0,1,2,3]] example); HF Trainer docs `train_sampling_strategy`
(group_by_length vs batch_rebalance wording, quoted verbatim); PyPI transformers 4.46.0 upload
2024-10-24.

**Verification.** 5 python blocks (numpy, run under `uv run --with=numpy`), 5 quoted ```text blocks,
byte-for-byte match on all 5 (stdout md5 323b6245, cf2e8285, e2b55594, 6b58b2ef, 51a2e16e; identical
on repeat runs). 27 prose figures asserted against their own block's stdout, 0 missing.
`check-prose-style.py` PASS (2,691 checker words, 0 prose em dashes, 0 titlecase headings, 0 emoji;
"only" ×6 flagged for review only). `check-frontmatter.py`: 211 files, 0 errors. No `post_url`, no
`cover:`, no `.png` path, five `/posts/` links resolve. SVG amp check clean.

**Length.** 3,837 naive body words / 2,869 code-excluded; 5 code blocks (the Dec 23 sibling carried
2, Dec 21 and Dec 18 carried 3). Siblings: Dec 23 4,283/3,515, Dec 21 4,121/3,354, Dec 18 4,691/2,810,
Dec 16 4,094/2,653. Code-excluded landed inside the sibling band; the full count sits ~6% under the
lowest sibling because five fences inflate it.

**Gap inventory.** `.scheduled/` still empty. Still owed: Sunday 20 December, Friday 20 and Saturday
21 November. Tuesday cron files must be checked with `git status` after each run (see the 23 Dec note).

**Next-session actions.** (a) Friday 25 December: Lane A positive story (Lane B used today). Lane A
subjects not yet covered recently: a December open-weights release outside the US/China core, an
African health or agriculture deployment with body-level numbers, a public-sector evaluation result.
(b) Backfill Sunday 20 December and the two November days, or record them as deliberate skips.
(c) Unclaimed Lane B subjects still open: per-dataset decoder calibration, RoPE theta/context scaling,
GGUF quant-size-versus-KLD measurement.

---

## Publishing note — Saturday 26 December 2026

**Post.** `2026-12-26-eight-countries-no-list.md` — "Eight Countries and No List: Reading the $5M AI
Agriculture Consortium". Lane A (positive AI story). Slug `eight-countries-no-list`, cover
`assets/blog/cover-eight-countries-no-list.svg` → `assets/img/cover-eight-countries-no-list.webp`
(33.1 KB, RIFF VP8 1200x630).

**Story.** On 9 December 2026 UTA's Smart Agriculture Research Center was named lead of a ~$5M
Artificial Intelligence for Agriculture Consortium inside the State Department-funded SITAS-IL lab
(K-State-led, up to $40M over five years), working in eight countries across the Indo-Pacific,
Central America and the Lobito Corridor. Positive, in-window (17 days), non-Western beneficiaries,
and a fresh theme: no agriculture-AI post since 1 November and no SITAS/Lobito coverage in `_posts/`.

**Angle (new work, not a rewrite).** Two countable claims. (a) The only one of the six tools with a
peer-reviewed result is the Texas corn aflatoxin index (Frontiers in Microbiology 2025): the paper's
own validation-year counts (5 of 7 caught, 12 of 47 wrongly flagged, 13% incidence) reproduce as 29%
precision, with 26.8% incidence needed reach 50% PPV. (b) The "any culture and any language" promise
counted against the languages the corridor names in law (DRC 4 national + Zambia 7 regional official
= 11) and against WAXAL's 19 ASR / 15 TTS languages: 2 present (Lingala ASR, Swahili TTS only), 9
Zambian languages absent.

**Sources (all body-level).** UTA release 9 Dec 2026 (all figures, tool list, quotes); Winssolutions
16 Dec 2026 (secondary confirm of $5M/8 countries/4 universities); Agri-Pulse 15 Oct 2026 (USAID
closure, 16 of 17 labs closed, $72M this year, Lobito Corridor, Glassman "de-emphasis on the focus
on Africa" quote); State Dept 15 Oct 2026 (eight labs); K-State Today 15 Oct 2026 ($16.6M, two labs);
European Commission Global Gateway (Lobito = Angola, DRC, Zambia; Oct 2023 MoU); Frontiers Microbiol
2025 aflatoxin paper (73/71/74, 54-point 2013 validation, 618 training points, SMOTE 773 = 310/463,
5 of 7 + 12 of 47, GBM >90% test vs ~60% validation); arXiv 2602.02734 WAXAL (27 languages, 14,100
hours, 19 ASR, 15 TTS, 2,340 transcribed hours, WER cuts 58/56/17%); Constitute Project DRC
constitution art. 1; Britannica Zambia's seven regional languages; PxD Experiment Registry PaddyAI
A/B test (28,796 farmers, 3 arms, 11 advisories Nov 2025-Feb 2026, 4,498 follow-up, 6.3% lower
recall, longer/simpler scripts); aiadoption.org (grade C); Frontiers in AI Benin (240 agents, six
districts, PLS-SEM); Kenya Agriculture Extension Manual PDF (1:1,380 vs proposed 1:600, fetched with
curl -k after an SSL failure).

**Date trap for future scouting (worth remembering).** A UCT News page at `-2026-12-21-` titled "UCT
researchers develop AI model for 11 South African languages" (MzansiLM) is a re-dated duplicate: the
same article sits at `-2026-05-04-` and the arXiv paper (2603.20732) is from March 2026. Verify the
article's own masthead date before treating a search hit as this month's news.

**Verification.** 2 python blocks (stdlib only) with 2 untagged quoted-output blocks, byte-for-byte
match, `check-quoted-output.py` PASS (2/2); prose figures (29%, 3.5, 37, 26.8%, 7 of 54, 17 alerts,
11, 2, 19, 15, 9 missing) all traceable to the block stdout they follow or to the cited paper.
`check-prose-style.py` PASS (3,185 checker words, 0 prose em dashes, 0 titlecase headings, 0 emoji).
`check-frontmatter.py` 212 files, 0 errors. No `post_url`, no `cover:`, no `.png` path, six `/posts/`
links resolve. SVG amp check clean.

**Length.** 4,008 naive body words / 3,587 code-excluded; 2 short code fences. Siblings: Dec 23
4,283/3,515, Dec 21 4,121/3,354, Dec 17 3,711/3,436, Dec 14 3,819/3,326, Dec 24 3,837/2,869. Naive
sits inside the band; code-excluded is ~2% over the top sibling, accepted.

**Published.** Commit `009bcb2`, pushed 2026-12-26; Actions run 51924184353 completed success in
2m00s; https://ml.co.ke/posts/eight-countries-no-list/ returned 200 and carries the title and body.

**Gap inventory.** `.scheduled/` still empty. Friday 25 December (Christmas) unpublished. Still owed:
Sunday 20 December, Friday 20 and Saturday 21 November. Tuesday 22 December file is committed.

**Next-session actions.** (a) Sunday 27 December: Lane B tutorial (Lane A used today, Lane B was 24
Dec). Still-open Lane B subjects: per-dataset decoder calibration, RoPE theta/context scaling, GGUF
quant-size-versus-KLD, plus a possible "AI farm advisory lead-time" harness. (b) Backfill Sunday 20
December and the two November days, or record them as deliberate skips. (c) If the SITAS-IL thread
returns: whose districts are in the Lobito Corridor arm, and the actual language list when the hub
publishes.

---

## Publishing note — backfill for Sunday 20 December 2026 (written 26 December)

**Why a backfill.** The 26 December run found today's slot already published (`eight-countries-no-list`,
committed 11:50 EAT), `.scheduled/` empty, and Sunday 20 December still with no post. This session wrote
that gap directly to `_posts/` with a past date, per the gap-fill rule.

**Post.** `2026-12-20-rope-base-audit.md` — "What the Base Decides: auditing RoPE across the distance it
must cover". Lane B (AI/ML engineering tutorial). Slug `rope-base-audit`, cover
`assets/blog/cover-rope-base-audit.svg` → `assets/img/cover-rope-base-audit.webp` (49.1 KB, RIFF VP8
1200x630, ffmpeg). New cover metaphor: a rotation fan of five ring arrows (turns completed at token
32,768 by pairs 0/16/32/48/63) beside the plotted signed margin B over 131,072 tokens for base 10,000
and base 1,000,000. No sibling cover uses a rotation fan or a margin curve.

**Technique.** Rotary frequencies audited end to end: (1) RoPE implemented in numpy with the rotate-half
convention, relative-offset property verified to 9.01e-13 across five starting positions; wavelength
census at base 10,000 and d_head 128 (fastest 6.28 tok, slowest 54,410 tok; 18 of 64 pairs slower than
4,096, 4 slower than 32,768, none slower than 131,072); (2) Men et al. B_{m,theta} criterion scanned —
first negative at 1,707 / 7,757 / 18,438 / 27,115 for bases 10k / 100k / 500k / 1M, margin at 131,072 of
-0.373 (10k) and 0.134 (1M); 6 of the paper's 8 Table 2 rows reproduced at d_head 128 (16k and 32k rows
short at 12,223 and 27,685); (3) seeded retrieval probe (400 trials, 8 distractors, seeds 11 and 3, max
seed gap 0.04) over six frequency allocations — base 10k falls 1.00→0.17 by 8,192 tokens, PI x16 holds
0.80/0.49 at 8,192/32,768, base 500k 0.91/0.79, base 500k + llama3 band x8 1.00/0.96, base 1M 0.96/0.86;
(4) seven shipped `config.json` files audited against the bound (Llama 3.1 500k + llama3 x8, Qwen2.5 1M,
Qwen3 1M, Granite 1M->10M, OLMo-2 500k over 4,096 with 32 of 64 pairs slower than its own window,
Mistral v0.3 1M, DeepSeek-V3 10k + YaRN x40 on a 64-dim rope slice).

**Sources (body-level).** arXiv 2104.09864 (RoFormer abstract), 2405.14591 (Men et al. abstract + PDF:
Theorem 1, Eq. 9, Table 1 bases, Table 2 lower bounds, 2B base=100 ~500 tokens, 7B same effective length,
base 2e5 best perplexity and low Long-eval, "boundary not very strict", Table 4 methods), 2306.15595 (PI
abstract: 32,768 within 1000 steps, ~600x bound), 2309.00071 (YaRN abstract 10x tokens / 2.5x steps +
PDF Eq. 15 sqrt(1/t)=0.1 ln s + 1, NTK-aware provenance, Code Llama/Qwen Dynamic NTK), 2308.12950 (Code
Llama PDF p.4: LCFT 16,384 tokens, base 10,000→1,000,000, stable to 100,000), 2407.21783 (Llama 3 PDF
p.2: base raised to 500,000, cites Xiong et al. up to 32,768). Configs fetched 26 Dec 2026 from
huggingface.co `<org>/<model>/raw/main/config.json`: Qwen2.5-7B-Instruct, Qwen3-8B,
ibm-granite/granite-3.1-8b-instruct, allenai/OLMo-2-1124-7B, mistralai/Mistral-7B-v0.3,
deepseek-ai/DeepSeek-V3, NousResearch/Meta-Llama-3.1-8B-Instruct (mirror — the meta-llama and
google/gemma-2 repos refuse anonymous fetches, noted in the post; Gemma-2 excluded).

**Verification.** 4 python blocks (numpy via `uv run --with=numpy`), each paired with a `text` fence:
byte-identical on repeat runs, 4/4 MATCH under a pairing checker (`check-quoted-output.py` does not pair
`text`-tagged fences). `check-prose-style.py` PASS (2,656 checker words, 0 prose em dashes, 0 titlecase
headings, 0 emoji). `check-frontmatter.py` 213 files 0 errors (2 pre-existing warnings). No `post_url`,
no `cover:`, no `.png` path; five `/posts/` links resolve; SVG amp check clean. Slug unique.

**Length.** 4,153 naive body words / 2,843 code-excluded; 8 fences (4 python, 4 text). Siblings: Dec 24
3,837/2,869, Dec 21 4,121/3,354, Dec 18 4,691/2,810, Dec 13 3,906/2,695. Inside the band on both counts.

**Gap inventory.** `.scheduled/` still empty. Friday 25 December (Christmas) still has no post. Still
owed: Friday 20 and Saturday 21 November, plus 25 December.

**Next-session actions.** (a) Saturday 27 December: Lane A positive story (Lane B today, Lane A on 26
Dec). (b) Backfill Friday 25 December and the two November days, or record them as deliberate skips.
(c) Unclaimed Lane B subjects still open: per-dataset decoder calibration, GGUF quant-size-versus-KLD,
and the "AI farm advisory lead-time" harness.

---

## Publishing note — Sunday 27 December 2026 (written the same day)

**Lane.** B (AI/ML engineering tutorial). The two most recent posts before today were both Lane A
(`medgemma-2-four-gigabytes-of-medicine` on 23 Dec, `eight-countries-no-list` on 26 Dec), Lane B was
last used on 24 Dec. Sunday 27 Dec is not a Tuesday, so the tuesday-ai-update cron does not own it.
`.scheduled/` was empty, so the self-contained daily lane ran.

**Post.** `2026-12-27-activation-memory-recompute-budget.md` — "The Bill for Backprop: auditing
activation memory and the recompute budget". Slug `activation-memory-recompute-budget`, unique.
Categories [Machine Learning, ML Ops], `math: true`. Cover
`assets/blog/cover-activation-memory-recompute-budget.svg` → `assets/img/cover-activation-memory-recompute-budget.webp`
(30,070 bytes, RIFF VP8 1200x630, ffmpeg). Cover metaphor: a four-bar accounting of one layer's stored
tensors at 8,192 tokens (two 4.00 GiB score bars, a 2.00 GiB mask bar, one 1.06 GiB bar for the eleven
linear items) beside three strategy bars scaled to sqrt(GiB) (398.2 / 48.2 / 13.3). No sibling cover
uses a per-tensor bar chart or a sqrt-scaled strategy panel (checked the text labels of the twenty
nearest Lane B covers first).

**Technique.** Activation memory audited end to end with stdlib-only Python (no numpy, no GPU):
(1) the twelve-tensor per-layer inventory of Korthikanti et al. §4.1 reproduced item by item and shown
to equal `sbh(34 + 5as/h)` exactly — 11.0625 GiB per layer for Qwen3-8B at 8,192 tokens, of which
10.00 GiB (90.4%) is the score family, and 9.00 GiB (18.6% less) with the three dropout masks removed;
(2) crossover `s* = 34h/5a = 6.8 x head_dim` = 870.4 tokens for every 128-dim head, 435.2 for 64,
1,305.6 for 192; Qwen3-4B's crossover is 544 because its hidden width (2,560) is narrower than
32 x 128 = 4,096; (3) five shipped models at 8k/batch 1 — store vs selective vs full recompute, with
peak columns: Qwen3-8B 398.2 → 48.2 → 13.3 GiB against 15.26 GiB of bf16 weights (26.1x), Qwen3-4B
383.9 GiB at 51.2x its weights, the worst of the five; (4) the Chen et al. grouping sweep reproduces
`2*sqrt(L)` exactly when a checkpoint costs one layer's activations (20.0 units at L=100, 63.2 at
L=1000) and degenerates in a transformer, where a boundary tensor is 177x cheaper than a layer's
activations so the optimal group is k=1 (13.31 GiB vs 398.31 GiB at k=36); (5) exact Eq. 7/Eq. 8
recompute overhead reproduces the paper's printed 2.7% (GPT-3) and 1.6% (MT-NLG) while the Eq. 9
shortcut gives 2.8%/1.7%, and Qwen3-8B runs 7.1% at 2k, 23.5% at 8k, 55.1% at 32k against 33.3% for a
whole extra forward, crossing at s = 3h(1 + v/12hL) = 13,343 tokens; (6) per-budget ceilings at batch 1
on Qwen3-8B (24 GiB: 913 / 1,772 / 6,422 tokens for store / selective / full); (7) three levers —
dropout-free 324 GiB vs 398, four 2,048-token sequences holding the same tokens at 128.2 GiB vs 398.2
(3.1x), batch 8 at 3,186 GiB.

**Sources (body-level).** arXiv 2205.05198 PDF (`pdftotext`): §4.1 the eleven-item attention list and
19sbh MLP, Eq. 1, Eq. 5, Table 2, §5 selective recompute, Eq. 6, the GPT-3 (5as/h=80, 70% saving, 2.7%)
and MT-NLG (64, 65%, 1.6%) figures, the "30 to 40%" full-recompute overhead sentence, Appendix A Eq. 7
and Eq. 8. arXiv 1604.06174 abstract: O(sqrt(n)) memory, extra forward pass per mini-batch, 1,000-layer
ResNet 48G → 7G at 30% extra time. arXiv 2205.14135 abstract + PDF: quadratic attention, tiling,
"Standard attention implementations materialize the matrices S and P to HBM, which takes O(N^2) memory"
(p. 5) and the Figure 1 caption. PyTorch 2.16 `torch.utils.checkpoint` docs via `r.jina.ai`: "trades
compute for memory", `use_reentrant=False` recommended, non-reentrant early stop, `SelectiveCheckpointContext`
and the MUST_/PREFER_ SAVE/RECOMPUTE policy enums. Configs fetched 27 Dec 2026 from
`huggingface.co/<org>/<model>/raw/main/config.json`: Qwen/Qwen3-8B, Qwen/Qwen3-4B, Qwen/Qwen2.5-7B-Instruct,
mistralai/Mistral-7B-v0.3, NousResearch/Meta-Llama-3.1-8B-Instruct (mirror); parameter counts and the
`attention_dropout: 0.0` field from the same configs plus `huggingface.co/api/models/...` safetensors
totals (Qwen3-8B 8,190,735,360; Qwen3-4B 4,022,468,096; Qwen2.5-7B 7,615,616,512; Mistral 7,248,023,552;
Llama-3.1-8B 8,030,261,248).

**Verification.** 7 python blocks, each followed by a `text` fence: 7/7 byte-identical on repeat runs
under a pairing checker (`check-quoted-output.py` does not count `text`-tagged blocks).
`verify-post-code.py` — all 7 blocks ran. `check-prose-style.py` PASS (2,730 checker words, 0 prose
em dashes, 0 title-case headings, 0 emoji; review-only `only` x2). `check-frontmatter.py` 214 files
0 errors, 2 pre-existing warnings. No `post_url`, no `cover:`, no `.png` path; five `/posts/` links
resolve; SVG ampersand check clean; slug unique.

**Length.** 4,570 naive body words / 2,899 code-excluded; 14 fences (7 python, 7 text). Siblings
measured the same day: Dec 26 4,008/3,587, Dec 24 3,837/2,869, Dec 21 4,121/3,354, Dec 20 4,153/2,843.
Full count is 6.7% over the sibling top because this post carries seven runnable blocks; the
code-excluded count is inside the band, which is the comparison the Nov 16 note prescribes when the
block count differs.

**Publish.** Commit 8f32202, pushed 11:16 UTC. `gh run list` — Build and Deploy `completed success`
(2m4s). Permalink `https://ml.co.ke/posts/activation-memory-recompute-budget/` returned 404 twice then
200 on the third attempt; page `<title>` reads "The Bill for Backprop: auditing activation memory and
the recompute budget | ML Kenya Blogs"; cover WebP serves 200. No `cancelled`-run supersession this
time (the ATLAS backup run at 11:04 preceded the push).

**Gap inventory.** `.scheduled/` still empty. Friday 25 December (Christmas) still has no post.
Still owed: Friday 20 and Saturday 21 November, plus 25 December. 27 December is now covered.

**Next-session actions.** (a) Monday 28 December: LANE A positive story (Lane B today).
(b) Backfill 25 December and the two November days, or record them as deliberate skips.
(c) Unclaimed Lane B subjects still open: per-dataset decoder calibration, GGUF quant-size-versus-KLD,
the "AI farm advisory lead-time" harness, and the eval-set-size planning arithmetic (how many examples
to detect a delta) if it is not already covered by `paired-eval-significance`.


## Publishing note — Tuesday 29 December 2026 (Tuesday AI Update)

**Post.** `_posts/2026-12-29-tuesday-ai-update.md` — "Tuesday AI Update: 29 December 2026 — China's first AI law reaches a first reading". Commit `ee72aa0`, pushed 11:05 UTC. Cover reused: `/assets/img/cover-global-ai-roundup-july-2026.webp`.

**Also recovered this run.** `_posts/2026-12-28-dictionary-half-the-download.md` (the Lane B tutorial for Monday 28 December) was sitting untracked in the working tree, complete with its SVG and WebP covers — the 28 December cron run wrote and verified it but never committed. Gates re-run and cleared: `check-prose-style.py` PASS (3,292 words, 0 prose em dashes, 0 title-case, 0 emoji), `check-frontmatter.py` 0 errors, no `post_url`, no `.png` path, all five `/posts/` links resolve, SVG amp check clean, WebP is a real 1200x630 VP8 image. Committed as `0487790` before the Tuesday post so the two published in one push.

**Sources for the Tuesday post (all body-verified, 11 inline links).** China draft AI law first reading (28 Dec, 81 articles, six chapters, "key AI", liability) — TNW + CASRAI. Singapore charging Megaspeed (28 Dec, 576 Nvidia H800 servers, $142.8m + $19.04m, Aperia/Superphi, five individuals and seven companies) — Guardian (AP 403). Mistral Vibe sandbox incident (sandboxes of 3–4 Nov, customers emailed 24 Dec, confirmed Sunday) — TNW. Google DeepMind cryptanalysis safeguards (27 Dec, Gemini Carbon and Neon, policy update, NSA/CISA/ONCD 2 Dec advisory, eight-company pledge, Anthropic 8 Dec and OpenAI 17 Dec) — DeepMind blog + 9to5Google. CBK directive on AI-only onboarding — TechAfrica News + Innovation Village vol 35. Gabon AI strategy (18 Dec) and Nigeria NITDA/library — Innovation Village vol 35. Saudi SDAIA "AI-First" policy (27 Dec, five principles, Nov study 97%/90%/63%) — AI Affairs + Arab News. Brazil Bill 2338/2023 floor vote slipped to early Feb 2027 (2% revenue fines, gig-worker contest rights, chatbot safeguards for minors) — Latin Times.

**Rejected as an anchor.** "Kenya launches WAICO" items dated 21 December: WAICO launched in Shanghai on 16 July 2026 and Kenya was a founding member then — the December copies are aggregator re-reports (the aggregator-date trap). GigaChat 4 (26 November) and DeepSeek V4.1-Flash-1214 (14 December) were also outside the window.

**Gates.** `check-prose-style.py` PASS — 1,682 checker words, 0 prose em dashes, 0 title-case headings, 0 emoji; review-only `actually` x1, `only` x3. `check-frontmatter.py` 216 files, 0 errors, 2 pre-existing warnings. Three region headings renamed to clear proper-noun flags (`United States` → `North America`, `Gabon` and `February` moved out of headings). No `post_url`, no `cover:` key, no `.png` path.

**Length.** 1,848 naive body words / 1,682 checker words; siblings measured the same way: Dec 22 1,840 full / 1,646 body-minus-refs, Dec 15 1,697 / 1,397. In band against the newest sibling.

**Gap inventory.** `.scheduled/` empty. Still missing: Friday 25 December (Christmas, deliberate skip not yet recorded), Friday 20 and Saturday 21 November. Monday 28 December is now covered by the recovered post.

**Next-session actions.** (a) Wednesday 31 December: Lane A positive story (Dec 28 was Lane B, Dec 26 Lane A) — or accept the new-year week as light and record the skips. (b) Record 25 December and the two November days as deliberate skips, or backfill them. (c) Check whether the daily cron should fail loudly when a post is written but the commit step never runs — the 28 December file was left untracked and only this Tuesday run noticed.


## Publishing note — Wednesday 30 December 2026 (Lane A, positive story)

**Post.** `_posts/2026-12-30-ten-zones-out-of-519.md` — "Ten Zones Out of 519: what an 83.3% outbreak forecast covers". Cover: `assets/blog/cover-ten-zones-out-of-519.svg` → `/assets/img/cover-ten-zones-out-of-519.webp` (35.6 KB, VP8 1200x630; a wall of 519 health-zone tiles with ten lit and three outlined, beside a 60.8–94.2 interval straddling a 73 marker). Commit `27b5631`, first push 11:13 UTC, remote blob confirmed with `git ls-tree origin/main`.

**Lane.** A (positive story). Dec 28 was Lane B (Hy4.1 Flash audit), Dec 26 Lane A, Dec 27 Lane B — Lane A was due and Tuesdays belong to the roundup.

**Anchor.** Google Research opened early access to **Outbreak Resilience** on 16 December 2026 (Earth AI / Crisis Resilience), lending health teams PDFM embeddings (330-dim, monthly), a Gemini Geospatial Reasoning agent over 70+ Earth AI tools, and the Planetary Prediction Engine. Evidence is the 2026 DRC Bundibugyo Ebola nowcast: 83.3% Recall@10 = 15 of 18 newly invaded health zones inside a weekly top ten, five cutoffs (8 Jun–6 Jul), 519-zone map, arXiv:2608.26088 (submitted 26 Aug 2026, v3 24 Sep).

**Angle (differentiated).** Not a launch recap: the audit. (1) Launch date is not the evidence date — paper 26 Aug, prototype 6 Oct (blog.google, 48 settlements / 45,500 people in minutes); Unite.AI states the DRC work predates the initiative and the site calls demos illustrations. (2) Denominators: 519 zones, candidates = zones still uninfected (pool shrinks), chance 10/519 = 1.93%, expected 0.35 of 18, P(15+ by chance) = 1.4e-23, lift ≤43x. (3) 50 slots / 15 hits = 30% slot precision, 3.33 alerts per zone surfaced, 3.6 new zones a week. (4) Ablation ladder is literally one zone per rung: 73% of 18 = 13.1 → 14/18 (77.8) → 15/18 (83.3); the +10.3 points is 1.9 zones; Wilson 95% CI reproduces the printed [60.8, 94.2] and [54.8, 91.0] exactly; exact conditional test 15 v 13 gives p = 0.691; 250 events per arm for 80% power (47 if the true value were 94.2). (5) What travels: Malawi 552 catchment areas (13 of 15 indicators), Brazil 5,500+ municipalities (19 of 20 model–horizon pairs), Nigeria ADM1→ADM2 (R² 66.1 v 31.5, MAE 10.0 v 13.6), DRC cholera up to 8 weeks ahead. Caveat stated in prose: the 73% is a published figure, so 13.1-of-18 is rounded arithmetic, not a paired count.

**Sources (body-level).** research.google "Building planetary resilience against disease outbreaks" (16 Dec); blog.google "Outbreak Resilience" (16 Dec) + "Making global public health more proactive" (6 Oct); arXiv:2608.26088 HTML (Table 2 rungs and CIs, Appendix E cutoffs, §3.5 single-outbreak limitation, 5 weeks x 519 zones); blog.google year-in-review (restates 83.3% Recall@10); Unite.AI (16 Dec, predates-the-initiative caveat, PDFM 330-dim, 70+ tools); AI.info (17 Dec); WHO DON614 (1 Aug: 3,605 confirmed / 1,587 deaths / CFR 44% / 49 zones / 5 provinces) and DON608 (19 Jun: 896 confirmed / 33 zones); HDX + Wikipedia for 519 zones. WHO AFRO 7-days-to-2 detection claim is quoted from Dr Etien Luc Koua via the research blog and attributed as a quote. Rejected anchors: Nia 1.0 (Infinia, Kenya eClaims) launched 2 Sep 2026 — outside the 21-day window despite December re-reports; Qwen4-35B-A3B (3–4 Dec) and Sarvam Prism / 105B-1711 (HF createdAt 2 Nov / 15 Nov) all outside window.

**Verification.** 3 python blocks + 3 output fences, 3/3 stdout byte-identical to their quoted fence (pairing checker, untagged fences so `check-quoted-output.py` counts them); md5 identical across repeat runs for all three (seeded-free arithmetic, no timing printed). `verify-post-code.py` all 3 blocks OK (stdlib only, no uv needed). `check-prose-style.py` PASS — 3,743 naive body words / 3,022 code-excluded / 2,621 checker words, 0 prose em dashes, 0 title-case headings, 0 emoji (review-only: actually x1, only x5). `check-frontmatter.py` 217 files, 0 errors, 2 pre-existing warnings. No `post_url`, no `cover:` key, no `.png` path; eight `/posts/` links resolve to existing files; SVG ampersand check clean; slug unique; WebP is a real 1200x630 VP8.

**Length.** 3,743 naive / 3,022 code-excluded / 6 fences. Siblings: Dec 26 4,008/3,587, Dec 23 4,283/3,515, Dec 24 3,837/2,869, Dec 21 4,121/3,354. Slightly under the Lane A sibling band, in band against the Dec 24 tutorial — no trim needed.

**Publish + verify.** `gh run list` — Build and Deploy `completed success` (2m9s) for 27b5631. Permalink `https://ml.co.ke/posts/ten-zones-out-of-519/` 404 then 200 on the second attempt; page `<title>` reads "Ten Zones Out of 519: what an 83.3% outbreak forecast covers | ML Kenya Blogs"; cover WebP serves 200. No `cancelled` supersession this time (the ATLAS backup run at 11:06 preceded the push).

**Gap inventory.** `.scheduled/` empty. Still missing: Friday 25 December (Christmas), Friday 20 and Saturday 21 November. 30 December now covered.

**Next-session actions.** (a) Thursday 31 December: Lane B tutorial (Lane A today) — unclaimed subjects: per-dataset decoder calibration, GGUF quant-size-versus-KLD, the AI farm advisory lead-time harness, or a year-end eval wrap. (b) Record 25 December and the two November days as deliberate skips, or backfill. (c) `.scheduled/` is empty again: if the new-year week is meant to go dark, say so in this file so the next run does not treat the silence as a failure.


## Publishing note — Friday 1 January 2027 (Lane A, positive story)

**Post.** `_posts/2027-01-01-calcium-score-zero-second-number.md` — "A Calcium Score of Zero: what a second number adds to a routine heart scan". Cover: `assets/blog/cover-calcium-score-zero-second-number.svg` → `/assets/img/cover-calcium-score-zero-second-number.webp` (23.6 KB, VP8 1200x630; a calcium report card reading zero, a ring of 45 perivascular tiles with 10 lit, and two rate bars at 1.4 and 4.0). Commits `095354d` (31 December recovery) and `c96a0206` (this post), pushed 11:17 UTC.

**Recovered this run.** `_posts/2026-12-31-hold-the-bytes-streaming-detokenization.md` and its SVG cover were sitting untracked from the 31 December run, with no WebP. Generated the WebP from the SVG (32.0 KB, VP8 1200x630), re-ran the gates and committed as `095354d` before today's post. Gates on that post: `check-prose-style.py` PASS, 0 errors in `check-frontmatter.py`, no `post_url`, all `/posts/` links resolve, 5 python blocks OK under `uv run --with=tiktoken`, and — because its quoted output uses `text` fences, which `check-quoted-output.py` does not pair — an inline pairing check showed 5/5 stdout byte-identical. This is the second time a daily run has written a post without committing it (also 28 December); the cron's commit step needs a failure check.

**Lane.** A (positive story). 31 December was Lane B (streaming detokenization tutorial), 30 December Lane A; Tuesdays belong to the roundup.

**Anchor.** The Guardian's 29 December report ("New AI tool spots heart inflammation years before it can cause heart attack") on the University of Oxford non-contrast CT coronary inflammation work. The paper is Chan et al., JAMA Cardiology, published online **11 November 2026** (doi 10.1001/jamacardio.2026.5006, CC-BY): non-contrast FAI score (NC FAI), derivation 6,818, external validation 19,110, median 6.7 years, 536 CV deaths, 1,727 MACE, AUC 0.76 → 0.81 (CCTA FAI) / 0.80 (NC FAI), CAC-0 HR per SD 1.54 (1.40-1.70) and 1.59 (1.40-1.81), death rate at CAC 0 1.4 → 4.0 per 1000 py, MACE 5.9 → 13.3, 44.9% of 89 CAC-0 deaths above the 75th percentile, NRI 0.29. The result was already public at SCCT in July 2026 (TCTMD, 22 July: 19,159 patients, 9 UK centres, 6.8 years), so the "new" date is the news cycle.

**Angle (differentiated).** An audit, not a launch recap: (1) dates — July conference, 11 November paper, 2 December NICE approval for the contrast CaRi-Heart device, 29 December Guardian; (2) the flagged share is not printed and solves to 22.2% from the 4.0 v 1.4 rates and the 44.9% death share (a full quartile would give 48.8%), LR+ 2.02, LR− 0.71; (3) absolute risk 2.68% v 0.94% over 6.7 years, NNT 149 at a 25% relative reduction; (4) derived order-of-magnitude volume: CAC-0 group ≈ 6,717 patients (35% of the cohort), one reclassified death per 37 flagged or 168 CAC-0 scans; (5) what the paper does not claim — symptomatic referral cohort, 2-3 mm slices, no trial, Caristo disclosures and patents, "risk-enhancing factor" not screening; (6) the low-resource argument (no contrast, no extra radiation, no extra appointment) and the fallback position that the contrast device, not this score, is what NICE approved.

**Sources (body-level).** Guardian 29 Dec (body fetched); JAMA Cardiology via PMC13756199 full text (abstract, Key Points, Results, limitations, disclosures, funding); NIHR BRC Oxford 11 Nov release and Radcliffe Department of Medicine item (JS-gated, quoted via the BRC release and search snippets); NIHR BRC Oxford 2 Dec (NICE, 1,600-participant pilot, 12%/11%/4%/4% modelling); BHF 2 Dec (300,000 CCTA scans a year in England); ox.ac.uk 2 Dec (JS-gated, Cloudflare); IBTimes 30 Dec; TCTMD 22 Jul 2026 (SCCT version, fetched through r.jina.ai after a 403); Lancet 2024 ORFAN paper for the contrast-score background (bibliographic details only; fulltext 403). Bot-walled: journalofcardiovascularct.com and ox.ac.uk (Cloudflare), thelancet.com PDF (HTML stub).

**Verification.** 3 python blocks + 3 untagged output fences, 3/3 stdout byte-identical (`check-quoted-output.py` PASS), md5 identical across repeat runs for all three blocks (stdlib only). `verify-post-code.py` all 3 blocks OK. `check-prose-style.py` PASS — 4,033 naive body words / 3,192 code-excluded / 2,797 checker words, 0 prose em dashes, 0 title-case headings, 0 emoji (review-only: enhance x2, only x2). `check-frontmatter.py` 0 errors (2 pre-existing warnings). No `post_url`, no `cover:` key, no `.png` path; five `/posts/` links resolve; slug unique; SVG ampersand check clean; WebP is a real 1200x630 VP8.

**Length.** 4,033 naive / 3,192 code-excluded / 6 fences. Siblings: 30 Dec 3,743/3,022, 26 Dec 4,008/3,587, 24 Dec 3,837/2,869, 31 Dec 4,662/3,688. In band.

**Publish + verify.** `git pull --rebase` then push `911edcb..c96a0206`; `gh`/API shows Build and Deploy `completed success` for c96a0206. Permalink `https://ml.co.ke/posts/calcium-score-zero-second-number/` returned 200, `<title>` "A Calcium Score of Zero: what a second number adds to a routine heart scan | ML Kenya Blogs", cover WebP 200, and `hold-the-bytes-streaming-detokenization` 200. No `cancelled` supersession.

**Gap inventory.** `.scheduled/` empty. Still missing: Friday 25 December (Christmas), Friday 20 and Saturday 21 November. 31 December and 1 January are now covered.

**Next-session actions.** (a) Saturday 2 January: Lane B tutorial (Lane A today). Unclaimed subjects: per-dataset decoder calibration, GGUF quant-size-versus-KLD, the AI farm advisory lead-time harness, or a year-end eval wrap. (b) Fix the daily cron so a written-but-uncommitted post fails loudly — it has now happened twice in five days. (c) Record 25 December and the two November days as deliberate skips, or backfill them. (d) `.scheduled/` remains empty; if the new-year week is meant to be light, write that here so the next run does not read silence as a failure.


## Publishing note — Saturday 2 January 2027 (Lane B, tutorial)

**Post.** `_posts/2027-01-02-vote-stops-at-the-mode.md` — "The Vote Stops at the Mode: measuring what more samples can buy". Cover: `assets/blog/cover-vote-stops-at-the-mode.svg` → `/assets/img/cover-vote-stops-at-the-mode.webp` (38.9 KB, VP8 1200x630, sha256 2f5751e1…; four answer boxes with 40 slips, the tallest stack on the wrong answer pressed against a dashed ceiling, beside the coverage and plurality curves). Commit `62eece1`, pushed 11:26 UTC.

**Lane.** B (tutorial). 1 January was Lane A, 31 December Lane B, 30 December Lane A, so the tutorial lane was due. No Tuesday guard triggered (Saturday).

**Anchor (published literature, body-verified).** Bay and Yearick, "When More Sampling Hurts: The Modal Ceiling and Correlation Ceiling of Test-Time Scaling" (arXiv:2606.28661, v1 27 Jun 2026): `n_eff = n / (1 + (n-1) rho)`, correlation ceiling `1/rho` (reached half-way at `n ≈ 1/rho`), marginal worth `(1-rho)/[1+(n-1)rho]^2`, selection ceiling = modal hit rate, Corollary 4 majority bound `P(theta > 1/2)`, the four-row Table 1 (`rho_hat` 0.41-0.61 on Brown et al. logs), the outcome-level cautions (clipped at zero, pooled `rho` mixes levels), the `rho_w ≈ 0.0007` and 13-modes/0.45 single-session readings, the nine-judge 0.39 correlation, and the pre-registered decoding-lever test. Bahuguna, "When Self-Consistency Backfires" (arXiv:2608.11403, v3 21 Oct 2026): 56.6% (Qwen2.5-7B) and 65.7% (Llama-3-8B) of the 198 GPQA Diamond problems made worse by a 64-sample majority vote, 112 of 198, temperature 0.7, parse rates 99.5%/98.6%, agreement and entropy gates capturing 0.8%/1.6% and 0.5%/0.9%, answer-token margin 20.4 nats. Support anchors: Brown et al. arXiv:2407.21787 (15.9% → 56% at 250 samples, single-sample SOTA 43%, "plateau beyond several hundred samples"); Wang et al. arXiv:2203.11171 (PaLM-540B GSM8K 56.5 → 74.4, SVAMP 79.0 → 86.6, 40 paths, Table 1); Snell et al. arXiv:2408.03314 (4x efficiency, 14x larger model); Rein et al. arXiv:2311.12022 (198 GPQA Diamond questions, 81.3% expert / 22.1% non-expert, Table 2, many questions ≥45 minutes).

**Angle (differentiated).** Three goals and three ceilings, with a runnable diagnostic rather than a launch recap. Block one computes `n_eff` (at rho 0.47, 10,000 draws = 2.13 independent; at rho 0.50, 256 draws = 1.99 and an interval 11.3x too narrow). Block two is exact beta-binomial majority accuracy with an incomplete-beta continued fraction (s=0.70: 0.974 at 21 draws independent, 0.863 at rho 0.10, limit 0.728 at rho 0.50), cross-checked against scipy `beta.cdf`. Block three simulates 2,000 four-option problems (45% mode-correct / 55% mode-wrong): coverage 0.436 → 1.000 by 32 draws while plurality rises 0.424 → 0.567 at 16 and falls to 0.457 at 256, meeting the modal hit rate 0.45; 55% of problems worse at 64 samples. Block four is the ANOVA estimator `rho_hat` (returns 0.241 against a generated 0.25, 32 draws → 3.77 effective, ceiling 4.1, interval 2.91x wider). Ties are broken at random, independent of ground truth (a lexicographic tie-break toward option A inflated the n=2 plurality figure to 65.7% and was removed).

**Rejected as subjects (already covered, now recorded so a future session does not re-open them).** GGUF quant-size-versus-KLD is pre-empted by `_posts/2026-11-26-four-bits-and-a-half.md`, which read a real GGUF file, reimplemented the block layouts in numpy, measured 14.7M weights and quoted a 0.27-bit KL on a 37-token prompt; a GGUF header-accounting post would also sit on the Dec 28 safetensors weighing post. LoRA accounting = `lora-rank-budget`; batch padding = `padding-tax-batch-shape`; checkpoint selection = `best-checkpoint-not-highest-score`; calibration, conformal, pass@k, paired significance all covered.

**Verification.** 4 python blocks + 4 `text` output fences, 4/4 stdout byte-identical to the quoted fence and md5 identical across two runs (seeded / exact arithmetic, no timing printed). `verify-post-code.py` all 4 blocks OK (stdlib only, no uv needed). `check-prose-style.py` PASS — 4,600 naive body words / 3,277 code-excluded / 3,002 checker words, 0 prose em dashes, 0 title-case headings, 0 emoji (review-only: only x9, actually, harness, not just). `check-frontmatter.py` 220 files, 0 errors, 2 pre-existing warnings. No `post_url`, no `cover:` key, no `.png` path; five `/posts/` links resolve; slug unique; SVG ampersand check clean; WebP is a real 1200x630 VP8.

**Length.** 4,600 naive / 3,277 code-excluded / 3,002 checker words. Siblings: 1 Jan 4,033/3,192/2,797, 31 Dec 4,662/3,688/3,270, 30 Dec 3,743/3,022/2,621. In band.

**Publish + verify.** `git pull --rebase` then push `c1e8cc4..62eece1`; `gh run list` shows Build and Deploy `completed success` (1m58s) for 53290732767 on 62eece1. Permalink `https://ml.co.ke/posts/vote-stops-at-the-mode/` returned 200 on the first attempt, `<title>` "The Vote Stops at the Mode: measuring what more samples can buy | ML Kenya Blogs", cover WebP 200 at 38,854 bytes. No `cancelled` supersession.

**Gap inventory.** `.scheduled/` empty. Still missing: Friday 25 December (Christmas), Friday 20 and Saturday 21 November. 2 January now covered.

**Next-session actions.** (a) Sunday 3 January: Lane A positive story (Lane B today), 2+ body-level sources within 21 days, non-Western preferred. (b) Record 25 December and the two November days as deliberate skips, or backfill them. (c) Remaining unclaimed Lane B subjects: per-dataset decoder calibration, language-id threshold selection, feature-hashing collision damage, the AI farm advisory lead-time harness, prefix-cache hit-rate accounting. (d) `.scheduled/` empty again; the new-year week is being written one day at a time by the daily cron.
