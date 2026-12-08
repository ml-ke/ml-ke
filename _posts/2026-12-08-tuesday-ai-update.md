---
title: "Tuesday AI Update: 8 December 2026 — The week the locks were re-examined"
date: 2026-12-08 00:00:00 +0300
categories: [AI Engineering, AI in Africa]
tags: [tuesday-update, DECEMBER-2026, ai-news]
image:
  path: /assets/img/cover-global-ai-roundup-july-2026.webp
  alt: "Global AI roundup cover with regional markers"
---

The week's biggest signal was not a model launch. On Wednesday the US National Security Agency recommended that organisations, including operators of national security systems, move rapidly to post-quantum cryptography, warning that unspecified discoveries by leading AI companies posed "a significant threat to cryptographic systems protecting sensitive information" ([Guardian](https://www.theguardian.com/technology/2026/dec/03/microsoft-google-apple-anthropic-open-ai-joint-statement-urge-to-switch-to-advanced-encryption)). Eight companies including Amazon, Apple, Google, Microsoft and Oracle signed a joint call hours later to "accelerate the migration as soon as possible". The same statement said AI advances "do not present an immediate and widespread threat" to encryption in use today.

The open-weight market moved both ways. Alibaba shipped a 35B-parameter Apache-2.0 model that runs on a 48GB laptop; DeepSeek published the first Chinese safety framework that can keep its strongest future models closed.

## The week in AI

### China: open weights, with conditions

- **DeepSeek published a model-release safety policy on 3 December** that holds back any model matching the world's leading systems in one of four risk areas: cyberattacks, chemical and biological threats, harmful manipulation of people, and loss of human control ([TNW](https://thenextweb.com/news/deepseek-open-weights-safety-policy-frontier-models)). Models are sorted into three tiers judged separately per risk area, and the top tier stays closed unless DeepSeek documents a margin of safety. An ethics committee of at least seven members must approve each call, evaluators sit apart from the release team, and every open-weight candidate is tested with online safety filters switched off.
- **The rivals had already moved.** Bloomberg reported Alibaba and Tencent released advanced models with weaker offensive cyber skills, Moonshot cut hacking skills in Kimi K3.1 Pro, and Alibaba kept Qwen4-Max weights closed ([Reuters](https://www.reuters.com/legal/litigation/chinas-deepseek-sets-limits-open-source-models-global-ai-safety-fears-mount-2026-12-03/)).
- **Alibaba released Qwen4-35B-A3B on 4 December** under Apache 2.0: a natively multimodal mixture of experts, 35B total and 3B active parameters, with a 1M-token context. Ollama shipped it the same day, and a review measured 63.2 tokens per second on an M4 Pro using 24GB of memory ([WriteMate](https://writingmate.ai/blog/ai-news-week-of-2026-12-08)). MiniMax launched M4 at 2.74T parameters and $0.80/$3.10 per million tokens, but its weights are not out yet.

### Europe: one ban live, the rest pushed back

- **Prohibition 9 of the AI Act became applicable on 2 December.** AI systems that generate non-consensual sexually explicit or intimate content, or child sexual abuse material, are now banned across the EU, including nudification apps ([European Commission](https://digital-strategy.ec.europa.eu/en/policies/regulatory-framework-ai)). The Omnibus also deferred stand-alone high-risk obligations under Annex III to 2 December 2027, and embedded-product obligations under Annex I to 2 August 2028 ([Gibson Dunn](https://www.gibsondunn.com/eu-ai-act-omnibus-agreement-postponed-high-risk-deadlines-and-other-key-changes/)).
- **Eight European groups agreed in Paris to pool industrial AI work.** Airbus, ASML, BMW, Ericsson, Mistral AI, Nokia, SAP and Siemens signed up at the Élysée on Wednesday. The Élysée says the projects could add up to €150 billion a year to European GDP by 2030-2035; Mistral and ASML pledged to build European computing capacity ([Euronews](https://www.euronews.com/2026/12/03/eight-european-groups-agree-in-paris-to-collaborate-to-win-the-ai-race)).

### MENA: a routing layer and 200 megawatts

- **Core42 launched Compass One on 7 December at GITEX Global in Abu Dhabi**, the next generation of its sovereign AI platform. It routes each request on policy, sovereignty, cost, latency, performance and workload, and was co-engineered with Microsoft's Forward Deployed Engineering team ([MENAFN](https://menafn.com/1112076279/Core42-Unveils-Compass-One-Folding-AI-into-a-Single-Sovereign-Intelligence-Platform)).
- **Khazna finished the two buildings that deliver the first 200MW of Stargate UAE** inside the UAE-US AI Campus, now entering commissioning. The 1GW cluster was announced in May 2025 with OpenAI, Oracle and Nvidia, and the campus is expected to cost more than $30 billion. G42 says the commercial model for that capacity evolved while phase one continues ([The National](https://www.thenationalnews.com/future/technology/2026/12/08/uaeus-ai-campus-completes-two-buildings-for-first-200-megawatts/)).

### Africa: a register now, a bill later

- **Kenya's Office of the Data Protection Commissioner published 60 pages of AI guidance.** Organisations must register every AI system they use, including AI built into existing software, and name a senior officer per system who reports to the board. A request sent to a model hosted outside Kenya counts as a cross-border transfer of any personal data in it. Agents that can pay or move money should not act without documented human approval, and AI-related breaches must be reported within 72 hours where risk is likely. Fines reach KES 5 million, and the note is guidance rather than law ([Innovation Village](https://innovation-village.com/ai-africa-intelligence-november-26-december-3-2026-vol-32/)).
- **The Artificial Intelligence Bill, 2026 was listed for second reading in the Senate on 26 November** but absent from the 1 December order paper, after a committee recommended it wait for a national AI policy. South Africa's 90-day AI action plan is now in the Cabinet record; Egypt's Senate heard targets of 30,000 specialists and 250 start-ups by 2030.
- **Disclosed AI investment in African start-ups fell to about $16 million in the first half of 2026**, from at least $170 million across 28 companies in 2025, with South Africa, Kenya, Nigeria and Egypt taking about 97% of it.

### Russia: a model on its own scorecard

- **Sber released GigaChat 4, a 708-billion-parameter model** that on Sber's own tests matches China's mid-tier open models such as DeepSeek V4.1 Flash and GLM-5.3 rather than the US frontier, where the best American systems score about twice as high on the Artificial Analysis index ([IntelliNews](https://www.intellinews.com/russia-catching-up-with-us-china-in-ai-race-489145/)).

### Latin America: $410 million for compute

- **Brazil committed 2.3 billion reais, about $410 million, to two compute projects**: a supercomputer at the Augusto Severo science park in Rio Grande do Norte, and an expansion in Rio de Janeiro run with Huawei and iFlytek that also aims to train 3,000 specialists and build a national Portuguese model. It sits inside a plan worth roughly 23 billion reais through 2028 ([IEEE Spectrum](https://spectrum.ieee.org/brazil-ai-supercomputers-llms)).

### Western: weights, voice, and a lab in India

- **Amazon opened the weights of Ergo on 1 December**, an agentic reasoning model aimed at coding. Google cut Gemini Live voice latency to 0.39 seconds, and Anthropic said it plans an applied frontier AI lab in India focused on public services, with a 2027 rollout ([AIToolly, citing Tech in Asia](https://aitoolly.com/ai-news/2026-12-04)).

## Spotlight: a warning with the details withheld

The NSA's warning, and the eight-company letter that followed, asked organisations to accelerate a migration on the drawing board since quantum computing entered the threat model. The agency also said current algorithms face no immediate and widespread threat.

Anthropic and OpenAI went further. They said they are "aggressively bringing forward the migration of our own systems from several years out to the first half of 2027, with critical systems finishing migration earlier", and that they test models' cryptographic capabilities before release so defenders get time to respond. They have restricted access to the findings, tightened security around their most capable models, and will not publish their methods or exact discovery timelines ([Fortune](https://fortune.com/2026/12/05/anthropic-openai-post-quantum-cryptography-security-2027-nsa-cryptographic-research/)).

Cloudflare's Matthew Prince was blunter: "Yes, we were briefed on something. Yes, it's a big deal. No, we can't give you all the details yet. But it is urgent to move encrypted systems to post-quantum (maybe more appropriately called post-AI) standards." The UK's NCSC chief technology officer, Ollie Whitehouse, said the discovery reached Britain through classified channels and that the upgrade would be almost as significant as the Y2K drive ([Guardian](https://www.theguardian.com/technology/2026/dec/03/microsoft-google-apple-anthropic-open-ai-joint-statement-urge-to-switch-to-advanced-encryption)).

The market reacted before the details did: bitcoin fell nearly 14% at one stage, its biggest daily drop in four years, and was later trading 10.9% down at $52,702. Sophos's Rafe Pilling read the statements as suggesting AI research may make classical attacks on current algorithms feasible, while stressing that no immediate threat exists to algorithms in use today.

Nobody has published a method, so the claim cannot be checked from outside. What is checkable is the timeline, which two frontier labs just moved to the first half of 2027.

## Why it matters for Africa

Mobile money, card acquiring, core banking and the national payments switch all sit on RSA and elliptic-curve cryptography. M-PESA, KEPSS and every bank API in Nairobi depend on certificates that migration will have to replace, down to ATM fleets, agent handsets and hospital systems.

The Kenyan regulator has made that inventory auditable. The ODPC note requires a register of AI systems, a named senior officer per system, and breach notification within 72 hours where risk is likely. A failure that exposes personal data stops being a maintenance item and becomes a reportable event, with a KES 5 million ceiling.

Start with the boring part. Build a cryptography inventory before a vendor sells you a migration, prefer hybrid post-quantum key exchange in new TLS deployments, and plan post-quantum signatures for firmware and code signing, which have longer tails than web traffic. Then ask suppliers for test evidence rather than a "PQC ready" slide. A 3B-active open model that runs in 24GB means a Nairobi team can check those claims locally instead of trusting them.

## References

- Guardian, "No longer a drill: OpenAI, Anthropic and Microsoft call for urgent switch to advanced encryption" — https://www.theguardian.com/technology/2026/dec/03/microsoft-google-apple-anthropic-open-ai-joint-statement-urge-to-switch-to-advanced-encryption
- Fortune, "Anthropic and OpenAI speed up plans for new security to 2027" — https://fortune.com/2026/12/05/anthropic-openai-post-quantum-cryptography-security-2027-nsa-cryptographic-research/
- TNW, "DeepSeek may stop releasing its most powerful AI models as open weights" — https://thenextweb.com/news/deepseek-open-weights-safety-policy-frontier-models
- Reuters, "China's DeepSeek sets limits on open-source models as global AI safety fears mount" — https://www.reuters.com/legal/litigation/chinas-deepseek-sets-limits-open-source-models-global-ai-safety-fears-mount-2026-12-03/
- European Commission, "Regulatory framework for AI" — https://digital-strategy.ec.europa.eu/en/policies/regulatory-framework-ai
- Innovation Village, "AI Africa Intelligence, 26 November to 3 December 2026" — https://innovation-village.com/ai-africa-intelligence-november-26-december-3-2026-vol-32/
- The National, "UAE-US AI campus completes two buildings for first 200 megawatts" — https://www.thenationalnews.com/future/technology/2026/12/08/uaeus-ai-campus-completes-two-buildings-for-first-200-megawatts/

## Related posts

- [What the EU-Kenya data adequacy decision unlocks](/posts/eu-kenya-data-adequacy-ai-factories/)
- [The padding tax, priced by batch shape](/posts/padding-tax-batch-shape/)
- [Five sizes of Wolof, one release note](/posts/wolof-five-sizes-orange-release/)
