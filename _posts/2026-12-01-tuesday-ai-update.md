---
title: "Tuesday AI Update: 1 December 2026 — The traffic and the fence"
date: 2026-12-01 00:00:00 +0300
categories: [AI Engineering, AI in Africa]
tags: [tuesday-update, DECEMBER-2026, ai-news]
image:
  path: /assets/img/cover-global-ai-roundup-july-2026.webp
  alt: "Global AI roundup cover with regional markers"
---

DeepSeek's V4.1-Flash-1017 moved 100 trillion tokens through OpenRouter in the week of 23 to 29 November, up 54% ([Asia Daily](https://asiadaily.org/news/21972/)). In the same seven days, reporting showed a rule Washington introduced this month closing the route Chinese labs used to rent training chips, and Nvidia made location reporting mandatory for foreign cloud customers.

Demand moved toward Chinese weights; the ability to train the next set moved away from Chinese labs.

## The week in AI

### China: a fence, a delay, and a chip-only build

- **The Bureau of Industry and Security moved to close the overseas-rental loophole.** Neoclouds are told they cannot buy Nvidia chips if any capacity will be rented by Chinese companies, and the FT reported Nvidia told suppliers to stop shipping servers to four Southeast Asian countries ([CNBC](https://www.cnbc.com/2026/11/30/us-chip-curbs-china-ai-models.html)). Reuters sources say Z.AI has fallen behind schedule on its next flagship and Moonshot expects longer development cycles. Futurum Group's Nick Patience told CNBC frontier runs take the hit, naming Z.ai's planned 3-trillion-parameter model; smaller open models less so.
- **China Telecom released Xing4.1-Preview**, a 285-billion-parameter sparse mixture of experts, 17 billion active, 45 layers, 1M-token context. The Xingchen AGI Lab trained it on 8,192 Huawei Ascend 910C chips with MindSpore, and published Apache 2.0 weights on 23 November ([MLQ](https://mlq.ai/news/china-telecom-open-sources-a-285b-ai-model-trained-on-8192-huawei-chips/)). The architecture was co-designed for the chip: DeepSeek Sparse Attention, because the 910C stack handles vector work poorly. On China Telecom's own tests it scores 74.5 on SWE-Bench Pro V2 against 88.2 for DeepSeek-V4.1-Flash-1017, and its technical report says a trillion-parameter model is training.
- **The meter ran the other way.** Chinese developers held seven of OpenRouter's top ten and 165.94 trillion tokens, about 65.8% of platform traffic, against 18.27 trillion and 7.3% for three US models. That is 9.08 to one, and the 31st consecutive week Chinese models have led.

### Western: a countersuit and a tracking mandate

- **OpenAI countersued Apple on 27 November** in California federal court, alleging Apple took confidential device plans through a rehired employee and used its power as a shared customer to keep suppliers off OpenAI hardware ([Guardian](https://www.theguardian.com/technology/2026/nov/27/openai-countersues-apple-trade-secrets)). The filing runs to 12 counterclaims; Apple sued in July.
- **Nvidia made Fleet Intelligence mandatory for non-US neocloud providers on 30 November**, a tool that verifies the identity and location of hardware for BIS audits and now covers more than 100,000 datacenter GPUs ([NVIDIA](https://nvidianews.nvidia.com/news/nvidia-announces-expanded-national-security-and-export-controls-compliance-programs)). It also created a chief compliance officer reporting to the CEO and board, plus a chief security officer and a global intelligence VP.
- **Microsoft said six groups, including Salt Typhoon, use ARTEX**, an AI penetration-testing framework that shortens the gap between a known bug and a working exploit ([Boston Report](https://thebostonreport.com/2026/11/30/ai-news-tech-news-weekly-roundup-nov-30)).

### Europe: a browser deal and a stop-work order

- **Mozilla put Mistral Small 4 into Firefox Smart Window on 27 November.** The 119-billion-parameter open-weight model is a recommended option in France, the US and Canada, with the UK and Germany planned ([InfoQ](https://infoq.com/news/2026/11/mozilla-mistral-ai-smart-window/)).
- **Wallonia ordered Google to halt construction at Ecopole near Charleroi.** Inspectors found the structural work finished although the amended permit was refused in August, and 300 workers were told to down tools. A regional official called it a major offence ([Guardian](https://www.theguardian.com/world/2026/nov/27/belgian-authorities-order-google-to-halt-datacentre-construction-over-lack-of-permits)). Google also paused a data center in Virginia the same week ([Fortune](https://fortune.com/2026/11/29/google-belgium-data-center-halt-us-europe-ai-policy/)).

### MENA: a list with twelve names on it

- **The UAE Ministry of Education named 12 AI tools in a parents' guide on 28 November**: Canva, ImagineArt, Suno, Lovable, Perplexity, NotebookLM, Manus AI, Falcon, Claude, Gemini, ChatGPT 5 and Microsoft Copilot ([Gulf News](https://gulfnews.com/uae/education/ministry-of-education-lists-12-ai-tools-for-safe-and-responsible-classroom-use-1.500764221)). The guide warns about inaccurate answers, bias and personal data, and does not state that the tools were vetted.

### Africa: the money shrank, the capacity arrived

- **Disclosed AI investment on the continent fell to about $16M in the first half of 2026**, from at least $170M across 28 startups in 2025, per Launch Base Africa, published 26 November ([Silicon Africa](https://siliconafrica.org/african-ai-funding-ex-big-tech-founders/)). AI-native ventures took under 2% of African startup funding, one company 41% of the AI total, the top five deals 74%, four countries about 97%. Pre-seed rounds of $100,000 to $500,000 fell from 377 in 2021 to 170 in 2025.
- **Enza Capital raised $21M for a dedicated Africa AI fund** targeting $60M, cheques from $250,000 to $3M.
- **Cassava's AI Factory has run at full capacity since 1 November**, at about 3 megawatts and just over 2,000 Nvidia GPUs ([Innovation Village](https://innovation-village.com/ai-africa-intelligence-november-19-25-2026-vol-31/)).
- **Safaricom invested Sh10.4 billion in IT infrastructure in the six months to September**, about 29.5% of domestic capital spending, on a generative customer-service assistant and fraud detection it says stops 94% of attempts.

### South America: the input the build-out eats

- **Chilean copper output fell 8.5% in the first nine months of 2026**, per Cochilco, while refined demand grows 1.6% this year and 2% next, per the International Copper Study Group. Cochilco raised its 2027 price forecast to $5.95 a pound from $5.10 ([CNBC](https://www.cnbc.com/2026/11/26/latin-america-copper-energy-ai-investment.html)).

### Russia: a strategy and a drill

- **Putin used the AI Journey conference in Moscow on 26 to 28 November** to order a revised national AI development strategy through 2036 with a separate implementation plan, and Sber showed GigaChat 4 ([DigitalToday](https://www.digitaltoday.co.kr/en/view/133266/russia-declares-ai-technology-independence-chip-controls-data-centre-attacks-variable)). The constraints shared the stage: October drone strikes damaged Yandex and Sber datacenters that ran training supercomputers, and a 24 November directive asked for plans to site datacenters in coal regions.

## Spotlight: what the meter cannot buy

OpenRouter's ledger is the cleanest demand signal the field has, and this week it said something awkward. The busiest model in the world by tokens is Chinese, cheap, and reachable by a Western developer in one line of config. Usage share is not a proxy for capability, but it is a proxy for where the marginal workload goes, and that went to open weights.

The supply side answered. The BIS rule targets the workaround that let Chinese labs train around the export ban: renting Nvidia capacity in Southeast Asian datacenters. Nvidia's package makes the hardware report its own location and puts a compliance chief between CEO and board. The control is no longer where a chip ships. It is where the chip sits and who may touch it.

The way around it is slower. Xing4.1 is trained end to end on Ascend, and its own reported gap to DeepSeek's flagship on agentic coding is 13.7 points: a working model on a constrained stack, and a price tag for the constraint. Patience expects the frontier gap to widen through 2027 until Huawei volume arrives.

For a builder, the practical point is narrower. Weights keep shipping under permissive licences; training capacity gets harder to rent. Inference can be bought from a dozen places, while the ability to make a better model is concentrating.

## Why it matters for Africa

Sixteen million dollars is what disclosed AI investment came to in six months, down from at least $170M in a year, almost all of it in four countries. The capability is free to download; the capital to build on it is not arriving.

Three megawatts is the scale of Africa's flagship AI factory at full use. One Chinese training run used 8,192 accelerators. Compute here is measured in single-digit megawatts: enough to serve customers, not enough to train a frontier model.

Ten point four billion shillings is what one telco spent on infrastructure in six months, on customer service and fraud detection: high-volume, narrow, measurable work. That is the template too. African builders get the most from open weights hosted in-region, fine-tuned on local data, priced in shillings rather than dollars per token.

The binding constraint is not model access. It is power, GPUs, data, and the money to hold all three long enough to matter.

## References

- Asia Daily, "DeepSeek Moves 100 Trillion Tokens in a Week" — https://asiadaily.org/news/21972/
- CNBC, "The U.S. shut a chip loophole. Could China's AI momentum stall?" — https://www.cnbc.com/2026/11/30/us-chip-curbs-china-ai-models.html
- MLQ, "China Telecom open-sources a 285B model trained on 8,192 Huawei chips" — https://mlq.ai/news/china-telecom-open-sources-a-285b-ai-model-trained-on-8192-huawei-chips/
- NVIDIA, "Expanded National Security and Export Controls Compliance Programs" — https://nvidianews.nvidia.com/news/nvidia-announces-expanded-national-security-and-export-controls-compliance-programs
- Silicon Africa, "Ex-Big Tech Founders Win Africa's Scarce AI Funding" — https://siliconafrica.org/african-ai-funding-ex-big-tech-founders/

## Related posts

- [What the EU-Kenya data adequacy decision unlocks](/posts/eu-kenya-data-adequacy-ai-factories/)
- [Five sizes of Wolof, one release note](/posts/wolof-five-sizes-orange-release/)
- [The padding tax, priced by batch shape](/posts/padding-tax-batch-shape/)
