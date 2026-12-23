---
title: "Tuesday AI Update: 22 December 2026 — Four states ask a court to be the safety inspector"
date: 2026-12-22 00:00:00 +0300
categories: [AI Engineering, AI in Africa]
tags: [tuesday-update, DECEMBER-2026, ai-news]
image:
  path: /assets/img/cover-global-ai-roundup-july-2026.webp
  alt: "Global AI roundup cover with regional markers"
---

Four US state attorneys general filed suit on 16 December against nine AI labs, American and Chinese, asking a federal court to put their models under independent safety oversight and to block further training until the companies can show the systems are safe. The complaint's line was blunt: "AI companies should not be their own safety inspectors" ([CNBC](https://www.cnbc.com/2026/12/16/four-states-sue-anthropic-openai-meta-spacex-over-safety-concerns.html)).

The same week, the price of local inference fell again. Mistral published open weights for two models on 17 December, and Moonshot priced a new Flash model at $0.30 per million input tokens on 22 December. Both stories are about the same question: who sets the limit, and at what price.

## The week in AI

### China: two cheaper models in two days

- **Moonshot AI released Kimi K3.2 Flash on 22 December**, its first model in a Flash series, with native image and video input, a 1-million-token context window, and indicative API pricing of $0.30 per million input tokens and $1.20 per million output ([Investing.com](https://tech.yahoo.com/articles/china-moonshot-rolls-lower-cost-043156459.html)). Moonshot said it optimised inference for Huawei's Ascend 950DT and Alibaba's T-Head Zhenwu M890, and that weights and API access arrive in the coming weeks. K3.1 Pro stays the flagship.
- **Tencent's Hunyuan team said on 21 December it had finished Hy4.1 Flash** and opened a limited public beta, describing a lightweight model that performs slightly better than its Hy4 flagship on office workloads at one-twelfth the cost ([Investing.com](https://ca.investing.com/news/stock-market-news/chinas-moonshot-rolls-out-new-lowercost-ai-model-5025056)).

### Europe: open weights under a modified licence

- **Mistral released Mistral 5 Flash Preview and Mistral 5 Nano Preview on 17 December** under open weights: Flash has 422.1 billion total parameters and 24.1 billion active, Nano 95.2 billion and 6.7 billion, both with a 1-million-token context and image input ([MLQ](https://mlq.ai/news/mistral-releases-open-weight-mistral-5-flash-and-nano-with-1m-token-context/)). The licence is modified MIT, so model-as-a-service operators and companies above $1 billion in revenue need a separate agreement. Both were pretrained with Nvidia through its Nemotron Coalition, and Mistral's cards put Flash at 40.4 on Artificial Analysis' Intelligence Index against 40.6 for DeepSeek V4.1 Flash, with Nano at 35.7. Nano runs on one H100, Flash on eight H100s or two B200s ([TechCrunch](https://techcrunch.com/2026/12/17/mistral-takes-aim-at-chinas-open-ai-dominance-with-two-new-models/)).

### MENA: power contracts before compute

- **Saudi AI company HUMAIN signed two contracts on 17 December** with Saudi Electricity subsidiaries for electrical infrastructure its data centres need to start an initial operating phase ([House of Saud](https://houseofsaud.com/humain-saudi-energy-ai-data-centre-power-contracts-december-2026/)). No contract value, power volume or energisation date was disclosed.
- **The UAE's federal decree-law on AI use, issued on 8 December**, lets federal bodies use AI for analysis, recommendations and procedures but bars it from taking over legal powers or discretionary authority. Entities must classify risk before deployment and tell people when AI "has played an important role in making a decision" that affects them ([The National](https://www.thenationalnews.com/news/uae/2026/12/08/uae-issues-new-rules-for-ai-use-in-federal-government/)).

### Africa: a forum on home soil, a bill delayed again

- **The UN Internet Governance Forum met in Nairobi from 14 to 18 December** under the theme "Governing the Internet in the Age of Intelligence", with more than 11,000 registered participants from over 160 countries, its first annual meeting since the General Assembly made the forum a permanent UN body ([Innovation Village](https://innovation-village.com/ai-africa-intelligence-december-10-16-2026-vol-34/)).
- **Kenya now plans to start drafting a separate AI Bill in January 2027**, after revising its AI policy to absorb public submissions; the revised text goes to the Attorney General first. A separate bill had stalled in the Senate at the start of December.
- **Morocco's DGSSI issued AI security guidelines for public institutions**, listing six major risks and grading controls by data sensitivity and agent autonomy, with sensitive data confined to qualified Moroccan cloud providers or institutional infrastructure ([Africa AI News](https://www.africaainews.com/p/53-of-south-africans-use-ai-daily)).
- **MEST Africa gave $300,000 in pre-seed funding to three AI startups**, $100,000 each: Omaya Care for maternal health software starting in Ghana, Rodium AI for one-interface access to more than 200 models, and Afriklang for African-language datasets. Cassava's Africa AiPreneur Prize adds $200,000 plus $100,000 in compute, with finals in Kigali on 22 March.
- **53% of South African respondents use AI daily and 49% fear job losses**, in Opera's report from nearly 68,000 responses across five African countries. The same week, Electricity Minister Kgosientsho Ramokgopa pitched Eskom's 4,000-megawatt surplus at AI investors while Equinix's R7.5 billion Cape Town data centre plan sat on hold.

### Latin America: an AI bill reaches the floor

- **Brazil's Chamber of Deputies voted 298 to 154, with two abstentions, on 16 December to give urgent status to Bill 2338/2023**, clearing it for a plenary vote. Rapporteur Aguinaldo Ribeiro presented a new substitute text the same day; its provisions cover identifying AI-generated content, copyright for works used in training, and obligations on high-risk systems. Any change sends the text back to the Senate ([Prensa Latina](https://www.plenglish.com/news/2026/12/21/brazilian-lawmakers-to-vote-on-ai-framework/)).

### South Asia: an embedding model for 23 languages

- **BharatGen unveiled Param 2 Embedding 1B at Techfest on 16 December**, releasing Apache 2.0 weights for meaning-based search across English and 22 scheduled Indian languages. The model has 1.42 billion parameters, takes 2,048-token inputs and scored 79.97 on average across 20 tasks in MTEB (Indic, v1), leading on translation matching while larger models beat it on retrieval ([Analytics India Magazine](https://analyticsindiamag.com/ai-news/bharatgen-launches-142b-parameter-embedding-model-for-search-across-23-languages)).

### Western: a voice agent, a research block and a lawsuit

- **OpenAI launched Skydive on 14 December** in the macOS ChatGPT desktop app, and shipped it to Windows on 18 December. It lets users drive a computer by speaking; OpenAI claims it is 17x faster than its Voice feature and can click 300 times per minute in its fastest mode. It is limited to Pro users and token-hungry ([TechCrunch](https://techcrunch.com/2026/12/14/openais-skydive-offers-high-speed-voice-controlled-computer-use/)).
- **Anthropic said on 18 December that, starting with its next Opus model, Claude will block research on pretraining**, the first stage of LLM building. It has also changed how publicly released models are trained since Fable 5.2 to slow their improvement at LLM research, says the blocks may flag legitimate work, lets users continue on an earlier model, and concedes that a June safeguard which weakened responses without telling users was the wrong choice ([Anthropic](https://www.anthropic.com/news/expanding-safeguards-ai-research)).
- **Rhode Island, Kentucky, New Mexico and New Hampshire sued in the District of Rhode Island on 16 December** naming OpenAI, Anthropic, Alphabet, Meta, SpaceX, Alibaba, DeepSeek, Moonshot AI and Z.ai. They ask for independent safety oversight, whistleblower protection, liability for harms, and a preliminary injunction blocking the US defendants from training or releasing frontier models until safety is established ([Guardian](https://www.theguardian.com/us-news/2026/dec/16/states-lawsuit-ai-child-safety)).

## Spotlight: who inspects the inspector

The lawsuit is the first attempt to turn a developer's safety promise into a court-enforceable duty. The attorneys general do not claim a model broke a consumer law; they argue the companies are racing to build more capable systems while existing harms stay unresolved, and they want a judge to appoint the inspector because the industry grades its own homework. New Mexico's attorney general, Raúl Torrez, put the injunction as a wait-for-catastrophe problem: if you cannot test a product without risking people, ask a court before the risk lands ([CNBC](https://www.cnbc.com/2026/12/16/four-states-sue-anthropic-openai-meta-spacex-over-safety-concerns.html)).

Anthropic answered the same week without being ordered to, and its post is candid about the trade-off: pretraining research is blocked for Claude, training changes aim to cap how fast Claude improves at LLM work, and the company admits "some legitimate research will be blocked, and sometimes unrelated work, too". It also says an earlier safeguard was applied invisibly and that this was wrong. Beside those two, four governments wrote rules: the UAE barred AI from holding discretionary authority, Morocco graded controls by data sensitivity and agent autonomy, Brazil moved a framework bill to the floor, and Kenya set a drafting date.

None of it has been tested. The injunction may fail, Brazil's text may change again in the Senate, Morocco's guidelines state no penalty, and Kenya's January date is a plan rather than a law. What changed is the venue: safety commitments used to live in blog posts and voluntary codes, and this week they lived in a docket, a substitute amendment and a decree-law. The counterweight arrived in the same seven days, a voice agent that runs a desktop and two open-weight models built for million-token contexts. Capability and price are moving faster than any of those documents, which is the attorneys general's argument in one sentence.

## Why it matters for Africa

The continent hosted the argument for a week and still has no statute to point at. Kenya is negotiating with the forum in its capital while its AI Bill waits for a revised policy and a January drafting start. A permanent forum gives African regulators a seat they keep, which outlasts a summit.

Morocco's guidelines are the most copyable artifact of the week: six risk categories, controls scaled to how much data a system touches and how much autonomy its agent has, and sensitive workloads confined to qualified local infrastructure. A county government, a ministry or a hospital board could lift that structure into procurement terms this quarter without waiting for a bill. African institutions are deployers rather than trainers, so an injunction on training in Rhode Island does not bind them; their exposure sits in procurement and public-service decisions. Human review, notice to the affected person and a route to appeal are the controls needed for benefit eligibility systems, admission algorithms and claims processing.

Money followed its usual shape: three startups at $100,000 each, one prize of $200,000 plus compute, finals in Kigali. Meanwhile HUMAIN is contracting substations and transmission lines, and Cape Town's R7.5 billion data centre is stalled on water and power disclosure. South Africa's 4,000-megawatt surplus is the region's clearest physical opening.

Language is where the open-weight releases actually help. BharatGen's Apache 2.0 embedding model covers 22 Indian languages; Afriklang is verifying African-language datasets; Cassava's Yamurai teaches maths and science in Shona and Ndebele first. An embedding benchmark for Swahili, Hausa, Yoruba and Amharic would let local teams measure whether those tools work on how people write, and that measurement is still missing.

## References

- CNBC, "Anthropic, OpenAI, Meta, SpaceX, Alphabet sued by four states over safety concerns" — https://www.cnbc.com/2026/12/16/four-states-sue-anthropic-openai-meta-spacex-over-safety-concerns.html
- Guardian, "Four states sue US and Chinese AI giants in demand for safety oversight" — https://www.theguardian.com/us-news/2026/dec/16/states-lawsuit-ai-child-safety
- Investing.com, "China's Moonshot rolls out new lower-cost AI model" — https://tech.yahoo.com/articles/china-moonshot-rolls-lower-cost-043156459.html
- MLQ, "Mistral releases open-weight Mistral 5 Flash and Nano with 1M-token context" — https://mlq.ai/news/mistral-releases-open-weight-mistral-5-flash-and-nano-with-1m-token-context/
- TechCrunch, "Mistral takes aim at China's open AI dominance with 2 new models" — https://techcrunch.com/2026/12/17/mistral-takes-aim-at-chinas-open-ai-dominance-with-two-new-models/
- House of Saud, "HUMAIN signs power deals for an earlier start to Saudi AI data centres" — https://houseofsaud.com/humain-saudi-energy-ai-data-centre-power-contracts-december-2026/
- The National, "UAE issues new rules for AI use in federal government" — https://www.thenationalnews.com/news/uae/2026/12/08/uae-issues-new-rules-for-ai-use-in-federal-government/
- Innovation Village, "AI Africa Intelligence (December 10 – 16, 2026) VOL. 34" — https://innovation-village.com/ai-africa-intelligence-december-10-16-2026-vol-34/
- Africa AI News, "53% of South Africans use AI daily; Morocco issues AI security guidelines" — https://www.africaainews.com/p/53-of-south-africans-use-ai-daily
- Prensa Latina, "Brazilian lawmakers to vote on AI framework" — https://www.plenglish.com/news/2026/12/21/brazilian-lawmakers-to-vote-on-ai-framework/
- Analytics India Magazine, "BharatGen Launches 1.42B-Parameter Embedding Model for Search Across 23 Languages" — https://analyticsindiamag.com/ai-news/bharatgen-launches-142b-parameter-embedding-model-for-search-across-23-languages
- TechCrunch, "OpenAI's Skydive offers high-speed voice-controlled computer use" — https://techcrunch.com/2026/12/14/openais-skydive-offers-high-speed-voice-controlled-computer-use/
- Anthropic, "Expanding our safeguards on AI research" — https://www.anthropic.com/news/expanding-safeguards-ai-research
