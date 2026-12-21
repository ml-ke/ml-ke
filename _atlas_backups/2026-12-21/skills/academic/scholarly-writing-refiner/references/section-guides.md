# Section guides, coherence, sentence structure, field norms

## 1. Section blueprints

### Abstract (150–300 words, per venue)
Background (1–2 sentences) → problem/motivation (1) → method (2–3) → results (1–2, with numbers)
→ conclusion/significance (1). Past tense for work, present for conclusions. No citations, no
undefined abbreviations, no figure/table references. Every sentence after the first should be
deletable only at a cost — if not, it is filler.

### Introduction (funnel)
Broad context → specific problem → existing approaches and their limits → proposed method and
contributions (bulleted, 3–4 max) → paper outline (1 sentence, optional). Each paragraph gets a
topic sentence; prior work is described neutrally, never disparaged. Recurring openings: "In recent
years, X has attracted increasing attention." · "Despite progress, Y remains challenging." ·
"To address this, we propose…"

### Related work
Organise by theme, chronological within a theme. Each group ends with how it relates to *this* paper.
Never a list of summaries; every paragraph carries a comparison or a gap. Transitions: "A closely
related line of work focuses on…" · "In contrast to these approaches, our method…" · "Building on X,
we extend…"

### Methods
Reproducibility is the acceptance test: a competent reader must be able to re-run it. Problem
formulation → overall framework → module details → training/optimisation. Define every symbol at
first use; consistent notation; describe in execution order; state hyperparameters, seeds, splits,
hardware only if it affects reproducibility.

### Results
Setup → main results → ablations → analysis. Describe the trend in prose first, then point at the
table ("Accuracy increases monotonically with depth up to 12 layers (Table 2)"). Do not re-read the
table number by number. Report variance or CIs where the venue expects them.

### Discussion
Interpret significance → compare with prior work → limitations → implications/future work.
Limitations must be specific ("single-site 2017–2025 record; no pre-2017 baseline") not decorative
("our method is not perfect").

### Conclusion
One paragraph, 150–250 words: method → core findings → significance → future work. No new data,
no new citations, not a copy of the abstract.

## 2. Intra-paragraph signposting

| Relation | Signals |
|---|---|
| Addition | furthermore, moreover, additionally, in addition |
| Contrast | however, in contrast, conversely, nevertheless, yet |
| Cause/effect | therefore, consequently, as a result, hence, thus |
| Example | for example, specifically, in particular |
| Emphasis | notably, importantly, indeed |
| Concession | although, while, despite, even though |
| Summary | overall, in summary, taken together |
| Qualification | that said, nonetheless, with the exception of |
| Sequence | first, subsequently, finally |

Two failure modes: **overuse** (every sentence starts with a connective — restructure instead) and
**misuse** ("Furthermore" for contrast, "Therefore" where the premise does not entail the conclusion).

## 3. Inter-paragraph transitions

| Pattern | Opening move |
|---|---|
| Hook | end of paragraph A raises the question paragraph B answers |
| Recap | "Having established X, we now turn to Y." |
| Contrast bridge | "While these methods achieve X, they do not address Y." |
| Topic sentence | "The key advantage of our approach is…" |
| Scope shift | "Beyond accuracy, a second concern is cost." |

## 4. Sentence variety

| Strategy | Before | After |
|---|---|---|
| Participial opener | We use attention and we improve accuracy. | Leveraging attention, we improve accuracy. |
| Inversion | The gain is notable in low-resource settings. | Particularly notable is the gain in low-resource settings. |
| Appositive | The model, which Smith proposed, achieves… | The model, proposed by Smith (2023), achieves… |
| Nominalisation | We improved the model and this led to… | The improvement of the model led to… |
| Parallelism | It is fast. It is accurate. It is scalable. | It is fast, accurate, and scalable. |
| Fronted adverbial | Accuracy improved when we added augmentation. | With data augmentation, accuracy improved. |

## 5. Sentence-structure defects

| Defect | Fix |
|---|---|
| >40-word sentence with three "and"s | split into 2–3, one idea each |
| 4+ consecutive short sentences | merge into one compound sentence |
| "There are many studies that…" | "Many studies…" |
| "It is X that does Y" cleft overuse | "X does Y" |
| Noun pile-up: "deep learning image classification model performance" | "the performance of a deep learning model for image classification" |
| Prepositional tail: "…, with the result that…, in terms of…" | cut and restate directly |

## 6. Field norms

| Field | Register | Watch for |
|---|---|---|
| Computer science | "we" active is normal; verbs like "we run" are accepted | algorithm precision, exact metrics, seeds |
| Medicine / biology | passive dominates; MeSH terminology | randomisation, blinding, CONSORT items |
| Physics | terse, equation-led | derivation rigour, units, "one can show" |
| Social sciences | hedged | causal overreach, sampling description |
| Engineering | results-forward | performance metrics, validation conditions |
| Humanities | argument-forward, first person singular acceptable | source attribution, no data claims |
