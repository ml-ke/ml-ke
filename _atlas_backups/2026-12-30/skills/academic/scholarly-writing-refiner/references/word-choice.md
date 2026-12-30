# Word choice, precision, redundancy, hedging

## 1. Colloquial → academic

| Colloquial | Academic | Note |
|---|---|---|
| a lot of | numerous / a substantial number of / considerable | match what is counted |
| get | obtain / acquire / achieve / attain | choose by collocation |
| show | demonstrate / indicate / reveal / illustrate | *demonstrate* = proof; *indicate* = suggestion |
| big / huge | substantial / significant / considerable | |
| thing | factor / aspect / element / component | |
| good | effective / favourable / advantageous / robust | *robust* only for stability claims |
| bad | adverse / detrimental / suboptimal / inferior | |
| use | employ / adopt / utilize / apply | *utilize* is not "better than" *use*; default to *use* |
| about | approximately (numbers) / regarding (topic) | |
| try | attempt / test / evaluate | |
| look at | examine / investigate / analyse | |
| find out | determine / identify / establish | |
| go up / down | increase / decrease / rise / decline | |
| point out | highlight / note / emphasise | |
| deal with | address / mitigate / account for | |
| make sure | ensure / verify | |
| kind of / sort of | somewhat / partially / to some extent | |
| start / end | begin / conclude | |
| help | facilitate / enable / support | |
| need | require / necessitate | |
| can | is able to / has the potential to | **do not over-substitute** — "can" is fine |
| but | however / although (sentence internally) | "but" is acceptable; avoid starting every sentence with it |
| so | therefore / thus / consequently | |

## 2. Vague → precise

| Vague | Precise |
|---|---|
| very good results | a 12% accuracy gain (p = 0.003) / statistically significant improvement |
| some researchers | Chen et al. (2023); Li et al. (2024) |
| recently | since 2020 / in the past five years |
| a few | three (n = 3) |
| it is known that | prior work has established (citation) |
| this is important | this matters for X because Y |
| significantly better | better by 4.2 points (and only claim *significance* with a test) |
| many studies | systematic reviews report N studies (citation) |
| high accuracy | 93.4% on the DemoSet validation split |

Rule: **"significant" is a statistical claim.** If no test was run, use "substantial", "notable", or give the effect size.

## 3. Redundancy

| Redundant | Concise |
|---|---|
| in order to | to |
| due to the fact that | because / since |
| at the present time | currently |
| it is worth noting that | notably / (delete, state the point) |
| it should be pointed out that | (state it) |
| a total of 50 samples | 50 samples |
| the vast majority of | most |
| in the event that | if |
| has the ability to | can |
| on a daily basis | daily |
| in close proximity to | near |
| take into consideration | consider |
| is in agreement with | agrees with |
| serves the function of | functions as |
| we would like to note that | we note |
| first and foremost | first |
| end result / final outcome | result / outcome |
| each and every | each |
| new innovation | innovation |
| completely eliminate | eliminate |
| future prospects | prospects |

## 4. Hedging calibration

| Field | Strength | Examples |
|---|---|---|
| Medicine / biology | strong for own data, cautious for mechanism | "reduced mortality by 12% (p<0.01)"; "may mediate" |
| Social sciences | heavy hedging is expected | "suggests", "is consistent with", "may indicate" |
| Physics / maths | assertive within proven scope | "we prove", "it follows that" |
| Computer science | assertive for own results, hedged for generalisation | "our method outperforms X on Y"; "this may not generalise to Z" |
| Engineering | results-forward | "the system achieves", "the design satisfies" |

Over-hedging markers to cut when the field does not require them: "it could possibly be argued that",
"to some extent", "it seems that", "might potentially". Under-hedging markers to add when a claim
outruns the design: "on this dataset", "for the settings tested", "correlational, not causal".

## 5. Verb choice for reporting prior work

| Verb | Implies |
|---|---|
| showed / demonstrated | they proved it |
| reported / found | they observed it |
| argued / claimed | they asserted it (often contested) |
| proposed / introduced | they are the origin |
| suggested / indicated | weaker, partial support |
| established | now accepted |
| assumed / posited | untested premise |

Do not write "X failed to…" about prior work unless the paper itself reports the failure; use
"X does not address…" or "X is limited to…".
