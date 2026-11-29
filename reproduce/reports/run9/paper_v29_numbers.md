# Run 9 numbers for paper v29 (generated from the complete Run 9 result files)

| Where in the paper | Printed | Source |
|---|---|---|
| Table 6 D2 | / Cryptic ids vs readable names / −82.7 / −85.6 / +2.9 [−3.7, +9.6] / −1.0; −1.1 / | run9_open_vs_closed.csv (open_pts, closed_pts, diff_*); run9_adjusted.csv (covariate=headroom, without_ceiling False/True, shift_open_minus_closed) |
| Table 6 D3 | / Three wrong labels vs three correct (display) / −49.5 / −56.1 / +6.6 [+2.3, +11.0] / +10.0; +10.0 / | run9_open_vs_closed.csv (open_pts, closed_pts, diff_*); run9_adjusted.csv (covariate=headroom, without_ceiling False/True, shift_open_minus_closed) |
| Table 6 D4 | / One rival vs distinct rivals / −13.8 / −12.5 / −1.2 [−2.8, +0.3] / −1.5; +2.0 / | run9_open_vs_closed.csv (open_pts, closed_pts, diff_*); run9_adjusted.csv (covariate=headroom, without_ceiling False/True, shift_open_minus_closed) |
| Table 6 D1 | / Retrieved examples vs bare call / +7.7 / +10.1 / −2.4 [−6.0, +1.2] / −1.5; −2.0 / | run9_open_vs_closed.csv (open_pts, closed_pts, diff_*); run9_adjusted.csv (covariate=headroom, without_ceiling False/True, shift_open_minus_closed) |
| Table 6 D5 | / 30% confusable pool noise vs clean pool / −7.0 / −7.8 / +0.8 [−0.6, +2.2] / +1.3; +1.6 / | run9_open_vs_closed.csv (open_pts, closed_pts, diff_*); run9_adjusted.csv (covariate=headroom, without_ceiling False/True, shift_open_minus_closed) |
| Table 6 N1 | / Descriptions on readable names vs names / +2.3 / +7.1 / −4.8 [−8.0, −1.5] / −3.3; −2.9 / | run9_open_vs_closed.csv (open_pts, closed_pts, diff_*); run9_adjusted.csv (covariate=headroom, without_ceiling False/True, shift_open_minus_closed) |
| Table 6 N2 | / True class shares stated vs none / +1.1 / +1.5 / −0.4 [−2.2, +1.3] / −1.9; −1.6 / | run9_open_vs_closed.csv (open_pts, closed_pts, diff_*); run9_adjusted.csv (covariate=headroom, without_ceiling False/True, shift_open_minus_closed) |
| Table 6 N3 | / Persona and politeness vs bare call / +0.4 / −0.8 / +1.1 [+0.4, +1.9] / +0.7; +0.7 / | run9_open_vs_closed.csv (open_pts, closed_pts, diff_*); run9_adjusted.csv (covariate=headroom, without_ceiling False/True, shift_open_minus_closed) |
| Section 7, abstract: rank correlation | 1.00 [0.98, 1.00]; without D2, D3 1.00 [0.94, 1.00] | run9_rank.json |
| Section 7: smallest Holm p | 0.075 | run9_open_vs_closed.csv diff_p_holm (D3) |
| Section 7: any Holm rejection | False | run9_open_vs_closed.csv diff_reject_holm |
| Section 7: pooled bare gap | −1.6 [−5.7, +2.5] | run9_bare_gap.csv pooled row |
| Section 7: headroom slope D1 | 0.73 | run9_adjusted.csv headroom, all, slope_per_cov_unit |
| Section 7: headroom slope N1 | 0.55 | run9_adjusted.csv headroom, all, slope_per_cov_unit |
| Section 7: headroom slope D3 | -2.16 | run9_adjusted.csv headroom, all, slope_per_cov_unit |
| Section 7: N1 matched shift (without ScotLease = False) | −3.3 [−6.0, −0.6] | run9_adjusted.csv N1 headroom (the paper states it as closed gains more: the sign flipped) |
| Section 7: N1 matched shift (without ScotLease = True) | −2.9 [−6.3, +0.6] | run9_adjusted.csv N1 headroom (the paper states it as closed gains more: the sign flipped) |
| Section 7: OpsDeck vs MetaTool N1 | +25.0 vs +8.4; raw gap +16.6, remaining +12.9 [+2.0, +23.9] | run9_tools_decomposition.csv N1 |
| Section 7 caveat: ScotLease bare | 99.8% | run9_effects.csv scotlease25 BARE |
| Section 4.1 / Tables 2, 4: names metatool E1 | −10.7 [−17.7, −3.9]; treatment 63.9%, control 74.6% | run9_names_experiment.csv |
| Section 4.1 / Tables 2, 4: names metatool E2 | +10.7 [+4.0, +17.2]; treatment 85.2%, control 74.6% | run9_names_experiment.csv |
| Section 4.1 / Tables 2, 4: names metatool E3 | −1.5 [−4.3, +1.2]; treatment 74.6%, control 76.1% | run9_names_experiment.csv |
| Section 4.1 / Tables 2, 4: names metatool E4 | −0.8 [−2.6, +1.1]; treatment 83.7%, control 84.5% | run9_names_experiment.csv |
| Section 4.1 / Tables 2, 4: names opsdeck24 E1 | +0.4 [−3.4, +4.2]; treatment 69.8%, control 69.4% | run9_names_experiment.csv |
| Section 4.1 / Tables 2, 4: names opsdeck24 E2 | +25.0 [+14.2, +35.8]; treatment 94.4%, control 69.4% | run9_names_experiment.csv |
| Section 4.1 / Tables 2, 4: names opsdeck24 E5 | −63.7 [−74.5, −52.9]; treatment 5.8%, control 69.4% | run9_names_experiment.csv |
| Section 4.1 / Tables 2, 4: names opsdeck24 E4 | 0.0 [−0.4, +0.4]; treatment 94.4%, control 94.4% | run9_names_experiment.csv |
| Section 4.1 / Table 2: OpsDeck ids alone accuracy | 2.8% | run9_effects.csv opsdeck24 D2 treat_acc |
| Section 4.1 / Table 7: N1 clinc_v | −1.0 | run9_effects.csv N1 |
| Section 4.1 / Table 7: N1 ledgar | −0.4 | run9_effects.csv N1 |
| Section 4.1 / Table 7: N1 metatool | +8.4 | run9_effects.csv N1 |
| Section 4.1 / Table 7: N1 opsdeck24 | +25.0 | run9_effects.csv N1 |

### Table 6 (Section 7)

| Technique | Open | Closed | Open − closed [90% CI] | Matched headroom: all; no ScotLease |
|---|---|---|---|---|
| Cryptic ids vs readable names | −82.7 | −85.6 | +2.9 [−3.7, +9.6] | −1.0; −1.1 |
| Three wrong labels vs three correct (display) | −49.5 | −56.1 | +6.6 [+2.3, +11.0] | +10.0; +10.0 |
| One rival vs distinct rivals | −13.8 | −12.5 | −1.2 [−2.8, +0.3] | −1.5; +2.0 |
| Retrieved examples vs bare call | +7.7 | +10.1 | −2.4 [−6.0, +1.2] | −1.5; −2.0 |
| 30% confusable pool noise vs clean pool | −7.0 | −7.8 | +0.8 [−0.6, +2.2] | +1.3; +1.6 |
| Descriptions on readable names vs names | +2.3 | +7.1 | −4.8 [−8.0, −1.5] | −3.3; −2.9 |
| True class shares stated vs none | +1.1 | +1.5 | −0.4 [−2.2, +1.3] | −1.9; −1.6 |
| Persona and politeness vs bare call | +0.4 | −0.8 | +1.1 [+0.4, +1.9] | +0.7; +0.7 |

### Table Y.2 (per dataset, points)

| Dataset | D2 | D3 | D4 | D1 | D5 | N1 | N2 | N3 | Bare (%) |
|---|---|---|---|---|---|---|---|---|---|
| CLINC150 | −91.8 | −55.3 | −23.9 | +6.4 | −8.5 | −1.0 | −1.3 | −0.1 | 92.6 |
| LEDGAR | −88.1 | −24.6 | −5.0 | +3.3 | −3.7 | −0.4 | −0.4 | +0.1 | 91.4 |
| MetaTool | −68.3 | −68.7 | −12.4 | +13.4 | −8.9 | +8.4 | +5.0 | +1.1 | 76.1 |
| KitchenOps-80 | −87.7 | −70.3 | −19.5 | +8.6 | −8.9 | +2.8 | +1.7 | +0.9 | 89.0 |
| OpsDeck-24 | −66.6 | −96.6 | −7.8 | +27.0 | −17.1 | +25.0 | +2.5 | −4.2 | 69.4 |
| ScotLease-25 | −98.1 | −31.5 | −5.1 | +0.1 | −2.3 | −1.0 | −0.1 | −0.2 | 99.8 |
| BeamDesk-14 | −90.2 | −26.1 | −17.7 | +4.7 | −3.0 | +1.6 | +2.0 | +0.5 | 95.0 |

### Table Y.3 (matched pairs: open minus its private mirror)

| Technique | CLINC150 − KitchenOps | MetaTool − OpsDeck | LEDGAR − ScotLease |
|---|---|---|---|
| D2 | −4.2 [−8.5, 0.0] | −1.7 [−19.3, +16.0] | +10.0 [+0.1, +19.9] |
| D3 | +15.0 [+9.9, +20.1] | +27.9 [+20.1, +36.1] | +6.9 [−2.9, +16.2] |
| D4 | −4.4 [−6.6, −2.2] | −4.6 [−7.6, −1.5] | +0.1 [−3.0, +3.1] |
| D1 | −2.2 [−5.4, +1.0] | −13.6 [−26.8, −0.5] | +3.2 [+0.5, +6.1] |
| D5 | +0.4 [−2.1, +2.9] | +8.2 [+4.9, +11.5] | −1.4 [−3.7, +0.8] |
| N1 | −3.8 [−6.2, −1.5] | −16.6 [−28.3, −4.6] | +0.6 [−1.1, +2.4] |
| N2 | −3.0 [−4.5, −1.4] | +2.5 [−3.1, +8.2] | −0.3 [−1.1, +0.5] |
| N3 | −1.0 [−2.2, +0.2] | +5.2 [+2.7, +7.7] | +0.3 [−0.4, +1.0] |
| Bare-call accuracy | +3.6 [+0.1, +7.1] | +6.7 [−6.3, +19.6] | −8.4 [−14.0, −3.0] |

### Table Y.4 (exploratory: open − closed shift at matched difficulty)

| Technique | Headroom, all [90% HKSJ] | Headroom, no ScotLease | Log-odds, all | Log-odds, no ScotLease | Slope per point of headroom |
|---|---|---|---|---|---|
| D2 | −1.0 [−3.7, +1.7] | −1.1 [−5.2, +3.0] | −3.2 [−17.1, +10.7] | −1.3 [−9.8, +7.2] | +1.05 |
| D3 | +10.0 [−16.7, +36.7] | +10.0 [−26.7, +46.6] | +18.6 [−19.4, +56.7] | +12.8 [−20.0, +45.7] | −2.16 |
| D4 | −1.5 [−16.3, +13.3] | +2.0 [−13.5, +17.4] | −0.3 [−15.6, +14.9] | +1.4 [−14.1, +17.0] | +0.11 |
| D1 | −1.5 [−4.8, +1.9] | −2.0 [−6.2, +2.2] | −3.1 [−11.2, +5.0] | −2.8 [−8.5, +3.0] | +0.73 |
| D5 | +1.3 [−3.3, +5.9] | +1.6 [−4.7, +7.9] | +3.1 [−3.5, +9.8] | +2.2 [−4.0, +8.3] | −0.43 |
| N1 | −3.3 [−6.0, −0.6] | −2.9 [−6.3, +0.6] | −4.6 [−13.8, +4.6] | −3.9 [−10.4, +2.7] | +0.55 |
| N2 | −1.9 [−3.8, −0.1] | −1.6 [−4.6, +1.4] | −2.0 [−5.4, +1.5] | −1.6 [−4.8, +1.5] | +0.20 |
| N3 | +0.7 [−1.6, +2.9] | +0.7 [−2.5, +3.8] | +0.6 [−2.0, +3.1] | +0.7 [−2.5, +4.0] | −0.03 |

### Table Y.5 (OpsDeck-24 vs MetaTool at matched headroom)

| Technique | OpsDeck | MetaTool | Raw gap | Explained by headroom | Remaining [90%] |
|---|---|---|---|---|---|
| D2 | −66.6 | −68.3 | +1.7 | +7.0 | −5.3 [−22.3, +11.7] |
| D3 | −96.6 | −68.7 | −27.9 | −14.4 | −13.5 [−23.8, −3.3] |
| D4 | −7.8 | −12.4 | +4.6 | +0.7 | +3.9 [−0.9, +8.6] |
| D1 | +27.0 | +13.4 | +13.6 | +4.9 | +8.7 [−3.3, +20.7] |
| D5 | −17.1 | −8.9 | −8.2 | −2.9 | −5.3 [−8.7, −2.0] |
| N1 | +25.0 | +8.4 | +16.6 | +3.7 | +12.9 [+2.0, +23.9] |
| N2 | +2.5 | +5.0 | −2.5 | +1.3 | −3.8 [−8.9, +1.3] |
| N3 | −4.2 | +1.1 | −5.2 | −0.2 | −5.0 [−7.4, −2.6] |

### Table Y.6 (names experiment)

| Dataset | Contrast | Effect [90% CI] | Accuracy: treatment; control | Items |
|---|---|---|---|---|
| MetaTool | E1: One-word vs two-word names | −10.7 [−17.7, −3.9] | 63.9%; 74.6% | 399 |
| MetaTool | E2: Two-word + description vs two-word | +10.7 [+4.0, +17.2] | 85.2%; 74.6% | 399 |
| MetaTool | E3: Two-word vs original names | −1.5 [−4.3, +1.2] | 74.6%; 76.1% | 399 |
| MetaTool | E4: Ids + description vs names + description | −0.8 [−2.6, +1.1] | 83.7%; 84.5% | 399 |
| OpsDeck-24 | E1: One-word (function word) vs two-word names | +0.4 [−3.4, +4.2] | 69.8%; 69.4% | 1000 |
| OpsDeck-24 | E2: Two-word + description vs two-word | +25.0 [+14.2, +35.8] | 94.4%; 69.4% | 1000 |
| OpsDeck-24 | E5: One-word (brand word) vs two-word names | −63.7 [−74.5, −52.9] | 5.8%; 69.4% | 1000 |
| OpsDeck-24 | E4: Ids + description vs names + description | 0.0 [−0.4, +0.4] | 94.4%; 94.4% | 1000 |

### Table Y.1 QC columns (from the private qc_report.json; aggregates only)

* beamdesk14: generated 3,135, kept 3,108, validator agreement 98.5%, final agreement 99.5%, duplicates 0.8%, open twins dropped 0, max cosine to open data p99 0.19, words median 105
* kitchen80: generated 12,263, kept 11,483, validator agreement 95.6%, final agreement 98.0%, duplicates 5.3%, open twins dropped 6, max cosine to open data p99 0.53, words median 12
* opsdeck24: generated 4,661, kept 4,606, validator agreement 94.4%, final agreement 97.5%, duplicates 0.4%, open twins dropped 0, max cosine to open data p99 0.34, words median 24
* scotlease25: generated 4,706, kept 4,278, validator agreement 99.7%, final agreement 99.9%, duplicates 9.1%, open twins dropped 0, max cosine to open data p99 0.30, words median 88
