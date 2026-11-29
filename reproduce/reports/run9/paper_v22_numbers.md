# Run 9 numbers in paper v22 (generated)

| Where in the paper | Printed | Source |
|---|---|---|
| Table 6 D2 | / Cryptic ids vs readable names / −82.7 / −87.0 / +4.3 [−2.4, +11.1] / −0.4; −0.9 / | run9_open_vs_closed.csv (open_pts, closed_pts, diff_*); run9_adjusted.csv (covariate=headroom, without_ceiling False/True, shift_open_minus_closed) |
| Table 6 D3 | / Three wrong labels vs three correct (display) / −49.5 / −56.8 / +7.3 [+2.7, +11.9] / +12.5; +12.1 / | run9_open_vs_closed.csv (open_pts, closed_pts, diff_*); run9_adjusted.csv (covariate=headroom, without_ceiling False/True, shift_open_minus_closed) |
| Table 6 D4 | / One rival vs distinct rivals / −13.8 / −11.8 / −1.9 [−3.9, +0.1] / −2.2; +0.8 / | run9_open_vs_closed.csv (open_pts, closed_pts, diff_*); run9_adjusted.csv (covariate=headroom, without_ceiling False/True, shift_open_minus_closed) |
| Table 6 D1 | / Retrieved examples vs bare call / +7.7 / +9.5 / −1.8 [−5.2, +1.6] / −1.7; −2.3 / | run9_open_vs_closed.csv (open_pts, closed_pts, diff_*); run9_adjusted.csv (covariate=headroom, without_ceiling False/True, shift_open_minus_closed) |
| Table 6 D5 | / 30% confusable pool noise vs clean pool / −7.0 / −7.7 / +0.7 [−1.1, +2.5] / +1.3; +1.8 / | run9_open_vs_closed.csv (open_pts, closed_pts, diff_*); run9_adjusted.csv (covariate=headroom, without_ceiling False/True, shift_open_minus_closed) |
| Table 6 N1 | / Descriptions on readable names vs names / +2.3 / +7.1 / −4.8 [−8.1, −1.4] / −4.0; −3.7 / | run9_open_vs_closed.csv (open_pts, closed_pts, diff_*); run9_adjusted.csv (covariate=headroom, without_ceiling False/True, shift_open_minus_closed) |
| Table 6 N2 | / True class shares stated vs none / +1.1 / +0.6 / +0.5 [−1.1, +2.1] / −1.0; −0.9 / | run9_open_vs_closed.csv (open_pts, closed_pts, diff_*); run9_adjusted.csv (covariate=headroom, without_ceiling False/True, shift_open_minus_closed) |
| Table 6 N3 | / Persona and politeness vs bare call / +0.4 / +0.8 / −0.4 [−1.2, +0.3] / −0.3; −0.3 / | run9_open_vs_closed.csv (open_pts, closed_pts, diff_*); run9_adjusted.csv (covariate=headroom, without_ceiling False/True, shift_open_minus_closed) |
| Section 7, abstract: rank correlation | 0.98 [0.93, 1.00]; without D2, D3 0.94 [0.83, 1.00] | run9_rank.json |
| Section 7: smallest Holm p | 0.080 | run9_open_vs_closed.csv diff_p_holm (D3) |
| Section 7: any Holm rejection | False | run9_open_vs_closed.csv diff_reject_holm |
| Section 7: pooled bare gap | −2.2 [−6.2, +1.9] | run9_bare_gap.csv pooled row |
| Section 7: headroom slope D1 | 0.75 | run9_adjusted.csv headroom, all, slope_per_cov_unit |
| Section 7: headroom slope N1 | 0.56 | run9_adjusted.csv headroom, all, slope_per_cov_unit |
| Section 7: headroom slope D3 | -2.42 | run9_adjusted.csv headroom, all, slope_per_cov_unit |
| Section 7: N1 matched shift (without ScotLease = False) | −4.0 [−5.9, −2.0] | run9_adjusted.csv N1 headroom (the paper states it as closed gains more: the sign flipped) |
| Section 7: N1 matched shift (without ScotLease = True) | −3.7 [−6.5, −0.9] | run9_adjusted.csv N1 headroom (the paper states it as closed gains more: the sign flipped) |
| Section 7: OpsDeck vs MetaTool N1 | +23.8 vs +8.4; raw gap +15.4, remaining +13.2 [+1.7, +24.6] | run9_tools_decomposition.csv N1 |
| Section 7 caveat: ScotLease bare | 99.7% | run9_effects.csv scotlease25 BARE |
| Section 4.1 / Tables 2, 4: names metatool E1 | −10.7 [−17.7, −3.9]; treatment 63.9%, control 74.6% | run9_names_experiment.csv |
| Section 4.1 / Tables 2, 4: names metatool E2 | +10.7 [+4.0, +17.2]; treatment 85.2%, control 74.6% | run9_names_experiment.csv |
| Section 4.1 / Tables 2, 4: names metatool E3 | −1.5 [−4.3, +1.2]; treatment 74.6%, control 76.1% | run9_names_experiment.csv |
| Section 4.1 / Tables 2, 4: names metatool E4 | −0.8 [−2.6, +1.1]; treatment 83.7%, control 84.5% | run9_names_experiment.csv |
| Section 4.1 / Tables 2, 4: names opsdeck24 E1 | −1.5 [−7.0, +3.9]; treatment 72.1%, control 73.6% | run9_names_experiment.csv |
| Section 4.1 / Tables 2, 4: names opsdeck24 E2 | +23.8 [+13.0, +34.5]; treatment 96.8%, control 73.0% | run9_names_experiment.csv |
| Section 4.1 / Tables 2, 4: names opsdeck24 E5 | −68.3 [−80.6, −56.0]; treatment 5.0%, control 73.3% | run9_names_experiment.csv |
| Section 4.1 / Tables 2, 4: names opsdeck24 E4 | 0.0 [−1.5, +1.5]; treatment 93.3%, control 93.3% | run9_names_experiment.csv |
| Section 4.1 / Table 2: OpsDeck ids alone accuracy | 2.1% | run9_effects.csv opsdeck24 D2 treat_acc |
| Section 4.1 / Table 7: N1 clinc_v | −1.0 | run9_effects.csv N1 |
| Section 4.1 / Table 7: N1 ledgar | −0.4 | run9_effects.csv N1 |
| Section 4.1 / Table 7: N1 metatool | +8.4 | run9_effects.csv N1 |
| Section 4.1 / Table 7: N1 opsdeck24 | +23.8 | run9_effects.csv N1 |

### Table 6 (Section 7)

| Technique | Open | Closed | Open − closed [90% CI] | Matched headroom: all; no ScotLease |
|---|---|---|---|---|
| Cryptic ids vs readable names | −82.7 | −87.0 | +4.3 [−2.4, +11.1] | −0.4; −0.9 |
| Three wrong labels vs three correct (display) | −49.5 | −56.8 | +7.3 [+2.7, +11.9] | +12.5; +12.1 |
| One rival vs distinct rivals | −13.8 | −11.8 | −1.9 [−3.9, +0.1] | −2.2; +0.8 |
| Retrieved examples vs bare call | +7.7 | +9.5 | −1.8 [−5.2, +1.6] | −1.7; −2.3 |
| 30% confusable pool noise vs clean pool | −7.0 | −7.7 | +0.7 [−1.1, +2.5] | +1.3; +1.8 |
| Descriptions on readable names vs names | +2.3 | +7.1 | −4.8 [−8.1, −1.4] | −4.0; −3.7 |
| True class shares stated vs none | +1.1 | +0.6 | +0.5 [−1.1, +2.1] | −1.0; −0.9 |
| Persona and politeness vs bare call | +0.4 | +0.8 | −0.4 [−1.2, +0.3] | −0.3; −0.3 |

### Table Y.2 (per dataset, points)

| Dataset | D2 | D3 | D4 | D1 | D5 | N1 | N2 | N3 | Bare (%) |
|---|---|---|---|---|---|---|---|---|---|
| CLINC150 | −91.8 | −55.3 | −23.9 | +6.4 | −8.5 | −1.0 | −1.3 | −0.1 | 92.6 |
| LEDGAR | −88.1 | −24.6 | −5.0 | +3.3 | −3.7 | −0.4 | −0.4 | +0.1 | 91.4 |
| MetaTool | −68.3 | −68.7 | −12.4 | +13.4 | −8.9 | +8.4 | +5.0 | +1.1 | 76.1 |
| KitchenOps-80 | −88.5 | −70.9 | −19.7 | +10.1 | −8.3 | +3.7 | +2.1 | +2.4 | 88.5 |
| OpsDeck-24 | −72.5 | −99.2 | −6.1 | +23.1 | −15.8 | +23.8 | −2.0 | n/a | 72.1 |
| ScotLease-25 | −98.0 | −31.7 | −5.3 | +0.1 | −2.2 | −0.9 | 0.0 | 0.0 | 99.7 |
| BeamDesk-14 | −89.1 | −25.4 | −16.3 | +4.6 | −4.4 | +1.9 | +2.1 | 0.0 | 95.0 |

### Table Y.3 (matched pairs: open minus its private mirror)

| Technique | CLINC150 − KitchenOps | MetaTool − OpsDeck | LEDGAR − ScotLease |
|---|---|---|---|
| D2 | −3.3 [−8.0, +1.3] | +4.2 [−13.9, +22.4] | +9.9 [+0.2, +19.7] |
| D3 | +15.6 [+10.1, +21.1] | +30.5 [+22.7, +38.7] | +7.0 [−4.2, +17.7] |
| D4 | −4.2 [−7.3, −1.1] | −6.3 [−10.6, −1.9] | +0.3 [−4.0, +4.4] |
| D1 | −3.7 [−7.6, +0.2] | −9.7 [−21.6, +2.0] | +3.2 [+0.5, +6.1] |
| D5 | −0.2 [−2.8, +2.4] | +6.9 [+2.1, +11.8] | −1.4 [−4.1, +1.3] |
| N1 | −4.7 [−7.7, −1.7] | −15.4 [−27.2, −3.2] | +0.5 [−1.1, +2.2] |
| N2 | −3.4 [−5.3, −1.6] | +7.0 [+2.1, +12.1] | −0.4 [−1.2, +0.4] |
| N3 | −2.5 [−4.7, −0.2] | n/a | +0.1 [−0.5, +0.7] |
| Bare-call accuracy | +4.1 [+0.1, +8.0] | +3.9 [−8.6, +16.5] | −8.4 [−13.9, −2.9] |

### Table Y.4 (exploratory: open − closed shift at matched difficulty)

| Technique | Headroom, all [90% HKSJ] | Headroom, no ScotLease | Log-odds, all | Log-odds, no ScotLease | Slope per point of headroom |
|---|---|---|---|---|---|
| D2 | −0.4 [−4.1, +3.2] | −0.9 [−6.6, +4.9] | −1.8 [−13.4, +9.7] | −0.5 [−10.6, +9.6] | +0.97 |
| D3 | +12.5 [−14.5, +39.4] | +12.1 [−24.6, +48.8] | +20.1 [−18.1, +58.4] | +14.6 [−18.5, +47.6] | −2.42 |
| D4 | −2.2 [−17.1, +12.6] | +0.8 [−15.4, +17.0] | −1.2 [−16.8, +14.4] | +0.4 [−16.0, +16.8] | +0.14 |
| D1 | −1.7 [−5.3, +1.8] | −2.3 [−6.5, +1.8] | −3.5 [−10.3, +3.3] | −3.0 [−7.6, +1.5] | +0.75 |
| D5 | +1.3 [−3.1, +5.6] | +1.8 [−3.8, +7.4] | +2.6 [−2.8, +7.9] | +2.1 [−3.6, +7.8] | −0.39 |
| N1 | −4.0 [−5.9, −2.0] | −3.7 [−6.5, −0.9] | −4.9 [−12.7, +2.9] | −4.4 [−9.8, +1.1] | +0.56 |
| N2 | −1.0 [−4.8, +2.8] | −0.9 [−6.5, +4.8] | −1.1 [−5.5, +3.3] | −1.0 [−6.6, +4.7] | +0.11 |
| N3 | −0.3 [−1.2, +0.5] | −0.3 [−1.4, +0.8] | −0.4 [−2.2, +1.4] | −0.5 [−1.4, +0.4] | +0.06 |

### Table Y.5 (OpsDeck-24 vs MetaTool at matched headroom)

| Technique | OpsDeck | MetaTool | Raw gap | Explained by headroom | Remaining [90%] |
|---|---|---|---|---|---|
| D2 | −72.5 | −68.3 | −4.2 | +3.8 | −8.0 [−25.7, +9.6] |
| D3 | −99.2 | −68.7 | −30.5 | −9.5 | −21.0 [−29.8, −12.2] |
| D4 | −6.1 | −12.4 | +6.3 | +0.5 | +5.7 [+0.8, +10.7] |
| D1 | +23.1 | +13.4 | +9.7 | +2.9 | +6.7 [−4.5, +18.0] |
| D5 | −15.8 | −8.9 | −6.9 | −1.5 | −5.4 [−10.1, −0.8] |
| N1 | +23.8 | +8.4 | +15.4 | +2.2 | +13.2 [+1.7, +24.6] |
| N2 | −2.0 | +5.0 | −7.0 | +0.4 | −7.5 [−12.1, −2.8] |

### Table Y.6 (names experiment)

| Dataset | Contrast | Effect [90% CI] | Accuracy: treatment; control | Items |
|---|---|---|---|---|
| MetaTool | E1: One-word vs two-word names | −10.7 [−17.7, −3.9] | 63.9%; 74.6% | 399 |
| MetaTool | E2: Two-word + description vs two-word | +10.7 [+4.0, +17.2] | 85.2%; 74.6% | 399 |
| MetaTool | E3: Two-word vs original names | −1.5 [−4.3, +1.2] | 74.6%; 76.1% | 399 |
| MetaTool | E4: Ids + description vs names + description | −0.8 [−2.6, +1.1] | 83.7%; 84.5% | 399 |
| OpsDeck-24 | E1: One-word (function word) vs two-word names | −1.5 [−7.0, +3.9] | 72.1%; 73.6% | 197 |
| OpsDeck-24 | E2: Two-word + description vs two-word | +23.8 [+13.0, +34.5] | 96.8%; 73.0% | 185 |
| OpsDeck-24 | E5: One-word (brand word) vs two-word names | −68.3 [−80.6, −56.0] | 5.0%; 73.3% | 221 |
| OpsDeck-24 | E4: Ids + description vs names + description | 0.0 [−1.5, +1.5] | 93.3%; 93.3% | 209 |

### Table Y.1 QC columns (from the private qc_report.json; aggregates only)

* beamdesk14: generated 3,135, kept 3,108, validator agreement 98.5%, final agreement 99.5%, duplicates 0.8%, open twins dropped 0, max cosine to open data p99 0.19, words median 105
* kitchen80: generated 12,263, kept 11,483, validator agreement 95.6%, final agreement 98.0%, duplicates 5.3%, open twins dropped 6, max cosine to open data p99 0.53, words median 12
* opsdeck24: generated 4,661, kept 4,606, validator agreement 94.4%, final agreement 97.5%, duplicates 0.4%, open twins dropped 0, max cosine to open data p99 0.34, words median 24
* scotlease25: generated 4,706, kept 4,278, validator agreement 99.7%, final agreement 99.9%, duplicates 9.1%, open twins dropped 0, max cosine to open data p99 0.30, words median 88
