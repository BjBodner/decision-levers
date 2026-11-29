# Run 9: open vs closed datasets on Jev 1.13

## Headline (EXPLORATORY): open − closed at matched difficulty

Bare accuracy differs a lot between datasets (ScotLease-25 is at the ceiling, 99.7%), and helpful effects grow with headroom, so the raw pooled difference is confounded by difficulty. Per technique, a random-effects meta-regression of the per-dataset effect on headroom (100 − bare accuracy) with an open/closed indicator (τ² by moments; HKSJ variance; t on k − 3 df). The shift is open minus closed at the same headroom. Exploratory: added after the provisional results were seen, not pre-registered.

| Technique | Raw open − closed | Shift at matched headroom [90% HKSJ] | the same without ScotLease | Shift at matched bare log-odds | the same without ScotLease | Class-bootstrap 90% (headroom, all) |
|---|---|---|---|---|---|---|
| D1: Retrieved kNN-20 examples vs bare | -2.4 | -1.5 [-4.8, +1.9] (k = 7) | -2.0 [-6.2, +2.2] (k = 6) | -3.1 [-11.2, +5.0] (k = 7) | -2.8 [-8.5, +3.0] (k = 6) | [-5.3, -1.9] |
| D2: Cryptic ids vs readable names | +2.9 | -1.0 [-3.7, +1.7] (k = 7) | -1.1 [-5.2, +3.0] (k = 6) | -3.2 [-17.1, +10.7] (k = 7) | -1.3 [-9.8, +7.2] (k = 6) | [-3.3, +6.0] |
| D3: Three wrong labels vs three correct (display) | +6.6 | +10.0 [-16.7, +36.7] (k = 7) | +10.0 [-26.7, +46.6] (k = 6) | +18.6 [-19.4, +56.7] (k = 7) | +12.8 [-20.0, +45.7] (k = 6) | [+2.4, +19.4] |
| D4: One rival vs distinct rivals (k = 2, 3) | -1.2 | -1.5 [-16.3, +13.3] (k = 7) | +2.0 [-13.5, +17.4] (k = 6) | -0.3 [-15.6, +14.9] (k = 7) | +1.4 [-14.1, +17.0] (k = 6) | [-3.1, +0.1] |
| D5: 30% confusable pool noise vs clean pool | +0.8 | +1.3 [-3.3, +5.9] (k = 7) | +1.6 [-4.7, +7.9] (k = 6) | +3.1 [-3.5, +9.8] (k = 7) | +2.2 [-4.0, +8.3] (k = 6) | [-0.2, +3.2] |
| N1: Descriptions on readable names vs names | -4.8 | -3.3 [-6.0, -0.6] (k = 7) | -2.9 [-6.3, +0.6] (k = 6) | -4.6 [-13.8, +4.6] (k = 7) | -3.9 [-10.4, +2.7] (k = 6) | [-8.7, -3.5] |
| N2: True class shares stated vs none | -0.4 | -1.9 [-3.8, -0.1] (k = 7) | -1.6 [-4.6, +1.4] (k = 6) | -2.0 [-5.4, +1.5] (k = 7) | -1.6 [-4.8, +1.5] (k = 6) | [-2.3, +1.2] |
| N3: Persona and politeness wrappers vs bare | +1.1 | +0.7 [-1.6, +2.9] (k = 7) | +0.7 [-2.5, +3.8] (k = 6) | +0.6 [-2.0, +3.1] (k = 7) | +0.7 [-2.5, +4.0] (k = 6) | [+0.6, +2.0] |

HKSJ intervals carry the between-dataset heterogeneity (with 6 or 7 datasets they are wide); the class bootstrap resamples gold classes within datasets only, so it is narrower and optimistic.

### OpsDeck-24 vs MetaTool (both tool catalogues): how much of the difference remains at matched headroom

| Technique | OpsDeck | MetaTool | Raw OpsDeck − MetaTool | Explained by headroom (slope × Δheadroom) | Remaining [90%] | Share remaining |
|---|---|---|---|---|---|---|
| D1: Retrieved kNN-20 examples vs bare | +27.0 | +13.4 | +13.6 | +4.9 | +8.7 [-3.3, +20.7] | 64% |
| D2: Cryptic ids vs readable names | -66.6 | -68.3 | +1.7 | +7.0 | -5.3 [-22.3, +11.7] | -313% |
| D3: Three wrong labels vs three correct (display) | -96.6 | -68.7 | -27.9 | -14.4 | -13.5 [-23.8, -3.3] | 48% |
| D4: One rival vs distinct rivals (k = 2, 3) | -7.8 | -12.4 | +4.6 | +0.7 | +3.9 [-0.9, +8.6] | 84% |
| D5: 30% confusable pool noise vs clean pool | -17.1 | -8.9 | -8.2 | -2.9 | -5.3 [-8.7, -2.0] | 65% |
| N1: Descriptions on readable names vs names | +25.0 | +8.4 | +16.6 | +3.7 | +12.9 [+2.0, +23.9] | 78% |
| N2: True class shares stated vs none | +2.5 | +5.0 | -2.5 | +1.3 | -3.8 [-8.9, +1.3] | 152% |
| N3: Persona and politeness wrappers vs bare | -4.2 | +1.1 | -5.2 | -0.2 | -5.0 [-7.4, -2.6] | 96% |

Headroom: OpsDeck 30.6, MetaTool 23.9 points. The slope is the meta-regression's common slope over all seven datasets.

![Eight panels, one per technique: effect against the dataset's bare accuracy, open datasets as blue circles and closed as orange squares (ScotLease hollow, a ceiling dataset), with parallel fitted lines per side from the headroom meta-regression; titles give the open minus closed shift at matched headroom.](../../experiments/figures/run9/run9_effect_vs_bare.png)

## Pre-specified raw comparison

Accuracy points, 90% wild-cluster (gold-class) intervals. Open = Run 8's fresh items of CLINC150 (validation split, 1,500), LEDGAR (555) and MetaTool (399); closed = the four private synthetic datasets (about 1,000 test items each). Pooled effects are dataset-equal means within a side. Difference = open minus closed (classes resampled within each dataset); Holm over the 8 techniques. Ranked by the size of the open effect.

| Rank | Technique | Open effect [90% CI] | Closed effect [90% CI] | Open - closed [90% CI] | p (Holm) |
|---|---|---|---|---|---|
| 1 | D2: Cryptic ids vs readable names | -82.7 [-88.6, -77.0] | -85.6 [-89.0, -82.2] | +2.9 [-3.7, +9.6] | 1.000 |
| 2 | D3: Three wrong labels vs three correct (display) | -49.5 [-52.9, -46.0] | -56.1 [-58.8, -53.4] | +6.6 [+2.3, +11.0] | 0.075 |
| 3 | D4: One rival vs distinct rivals (k = 2, 3) | -13.8 [-15.1, -12.4] | -12.5 [-13.2, -11.8] | -1.2 [-2.8, +0.3] | 0.944 |
| 4 | D1: Retrieved kNN-20 examples vs bare | +7.7 [+5.5, +9.9] | +10.1 [+7.0, +13.2] | -2.4 [-6.0, +1.2] | 1.000 |
| 5 | D5: 30% confusable pool noise vs clean pool | -7.0 [-8.1, -5.9] | -7.8 [-8.7, -6.9] | +0.8 [-0.6, +2.2] | 1.000 |
| 6 | N1: Descriptions on readable names vs names | +2.3 [+0.4, +4.3] | +7.1 [+4.4, +9.9] | -4.8 [-8.0, -1.5] | 0.119 |
| 7 | N2: True class shares stated vs none | +1.1 [+0.1, +2.1] | +1.5 [-0.0, +3.0] | -0.4 [-2.2, +1.3] | 1.000 |
| 8 | N3: Persona and politeness wrappers vs bare | +0.4 [+0.0, +0.7] | -0.8 [-1.5, -0.1] | +1.1 [+0.4, +1.9] | 0.090 |

\* the open - closed difference passes Holm at 0.05 (two-sided).

**Rank correlation** (Spearman, the 8 pooled effects, open vs closed): 1.00 [0.98, 1.00] (90% class bootstrap); without D2 and D3 (the two largest-scale effects): 1.00 [0.94, 1.00].

## Bare-call accuracy (leakage signal)

| Comparison | Open | Closed | Gap (open - closed) [90% CI] |
|---|---|---|---|
| clinc_v vs kitchen80 | 92.6% | 88.9% | +3.6 [+0.1, +7.1] |
| metatool vs opsdeck24 | 76.1% | 69.4% | +6.7 [-6.3, +19.6] |
| ledgar vs scotlease25 | 91.4% | 99.8% | -8.4 [-14.0, -3.0] |
| pooled (3 open vs 4 closed) | 86.7% | 88.3% | -1.6 [-5.7, +2.5] |

## Matched pairs (open minus its closed mirror)

| Technique | CLINC-V − KitchenOps | MetaTool − OpsDeck | LEDGAR − ScotLease |
|---|---|---|---|
| D1 | +6.4 vs +8.6: -2.2 [-5.4, +1.0] | +13.4 vs +27.0: -13.6 [-26.8, -0.5] | +3.3 vs +0.1: +3.2 [+0.5, +6.1] |
| D2 | -91.8 vs -87.6: -4.2 [-8.5, +0.0] | -68.3 vs -66.6: -1.7 [-19.3, +16.0] | -88.1 vs -98.1: +10.0 [+0.1, +19.9] |
| D3 | -55.3 vs -70.3: +15.0 [+9.9, +20.1] | -68.7 vs -96.6: +27.9 [+20.1, +36.1] | -24.6 vs -31.5: +6.9 [-2.9, +16.2] |
| D4 | -23.9 vs -19.5: -4.4 [-6.6, -2.2] | -12.4 vs -7.8: -4.6 [-7.6, -1.5] | -5.0 vs -5.1: +0.1 [-3.0, +3.1] |
| D5 | -8.5 vs -8.9: +0.4 [-2.1, +2.9] | -8.9 vs -17.1: +8.2 [+4.9, +11.5] | -3.7 vs -2.2: -1.4 [-3.7, +0.8] |
| N1 | -1.0 vs +2.8: -3.8 [-6.2, -1.5] | +8.4 vs +25.0: -16.6 [-28.3, -4.6] | -0.4 vs -1.0: +0.6 [-1.1, +2.4] |
| N2 | -1.3 vs +1.7: -3.0 [-4.5, -1.4] | +5.0 vs +2.5: +2.5 [-3.1, +8.2] | -0.4 vs -0.1: -0.3 [-1.1, +0.5] |
| N3 | -0.1 vs +0.9: -0.9 [-2.2, +0.2] | +1.1 vs -4.2: +5.2 [+2.7, +7.7] | +0.1 vs -0.2: +0.3 [-0.4, +1.0] |

## Per dataset

| Technique | CLINC150 (V) | LEDGAR | MetaTool | KitchenOps-80 | OpsDeck-24 | ScotLease-25 | BeamDesk-14 |
|---|---|---|---|---|---|---|---|
| D1 | +6.4 [+4.1, +8.7] | +3.3 [+0.5, +6.2] | +13.4 [+7.6, +19.1] | +8.6 [+6.4, +10.8] | +27.0 [+14.7, +39.2] | +0.1 [-0.3, +0.5] | +4.7 [+2.0, +7.5] |
| D2 | -91.8 [-94.4, -89.2] | -88.1 [-97.5, -78.6] | -68.3 [-81.3, -55.5] | -87.6 [-91.0, -84.2] | -66.6 [-78.6, -54.3] | -98.1 [-100.2, -96.0] | -90.2 [-95.2, -85.2] |
| D3 | -55.3 [-58.8, -51.9] | -24.6 [-30.9, -18.3] | -68.7 [-76.5, -60.9] | -70.3 [-74.1, -66.5] | -96.6 [-97.9, -95.4] | -31.5 [-39.0, -24.1] | -26.1 [-33.3, -18.7] |
| D4 | -23.9 [-25.4, -22.4] | -5.0 [-7.8, -2.2] | -12.4 [-15.2, -9.6] | -19.5 [-21.2, -17.9] | -7.8 [-9.2, -6.4] | -5.1 [-6.4, -3.7] | -17.7 [-19.6, -15.8] |
| D5 | -8.5 [-10.1, -6.9] | -3.7 [-5.4, -1.9] | -8.9 [-11.5, -6.3] | -8.9 [-10.8, -6.9] | -17.1 [-19.2, -15.0] | -2.2 [-3.9, -0.6] | -3.0 [-5.1, -1.0] |
| N1 | -1.0 [-2.7, +0.7] | -0.4 [-1.4, +0.6] | +8.4 [+2.8, +14.0] | +2.8 [+1.2, +4.4] | +25.0 [+14.3, +35.9] | -1.0 [-2.4, +0.4] | +1.6 [-1.9, +5.0] |
| N2 | -1.3 [-2.2, -0.5] | -0.4 [-1.1, +0.4] | +5.0 [+2.3, +7.7] | +1.7 [+0.3, +3.0] | +2.5 [-3.0, +7.9] | -0.1 [-0.2, +0.1] | +1.9 [-2.2, +6.1] |
| N3 | -0.1 [-0.7, +0.5] | +0.1 [-0.5, +0.7] | +1.1 [+0.4, +1.7] | +0.9 [-0.2, +1.9] | -4.2 [-6.6, -1.7] | -0.2 [-0.5, +0.1] | +0.5 [-0.3, +1.2] |
| BARE | +92.6 [+90.2, +94.9] | +91.4 [+85.8, +96.9] | +76.1 [+69.8, +82.3] | +88.9 [+86.4, +91.5] | +69.4 [+58.3, +81.1] | +99.8 [+99.6, +100.0] | +95.0 [+92.2, +97.6] |

## Names experiment (one-word vs two-word names vs two-word + description)

| Dataset | Contrast | Effect [90% CI] | Treatment acc | Control acc |
|---|---|---|---|---|
| MetaTool | E1: One-word vs two-word names | -10.7 [-17.7, -3.9] | 63.9% | 74.6% |
| MetaTool | E2: Two-word + description vs two-word | +10.7 [+4.0, +17.2] | 85.2% | 74.6% |
| MetaTool | E3: Two-word vs original names | -1.5 [-4.3, +1.2] | 74.6% | 76.1% |
| MetaTool | E4: Ids + description vs names + description | -0.8 [-2.6, +1.1] | 83.7% | 84.5% |
| OpsDeck-24 | E1: One-word (function word) vs two-word names | +0.4 [-3.4, +4.2] | 69.8% | 69.4% |
| OpsDeck-24 | E2: Two-word + description vs two-word | +25.0 [+14.2, +35.8] | 94.4% | 69.4% |
| OpsDeck-24 | E5: One-word (brand word) vs two-word names | -63.6 [-74.5, -52.9] | 5.8% | 69.4% |
| OpsDeck-24 | E4: Ids + description vs names + description | +0.0 [-0.4, +0.4] | 94.4% | 94.4% |

## Figures

![Dot-and-interval chart, one row per technique ranked by the open effect: blue dot = pooled effect on the three open datasets, orange square = pooled effect on the four closed datasets, with 90% intervals; a vertical line at zero.](../../experiments/figures/run9/run9_paired.png)

![Scatter of the eight techniques: x = pooled open effect, y = pooled closed effect, in accuracy points, with 90% interval whiskers and a dashed y = x line; points near the line mean the effect is the same on open and closed data.](../../experiments/figures/run9/run9_scatter.png)

![Eight small panels, one per technique: each dataset's effect with its 90% interval, open datasets in blue circles and closed datasets in orange squares, and a vertical line at zero.](../../experiments/figures/run9/run9_panels.png)
