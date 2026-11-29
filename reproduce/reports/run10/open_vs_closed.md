# Run 10: open vs closed datasets on the six other decision models (2026-11-11 16:28 local)

Requests in: 801,787 of 813,414 (99%). Effects in accuracy points, pooled as dataset-equal means per side (open: CLINC-V, LEDGAR, MetaTool; closed: KitchenOps, OpsDeck, ScotLease, BeamDesk); 90% wild-cluster intervals. Jev 1.13 = Run 9 (closed cells about 78% complete).

## 1. Open → closed, per technique and model

| Technique | Decider | Decider Flash | OpenAI Decisions | Microsoft-Decision-1 | d1-ultra | Kev-4B | Jev 1.14 | Jev 1.13 |
|---|---|---|---|---|---|---|---|---|
| D1: Retrieved kNN-20 examples vs bare | +4.0 → +4.4 | -14.5 → -16.0 | +7.2 → +11.4 | +3.2 → +6.9 | +1.1 → -8.0 | +5.6 → +3.4 | +6.9 → +9.7 | +7.7 → +9.5 |
| D2: Cryptic ids vs readable names | -86.1 → -88.5 | -86.3 → -78.7 | -82.2 → -80.8 | -85.8 → -83.5 | -84.9 → -85.5 | -74.9 → -72.5 | -83.4 → -85.9 | -82.7 → -87.0 |
| D3: Three wrong labels vs three correct (display) | -15.8 → -23.0 | -4.9 → -10.7 | -21.3 → -26.4 | -27.4 → -35.3 | -27.3 → -12.2 * | -26.6 → -34.2 | -51.6 → -54.4 | -49.5 → -56.8 |
| D4: One rival vs distinct rivals (k = 2, 3) | -4.7 → -6.5 | -6.3 → -1.5 * | -7.3 → -6.7 | -10.1 → -3.1 * | -6.3 → -8.9 | -2.8 → +6.7 * | -15.4 → -14.6 | -13.8 → -11.8 |
| D5: 30% confusable pool noise vs clean pool | -4.4 → -4.7 | -4.5 → -2.9 | -7.0 → -7.5 | -10.7 → -12.7 | -29.0 → -26.0 | -20.1 → -31.0 * | -7.1 → -8.5 | -7.0 → -7.7 |
| N1: Descriptions on readable names vs names | +1.8 → +5.2 | +0.6 → +10.2 * | +1.9 → +6.4 | -1.1 → +7.4 * | -2.0 → +5.3 | +5.0 → +11.2 | +1.5 → +7.3 | +2.3 → +7.1 |
| N2: True class shares stated vs none | +0.4 → +0.6 | +0.1 → -4.5 | +0.0 → +1.6 | -0.2 → -1.9 | +0.7 → +1.6 | +2.2 → +2.1 | +0.3 → +1.0 | +1.1 → +0.6 |
| N3: Persona and politeness wrappers vs bare | +0.6 → -0.1 | -0.2 → -1.3 | -0.4 → -1.1 | -0.2 → -0.5 | -0.3 → +0.3 | +0.8 → -0.3 | +0.1 → -1.3 | +0.4 → +0.8 |

\* open − closed rejects under Holm over all 6 × 8 tests.

## 2. Verdicts

| Technique | Open mean | Closed mean | Models where it holds on closed data | Joint rejections (open > closed / closed > open) | Sign flips | Verdict |
|---|---|---|---|---|---|---|
| D1: Retrieved kNN-20 examples vs bare | +1.9 | +1.7 | 4 of 7 | 0 / 0 | 0 | no sign of leakage |
| D2: Cryptic ids vs readable names | -83.4 | -82.2 | 7 of 7 | 0 / 0 | 0 | no sign of leakage |
| D3: Three wrong labels vs three correct (display) | -25.0 | -28.0 | 7 of 7 | 0 / 1 | 0 | no sign of leakage |
| D4: One rival vs distinct rivals (k = 2, 3) | -7.6 | -4.9 | 6 of 7 | 0 / 3 | 1 | leakage-sensitive |
| D5: 30% confusable pool noise vs clean pool | -11.8 | -13.3 | 7 of 7 | 1 / 0 | 0 | no sign of leakage |
| N1: Descriptions on readable names vs names | +1.1 | +7.6 | (near-zero effect) | 0 / 2 | 0 | leakage-sensitive |
| N2: True class shares stated vs none | +0.5 | +0.1 | (near-zero effect) | 0 / 0 | 0 | no sign of leakage |
| N3: Persona and politeness wrappers vs bare | +0.1 | -0.6 | (near-zero effect) | 0 / 0 | 0 | no sign of leakage |

## 3. Per model: open − closed difference [90% CI]

| Technique | Decider | Decider Flash | OpenAI Decisions | Microsoft-Decision-1 | d1-ultra | Kev-4B | Jev 1.14 |
|---|---|---|---|---|---|---|---|
| D1 | -0.4 [-4.0, +3.2] | +1.5 [-4.2, +7.1] | -4.1 [-9.2, +1.0] | -3.7 [-7.7, +0.2] | +9.1 [+2.9, +15.3] | +2.3 [-4.0, +8.5] | -2.8 [-6.8, +1.1] |
| D2 | +2.4 [-1.5, +6.3] | -7.6 [-12.3, -3.0] | -1.4 [-11.4, +8.5] | -2.4 [-8.6, +3.8] | +0.5 [-4.1, +5.1] | -2.4 [-7.2, +2.3] | +2.4 [-4.2, +9.2] |
| D3 | +7.2 [+2.1, +12.3] | +5.9 [+0.6, +11.2] | +5.1 [+0.8, +9.5] | +7.9 [+4.0, +11.8] | -15.1 [-21.0, -9.3] | +7.6 [+1.5, +13.8] | +2.8 [-1.9, +7.5] |
| D4 | +1.8 [+0.3, +3.3] | -4.8 [-6.3, -3.4] | -0.7 [-2.1, +0.8] | -7.0 [-8.5, -5.4] | +2.5 [+1.0, +4.1] | -9.5 [-11.2, -7.8] | -0.9 [-2.9, +1.2] |
| D5 | +0.3 [-2.8, +3.4] | -1.6 [-4.8, +1.6] | +0.5 [-1.7, +2.6] | +2.1 [-0.9, +5.0] | -2.9 [-9.0, +3.2] | +10.9 [+6.1, +15.6] | +1.4 [-0.3, +3.1] |
| N1 | -3.4 [-6.9, +0.1] | -9.5 [-13.6, -5.6] | -4.5 [-9.4, +0.1] | -8.4 [-12.4, -4.5] | -7.2 [-11.9, -2.6] | -6.2 [-11.1, -1.4] | -5.8 [-9.3, -2.3] |
| N2 | -0.1 [-2.8, +2.6] | +4.5 [+2.1, +7.0] | -1.5 [-4.5, +1.4] | +1.7 [-1.7, +5.0] | -0.9 [-4.1, +2.2] | +0.1 [-3.6, +3.9] | -0.8 [-2.6, +1.0] |
| N3 | +0.7 [+0.1, +1.3] | +1.1 [+0.2, +1.9] | +0.7 [-0.2, +1.6] | +0.3 [-0.2, +0.9] | -0.5 [-1.2, +0.2] | +1.1 [+0.1, +2.2] | +1.4 [+0.4, +2.4] |

## 4. Rank agreement and bare accuracy

| Model | Spearman (8 techniques) | Without D2, D3 | Bare open | Bare closed | Gap open − closed |
|---|---|---|---|---|---|
| Decider | 0.95 [0.83, 0.98] | 0.89 | 89.5 | 91.8 | -2.3 [-6.3, +1.6] |
| Decider Flash | 0.76 [0.50, 0.88] | 0.60 | 89.0 | 84.3 | +4.7 [+0.4, +9.1] |
| OpenAI Decisions | 0.98 [0.90, 1.00] | 0.94 | 84.8 | 86.4 | -1.6 [-7.5, +4.4] |
| Microsoft-Decision-1 | 0.86 [0.79, 0.98] | 0.66 | 90.6 | 88.2 | +2.4 [-2.0, +6.7] |
| d1-ultra | 0.79 [0.57, 0.86] | 0.49 | 89.0 | 89.7 | -0.7 [-5.4, +3.9] |
| Kev-4B | 0.81 [0.69, 0.90] | 0.54 | 77.9 | 76.7 | +1.2 [-3.5, +5.9] |
| Jev 1.14 | 1.00 [0.93, 1.00] | 1.00 | 87.4 | 88.5 | -1.2 [-5.2, +2.8] |
| Jev 1.13 (Run 9) | 0.98 [0.93, 1.00] | 0.94 | | | |

## 5. Names experiment (per model)

| Model | Dataset | Contrast | Effect [90% CI] | n |
|---|---|---|---|---|
| Decider | MetaTool | E1: One-word vs two-word names | -10.7 [-17.6, -3.9] | 399 |
| Decider | MetaTool | E2: Two-word + description vs two-word | +7.9 [+1.8, +13.9] | 399 |
| Decider | MetaTool | E3: Two-word vs original names | +0.6 [-1.0, +2.2] | 399 |
| Decider | MetaTool | E4: Ids + description vs names + description | -1.1 [-2.9, +0.6] | 399 |
| Decider | OpsDeck-24 | E1: One-word (function word) vs two-word names | +0.8 [-4.7, +6.3] | 600 |
| Decider | OpsDeck-24 | E2: Two-word + description vs two-word | +16.8 [+8.4, +25.0] | 600 |
| Decider | OpsDeck-24 | E5: One-word (brand word) vs two-word names | -76.7 [-84.2, -69.7] | 600 |
| Decider | OpsDeck-24 | E4: Ids + description vs names + description | -0.2 [-0.8, +0.3] | 600 |
| Decider Flash | MetaTool | E1: One-word vs two-word names | -9.3 [-17.6, -1.0] | 399 |
| Decider Flash | MetaTool | E2: Two-word + description vs two-word | +9.8 [+1.9, +17.6] | 399 |
| Decider Flash | MetaTool | E3: Two-word vs original names | -2.5 [-4.9, -0.1] | 399 |
| Decider Flash | MetaTool | E4: Ids + description vs names + description | -1.6 [-6.6, +3.3] | 399 |
| Decider Flash | OpsDeck-24 | E1: One-word (function word) vs two-word names | +3.1 [-4.2, +10.2] | 600 |
| Decider Flash | OpsDeck-24 | E2: Two-word + description vs two-word | +36.6 [+23.5, +49.7] | 600 |
| Decider Flash | OpsDeck-24 | E5: One-word (brand word) vs two-word names | -53.4 [-66.9, -40.0] | 600 |
| Decider Flash | OpsDeck-24 | E4: Ids + description vs names + description | -0.8 [-3.0, +1.3] | 600 |
| OpenAI Decisions | MetaTool | E1: One-word vs two-word names | -11.3 [-19.7, -2.9] | 399 |
| OpenAI Decisions | MetaTool | E2: Two-word + description vs two-word | +7.8 [+0.6, +14.8] | 399 |
| OpenAI Decisions | MetaTool | E3: Two-word vs original names | +0.3 [-1.7, +2.2] | 399 |
| OpenAI Decisions | MetaTool | E4: Ids + description vs names + description | -1.5 [-5.3, +2.3] | 398 |
| OpenAI Decisions | OpsDeck-24 | E1: One-word (function word) vs two-word names | +3.1 [-2.6, +8.8] | 586 |
| OpenAI Decisions | OpsDeck-24 | E2: Two-word + description vs two-word | +20.8 [+7.5, +34.1] | 581 |
| OpenAI Decisions | OpsDeck-24 | E5: One-word (brand word) vs two-word names | -63.9 [-82.0, -44.9] | 61 |
| OpenAI Decisions | OpsDeck-24 | E4: Ids + description vs names + description | +0.2 [-0.6, +1.0] | 590 |
| Microsoft-Decision-1 | MetaTool | E1: One-word vs two-word names | -11.2 [-19.9, -2.4] | 399 |
| Microsoft-Decision-1 | MetaTool | E2: Two-word + description vs two-word | +7.1 [-0.8, +14.9] | 399 |
| Microsoft-Decision-1 | MetaTool | E3: Two-word vs original names | -2.4 [-5.5, +0.8] | 399 |
| Microsoft-Decision-1 | MetaTool | E4: Ids + description vs names + description | -0.4 [-1.7, +0.9] | 399 |
| Microsoft-Decision-1 | OpsDeck-24 | E1: One-word (function word) vs two-word names | +7.2 [+1.2, +13.4] | 600 |
| Microsoft-Decision-1 | OpsDeck-24 | E2: Two-word + description vs two-word | +24.5 [+13.0, +35.9] | 600 |
| Microsoft-Decision-1 | OpsDeck-24 | E5: One-word (brand word) vs two-word names | -69.2 [-82.1, -56.8] | 600 |
| Microsoft-Decision-1 | OpsDeck-24 | E4: Ids + description vs names + description | +0.4 [-0.5, +1.4] | 600 |
| d1-ultra | MetaTool | E1: One-word vs two-word names | -7.9 [-15.9, -0.0] | 399 |
| d1-ultra | MetaTool | E2: Two-word + description vs two-word | +5.8 [-1.6, +13.0] | 399 |
| d1-ultra | MetaTool | E3: Two-word vs original names | +0.5 [-1.4, +2.4] | 399 |
| d1-ultra | MetaTool | E4: Ids + description vs names + description | +0.6 [-0.4, +1.7] | 399 |
| d1-ultra | OpsDeck-24 | E1: One-word (function word) vs two-word names | +2.0 [-2.3, +6.3] | 600 |
| d1-ultra | OpsDeck-24 | E2: Two-word + description vs two-word | +18.8 [+8.5, +29.1] | 600 |
| d1-ultra | OpsDeck-24 | E5: One-word (brand word) vs two-word names | -74.9 [-85.8, -63.8] | 600 |
| d1-ultra | OpsDeck-24 | E4: Ids + description vs names + description | +0.0 [-0.6, +0.6] | 600 |
| Kev-4B | MetaTool | E1: One-word vs two-word names | -12.4 [-21.5, -3.3] | 399 |
| Kev-4B | MetaTool | E2: Two-word + description vs two-word | +14.7 [+1.9, +27.3] | 399 |
| Kev-4B | MetaTool | E3: Two-word vs original names | -1.9 [-5.2, +1.4] | 399 |
| Kev-4B | MetaTool | E4: Ids + description vs names + description | -1.9 [-6.9, +3.2] | 399 |
| Kev-4B | OpsDeck-24 | E1: One-word (function word) vs two-word names | +8.2 [+2.9, +13.9] | 600 |
| Kev-4B | OpsDeck-24 | E2: Two-word + description vs two-word | +39.8 [+29.4, +50.4] | 600 |
| Kev-4B | OpsDeck-24 | E5: One-word (brand word) vs two-word names | -40.6 [-51.7, -29.4] | 600 |
| Kev-4B | OpsDeck-24 | E4: Ids + description vs names + description | -0.2 [-2.3, +2.0] | 600 |
| Jev 1.14 | MetaTool | E1: One-word vs two-word names | -11.5 [-19.4, -3.8] | 399 |
| Jev 1.14 | MetaTool | E2: Two-word + description vs two-word | +10.8 [+3.6, +17.8] | 399 |
| Jev 1.14 | MetaTool | E3: Two-word vs original names | -2.4 [-5.6, +0.8] | 399 |
| Jev 1.14 | MetaTool | E4: Ids + description vs names + description | -0.6 [-2.2, +0.9] | 399 |
| Jev 1.14 | OpsDeck-24 | E1: One-word (function word) vs two-word names | -0.9 [-4.3, +2.4] | 600 |
| Jev 1.14 | OpsDeck-24 | E2: Two-word + description vs two-word | +24.2 [+14.5, +33.9] | 600 |
| Jev 1.14 | OpsDeck-24 | E5: One-word (brand word) vs two-word names | -65.8 [-75.4, -56.1] | 600 |
| Jev 1.14 | OpsDeck-24 | E4: Ids + description vs names + description | +0.3 [-0.5, +1.1] | 600 |

## 6. Completeness

| Model | MetaTool | OpsDeck-24 | LEDGAR | ScotLease-25 | BeamDesk-14 | CLINC150 (V) | KitchenOps-80 |
|---|---|---|---|---|---|---|---|
| Decider | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| Decider Flash | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| OpenAI Decisions | 99% | 91% | 99% | 99% | 99% | 98% | 94% |
| Microsoft-Decision-1 | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| d1-ultra | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| Kev-4B | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| Jev 1.14 | 100% | 100% | 100% | 100% | 100% | 100% | 54% |
