# Run 10 numbers for paper v24

All effects in accuracy points. Pooled per model = dataset-equal mean per side (open: CLINC-V, LEDGAR, MetaTool; closed: KitchenOps, OpsDeck, ScotLease, BeamDesk). 'Mean' rows = plain mean over models. 'Holds' = 90% interval excludes 0 in the expected direction (D1 positive, D2-D5 negative). Joint Holm at 0.05.

## Six other models (pre-registered family): 48 tests, 7 rejected by joint Holm

| Technique | Open mean [range] | Closed mean [range] | Closed mean without ScotLease | Holds open | Holds closed | Rejections open>closed / closed>open | Sign flips |
|---|---|---|---|---|---|---|---|
| D1 Retrieved examples vs bare | +1.1 [-14.5, +7.2] | +0.3 [-16.0, +11.4] | +5.7 | 4 of 6 | 3 of 6 | 0 / 0 | 0 |
| D2 Cryptic ids vs readable names | -83.4 [-86.3, -74.9] | -81.6 [-88.5, -72.5] | -76.5 | 6 of 6 | 6 of 6 | 0 / 0 | 0 |
| D3 Three wrong labels vs three correct | -20.5 [-27.4, -4.9] | -23.6 [-35.3, -10.7] | -34.4 | 6 of 6 | 6 of 6 | 0 / 1 | 0 |
| D4 Wrong labels on one rival vs spread | -6.3 [-10.1, -2.8] | -3.3 [-8.9, +6.7] | -5.1 | 6 of 6 | 5 of 6 | 0 / 3 | 1 |
| D5 30% wrong labels in the pool vs clean pool | -12.6 [-29.0, -4.4] | -14.1 [-31.0, -2.9] | -13.1 | 6 of 6 | 6 of 6 | 1 / 0 | 0 |
| N1 One-line descriptions on names | +1.0 [-2.0, +5.0] | +7.6 [+5.2, +11.2] | +10.7 | - | - | 0 / 2 | 0 |
| N2 True class shares stated | +0.5 [-0.2, +2.2] | -0.1 [-4.5, +2.1] | -0.1 | - | - | 0 / 0 | 0 |
| N3 Persona and politeness wrappers | +0.1 [-0.4, +0.8] | -0.5 [-1.3, +0.3] | -0.7 | - | - | 0 / 0 | 0 |

## Seven models (six + Jev 1.14): 56 tests, 7 rejected by joint Holm

| Technique | Open mean [range] | Closed mean [range] | Closed mean without ScotLease | Holds open | Holds closed | Rejections open>closed / closed>open | Sign flips |
|---|---|---|---|---|---|---|---|
| D1 Retrieved examples vs bare | +1.9 [-14.5, +7.2] | +1.7 [-16.0, +11.4] | +6.7 | 5 of 7 | 4 of 7 | 0 / 0 | 0 |
| D2 Cryptic ids vs readable names | -83.4 [-86.3, -74.9] | -82.2 [-88.5, -72.5] | -77.3 | 7 of 7 | 7 of 7 | 0 / 0 | 0 |
| D3 Three wrong labels vs three correct | -25.0 [-51.6, -4.9] | -28.0 [-54.4, -10.7] | -38.9 | 7 of 7 | 7 of 7 | 0 / 1 | 0 |
| D4 Wrong labels on one rival vs spread | -7.6 [-15.4, -2.8] | -4.9 [-14.6, +6.7] | -6.6 | 7 of 7 | 6 of 7 | 0 / 3 | 1 |
| D5 30% wrong labels in the pool vs clean pool | -11.8 [-29.0, -4.4] | -13.3 [-31.0, -2.9] | -12.8 | 7 of 7 | 7 of 7 | 1 / 0 | 0 |
| N1 One-line descriptions on names | +1.1 [-2.0, +5.0] | +7.6 [+5.2, +11.2] | +10.6 | - | - | 0 / 2 | 0 |
| N2 True class shares stated | +0.5 [-0.2, +2.2] | +0.1 [-4.5, +2.1] | +0.1 | - | - | 0 / 0 | 0 |
| N3 Persona and politeness wrappers | +0.1 [-0.4, +0.8] | -0.6 [-1.3, +0.3] | -0.9 | - | - | 0 / 0 | 0 |

## Per model: open -> closed [closed 90% CI], and open - closed [90% CI]

**D1 Retrieved examples vs bare**

| Model | Open | Closed [90% CI] | Open - closed [90% CI] | p (two-sided) |
|---|---|---|---|---|
| Decider | +4.0 | +4.4 [+1.6, +7.2] | -0.4 [-4.0, +3.2] | 0.8720 |
| Decider Flash | -14.5 | -16.0 [-21.2, -10.8] | +1.5 [-4.2, +7.1] | 0.6772 |
| OpenAI Decisions | +7.2 | +11.4 [+6.6, +16.0] | -4.1 [-9.2, +1.0] | 0.1926 |
| Microsoft-Decision-1 | +3.2 | +6.9 [+3.4, +10.6] | -3.7 [-7.7, +0.2] | 0.1156 |
| d1-ultra | +1.1 | -8.0 [-14.0, -2.3] | +9.1 [+2.9, +15.3] | 0.0198 |
| Kev-4B | +5.6 | +3.4 [-2.1, +8.8] | +2.3 [-4.0, +8.5] | 0.5580 |
| Jev 1.14 | +6.9 | +9.7 [+6.7, +12.7] | -2.8 [-6.8, +1.1] | 0.2320 |
| Jev 1.13 (Run 9) | +7.7 | +9.5 [+6.7, +12.3] | -1.8 [-5.2, +1.6] | 0.4114 |

**D2 Cryptic ids vs readable names**

| Model | Open | Closed [90% CI] | Open - closed [90% CI] | p (two-sided) |
|---|---|---|---|---|
| Decider | -86.1 | -88.5 [-91.0, -85.9] | +2.4 [-1.5, +6.3] | 0.3224 |
| Decider Flash | -86.3 | -78.7 [-82.5, -74.9] | -7.6 [-12.3, -3.0] | 0.0070 |
| OpenAI Decisions | -82.2 | -80.8 [-90.3, -71.3] | -1.4 [-11.4, +8.5] | 0.8110 |
| Microsoft-Decision-1 | -85.8 | -83.5 [-87.6, -79.4] | -2.4 [-8.6, +3.8] | 0.5322 |
| d1-ultra | -84.9 | -85.5 [-88.5, -82.4] | +0.5 [-4.1, +5.1] | 0.8508 |
| Kev-4B | -74.9 | -72.5 [-75.9, -69.1] | -2.4 [-7.2, +2.3] | 0.4110 |
| Jev 1.14 | -83.4 | -85.9 [-89.3, -82.5] | +2.4 [-4.2, +9.2] | 0.5588 |
| Jev 1.13 (Run 9) | -82.7 | -87.0 [-90.6, -83.5] | +4.3 [-2.4, +11.1] | 0.3044 |

**D3 Three wrong labels vs three correct**

| Model | Open | Closed [90% CI] | Open - closed [90% CI] | p (two-sided) |
|---|---|---|---|---|
| Decider | -15.8 | -23.0 [-25.7, -20.1] | +7.2 [+2.1, +12.3] | 0.0268 |
| Decider Flash | -4.9 | -10.7 [-14.2, -7.3] | +5.9 [+0.6, +11.2] | 0.0644 |
| OpenAI Decisions | -21.3 | -26.4 [-29.7, -23.2] | +5.1 [+0.8, +9.5] | 0.0532 |
| Microsoft-Decision-1 | -27.4 | -35.3 [-37.5, -33.1] | +7.9 [+4.0, +11.8] | 0.0016 |
| d1-ultra | -27.3 | -12.2 [-15.8, -8.6] | -15.1 [-21.0, -9.3] | 0.0002 |
| Kev-4B | -26.6 | -34.2 [-39.4, -29.3] | +7.6 [+1.5, +13.8] | 0.0408 |
| Jev 1.14 | -51.6 | -54.4 [-57.1, -51.5] | +2.8 [-1.9, +7.5] | 0.3430 |
| Jev 1.13 (Run 9) | -49.5 | -56.8 [-60.0, -53.6] | +7.3 [+2.7, +11.9] | 0.0100 |

**D4 Wrong labels on one rival vs spread**

| Model | Open | Closed [90% CI] | Open - closed [90% CI] | p (two-sided) |
|---|---|---|---|---|
| Decider | -4.7 | -6.5 [-7.5, -5.5] | +1.8 [+0.3, +3.3] | 0.0502 |
| Decider Flash | -6.3 | -1.5 [-2.3, -0.6] | -4.8 [-6.3, -3.4] | 0.0002 |
| OpenAI Decisions | -7.3 | -6.7 [-7.6, -5.7] | -0.7 [-2.1, +0.8] | 0.4288 |
| Microsoft-Decision-1 | -10.1 | -3.1 [-3.9, -2.3] | -7.0 [-8.5, -5.4] | 0.0002 |
| d1-ultra | -6.3 | -8.9 [-9.8, -8.0] | +2.5 [+1.0, +4.1] | 0.0076 |
| Kev-4B | -2.8 | +6.7 [+5.5, +7.9] | -9.5 [-11.2, -7.8] | 0.0002 |
| Jev 1.14 | -15.4 | -14.6 [-15.6, -13.5] | -0.9 [-2.9, +1.2] | 0.4834 |
| Jev 1.13 (Run 9) | -13.8 | -11.8 [-13.3, -10.4] | -1.9 [-3.9, +0.1] | 0.1116 |

**D5 30% wrong labels in the pool vs clean pool**

| Model | Open | Closed [90% CI] | Open - closed [90% CI] | p (two-sided) |
|---|---|---|---|---|
| Decider | -4.4 | -4.7 [-6.6, -2.8] | +0.3 [-2.8, +3.4] | 0.8976 |
| Decider Flash | -4.5 | -2.9 [-5.4, -0.4] | -1.6 [-4.8, +1.6] | 0.3916 |
| OpenAI Decisions | -7.0 | -7.5 [-9.2, -5.7] | +0.5 [-1.7, +2.6] | 0.7224 |
| Microsoft-Decision-1 | -10.7 | -12.7 [-14.9, -10.5] | +2.1 [-0.9, +5.0] | 0.2386 |
| d1-ultra | -29.0 | -26.0 [-31.7, -20.4] | -2.9 [-9.0, +3.2] | 0.4608 |
| Kev-4B | -20.1 | -31.0 [-35.1, -27.0] | +10.9 [+6.1, +15.6] | 0.0002 |
| Jev 1.14 | -7.1 | -8.5 [-9.6, -7.3] | +1.4 [-0.3, +3.1] | 0.1798 |
| Jev 1.13 (Run 9) | -7.0 | -7.7 [-9.1, -6.3] | +0.7 [-1.1, +2.5] | 0.5358 |

**N1 One-line descriptions on names**

| Model | Open | Closed [90% CI] | Open - closed [90% CI] | p (two-sided) |
|---|---|---|---|---|
| Decider | +1.8 | +5.2 [+2.5, +8.0] | -3.4 [-6.9, +0.1] | 0.1146 |
| Decider Flash | +0.6 | +10.2 [+6.8, +13.6] | -9.5 [-13.6, -5.6] | 0.0002 |
| OpenAI Decisions | +1.9 | +6.4 [+2.2, +10.4] | -4.5 [-9.4, +0.1] | 0.1154 |
| Microsoft-Decision-1 | -1.1 | +7.4 [+3.9, +10.8] | -8.4 [-12.4, -4.5] | 0.0008 |
| d1-ultra | -2.0 | +5.2 [+1.1, +9.5] | -7.2 [-11.9, -2.6] | 0.0096 |
| Kev-4B | +5.0 | +11.2 [+8.0, +14.3] | -6.2 [-11.1, -1.4] | 0.0384 |
| Jev 1.14 | +1.5 | +7.3 [+4.8, +9.9] | -5.8 [-9.3, -2.3] | 0.0086 |
| Jev 1.13 (Run 9) | +2.3 | +7.1 [+4.4, +10.0] | -4.8 [-8.1, -1.4] | 0.0194 |

**N2 True class shares stated**

| Model | Open | Closed [90% CI] | Open - closed [90% CI] | p (two-sided) |
|---|---|---|---|---|
| Decider | +0.4 | +0.6 [-1.9, +3.1] | -0.1 [-2.8, +2.6] | 0.9458 |
| Decider Flash | +0.1 | -4.5 [-6.3, -2.7] | +4.5 [+2.1, +7.0] | 0.0020 |
| OpenAI Decisions | +0.0 | +1.6 [-1.1, +4.3] | -1.5 [-4.5, +1.4] | 0.4208 |
| Microsoft-Decision-1 | -0.2 | -1.9 [-5.2, +1.5] | +1.7 [-1.7, +5.0] | 0.3834 |
| d1-ultra | +0.7 | +1.6 [-1.4, +4.6] | -0.9 [-4.1, +2.2] | 0.6618 |
| Kev-4B | +2.2 | +2.1 [-0.9, +4.9] | +0.1 [-3.6, +3.9] | 0.9382 |
| Jev 1.14 | +0.3 | +1.0 [-0.6, +2.6] | -0.8 [-2.6, +1.0] | 0.4940 |
| Jev 1.13 (Run 9) | +1.1 | +0.6 [-0.8, +1.9] | +0.5 [-1.1, +2.1] | 0.5620 |

**N3 Persona and politeness wrappers**

| Model | Open | Closed [90% CI] | Open - closed [90% CI] | p (two-sided) |
|---|---|---|---|---|
| Decider | +0.6 | -0.1 [-0.5, +0.3] | +0.7 [+0.1, +1.3] | 0.0452 |
| Decider Flash | -0.2 | -1.3 [-1.9, -0.6] | +1.1 [+0.2, +1.9] | 0.0418 |
| OpenAI Decisions | -0.4 | -1.1 [-1.7, -0.5] | +0.7 [-0.2, +1.6] | 0.1782 |
| Microsoft-Decision-1 | -0.2 | -0.5 [-1.0, +0.0] | +0.3 [-0.2, +0.9] | 0.3330 |
| d1-ultra | -0.3 | +0.3 [-0.3, +0.8] | -0.5 [-1.2, +0.2] | 0.2420 |
| Kev-4B | +0.8 | -0.3 [-1.0, +0.4] | +1.1 [+0.1, +2.2] | 0.0838 |
| Jev 1.14 | +0.1 | -1.3 [-2.1, -0.5] | +1.4 [+0.4, +2.4] | 0.0224 |
| Jev 1.13 (Run 9) | +0.4 | +0.8 [+0.1, +1.5] | -0.4 [-1.2, +0.3] | 0.3810 |

## Bare accuracy and rank agreement

| Model | Bare open | Bare closed | Open - closed [90% CI] | Spearman 8 techniques [90%] | Without D2, D3 |
|---|---|---|---|---|---|
| Decider | 89.5 | 91.8 | -2.3 [-6.3, +1.6] | 0.95 [0.83, 0.98] | 0.89 |
| Decider Flash | 89.0 | 84.3 | +4.7 [+0.4, +9.1] | 0.76 [0.50, 0.88] | 0.60 |
| OpenAI Decisions | 84.8 | 86.4 | -1.6 [-7.5, +4.4] | 0.98 [0.90, 1.00] | 0.94 |
| Microsoft-Decision-1 | 90.6 | 88.2 | +2.4 [-2.0, +6.7] | 0.86 [0.79, 0.98] | 0.66 |
| d1-ultra | 89.0 | 89.7 | -0.7 [-5.4, +3.9] | 0.79 [0.57, 0.86] | 0.49 |
| Kev-4B | 77.9 | 76.7 | +1.2 [-3.5, +5.9] | 0.81 [0.69, 0.90] | 0.54 |
| Jev 1.14 | 87.4 | 88.5 | -1.2 [-5.2, +2.8] | 1.00 [0.93, 1.00] | 1.00 |

## Names experiment across models (Run 10) — E2 (two-word + description vs two-word) and E5 (brand-word names)

| Model | MetaTool E1 one-word | MetaTool E2 | OpsDeck E2 | OpsDeck E5 brand word | OpsDeck E4 ids+desc vs names+desc |
|---|---|---|---|---|---|
| Decider | -10.7 [-17.6, -3.9] | +7.9 [+1.8, +13.9] | +16.8 [+8.4, +25.0] | -76.7 [-84.2, -69.7] | -0.2 [-0.8, +0.3] |
| Decider Flash | -9.3 [-17.6, -1.0] | +9.8 [+1.9, +17.6] | +36.6 [+23.5, +49.7] | -53.4 [-66.9, -40.0] | -0.8 [-3.0, +1.3] |
| OpenAI Decisions | -11.3 [-19.7, -2.9] | +7.8 [+0.6, +14.8] | +20.8 [+7.5, +34.1] | -63.9 [-82.0, -44.9] | +0.2 [-0.6, +1.0] |
| Microsoft-Decision-1 | -11.2 [-19.9, -2.4] | +7.1 [-0.8, +14.9] | +24.5 [+13.0, +35.9] | -69.2 [-82.1, -56.8] | +0.4 [-0.5, +1.4] |
| d1-ultra | -7.9 [-15.9, -0.0] | +5.8 [-1.6, +13.0] | +18.8 [+8.5, +29.1] | -74.9 [-85.8, -63.8] | +0.0 [-0.6, +0.6] |
| Kev-4B | -12.4 [-21.5, -3.3] | +14.7 [+1.9, +27.3] | +39.8 [+29.4, +50.4] | -40.6 [-51.7, -29.4] | -0.2 [-2.3, +2.0] |
| Jev 1.14 | -11.5 [-19.4, -3.8] | +10.8 [+3.6, +17.8] | +24.2 [+14.5, +33.9] | -65.8 [-75.4, -56.1] | +0.3 [-0.5, +1.1] |

## Completeness (share of unique requests answered)

| Model | metatool | opsdeck24 | ledgar | scotlease25 | beamdesk14 | clinc_v | kitchen80 |
|---|---|---|---|---|---|---|---|
| Decider | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| Decider Flash | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| OpenAI Decisions | 99% | 91% | 99% | 99% | 99% | 98% | 94% |
| Microsoft-Decision-1 | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| d1-ultra | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| Kev-4B | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| Jev 1.14 | 100% | 100% | 100% | 100% | 100% | 100% | 54% |

## Facts for the text (from logs and cache checks, 2026-11-11)

* Spend (ledger, stage RUN10): six vendors $14.8 (OpenAI Decisions $6.12, Microsoft-Decision-1 $2.39, Kev-4B $2.23, d1-ultra $2.18, Decider $1.24, Decider Flash $0.62); Jev 1.14 $4.74. Ledger after Run 10: $94.26.
* OpenAI Decisions refused 3,830 requests after one re-send: cryptic-id cells 2,627 (KitchenOps 1,019, OpsDeck 775, CLINC-V 362, BeamDesk 177, ScotLease 110, LEDGAR 93, MetaTool 91), OpsDeck brand-word names 939, other cells fewer than 200.
* Jev 1.14 via OpenRouter: 108,405 of 116,202 requests; the remaining 7,797 (all KitchenOps) failed with HTTP 402 (OpenRouter credit exhausted). KitchenOps is about 54% complete for Jev 1.14; its effects there use only complete items.
* Decider Flash on ScotLease (cache check): bare 98.9%; with three correctly labelled examples 28.1%; the same examples under wrong labels 96.9%; nearest examples (kNN-20) 28.6%. On BeamDesk: bare 94.7%, nearest examples 52.7%.
* d1-ultra on BeamDesk: bare 90.6%, nearest examples 53.2%, with 490 of 1,200 answers on 'Sample Environment' (gold for 94).
* Deviations: OpenAI Decisions ran without the 20-request pilot (its pilot stopped on 2 refusals, the known ids-cell behaviour); manifest refrozen four times before Jev 1.14's first request (freezes kept in registry_post/run10/).

