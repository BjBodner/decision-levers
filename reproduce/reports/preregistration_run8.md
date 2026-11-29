# Pre-registration: Run 8, the experiments demanded in review round 3

MANIFEST_SHA256: adb07972a921a198c7877cdad5080f07ba16a6f468530db238d4f3a3933dde2e (registry_post/freeze/manifest_run8_20261110T175228Z.json)

Date: 2026-11-10. Approved by the author on 2026-11-10 ("do the remaining experiments as well"). Code: `src/jev_prompt_lab/stages/run8.py` (items, pools, requests, analysis). Freeze: `scripts/freeze_manifest_run8.py`. Launch: `scripts/run_run8.sh` (`scripts/launch_run8.py`). Paths are relative to the project repository.

**Status and deposit.** LOCAL pre-registration, internal freeze only, never deposited. The freeze manifest, written before any Run 8 request, is the time-stamped record. Any text citing Run 8 must say that its pre-registration was internal. The run is done once and every outcome is reported.

**Freeze.** The manifest hashes this file (canonical form: LF line endings, the `MANIFEST_SHA256:` line restored to `MANIFEST_SHA256: <filled at freeze>`), the Run 8 code and scripts, `registry_post/run8/run8_items.json` (fresh ids, a per-item digest of every label-free request, the plan, the frozen estimates and caps), and everything the Run 6 and Run 5 manifests freeze (Run 4, Run 3, Gate 2, the first Gate, the model registry and the vendor backends). `--live` and `--analyze` refuse unless the whole chain verifies; `--live` also refuses if any item's label-free requests differ from the frozen digest.

**Run 7.** Run 7 shares the spend ledger. No Run 8 request is sent before Run 7 has finished (no Run 7 process, and Run 7 analysis outputs exist); the launcher refuses otherwise. Run 8 does not repeat Run 7's arms (E5, E6, E7).

## 0. What was looked at before freezing

* **No Run 8 item has a model output.** Every Run 8 request (every model, every condition) is a cache miss (Section 2). No label of a Run 8 item was read: `--dry` builds every item sealed.
* **Already known, used for planning only:** the published results of Runs 1 to 6 and rounds 6 to 16 (planning values in Section 7), and dev-side material (pools, class names, definitions, pool labels). The 2023 CFPB product counts (arm 6 pool window) are dev-side labels.
* **Nothing was chosen from a Run 8 outcome.**

## 1. Arms

Priority order of the brief. Arms 2b (the coordinator's addition) and 1 to 8 are all run; Section 9 says whether any arm was cut.

| Arm | Question (reviewers) | Models | Datasets |
|---|---|---|---|
| 1 | Realistic pool noise: 10 / 30 / 50% wrong labels in the retrieval pool, uniform and confusable-class, plus "audit the most-retrieved examples first" (R1-R4) | Jev 1.13; the 0 / 30% confusable cell on the six vendors | CLINC-V, LEDGAR, MetaTool |
| 2 | Informative transfer on unseen items: ids + definitions vs names + definitions (NI −2); one rival vs distinct rivals (k = 2, 3); kNN-20 vs bare (R1-R4) | Jev 1.13 + Decider v1.2, Decider Flash, OpenAI Decisions (luna), Microsoft-Decision-1, d1-ultra, Kev-4B | CLINC-V, LEDGAR, MetaTool (definitions: LEDGAR, MetaTool) |
| 2b | Generative-LLM control: the same information arms plus persona / politeness on a general chat model (R2 E4) | gpt-6-luna chat, first-token log-probabilities of option letters (`backends/openai_logprob.py`) | MetaTool (the only fresh dataset with ≤ 20 options, the letter readout's limit) |
| 3 | Label budget 5 / 20 / 100 per class with pool redraws as a design factor; prompt vs bare and vs local combinations from the same bare call (R1-R4) | Jev 1.13 | CLINC-V, LEDGAR |
| 4 | Baselines: label-matched random examples, a fixed 1-shot per class (the same examples for every item), contextual and batch calibration of the bare call (R2, R4) | Jev 1.13 | CLINC-V, LEDGAR (calibration also MetaTool) |
| 5 | Natural-share vs class-balanced retrieval pool (R3) | Jev 1.13 | LEDGAR (skewed classes) |
| 6 | A second time split for share re-estimation (R1, R3) | Jev 1.13 | CFPB: 2023 pool, 2024 traffic |
| 7 | Small controls: capitals; packed questions with 5 wordings; true / shuffled shares; neutral padding vs persona / politeness; MetaTool blind definitions (R1, R4) | Jev 1.13 | CLINC-V, MetaTool; shares on LEDGAR |
| 8 | Tail latency p50 / p95 / p99, bare vs examples prompt, sequential and 8 concurrent (R3, R4) | Jev 1.13 | CLINC-V |

## 2. Fresh items and the proof that they are unseen

**Datasets (all ≥ 20 classes).** CLINC-V: the CLINC150 `plus` **validation** split, in-scope rows (150 intents); no earlier code built it as items. LEDGAR: the Run 4 fresh list minus everything sent since (25 classes). MetaTool: the last 400 items of Run 3's reserve, which Run 4 kept unused (20 tools); 399 pass R1 and R2 now. CFPB-2 (arm 6, 8 products): complaints received in 2024 at stream rows ≥ 400,000. MASSIVE test and Banking77 test are exhausted (every item sent).

**Rules (label-free, on sealed items).** The Gate rules (pool and dev-item twins removed; one seeded order), then **R1** no id of the item appears in any tag of the observation log (Run 8's own `RUN8_` tags ignored; every other run's tags count, including round 8's `R8_*` techs), and **R2** no exact or TF-IDF ≥ 0.9 twin among every text that may have been sent for that dataset: CLINC, the whole test and train splits; LEDGAR and MetaTool, Run 4's rule (sent items plus every dev-side text); CFPB-2, every narrative of rows 0 to 399,999 plus Run 4's time-split pool sample and test items. **Cache proof:** `--dry` looks up every Run 8 request of every model in the response cache; all must miss.

| Dataset | Candidates after the Gate rules | Removed as pool twins | Logged ids (R1) | Removed as sent twins (R2) | **Fresh (sealed)** | Used |
|---|---|---|---|---|---|---|
| CFPB-2 (8 products) | 6,000 | 528 | 0 | 670 | **4,802** | first 2,000 in scope (arm 6) |
| CLINC-V (150 intents) | 3,100 | 60 | 0 | 13 | **3,027** | first 1,500 (Jev); 600 (vendors); 400 (arm 7) |
| LEDGAR (25 clause types) | 9,657 | - | 3,700 | 1,754 | **4,203** | first 800 in scope (Jev); 400 in scope (vendors) |
| MetaTool (20 tools) | 4,384 | - | 3,981 | 4 | **399** | all (Jev, chat, vendors); 400 (arm 7) |

`--dry`, 2026-11-10: cache-miss proof (unique Run 8 requests; cached must be 0): jev-1.13 188,562 / 0; decider 34,916 / 0; decider-flash 34,916 / 0; luna-decisions 34,916 / 0; ms-decision-1 34,916 / 0; d1-ultra 34,916 / 0; kev-4b 34,916 / 0; luna-logprob 12,678 / 0. Perplexity web grounding: OFF (34,916 unique bodies carry exactly {model, state, questions})

**Late sends.** If another stage sends a frozen item before Run 8 does, the item is dropped (by id, label-free) and listed as a deviation; nothing else changes.

**Items used.** The first n items of each dataset's fixed order. Jev 1.13 and the chat model: CLINC-V 1,500, LEDGAR the first 800 in scope (only 555 exist; Section 9), MetaTool all 399. Vendors: CLINC-V 600, LEDGAR 400 in scope, MetaTool 399. Arm 7 wrapper cells: the first 400 of CLINC-V and MetaTool, paraphrase 0. Arm 6: the first 2,000 in scope. LEDGAR and the vendor CLINC-V cells were cut from the planned 1,500 / 800 / 800 to meet the $25 target (Section 9).

## 3. Requests

Every request is built by an existing builder on the dataset's dev namespace (option order permuted by `seed_of(item id)`, the two dev paraphrases). Pools: draw 0 is the dev pool order (CLINC: every in-scope train row, 100 per class, in a seeded order). Retrieval is the dense kNN-20 (`bge-small-en-v1.5`, at most 3 shown per label, `_crit` description format). Paraphrases 0 and 1 unless stated.

* **Noise (arm 1).** On the draw-0 pool at P = 100, one seeded permutation of the pool fixes the corrupted rows; the first ⌊ρN⌉ are corrupted for ρ = 10, 30, 50% (nested). **Uniform:** the wrong label is drawn from the K − 1 other classes. **Confusable:** it is drawn from the 3 classes whose pool centroids are nearest to the true class (cosine). Same rows in both. On LEDGAR (long texts, the cost driver) only the 30% cells and the two audit cells are sent; the 10% and 50% doses run on CLINC-V and MetaTool. Retrieval ranks the same texts; the stored (possibly wrong) labels decide grouping and display, as in a real pool. **Audit (C30 pool, 10% of the pool):** *top* restores the true labels of the 10% of pool rows retrieved most often in the top 20 of the frozen fresh items (label-free); *random* restores a seeded random 10%.
* **X3 (arm 2).** Run 4's rule unchanged (`stages/run4.x3_arm_make`): TF-IDF kNN-20 display, the 3 gold-labelled shown examples, seeded order and rivals; clean, dist 2, dist 3, same 2, same 3. Analysed on items with exactly 3 gold examples shown; vendors and the chat model receive only those items.
* **Definitions (arm 2).** `r9_batch3.rename_variant`: ids alone, ids + definitions, names + definitions; LEDGAR uses the Run 3 blind definitions, MetaTool its own tool descriptions. **Blind control (arm 7):** names + the round-10 paraphrased MetaTool definitions.
* **Label budget (arm 3).** kNN-20 from the first P per class of draw s, P ∈ {5, 20, 100}, s ∈ {0, 1, 2}. Draws 1 and 2 sample each class's population (`run8pool/<ns>/<s>/<class>`) after removing rows that twin any Run 8 item. CLINC's population is exactly 100 per class, so its P = 100 draws hold the same rows: no pool-draw variance at 100 on CLINC. Local systems from pool labels only (`stages/run4` fitters): tuned LR, nearest centroid, frozen vote (P = 100), prior-corrected with the Run 3 prior (LEDGAR; CLINC is balanced, no correction). Products as Gate 2 G5: argmax of (bare + 0.001) ⊙ (local + 0.001) ⊙ …, per paraphrase.
* **Baselines (arm 4).** Label-matched random: random pool texts with the kNN-20's label multiset (`r8_retrieval.label_matched_examples`). Fixed 1-shot: the first draw-0 example of every class, the same for every item. Contextual calibration: three content-free inputs ("N/A", "[MASK]", "None") per paraphrase; bare probabilities divided by their mean. Batch calibration: bare probabilities divided by their mean over the dataset's items. Both local.
* **Natural pool (arm 5).** 2,500 LEDGAR rows (100 × 25) sampled uniformly from the population, so classes appear at their natural shares; kNN-20 from it; local product fitted on it with the population shares as prior.
* **Time split (arm 6).** Pool: a uniform sample of 800 in-scope complaints received in 2023 (natural shares). Test: 6,000 seeded 2024 rows at stream rows ≥ 400,000, Gate rules, R1, R2, then the 8-product label filter. Systems as round 15: bare, kNN-20 prompt, product with the 2023 shares, product re-targeted to shares re-estimated by EM on the bare outputs (label-free), LR.
* **Small controls (arm 7, paraphrase 0).** Five persona and five politeness stimuli (`phrasing_levers_r10.json`), each also as a length-matched neutral prefix (`r8_retrieval.filler_sentence`); the capitals line and its padded twin; the probe plus 7 unrelated questions in five wordings (W0 = the T8 set, W1 to W4 written before any Run 8 request, same types and answer sets); true and shuffled class shares (`prior_sentence`, `shuffled_priors`) on LEDGAR.
* **Latency (arm 8).** CLINC items 0 to 199, bare and kNN-20 interleaved, one request in flight; items 200 to 599 with 8 in flight. Repeat indices 101 and 102 force new calls of requests identical to the main run's. Local compute (query embedding plus dense top-20) is timed on the same machine.

## 4. Hypotheses

**Common definitions.** Item value: the mean over the paraphrases of [argmax = gold], read in the request's own option order (ids mapped back). Contrasts are paired by item, in accuracy points. **Primary cluster unit: the gold class**, resampled within dataset (near-duplicate groups secondary; arm 6 uses groups as primary, 8 classes). Pooling: the dataset-equal mean of per-dataset paired means; a pooled draw is the mean of independent per-dataset draws. Pool draws (arm 3) and stimuli / wordings (arm 7, chat W) are resampled with the classes (draws independently per dataset; stimuli shared across datasets). 20,000 draws for families, 10,000 for secondary; seed 20261120 plus a fixed offset. Holm (`stages/gate.holm`) at family-wise α = 0.05 within each family. No item-level-only result is ever called confirmed.

### Family J (Jev 1.13; Holm over 12)

| Test | Estimand | Kind | Datasets |
|---|---|---|---|
| N1 | C30 − clean kNN-20 | harm | CLINC-V, LEDGAR, MetaTool |
| N2 | U30 − clean | harm | the same |
| N3 | C30 − U30 | harm (confusable worse) | the same |
| N4 | C30 − bare | two-sided | the same |
| N5 | audit-top − audit-random (C30 pool) | superiority | the same |
| T1 | ids + defs − names + defs | non-inferiority, −2 | LEDGAR, MetaTool |
| T2 | mean over k = 2, 3 of (same k − dist k) | harm | CLINC-V, LEDGAR, MetaTool |
| T3 | kNN-20 (100 per class) − bare | superiority | the same |
| L1 | bare × vote × LR at 100 − prompt at 100, draws resampled | equivalence ±1 (TOST) | CLINC-V, LEDGAR |
| L2 | bare × centroid at 5 − prompt at 5, draws resampled | non-inferiority, −1.5 | CLINC-V, LEDGAR |
| L3 | prompt at 5 − bare, draws resampled | superiority | CLINC-V, LEDGAR |
| S1 | kNN-20 from the natural-share pool − bare | superiority | LEDGAR |

### Family W (Jev 1.13, arm 7; Holm over 6)

| Test | Estimand | Kind | Datasets |
|---|---|---|---|
| W1 | capitals − bare | TOST ±2 | CLINC-V, MetaTool |
| W2 | packed (k = 8) − bare, 5 wordings resampled | TOST ±2 | CLINC-V, MetaTool |
| W3 | true shares − bare | superiority | LEDGAR |
| W4 | shuffled shares − bare | harm | LEDGAR |
| W5 | persona − neutral pad AND politeness − neutral pad, 5 stimuli resampled | TOST ±2, intersection-union | CLINC-V, MetaTool |
| W6 | names + blind definitions − names | superiority | MetaTool |

### Families V (each vendor model; Holm over 4) and the joint transfer rule

T1, T2, T3 as in J, and **N1** (C30 − clean), on the vendor items. **Transfer rule (joint correction, fixed now):** Holm over all 6 × 4 = 24 vendor tests together. A claim **transfers** if it is confirmed under this joint correction on **at least 4 of the 6** models and no model is opposite (90% interval wholly on the wrong side; for T1, below −2). It **partially transfers** with 1 to 3 joint confirmations, or ≥ 4 with an opposite model; otherwise it **does not transfer**. A model that fails its pilot counts as not confirmed. The per-model Holm count and Jev 1.13's decision are reported beside it.

### Family C (gpt-6-luna chat, MetaTool; Holm over 6)

T1, T2, T3, N1 as above; **D** ids + defs − ids > +10 points; **W** persona and politeness each TOST ±2 vs bare (5 stimuli resampled, paraphrase 0). **Reading rule** per rule: *not specific to typed decision APIs* if confirmed on the chat model; *specific to typed APIs on this evidence* if the chat model is opposite (for W: "not equivalent"); otherwise *not resolved*. One chat model and one dataset: the reading is worded as such.

## 5. Decision words and qualifiers

Superiority / harm: **confirmed** (harm) or **not confirmed**. Non-inferiority: **non-inferior** or **not shown non-inferior**. TOST: **equivalent**, **not equivalent** (90% interval wholly outside the margin) or **not shown equivalent**. N4: **higher / lower than bare** or **not separated**. Qualifiers (never change a decision): "not consistent across datasets" (a dataset's estimate on the wrong side), "not consistent across paraphrases". "Not confirmed" is never written as "no effect".

## 6. Secondary (pre-specified; no correction)

Every family test with near-duplicate-group clusters and per paraphrase; noise dose curves (U and C at 10 / 30 / 50 vs clean and vs bare), audit gains vs C30, and N1, N2 **stratified by the bare call's top-1 probability** (> 0.8, 0.5 to 0.8, < 0.5; datasets with ≥ 10 items in the bin); X3 components; ids + defs − ids; vendor and chat interactions with Jev 1.13 on the same items; OpenAI Decisions with refusals scored as errors; the **labelling-cost curve** (prompt, LR, centroid, products at 5 / 20 / 100 vs prompt and bare, per dataset, draws resampled; L1 and L2 at draw 0 only); baselines (kNN − label-matched, label-matched − bare, fixed 1-shot − bare, kNN − fixed, calibrated bare − bare, kNN − calibrated); natural vs balanced pool and the natural-pool product; arm 6 contrasts (prompt − bare, product with EM shares − product with 2023 shares, each product − prompt) with macro-F1, worst-class recall and TV distances of the share estimates; persona / politeness / padding vs bare; MetaTool own − blind descriptions; latency quantiles with bootstrap intervals. Descriptive: accuracy per model, dataset and condition; returned model ids; billed tokens and $ per 1,000 decisions; feasibility counts; noise bookkeeping.

## 7. Power (normal approximation; planning values shrunk 50% for superiority / harm, full difference for NI / TOST)

| Model | Test | Planned effect (points) | Pooled SE | Power at α/12 | at α/4 | at α | Source of the planning value |
|---|---|---|---|---|---|---|---|
| Jev 1.13 (n: CLINC-V 1,500; LEDGAR 800 in scope; MetaTool 399) | N1 | -1.33 | 0.38 | 0.81 | 0.90 | 0.97 | dev N110 / round-6 30% wrong pool labels -1.8 to -4.9, halved |
| Jev 1.13 (n: CLINC-V 1,500; LEDGAR 800 in scope; MetaTool 399) | N2 | -1.07 | 0.36 | 0.63 | 0.77 | 0.91 | dev 30% uniform -0.5 to -3.5, halved |
| Jev 1.13 (n: CLINC-V 1,500; LEDGAR 800 in scope; MetaTool 399) | N3 | -0.37 | 0.29 | 0.08 | 0.16 | 0.35 | N110: confusable 1.3-1.5x uniform, halved |
| Jev 1.13 (n: CLINC-V 1,500; LEDGAR 800 in scope; MetaTool 399) | N5 | +0.37 | 0.25 | 0.12 | 0.22 | 0.43 | assumption: audit-top fixes ~2x the retrieved wrong labels |
| Jev 1.13 (n: CLINC-V 1,500; LEDGAR 800 in scope; MetaTool 399) | T1 | -0.85 | 0.53 | 0.32 | 0.47 | 0.70 | Run 3 H3b (ids+defs - names+defs; LEDGAR -2.4), full difference |
| Jev 1.13 (n: CLINC-V 1,500; LEDGAR 800 in scope; MetaTool 399) | T2 | -4.87 | 0.73 | 1.00 | 1.00 | 1.00 | Run 4 X3b per dataset, halved (CLINC: MASSIVE-like) |
| Jev 1.13 (n: CLINC-V 1,500; LEDGAR 800 in scope; MetaTool 399) | T3 | +2.73 | 0.73 | 0.86 | 0.93 | 0.98 | Gate T1 / Run 4 X1 retrieval gains, halved |
| Jev 1.13 (n: CLINC-V 1,500; LEDGAR 800 in scope; MetaTool 399) | L1 | -0.35 | 0.31 | 0.25 | 0.42 | 0.67 | Run 4 X1b -0.7 pooled (full difference); draws averaged |
| Jev 1.13 (n: CLINC-V 1,500; LEDGAR 800 in scope; MetaTool 399) | L2 | -0.15 | 0.61 | 0.33 | 0.49 | 0.71 | Run 4 X1a_cent (+1.0 MASSIVE, -0.8 LEDGAR), full difference |
| Jev 1.13 (n: CLINC-V 1,500; LEDGAR 800 in scope; MetaTool 399) | L3 | +0.95 | 0.61 | 0.14 | 0.25 | 0.46 | Run 3 H4 prompt5 - bare (+3.3 MASSIVE, +0.7 LEDGAR), halved |
| each vendor model (n: 600 / 400 / 399) | N1 | -1.33 | 0.45 | 0.64 | 0.77 | 0.91 | dev N110 / round-6 30% wrong pool labels -1.8 to -4.9, halved |
| each vendor model (n: 600 / 400 / 399) | T1 | -0.85 | 0.60 | 0.23 | 0.37 | 0.60 | Run 3 H3b (ids+defs - names+defs; LEDGAR -2.4), full difference |
| each vendor model (n: 600 / 400 / 399) | T2 | -4.87 | 0.83 | 1.00 | 1.00 | 1.00 | Run 4 X3b per dataset, halved (CLINC: MASSIVE-like) |
| each vendor model (n: 600 / 400 / 399) | T3 | +2.73 | 0.83 | 0.74 | 0.85 | 0.95 | Gate T1 / Run 4 X1 retrieval gains, halved |

**Reading the power table.** T2, T3 and N1 are well powered on Jev and on each vendor. **N3, N5, L1, L2, L3 and T1 are not** (power 0.08 to 0.33 at the Bonferroni level α/12; 0.35 to 0.71 at α, the level Holm reaches if the others reject first). They stay in the family because the reviewers asked for exactly these contrasts, and a non-rejection is reported as "not shown", never as "no difference". L1's SE (0.31) is about half of the 0.61 that R1 quoted for the earlier pools, because CLINC-V's 150 classes put no class-level term into the SE; equivalence within ±1 is reachable only if the true difference is near 0. Planning SEs assume Jev-like item variability for the vendors. The class-cluster bootstrap is close to nominal at 150 classes (CLINC-V) and about 2x liberal at 20 to 25 classes (rounds 16 and 17); MetaTool and LEDGAR enter every pooled test with CLINC-V.

**Audit design fact (label-free, `--dry`).** In the C30 pools, 30.4% (CLINC-V), 30.9% (LEDGAR) and 30.6% (MetaTool) of the retrieved examples carry a wrong label. Auditing the 10% most-retrieved rows cuts that to 20.8 / 18.0 / 20.5%; auditing a random 10% cuts it to 27.5 / 28.3 / 27.6%.
## 8. Validity and deviations

Only items complete in every condition of a contrast enter; a cell is valid with ≥ 98% complete items after one re-send of failures. Protocol failures (reported, not silently re-run): a manifest or digest that does not verify; a returned model id other than the pin; a cell below 98%; spend above a cap or the ceiling. A model that fails its 20-request pilot is dropped and reported. Every deviation is tabulated with its reason and effect. If an analysis bug is found after unsealing, both results are reported and the frozen code's output stays primary unless it is undefined.

## 9. Budget, guards and cuts

| Model | Arm | Dataset | Requests | Shared | New | Est. tokens | Est. $ |
|---|---|---|---|---|---|---|---|
| jev-1.13 | 1 | clinc_v | 24,000 | 3,696 | 20,304 | 31,896,537 | 1.3397 |
| jev-1.13 | 1 | ledgar | 12,192 | 2,610 | 9,582 | 27,402,606 | 1.1509 |
| jev-1.13 | 1 | metatool | 6,384 | 1,006 | 5,378 | 4,700,750 | 0.1974 |
| jev-1.13 | 2 | clinc_v | 21,000 | 30 | 20,970 | 32,239,964 | 1.3541 |
| jev-1.13 | 2 | ledgar | 30,480 | 240 | 30,240 | 54,820,763 | 2.3025 |
| jev-1.13 | 2 | metatool | 7,980 | 90 | 7,890 | 6,832,503 | 0.2870 |
| jev-1.13 | 3 | clinc_v | 24,000 | 6,004 | 17,996 | 29,006,745 | 1.2183 |
| jev-1.13 | 3 | ledgar | 24,384 | 0 | 24,384 | 73,728,376 | 3.0966 |
| jev-1.13 | 4 | clinc_v | 6,000 | 0 | 6,000 | 15,203,432 | 0.6385 |
| jev-1.13 | 4 | ledgar | 6,096 | 0 | 6,096 | 18,211,636 | 0.7649 |
| jev-1.13 | 4cf | clinc_v | 6 | 0 | 6 | 8,621 | 0.0004 |
| jev-1.13 | 4cf | ledgar | 6 | 0 | 6 | 3,985 | 0.0002 |
| jev-1.13 | 4cf | metatool | 6 | 0 | 6 | 3,271 | 0.0001 |
| jev-1.13 | 5 | ledgar | 3,048 | 0 | 3,048 | 7,537,543 | 0.3166 |
| jev-1.13 | 6 | cfpb2 | 8,988 | 0 | 8,988 | 8,998,331 | 0.3779 |
| jev-1.13 | 7 | clinc_v | 10,800 | 400 | 10,400 | 15,583,825 | 0.6545 |
| jev-1.13 | 7 | ledgar | 6,096 | 0 | 6,096 | 5,407,858 | 0.2271 |
| jev-1.13 | 7 | metatool | 11,571 | 399 | 11,172 | 7,182,017 | 0.3016 |
| jev-1.13 | 8 | clinc_v | 1,200 | 0 | 1,200 | 1,769,153 | 0.0743 |
| decider | 2 | clinc_v | 9,600 | 16 | 9,584 | 11,256,700 | 0.2251 |
| decider | 2 | ledgar | 16,764 | 120 | 16,644 | 24,298,053 | 0.4860 |
| decider | 2 | metatool | 8,778 | 90 | 8,688 | 5,731,739 | 0.1146 |
| decider-flash | 2 | clinc_v | 9,600 | 16 | 9,584 | 11,256,700 | 0.1126 |
| decider-flash | 2 | ledgar | 16,764 | 120 | 16,644 | 24,298,053 | 0.2430 |
| decider-flash | 2 | metatool | 8,778 | 90 | 8,688 | 5,731,739 | 0.0573 |
| luna-decisions | 2 | clinc_v | 9,600 | 16 | 9,584 | 11,958,103 | 1.1958 |
| luna-decisions | 2 | ledgar | 16,764 | 120 | 16,644 | 25,811,922 | 2.5812 |
| luna-decisions | 2 | metatool | 8,778 | 90 | 8,688 | 6,088,900 | 0.6089 |
| ms-decision-1 | 2 | clinc_v | 9,600 | 16 | 9,584 | 10,665,775 | 0.4480 |
| ms-decision-1 | 2 | ledgar | 16,764 | 120 | 16,644 | 23,022,686 | 0.9670 |
| ms-decision-1 | 2 | metatool | 8,778 | 90 | 8,688 | 5,430,651 | 0.2281 |
| d1-ultra | 2 | clinc_v | 9,600 | 16 | 9,584 | 8,634,964 | 0.3627 |
| d1-ultra | 2 | ledgar | 16,764 | 120 | 16,644 | 18,639,765 | 0.7829 |
| d1-ultra | 2 | metatool | 8,778 | 90 | 8,688 | 4,396,431 | 0.1847 |
| kev-4b | 2 | clinc_v | 9,600 | 16 | 9,584 | 9,078,205 | 0.3813 |
| kev-4b | 2 | ledgar | 16,764 | 120 | 16,644 | 19,596,202 | 0.8230 |
| kev-4b | 2 | metatool | 8,778 | 90 | 8,688 | 4,622,137 | 0.1941 |
| luna-logprob | 2b | metatool | 12,768 | 90 | 12,678 | 5,634,500 | 0.5698 |
| **jev-1.13** | all | | | | | | **14.3026** (cap $21.4539) |
| **decider** | all | | | | | | **0.8257** (cap $1.2386) |
| **decider-flash** | all | | | | | | **0.4129** (cap $0.6193) |
| **luna-decisions** | all | | | | | | **4.3859** (cap $6.5788) |
| **ms-decision-1** | all | | | | | | **1.6430** (cap $2.4645) |
| **d1-ultra** | all | | | | | | **1.3302** (cap $1.9953) |
| **kev-4b** | all | | | | | | **1.3985** (cap $2.0977) |
| **luna-logprob** | all | | | | | | **0.5698** (cap $0.8547) |

TOTAL estimate $24.8685 (target <= $25); caps $37.3028; OpenRouter estimate $4.3716, caps $6.5575 (<= $8: OK); chat $0.5698 (cap $5)


**Send order.** Per model, items are cut into chunks of 100 in a seeded order (`run8items/<model>/<dataset>`, chunks of all datasets shuffled together, `run8chunks/<model>`); every condition of a chunk's items is sent together in a shuffled order, so conditions are interleaved in time and drift affects them alike. The first 20 requests of the first chunk, stratified over conditions, are the pilot. Vendors run in parallel workers (TypeSafe; Perplexity; OpenAI; OpenRouter), models of one vendor one after another; the Jev worker sends the latency block last.

**Guards.** `JPL_SPEND_CEILING_USD` = ledger at launch + $30 (hard ceiling), checked on every send. Per-model cap = 1.5 × the frozen estimate (the chat model at most $5). OpenRouter: at most $8 together, and credit ≥ the model's remaining cap + $2 before its pilot and its full send (free balance call). `--live` refuses if the frozen total exceeds $25. Perplexity web grounding off (checked on every body and response); OpenRouter `allow_fallbacks: false`; OpenAI refusals logged.

**Cuts (made before freezing, from the first dry run).** The first dry run priced the plan at $49.57 (OpenRouter $12.39, above its $8 cap). No arm was dropped. Instead: (1) the vendor estimator was calibrated (Jev estimate × 1.25 × the model's largest billed / Jev ratio in Run 5, 0.47 to 0.65), where the first run had used the larger of Jev's formula and the JSON length / 3.6; (2) LEDGAR, the cost driver (about 2,500 to 3,000 Jev tokens per request with examples), was cut from 1,500 to 800 in-scope items for Jev and from 800 to 400 for the vendors; (3) LEDGAR's noise cells were restricted to the 30% cells and the two audit cells (the 10% and 50% doses stay on CLINC-V and MetaTool); (4) the vendors' CLINC-V cells were cut from 800 to 600 items. Final estimate $24.87 (target $25). Ledger at this dry run: $46.199 (after Run 7). Arm 6 (a second time split) is **feasible** with the project's CFPB loader (2023 pool, 2024 traffic) and is run.
**Pre-send deviations (before any Run 8 request; ledger unchanged at $46.199).**

1. Freeze 1 (12:23:53 UTC) was superseded at 12:24:22 UTC: `launch_run8.py` could not decode the process listing (cp1255). It now decodes as UTF-8; nothing else changed.
2. Freeze 2 was superseded after the first launch attempt, which every worker refused at the digest check. Unsealing showed that LEDGAR has **555** in-scope fresh items, not about 2,200. All of them sit after sealed position 2,860, behind the out-of-scope items Run 4 skipped. The dry run had digested only the first 1,982 sealed items (a margin over the expected in-scope depth), so no in-scope item had a frozen digest. A debug comparison found every LEDGAR request identical between the sealed and unsealed builds. Fix: the dry run now digests every sealed fresh item.
3. **Consequences.** LEDGAR n is **555** for Jev (planned 800) and 400 for the vendors (as planned), so LEDGAR's SEs are about 20% larger than in Section 7 for Jev. The dry-run prices for LEDGAR use out-of-scope stand-ins of similar length; the caps are unchanged. The Jev worker had already run the unsealed CFPB-2 stream pass in that attempt (a label-reading step that happens after the chain verifies); no response was seen and no design choice depends on it.
## 10. Commands

```
python -m jev_prompt_lab.stages.run8 --cfpb-scan            # label-free stream pass (arm 6), no API call
python -m jev_prompt_lab.stages.run8 --dry --write-items     # fresh proof, cache-miss proof, checks, power, cost; no API call
python -m jev_prompt_lab.stages.run8 --mock --items 40 --out-dir <scratch>
python scripts/freeze_manifest_run8.py
bash scripts/run_run8.sh --plan
bash scripts/run_run8.sh                                     # PAID, after Run 7 has finished
```

## 11. ADDENDUM, 2026-11-10: "what hurts" on every model (H1, H2, H3)

Requested by the coordinator on 2026-11-10, for the author: every "what hurts" result should be tested on the other models too. This addendum was written, and the manifest re-frozen, **before any request of H1 or H2 was sent**. Requests of the original arms had already been sent under freeze 3: Jev 1.13's whole plan, and the first chunks of Decider, OpenAI Decisions and d1-ultra. None of those requests changes, and no Run 8 result had been analysed when this addendum was written. It is an addendum, not a deviation.

**H1, placement (Don't 6), on fresh items.** Run 7 E6a's design, unchanged in its builders (`stages/run7.place_aeq`, `place_bn`; `stages/run6.x3_examples`; Run 4's X3 rule). The X3 display and the relabelled gold examples (dist / same, k = 2, 3) are written in two ways. **Aeq** is placement A with every option description padded with a neutral filler to the same length L. **Bn** is placement B (a labelled block in the instruction) with every description the same filler of length L.
* Datasets: CLINC-V (the first 200 fresh items, then those with 3 gold examples shown; cut from 400 on cost, see Budget) and MetaTool (all 399, then the feasible ones). LEDGAR, where Jev showed the effect, is left out on cost: its padded requests run to about 13,000 tokens.
* Paraphrase 0 only. Models: Jev 1.13, the six vendors and, on MetaTool, the chat model.
* **Test H1:** pen(Aeq) − pen(Bn) > 0, where pen(P) is the mean over k = 2, 3 of hit(dist k) − hit(same k). Class clusters, dataset-equal pooling.
* Secondary: pen(A) − pen(Aeq) (the length effect within A, from the x3 cells on paraphrase 0); H1 per dataset and with group clusters.
* Planning: Run 7 E6a is +7.40 on Jev 1.13 (MASSIVE + LEDGAR); a vendor's effect is planned at half, +3.7. Per-model SE is about 1.2 (n about 150 CLINC-V + about 360 MetaTool; item sd 25), so the power for +3.7 at α/12 (the joint level) is about 0.6, and at α about 0.9.

**H2, stale shares (Don't 2).** Run 7 E7a's design: Run 4's CFPB time-split items (2025 pool, 2026 traffic). Run 7's 100 calibration items are removed, leaving 1,900 evaluation items, of which the first 1,000 are used, on paraphrase 0. Requests: bare; the true current shares stated (`S_true`, the shares of the 1,900 evaluation items); last year's shares stated (`S_stale`, the 2025 pool window). These items are **not fresh**: Jev 1.13 answered them in Runs 4 and 7, but no other model has.
* The builders give byte-identical requests, so Jev 1.13's values are Run 7's cached responses (cost 0); Jev's row is a **reference without a decision**.
* **Test H2:** S_stale − S_true < 0 (harm), with class clusters. The p-value is doubled (Run 7's rule: 8 classes, where the class bootstrap is about 2x liberal), and the result is worded as observed-level evidence. A confirmed H2 reads "harm shown on <model>, observed-level (8 classes)".
* No dataset in the loaders combines 20 or more classes with a real time split (the CFPB-2 split of arm 6 also has 8 classes).

**H3, realistic noise on every model.** Already in the frozen plan: every vendor runs the clean and the 30% confusable-noise cells on CLINC-V, LEDGAR and MetaTool (test N1 of family V).

**Families and transfer.**
* Jev 1.13: {H1}.
* Each vendor: {H1, H2}, Holm within the model.
* **Joint transfer rule:** Holm over all 6 × 2 = 12 vendor tests. A claim transfers if it is jointly confirmed on at least 4 of the 6 models and no model is opposite (90% interval wholly on the wrong side). It partially transfers with 1 to 3; otherwise it does not transfer.
* The chat model: {H1, H2}, Holm over 2, read as in Section 4: "holds", "contradicted" or "not resolved".
* The original families (J, W, V, C) and their joint rule are unchanged.

**Budget (addendum rules).**
* **Target.** The $25 target applies to Run 8 as a whole. A launch is refused unless the Run 8 spend so far plus the frozen remaining estimates of that launch's models is at most $25.
* **Why the rule changed.** The dry run prices sealed stand-ins (x3 cells on every item, LEDGAR's out-of-scope items), so its "remaining" figure for a finished model overstates. It showed Jev 1.13 at $10.1, although Jev's original plan is complete; Jev's true remainder is its H1 cells, about $1.1.
* **OpenRouter.** The run-wide $8 cap and the credit checks are unchanged. Each OpenRouter model's cap is now 1.25 × its estimate: the vendor token estimates already carry a 1.25 margin, and the pilots measured 0.74 to 0.84 of the estimate.
* **Cuts.** The low-priority arms (8, 7, 6) were Jev-only and had already been sent, so the cut came from the new arm: H1 on CLINC-V went from 400 to 200 items.
* **Execution note (no design change).** The vendor workers are run one vendor at a time. With four processes writing the shared SQLite cache, a slow, rate-limited writer held the write lock most of the time and starved the others.

**Addendum cost (dry run 6, 2026-11-10; vendor and chat estimates calibrated as in Section 9).**

| Model | Arm | Dataset | New requests | Est. tokens | Est. $ |
|---|---|---|---|---|---|
| jev-1.13 | H1 | clinc_v | 1,594 | 9,558,716 | 0.4015 |
| jev-1.13 | H1 | metatool | 3,106 | 7,502,093 | 0.3151 |
| jev-1.13 | H2 | cfpbt | 0 | 0 | 0.0000 |
| decider | H1 | clinc_v | 1,594 | 7,287,704 | 0.1458 |
| decider | H1 | metatool | 3,106 | 5,718,846 | 0.1144 |
| decider | H2 | cfpbt | 3,000 | 2,080,180 | 0.0416 |
| decider-flash | H1 | clinc_v | 1,594 | 7,287,704 | 0.0729 |
| decider-flash | H1 | metatool | 3,106 | 5,718,846 | 0.0572 |
| decider-flash | H2 | cfpbt | 3,000 | 2,080,180 | 0.0208 |
| luna-decisions | H1 | clinc_v | 1,594 | 7,741,771 | 0.7742 |
| luna-decisions | H1 | metatool | 3,106 | 6,075,137 | 0.6075 |
| luna-decisions | H2 | cfpbt | 3,000 | 2,210,340 | 0.2210 |
| ms-decision-1 | H1 | clinc_v | 1,594 | 6,905,347 | 0.2900 |
| ms-decision-1 | H1 | metatool | 3,106 | 5,418,720 | 0.2276 |
| ms-decision-1 | H2 | cfpbt | 3,000 | 1,970,685 | 0.0828 |
| d1-ultra | H1 | clinc_v | 1,594 | 5,591,049 | 0.2348 |
| d1-ultra | H1 | metatool | 3,106 | 4,387,178 | 0.1843 |
| d1-ultra | H2 | cfpbt | 3,000 | 1,595,258 | 0.0670 |
| kev-4b | H1 | clinc_v | 1,594 | 5,877,826 | 0.2469 |
| kev-4b | H1 | metatool | 3,106 | 4,612,252 | 0.1937 |
| kev-4b | H2 | cfpbt | 3,000 | 1,677,573 | 0.0705 |
| luna-logprob | H1 | metatool | 3,106 | 8,211,819 | 0.8227 |
| luna-logprob | H2 | cfpbt | 3,000 | 1,140,440 | 0.1155 |

Remaining estimate for the whole run, by model (new requests not yet answered; Jev 1.13's figure counts sealed stand-ins, its true remainder is its H1 cells, about \.72): Decider \.08, Decider Flash \.56, OpenAI Decisions \.99, Microsoft-Decision-1 \.24, d1-ultra \.82, Kev-4B \.91, chat model \.51. With the \.31 already spent, the projected total is about **\.1** (target \). The OpenRouter caps (1.25x) sum to \.46 (at most \).

## 12. ADDENDUM 2, 2026-11-10: the chat model's readout (arm 2b)

The chat model (gpt-6-luna via chat) failed its 20-request pilot at 14:21 UTC. Every pilot request returned HTTP 400, "Invalid value for 'top_logprobs': must be less than or equal to 5": OpenAI now caps `top_logprobs` at 5 for this model, and the frozen backend asks for 20. Nothing was billed, and no chat-model response exists.

**Change, made before any chat-model request.** The same prompt (`openai_compat.render_prompt`), with `top_logprobs: 5`, in a Run 8-local variant of the frozen backend (`stages/run8._chat_backend_cls`) under a new cache id (`gpt-6-luna#chat-lp5-none`).
* The readout renormalises over the option letters that appear among the top 5 tokens; the other options get 0.
* **Every Run 8 test uses accuracy** (the first-max option), and the model's top-1 token is always among the top 5. The decision a test reads is therefore the same as under a 20-letter readout.
* If no option letter is among the top 5, the request fails and is counted.
* Log-probability summaries for the chat model would be truncated, and none is reported.
* Everything else in Sections 4 and 11 for the chat model is unchanged.

## 13. ADDENDUM 3, 2026-11-10: the chat model's reply length

The second pilot (17:51 UTC) also failed before any billed response. All 20 requests returned HTTP 400, "Could not finish the message because max_tokens or model output limit was reached": the API now rejects a reply cut at `max_completion_tokens: 1`.

**Change, made before any chat-model response.** `max_completion_tokens: 16`. The readout is unchanged: the option letters among the top 5 log-probabilities of the **first** output token, renormalised. A reply that bills reasoning tokens still stops the model. The added output is at most 15 tokens a call, about $0.15 over the arm, within its cap. Request digests and cache keys are unchanged, because the reply length is not part of the request.