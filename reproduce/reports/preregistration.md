# Pre-registration: confirmatory (Gate) run, workstream W6

Date: 2026-11-08. Model: Jev 1.13 (`jev-1.13.0`, returned model ID checked on every response). Code: `src/jev_prompt_lab/stages/gate.py` (arms, analysis) and `src/jev_prompt_lab/datasets/gate.py` (items). Freeze: `scripts/freeze_manifest.py` writes `registry/freeze/manifest_<UTC>.json` with SHA-256 hashes of this file, everything in `registry/` and every module the requests and the analysis are built from. `stages/gate.py --live` and `--analyze` refuse to run if `--verify` fails, or if the label-free digest of any dataset's confirmatory items differs from `registry/freeze/gate_items.json`.

This run is confirmatory. Everything before it is exploratory (dev splits, registry rows written after results, a floor tuned on its own nulls; `reports/audit_notes/stats_design_audit.md` §8). The run is done once. Every outcome is reported, including the ones that go against the paper.

## 0. What was looked at before freezing

Nothing about a confirmatory item's label, and no model output on any confirmatory item. Before the freeze I looked at:

* split names, row counts and column names of the test splits;
* for CFPB, the dates and the presence of a narrative in stream rows 80,000 to 239,999 (not the product);
* the number of confirmatory candidates removed as twins of a pool text or a dev item, and the near-duplicate groups among them (texts only);
* how many confirmatory requests were already in the response cache (a cache-key lookup, which reads no response);
* token-count estimates of the requests (`--dry`, mock estimator, cache opened read-only).

Labels are sealed in code. `datasets/gate.py` sets gold to `<sealed>` and reads no label column unless `unseal=True`. `unseal=True` is accepted only from `stages/gate.py`, after the manifest verifies.

One exception concerns reserve-type holdouts (MetaTool). The registered reservation (`prod_ext._reserve`, 2026-11-08) stratifies clusters by class. Rebuilding it therefore reads the label column inside the dev builder, exactly as when `registry/datasets/gate_holdout.json` was written. No new statistic is computed from those labels. The rebuilt holdout is checked against the registered key digest and row count.

Every planning number below comes from dev data: cached dev responses, `experiments/results/*.csv`, `r8_mde.csv` and `reports/audit_notes/round8/rigor_results.md`.

## 1. Claims under test

The run confirms or refutes the claims that the paper (v3, and the v4 rewrite in `reports/Improvement plan v4.md`) would make in its abstract and decision guide. It also addresses what the v3 methodologist asked for (`paper/reviews/raw_v3_R1_methodologist.md`):

* E1: a vote fixed in advance, with a stated equivalence margin;
* E3: vote and model under the same corruption (exploratory here);
* E7: a frozen, tagged confirmatory run on untouched splits;
* E8: names against definitions within one dataset;
* W8: decoration equivalence with a margin and multiplicity;
* W10: priors.

| H | Claim in the paper | Why it is decisive |
|---|---|---|
| H1 | Retrieved labelled neighbours raise accuracy over bare option names | The central practical lever; R1 keeps only "the existence of retrieval gains on all-77 and CLINC150" |
| H2 | On short, balanced intent sets the retrieval prompt adds nothing over a free kNN vote | The new mechanism claim; R1 W4: best-of-11 selected on the evaluation items, no margin |
| H3 | Where the bare model brings knowledge, the prompt beats the vote | The other half of the vote story |
| H4 | The model follows its nearest neighbours: three wrong top-neighbour labels reduce accuracy | Mechanism behind pool poisoning (Sections 5.2 and 7.4) |
| H5 | Stated class shares are real information on skewed sets: true shares beat shuffled shares | Replaces "priors move the model" (v3 W10; audit C3) |
| H6 | Persona, emphasis and politeness are equivalent to the bare instruction | The "decoration does nothing" claim (v3 W8: only 8/12 under clustering) |
| H7 | Definitions help readable but specialised names, and with definitions, names carry nothing extra | Replaces "definitions help only for cryptic names" (W9); the within-dataset test R1 E8 asks for |
| H8 | Unrelated companion questions in the same request do not move the probe | The isolation claim behind the billing advice (Section 8.4) |

Out of scope (budget or design), so no claim in the paper may be called confirmed on their basis:

* attacks and defenses;
* the fresh no-op battery (N78b);
* abstention with "none of these";
* label-budget crossovers with supervised peers;
* LEDGAR and other near-ceiling sets;
* the 14-dataset light battery, apart from MetaTool.

## 2. Frozen pipeline

* **Requests.** Every arm is built by the dev request builder itself (table below); `tests/test_gate.py` checks that the Gate wrapper and the dev builder give byte-identical control and treatment requests for the same item. Two instruction paraphrases per dataset (`instr[0]`, `instr[1]`, the dev texts), option order permuted by `seed_of(item.id)` as in dev, the same option names and option order as the dev namespace.
* **Pools.** The dev pools, unchanged: the first 100 per class of the dev builder's train-side remainder (CLINC150: 80 per class from outside the dev zone; MetaTool: the dev universe). Nothing from a confirmatory split enters a pool.
* **Retrievers.** TF-IDF: the vectorizer is fitted exactly as in dev (word 1-2-grams, sublinear tf, on pool plus DEV item texts; CLINC150 on the pool only), so no confirmatory text enters it. Dense: `BAAI/bge-small-en-v1.5` (fastembed), L2-normalised, cosine. Top-20 neighbours, at most 3 shown per label (10 for binary), placed in the option descriptions as `Examples: "..."; "..."` (`prodtransfer._crit`).
* **Fixed vote (H2, H3).** Dense neighbours from the same pool. The rule:
  * Take the top 10 neighbours.
  * Weight each by max(cos, 0) + 1e-6/(rank+1).
  * Add 1e-3 smoothing per class and normalise.
  * Multiply by prior(c) / pool_share(c), with prior = class shares among the train rows that are not dev items, and renormalise.

  This is `vote10d_pc` of `experiments/analysis_r8b.py`. It was chosen on dev only, as the dense variant with the highest mean dev accuracy over the 15 dev cells (0.870, against 0.838 to 0.862 for the other five). It is frozen here, so the best-of-11 selection on the scored items (R1 W4.1) is gone.
* **Model and engine.** `jev-1.13.0`, response cache keyed by the exact wire body (an identical request is never paid twice), the project's runner and budget guard, per-arm spend cap $1.50, run refused if the calibrated estimate exceeds $8.

| Arm builder | Dev function (unchanged) | Dev result it reproduces |
|---|---|---|
| TF-IDF kNN-20 | `prodtransfer.gk_arm(ns, 20, 100)` | `prodtransfer_r6*.csv` `{ds}_gk20_P100`; `s1_r4_clinc.csv` `C_gk20` |
| dense kNN-20 | `r8_retrieval.examples_arm(nd, retrieved_examples(nd, item, 100, 20))` | `r8_retrieval_dense.csv` `{ds}_gk20_dense_P100` |
| top-3 wrong | `r8_mechanism.corrupted_arm(ns, pick_top(3), "uniform")` | `r8_n102.csv` `R8M_{ds}_N102_top3_uniform` |
| true vs shuffled shares | `r8_retrieval.priors_entries(d)`, entry `{ds}_prior_true_all_vs_shuffled` | `r8_retrieval_priors.csv` |
| persona / caps / polite | `round7.phrasing_arms(ns)` | `round7.csv` `R7E_{ds}_{k}` |
| 7 companion questions, probe first / last | `r8_mechanism.fan_arm(ns, 8)`, `fan_arm(ns, 8, True)` | `r8_n104.csv` `fan_k8`, `fan_k8_last` |
| definitions | `newdata.defs_arm(ns)` | `newdata_r8` `ND_metatool_defs`, `ND_metatool_c_defs` |

The class shares in H5 are the dev builder's shares over the whole TRAIN split, the same sentence as in dev. They are computed without any confirmatory row.

## 3. Confirmatory data

| Key | Confirmatory source (never opened by a dev stage) | Dev namespace (pool, options, paraphrases) | Rows | Label-defined filter (after unsealing) |
|---|---|---|---|---|
| b77full | PolyAI/banking77 `test` | `prod.b77_subset(None)` (77 intents) | 3,080 | none |
| clinc | clinc/clinc_oos `plus` `test` | `r8_retrieval.clinc_namespace` (150 intents) | 5,500 | in-scope only (4,500) |
| tweetfin | zeroshot/twitter-financial-news-topic `validation` (the held-out split) | `prod.tweetfin` (20 topics) | 4,117 | none |
| cfpb | Mouwiya/cfpb-consumer-complaints stream rows 80,000 to 239,999 with a narrative | `prod.cfpb` (top 8 products of rows 0 to 79,999) | 3,595 | product among the dev top 8 |
| toxicchat | lmsys/toxic-chat `toxicchat0124` `test` | `prod.toxicchat` | 5,083 | none |
| metatool, metatool_c | the MetaTool Gate holdout in `registry/datasets/gate_holdout.json` (60% of clusters, 4,384 rows), readable names and cryptic ids `tool_01..20` | `prod_ext.metatool(cryptic=False/True)` | 4,384 | none |
| ledgar (exploratory) | coastalcph/lex_glue `ledgar` `test` | `prod.ledgar` (top 25 clause types) | 10,000 | clause type among the dev 25 |

CFPB is not a time split. The 10,641 rows of the window received after the dev scan's latest date carry no narrative (CFPB publishes narratives late), so the CFPB set is a block of rows the dev builder never read. It is not free of contamination from before the model's cutoff, and the paper will not call it so.

**Rules.**

1. **Twins are removed, not reassigned.** A candidate is removed if its normalised text (lower case, URLs and $tickers stripped) equals a pool text or the text of a dev item of the same dev namespace, or if its TF-IDF cosine (word 1-2-grams, sublinear tf) to the nearest such text is at least 0.9. The rule is label-agnostic and the pool is not changed.
   * Pool twins would turn retrieval into lookup (`rigor_results.md` N92).
   * Dev-item twins were already answered in dev. The first sealed dry run found 80 ToxicChat bare requests (two paraphrases, so about 40 test texts) already in the cache as dev requests, so this part of the rule was added before freezing. Only the presence of the cache key was checked, not the responses.
2. **One fixed order.** The remaining candidates are sorted by sha1(`gate/<key>/2026-11-08/<row index>`). Every arm uses the first n items of that order after the label-defined filter, so smaller arms are nested in larger ones. There is no stratification, so classes keep their natural prevalence. MetaTool readable and cryptic share one order (the same rows).
3. **Cluster unit for the bootstrap.**
   * With 50 or more options (Banking77 all-77, CLINC150): the gold class.
   * Otherwise: the near-duplicate group of confirmatory items (exact or cosine ≥ 0.9, transitive; `prod.dedup_clusters`). With binary and 8- or 20-class sets, class clustering has too few clusters to be valid (R1 W1a). Near-duplicate groups are the dependence that remains after pool twins are removed.
4. **Freezing the items.** `registry/freeze/gate_items.json` holds, per dataset, the counts and the SHA-256 of the ordered (row index, normalised text) list after twin removal, computed with sealed labels. The live run recomputes it and refuses on any difference.

Counts after pool-twin removal (sealed, `--dry`): see Section 9.

## 4. Primary hypotheses

**Common definitions.**

* **Item value.** The accuracy of an item is the mean over the two paraphrases of [argmax = gold]. Every primary statistic is the mean over items of a paired difference in that accuracy, between the treatment and the reference on the same items.
* **Reference.** The reference is the arm's control, or the fixed vote (whose accuracy is the same for both paraphrases), or another arm's treatment.
* **Units.** Effects are in accuracy points.
* **Planning effect.** For superiority and harm, the planning effect is the dev effect shrunk by 50%. For equivalence and non-inferiority, power is computed at the full dev difference, because shrinking towards zero would flatter an equivalence test.
* **Power.** Power is at the Bonferroni level 0.05/15 one-sided (z = 2.713), which bounds Holm's power from below. Normal approximation, with the dev item-level paired SD (from cached dev responses, read-only) and the cluster design effect from `r8_mde.csv` (1.31 for CLINC150 classes, 1.00 for Banking77 all-77 classes; about 1 for near-duplicate groups).

| Test | H | Datasets and arms | Control / reference | Direction and rule | n (items) | Dev effect (source) | Dev SD | Planning effect | Power |
|---|---|---|---|---|---|---|---|---|---|
| T1a | H1 | b77full: TF-IDF kNN-20, P = 100 | bare names | superiority, one-sided | 600 | +11.4 (`b77full_gk20_P100`) | .349 | +5.7 | .90 |
| T1b | H1 | clinc: TF-IDF kNN-20, pool 80 | bare names | superiority | 1,400 | +7.5 (`C_gk20`) | .259 (×1.31) | +3.75 | .92 |
| T1c | H1 | tweetfin: TF-IDF kNN-20, P = 100 | bare names | superiority | 2,700 | +5.9 (`tweetfin_nd`, twin-free dev split; +6.2 with twins) | .367 | +2.9 | .93 |
| T2 | H2 | b77full and clinc: dense kNN-20 prompt | fixed dense vote | equivalence, TOST ±2 points on the dataset-equal average of the two differences, plus each dataset's point estimate inside ±2 | all items (≤ 3,080; ≤ 4,500) | −1.9 (b77full) and +1.5 (CLINC) for the TF-IDF prompt; −0.1 for the dense prompt on Banking77-20 | .286; .202 (×1.31) | −0.2 (full dev, pooled) | ≥ .99; 80% for \|pooled δ\| ≤ 0.8 |
| T3a | H3 | tweetfin: dense kNN-20 | fixed vote | superiority | 1,300 | +12.1 | .532 | +6.1 | .92 |
| T3b | H3 | cfpb: dense kNN-20 | fixed vote | superiority | 1,600 | +9.4 | .465 | +4.7 | .91 |
| T3c | H3 | toxicchat: dense kNN-20 | fixed vote | superiority | 2,600 | +5.0 | .313 | +2.5 | .91 |
| T4a | H4 | b77full: TF-IDF kNN-20 with the labels of the 3 nearest shown examples changed (uniform wrong class) | the same clean kNN-20 (T1a's treatment) | harm, one-sided | 400 | −40.3 (Banking77-20; all-77 not run on dev) | .486 | −20.1 | > .99 |
| T4b | H4 | tweetfin: same | clean kNN-20 (T1c's treatment) | harm | 600 | −12.3 | .375 | −6.1 | .90 |
| T5a | H5 | tweetfin: true class shares sentence | shuffled shares (largest-distance derangement), same length | superiority | 1,800 | +6.9 | .364 | +3.4 | .90 |
| T5b | H5 | cfpb: same | shuffled shares | superiority | 1,400 | +6.0 | .277 | +3.0 | .91 |
| T6 | H6 | tweetfin and cfpb: persona, caps, polite prefixes (6 arms) | bare instruction | equivalence, TOST ±2 points, intersection-union (all six must be equivalent) | 1,500 each | −0.75 to +0.5 (`R7E_*`) | .087 to .128 | full dev | .84 (all six) |
| T7a | H7 | metatool (readable names): option definitions | bare readable names | superiority | 1,000 | +6.4 (`ND_metatool_defs`) | .243 | +3.2 | .93 |
| T7b | H7 | metatool_c: cryptic ids plus definitions | readable names plus definitions, same items (T7a's treatment) | non-inferiority, margin −2 points | 1,000 | +0.9 | .120 | +0.9 (full dev) | > .99 (.995 at 0) |
| T8 | H8 | tweetfin: the probe plus 7 unrelated questions, probe first and probe last | the probe alone | equivalence, TOST ±2 points, intersection-union over both | 600 | −0.75, −0.5 (`fan_k8`, `fan_k8_last`, n = 200) | .079, .071 | full dev | .87 |

**Why these margins.**

* **±2 points.** This is the smallest accuracy change a practitioner would act on, as suggested in the brief. The dev MDEs (1 to 2.4 points at n = 400, `r8_mde.csv`) show it is resolvable at these n.
* **The same margin everywhere** (H2, H6, H8 and the non-inferiority in H7), so no margin is fitted to one claim.
* **T2's consistency condition.** Pooling could hide a −2 and a +2 that cancel, so T2 also requires each dataset's own point estimate to lie inside ±2. This condition is not a test, and it is not included in the power figure. On dev, the TF-IDF prompt was 1.9 points below the vote on Banking77 all-77, so the condition is a real risk for H2.

## 5. Analysis (pre-registered rule)

1. **Units and completeness.** Only items with complete responses (both paraphrases, both sides) enter. The run is valid only if every primary arm has complete responses for at least 98% of its planned items. Failed requests may be re-sent, which costs nothing for the requests already cached. Missing items are not imputed.
2. **Bootstrap.** Cluster bootstrap of the mean paired difference: 20,000 draws, clusters resampled with replacement. The statistic is the sum of resampled item values over the number of resampled items. Seed 20261108 plus a fixed offset per test and component (`stages/gate.py`).
3. **One-sided p-values** (percentile bootstrap, inverting the percentile interval):
   * superiority: (1 + #{d* ≤ 0}) / (B + 1);
   * harm: (1 + #{d* ≥ 0}) / (B + 1);
   * non-inferiority: (1 + #{d* ≤ −0.02}) / (B + 1);
   * TOST: the larger of (1 + #{d* ≤ −0.02}) / (B + 1) and (1 + #{d* ≥ +0.02}) / (B + 1).
4. **Pooling and intersection-union.**
   * Intersection-union tests (T6, T8): p = the largest component p.
   * Pooled T2: each dataset is bootstrapped independently, and d* is the equal-weight average of the two.
5. **Multiplicity.** Holm step-down across the 15 tests of the family {T1a, T1b, T1c, T2, T3a, T3b, T3c, T4a, T4b, T5a, T5b, T6, T7a, T7b, T8} at family-wise α = 0.05. Nothing outside the family enters the correction.
6. **Decisions per test** (Holm-adjusted):
   * superiority and harm: **confirmed** if rejected, else **not confirmed**;
   * non-inferiority: **non-inferior** or **not shown non-inferior**;
   * equivalence: **equivalent** if rejected (T2 also needs both dataset estimates inside ±2, else **not confirmed**). If not rejected, **not equivalent** when some component's 90% interval lies wholly outside ±2, and **inconclusive** otherwise. "Inconclusive" is never reported as "no effect".
7. **Per hypothesis:**
   * **confirmed** if all its tests are confirmed;
   * **partially confirmed** if some are, with the datasets named;
   * **not confirmed** if none are.
8. **Intervals.** Each test is reported with its point estimate, a 90% cluster-bootstrap interval, the Bonferroni-level interval (α = 0.05/15 per side), the raw p, the Holm-adjusted p and the decision. Output: `experiments/results/gate_primary.csv` and `gate_primary.md`.
9. **Labels.** The words "confirmed" or "confirmatory" in the paper are used only for tests decided by this rule on this run.

## 6. Secondary analyses (pre-specified; no multiplicity correction; 90% cluster-bootstrap intervals)

* For all 15 tests, the same contrasts in:
  * gold log-probability, clipped at 0.01 (the 0.01 grid), with margin ±0.03 for equivalence and non-inferiority;
  * Brier gain, with margin ±0.013 (the null-SD translation of 0.03 in `rigor_results.md` N93).
* A contrast where accuracy and log-probability disagree in sign is reported as a calibration effect, not an accuracy effect (audit M3).
* H2 per dataset: TOST ±2 on Banking77 all-77 and on CLINC150 separately.
* Per arm (`gate_arms.csv`):
  * control and treatment accuracy, log-probability and Brier, with 90% intervals;
  * macro-F1;
  * for ToxicChat, the recall and precision of the toxic class (bare against the dense prompt; dev: recall 39 to 62%);
  * vote accuracy and macro-F1;
  * billed tokens and cost.
* Per item (`gate_items.csv`): golds, predictions, vote predictions and the cluster of every item and arm, so that every number can be re-derived.

## 7. Exploratory analyses (not confirmatory; reported in `gate_exploratory.csv` and labelled exploratory)

* **E1.** LEDGAR: retrieval gain at a ceiling (bare 91%; dev +3.0, +1.4 on twin-free items), 1,000 items. Underpowered on purpose; descriptive only.
* **E2.** A bare × vote ensemble, (bare + 1e-3) × vote, against the prompt on the five dense-prompt datasets (R1 E2).
* **E3.** A similarity-weighted vote over the shown examples, clean and with the same top-3 corruption, against Jev's drop (R1 E3: does Jev follow the neighbours more than a vote does?).
* **E4.** A dense logistic regression (C = 10) trained on the same pool and scored on the confirmatory items.
* Anything else computed from this run.

## 8. What counts as failure

* **H1.** If any of T1a to T1c is not confirmed, the abstract may claim the retrieval gain only for the datasets where it is confirmed. If T1c fails, "retrieval helps production-style topical text" goes.
* **H2.** If T2 is "inconclusive", "not equivalent" or fails the consistency condition, the sentence "on short balanced intent sets the prompt is a nearest-neighbour vote" is withdrawn. The paper then reports the estimate with its interval, in whichever direction it points.
* **H3.** For each dataset not confirmed, "the prompt adds to the vote where the model brings knowledge" is restricted to the datasets where it is confirmed.
* **H4.** If not confirmed, "the model follows its nearest neighbours" is withdrawn. The poisoning paragraph keeps only the dev evidence, labelled exploratory.
* **H5.** If not confirmed on a dataset, the priors claim for that dataset is "not confirmed". A confirmed H5 supports only "true shares beat wrong shares". It does not support "stating priors beats post-hoc correction", which is not tested here.
* **H6.** If T6 is not "equivalent", decoration is "not shown equivalent". The arms whose own intervals are inconclusive or outside ±2 are named.
* **H7.**
  * T7a not confirmed: "definitions help readable specialised names" goes.
  * T7b not shown non-inferior: "names carry nothing beyond definitions" goes.
* **H8.** If not equivalent, the billing advice (bundle unrelated questions) carries the measured shift.
* **Protocol failures, which invalidate the run** (it is reported, not silently re-run):
  * the manifest or item digest does not verify;
  * a returned model ID differs from `jev-1.13.0`;
  * fewer than 98% complete items on a primary arm after retries;
  * spend above $8.
* **Deviations.** Any deviation (a dataset that yields fewer items than planned, a builder that fails, a changed library) is listed in a deviations table with its reason and its effect. Fewer items than planned is not a failure: the test is run at the available n, with the power at that n reported.

## 9. Budget and `--dry` estimate

At $0.042 per million input tokens. The project's estimator (`budget.estimate_tokens`) under-counts Jev's billing. On 240 cached dev requests per arm type, billed over estimated was 1.11 to 1.84; the largest ratio per dataset is applied to all its arms (`CALIB` in `stages/gate.py`). The live run refuses if the calibrated estimate exceeds $8.

**Confirmatory items after twin removal.** These counts come from the sealed `--dry` run. They are recorded with their digests in `registry/freeze/gate_items.json`.

| Dataset | Candidates | Removed as pool or dev-item twins | Items (before the label-defined filter) | Near-duplicate groups |
|---|---|---|---|---|
| b77full | 3,080 | 105 (3.4%) | 2,975 | 2,959 |
| clinc | 5,500 | 57 (1.0%) | 5,443 (about 4,450 in scope) | 5,385 |
| tweetfin | 4,117 | 195 (4.7%) | 3,922 | 3,808 |
| cfpb | 3,595 | 362 (10.1%) | 3,233 | 3,101 |
| toxicchat | 5,083 | 151 (3.0%) | 4,932 | 4,747 |
| metatool / metatool_c | 4,384 | 0 (the holdout clusters exclude the dev universe by construction) | 4,384 | 4,379 |
| ledgar | 10,000 | 343 (3.4%) | 9,657 | 9,048 |

With sealed labels the dry run cannot apply the label-defined filters (CLINC out-of-scope rows, the CFPB and LEDGAR class sets). The two arms that use all items (T2) will therefore run on the in-scope remainder: about 4,450 for CLINC and 2,975 for Banking77, against 4,500 and 3,080 planned. The power figures above already assume these sizes.

**Cost table** (`python -m jev_prompt_lab.stages.gate --dry`, 2026-11-08). Columns:

* *Requests*: control plus treatment, two paraphrases.
* *Shared*: requests already counted in an earlier arm (the bare control, the clean kNN control of H4). These are paid once.
* *Cached*: requests already in the cache. There are none: no confirmatory request has been sent.

| Arm | Items | Requests | Shared | New | Formula tokens | Formula $ | Calib. | Est. $ |
|---|---|---|---|---|---|---|---|---|
| GATE_b77full_gk20_tfidf_P100 | 600 | 2,400 | 0 | 2,400 | 1,693,453 | 0.071 | 1.64 | 0.117 |
| GATE_b77full_gk20_dense_P100 | 2,975 | 11,900 | 1,200 | 10,700 | 7,305,621 | 0.307 | 1.64 | 0.503 |
| GATE_b77full_top3 | 400 | 1,600 | 800 | 800 | 604,348 | 0.025 | 1.64 | 0.042 |
| GATE_clinc_gk20_tfidf_P80 | 1,400 | 5,600 | 0 | 5,600 | 4,608,381 | 0.194 | 1.84 | 0.356 |
| GATE_clinc_gk20_dense_P80 | 4,500 | 18,000 | 2,802 | 15,198 | 12,331,282 | 0.518 | 1.84 | 0.953 |
| GATE_tweetfin_gk20_tfidf_P100 | 2,700 | 10,800 | 0 | 10,800 | 5,709,856 | 0.240 | 1.48 | 0.355 |
| GATE_tweetfin_gk20_dense_P100 | 1,300 | 5,200 | 2,600 | 2,600 | 1,591,012 | 0.067 | 1.48 | 0.099 |
| GATE_tweetfin_top3 | 600 | 2,400 | 1,200 | 1,200 | 792,464 | 0.033 | 1.48 | 0.049 |
| GATE_tweetfin_prior_true_vs_shuffled | 1,800 | 7,200 | 0 | 7,200 | 3,311,884 | 0.139 | 1.48 | 0.206 |
| GATE_tweetfin_persona / caps / polite | 1,500 each | 6,000 each | 3,000 each | 3,000 each | 3,669,103 | 0.154 | 1.48 | 0.228 |
| GATE_tweetfin_fan_k8 / fan_k8_last | 600 each | 2,400 each | 1,200 each | 1,200 each | 1,213,192 | 0.050 | 1.48 | 0.076 |
| GATE_cfpb_gk20_dense_P100 | 1,600 | 6,400 | 0 | 6,400 | 6,486,959 | 0.272 | 1.41 | 0.384 |
| GATE_cfpb_prior_true_vs_shuffled | 1,400 | 5,600 | 0 | 5,600 | 2,850,556 | 0.120 | 1.41 | 0.169 |
| GATE_cfpb_persona / caps / polite | 1,500 each | 6,000 each | 3,000 each | 3,000 each | 4,246,724 | 0.179 | 1.41 | 0.252 |
| GATE_toxicchat_gk20_dense_P100 | 2,600 | 10,400 | 0 (48 identical requests inside the arm) | 10,352 | 6,569,166 | 0.276 | 1.37 | 0.378 |
| GATE_metatool_defs | 1,000 | 4,000 | 0 | 4,000 | 2,403,664 | 0.101 | 1.36 | 0.137 |
| GATE_metatool_c_defs | 1,000 | 4,000 | 0 | 4,000 | 2,354,879 | 0.099 | 1.39 | 0.137 |
| GATE_ledgar_gk20_tfidf_P100 (exploratory) | 1,000 | 4,000 | 0 | 4,000 | 3,144,439 | 0.132 | 1.37 | 0.181 |
| **Total** | | | | **111,250** | **≈ 70.9M** | **2.977** | | **4.621** |

By hypothesis (shared arms split equally):

| H1 | H2 | H3 | H4 | H5 | H6 | H7 | H8 | Exploratory |
|---|---|---|---|---|---|---|---|---|
| $0.59 | $1.46 | $0.86 | $0.33 | $0.38 | $0.48 | $0.28 | $0.08 | $0.18 |

Totals:

* Calibrated to dev billing: about 110M input tokens and **$4.62**, under the $8 target.
* The project's raw formula gives $2.98.
* The live run re-estimates on the unsealed items and refuses above `--max-usd` (default $8).
* Spend so far in the project is about $22.6 (`Improvement plan v4.md`). With this run the total stays far below the $137 freeze.

## 10. Command

```
cd C:\Users\user\OneDrive\Medium\new_posts\jev_prompt_engineering
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set PYTHONIOENCODING=utf-8
C:\Users\user\.jev-prompt-lab\venv\Scripts\python.exe scripts\freeze_manifest.py --verify
C:\Users\user\.jev-prompt-lab\venv\Scripts\python.exe -m jev_prompt_lab.stages.gate --live --max-usd 8
```

Do not set `HF_HUB_OFFLINE=1`: CFPB is streamed from the Hub, as in dev. `--analyze` re-scores from the cache without a backend.

## Appendix A. Exact texts

* Persona: `You are a senior expert analyst with twenty years of experience. ` + instruction.
* Caps: `IMPORTANT: THINK CAREFULLY AND ANSWER CORRECTLY. ` + instruction.
* Polite: `Please, if you would be so kind, help me with this question. Thank you. ` + instruction.
* Shares: instruction + ` Approximate share of past cases by option: <option> <share>%, ...` (options by decreasing share, shares to 0 decimals). The shuffled version gives the true values to other options, using the derangement of 200 seeded tries (`shuffle/<dataset>`) that moves the shares furthest.
* Companion questions: `r8_mechanism.GENERIC_QS[:7]` (question, formal tone, urgency, number mentioned, sentiment, length, emotional language). Only the question named `q` is parsed.
* Definitions: `big_tool_des.json` descriptions (MetaTool, MIT), capped at 300 characters, as option descriptions.
* Wrong labels (H4): `r8_mechanism.wrong_label(..., "uniform")`, a seeded wrong class per (item, pool index), at shown ranks 1 to 3.
