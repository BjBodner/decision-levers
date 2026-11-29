# Pre-registration: Gate 2, a second confirmatory batch on fresh test items

Date: 2026-11-09. Model: Jev 1.13 (`jev-1.13.0`; the backend checks the returned model ID on every response). Code: `src/jev_prompt_lab/stages/gate2.py` (arms, analysis) and `src/jev_prompt_lab/datasets/gate2.py` (items). Run script: `scripts/run_gate2.sh`.

**Freeze.** `scripts/freeze_manifest_gate2.py` writes `registry_post/freeze/manifest_gate2_<UTC>.json`. It hashes (SHA-256):

* this file;
* the Gate 2 code (`stages/gate2.py`, `datasets/gate2.py`, `scripts/freeze_manifest_gate2.py`, `scripts/run_gate2.sh`);
* the label-free fresh-item list `registry_post/gate2/gate2_items.json`;
* `experiments/analysis_r9_baselines.py`, whose `lr_fit_predict` is the local model of G1, G4 and G5;
* everything the first Gate's manifest freezes (its 41 files, every file under `registry/`).

The wrapper reuses `scripts/freeze_manifest.py` unchanged and writes outside `registry/`, so the first Gate's manifest still verifies. `stages/gate2.py --live` and `--analyze` refuse to run if the Gate 2 manifest does not verify or if a frozen Gate file has changed. `--live` also refuses if the fresh-item list recomputed from the cache differs from the frozen list, which would mean a test item was sent after the freeze.

**Status.** This batch is confirmatory for the 6 tests of the family in Section 4 and for nothing else. The per-dataset parts of the pooled tests and the cascade on tweets and CFPB are pre-specified secondary estimates without a decision. The family was revised on 2026-11-09 after the coordinator's review, before freezing: G1a and G1b were moved out of the family, and G2 and G5 were pooled. Everything computed on the Gate items after unsealing is exploratory: round 10 (`reports/audit_notes/round10/confirmatory_reanalysis.md`), batch 4 (`batch4_stage_notes.md`, findings §20) and round 11. This batch exists because reviewers (`paper/reviews/review_v5.md`) said the practitioner claims rest on post-hoc analyses of already-unsealed items. It retests the most important of those claims on Gate test items that have **never been sent in any request**. Its thresholds and planning numbers are taken from the old items, and no model output exists yet for the new ones. The run is done once. Every outcome is reported, including those that go against the paper.

## 0. What was looked at before freezing

**Fresh items (the items this batch scores).**

* No model output: none exists, because no request containing these items has been sent (rule R1, Section 2).
* No label was read by this stage. `--dry` builds the items sealed (`datasets/gate.py`, gold = `<sealed>`). The fresh list is computed from sealed items only.
* Disclosure of earlier, aggregate label use by local code (all before this batch was designed, none per item, none involving Jev):
  * the Gate's label-defined filter count for CFPB (3,067 of 3,233 Gate items in the dev top 8, `gate_run_meta.json`);
  * the Gate's pre-registered exploratory E4 (a dense LR, C = 10, scored on all Gate items, `gate_exploratory.csv`), and the round-10 check that reproduced it (dense and TF-IDF LR, C = 10, on all Gate items). These give one aggregate accuracy per dataset, mixing old and fresh items;
  * the round-10 work file `r10_gate_extract.pkl` holds the golds of all Gate items. Nothing in this design was computed from the fresh items' golds.
* Label-free facts computed by `--dry` and used in this document: counts, near-duplicate groups, token estimates, cache-key hits, and the tuned LR's confidence on each fresh text. The confidence gives the **share of items a cascade would send to Jev** (Section 4, G1). It is a deterministic, label-free function of the frozen local model and the texts, so it is reported here as a known design fact. It is not a prediction.

**Old items (Gate items already sent and unsealed).** These were used for:

* the cascade thresholds (G1);
* the planning effects and SDs (Section 4);
* the feasibility of G3's matched control (82.3% of the 600 T4 tweets; Appendix B).

## 1. Claims under test

| H | Claim the paper would make (now exploratory) | Source of the claim | Why it needs fresh items |
|---|---|---|---|
| G1 | A cascade, tuned dense LR first and Jev dense kNN-20 only below a confidence threshold, keeps kNN-20 accuracy while sending a minority of items to Jev | round 10 §5 | The threshold was picked on the scored items, so "within half a point" holds by construction (review v5) |
| G2 | Stating the true class shares beats stating none (the information value of shares) | batch 4 b2 (+1.8 tweets, +2.1 CFPB) | The confirmed T5 (true vs shuffled) mostly measures the cost of misinformation |
| G3 | The model follows its nearest neighbours: relabelling the 3 nearest shown examples hurts more than relabelling 3 random ones, at the same gold evidence displaced | batch 4 b1 and the T4 confound raised by R1 | Top-3 relabelling often removes all shown gold evidence; random ranks rarely do, so rank is confounded with evidence |
| G4 | In the low-label regime (5 labels per class) the retrieval prompt beats a supervised peer trained on the same labels, and bare Jev | round 9 dev baselines (+19 points over the LR) | R3: the low-label regime, where the prompt wins clearly, is not confirmed |
| G5 | A zero-tuning product of bare Jev, the vote and the tuned LR is as good as the kNN-20 prompt on tweets and CFPB | round 10 §3 (−0.3, −0.8) | Post hoc, on the scored items |

Out of scope: Banking77 and CLINC150 (no fresh in-scope items remain), MetaTool (3,384 fresh holdout rows remain, but no claim needs them; they stay reserved), equivalence of decoration, definitions, packing, shortlists, attacks, and any change of model.

## 2. Fresh items

A Gate 2 item is a Gate item (`datasets/gate.py`: the same source split, the same pool and dev-item twin removal, the same fixed seeded order) that also passes two label-free rules.

* **R1, never sent.** Its item id (`<key>-test-<row>`) appears in no tag of the cache's observation log. The log is table `obs` of `~/.jev-prompt-lab/data/cache.sqlite`, opened read-only. It holds one row per (stage, request, item) ever logged: 1,524,580 rows, every one with an `item_id`. Tags written by Gate 2 itself (technique ids starting with `G2_`) are ignored, so the rule gives the same answer before and after this run.
* **R2, no sent twin.** Its normalised text does not equal, and its TF-IDF cosine is below 0.9 to, the text of every *sent* Gate item of the same dataset. This is the Gate twin rule (`gate.pool_twins`: word 1-2-grams, sublinear tf, fitted on sent plus candidate texts). An identical text was already answered, since its bare request is a cache hit. Near twins are removed for the reason the Gate removed dev-item twins.

R1 and R2 run on the *sealed* candidates, so the list is label-free. It is frozen in `registry_post/gate2/gate2_items.json` (ids in order, the SHA-256 of the ordered (id, normalised text) list, and the sent-id digests). After unsealing, the Gate's label-defined filter is applied exactly as in the Gate (CFPB: product among the dev top 8). Then the near-duplicate groups, which are the bootstrap clusters, are recomputed on the fresh items alone.

The observation log confirms what the Gate's nesting predicts. Exactly the first n Gate items of each dataset were sent (tweets 2,700, the T1c arm; CFPB 1,600 in scope, the T3b arm; ToxicChat 2,600, the T3c arm). No other test id of these datasets appears.

| Dataset | Gate items (sealed, after the Gate twin rule) | Sent (R1) | Never sent | Removed as sent twins (R2) | **Fresh (sealed)** | Near-duplicate groups | After the label filter |
|---|---|---|---|---|---|---|---|
| tweets (`zeroshot/twitter-financial-news-topic` validation, 20 topics) | 3,922 | 2,700 | 1,222 | 52 | **1,170** | 1,162 | 1,170 (no filter) |
| CFPB (stream rows 80,000 to 239,999 with a narrative, 8 products) | 3,233 | 1,600 | 1,633 | 61 | **1,572** | 1,554 | expected 1,406 to 1,467 in scope (3,067 in scope − 1,600 sent − the in-scope part of the 61 twins; known only after unsealing) |
| ToxicChat (`toxicchat0124` test, binary) | 4,932 | 2,600 | 2,332 | 88 | **2,244** | 2,206 | 2,244 (no filter) |

Every arm uses **all** fresh items of its dataset: there is no subsampling and no first-n nesting. Planning uses n = 1,170 (tweets), 1,400 (CFPB, the conservative end) and 2,244 (ToxicChat).

* Banking77 (2,975 of 2,975 sent) and CLINC150 (all 4,443 in-scope items sent) are exhausted. Their 1,000 remaining out-of-scope CLINC rows are not usable for these claims.
* No cross-split check is made against train-side texts that are neither pool nor dev items: the Gate did not make one either. Jev has no memory across requests, and the purpose of R1 is that no one has seen a model output on these items.

## 3. Frozen pipeline

Every request is built by the dev or Gate builder itself, on the Gate namespace (`stages/gate.gate_ns`: the dev pool, the option order, the two instruction paraphrases, the TF-IDF vectorizer fitted on pool plus dev texts). Options are permuted by `seed_of(item.id)` as in dev. The controls are therefore byte-identical in construction to the Gate's.

| Arm | Datasets | Control → treatment | Builder (unchanged) | Used by |
|---|---|---|---|---|
| dense100 | tweets, CFPB, ToxicChat | bare → dense kNN-20 from 100 per class | `stages/gate.build_arm('gk_dense')` (the Gate H2/H3 arm) | G1, G5; bare also in G4 |
| dense5 | tweets, CFPB | bare → dense kNN-20 from the first 5 per class of the same pool | `r8_retrieval.examples_arm(nd, retrieved_examples(nd, item, 5, 20))` (dev `gk20_dense_P5`) | G4 |
| shares | tweets, CFPB | bare → instruction + true class shares sentence | `r8_retrieval.priors_entries`, entry `<ds>_prior_true_all` (batch 4 b2 "true vs bare") | G2 |
| top3 | tweets | clean TF-IDF kNN-20 → the labels of shown ranks 0, 1, 2 changed | `r8_mechanism.corrupted_arm(ns, pick_top(3), 'uniform')` (the Gate T4 arm) | G3 |
| match3 | tweets | the same clean kNN-20 → 3 shown ranks changed, chosen by the matched rule | `corrupted_arm(ns, gate2.pick_matched(...), 'uniform')` | G3 |

* **Paraphrases.** Two per dataset, `instr[0]` and `instr[1]`, the Gate's.
* **Shared requests.** The bare request is shared by dense100, dense5 and shares (it is sent once). The clean kNN-20 request is shared by top3 and match3.
* **Retrieval.** Dense: `BAAI/bge-small-en-v1.5` (fastembed), L2-normalised, cosine, top 20, at most 3 shown per label (10 for binary). TF-IDF (G3 only): as T4.
* **Local models (CPU, no API).** All three are label-free at prediction time and fitted on pool labels only.
  * **Tuned dense LR.** `analysis_r9_baselines.lr_fit_predict`: C chosen by stratified 5-fold CV log-loss on the pool, temperature-scaled on out-of-fold logits. It is then prior-corrected, p'(c) ∝ p(c) × prior(c) / pool_share(c), with the Gate's deployment prior (`stages/gate.class_prior`). It is fitted on the first P per class of the Gate pool: P = 100 (G1, G5) and P = 5 (G4). This is the round-10 model "tuned dense LR (CV C on pool, temp., prior-corrected)". `--dry` checks this: refitted on the P = 100 pool, it gives the round-10 C and temperature exactly, and the round-10 share sent on the old dense-arm items at each frozen threshold (Section 10).
  * **Frozen Gate vote.** `stages/gate.vote_probs`: dense top 10, similarity-weighted, prior-corrected (G5).
* **Model and engine.** `jev-1.13.0`, with the response cache keyed by the exact wire body. The runner's budget guard applies on every send, with `JPL_SPEND_CEILING_USD` = the ledger total at launch + $2.2. The per-arm cap is $0.60. The run is refused if the calibrated estimate exceeds `--max-usd 2.0`.

## 4. Primary hypotheses

**Common definitions (as in the Gate).**

* **Item value.** The accuracy of an item is the mean over the two paraphrases of [argmax = gold]. Argmax of a Jev response uses the response's own option order, as in the Gate (`stages/gate._hit`). Argmax of a local or ensemble vector uses the dataset's option order, as in round 10.
* **Statistic.** Every primary statistic is the mean over items of a paired difference in item value, in accuracy points.
* **Cluster unit.** The near-duplicate group of the fresh items (exact or cosine ≥ 0.9, transitive). All three datasets have fewer than 50 options, so this follows the Gate rule.
* **Planning effects.** Superiority tests are planned at the old-item effect shrunk by 50%, as in the Gate, and also shown at the full effect. Non-inferiority tests are planned at the full old-item difference, the Gate's rule for margins. For G1 that is the *cross-fitted* old-item difference, because the in-sample one is optimistic by construction.
* **Pooled tests (G2, G5).** The estimand is the dataset-equal average of the tweets and CFPB paired differences. Each dataset is cluster-bootstrapped within itself (near-duplicate groups). Each pooled draw is the mean of the two datasets' draws, the Gate T2 construction. The per-dataset differences are secondary estimates (Section 6).
* **Power.** Normal approximation at the Bonferroni level 0.05/6 one-sided (z = 2.394), which bounds Holm's power from below. Holm's last step (z = 1.645) gives the upper bound, in parentheses. SDs are item-level paired SDs on the old items. The design effect is about 1 for near-duplicate groups (Gate, `r8_mde.csv`).

**The confirmatory family: 6 tests, Holm at α = 0.05.**

| Test | H | Estimand (paired, fresh items) | Kind, margin | n (items) | Old-item effect (source) | SD | Planning effect | Power at planning (Holm last) | Full effect: power (Holm last) | 80% power at a true difference of |
|---|---|---|---|---|---|---|---|---|---|---|
| G1c | G1 | cascade − full kNN-20, ToxicChat | non-inferiority, −1.5 | 2,244 | −0.42 in-sample; −0.42 cross-fitted (r10 §5) | .151 | −0.42 | .84 (.96) | same | −0.47 |
| G2 | G2 | true shares − no shares; dataset-equal average of tweets and CFPB | superiority | 1,170 + ≈1,400 | +1.83 [+0.8, +2.9] tweets (b2, n = 1,800); +2.07 [+0.8, +3.4] CFPB (n = 1,400); pooled +1.95 | .266; .220 | +0.98 | .35 (.64) | +1.95: .95 (.99) | +1.58 |
| G3 | G3 | matched random-rank relabel − top-3 relabel (accuracy), tweets, feasible items | superiority | ≈963 (82.3% of 1,170) | +4.4 [+2.1, +6.7]: the round-11 standardised contrast at matched (gold shown, gold displaced) cells, and the regression coefficient (`r11_a1_rank_vs_evidence.csv`); unmatched b1: +9.3 | .34 (b1, unmatched) | +2.2 | .35 (.64) | +4.4: .95 (.99) | +3.55 |
| G4a | G4 | IUT: kNN-20 (5/class) − tuned LR (5/class); kNN-20 (5/class) − bare; tweets | superiority (both) | 1,170 | dev: +19.2 [+15.1, +23.0] vs LR; +4.5 vs bare (`r9_baselines_best.csv`, dense P5, n = 400) | .45 (assumed); .38 (old dense100 − bare) | +9.6; +2.25 | vs LR 1.00; vs bare .36 (.65), so the IUT ≈ .36 | +4.5 vs bare: .95 (.99) | vs bare +3.59; vs LR +4.26 |
| G4b | G4 | the same, CFPB | superiority (both) | ≈1,400 | dev: +18.8 [+15.0, +22.7]; +5.25 | .45 (assumed); .30 (old: .27) | +9.4; +2.6 | vs LR 1.00; vs bare .80 (.94) | +5.25 vs bare: 1.00 | vs bare +2.59; vs LR +3.89 |
| G5 | G5 | bare × vote × tuned LR − kNN-20; dataset-equal average of tweets and CFPB | non-inferiority, −1.5 | 1,170 + ≈1,400 | +0.31 tweets, +0.81 CFPB (r10 §3 (d), on the old dense-arm items); pooled +0.56 | .371; .279 | +0.56 | .77 (.93) | same | +0.63 |

Pooled SEs: G2 0.49 points (tweets 0.78, CFPB 0.59); G5 0.66 points (tweets 1.08, CFPB 0.75).

**Pre-specified secondary estimates (no decision, outside the family).** Each is reported with its estimate, 90% interval and raw p. The power figures show why none of them is a test.

| Estimate | Estimand | n | Old-item effect | SD | Power if it were a test, Bonferroni (Holm last) | 90% interval half-width |
|---|---|---|---|---|---|---|
| G1a | cascade − full kNN-20, tweets (with the share sent) | 1,170 | −0.46 in-sample; −1.13 cross-fitted | .315 | .02 (.11) at −1.13; .10 (.30) at −0.46 | ±1.5 points |
| G1b | cascade − full kNN-20, CFPB (with the share sent) | ≈1,400 | −0.50; −0.59 cross-fitted | .334 | .08 (.27) at −0.59 | ±1.5 points |
| G2_tweetfin, G2_cfpb | the two parts of G2 | as G2 | +1.83; +2.07 | .266; .220 | | ±1.3; ±1.0 points |
| G5_tweetfin, G5_cfpb | the two parts of G5 | as G5 | +0.31; +0.81 | .371; .279 | | ±1.8; ±1.2 points |

All SDs are item-level paired SDs on old items. The SDs for G4 against the LR are assumed, and are conservative against an effect of about +19.

**The tests in words.**

* **G1c (confirmatory) and G1a, G1b (secondary estimates): the cascade.**
  * Rule: answer locally with the tuned dense LR (P = 100) when its maximum probability is above t; otherwise use Jev dense kNN-20.
  * Value: [cascade correct] − [kNN-20 correct], per paraphrase, averaged. Locally answered items contribute [LR correct] − [kNN-20 correct]; the others contribute 0.
  * Thresholds t are frozen from the old dense-arm items: the round-10 rule at the smallest share sent to Jev whose accuracy is within 0.5 points of full kNN-20. They are repr-exact in `stages/gate2.THRESH`:

    | Dataset | t | Share sent on the old items |
    |---|---|---|
    | tweets | 0.7122232094587436 | 33.0% of 1,300 |
    | CFPB | 0.587897269978777 | 21.5% of 1,600 |
    | ToxicChat | 0.7778572629563872 | 8.0% of 2,600 |

  * G1c is confirmed only if non-inferiority at −1.5 points is rejected after Holm **and** the share sent to Jev on the analysed fresh ToxicChat items is ≤ 40%. G1a and G1b report the estimate, the 90% interval and the share sent, with no decision. The share condition is not a test. It is label-free, it is already known (Section 10), and it is stated so that the claim carries its cost.
* **G2: shares, pooled.** True stated shares minus no shares (the bare request), superiority, on the dataset-equal average of tweets and CFPB. The sentence is the T5 / batch-4 sentence, with shares from `prod.PRIORS`.
* **G3: rank against matched random rank.** Value: [match3 correct] − [top3 correct]; positive means the nearest-rank relabel hurts more. Superiority, on the items where a matched alternative exists (Appendix B). Both arms share the clean control, so the difference of harms equals the difference of the corrupted arms.
* **G4a, G4b: low labels.** Intersection-union over two superiority components, so p = the larger component p:
  * (i) dense kNN-20 from 5 per class minus the tuned prior-corrected dense LR trained on the same 5 per class;
  * (ii) the same prompt minus bare Jev.
* **G5: the cheap ensemble, pooled over tweets and CFPB.** Value: [argmax((bare_p + 0.001) ⊙ (vote + 0.001) ⊙ (LR100 + 0.001)) correct] − [kNN-20 correct], per paraphrase, averaged. bare_p is that paraphrase's bare response. Non-inferiority at −1.5 on the dataset-equal average. This is round 10's "(d) bare x vote x tuned LR, per paraphrase". It needs no new request: bare and kNN-20 come from dense100.

**Why these margins and this family.**

* **−1.5 points (G1, G5).** The margin set by the coordinator's brief. It is tighter than the Gate's ±2, because a practitioner who replaces a prompt by a cascade or an ensemble accepts a smaller loss than one who drops a decoration.
* **Holm over 6 tests at family-wise α = 0.05.** The family is {G1c, G2, G3, G4a, G4b, G5}. Nothing outside the family enters the correction. The first Gate's family is closed and is not re-corrected.
* **Why this family (coordinator review).**
  * G1a and G1b had power of 0.01 to 0.27 at the fresh n, so a test could only fail. They are reported as interval estimates of the cascade's out-of-sample loss, which is what the reviewers asked for.
  * Pooling G2 and G5 over tweets and CFPB roughly halves the SE. It turns G2 from 0.08 / 0.21 into 0.35 at the shrunk effect (0.95 at the full effect), and G5 from 0.18 / 0.70 into 0.77.
* **Consistency across datasets for the pooled tests.** Pooling could hide one dataset on the wrong side. As with the paraphrase rule (Section 5.8), a pooled test decided "confirmed" or "non-inferior" gets the qualifier **"not consistent across datasets"** when either dataset's own point estimate lies on the wrong side: ≤ 0 for G2, ≤ −1.5 points for G5. The qualifier is a wording condition. It is not a test and does not change the Holm decision. The first Gate's T2 made the analogous condition decisive. Here it is a qualifier, so that the pooled power is not spent on a second criterion.
* **Remaining low power.** G2, G3 and G4a (its vs-bare component) have power of only 0.35 to 0.65 at the shrunk effect, and 0.95 or more at the full effect. If one fails, "not confirmed" is not evidence of no effect (Section 8). The fresh n cannot grow: these are all the never-sent items.

## 5. Analysis (pre-registered rule)

1. **Units and completeness.** Only items with complete responses (both paraphrases, both sides) enter. The run is valid only if every arm has complete responses for at least 98% of its items. Failed requests may be re-sent (cached ones cost nothing). Missing items are not imputed.
2. **Bootstrap.** Cluster bootstrap of the mean paired difference (`stages/gate.boot_means`): 20,000 draws, clusters resampled with replacement, statistic = the sum of resampled item values over the number of resampled items. Seed 20261109 plus a fixed offset per test and component.
3. **One-sided p-values** (`stages/gate.p_value`):
   * superiority: (1 + #{d* ≤ 0}) / (B + 1);
   * non-inferiority at margin m = 0.015: (1 + #{d* ≤ −m}) / (B + 1).
4. **Intersection-union (G4).** p = the largest component p.
5. **Pooling (G2, G5).** d* = the mean of the two datasets' independent cluster-bootstrap draws (20,000 per dataset); the estimate = the mean of the two dataset means; p comes from the pooled d*.
6. **Multiplicity.** Holm step-down (`stages/gate.holm`) across the 6 tests {G1c, G2, G3, G4a, G4b, G5} at family-wise α = 0.05. The secondary estimates (G1a, G1b, G2_tweetfin, G2_cfpb, G5_tweetfin, G5_cfpb) are outside the family and get no decision.
7. **Decisions per test** (Holm-adjusted):
   * superiority: **confirmed** if rejected, else **not confirmed**;
   * non-inferiority: **non-inferior** if rejected, else **not shown non-inferior**;
   * G1c additionally: **not confirmed** if rejected but more than 40% of items are sent to Jev.
   * Pooled tests additionally carry the dataset-consistency qualifier (Section 4).
8. **Robustness across paraphrases: the paraphrase average is primary, each paraphrase alone is secondary.** This is a choice; the alternative was to require each paraphrase to pass separately. The reasons:
   * The estimand is the expected accuracy over the instruction phrasings a deployment might use. Two paraphrases are a sample of phrasings, not two deployments that each must work. The Gate used the same estimand.
   * Requiring each of two paraphrases to pass is a worst-of-two rule. It halves the information per component. Round 10 showed it turns every equivalence decision of the Gate into "inconclusive" without a single point estimate beyond ±1.3. At the fresh n it would take most of the remaining power from G1c, G2 and G5.
   * Paraphrase sensitivity still has a pre-specified consequence. A test decided "confirmed" or "non-inferior" gets the qualifier **"not consistent across paraphrases"** when its point estimate under either paraphrase alone lies on the wrong side (for a pooled test, the pooled per-paraphrase estimate; for G4, every component's): ≤ 0 for superiority, ≤ −1.5 points for non-inferiority. The paper must then quote the per-paraphrase estimates next to the decision (Section 8). The qualifier is a point-estimate condition, not a second test, and it does not change the Holm decision.
9. **Per hypothesis:**
   * **confirmed** if all its tests are confirmed or non-inferior;
   * **partially confirmed** if some are, with the datasets named;
   * **not confirmed** if none are.
10. **Intervals.** Each test is reported with its point estimate, its 90% cluster-bootstrap interval, the Bonferroni-level interval (α = 0.05/6 per side), the raw p, the Holm-adjusted p and the decision. IUT and pooled tests report each component.
11. **Outputs.** `experiments/results/gate2_primary.csv` / `.md`, `gate2_secondary.csv`, `gate2_descriptive.csv`, `gate2_items.csv` (every item value per test and component), `gate2_run_meta.json`, and the log `gate2_run.log`.
12. **Labels.** The words "confirmed" and "confirmatory" in the paper are used only for tests decided by this rule on this run, or by the first Gate.

## 6. Secondary analyses (pre-specified; no multiplicity correction)

* **The secondary estimates of Section 4**, at 20,000 draws, with estimate, 90% interval and raw p, and no decision:
  * G1a and G1b, the cascade on tweets and CFPB, each with its share sent;
  * G2_tweetfin and G2_cfpb, the two parts of G2;
  * G5_tweetfin and G5_cfpb, the two parts of G5.
* Every family test and every secondary estimate under each paraphrase alone (estimate, 90% interval, raw p): 10,000 draws.
* Every family test and every secondary estimate with gold-class clusters instead of near-duplicate groups, for tweets and CFPB (not for ToxicChat, which has 2 classes). There are 20 and 8 clusters, so this is a few-cluster sensitivity check only.

## 7. Descriptive and exploratory (labelled exploratory, `gate2_descriptive.csv`)

* **Per arm.** Control and treatment accuracy, billed tokens and $ per 1,000 decisions.
* **The cascade operating point.** Share sent, cascade, full and bare accuracy, LR accuracy on the locally answered items, and $ per 1,000 decisions for full, cascade and bare.
* **Local models.** Accuracy of the vote, LR100 and LR5.
* **G3 diagnostics.**
  * Feasible share and the distribution of the matching signature.
  * Mean relabelled rank (top3 = 1.0 by construction).
  * Share of matched subsets that include rank 0.
  * Harms of both arms against the clean control, on all items and on feasible items. The top-3 harm on all items is a free replication of T4b.
* **Free replication of T1c.** Clean TF-IDF kNN-20 minus bare, on the fresh tweets.

## 8. Wording rules

| Outcome | What the paper may say |
|---|---|
| G1c non-inferior and share ≤ 40% | "On fresh ToxicChat test items, with the threshold fixed in advance, the cascade stayed within 1.5 points of full kNN-20 (estimate, CI) while sending X% of items to Jev." |
| G1c not shown non-inferior | "The cascade's loss on fresh ToxicChat items was X [CI]; non-inferiority at −1.5 points was not shown." Not shown non-inferior is not "inferior": inferiority is claimed only if the 90% interval lies wholly below −1.5. |
| G1a, G1b (estimates) | "On fresh tweets / CFPB items, with the threshold fixed in advance, the cascade sent X% to Jev and changed accuracy by Y points [90% CI] (an estimate, not a test)." Never "confirmed", never "keeps accuracy". The round-10 in-sample number may appear only next to this out-of-sample one. |
| G2 confirmed | "Stating the true class shares adds X points over stating none (dataset-equal average of tweets and CFPB; confirmed on fresh items)." Each dataset's estimate is given alongside. If the dataset qualifier applies, the sentence names the dataset whose estimate is ≤ 0. |
| G2 not confirmed | "The value of true shares over none is X [CI], not confirmed." The paper keeps "true shares beat shuffled shares" (Gate T5) and drops "shares are information worth stating". |
| G3 confirmed | "At the same number of gold examples relabelled, relabelling the nearest neighbours hurts more than relabelling random ones (X points; confirmed, tweets)." The mechanism claim "the model follows its nearest neighbours" may then cite a test free of the evidence confound. |
| G3 not confirmed | The paper says the T4 harm cannot be attributed to rank beyond the gold evidence displaced. "Follows its nearest neighbours" becomes "is hurt by wrong labels on gold-class neighbours, which retrieval ranks first". |
| G4 confirmed | "With 5 labels per class, the retrieval prompt beats both a tuned supervised LR on the same labels and bare Jev (confirmed; tweets / CFPB)." |
| G4 one component fails | The test is not confirmed. The component that passed may be quoted only as a secondary result. |
| G5 non-inferior | "A zero-tuning product of bare Jev, the vote and the LR was within 1.5 points of the kNN-20 prompt on fresh items (dataset-equal average of tweets and CFPB)." Each dataset's estimate is given alongside. Every such sentence also says that it still pays for one bare Jev call per item. |
| G5 not shown non-inferior | No "cheap combination matches the prompt" claim on tweets or CFPB. |
| Pooled test with "not consistent across datasets" | The sentence names the dataset and its estimate, and the claim is not generalised to that dataset. |
| Any "not consistent across paraphrases" qualifier | The sentence names the paraphrase and its estimate. |
| Any test | No sentence uses "confirmed" for an exploratory number. Underpowered tests (Section 4) that fail are reported as "not shown", never as "no effect" or "equivalent". |

## 9. Exclusions, validity and deviations

* **Exclusions, fixed in advance.**
  * The Gate's twin rule, R1 and R2 (Section 2), all label-free.
  * The Gate's label-defined filter for CFPB (product outside the dev top 8).
  * G3 only: items where no matched alternative exists (Appendix B). They are counted and reported, and their top-3 harm is reported descriptively.
  * Nothing else. No item is dropped after its outputs are seen.
* **Protocol failures, which invalidate the run.** The run is then reported, not silently re-run.
  * The Gate 2 manifest, the Gate's frozen files or the fresh list does not verify.
  * A returned model ID differs from `jev-1.13.0`.
  * Fewer than 98% complete items on any arm after retries.
  * Spend above the ceiling.
* **Deviations.** Any deviation is listed in a deviations table, with its reason and its effect on each test. Examples: a builder that fails, a changed library, fewer items after the CFPB label filter than expected. A smaller n is not a failure: the test is run at the available n, and the power at that n is reported.
* **No re-runs for a better answer.** If a code bug in the analysis is found after unsealing, the fix and both results are reported. The pre-registered code's output stays the primary result unless the bug makes it undefined.

## 10. Budget and the `--dry` result

Prices are at $0.042 per million input tokens. Two estimates:

* **Formula.** The project's estimator (`budget.estimate_tokens`), which under-counts Jev's billing.
* **Calibrated.** The formula times the Gate's billed-over-estimated ratio per dataset (`stages/gate.CALIB`: tweets 1.48, CFPB 1.41, ToxicChat 1.37), the conservative largest ratio per dataset.

`--live` re-estimates on the unsealed items, which fixes CFPB's label filter and the real G3 matched subsets, and refuses above `--max-usd 2.0`. Separately, the runner's session ceiling stops any send beyond the ledger + $2.2.

**Cost table** (`python -m jev_prompt_lab.stages.gate2 --dry`, 2026-11-09, cache read-only, sealed labels). Columns:

* *Requests*: control plus treatment, two paraphrases.
* *Shared*: requests already counted in an earlier arm. The bare request is counted under dense100; the clean kNN-20 is counted under top3. Shared requests are paid once.
* *Cached*: none. No Gate 2 request exists in the cache, which is a second check of R1.

| Arm | Items | Requests | Shared | New | Formula tokens | Formula $ | Calib. | Est. $ | Tests |
|---|---|---|---|---|---|---|---|---|---|
| G2_tweetfin_dense100 | 1,170 | 4,680 | 0 | 4,680 | 2,356,976 | 0.099 | 1.48 | 0.147 | G5, G1a (bare also for G2, G4a) |
| G2_tweetfin_dense5 | 1,170 | 4,680 | 2,340 | 2,340 | 1,651,819 | 0.069 | 1.48 | 0.103 | G4a |
| G2_tweetfin_shares | 1,170 | 4,680 | 2,340 | 2,340 | 1,075,924 | 0.045 | 1.48 | 0.067 | G2 |
| G2_tweetfin_top3 | 1,170 | 4,680 | 0 | 4,680 | 3,046,291 | 0.128 | 1.48 | 0.189 | G3 |
| G2_tweetfin_match3 (random 3-subset proxy under sealed labels) | 1,170 | 4,680 | 2,438 | 2,242 | 1,481,345 | 0.062 | 1.48 | 0.092 | G3 |
| G2_cfpb_dense100 | 1,572 | 6,288 | 0 | 6,288 | 6,492,513 | 0.273 | 1.41 | 0.384 | G5, G1b (bare also for G2, G4b) |
| G2_cfpb_dense5 | 1,572 | 6,288 | 3,144 | 3,144 | 6,964,676 | 0.293 | 1.41 | 0.412 | G4b |
| G2_cfpb_shares | 1,572 | 6,288 | 3,144 | 3,144 | 1,604,366 | 0.067 | 1.41 | 0.095 | G2 |
| G2_toxicchat_dense100 | 2,244 | 8,976 | 0 (44 identical requests within the arm) | 8,932 | 5,658,154 | 0.238 | 1.37 | 0.326 | G1c |
| **Total** | | | | **37,790** | **≈ 30.3M** | **1.274** | | **1.815** | |

**By hypothesis.** The bare controls are booked under the dense100 arms.

| Hypothesis | Arms | Est. $ |
|---|---|---|
| G1c, G5, G1a, G1b | three dense100 arms, which also carry the shared bare controls | $0.86 |
| G2 | two shares arms | $0.16 |
| G3 | top3 and match3 | $0.28 |
| G4 | two dense5 arms | $0.52 |
| G5 | none (reuses bare and dense100) | $0 |

**Caveats on the estimate.**

* CFPB is priced on 1,572 sealed items, including the out-of-scope rows that the label filter drops. The in-scope CFPB cost is about 7 to 11% lower.
* The matched G3 arm is priced with a random 3-subset proxy. The real arm repeats the top-3 request for the about 18% infeasible items (no cost) and relabels other ranks for the rest. Its cost is within a few cents of the proxy.
* Expected live estimate: about $1.7 to $1.8 calibrated, or $1.2 to $1.3 at the formula.

**Label-free local-model check** (`--dry`).

* **Reproduction.** Refitted on the P = 100 pool with 4 BLAS threads, the tuned LR chose C = 100 and the temperatures 1.067373 / 1.139285 / 1.067373 of round 10. On the old dense-arm items (1,300 / 1,600 / 2,600) it sends exactly 33.0% / 21.5% / 8.0% to Jev at the frozen thresholds: **reproduced**.
* **Thread count.** With 1 thread instead of 4 the lbfgs fit at C = 100 differs by up to 0.10 in a probability, so the thread count is frozen (`LR_THREADS = 4`). This is disclosed as a numerical fragility of the local model.
* **Share sent on the fresh items**, at the frozen thresholds (label-free; known before the run; the G1 condition is ≤ 40%):

  | Dataset | Share sent | Note |
  |---|---|---|
  | tweets | 34.4% | |
  | CFPB | 26.1% | of the 1,572 sealed items; the in-scope share is computed after unsealing |
  | ToxicChat | 8.2% | |

**Free mock run** (`--mock --items 40`: mock backend, pseudo labels, `cache_mock.sqlite`, output in a scratch directory). It ran the whole live and analysis path end to end, including the G3 matching (37 of 40 feasible under pseudo labels) and every output file. The numbers are meaningless by construction.

**Spend.** The ledger is about $29.5 (findings §20 plus round 11's $0). With this batch the total stays near $31.5, far below the $137 freeze.

## 11. Commands

```
cd C:\Users\user\OneDrive\Medium\new_posts\jev_prompt_engineering
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set PYTHONIOENCODING=utf-8
REM before freezing (done 2026-11-09): label-free item list + cost table
C:\Users\user\.jev-prompt-lab\venv\Scripts\python.exe -m jev_prompt_lab.stages.gate2 --dry --write-items
REM optional free smoke test of the whole code path (mock backend, pseudo labels; use a scratch JPL_DATA_DIR copy if preferred)
C:\Users\user\.jev-prompt-lab\venv\Scripts\python.exe -m jev_prompt_lab.stages.gate2 --mock --items 30 --out-dir <scratch>
REM freeze (coordinator), then launch
C:\Users\user\.jev-prompt-lab\venv\Scripts\python.exe scripts\freeze_manifest_gate2.py
bash scripts/run_gate2.sh
```

`run_gate2.sh` does the following, in order:

1. Sets `JPL_SPEND_CEILING_USD` = the ledger total at launch + 2.2.
2. Verifies the Gate 2 manifest.
3. Verifies that no frozen Gate file changed.
4. Runs `--live --max-usd 2.0`.
5. Runs `--analyze`, a cache-only re-score that reproduces the live numbers.

Do not set `HF_HUB_OFFLINE=1`, because CFPB is streamed from the Hub, as in the Gate.

## Appendix A. Exact texts and parameters

* **Shares sentence.** Instruction + ` Approximate share of past cases by option: <option> <share>%, ...`, with options in decreasing share and shares to 0 decimals (`r8_retrieval.prior_sentence`, `prod.PRIORS`).
* **Wrong labels (G3, both arms).** `r8_mechanism.wrong_label(ns, item_id, pool_idx, true, 'uniform')`: a seeded class other than the neighbour's true label. It can be the item's gold class.
* **Cascade.** Local iff max_c LR100(c) > t (strict), as in round 10.
* **Ensemble smoothing.** 0.001 added to each of the three vectors, as in round 10.
* **Tuned LR.**
  * C is chosen from {0.1, 1, 10, 100, 1000} by stratified k-fold CV, with k = min(5, the smallest class count) and `random_state` 0.
  * The temperature is chosen on a 121-point log grid in [0.02, 50].
  * Round 10's fits at P = 100 chose C = 100 (T = 1.067 tweets, 1.139 CFPB, 1.067 ToxicChat).
  * At P = 5, the CV has 5 folds of 4 training examples per class.
  * Every fit runs under `threadpoolctl.threadpool_limits(4)`, round 10's setting. Without it the C = 100 fit is not bit-stable (Section 10).

## Appendix B. G3's matched random-rank rule

The rule is designed independently of the round-11 free analysis, which only supplied the planning effect.

1. **Setup.** An item has S shown examples: the TF-IDF top 20 of the 100-per-class pool, at most 3 per label, in rank order. w(r) is the T4 wrong label of the example at shown rank r.
2. **Signature.** For a 3-subset R of ranks:

   signature(R) = (#{r ∈ R : label(r) = gold}, #{r ∈ R : label(r) ≠ gold and w(r) = gold})

   The first count is the gold-labelled examples relabelled away. The second is the non-gold examples relabelled *into* the gold class.
3. **The two arms.** The top-3 arm relabels R_top = {0, 1, 2}. The matched arm relabels a 3-subset R drawn uniformly from all 3-subsets of the S shown ranks with signature(R) = signature(R_top) and R ≠ R_top. The draw is seeded by `random.Random("gate2match/<dataset>/<item id>")`.
4. **What is matched.** Both arms remove the same number of gold-labelled examples, add the same number of gold labels, and therefore leave the same number of gold-labelled examples shown. They also use the same wrong-label rule. Only the ranks differ.
5. **Feasibility.** An item is infeasible when S < 3, or when R_top is the only subset with its signature. In practice that is when the three nearest are the only three gold-labelled examples shown: signature (3, 0) with gold shown = 3. An infeasible item sends the top-3 request again (an identical request, no new cost) and is excluded from G3.
6. **Feasibility on the old items.** On the 600 old T4 tweets items, with golds from `gate_items.csv`, the rule was feasible for 494 (82.3%). All 106 infeasible items had signature (3, 0). The matched arm's mean relabelled rank was 6.8, against 1.0 for top 3, and 31% of the matched subsets included rank 0. The median number of eligible subsets was 219.
7. **The estimand.** Therefore: on items where the nearest three are not the only shown gold evidence, does relabelling the nearest three hurt more than relabelling three others with identical gold-evidence accounting?
