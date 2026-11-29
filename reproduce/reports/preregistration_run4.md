# Pre-registration: Run 4, a fourth confirmatory run on where to combine evidence and why the last correct example matters

MANIFEST_SHA256: 34fc11532772c44e65bf7d32bdb2145fa95afdbbe09c2b5dcd511850d6fa47a8 (registry_post/freeze/manifest_run4_20261109T202024Z.json)

Date: 2026-11-09. Model: TypeSafe Jev 1.13 (`jev-1.13.0`; the backend checks the returned model ID on every response). Code: `src/jev_prompt_lab/stages/run4.py` (arms, analysis) and `src/jev_prompt_lab/datasets/run4.py` (items). Run script: `scripts/run_run4.sh`. All paths in this document are relative to the project repository.

**Freeze.** `scripts/freeze_manifest_run4.py` writes `registry_post/freeze/manifest_run4_<UTC>.json`. It hashes (SHA-256):

* this file, in its canonical form (see the recipe below);
* the Run 4 code (`stages/run4.py`, `datasets/run4.py`, `scripts/freeze_manifest_run4.py`, `scripts/run_run4.sh`);
* the label-free item lists `registry_post/run4/run4_items.json` and the design constants `registry_post/run4/run4_design.json`;
* everything the Run 3 manifest freezes, which contains everything the Gate 2 and first-Gate manifests freeze.

`stages/run4.py --live` and `--analyze` refuse to run unless all four manifests verify (Run 4, Run 3, Gate 2, the first Gate). `--live` also refuses if a fresh-item list recomputed from the response cache differs from the frozen list, which would mean a fresh item was sent after the freeze.

**Hash recipe for a deposited copy.** Normalise to LF, restore the placeholder line, then hash:

1. normalise every line ending to LF (a copy saved on Windows or downloaded through a browser may carry CRLF);
2. replace the line that starts with `MANIFEST_SHA256:` by exactly `MANIFEST_SHA256: <filled at freeze>`;
3. take the SHA-256 of the UTF-8 bytes and compare it with the manifest entry for `reports/preregistration_run4.md`; then recompute the manifest's aggregate hash from its file list.

`python scripts/freeze_manifest_run4.py --check-deposit <file>` runs the three steps. The file is written with LF line endings only, and the freeze refuses a copy that contains a CR. After the freeze the `MANIFEST_SHA256` line carries the aggregate hash and the manifest's file name.

**Deposit.** The author chose an internal freeze only: this file is not deposited publicly. The freeze manifest, written before any Run 4 request, is the time-stamped record. The file still contains no keys, no account names and no local paths, so it can be shared later, and any copy verifies by the recipe above.

**Status.** This run is confirmatory for the 5 tests of the family in Section 4.1 and for nothing else. The SuperICL, time-split and pool-redraw blocks are pre-specified secondary or descriptive estimates without a decision. The run is done once. Every outcome is reported, including those that go against the paper.

## 0. What was looked at before freezing

**Fresh items (X1, X3, SuperICL, time split).**

* No model output exists for any fresh item: no request containing one has been sent (rule R1, Section 2). The dry run also found no Run 4 request in the response cache (every cache-key lookup of a fresh-item request missed).
* No label of a fresh item was read. `--dry` builds every item sealed (gold = `<sealed>`). The fresh lists are computed from sealed items only.

**Already unsealed material used for planning.**

* The Run 3 items, whose labels were unsealed by Run 3's pre-registered analysis: item-level SDs and class-level heterogeneity of the X1 contrasts on the same three datasets, the H2 relabel steps, and the H2 rival draws (`stages/run4.py --plan`, Appendix D).
* Round 13's tempered-combination analysis (A2), fitted by gold log-loss on already unsealed items of Runs 1 to 3: the source of the frozen exponents of the secondary estimate X1b_tempered (Section 4.1).
* The Run 2 (Gate 2) items, which X2 re-uses. Their labels and all their Run 2 outcomes are known, so X2 is secondary and descriptive by construction.

**The CFPB time split.** The windows were chosen from a label-free scan of the stream order: the date received and whether a narrative is present, per block of 50,000 rows (Section 2.4). The products of pool-window complaints are dev-side labels (they are never test items) and are read in `--dry` to build the pool. In the sealed pass the parquet reader decodes the product column of every row, but for test-window rows the value is discarded without being stored, counted or compared.

Nothing in this design was computed from a fresh item's label.

**Written before any Run 4 request:** the SuperICL sentence (Appendix A), the X3 manipulation rule (Appendix B), the pool-redraw rule (Appendix C), the time-split windows and every threshold below.

## 1. Claims under test

| Exp. | Narrative result | Question | Reviewer demand | Status |
|---|---|---|---|---|
| X1 | R3: where to combine depends on the label budget | Is one bare call combined LOCALLY with a classifier as accurate as the kNN-20 prompt, at 5 and at 100 labels per class, on fresh items? | v7 R1, X1 | confirmatory (X1a, X1b) |
| X3 | R2: wrong information subtracts; the loss accelerates at the last correct example (Run 3 steps 2.9, 8.5, 26.8) | Is the acceleration about the gold evidence that is removed, or about the evidence handed to a rival? | v7 R1, X3 and Q1 | confirmatory (X3a, X3b, X3c) |
| SI | R3 | Does stating the local classifier's label and confidence in the request (SuperICL) match combining it locally? | v7 R2 | secondary |
| TS | R3 and Rule 8 | Do the R3 comparisons hold on a CFPB time split with natural, unbalanced pools, in accuracy, macro-F1 and worst-class recall? | v7 R3, R3-X2 | secondary |
| X2 | R3 (G4, G5) | Are the Run 2 G4 and G5 contrasts stable across independent pool draws? | v7 R1, X2 | secondary, descriptive |

## 2. Items

### 2.1 The fresh-item rule

Run 3's rule (`datasets/run3.py`), applied to Run 3's candidate sets and re-run against the observation log as it stands now. A Run 4 item passes the Gate rules (`datasets/gate.finish`: pool and dev-item twins removed, one seeded label-free order) and then:

* **R1, never sent.** The item id appears in no tag of the observation log of the response cache (table `obs`, opened read-only). Tags of Run 3 (`R3_`) now count, so every Run 3 item that was sent is excluded. Only Run 4's own tags (`R4_`) are ignored, so the rule gives the same answer before and after this run. MetaTool's readable and cryptic ids of the same row count as one.
* **R2, no sent twin.** The normalised text does not equal, and its TF-IDF cosine (word 1-2-grams, sublinear tf) is below 0.9 to, every text in SENT(d): the texts of every Gate-type item of d whose id is in the log, plus every dev-side text of d when any dev-side id of d is logged (LEDGAR: all train texts; MetaTool: every dev-universe query; MASSIVE: no dev-side id is logged).

R1 and R2 run on sealed candidates. The lists are frozen in `registry_post/run4/run4_items.json` (ids in order, digests, removal statistics). Near-duplicate groups (the secondary cluster unit) are recomputed on the fresh items alone after unsealing. Arms use the first n analysed items of each dataset's fixed order (after the label filter for LEDGAR), so arms are nested.

**MetaTool reserve.** Run 3 froze the last 1,000 fresh MetaTool items as a reserve. Run 4 uses the non-reserve fresh items first and then the first 600 reserve items in the fixed order. The last 400 reserve items are never used by Run 4 and stay available.

### 2.2 Fresh-item table

Computed by `--dry` on 2026-11-09 against the observation log as it stood then (1,697,124 rows; ledger $34.507). "Sent (R1)" counts Gate-type ids in the log; for LEDGAR and MetaTool it includes Run 1, and for every dataset it includes Run 3.

| Dataset | Candidates after the Gate rules | Sent (R1) | Removed as sent twins (R2) | **Fresh, usable by Run 4** | Used by Run 4 | Left unused |
|---|---|---|---|---|---|---|
| MASSIVE (60 intents) | 2,931 | 1,200 (Run 3) | 6 | **1,725** | all 1,725 (X1); the first 600 (SI) and 400 (X3) are nested in them | 0 |
| LEDGAR (25 clause types) | 9,657 | 2,200 (Run 1 1,000; Run 3 1,200) | 1,741 (twins of train texts or sent items) | **5,716** sealed, about 3,000 in the 25 dev classes (in-scope share 0.525) | the first 1,500 in-scope (X1; SI 600 and X3 400 nested) | about 1,500 in-scope |
| MetaTool (20 tools) | 4,384 | 1,600 (T7 1,000; Run 3 600) | 3 | **2,381** = 1,781 non-reserve + the first 600 of Run 3's reserve | all 2,381 (X1; X3 400 nested) | the last **400** reserve items |
| CFPB time split (8 products) | 5,823 of the 6,000 sampled 2026 rows (177 pool twins removed) | 0 | 454 (twins of narratives of rows 0 to 399,999) | **5,369** sealed, about 4,800 in the 8 dev products | the first 2,000 in-scope (TS) | about 2,800 in-scope (and 72,000 further 2026 rows never sampled) |
| Run 2 tweets (X2) | not fresh: unsealed by Run 2 | | | | the first 600 of 1,170 | |
| Run 2 CFPB (X2) | not fresh: unsealed by Run 2 | | | | the first 400 of 1,406 | |

No Run 4 request on a fresh item is in the cache (every lookup missed). The other datasets of Run 3's scan have no fresh items left or were not selected for the reasons Run 3 gives (2 to 9 classes, or too few items).

### 2.3 Datasets

| Key | Fresh source | Dev namespace (pool, options, paraphrases), unchanged | Options | Kind | Label filter | Used by |
|---|---|---|---|---|---|---|
| massive | MASSIVE en `test` | `prod_ext.massive('en')`, 60 intents | 60 | intent | none | X1, X3, SI |
| ledgar | Gate LEDGAR test items | `prod.ledgar`, top-25 clause types | 25 | topical | one of the 25 dev classes | X1, X3, SI |
| metatool | Gate MetaTool holdout, readable names | `prod_ext.metatool`, 20 tools | 20 | tool | none | X1, X3 |
| cfpbt | CFPB complaints received in 2026, stream rows 400,000 and above | the 8 dev products and the 2 CFPB paraphrases of `prod.cfpb`; a NEW natural pool (Section 2.4) | 8 | topical | one of the 8 dev products | TS |
| tweetfin, cfpb | the frozen Run 2 (Gate 2) fresh lists, already unsealed | the Gate dev namespaces; redrawn pools (Appendix C) | 20, 8 | topical | as Run 2 | X2 |

### 2.4 The CFPB time split (R3-X2)

**Does the source have a date field?** Yes. The Mouwiya mirror of the CFPB Consumer Complaint Database (the source of every CFPB set in the project, `datasets/prod.py`) carries `date_received`. No paid source is needed.

**The stream is not in date order.** A label-free scan on 2026-11-09 read `date_received` and whether a narrative is present for all 16,558,052 rows (blocks of 50,000; the product column was not read). Rows 0 to 399,999, the only rows any earlier code read, hold just 7,060 narratives, almost all received in 2026 (6,964). Rows 400,000 and above hold 3,763,151 narratives from 2015 to mid-2026, including 1,222,014 received in 2025 and 78,198 received in 2026 (January 22,244; February 11,573; March 20,713; April 19,179; May 3,323; June 1,166). Earlier Gates could not build a time split because they read only the first 400,000 rows; the later rows make it possible.

**The split (year Y = 2025, Y + 1 = 2026).**

* **Test window:** complaints with a narrative received on or after 2026-01-01, at stream rows 400,000 and above. No code before Run 4 read these rows, so none was sent; R1 checks this against the log anyway (`cfpb-test-<row>` and `cfpbt-test-<row>`). R2 removes every candidate that is an exact or TF-IDF ≥ 0.9 twin of any narrative of rows 0 to 399,999, a superset of every CFPB text ever sent.
* **Candidates:** the 6,000 test-window rows with the smallest label-free Gate order key (`sha1(gate/cfpbt/2026-11-08/<row>)`), then the Gate rules (twins of the pool removed, the same key as the fixed order). After unsealing, the label filter keeps the 8 dev products. Arms take the first 2,000 analysed items.
* **Pool window:** complaints with a narrative received in 2025 whose product is one of the 8 dev products, from any stream row (pool labels are dev-side; a pool text is never a test item).
* **Natural pool:** a uniform random sample of the pool window (the 800 rows with the smallest key `sha1(run4/cfpbt/pool/<row>)`, after dropping exact duplicates): the label budget of a balanced 100-per-class pool, but with the classes in their natural proportions, so the tail classes get a handful of examples. No balancing, no cap per class.
* **Prior for the local models:** the class shares of the whole in-scope 2025 window, the shares a deployment would have estimated from its own past year.
* **Options and paraphrases:** the 8 dev products and the two dev CFPB paraphrases, so the requests have exactly the CFPB dev format.

**Realised by `--dry`:** 78,198 test-window rows (received 2026-01-01 to 2026-06-12), of which 6,000 were sampled; 1,204,758 in-scope pool-window complaints (2025-01-01 to 2025-12-31). Natural shares of the 2025 window: credit reporting 75.8%, debt collection 8.4%, money transfer 5.4%, checking or savings 4.3%, credit card 3.4%, mortgage 1.2%, vehicle loan 1.0%, payday loan 0.6%. The 800-complaint pool holds 594 / 74 / 43 / 38 / 31 / 5 / 8 / 7 examples of these classes (in that order), so the three smallest classes have 5 to 8 examples: the unbalanced, production-shaped pool the reviewer asked for.

**What the split does and does not remove.** Every pool complaint predates every test complaint, so drift in topics, wording and class shares between 2025 and 2026 is inside the comparison. The test complaints are the latest the mirror holds, but whether they postdate Jev 1.13's training data is not known, so the split is not a guaranteed contamination-free set.

### 2.5 Run 2 items and the redraw population (X2)

X2 uses the first 600 Run 2 tweets and the first 400 Run 2 CFPB items in the Gate 2 order. Their bare calls and their Run 2 kNN-20 calls (pool draw 0) are cached. Five new pools are drawn per dataset (Appendix C) from the full non-dev population of each class: the dev builder run without a pool cap, whose first 100 rows per class are the Run 2 pool. Population rows that are exact or TF-IDF ≥ 0.9 twins of an X2 item are removed first, so no redrawn pool contains a near copy of an item (the Gate rule gave the Run 2 pool the same property).

**Realised by `--dry`.** Tweets: 16,590 population rows (122 removed as item twins); every class has at least 44 rows and 18 of 20 have at least 100, so the five new 100-per-class pools share 26 to 29% of their rows with the Run 2 pool (1,913 rows per pool: IPO has 44 rows and Gold 69). CFPB: only 1,804 population rows (2 removed), because the dev scan of rows 0 to 79,999 holds few narratives; three classes have fewer than 100 rows (credit reporting 89, payday loan 56, vehicle loan 95), so at P = 100 their pools are identical in every draw, and the new pools share 62 to 66% of their rows with the Run 2 pool. **CFPB's P = 100 redraws therefore measure only part of the pool-draw variance; its P = 5 redraws and every tweets redraw are close to independent.**

## 3. Frozen pipeline

Every request is built by an existing dev or Gate builder on the dev namespace (same pool, option order, paraphrases, TF-IDF vectorizer fitted on pool plus dev texts, dense retriever `BAAI/bge-small-en-v1.5`). Options are permuted by `seed_of(item.id)` as in dev. Every arm uses the two dev paraphrases (0 and 1). The Run 4 additions are the X3 displays, the SuperICL sentence, the redrawn X2 pools and the time-split namespace.

| Arm | Datasets | Control → treatment | Builder | n (items) | Used by |
|---|---|---|---|---|---|
| dense5 | massive, ledgar, metatool | bare → dense kNN-20 from the first 5 per class | `r8_retrieval.examples_arm(retrieved_examples(nd, item, 5, 20))` (dev `gk20_dense_P5`, Gate 2 `dense5`) | 1,725 MASSIVE (all usable), 1,500 LEDGAR, 2,381 MetaTool | X1a |
| dense100 | the same | bare → dense kNN-20 from 100 per class | the Gate `gk_dense` arm | the same | X1b |
| sicl5, sicl100 | massive, ledgar | bare → bare + the SuperICL sentence for the tuned LR at 5 or 100 per class | `stages/run4.sicl_arm` (Appendix A) | 600 | SI |
| x3: del k, dist k, same k | massive, ledgar, metatool | clean TF-IDF kNN-20 (the H2 display) → k gold examples deleted / relabelled to distinct rivals / relabelled to one rival | `stages/run4.x3_arm_make` (Appendix B) | 400 | X3a-c |
| ts_dense | cfpbt | bare → dense kNN-20 from the natural pool | `retrieved_examples` on the time-split namespace | 2,000 | TS |
| x2 s, P | tweetfin, cfpb | bare → dense kNN-20 from pool draw s at P = 5 or 100 (s = 0 is the Run 2 pool, cached) | `stages/run4.pool_arm` (Appendix C) | 600, 400 | X2 |

* **Shared requests.** The bare request of an item is identical in every arm that uses it and is sent once. The clean X3 display is shared by the 8 X3 arms. `same 1` equals `dist 1` and is not a separate arm. X2 pool draw 0 is byte-identical to the Run 2 arms (the dry run checks that every such request is a cache hit).
* **Local models (CPU, no API).** All are label-free at prediction time and fitted on pool labels only.
  * Tuned dense LR: `analysis_r9_baselines.lr_fit_predict` (C by stratified CV log loss on the pool, temperature on out-of-fold logits), 4 BLAS threads, on the first P per class, prior-corrected. Classes absent from a natural pool get probability 0.
  * Dense nearest centroid (round 12's rule): softmax(cos/τ) to the class means, τ by leave-one-out log loss on the pool, prior-corrected.
  * Frozen Gate vote: dense top 10, similarity-weighted, prior-corrected (`stages/gate.vote_probs`).
  * Prior correction: p'(c) ∝ p(c) × prior(c) / pool_share(c). Priors: Run 3's (`stages/run3.class_prior3`) for the fresh sets; the Gate's (`prod.REST_PRIORS`) for X2; for the time split, the class shares of all in-scope pool-window complaints (so the correction is close to the identity on a natural pool).
  * Products: argmax of (bare + 0.001) ⊙ (model + 0.001) ⊙ ..., per paraphrase (the Gate 2 G5 rule).
* **Model and engine.** `jev-1.13.0`, the response cache keyed by the exact wire body, the runner's budget guard on every send with `JPL_SPEND_CEILING_USD` = the ledger total at launch + $7.5, a per-arm cap of $0.9 (formula estimate), and a refusal above `--max-usd 7.0` (calibrated estimate).

## 4. Hypotheses

**Common definitions.**

* **Item value.** The accuracy of a system on an item is the mean over the two paraphrases of [argmax = gold], read in the response's own option order (`stages/gate._hit`). Local models do not depend on the paraphrase; a product uses the bare response of the same paraphrase. Every statistic is the mean over items of a paired difference, in accuracy points.
* **Primary cluster unit: the gold class, resampled within each dataset** (dataset-stratified class clustering, as Run 3). Near-duplicate groups are the secondary unit.
* **Pooling.** Every test is pooled over MASSIVE, LEDGAR and MetaTool. The estimand is the dataset-equal average of the per-dataset paired differences. Each dataset is bootstrapped within itself, and a pooled draw is the mean of the datasets' draws.
* **Bootstrap.** 20,000 draws, seed 20261111 plus a fixed offset per test, component and scheme.
* **Family.** {X1a, X1b, X3a, X3b, X3c}, Holm at family-wise α = 0.05. Nothing outside the family enters the correction. The families of the first Gate, Gate 2 and Run 3 are closed and are not re-corrected.

### 4.1 The confirmatory family

**X1a. At 5 labels per class, one bare call combined locally is non-inferior to the prompt.**

* Estimand: Δ = acc(bare × tuned LR5) − acc(dense kNN-20 prompt from the same 5 per class), pooled.
* Pre-specified product: the plain product (bare + 0.001) ⊙ (LR5 + 0.001). The tuned LR is pre-specified over the nearest centroid because its class-level heterogeneity on the Run 3 items of these datasets was much smaller (MetaTool τ 3.4 against 10.2 points), which gives the test its power; the two products had similar point estimates there (+0.08 and +0.42). bare × centroid5 is a pre-specified secondary estimate (X1a_cent).
* Test: non-inferiority at −1.5 points, p = (1 + #{Δ* ≤ −0.015}) / (B + 1).
* Paraphrases 0 and 1, averaged. Class clusters. n: Section 4.3.

**X1b. At 100 labels per class, the G5 product is non-inferior to the prompt.**

* Estimand: Δ = acc(bare × vote × tuned LR100) − acc(dense kNN-20 prompt from 100 per class), pooled. The product is G5's, unchanged.
* Test: non-inferiority at −1.5 points. Paraphrases 0 and 1. Class clusters.
* Tempered variant (secondary only, X1b_tempered): the score α·log(bare + 0.001) + β·log(vote + 0.001) + γ·log(LR100 + 0.001), with ONE frozen exponent set in `registry_post/run4/run4_design.json`: **α = 0.3579 (bare), β = 0.1310 (vote), γ = 0.6201 (tuned LR100)**. Rule: each exponent is the median, taken separately, of the 60 cross-fitted fits of round 13's A2 analysis (12 dataset rows × 5 cluster folds, each fitted by gold log-loss on 4 of 5 folds; Runs 1 to 3, already unsealed items). The fold fits were recomputed with A2's own data, folds and fitter; every row's full-data exponents and fold ranges match the round 13 table. (The median of the 12 full-data sets, 0.342 / 0.142 / 0.628, is a cross-check only.) The three Run 3 rows of A2 are MASSIVE, MetaTool and LEDGAR items, which are not Run 4 items. There is no tempered set at 5 per class. X1a and X1b stay plain.

**X3. How H2's wrong class was drawn in Run 3.** `stages/run3.dose_arm` calls `r8_mechanism.corrupt_labels(..., 'uniform')`, which gives each relabelled example `wrong_label(namespace, item id, pool index, true label, 'uniform')` = `random.Random("r8wl/<namespace>/<item id>/<pool index>").choice(options other than its true label)`. Only gold-labelled examples are relabelled, so each one goes to a class drawn uniformly from the K − 1 non-gold options, independently of the other relabels. Two or three relabels can therefore land on the same rival, and a rival can be a class already shown with its own examples. On the Run 3 H2 analysis items (exactly 3 gold examples shown) the two relabels of k = 2 hit the same rival on 0.9% (MASSIVE), 3.2% (LEDGAR) and 4.1% (MetaTool) of items, and at k = 3 some rival received at least two on 3.5%, 11.7% and 15.7%. On CFPB (8 options) the expected shares are 14.3% and 38.8%. So H2 mostly moved evidence to distinct rivals, and it cannot separate "the gold evidence is gone" from "a rival received evidence".

**X3 design (Appendix B).** At the fixed H2 display (TF-IDF kNN-20 from 100 per class, at most 3 shown per label), on items with exactly 3 gold-labelled examples shown, the same k ∈ {1, 2, 3} gold examples (seeded random order, nested in k) are (a) relabelled to ONE common rival r1 (`same k`), (b) relabelled to DISTINCT rivals r1, r2, r3 (`dist k`), or (c) DELETED from the display, with no relabel (`del k`). The rivals are three distinct non-gold options drawn uniformly at random per item. `same 1` = `dist 1`. Per item: a0 (clean), D1-D3, R1-R3 (distinct), S2, S3. Paraphrases 0 and 1 averaged; class clusters; pooled.

**X3a. Deletion costs less than relabelling.**

* Estimand: Δ = mean over k = 1, 2, 3 of [D_k − R_k] (relabelling = to distinct rivals, the closest analogue of H2's draw). Test: superiority, p = (1 + #{Δ* ≤ 0}) / (B + 1).
* "At each k" is a pre-specified wording qualifier (not a test): each pooled per-k estimate D_k − R_k must be above 0, else the decision reads "confirmed, not at every k (k = …)".

**X3b. One rival costs more than distinct rivals.**

* Estimand: Δ = mean over k = 2, 3 of [S_k − R_k]. Test: harm, p = (1 + #{Δ* ≥ 0}) / (B + 1). Qualifier: each of k = 2 and k = 3 below 0.

**X3c. Deletion still shows a jump at k = 3 (the "last correct evidence" account).**

* Estimand: Δ = (D2 − D3) − (D1 − D2), the excess of the deletion loss at the last gold example over the loss at the second. Test: superiority, p = (1 + #{Δ* ≤ 0}) / (B + 1).
* Reading (pre-registered): X3c confirmed → the acceleration survives without any wrong label, so it is about losing the last correct example. X3c not confirmed and X3a confirmed → the acceleration needs the relabel, so it is about the evidence handed to rivals. The relabel curvature (R2 − R3) − (R1 − R2) and its difference from the deletion curvature are secondary estimates.

### 4.2 Qualifiers and decisions

* **Decisions** (Holm-adjusted): X1a, X1b: **non-inferior** if rejected, else **not shown non-inferior**. X3a-c: **confirmed** if rejected, else **not confirmed**.
* **Qualifiers** (wording conditions, not tests; they never change a Holm decision): "not consistent across datasets" when a dataset's own point estimate is on the wrong side (X1: ≤ −1.5; X3a, X3c: ≤ 0; X3b: ≥ 0); "not consistent across paraphrases" when the pooled estimate under paraphrase 0 or 1 alone is on the wrong side; "not at every k" for X3a and X3b as defined above.

### 4.3 Power under dataset-stratified class clustering

Normal approximation. Per-dataset SE = sqrt(sd²/n + τ²/G_eff), where τ is the between-class SD of the class-level effect and G_eff = 1/Σ(class share)²; pooled SE = sqrt(Σ SE_d²)/3. Power is given at the Bonferroni level α/5 (z = 2.326, a lower bound for Holm), at α/2 (Holm's level for a test ranked fourth of five) and at α (Holm's last step). Planning rule, as in the Gate and Run 3: superiority and harm effects are the old effect shrunk by 50%; non-inferiority uses the full old difference. Planning values and sources are in Appendix D; `stages/run4.py --dry` prints the same numbers (`power_table`).

| Test | Estimand | Margin / direction | n analysed (MASSIVE / LEDGAR / MetaTool) | Planned distance to the bound | Pooled SE | Power at α/5 | at α/2 | at α (Holm last) | 80% power at α/5 for a distance of |
|---|---|---|---|---|---|---|---|---|---|
| **X1a** | bare × LR5 − prompt5 | > −1.5 (NI) | 1,725 / 1,500 / 2,381 | 1.58 (Δ = +0.08) | 0.48 | **0.83** | 0.91 | 0.95 | 1.53 |
| **X1b** | G5 product − prompt100 | > −1.5 (NI) | 1,725 / 1,500 / 2,381 | 1.98 (Δ = +0.48) | 0.37 | **1.00** | 1.00 | 1.00 | 1.17 |
| **X3a** | mean_k (D_k − R_k) | > 0 | 308 / 376 / 356 (feasible, of 400) | 5.42 | 1.07 | **1.00** | 1.00 | 1.00 | 3.38 |
| **X3b** | mean_{k=2,3} (S_k − R_k) | < 0 | the same | 4.30 | 1.15 | **0.92** | 0.96 | 0.98 | 3.63 |
| **X3c** | (D2 − D3) − (D1 − D2) | > 0 | the same | 11.77 | 2.58 | **0.99** | 1.00 | 1.00 | 8.19 |
| X1a_cent (secondary) | bare × centroid5 − prompt5 | > −1.5 | 1,725 / 1,500 / 2,381 | 1.92 | 0.98 | 0.35 | 0.49 | 0.62 | 3.12 |

Every test uses paraphrases 0 and 1 (averaged per item) and class clusters within dataset; the n are the planned analysed items (LEDGAR: in-scope items; X3: items with 3 gold examples shown, at the Run 3 feasible shares).

* **X1a** is the binding test. Its SE is dominated by the class-level term of MASSIVE and MetaTool, which more items do not shrink; using every usable MASSIVE item and MetaTool's non-reserve items plus 600 reserve items lifts its power to 0.83 at α/5. Because the four other tests are planned near power 1 and will most likely be rejected first, Holm will most likely test X1a at α/2 or α, where its power is 0.91 and 0.95. The brief's target of 0.8 is therefore met in planning; if the realised n is smaller (Section 9), the power at the realised n is reported.
* **X1a_cent** (bare × centroid) would have power 0.35 at α/5 and stays secondary.

### 4.4 Secondary: SuperICL (no decision, outside the family)

* **Construction** (Xu et al. 2023, arXiv:2305.08848): the plug-in model's prediction and confidence are placed with the input. Here the plug-in is the prior-corrected tuned dense LR (LR5 at 5 per class, LR100 at 100 per class), and one sentence is appended to the instruction, the place where the G2 shares sentence goes (Appendix A). It is not placed in the option descriptions, because those carry the kNN examples and the two channels would then be confounded; and SuperICL attaches the plug-in output to the test input, not to the label definitions.
* No demonstrations are added (SuperICL's demonstrations would be the kNN-20 arm itself). The comparison is therefore "classifier in the request" against "classifier in a local product" and against "examples in the request".
* **Datasets and n:** MASSIVE and LEDGAR, the first 600 items of X1 (nested), paraphrases 0 and 1.
* **Estimates** (pooled, dataset-equal, class and near-duplicate clusters; 90% intervals; raw p): at P = 5 and at P = 100, SuperICL − kNN-20 prompt (non-inferiority p at −1.5), SuperICL − local product (bare × LR5 at 5, the G5 product at 100; non-inferiority p at −1.5), SuperICL − bare and SuperICL − the plug-in alone (superiority p). Descriptive: the share of SuperICL answers equal to the plug-in label, and SuperICL accuracy when the plug-in is right and when it is wrong.

### 4.5 Secondary: the CFPB time split (no decision)

* **Systems:** bare Jev; the dense kNN-20 prompt from the natural pool; the local product bare × vote × tuned LR, both fitted on the natural pool; the tuned LR alone.
* **Metrics** (single-call convention: computed per paraphrase, then averaged): accuracy, macro-F1 over the classes present among the test items, and worst-class recall.
* **Reported:** each system's metrics, and the contrasts prompt − bare, product − prompt, LR − prompt, product − bare and product − LR, with 90% intervals from a near-duplicate-group bootstrap (primary for this block: 8 classes with one dominant class make class clusters too coarse) and from a class bootstrap, and one-sided superiority p-values; per-class recall of every system next to the pool count of the class.
* **Feasibility:** feasible from the free public mirror (Section 2.4); no paid source is needed.

### 4.6 Secondary and descriptive: pool redraws (X2)

* **Contrasts per pool draw s = 0..5 and dataset:** G5: the product bare × vote_s × LR100_s − the kNN-20 prompt from draw s (100 per class); G4: kNN-20(5) from draw s − bare, − LR5_s and − centroid5_s (reported as system − prompt); also bare × LR5_s and bare × centroid5_s − prompt (the X1 contrasts on the Run 2 items).
* **Reported:** per draw, the pooled (dataset-equal) and per-dataset estimates with 90% near-duplicate and class intervals; across the 6 draws (and the 5 new ones alone), the mean, SD, minimum and maximum; the number of draws above the decision bound (−1.5 for G5, 0 for G4) and above 0; whether the sign is the same in every draw; and a pool × item bootstrap of the across-draw mean (clusters resampled within each dataset and shared across draws, the 6 draws resampled jointly), with its 90% interval and the one-sided p for the bound.
* **Wording:** "Across six pool draws the G5 difference ranged from A to B (mean M, SD S); it was above −1.5 in N of 6 draws." Never "confirmed": these items were unsealed by Run 2.

## 5. Analysis (pre-registered rule)

1. **Units and completeness.** Only items with complete responses (both paraphrases, both sides) enter. The run is valid only if every arm has complete responses for at least 98% of its items. Failed requests may be re-sent. Missing items are not imputed. X3 uses items complete in all 8 X3 arms and with exactly 3 gold examples shown.
2. **Bootstrap.** Cluster bootstrap of the mean paired difference (`stages/gate.boot_means`), clusters = gold classes within each dataset, 20,000 draws.
3. **p-values.** One-sided, as defined in Section 4 (`stages/run4.p_value`). The bootstrap floor is 1/20,001.
4. **Pooling.** Dataset-equal average; pooled draws = the mean of the datasets' independent draws.
5. **Multiplicity.** Holm step-down (`stages/gate.holm`) over {X1a, X1b, X3a, X3b, X3c} at α = 0.05.
6. **Decisions and qualifiers:** Section 4.2.
7. **Intervals.** Each test is reported with its point estimate, its 90% class-cluster interval, the Bonferroni-level interval (α = 0.05/5 per side), the raw p, the Holm-adjusted p and the decision; per-dataset estimates and the X3 per-k components are reported for every test.
8. **Outputs** (`experiments/results/`): `run4_primary.csv` and `.md`, `run4_secondary.csv`, `run4_timesplit.csv`, `run4_x2.csv`, `run4_descriptive.csv`, `run4_items.csv`, `run4_run_meta.json`, and the log `run4_run.log`.
9. **Labels.** The words "confirmed" and "confirmatory" are used only for tests decided by this rule on this run, or by an earlier confirmatory run.

## 6. Secondary analyses (pre-specified; no multiplicity correction; 10,000 draws unless stated)

* Every family test with **near-duplicate-group clusters**, and under **each paraphrase alone**.
* **X1 components:** bare × centroid5 − prompt5 (X1a_cent, non-inferiority p); prompt5 − bare (the H4 / G4 replication); LR5 alone and centroid5 alone − prompt5; bare × LR100 − prompt100; LR100 alone and bare − prompt100. Class and near-duplicate clusters.
* **X3 components:** D_k − R_k and S_k − R_k for each k; every adjacent step of each arm type; the relabel curvature (R2 − R3) − (R1 − R2) and its difference from the deletion curvature; D3, R3 and S3 minus clean.
* The SuperICL, time-split and X2 estimates of Sections 4.4 to 4.6.
* **X1b_tempered:** tempered product (the frozen α, β, γ of Section 4.1) − the kNN-20 prompt at 100 per class, on the X1 items, pooled over MASSIVE, LEDGAR and MetaTool, with class and near-duplicate clusters, the 90% interval and the non-inferiority p at −1.5. It reuses the X1 responses and needs zero extra calls. Wording: an estimate, never "confirmed".

## 7. Descriptive and exploratory (labelled exploratory)

* Per arm: control and treatment accuracy, billed tokens, $ per 1,000 decisions.
* X3: the feasible share and the gold-shown counts per dataset; accuracy by arm; accuracy by arm split by whether r1 is a class already shown.
* X1: accuracy, macro-F1 and worst-class recall of bare, prompt and product at P = 5 and P = 100 (the R3-X1 request, on fresh items).
* Local models: accuracies and fitted C, temperature and τ.
* Anything else computed from this run.

## 8. Wording rules

| Outcome | What the paper may say |
|---|---|
| X1a non-inferior | "At 5 labels per class, one bare call multiplied by a tuned classifier on the same 5 examples was non-inferior to the retrieval prompt on fresh items of three datasets (Δ [CI]; class-clustered; confirmed)." If Δ's interval is above 0: "and estimated better". |
| X1a not shown | "At 5 labels per class, non-inferiority of the local product to the prompt was not shown (Δ [CI])." The R3 low-budget claim then stays "the prompt beats every local classifier; a product's standing is not established". |
| X1b non-inferior | "At 100 labels per class, the G5 product was non-inferior to the prompt on fresh MASSIVE, LEDGAR and MetaTool items (Δ [CI]; confirmed)", with every dataset named by a qualifier. |
| X1b not shown | "The G5 non-inferiority was not shown on these datasets (Δ [CI])." G5 stays limited to tweets and CFPB. |
| X3a confirmed | "Deleting gold examples cost less than relabelling them (Δ [CI], mean over k = 1 to 3; confirmed)", naming any k at which it did not hold. |
| X3b confirmed | "Moving the relabelled examples to one rival cost more than spreading them over distinct rivals (Δ [CI]; confirmed)." |
| X3c confirmed | "Even without wrong labels, deleting the last gold example cost more than deleting the second (Δ [CI]; confirmed): the acceleration is about losing the last correct example." |
| X3c not confirmed | "The acceleration was not shown without relabelling (Δ [CI])"; with X3a confirmed: "the jump at k = 3 needs the relabel: it is about evidence handed to rivals". |
| SI, TS, X2, X1b_tempered | Estimates with intervals, never "confirmed". |
| Any test | No sentence uses "confirmed" for an exploratory number. Failed tests are "not shown", never "no effect" or "equivalent". |

## 9. Exclusions, validity and deviations

* **Exclusions, fixed in advance:** the Gate rules, R1 and R2 (all label-free); the last 400 MetaTool reserve items; the label-defined filters (LEDGAR, CFPB); X3 only: items with fewer than 3 gold-labelled examples shown, which are counted and reported descriptively. Nothing else. No item is dropped after its outputs are seen.
* **Protocol failures, which invalidate the run** (it is then reported, not silently re-run): a manifest or a fresh list does not verify; a returned model ID differs from the requested one; fewer than 98% complete items on any arm after retries; spend above the session ceiling.
* **Deviations.** Any deviation is listed in a deviations table with its reason and its effect on each test (for example a builder that fails, a changed library, or fewer feasible X3 items than planned). A smaller n is not a failure: the test is run at the available n, and the power at that n is reported.
* **No re-runs for a better answer.** If an analysis bug is found after unsealing, the fix and both results are reported. The pre-registered code's output stays primary unless the bug makes it undefined.

## 10. Budget and the `--dry` result

Prices are $0.042 per million input tokens. Two estimates:

* **Formula.** The project's estimator (`budget.estimate_tokens`), which under-counts Jev's billing.
* **Calibrated.** The formula times the Gate's billed-over-estimated ratio per dataset: LEDGAR 1.37, MetaTool 1.36, CFPB and the time split 1.41, tweets 1.48; MASSIVE 1.84 (the largest ratio measured on any dataset, as in Run 3).

`--live` re-estimates on the unsealed items and refuses above `--max-usd 7.0`. The runner's session ceiling separately stops any send beyond the ledger + $7.5.

**Cost table** (`python -m jev_prompt_lab.stages.run4 --dry`, 2026-11-09; cache read-only, sealed labels; "shared" = requests already counted under an earlier arm, paid once; "cached" = already in the response cache; "new" = not in the cache).

| Experiment | Dataset | Arms | Items | Requests | Shared | Cached | New | Calibrated $ |
|---|---|---|---|---|---|---|---|---|
| X1 | MASSIVE | dense5, dense100 | 1,725 | 13,800 | 3,450 | 0 | 10,350 | 0.460 |
| X1 | LEDGAR | dense5, dense100 | 1,500 | 12,000 | 3,000 | 0 | 9,000 | 0.678 |
| X1 | MetaTool | dense5, dense100 | 2,381 | 19,048 | 4,762 | 0 | 14,286 | 0.450 |
| **X1** | | | | | | | **33,636** | **1.588** |
| X3 | MASSIVE | 8 manipulation arms + clean control | 400 | 12,800 | 5,652 | 0 | 7,138 | 0.328 |
| X3 | LEDGAR | the same | 400 | 12,800 | 5,734 | 0 | 7,030 | 0.543 |
| X3 | MetaTool | the same | 400 | 12,800 | 5,758 | 0 | 6,996 | 0.240 |
| **X3** | | | | | | | **21,164** | **1.111** |
| SI | MASSIVE | sicl5, sicl100 (bare shared with X1) | 600 | 4,800 | 2,528 | 0 | 2,272 | 0.094 |
| SI | LEDGAR | the same | 600 | 4,800 | 2,422 | 0 | 2,378 | 0.064 |
| **SI** | | | | | | | **4,650** | **0.159** |
| **TS** | CFPB time split | ts_dense (bare + prompt) | 2,000 | 8,000 | 0 | 0 | **8,000** | **0.434** |
| X2 | tweets | 5 new draws × P = 5, 100 (+ draw 0, cached) | 600 | 28,800 | 13,200 | 3,600 | 12,000 | 0.496 |
| X2 | CFPB | the same | 400 | 19,200 | 8,880 | 1,854 | 8,466 | 1.000 |
| **X2** | | | | | | | **20,466** | **1.496** |
| **Total, Jev 1.13** | | | | | | **5,454** | **87,916** | **4.788** |

* The X2 CFPB draw-0 rows show 546 "new" requests only because sealed pricing includes the 91 of the first 400 sealed Run 2 CFPB items that fall outside the 8 products; live, the first 400 in-scope items are used, every one of which Run 2 sent, so draw 0 costs nothing and X2 CFPB costs about $0.95.
* Ledger at the dry run: $34.507. Planned spend $4.79 (target ≤ $6.6), refusal above `--max-usd 7.0`, session ceiling ledger + $7.5 = about $42.0.

**Caveats on the estimate.**

* LEDGAR and the time split are priced on sealed items, which include out-of-scope items the label filter will drop. The live arms take the first n in-scope items instead, which cost about the same per item.
* X3 is priced as if every arm were a distinct request. Live, arms with k above the item's gold-shown count repeat an earlier request at no cost.
* The calibration ratios are the largest measured per dataset.

**Label-free design checks** (`--dry`): the SuperICL plug-in labels are valid option names with confidences in [0, 1] (mean confidence LR5 / LR100: MASSIVE 0.77 / 0.87, LEDGAR 0.55 / 0.64; label-free, from pool-trained models); every time-split pool complaint (2025-01-01 to 2025-12-31) predates every test candidate (2026-01-01 to 2026-06-12); X2 pool draw 0 is byte-identical to the Run 2 arms (tweets: 2,400 / 2,400 requests at P = 5 and at P = 100 are cache hits; CFPB: every in-scope item is a hit, the misses are the sealed out-of-scope items); no fresh-item request is in the cache. The `--plan` port reproduces the planning values of Appendix D exactly.

**Free mock run** (`--mock --items 60`: mock backend, pseudo labels, `cache_mock.sqlite`, output in a scratch directory). It ran the whole live and analysis path end to end on 60 items per dataset: all 59 arms (X1, SuperICL, the 8 X3 arms, the time split, 12 X2 pool-draw arms per dataset), the local models on every pool (tuned LR, centroid, vote, refitted per X2 draw and on the natural pool), the family with Holm and its qualifiers, the X3 components, the SuperICL contrasts and follow rates, the time-split metrics with their bootstraps, the X2 per-draw and pool × item summaries, and every output file. Every arm was complete (no validity problem). The numbers are meaningless by construction. The freeze script's hash recipe was also checked: a CRLF copy and a copy with a filled MANIFEST line both hash to the canonical value.

## 11. Commands

```
# before freezing (done 2026-11-09): label-free item lists, design checks, power, cost table
python -m jev_prompt_lab.stages.run4 --dry --write-items
# planning values from the unsealed Run 3 items (Appendix D)
python -m jev_prompt_lab.stages.run4 --plan
# free smoke test of the whole code path (mock backend, pseudo labels, cache_mock.sqlite)
python -m jev_prompt_lab.stages.run4 --mock --items 60 --out-dir <scratch>
# freeze (coordinator; internal freeze only, no public deposit), then launch
python scripts/freeze_manifest_run4.py
bash scripts/run_run4.sh
```

Use the project venv's `python`. Set `PYTHONIOENCODING=utf-8`. Do not set `HF_HUB_OFFLINE=1`, because CFPB is streamed from the Hub.

`run_run4.sh` does the following, in order:

1. Sets the session ceiling to the ledger now + 7.5.
2. Verifies the Run 4, Run 3, Gate 2 and first-Gate manifests.
3. Runs `--live --max-usd 7.0`, which re-checks the manifests and the fresh lists, prices the run on the unsealed items and sends.
4. Runs `--analyze`, a cache-only re-score.

## Appendix A. The SuperICL sentence

The treatment instruction is instruction + " " + sentence, with

`A classifier trained on labelled examples predicts: <label> (confidence <c>).`

where `<label>` is the argmax of the prior-corrected tuned LR (5 or 100 per class) and `<c>` its probability with two decimals. Example: "What does the user want the assistant to do? A classifier trained on labelled examples predicts: alarm_set (confidence 0.87)." The label is written exactly as the option name. The bare request is otherwise unchanged (same options, order and descriptions).

## Appendix B. The X3 manipulation rule

1. **Display.** The H2 / Gate T4 clean display: TF-IDF top 20 of the 100-per-class pool, at most 3 shown per label, in rank order.
2. **Gold set.** G = the shown ranks whose label is the gold class (g = |G| ≤ 3), in a seeded random order `random.Random("run4x3/<namespace>/<item id>")`.
3. **Rivals.** r1, r2, r3 = `random.Random("run4rival/<namespace>/<item id>").sample(sorted non-gold options, 3)`: three distinct classes other than the gold class, drawn uniformly. A rival may be a class that is already shown.
4. **Dose k.** The first min(k, g) ranks of the order are manipulated, the same ranks in every arm type:
   * `del k`: removed from the display; the other examples keep their labels and rank order. At k = 3 the gold option shows its plain description, as at H2's k = 3.
   * `dist k`: the j-th manipulated rank is relabelled to r_j.
   * `same k`: every manipulated rank is relabelled to r1.
5. **Control.** The clean display, one request shared by every X3 arm.
6. **Feasible items** have g = 3. On items with g < 3, arms with k > g repeat the k = g request (no cost); these items are reported descriptively.
7. **What is planted.** Within an item the arms differ only in what happens to the same gold examples: removed, moved to one class, or spread over distinct classes. Rank, the shown neighbours and the rival classes are held fixed.

## Appendix C. The X2 pool-redraw rule

* Draw 0 is the Run 2 pool (`nd.pool(P)`, the first P per class of the Gate pool); its requests are cached.
* For draws s = 1..5 and each class c, 100 rows are sampled without replacement from the class's population (Section 2.5) with `random.Random("run4pool/<namespace>/<s>/<c>")`, kept in sample order; the P = 5 pool of draw s is the first 5 of its 100, nested as in Run 2. A class with fewer than 100 population rows contributes all of them at P = 100 (its P = 100 pool then repeats across draws); the dry run reports each draw's overlap with the Run 2 pool.
* Every local model (tuned LR at 5 and 100, centroid at 5, vote at 100) is refitted on each draw. The bare call is the cached Run 2 bare call.

## Appendix D. Planning values and sources (accuracy points)

X1 values are the same contrasts on the Run 3 items of the same datasets (600 items each at P = 5; 600, 1,000 and 600 at P = 100), computed by `stages/run4.py --plan` from the cache: sd is the item-level SD of the paired difference, τ the between-class SD implied by the class-cluster SE (τ² = (SE²_class − sd²/n) × G_eff, floored at 0).

| Test | Dataset | Effect used | sd | τ | G_eff | Source |
|---|---|---|---|---|---|---|
| X1a: bare × LR5 − prompt5 | MASSIVE / LEDGAR / MetaTool | +0.92 / −0.75 / +0.08 (full difference, NI) | 25.7 / 15.7 / 26.2 | 3.6 / 0.0 / 3.4 | 28.9 / 18.5 / 14.3 | Run 3 dense5 arm and LR5 |
| X1a_cent: bare × centroid5 − prompt5 | the same | +1.00 / −0.83 / +1.08 | 26.3 / 16.8 / 27.0 | 4.0 / 0.0 / 10.2 | the same | Run 3 dense5 arm and centroid5 |
| X1b: G5 product − prompt100 | the same | +0.08 / +0.20 / +1.17 | 23.4 / 16.7 / 28.4 | 1.8 / 0.0 / 2.0 | the same | Run 3 dense100 arm (H5 / H5i items) |
| X3a: mean_k (D_k − R_k) | the same | +5.9 / +2.65 / +7.7 | 23.5 / 20.9 / 27.5 | 5.4 / 8.3 / 2.5 | the same | Assumption: deletion costs half the relabel loss at each k. Relabel losses (Run 3 H2, cumulative): MASSIVE 2.8 / 11.0 / 56.7, LEDGAR 1.95 / 7.1 / 22.9, MetaTool 5.1 / 23.4 / 64.4; halved, averaged over k, then shrunk 50%. sd and τ: H2's mean-over-k loss |
| X3b: mean_{k=2,3} (S_k − R_k) | the same | −3.9 / −1.6 / −7.4 | 30 | 5 | the same | H2's natural collisions (items whose relabels shared a rival, a randomised comparison): k = 2 −11.0 (MetaTool, n = 11), −6.6 (LEDGAR, n = 9); k = 3 −18.5 (MetaTool, n = 42), +0.3 (LEDGAR, n = 33), −7.8 (MASSIVE, n = 8); averaged per dataset, shrunk 50%. sd and τ assumed |
| X3c: (D2 − D3) − (D1 − D2) | the same | +18.7 / +5.3 / +11.3 | 60.2 / 45.9 / 72.4 | 22.4 / 10.9 / 7.8 | the same | The H2 relabel curvature (+37.5 / +10.6 / +22.7), shrunk 50% (the "last correct evidence" account predicts the same jump without the relabel). sd and τ: H2's curvature |

Feasible shares (exactly 3 gold shown, Run 3): MASSIVE 0.77, LEDGAR 0.94, MetaTool 0.89. LEDGAR in-scope share 0.525 (Run 3's label-free estimate). Run 3 accuracies (bare / prompt5 / prompt100): MASSIVE 79.0 / 82.3 / 85.3, LEDGAR 90.5 / 91.2 / 93.3, MetaTool 83.8 / 85.9 / 90.0.
