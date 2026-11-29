# Pre-registration: Run 3, a third confirmatory run on fresh items of four datasets

MANIFEST_SHA256: 0c774321f1620a6f09a62e4a98f304bcdc21cc173371e67f0db7f3b957cc391f (registry_post/freeze/manifest_run3_20261109T151630Z.json)

Date: 2026-11-09. Model: TypeSafe Jev 1.13 (`jev-1.13.0`; the backend checks the returned model ID on every response). Optional secondary block: Jev 1.14 (`jev-1.14.0`). Code: `src/jev_prompt_lab/stages/run3.py` (arms, analysis) and `src/jev_prompt_lab/datasets/run3.py` (items). Run script: `scripts/run_run3.sh`. All paths in this document are relative to the project repository.

**Freeze.** `scripts/freeze_manifest_run3.py` writes `registry_post/freeze/manifest_run3_<UTC>.json`. It hashes (SHA-256):

* this file, with its `MANIFEST_SHA256` line replaced by `MANIFEST_SHA256: <filled at freeze>` (the freeze step then writes the manifest's aggregate hash and file name into that line, so a deposited copy names its manifest and still verifies);
* the Run 3 code (`stages/run3.py`, `datasets/run3.py`, `scripts/freeze_manifest_run3.py`, `scripts/run_run3.sh`);
* the label-free fresh-item list `registry_post/run3/run3_items.json` (with the MetaTool reserve);
* the blind definitions `registry_post/run3/run3_definitions.json` and the paraphrase file `registry_post/run3/run3_stimuli.json`;
* the phrasing stimuli `registry_post/datasets/phrasing_levers_r10.json`;
* the builders Run 3 imports that the earlier manifests do not cover (`stages/r9_batch3.py`, `stages/abstain.py`, `stages/components.py`) and `experiments/analysis_r9_baselines.py` (the tuned LR);
* everything the Gate 2 manifest freezes, which contains everything the first Gate's manifest freezes.

`stages/run3.py --live` and `--analyze` refuse to run unless all three manifests verify (Run 3, Gate 2, the first Gate). `--live` also refuses if the fresh-item list recomputed from the response cache differs from the frozen list, which would mean a fresh item was sent after the freeze.

* **Fast path.** The log only grows. When a dataset's sealed candidates are unchanged (same digest) and its logged ids are exactly as at the freeze (same digest of the logged Gate-type ids, no new dev-side id), the inputs of R1 and R2 are unchanged and the fresh list stands by construction. The slow twin search is then not repeated.
* **Otherwise** R1 and R2 are recomputed in full and compared with the frozen list.

**Deposit.** This file is written to be deposited publicly (secret gist or OSF) after the freeze and before the run. It contains no keys, no account names and no local paths. To check a deposited copy: put the placeholder line back, hash the file, compare with the manifest entry for `reports/preregistration_run3.md`, and recompute the manifest's aggregate hash from its file list.

**Status.** This run is confirmatory for the 3 tests of the family in Section 4 and for nothing else. H4 and H5 are pre-specified secondary estimates without a decision (Section 4 explains why). The run is done once. Every outcome is reported, including those that go against the paper.

## 0. What was looked at before freezing

**Fresh items.**

* No model output exists for any fresh item: no request containing one has been sent (rule R1, Section 2). The dry run also found no Run 3 request in the response cache (every cache-key lookup missed), a second check of R1.
* No label of a fresh item was read. `--dry` builds every item sealed (gold = `<sealed>`, no label column read), and the fresh list is computed from sealed items only.

**Label-free facts computed by `--dry` and used here:** counts, near-duplicate groups, twin removals, token estimates, cache-key hits, and the share of Gate LEDGAR items inside the 25 dev classes. That share is estimated without reading a label: the first Gate's exploratory LEDGAR arm sent exactly the first 1,000 in-scope items of the fixed order, so 1,000 divided by one plus the position of the last sent item estimates the in-scope share.

**Aggregate label information used for planning (all from data already unsealed, or from the dev side):**

* item-level SDs and class-cluster design effects of Run 1 and Run 2 contrasts (`experiments/results/gate_items.csv`, the Run 2 extract, batch 4 items);
* class prevalences of the Run 1 Gate items (LEDGAR, MetaTool, CFPB) and of the MASSIVE train split, to compute the effective number of classes;
* the label NAMES of MASSIVE, LEDGAR and CFPB, from which the definitions were written.

Nothing in this design was computed from a fresh item's label.

**Written before any Run 3 request:** the 93 definitions (Appendix A.3), the four new instruction paraphrases (Appendix A.2), the dose rule (Appendix B) and every threshold below.

## 1. Claims under test

The paper's thesis is "information, not instructions". Run 3 tests its three results on fresh items from four datasets, two of which (MASSIVE and MetaTool) are request / tool-selection sets, the agentic use case.

| H | Narrative result | Claim tested here | Why Run 3 is needed |
|---|---|---|---|
| H1 | R1: phrasing adds nothing | Persona and politeness prefixes each leave accuracy within ±2 points, with stimuli and instruction paraphrases as random factors | T6 used one stimulus per lever, two fixed paraphrases and two datasets; it holds only with item clusters |
| H2 | R2: wrong information subtracts in proportion | Accuracy falls linearly with the number of gold-labelled shown examples relabelled (a planted dose-response) | The dose-response is exploratory (round 11); T4 confirmed harm only, and G3 (rank) was not confirmed |
| H3 | R2: definitions replace uninformative names | Cryptic ids plus definitions are much better than ids alone and non-inferior to readable names plus the same definitions, on datasets whose texts were NOT generated from definitions | T7 rests on MetaTool, whose queries were generated from the tool descriptions |
| H4 (secondary) | R3: low label budget | At 5 labels per class the kNN-20 prompt beats bare Jev and the strongest local classifier (nearest centroid) | G4 rests on two datasets |
| H5 (secondary) | R3: high label budget | At 100 per class, bare × vote × tuned LR is non-inferior (−1.5) to the kNN-20 prompt on topical sets, and trails it on intent / tool sets | G5 rests on two datasets and failed under class clusters (p .052) |

## 2. Datasets and fresh items

### 2.1 The fresh-item rule

A Run 3 item is a candidate that passes the Gate rules (`datasets/gate.finish`) and then two label-free rules, Run 2's method:

* **Gate rules.** A candidate whose normalised text equals, or whose TF-IDF cosine (word 1-2-grams, sublinear tf) is at least 0.9 to, a pool text or a dev-item text of the dev namespace is removed. The remaining candidates are put in one seeded, label-free order (`sha1(gate/<key>/2026-11-08/<row>)`). The label-defined filter (LEDGAR: one of the 25 dev classes; CFPB: one of the dev top-8 products) is applied only after unsealing.
* **R1, never sent.** The item id appears in no tag of the observation log of the project's response cache (table `obs`, opened read-only). The log holds one row per (stage, request, item) ever logged. Tags written by Run 3 itself (technique ids starting `R3_`) are ignored, so the rule gives the same answer before and after this run. MetaTool's readable (`metatool-test-i`) and cryptic (`metatool_c-test-i`) ids of the same row count as one.
* **R2, no sent twin.** The normalised text does not equal, and its TF-IDF cosine is below 0.9 to (`gate.pool_twins`), every text in SENT(d):
  * the texts of every Gate item of dataset d whose id is in the log (Run 2's rule);
  * when any dev-side id of d is in the log, every dev-side text of d. This is a superset of every dev item and pool example ever sent, at any size or seed, so it needs no reconstruction of which dev rows were sent. LEDGAR: all train texts. MetaTool: every dev-universe query. CFPB: every narrative of stream rows 0 to 239,999. MASSIVE: no MASSIVE id was ever logged, so SENT is empty and only the Gate rule applies.

R1 and R2 run on sealed candidates. The fresh list is frozen in `registry_post/run3/run3_items.json` (ids in order, the SHA-256 of the ordered (id, normalised text) list, the removal statistics). Near-duplicate groups (the secondary cluster unit) are recomputed on the fresh items alone after unsealing.

**MetaTool reserve.** The last 1,000 fresh MetaTool items in the fixed order are listed separately in the frozen file and are never used by Run 3. They stay available for a future check. Run 3 uses at most the first 600 MetaTool items, so 1,782 further fresh MetaTool items also remain unused.

### 2.2 Fresh-item scan (every candidate dataset)

The scan covers every dataset with a held-out split or reserve in the project. "Never sent" is R1. "Fresh" is R1 + R2 + the Gate rules, computed only for the datasets considered for selection.

| Dataset | Held-out source | Candidates after the Gate rules | Never sent (R1) | **Fresh** (R1 + R2) | Classes | Text kind | Run 3 |
|---|---|---|---|---|---|---|---|
| MASSIVE en | `test` (2,974 rows) | 2,931 (43 pool / dev-item twins) | 2,931 | **2,931** | 60 | intent: voice-assistant requests | selected; first 1,200 used |
| LEDGAR | Gate test items (10,000 rows) | 9,657 | 8,657 (Run 1's E1 sent 1,000) | **6,951** sealed (1,706 twins of train or sent texts removed). About 52.5% fall in the 25 dev classes, so about 3,650 are analysable | 25 | topical: contract clauses | selected; first 1,200 in-scope used |
| MetaTool | Gate holdout (4,384 rows) | 4,384 | 3,384 (T7 sent 1,000) | **2,382** usable + **1,000 reserved** (2 twins removed) | 20 | tool selection | selected; first 600 used; 1,782 + the reserve stay unused |
| CFPB, new block | stream rows 240,000 to 399,999 with a narrative (never read) | 1,091 (73 pool / dev twins) | 1,091 | **1,061** sealed (30 twins of rows 0 to 239,999); about 976 in scope | 8 | topical: complaints | selected; all used |
| CFPB, Gate window | rows 80,000 to 239,999 | 3,233 | 227 (Run 1 sent 1,600, Run 2 sent 1,406) | 0 in scope (61 twins, 166 outside the 8 products) | 8 | topical | exhausted |
| Tweets | Gate validation (3,922) | 3,922 | 52 | 0 (all 52 are twins of sent items) | 20 | topical | exhausted |
| ToxicChat | Gate test (4,932) | 4,932 | 88 | 0 (all 88 are twins of sent items) | 2 | moderation | exhausted |
| Banking77 | test (2,975) | 2,975 | 0 | 0 | 77 | intent | exhausted |
| CLINC150 | test, in scope (4,443) | 4,443 | 0 (1,000 out-of-scope rows remain) | 0 | 150 | intent | exhausted |
| When2Call | `test` mcq 3,652 + llm_judge 300 | not computed | all | not computed | 3 | tool / agentic decision | not selected: 3 classes |
| BFCL relevance | reserve, 1,610 | n.c. | all | n.c. | 2 | tool | not selected: 2 classes |
| NLBSE issues | `issues_test.csv`, 1,500 | n.c. | all | n.c. | 3 | issue type | not selected: 3 classes |
| UNFAIR-ToS | `test`, 1,607 | n.c. | all | n.c. | 9 (90% "fair") | clause type | not selected: one class dominates |
| FOMC | `test.csv`, 496 | n.c. | all | n.c. | 3 | stance | not selected: 3 classes, few items |
| Financial PhraseBank | reserve, 2,416 | n.c. | all | n.c. | 3 | sentiment | not selected: 3 classes |
| NVD severity | CVEs from 2024 (48,669 texts) + CTI-VSP (1,000) | n.c. | all | n.c. | 4 (ordinal) | severity | not selected: 4 ordinal classes |
| OpenAI moderation (violence) | reserve, 576 | n.c. | all | n.c. | 2 | moderation | not selected |
| Jigsaw severity | Kaggle test, labelled rows | n.c. | all | n.c. | 3 | moderation | not selected |
| EMSCAD | reserve, 13,068 | n.c. | all | n.c. | 2 | fraud | not selected |
| PubMedQA | reserve, 399 | n.c. | all | n.c. | 3 | QA verdict | not selected: small |
| R-Judge | reserve, 174 | n.c. | all | n.c. | 2 | agent safety | not selected: small |

"Never sent" for the last twelve rows means that no id of their held-out split appears in the log: none of them has ever been built as test items.

The CFPB block 240,000 to 399,999 carries far fewer narratives (1,164 of 160,000 rows) than the Gate window (3,595). CFPB therefore enters every arm with all of its about 976 in-scope items where an arm asks for more.

**Selection.** Run 3 uses four datasets: the three with 20 or more classes (MASSIVE 60, LEDGAR 25, MetaTool 20), because the primary cluster unit is the class, and CFPB, the only other topical dataset with enough fresh items. The set mixes two topical and two request / tool-style datasets. The other candidates have 2 to 9 classes, which makes a class-cluster bootstrap too coarse to be valid (with 3 classes there are 10 distinct resamples), or few items.

### 2.3 Topical versus intent / tool (the H5 scope rule)

The rule was fixed before any call, from how each dataset was made:

* **Topical:** the text is a document written for a human reader (a complaint, a contract clause, a news post) and the label names what it is about (its subject or document category).
* **Intent / tool:** the text is a request addressed to an assistant, and the label names the action or tool that should serve it.

By this rule LEDGAR and CFPB are topical; MASSIVE (voice-assistant requests) and MetaTool (tool-selection queries) are intent / tool. The pre-classification is in `datasets/run3.KIND`.

### 2.4 The four datasets

| Key | Fresh source | Dev namespace (pool, options, paraphrases), unchanged | Options | Kind | Label filter |
|---|---|---|---|---|---|
| massive | MASSIVE en `test` (`mteb/amazon_massive_intent`, pinned revision) | `prod_ext.massive('en')`: 60 intents, pool from train only | 60 | intent | none |
| ledgar | Gate LEDGAR test items (`coastalcph/lex_glue` `ledgar` test) | `prod.ledgar`: top-25 clause types | 25 | topical | one of the 25 dev classes |
| metatool | Gate MetaTool holdout (`registry/datasets/gate_holdout.json`), readable names | `prod_ext.metatool`: 20 tools | 20 | tool | none |
| cfpb3 | CFPB stream rows 240,000 to 399,999 with a narrative: a block that no dev, Gate or Gate 2 code ever read | `prod.cfpb`: top-8 products of rows 0 to 79,999 | 8 | topical | one of the dev top-8 products |

CFPB is not a time split and is not free of contamination from before the model's cutoff, as for the Gate. The CFPB item ids stay `cfpb-test-<stream row>`; rows of 240,000 and above cannot collide with the Gate's rows.

## 3. Frozen pipeline

Every request is built by an existing dev or Gate builder on the dev namespace (the same pool, option order, TF-IDF vectorizer fitted on pool plus dev texts, dense retriever `BAAI/bge-small-en-v1.5`). Options are permuted by `seed_of(item.id)` as in dev. Requests under paraphrases 0 and 1 are byte-identical in construction to the dev and Gate requests. The Run 3 additions are the third paraphrase (H1) and the dose relabelling (H2).

| Arm | Datasets | Control → treatment | Builder | n (items) | Paraphrases | Used by |
|---|---|---|---|---|---|---|
| phr × 10 | all 4 | bare → stimulus prefix + " " + instruction, for the 5 persona and 5 politeness stimuli | `r10_batch4.prefix_make` logic, under the item's assigned paraphrase | 600 | 1 per item (position mod 3) | H1 |
| dose k = 1, 2, 3 | all 4 | clean TF-IDF kNN-20 → k gold-labelled shown examples relabelled | the Gate T4 display (`r8_mechanism.shown_indices`, P = 100, m = 20, ≤ 3 per label) and `wrong_label('uniform')`; Appendix B | 300 | 0, 1 | H2 |
| defs_ni | MASSIVE, LEDGAR, CFPB | names + definitions → cryptic ids + the same definitions | `r9_batch3.rename_variant` (ids = `r8_mechanism.class_ids`, `option_NN`) | 1,200 (CFPB: all, about 976) | 0, 1 | H3b |
| defs_ids | MASSIVE, LEDGAR, CFPB | cryptic ids → cryptic ids + definitions | the same | 200 (the first 200 of defs_ni) | 0, 1 | H3a |
| dense5 | all 4 | bare → dense kNN-20 from the first 5 per class | `r8_retrieval.examples_arm(retrieved_examples(nd, item, 5, 20))` (dev `gk20_dense_P5`, Gate 2 `dense5`) | 600 | 0, 1 | H4 |
| dense100 | LEDGAR, CFPB (topical); MASSIVE, MetaTool | bare → dense kNN-20 from 100 per class | the Gate `gk_dense` arm | 1,000 topical (CFPB: all, about 976); 600 intent / tool | 0, 1 | H5 |

* **Items.** Every arm uses the first n analysed fresh items of its dataset's fixed order (after the label filter for LEDGAR and CFPB), so arms are nested. Shared requests (the bare request under paraphrases 0 and 1, the clean display of H2, ids + definitions in H3) are sent once.
* **Local models (CPU, no API).** All are label-free at prediction time and fitted on pool labels only.
  * Tuned dense LR: `analysis_r9_baselines.lr_fit_predict` (C by stratified CV log loss on the pool, temperature on out-of-fold logits), 4 BLAS threads, on the first P per class (P = 5 for H4, 100 for H5), prior-corrected.
  * Dense nearest centroid (H4): round 12's rule. Cosine to the class means of the 5-per-class pool, softmax(cos/τ) with τ fitted by leave-one-out log loss on the pool, prior-corrected. The port in `stages/run3.centroid` reproduces round 12's probabilities exactly (maximum absolute difference 0.0 on the Run 2 tweets and CFPB items).
  * Frozen Gate vote (H5): dense top 10, similarity-weighted, prior-corrected (`stages/gate.vote_probs`; the port reproduces round 12's to 6e-16).
  * Prior correction: p'(c) ∝ p(c) × prior(c) / pool_share(c), with the shares among the non-dev train rows (the Gate's rule: `prod.REST_PRIORS` for LEDGAR and CFPB, `prod.PRIORS` for MASSIVE and MetaTool).
* **Model and engine.** `jev-1.13.0`, the response cache keyed by the exact wire body, the runner's budget guard on every send with `JPL_SPEND_CEILING_USD` = the ledger total at launch + $4.5, a per-arm cap of $0.9 (formula estimate), and a refusal above `--max-usd 4.0` (calibrated estimate).

## 4. Hypotheses

**Common definitions.**

* **Item value.** The accuracy of an item is the mean over its paraphrases of [argmax = gold], read in the response's own option order (`stages/gate._hit`). Cryptic-id responses are mapped back to the true class. Every statistic is the mean over items of a paired difference, in accuracy points.
* **Primary cluster unit: the gold class, resampled within each dataset** (dataset-stratified class clustering). Run 2 passed with near-duplicate groups but would not have passed under class clusters. The class is the unit a reader generalises over ("a new label set"), so it is primary here. Near-duplicate groups are the secondary unit.
* **Pooling.** Every test is pooled. The estimand is the dataset-equal average of the per-dataset paired differences. Each dataset is bootstrapped within itself, and a pooled draw is the mean of the datasets' draws (the Gate 2 G2 / G5 construction).
* **Bootstrap.** 20,000 draws, seed 20261110 plus a fixed offset per test, component and scheme.
* **Family.** {H1, H2, H3}, Holm at family-wise α = 0.05. Nothing outside the family enters the correction. The families of the first Gate and of Gate 2 are closed and are not re-corrected.

### 4.1 The confirmatory family

**H1. Phrasing adds nothing (equivalence, TOST ±2 points, IUT over the two levers).**

* Estimand, per lever L (persona, politeness): Δ_L = the dataset-equal average, over the 4 datasets, of the mean over items and over the 5 stimuli of L of [hit(stimulus + instruction) − hit(instruction)], under the item's assigned paraphrase.
* Stimuli: the 5 persona and 5 politeness prefixes of round 10, verbatim (Appendix A.1). Paraphrases: the two dev paraphrases plus one new paraphrase per dataset (Appendix A.2). Each item gets one paraphrase, by its position in the fixed order (position mod 3), so each paraphrase has 200 items per dataset, and all 10 stimuli plus the bare control under that paraphrase.
* Inference over stimuli, paraphrases and classes: the **pigeonhole bootstrap** (Owen 2007; Appendix C). Each draw resamples the 5 stimuli of the lever (one draw shared by the 4 datasets, since stimuli are crossed with datasets), the 3 paraphrases within each dataset, and the classes within each dataset. An observation's weight is the product of the three multiplicities. This bootstrap is known to be conservative for crossed designs, which favours "not shown" over a false "equivalent".
* p per lever: max((1 + #{d* ≤ −0.02}) / (B + 1), (1 + #{d* ≥ +0.02}) / (B + 1)). H1's p = the larger of the two lever p-values.

**H2. Wrong information subtracts in proportion (harm, linear trend).**

* Design (Appendix B): at the fixed Gate T4 display (TF-IDF kNN-20 from 100 per class, at most 3 shown per label), relabel k ∈ {0, 1, 2, 3} of the gold-labelled shown examples, chosen at random ranks, each to a seeded wrong class. k = 0 is the clean display. Doses are nested and use the same wrong labels.
* Analysis set: items with exactly 3 gold-labelled examples shown, where all four doses are distinct requests. Feasibility depends on the gold label but not on any outcome. It is known only after unsealing (planning: 70%).
* Estimand: the slope β of accuracy on k, per relabelled gold example. Per item, β_i = Σ_k w_k acc_k with w = (−1.5, −0.5, 0.5, 1.5)/5 (the OLS slope over k = 0..3). Pooled dataset-equal.
* Test: harm, p = (1 + #{d* ≥ 0}) / (B + 1).
* Monotonicity, a pre-specified wording qualifier (not a second test): the claim "monotone" needs each adjacent pooled step (0→1, 1→2, 2→3) to have a point estimate below 0. Otherwise the decision reads "trend confirmed, not monotone at step …".

**H3. Definitions replace uninformative names (IUT of two components, pooled over MASSIVE, LEDGAR and CFPB).**

* (a) ids + definitions − ids alone, superiority beyond +10 points: p_a = (1 + #{d* ≤ 0.10}) / (B + 1). n = 200 per dataset.
* (b) ids + definitions − names + definitions, non-inferiority at −2 points (the Gate T7b margin): p_b = (1 + #{d* ≤ −0.02}) / (B + 1). n = 1,200 per dataset.
* H3's p = max(p_a, p_b): confirmed only if both parts pass.
* Datasets: only those whose texts were not generated from label definitions. MetaTool is excluded, because its queries were generated from the tool descriptions (the T7 caveat). The definitions were written blind from the label names before any call (Appendix A.3). No definition contains another option's name; `--dry` checks this and refuses otherwise.

### 4.2 Power under dataset-stratified class clustering

Normal approximation at the Bonferroni level α/3 one-sided (z = 2.128), which bounds Holm's power from below, and at Holm's last step (z = 1.645). Per-dataset SE = sqrt(sd²/n + τ²/G_eff), where τ is the between-class SD of the class-level effect and G_eff = 1/Σ(class share)² (CFPB 5.0, MetaTool 14.7, LEDGAR 17.4, MASSIVE 33.0). Planning values and their sources are in Appendix D. The same numbers are printed by `stages/run3.py --dry` (`power_table`).

* **Planning rule.** As in the Gate: superiority and harm effects are the old effect shrunk by 50%. Equivalence and non-inferiority use the full old difference.
* **Columns.** "Distance" is the planned distance to the decision bound in points: for TOST, 2 − |Δ|; for non-inferiority, margin + Δ; for superiority beyond a margin, Δ − margin; for harm, |β|.

| Test | Contrast | Planned distance to the bound | Pooled SE | Power at α/3 (Holm last) | 80% power at a distance of | n per dataset |
|---|---|---|---|---|---|---|
| H1 persona | TOST ±2 (Δ = −0.26) | 1.74 | 0.44 | 0.97 (0.99) | 1.31 | 600 |
| H1 politeness | TOST ±2 (Δ = −0.55) | 1.45 | 0.44 | 0.88 (0.95) | 1.31 | 600 |
| **H1 (IUT)** | both levers | | | **≥ 0.85 (≥ 0.94)** | | |
| **H2** | harm: slope per relabelled gold example | 8.18 | 1.30 | **1.00 (1.00)** | 3.86 | 300 (about 210 feasible) |
| H3a | ids + defs − ids > +10 | 20.0 | 4.49 | 0.99 (1.00) | 13.3 | 200 |
| H3b | ids + defs − names + defs > −2 (Δ = −0.92) | 1.08 | 0.35 | 0.83 (0.93) | 1.04 | 1,200 / 1,200 / 976 |
| **H3 (IUT)** | both parts | | | **≥ 0.82 (≥ 0.93)** | | |
| H4 vs bare (secondary) | prompt(5/class) − bare | 1.49 | 0.81 | 0.39 (0.58) | 2.39 | 600 |
| H4 vs centroid (secondary) | prompt(5/class) − centroid | 6.07 | 3.58 | 0.33 (0.52) | 10.6 | 600 |
| H5 topical (secondary) | ensemble − prompt(100/class) > −1.5 (Δ = +0.35) | 1.85 | 1.26 | 0.26 (0.43) | 3.74 | 1,000 / 976 |

The IUT powers are lower bounds, P(A and B) ≥ P(A) + P(B) − 1.

**Why H4 and H5 are not in the family.** Under class clustering their power stays below 0.8 at any n. The reason is the class-level heterogeneity τ, which does not shrink with more items. At 5 per class the local classifiers fail completely on some classes and not on others: τ ≈ 22 to 26 points on the Run 2 items, and the prompt − centroid gap of +16.4 on CFPB has a class-cluster SE of 11.2 with only 8 classes. The ensemble − prompt difference at 100 per class also varies by class: the CFPB class-cluster SE was 2.05. Adding items does not help, and only two datasets are topical. Following the brief ("if power can't reach 0.8, drop or merge tests and say so"), both are pre-specified secondary estimates with intervals and no decision. The narrative's R3 claims therefore rest on Run 2 (G4, G5, near-duplicate clusters) plus Run 3's secondary estimates. The paper must say that R3 is not confirmed under class clustering.

### 4.3 Pre-specified secondary estimates (no decision, outside the family)

* **H4, low label budget.** Pooled over the 4 datasets, 600 items each: (i) dense kNN-20 from 5 per class − bare Jev; (ii) the same prompt − the dense nearest centroid on the same 5 per class (the strongest zero-token local classifier of round 12, pre-specified); also reported: (iii) − the tuned LR on the same 5 per class. The IUT p of (i) and (ii) is reported without a decision.
* **H5, high label budget, topical.** Pooled over LEDGAR and CFPB, 1,000 items each: per paraphrase, [argmax((bare + 0.001) ⊙ (vote + 0.001) ⊙ (LR100 + 0.001)) = gold] − [kNN-20 hit], averaged. Non-inferiority at −1.5 points.
* **H5i, directional, intent / tool.** The same contrast pooled over MASSIVE and MetaTool (600 items each), with the pre-registered expectation (round 12) that the ensemble trails the prompt: one-sided p for ensemble − prompt < 0.

## 5. Analysis (pre-registered rule)

1. **Units and completeness.** Only items with complete responses (all paraphrases of the arm, both sides) enter. The run is valid only if every arm has complete responses for at least 98% of its items. Failed requests may be re-sent (cached ones cost nothing). Missing items are not imputed. H1 uses items complete in all five stimulus arms of the lever; H2 uses items complete in the three dose arms.
2. **Bootstrap.** Cluster bootstrap of the mean paired difference (`stages/gate.boot_means`), clusters = gold classes within each dataset, 20,000 draws. H1 uses the pigeonhole bootstrap (Appendix C).
3. **p-values.** One-sided, as defined in Section 4 (`stages/run3.p_value3`). The bootstrap floor is 1/20,001.
4. **Pooling.** The dataset-equal average of the datasets' estimates; pooled draws = the mean of the datasets' independent draws (H1: stimulus draws shared across datasets).
5. **Multiplicity.** Holm step-down (`stages/gate.holm`) over {H1, H2, H3} at α = 0.05.
6. **Decisions** (Holm-adjusted):
   * H1: **equivalent** if rejected. If not: **not equivalent** when either lever's 90% interval lies wholly outside ±2, else **inconclusive**. Inconclusive is never reported as "no effect".
   * H2, H3: **confirmed** if rejected, else **not confirmed**.
7. **Qualifiers** (wording conditions, not tests; they never change a Holm decision):
   * **"not consistent across datasets"**: a dataset's own point estimate lies on the wrong side. For H1, outside ±2 for either lever. For H2, slope ≥ 0. For H3, (a) ≤ +10 or (b) ≤ −2.
   * **"not consistent across paraphrases"** (H2, H3): the pooled estimate under paraphrase 0 alone or paraphrase 1 alone lies on the wrong side. For H1 the paraphrase is a random factor of the estimand, so the per-paraphrase means are reported but carry no qualifier.
   * **"not monotone at step …"** (H2), as defined in Section 4.
8. **Intervals.** Each test is reported with its point estimate, its 90% class-cluster interval, the Bonferroni-level interval (α = 0.05/3 per side), the raw p, the Holm-adjusted p and the decision. Components and per-dataset estimates are reported for every test.
9. **Outputs.**
   * `experiments/results/run3_primary.csv` and `.md`, `run3_secondary.csv`, `run3_descriptive.csv`;
   * `run3_items.csv` (every item value per test and component, with gold and near-duplicate group);
   * `run3_run_meta_main.json`, and the log `run3_run.log`;
   * optional block: `run3_v14.csv` and `run3_run_meta_v14.json`.
10. **Labels.** The words "confirmed" and "confirmatory" are used only for tests decided by this rule on this run, or by the first Gate or Gate 2.

## 6. Secondary analyses (pre-specified; no multiplicity correction; 10,000 draws unless stated)

* The secondary estimates of Section 4.3 (20,000 draws), with estimate, 90% interval and raw p.
* Every family test and secondary estimate with **near-duplicate-group clusters** instead of classes. With 2,000+ clusters this is the Run 1 / Run 2 convention, reported for comparability.
* H2, H3, H4 and H5 under **each paraphrase alone**.
* **Per dataset**, for every test: estimate and 90% interval (class clusters).
* **H1 components:** per lever, per dataset, per stimulus and per paraphrase means.
* **H2 steps:** each adjacent step (0→1, 1→2, 2→3) and k = 3 − k = 0, pooled and per dataset, with one-sided harm p.

## 7. Descriptive and exploratory (labelled exploratory)

* Per arm: control and treatment accuracy, billed tokens, $ per 1,000 decisions.
* H2: the feasible share and the distribution of gold-shown counts, per dataset; accuracy by dose on feasible items; and accuracy by dose on all items, split by the number of gold examples shown (on items with g < 3, doses above g repeat dose g).
* H3: names + definitions − bare names, on the items that also have the bare request (the first 600). This is free.
* Local models: accuracy of the centroid, LR5, LR100 and the vote; τ of the centroid and the LR fits (C, temperature).
* Anything else computed from this run.

## 8. Wording rules

| Outcome | What the paper may say |
|---|---|
| H1 equivalent | "On fresh items of four datasets, with five independently written stimuli per lever and three instruction paraphrases as random factors, persona and politeness prefixes each changed accuracy by less than 2 points (persona X [CI], politeness Y [CI]; class-clustered; confirmed)." Datasets named by any qualifier are named. |
| H1 inconclusive / not equivalent | "Phrasing was not shown equivalent within ±2 points under stimulus, paraphrase and class resampling (X [CI])." The R1 claim is then limited to the Gate T6 statement with its caveats. |
| H2 confirmed (monotone) | "Each gold-labelled example relabelled cost β points [CI] (k = 0 to 3, a planted dose-response, four datasets, confirmed); the loss grew at every step." |
| H2 confirmed, not monotone | The same sentence without "at every step", naming the non-negative step. |
| H2 not confirmed | "The dose-response of wrong labels was not confirmed (β [CI])." R2d stays exploratory. |
| H3 confirmed | "On three datasets whose texts were not generated from definitions, definitions written blind from the label names restored cryptic ids (+X points over ids alone) to within 2 points of readable names with the same definitions (Y [CI]; confirmed)." |
| H3 (b) fails | "Definitions recovered most of the accuracy lost to cryptic ids (+X), but non-inferiority to names was not shown (Y [CI])." T7b remains the only confirmation, with its MetaTool caveat. |
| H4, H5, H5i (secondary) | Estimates with intervals, never "confirmed". "Under class clustering the label-budget results are not confirmed on these four datasets; the estimates are …". |
| Any test | No sentence uses "confirmed" for an exploratory number. Failed tests are "not shown", never "no effect" or "equivalent". |

## 9. Exclusions, validity and deviations

* **Exclusions, fixed in advance:**
  * the Gate rules, R1 and R2 (Section 2), all label-free;
  * the MetaTool reserve;
  * the label-defined filters (LEDGAR, CFPB);
  * H2 only: items with fewer than 3 gold-labelled examples shown, which are counted and reported descriptively.

  Nothing else. No item is dropped after its outputs are seen.
* **Protocol failures, which invalidate the run** (it is then reported, not silently re-run):
  * a manifest or the fresh list does not verify;
  * a returned model ID differs from the requested one;
  * fewer than 98% complete items on any arm after retries;
  * spend above the session ceiling.
* **Deviations.** Any deviation is listed in a deviations table with its reason and its effect on each test (for example a builder that fails, a changed library, or fewer feasible H2 items than planned). A smaller n is not a failure: the test is run at the available n, and the power at that n is reported.
* **No re-runs for a better answer.** If an analysis bug is found after unsealing, the fix and both results are reported. The pre-registered code's output stays primary unless the bug makes it undefined.

## 10. Budget and the `--dry` result

Prices are $0.042 per million input tokens, for both 1.13 and 1.14. Two estimates:

* **Formula.** The project's estimator (`budget.estimate_tokens`), which under-counts Jev's billing.
* **Calibrated.** The formula times the Gate's billed-over-estimated ratio per dataset: LEDGAR 1.37, MetaTool 1.36, CFPB 1.41. MASSIVE has no cached request, so it gets the largest ratio measured on any dataset (CLINC150, 1.84).
* **1.14.** It bills exactly as 1.13: on 39,600 paired cached observations the ratio of billed tokens was 1.000 (range 0.864 to 1.157), so 1.14 uses the same calibration.

`--live` re-estimates on the unsealed items and refuses above `--max-usd`. The runner's session ceiling separately stops any send beyond the ledger + $4.5 (main block) or the ledger + $1.6 (optional block).

**Cost table** (`python -m jev_prompt_lab.stages.run3 --dry`, 2026-11-09; cache read-only, sealed labels; "shared" = requests already counted under an earlier arm, paid once; "new" = not in the cache. No Run 3 request was cached.)

| Block | Dataset | Arm(s) | Items | Requests | Shared | New | Formula tokens | Calib. | Est. $ |
|---|---|---|---|---|---|---|---|---|---|
| main | MASSIVE | phrasing (10 stimuli) | 600 | 12,000 | 5,400 | 6,600 | 3,526,149 | 1.84 | 0.273 |
| main | MASSIVE | dose k = 1..3 | 300 | 3,600 | 1,200 | 2,400 | 1,432,753 | 1.84 | 0.111 |
| main | MASSIVE | defs_ni | 1,200 | 4,800 | 0 | 4,800 | 4,664,640 | 1.84 | 0.360 |
| main | MASSIVE | defs_ids | 200 | 800 | 400 | 400 | 193,184 | 1.84 | 0.015 |
| main | MASSIVE | dense5 | 600 | 2,400 | 400 | 2,000 | 1,177,766 | 1.84 | 0.091 |
| main | MASSIVE | dense100 | 600 | 2,400 | 1,200 | 1,200 | 682,961 | 1.84 | 0.053 |
| main | LEDGAR | phrasing | 600 | 12,000 | 5,400 | 6,600 | 3,100,313 | 1.37 | 0.178 |
| main | LEDGAR | dose | 300 | 3,600 | 1,200 | 2,400 | 3,362,371 | 1.37 | 0.194 |
| main | LEDGAR | defs_ni | 1,200 | 4,800 | 0 | 4,800 | 3,537,187 | 1.37 | 0.203 |
| main | LEDGAR | defs_ids | 200 | 800 | 400 | 400 | 178,732 | 1.37 | 0.010 |
| main | LEDGAR | dense5 | 600 | 2,400 | 400 | 2,000 | 2,784,321 | 1.37 | 0.160 |
| main | LEDGAR | dense100 | 1,000 | 4,000 | 1,200 | 2,800 | 3,128,642 | 1.37 | 0.180 |
| main | MetaTool | phrasing | 600 | 12,000 | 5,400 | 6,600 | 2,671,546 | 1.36 | 0.153 |
| main | MetaTool | dose | 300 | 3,600 | 1,200 | 2,400 | 1,489,701 | 1.36 | 0.085 |
| main | MetaTool | dense5 | 600 | 2,400 | 400 | 2,000 | 1,200,823 | 1.36 | 0.069 |
| main | MetaTool | dense100 | 600 | 2,400 | 1,200 | 1,200 | 635,290 | 1.36 | 0.036 |
| main | CFPB | phrasing | 600 | 12,000 | 5,400 | 6,600 | 3,128,766 | 1.41 | 0.185 |
| main | CFPB | dose | 300 | 3,600 | 1,200 | 2,400 | 4,259,193 | 1.41 | 0.252 |
| main | CFPB | defs_ni | 1,061 | 4,244 | 0 | 4,244 | 2,275,897 | 1.41 | 0.135 |
| main | CFPB | defs_ids | 200 | 800 | 400 | 400 | 176,007 | 1.41 | 0.010 |
| main | CFPB | dense5 | 600 | 2,400 | 400 | 2,000 | 3,030,577 | 1.41 | 0.179 |
| main | CFPB | dense100 | 1,000 | 4,000 | 1,200 | 2,800 | 3,506,704 | 1.41 | 0.208 |
| **main, Jev 1.13** | | | | | | **67,044** | **≈ 50.1M** | | **3.141** |
| optional, Jev 1.14 | CFPB | dense100 / top3 / persona / shares | 400 | 6,400 | 1,600 | 4,800 | 5,241,994 | 1.41 | 0.310 |
| optional, Jev 1.14 | MetaTool | dense100 / top3 / persona / shares | 400 | 6,400 | 1,600 | 4,800 | 2,404,336 | 1.36 | 0.137 |
| **optional, Jev 1.14** | | | | | | **9,600** | | | **0.448** |
| optional, 1.13 counterparts | CFPB | top3 / persona / shares | 400 | 4,800 | 2,210 | 2,590 | 2,550,337 | 1.41 | 0.151 |
| optional, 1.13 counterparts | MetaTool | top3 / persona / shares | 400 | 4,800 | 2,208 | 2,592 | 1,289,417 | 1.36 | 0.074 |
| **optional, Jev 1.13 part** | | | | | | **5,182** | | | **0.225** |

**By hypothesis** (main block). A shared request is booked under the first arm that uses it, so the bare requests sit mostly under H1 and H4.

| H1 | H2 | H3 | H4 (secondary) | H5 (secondary) | Total |
|---|---|---|---|---|---|
| $0.789 | $0.642 | $0.734 | $0.499 | $0.477 | **$3.141** |

**Caveats on the estimate.**

* LEDGAR and CFPB are priced on sealed items, so they include out-of-scope items that the label filter will drop. The live arms take the first n in-scope items instead, which cost about the same per item.
* H2 is priced as if every dose were a distinct request. Live, doses above g repeat dose g at no cost on items with fewer than 3 gold-labelled examples shown, so the real H2 cost is lower.
* The calibration ratios are the largest measured per dataset, and MASSIVE uses the largest measured on any dataset.

**Totals and ceilings.**

* Main block: about $3.1 calibrated, under the $4 target, with `--max-usd 4.0` and a session ceiling of the ledger + $4.5.
* Optional block: $0.45 on 1.14 plus $0.22 on 1.13, under the $1.5 target, with `--max-usd 1.5` and a ceiling of the ledger + $1.6.
* The ledger stood at $31.085 at the dry run. With both blocks the total stays near $35, far below the project's $137 freeze.

**Label-free design checks** (`--dry`):

* every H3 definition is present, and none names another option (`def_mentions` = 0 on all three datasets; 10 to 13 words on average);
* the LEDGAR in-scope share is about 52.5%;
* no Run 3 request is in the cache.

**Free mock run** (`--mock --items 60`: mock backend, pseudo labels, `cache_mock.sqlite`, output in a scratch directory). It ran the whole live and analysis path end to end, for both blocks: the H1 pigeonhole bootstrap, the H2 dose arms with their feasibility bookkeeping, H3, the local models (LR, centroid, vote), the secondary and descriptive tables, the version comparison and every output file. It reported no validity problem. The numbers are meaningless by construction.

## 11. Optional secondary block on Jev 1.14 (outside the family; the coordinator may drop it)

* **Purpose.** Answer "one model version" with four core arms on a small fresh subset.
* **Datasets.** CFPB (topical) and MetaTool (tool), 400 items each: the first 400 fresh items, which are also in the 1.13 arms. Jev keeps no memory across requests, so the paired version difference uses identical items.
* **Arms**, all on 1.14:
  * dense kNN-20 from 100 per class vs bare (T3 / G5 prompt);
  * top-3 wrong vs clean TF-IDF kNN-20 (the T4 arm);
  * the Gate persona prefix vs bare (T6);
  * true class shares vs bare (the G2 sentence).
* **1.13 counterparts.** The same last three arms on 1.13 run in this block, so that every arm has a paired 1.13 counterpart. The dense kNN-20 counterpart is a main-block arm.
* **Report** (`run3_v14.csv`), per arm:
  * the 1.14 effect with 90% class-cluster and near-duplicate-group intervals;
  * the 1.13 effect on the same items;
  * the version difference (1.14 effect − 1.13 effect) with its 90% interval.
* **Directional replication criterion** (descriptive, no test): retrieval > 0, top-3 < 0, shares > 0, each with its 90% interval on that side; persona with its 90% interval inside ±2.
* **Wording.** "On Jev 1.14 the four core arms replicated in direction (estimates …)", or the arm that did not. Never "confirmed".
* **Cost and launch.** Priced separately (Section 10). `run_run3.sh --with-v14` runs it after the main block, with its own ceiling and `--max-usd 1.5`.

## 12. Commands

```
# before freezing (done 2026-11-09): label-free item list, design checks, power, cost table
python -m jev_prompt_lab.stages.run3 --dry --write-items
# free smoke test of the whole code path (mock backend, pseudo labels, cache_mock.sqlite)
python -m jev_prompt_lab.stages.run3 --mock --items 40 --out-dir <scratch>
# freeze (coordinator), deposit this file, then launch
python scripts/freeze_manifest_run3.py
bash scripts/run_run3.sh              # main block (1.13)
bash scripts/run_run3.sh --with-v14   # main block, then the optional 1.14 block
```

Use the project venv's `python`. Set `PYTHONIOENCODING=utf-8`. Do not set `HF_HUB_OFFLINE=1`, because CFPB is streamed from the Hub, as in the Gate.

`run_run3.sh` does the following, in order:

1. Sets the session ceiling to the ledger now + 4.5.
2. Verifies the Run 3, Gate 2 and first-Gate manifests.
3. Runs `--live --block main --max-usd 4.0`.
4. Runs `--analyze --block main`, a cache-only re-score.
5. With `--with-v14` only: sets a new ceiling (the ledger then + 1.6), verifies again, then runs `--live --block v14 --max-usd 1.5` and `--analyze --block v14`.

## Appendix A. Exact texts

**A.1 Stimuli** (`registry_post/datasets/phrasing_levers_r10.json`, round 10, verbatim). The treatment instruction is prefix + " " + instruction.

* Persona:
  * P1 "You are a meticulous classification specialist who has labelled thousands of documents for a large archive."
  * P2 "Act as an experienced analyst at a research firm who sorts incoming reports into categories every day."
  * P3 "You are a careful reviewer known for reading every text closely before deciding where it belongs."
  * P4 "Imagine you are a veteran editor who files each piece of writing under exactly the right heading."
  * P5 "You are a domain expert with deep practical knowledge of the field this text comes from."
* Politeness:
  * Q1 "Please answer the following question."
  * Q2 "I would really appreciate your help with this one, thank you so much."
  * Q3 "Kindly take a look at this and let me know your answer, if you don't mind."
  * Q4 "Thanks in advance for your help!"
  * Q5 "Could you please help me with the question below? I'd be grateful."

**A.2 Instruction paraphrases.** Paraphrases 0 and 1 are the dev ones. Paraphrase 2 is new (`registry_post/run3/run3_stimuli.json`).

| Dataset | 0 | 1 | 2 (new) |
|---|---|---|---|
| massive | What does the user want the assistant to do? | Which intent does this request to a voice assistant express? | Which of these intents matches the user's spoken request? |
| ledgar | Which type of contract clause is this? | What kind of provision is this section of a contract? | Which category of contractual provision does this text belong to? |
| metatool | Which tool should the assistant use for this request? | Which of these tools best serves this user query? | Which tool would be the right one to handle what the user is asking? |
| cfpb3 | Which financial product is this complaint about? | What product does the consumer's complaint concern? | Which kind of financial product is the consumer complaining about? |

**A.3 Definitions.** `registry_post/run3/run3_definitions.json` holds 60 MASSIVE, 25 LEDGAR and 8 CFPB one-sentence definitions. Two examples from each:

* MASSIVE: alarm_set "The user wants a new alarm created for a given time."; iot_wemo_off "The user wants a smart plug or socket switched off."
* LEDGAR: Counterparts "The agreement may be signed in several copies, each an original, together forming one instrument."; Survival "Obligations that continue to apply after the contract ends or expires."
* CFPB: Mortgage "Problems with a home loan, its servicing, escrow or foreclosure."; Debt collection "Complaints about collectors pursuing a debt the consumer allegedly owes."

The same text is shown under the readable name (names + definitions) and under the cryptic id (ids + definitions).

**A.4 Optional block texts.**

* Persona (Gate): "You are a senior expert analyst with twenty years of experience. " + instruction.
* Shares: instruction + " Approximate share of past cases by option: <option> <share>%, ..." (`r8_retrieval.prior_sentence`). CFPB uses `prod.PRIORS['cfpb']`, the G2 sentence; MetaTool uses the shares of its dev universe outside the dev items.

## Appendix B. H2's dose rule

1. **Display.** The Gate T4 clean display: TF-IDF top 20 of the 100-per-class pool, at most 3 shown per label, in rank order (S shown examples).
2. **Gold set.** G = the shown ranks whose label is the item's gold class, so g = |G| ≤ 3. G is put in a seeded random order: `random.Random("run3dose/<dataset namespace>/<item id>")`.
3. **Dose k.** Relabel the first min(k, g) ranks of that order, each to `r8_mechanism.wrong_label(namespace, item id, pool index, gold, 'uniform')`. That is a seeded class other than the true label (the gold class), so a relabelled example is never shown under the gold class. The wrong label of an example does not depend on k, so the doses are nested.
4. **Control.** The clean display, shared by k = 1, 2, 3 (one request).
5. **Feasible items** have g = 3, so all four doses differ. On items with g < 3, doses above g repeat dose g (identical requests, no cost). They are reported descriptively.
6. **What is planted.** Within an item, the doses differ only in how many gold-labelled examples are moved to wrong classes, at random ranks. Rank and evidence are therefore not confounded (the G3 concern), and the dose is randomised rather than observed (round 11).

## Appendix C. The pigeonhole bootstrap for H1

For lever L, dataset d, item i (assigned paraphrase p(i), class c(i)) and stimulus s, y_dis = hit(prefix_s + instruction_p(i)) − hit(instruction_p(i)). Draw b:

1. stimulus multiplicities W_s ~ Multinomial(5, 1/5), shared by all datasets;
2. per dataset, paraphrase multiplicities W_dp ~ Multinomial(3, 1/3);
3. per dataset, class multiplicities W_dc ~ Multinomial(G_d, 1/G_d).

The dataset statistic is θ*_d = Σ_i Σ_s W_dc(i) W_dp(i) W_s y_dis / Σ_i Σ_s W_dc(i) W_dp(i) W_s. The pooled draw is the mean over d of θ*_d. With only 3 paraphrases per dataset, the paraphrase factor is coarse. This is accepted: it widens the interval, which works against a false "equivalent".

## Appendix D. Planning values and sources (accuracy points)

| Test | Effect used | Source | sd (item) | τ (class) | Source of sd and τ |
|---|---|---|---|---|---|
| H1 persona | −0.26 | mean of T6 tweets −0.13, CFPB −0.13 and b6 −0.36, −0.42 | 12 (single paraphrase, stimulus-averaged) | 1.6 | T6 and b6 items: τ 0 to 1.6; stimulus SD 0.53 (b6); paraphrase SD 0.5 (assumed, from the T6 polite paraphrase gap) |
| H1 politeness | −0.55 | mean of T6 −0.80, −0.37 and b6 −0.83, −0.14 | 12 | 1.6 | as above |
| H2 | slope −10.6 (MASSIVE, MetaTool), −5.75 (LEDGAR, CFPB) | round 11 observational slopes on 3-gold items, Banking77 −21.2 (intent analogue) and tweets −11.5 (topical analogue), shrunk 50% | 15 | 8 | T4 τ 9.6 to 15.6, halved for a per-step slope; feasible share 70% (round 11: 69% tweets, 89% Banking77) |
| H3a | +30 | dev E5 tweets +70 and CFPB +57, Gate T7 MetaTool +82, shrunk 50% | 40 | 23.4 | Gate metatool_c |
| H3b | −0.92 | mean of B77 blind definitions −0.50 (b3b), tweets −0.63 and CFPB −1.63 (dev E5) | 16 | 1.2 | B77 b3b sd .140 (τ 0), T7b sd .178 (τ 1.2) |
| H4 vs bare | +1.5, +0.35, +2.0, +2.1 | MASSIVE (mean of the others), LEDGAR dev +0.7 and MetaTool dev +4.0 shrunk 50%, CFPB Run 2 +2.10 | 25 | 7, 2.1, 7, 2.4 | Run 2 dense5 (tweets τ 7.2, CFPB 2.4), Gate LEDGAR E1 τ 2.1 |
| H4 vs centroid | +2.25, +2.9, +2.75, +16.4 | B77-20 dev +4.5 (MASSIVE analogue), LEDGAR dev +5.8, MetaTool dev +5.5 shrunk 50%, CFPB round 12 +16.4 | 55 | 20, 15, 20, 25.8 | Run 2 extract: tweets τ 22.0, CFPB 25.8 |
| H5 topical | LEDGAR −0.3, CFPB +1.0 | LEDGAR dev bare×vote −1.0 (assumed −0.3 with the LR), CFPB Run 1 +0.81 / Run 2 +1.17 | 28 | 3.0, 4.6 | CFPB class-cluster SE 2.05 (Run 2) |

G_eff (1/Σ share²): MASSIVE 33.0 (train shares), LEDGAR 17.4, MetaTool 14.7 and CFPB 5.0 (Run 1 Gate items).

Shares kept by the label filter, which bound the analysable n:

* LEDGAR 0.525, the label-free estimate of Section 0;
* CFPB 0.92, between the Gate's 94.9% and Gate 2's 89.4%.

Arms take the first n analysed items, so n is reduced only where a dataset runs out: CFPB, about 976 items, for H3b and H5.
