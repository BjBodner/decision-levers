# Pre-registration: Run 6, a placement test of why wrong example labels hurt

MANIFEST_SHA256: 0512deeac4ebb097c6ef51dc609c9fcba45e930227ef05b14a938cb149bc4fd9 (registry_post/freeze/manifest_run6_20261110T041942Z.json)

Date: 2026-11-09. Model: TypeSafe Jev 1.13 (`jev-1.13.0`; the backend checks the returned model ID on every response). Code: `src/jev_prompt_lab/stages/run6.py` (items, arms, analysis). Run script: `scripts/run_run6.sh`. All paths in this document are relative to the project repository.

**Freeze.** `scripts/freeze_manifest_run6.py` writes `registry_post/freeze/manifest_run6_<UTC>.json`. It hashes (SHA-256):

* this file, in its canonical form (the recipe below);
* the Run 6 code (`stages/run6.py`, `scripts/freeze_manifest_run6.py`, `scripts/run_run6.sh`);
* the item list and request digests `registry_post/run6/run6_items.json`;
* everything the Run 4 manifest freezes, which contains everything the Run 3, Gate 2 and first-Gate manifests freeze.

Nothing is added under `registry/`. `stages/run6.py --live` and `--analyze` refuse to run unless the Run 6 manifest and the whole Run 4 chain (Run 4, Run 3, Gate 2, the first Gate) verify. `--live` also refuses if the recomputed item list or any of the three request digests differs from the frozen one.

**Hash recipe.** Normalise every line ending to LF, replace the line that starts with `MANIFEST_SHA256:` by exactly `MANIFEST_SHA256: <filled at freeze>`, take the SHA-256 of the UTF-8 bytes, and compare it with the manifest entry for `reports/preregistration_run6.md`. `python scripts/freeze_manifest_run6.py --check-deposit <file>` runs these steps. The file is written with LF line endings only, and the freeze refuses a copy that contains a CR.

**Deposit.** Internal freeze only. This file is not deposited publicly. The freeze manifest, written before any Run 6 request, is the time-stamped record. The file contains no keys, account names or local paths.

**Status.** Run 6 is pre-registered for the 3 tests of the family in Section 4.1, and for nothing else. Secondary and descriptive estimates carry no decision. The run is done once, and every outcome is reported.

**What kind of evidence this is.** The items are not fresh. Run 4 unsealed their labels, and their placement-A and bare outcomes are known (Section 0). What is new and unobserved is every placement-B response. The tests are therefore pre-registered predictions about responses no one has seen, on items whose other arms are known. The paper calls them "pre-registered (Run 6, on Run 4's items)". It does not call them confirmations on fresh items.

## 0. What was looked at before freezing

* **Run 4's X3 outcomes on these items.** These are known and published in `experiments/results/run4_*`: accuracy per arm, the X3a to X3c contrasts, and the round-15 rival-model fits (`reports/audit_notes/round15/free_analyses.md` §5). `stages/run6.py --plan` recomputed the planning values of Appendix C from the cached Run 4 responses on the 1,057 Run 6 items. They reproduce Run 4 exactly: pooled one-rival penalty 13.20 points, X3a 13.13.
* **Placement B.** No placement-B request had been sent when this file was frozen. `--dry` checks that none of the 18,650 unique B requests is in the response cache, and that none of the drift-control repeats is either.
* **The block format.** It is the project's existing P6 format (`transforms.embed_examples`, `where="instructions"`). In the round-1 screen on Banking77-20 (3 fixed examples per class, Jev 1.13), P6 moved the examples from the descriptions into the instruction. Accuracy went from 0.858 to 0.843, with Δlog p −0.027 [−0.062, +0.008]. So Jev 1.13 accepts the format, and it uses examples written there. The screen used fixed examples, not retrieved ones, and no wrong labels.

Nothing in this design was chosen from a placement-B outcome.

## 1. The question

Run 4 (X3) wrote the retrieved examples **inside the option descriptions**: `"Examples: \"t1\"; \"t2\""` replaces the description of each shown option. In that format, relabelling the 3 shown gold examples to **one** rival cost 13.2 points more than relabelling them to three **distinct** rivals (X3b, confirmed). Deleting them cost 13.1 points less than relabelling (X3a, confirmed). The deletion jump at the last gold example survived without any wrong label (X3c, confirmed).

Two accounts fit those results (review v8, R2 W3; round 15 §5):

* **Label learning (LL).** Jev reads (text, label) pairs, binds each one to the option it names, and sums the evidence per label, wherever the pairs are written.
* **Description matching (DM).** Jev scores each option by the query's similarity to the text inside that option's description, summed over the texts. Here the "label" is only the description a text sits in.

Round 15 ruled out description matching against the **closest** text: it predicts no one-rival penalty. It could not separate summed description matching from label learning, because on cached data they have the same functional form. They differ in one place. **DM needs the texts to sit inside the option's description; LL does not.** Run 6 moves the same labelled examples out of the descriptions and asks whether the one-rival penalty follows them.

| Account | Clean B vs bare (P1) | One-rival penalty in B (P2) | Penalty A − penalty B (P3) |
|---|---|---|---|
| LL | gain (examples are read as labelled data) | present | about 0 (or of either sign if the format changes how strongly labels are weighed) |
| DM | no gain from the label channel (gain only if the block helps as plain context) | absent: the descriptions are the same in every B arm | positive, about the A penalty |
| Mixed | gain | present but smaller | positive, smaller than the A penalty |

## 2. Items

* **Source:** Run 4's X3 items, the first 400 analysed items of each dataset's frozen Run 4 list (`registry_post/run4/run4_items.json`). LEDGAR items are taken after its label filter, exactly as Run 4 built them (`datasets/run4.build_fresh`, unsealed through the verified Run 4 manifests).
* **Selection:** the items with exactly 3 gold-labelled examples shown in the X3 display (Run 4's feasible items, the set its family was analysed on). The rule is Run 4's own (`stages/run4.x3_plan`).

| Dataset | Options | Run 4 X3 items | Gold examples shown: 0 / 1 / 2 / 3 | **Run 6 items** | Of which the display holds only the 3 gold examples |
|---|---|---|---|---|---|
| MASSIVE | 60 | 400 | 28 / 28 / 33 / 311 | **311** | 5 |
| LEDGAR | 25 | 400 | 7 / 6 / 7 / 380 | **380** | 178 |
| MetaTool | 20 | 400 | 8 / 10 / 16 / 366 | **366** | 5 |
| **Total** | | 1,200 | | **1,057** | **188** |

The ids, in Run 4 order, are frozen in `registry_post/run6/run6_items.json`, together with digests of every request.

**Displays that hold only the gold examples.** On these items no other class reached the top 20 (the display shows at most 3 per label). Deleting the 3 gold examples then leaves no example, so `delete 3` is the bare request in both placements: identical bytes, one cached response. This is true in Run 4 as well, and nothing is changed for it. Nearly all of them are LEDGAR items (178 of 380), whose near-duplicate clause texts fill the top 20 with the gold class. On those items every relabel arm shows only the 3 manipulated examples. In LEDGAR's deletion and penalty contrasts, about half of the items therefore have no other class shown.

Rival r1 is a class that is already shown on 27 MASSIVE, 35 LEDGAR and 122 MetaTool items. This is reported descriptively, as in Run 4.

## 3. Design

### 3.1 The two placements

Every request is built from the Run 4 X3 plan of its item, unchanged: the same TF-IDF kNN-20 display (100 per class, at most 3 per label), the same seeded order of the 3 gold examples, and the same rivals r1, r2, r3 (Appendix B). Within an item and paraphrase, the two placements carry **the same multiset of (text, label) pairs**. `--dry` checks this on all 19,026 request pairs.

* **Placement A (cached from Run 4).** The standard format (`prodtransfer._crit`): the description of every option with shown examples becomes `Examples: "t1"; "t2"; "t3"`, and other options keep their description. All descriptions are null in the bare requests of these three datasets. Run 6 rebuilds every A request with Run 4's own builder (`run4.x3_arm_make`). `--dry` checks that each one is byte-identical to Run 4's (19,026 of 19,026) and that each is a cache hit.
* **Placement B (new).** The same pairs go in **one block appended to the instruction field**, and the option descriptions stay exactly as in the bare request (null):

  ```
  <instruction of the paraphrase>

  Labelled examples:
  - "<text>" -> <option name>
  - "<text>" -> <option name>
  ...
  ```

  Lines are grouped by label in the request's own (permuted) option order, and within a label in retrieval-rank order. That is the order placement A writes them in. There is no per-label cap, so a one-rival arm can give r1 up to 6 lines, as in A. If an arm leaves no example (`delete 3` on the 188 gold-only displays), the request is the bare request.

**Why this format.** (1) It is the project's existing, tested placement transform (P6), so it is not invented for this test, and Jev 1.13 is known to use examples written there (Section 0). (2) The instruction field is where the request states the task. The state field holds the object being decided, and P6 found the state placement harmful (−3.1 points), so state would confound placement with corrupting the input. (3) Bare → B changes only the instruction field, and bare → A changes only the option descriptions. `--dry` checks both with `types.changed_points`. A and B therefore differ in where the pairs are written and how the label is attached: inside the option, or by naming the option after `->`. That difference is the contrast the two accounts disagree about. (4) The `"text" -> label` line is the most common plain-text few-shot layout, and it needs no wire-format change.

### 3.2 Arms

Paraphrases 0 and 1 (the dev ones), as in Run 4. Options are permuted by `seed_of(item id)`, as in dev.

| Arm | Control → treatment | Requests | Source |
|---|---|---|---|
| A clean | bare → clean display in A | bare; clean A | cached (Run 4 X1 bare; Run 4 X3 control) |
| A del k, dist k, same k (k = 1..3; same 1 = dist 1) | clean A → manipulated A | 8 manipulated A requests | cached (Run 4 X3) |
| **B clean** | bare → clean display in B | clean B | **new** |
| **B del k, dist k, same k** | clean B → manipulated B | 8 manipulated B requests | **new** |
| A2 clean, dist 2, dist 3, same 2, same 3 (drift control, first 150 items per dataset) | the A request as cached → the same request re-sent now (A/A, `rep = 1`) | 5 re-sent A requests | **new** (secondary) |

* The bare request and the clean display are shared by the arms that use them, and each is sent once.
* **Why k = 1 and 2 are included.** At the estimated cost they fit inside the budget. P2 and P3 can then use exactly Run 4's X3b estimand (the mean over k = 2, 3), so the A penalty and the B penalty are the same quantity. The full dose response in B also gives X3a and X3c in B as secondary estimates.
* **Drift control.** Placement A was sent on 2026-11-09 and B will be sent later. Any server-side change in between would enter P3 and "clean A vs clean B". The five A requests that P3 uses are therefore re-sent now on the first 150 Run 6 items of each dataset (Section 6).

**Model and engine.** `jev-1.13.0`. The response cache is keyed by the exact wire body. The runner's budget guard checks every send against `JPL_SPEND_CEILING_USD`, set to the ledger total at launch + $3; `--live` refuses if the variable is unset or above ledger + 3. Each arm has a cap of $0.25 (formula estimate), and `--live` refuses above `--max-usd 2.5` (calibrated estimate). Before the full send, `--live` sends a **pilot** of the 3 longest placement-B requests of each dataset (instruction fields up to 1,500 characters on MASSIVE, 11,117 on LEDGAR and 4,384 on MetaTool; the same texts already travelled in Run 4's option descriptions). If any of them fails or does not return every option, it stops.

## 4. Hypotheses

**Common definitions (as Run 4).**

* **Item value.** The accuracy of an arm on an item is the mean over the two paraphrases of [argmax = gold], read in the response's own option order (`stages/gate._hit`). Every statistic is the mean over items of a paired difference, in accuracy points.
* **Penalty.** penalty(P) = mean over k = 2, 3 of [acc(dist k, P) − acc(same k, P)], for placement P ∈ {A, B}. A positive value means one rival costs more. Run 4's X3b estimate is −penalty(A) = −13.20.
* **Primary cluster unit.** The gold class, resampled within each dataset (dataset-stratified class clustering, as Run 3 and Run 4). Near-duplicate groups (Run 4's fresh-item groups) are the secondary unit.
* **Pooling.** The estimand is the dataset-equal average of the per-dataset paired differences over MASSIVE, LEDGAR and MetaTool. Each dataset is bootstrapped within itself, and a pooled draw is the mean of the datasets' draws.
* **Bootstrap.** 20,000 draws, seed 20261113 plus a fixed offset per test, component and scheme.
* **Family.** {P1, P2, P3}, Holm at family-wise α = 0.05. Earlier families are closed and are not re-corrected.

### 4.1 The family

**P1. Examples still help in placement B.**

* Estimand: Δ = acc(clean B) − acc(bare), pooled.
* Test: superiority, p = (1 + #{Δ* ≤ 0}) / (B + 1).
* Role: a manipulation check that Jev uses block examples at all. Without it, a missing penalty in B would be uninterpretable.

**P2. The one-rival penalty survives in placement B.**

* Estimand: Δ = mean over k = 2, 3 of [acc(same k, B) − acc(dist k, B)] = −penalty(B), pooled. This is Run 4's X3b in placement B.
* Test: harm, p = (1 + #{Δ* ≥ 0}) / (B + 1).
* Qualifier: "not at every k" when the pooled k = 2 or k = 3 component is not below 0.

**P3. Placement interaction.**

* Estimand: Δ = penalty(A) − penalty(B), pooled. The item value is computed within each item, so A and B are paired on the same items, paraphrases and manipulations.
* Test: two-sided, p = min(1, 2 · min{(1 + #{Δ* ≤ 0}) / (B + 1), (1 + #{Δ* ≥ 0}) / (B + 1)}).
* Decision: if rejected, "interaction shown", with the direction named (penalty larger in A, or larger in B); otherwise "interaction not shown".

**Why P3 is in the family (primary), not secondary.** The question is whether the penalty depends on where the examples are written, and P3 is the direct test of that. P2 alone cannot separate pure label learning (P3 ≈ 0) from a mixed account (P3 > 0): both predict a penalty in B. Description matching is identified only by P2 failing **together with** P3 > 0. Run 6 will be quoted for whichever reading the readings table (Section 5) gives, so the reading must rest on decided tests, not on unadjusted secondary numbers. Adding P3 costs little: P2 and P3 are planned near power 1 and will most likely be rejected first under DM or mixed, so P1 would be tested at α/2 or α. P3 is two-sided because both directions mean something: a larger penalty in B would say the labelled-block format makes Jev weigh labels more. Equivalence (P3 ≈ 0) cannot be read from a non-rejection, so a TOST is pre-specified as secondary (Section 6), with power in Section 4.3.

### 4.2 Qualifiers and decisions

* **Decisions** (Holm-adjusted): P1 and P2 are **confirmed** if rejected, else **not confirmed**. P3 is **interaction shown (direction)** if rejected, else **interaction not shown**.
* **Qualifiers** are wording conditions, not tests, and they never change a Holm decision:
  * "not consistent across datasets" when a dataset's own estimate is on the wrong side (P1 ≤ 0; P2 ≥ 0; for P3, the sign opposite to the pooled estimate);
  * "not consistent across paraphrases" when the pooled estimate under paraphrase 0 or 1 alone is on the wrong side;
  * "not at every k" for P2.

### 4.3 Power from Run 4's effect sizes

The normal approximation is the same as Run 4's. Per-dataset SE = sqrt(sd²/n + τ²/G_eff), where τ is the between-class SD of the class-level effect and G_eff = 1/Σ(class share)². The pooled SE is sqrt(Σ SE_d²)/3. The planning values come from the cached Run 4 placement-A responses on the 1,057 Run 6 items (`--plan`, Appendix C).

The planning rule is the one used by the Gate, Run 3 and Run 4: the B effect is the A effect shrunk by 50%.

* **P1** plans for B keeping half of A's gain over bare, with A's sd and τ.
* **P2** plans for a B penalty of half of A's, with A's sd and τ.
* **P3** is planned against the DM alternative (penalty(B) = 0), where the interaction equals penalty(A), shrunk to 50%. Its sd and τ are √2 × those of penalty(A), treating the A and B components as independent (ρ = 0, conservative).

One-sided power is given at α/3 (Bonferroni, a lower bound for Holm), α/2 and α. P3 is two-sided at the same levels. `stages/run6.py --dry` prints the same numbers (`power_table`).

| Test | Planned effect (MASSIVE / LEDGAR / MetaTool → pooled) | Pooled SE | Power at α/3 | at α/2 | at α | 80% power at α/3 for |
|---|---|---|---|---|---|---|
| **P1** clean B − bare | 4.58 / 1.25 / 5.54 → **3.79** | 1.52 | **0.64** | 0.70 | 0.80 | 4.53 |
| **P2** −penalty(B) | 11.2 / 2.5 / 6.1 → **6.60** | 0.92 | **1.00** | 1.00 | 1.00 | 2.72 |
| **P3** penalty(A) − penalty(B), two-sided | **6.60** (DM alternative, shrunk) | 1.29 | **1.00** | 1.00 | 1.00 | 4.19 |
| P3 TOST ±6.6 (secondary), if the true interaction is 0 | 0 | 1.29 | 1.00 at α | | | |

* **P2 and P3 are well powered.** P2 detects a B penalty of 2.7 points, a fifth of A's. P3 detects an interaction of 4.2 points, a third of A's penalty, and equivalence within ±6.6 is reachable if the true interaction is 0.
* **P1 is the weakest test.** Its SE is dominated by MetaTool's class-level term (τ 12.5 on 15 effective classes), which more items would not shrink. If B keeps 75% of A's gain instead of 50%, its power at α/3 is 0.95. P1 is a manipulation check. If it fails while P2 succeeds, the reading still holds (Section 5, note).
* **Sample sizes** are fixed by Run 4's items (n = 311 / 380 / 366). No item is added, because adding items would change the A side, which is cached for exactly these items.

## 5. Pre-specified readings

The reading is chosen by the Holm decisions alone. `stages/run6.py` prints it (`reading`), and the paper uses its wording.

| P2 (penalty in B) | P3 (interaction) | Reading | What §7 may say |
|---|---|---|---|
| confirmed | not shown; TOST equivalent | **R-LL, label learning (strong)** | "The one-rival penalty survives when the same labelled examples are moved out of the option descriptions, at a size equivalent to the in-description penalty (±6.6): Jev sums evidence per label, not similarity to option text." |
| confirmed | not shown; not equivalent | **R-LL** | the same first clause; "whether its size depends on placement is not resolved" |
| confirmed | shown, penalty(A) > penalty(B) | **R-MIX, mixed** | "The penalty survives outside the descriptions (per-label evidence) but is larger inside them." Qualified by the normalized penalty (Section 6): if it also separates A from B, "a description-specific amplification"; otherwise, "possibly weaker use of block examples overall" |
| confirmed | shown, penalty(B) > penalty(A) | **R-LL+** | label learning, with the labelled block weighed more than the description format |
| not confirmed | shown, penalty(A) > penalty(B) | **R-DM, description matching** | "The one-rival penalty needs the examples inside the option descriptions." With P1 confirmed: "block examples help as context, but their labels are not summed per option". With P1 not confirmed: "the block is largely ignored" |
| not confirmed | shown, penalty(B) > penalty(A) | R-ODD | reported, no reading |
| not confirmed | not shown | **R-NS, not separated** | "Run 6 did not separate the accounts." |

* **P1 note.** If P1 is not confirmed while P2 is, the reading stands, with the sentence "block examples did not raise accuracy over bare, yet their wrong labels hurt".
* **Drift qualifier.** If the drift control shows that the A penalty re-sent now differs from Run 4's (two-sided p < 0.05, Section 6), the reading carries the sentence "P3 with A re-sent at the time of B is x". The pre-registered P3 stays primary.

## 6. Secondary analyses (pre-specified; no multiplicity correction; 10,000 draws; class and near-duplicate clusters)

* Every family test with **near-duplicate-group clusters**, and under **each paraphrase alone**.
* **Deletion contrast in B:** delete 3 − clean in B, and delete 1 and delete 2 − clean; X3a in B, mean over k of (D_k − R_k); X3c in B, (D2 − D3) − (D1 − D2); and D_k − R_k for each k.
* **Clean A − clean B:** does placement change accuracy? Two-sided.
* **Penalty components in B:** S2 − R2 and S3 − R3; R3 − clean and S3 − clean; D3 − bare and S3 − bare.
* **Placement interactions beyond P3:** the deletion loss, (a0 − D3)_A − (a0 − D3)_B; the distinct-relabel loss at k = 3; X3a in A − X3a in B; and the penalty at k = 3 only.
* **P3 equivalence:** TOST at ±6.6 points (half of Run 4's pooled A penalty). Equivalent if both one-sided p ≤ 0.05.
* **Normalized penalty:** penalty(P) / [acc(clean P) − acc(delete 3, P)], the penalty per unit of gold-evidence weight in that placement. It is a ratio of dataset-equal means, with the same class resampling for the numerator and the denominator. The estimates are A, B and A − B (90% interval, two-sided p). It guards the R-MIX reading: a smaller B penalty may only mean that Jev uses block examples less overall.
* **Drift control** (first 150 Run 6 items per dataset; the A requests re-sent now, `rep = 1`):
  * clean A re-sent − clean A cached;
  * penalty(A re-sent) − penalty(A cached);
  * P3 on these items with A re-sent, and with A cached, side by side.
* **Per-dataset results** of every estimate above. These are reported in the CSVs and are never pooled into a decision.

## 7. Descriptive and exploratory (labelled exploratory)

* Accuracy of all 19 columns (bare; clean, D1 to D3, R1 to R3, S2, S3 in A and in B) per dataset, also split by whether rival r1 is a class that is already shown.
* The share of answers equal to r1 under `same 3`, in A and in B.
* Billed tokens and $ per 1,000 decisions per arm.
* Anything else computed from this run.

## 8. Analysis rule, validity and deviations

1. **Units and completeness.** Only items complete in every A and B arm of their dataset (both paraphrases, both sides) enter. The run is valid only if every arm has complete responses for at least 98% of its items. Failed requests may be re-sent, and missing items are not imputed.
2. **Bootstrap:** `stages/gate.boot_means`, with clusters = gold classes within each dataset, and 20,000 draws for the family. **p-values:** as in Section 4, with a bootstrap floor of 1/20,001. **Multiplicity:** Holm (`stages/gate.holm`) over {P1, P2, P3}.
3. **Intervals.** Each test is reported with its point estimate, the 90% class-cluster interval, the Bonferroni-level interval (α = 0.05/3 per side), the raw p, the Holm p, the decision, the qualifiers and the per-dataset estimates.
4. **Outputs** (`experiments/results/`): `run6_primary.csv` and `.md` (with the reading), `run6_secondary.csv`, `run6_descriptive.csv`, `run6_items.csv`, `run6_run_meta.json`, and the log `run6_run.log`.
5. **Protocol failures, which invalidate the run** (it is then reported, not silently re-run):
   * a manifest, the item list or a request digest does not verify;
   * a returned model ID differs;
   * any arm has fewer than 98% complete items after retries;
   * spend goes above the session ceiling.

   A failed pilot stops the run before the full send. It is reported and is not a protocol failure, since nothing but the pilot was sent.
6. **Deviations.** Any deviation goes in a deviations table, with its reason and its effect on each test.
7. **No re-runs for a better answer.** If an analysis bug is found after the B responses are seen, the fix and both results are reported. The pre-registered code's output stays primary unless the bug makes it undefined.

## 9. Wording rules

| Outcome | What the paper may say |
|---|---|
| Any reading | The sentence of Section 5, with Δ [90% CI] for P2 and P3, and "pre-registered (Run 6, on Run 4's items)". |
| P1 confirmed | "Moving the examples into a separate labelled block still raised accuracy over the bare call (Δ [CI])." |
| P2 confirmed | "With the examples outside the option descriptions, relabelling them to one rival still cost more than spreading them over distinct rivals (Δ [CI])." |
| P3 shown | "The one-rival penalty was larger when the examples sat inside the option descriptions (Δ [CI])", or the reverse. |
| Not rejected | "not shown", never "no effect" or "equivalent" (equivalence only from the TOST). |
| Secondary, drift, normalized | estimates with intervals, never "confirmed" |

## 10. Budget and the `--dry` result

The price is $0.042 per million input tokens. There are two estimates:

* **Formula:** `budget.estimate_tokens`, which under-counts Jev's billing.
* **Calibrated:** the formula times, per dataset, the larger of Run 4's ratio (MASSIVE 1.84, LEDGAR 1.37, MetaTool 1.36) and the **largest** billed-over-formula ratio measured on the cached clean-A requests of these items. The measured ratios (mean / max) are MASSIVE 1.583 / 1.678, LEDGAR 1.333 / 1.692 and MetaTool 1.349 / 1.449, so the multipliers used are 1.84 / 1.69 / 1.45.

`--live` re-estimates and refuses above `--max-usd 2.5`. The session ceiling separately stops any send beyond ledger + $3.

**Cost table** (`python -m jev_prompt_lab.stages.run6 --dry`, 2026-11-09; cache read-only. "Shared" counts requests already counted under an earlier arm, paid once. "Cached" counts requests already in the response cache. "New" counts requests not in the cache.)

| Placement | Dataset | Arms | Items | Requests | Shared | Cached | New | Formula $ | Calibrated $ |
|---|---|---|---|---|---|---|---|---|---|
| A (Run 4) | MASSIVE | clean + 8 manipulations, bare | 311 | 11,196 | 4,986 | 6,210 | 0 | 0 | 0 |
| A (Run 4) | LEDGAR | the same | 380 | 13,680 | 6,436 | 7,244 | 0 | 0 | 0 |
| A (Run 4) | MetaTool | the same | 366 | 13,176 | 5,866 | 7,310 | 0 | 0 | 0 |
| **B** | MASSIVE | clean + 8 manipulations | 311 | 11,196 | 5,608 | 0 | 5,588 | 0.145 | 0.267 |
| **B** | LEDGAR | the same | 380 | 13,680 | 7,196 | 0 | 6,484 | 0.232 | 0.392 |
| **B** | MetaTool | the same | 366 | 13,176 | 6,598 | 0 | 6,578 | 0.172 | 0.249 |
| **B subtotal** | | | 1,057 | | | | **18,650** | **0.549** | **0.908** |
| A2 drift | MASSIVE | clean, dist 2, dist 3, same 2, same 3 re-sent | 150 | 3,000 | 1,500 | 0 | 1,500 | 0.037 | 0.069 |
| A2 drift | LEDGAR | the same | 150 | 3,000 | 1,500 | 0 | 1,500 | 0.056 | 0.094 |
| A2 drift | MetaTool | the same | 150 | 3,000 | 1,500 | 0 | 1,500 | 0.038 | 0.055 |
| **A2 subtotal** | | | 450 | | | | **4,500** | **0.131** | **0.218** |
| **Total, Jev 1.13** | | | | | | **20,764** | **23,150** | **0.680** | **1.126** |

* The ledger at the dry run was $41.093. Planned spend is $1.13 (target about $1.50). `--live` refuses above `--max-usd 2.5`, and the session ceiling is ledger + $3, about $44.1 if launched at that ledger.
* "Requests" counts both sides of every arm. The bare and clean-A controls are shared by many arms and are counted once as "cached".
* B `delete 3` on the 188 gold-only displays is the bare request and is cached, so it costs nothing (LEDGAR: 404 new instead of 760).
* Without the drift control, the run would cost $0.91.

**Label-free and placement checks** (`--dry`, all passed):

* every A request rebuilt by Run 6 is byte-identical to Run 4's (19,026 / 19,026);
* bare → A changes only the option descriptions and bare → B only the instruction, with the B descriptions equal to bare (19,026 / 19,026);
* A and B carry the same (text, label) pairs (19,026 / 19,026);
* every A and bare request is a cache hit (20,764 / 20,764 unique);
* no B request and no drift repeat is cached (0 / 18,650 and 0 / 4,500).

The three request digests are frozen in `run6_items.json`.

**Free mock run** (`--mock --items 40`: mock backend, `cache_mock.sqlite`, output in a scratch directory). It ran the whole live and analysis path end to end on 40 items per dataset:

* the pilot;
* all 69 arms (9 A, 9 B and 5 drift-control arms per dataset);
* the family with Holm, its qualifiers and the reading;
* every secondary estimate, including the TOST, the normalized penalty and the drift rows;
* every descriptive row and every output file.

Every arm was complete. The numbers are meaningless by construction.

## 11. Commands

```
# planning values from the Run 4 cache (Appendix C); no API call
python -m jev_prompt_lab.stages.run6 --plan
# item list, request digests, design checks, power, cost table; no API call
python -m jev_prompt_lab.stages.run6 --dry --write-items
# free smoke test of the whole code path (mock backend, cache_mock.sqlite)
python -m jev_prompt_lab.stages.run6 --mock --items 40 --out-dir <scratch>
# freeze (coordinator; internal only), then launch
python scripts/freeze_manifest_run6.py
bash scripts/run_run6.sh
```

Use the project venv's `python` and set `PYTHONIOENCODING=utf-8`. Do not launch while another stage is `--live`, because the ceiling is computed from the shared ledger.

`run_run6.sh` does the following, in order:

1. Sets the session ceiling to the ledger now + 3.
2. Verifies the Run 6, Run 4, Run 3 and Gate 2 manifests and the first Gate's files.
3. Runs `--live --max-usd 2.5`, which re-checks everything, runs the pilot and sends the B and drift requests only.
4. Runs `--analyze`, a cache-only re-score.

## Appendix A. Placement B, an example

MASSIVE, first Run 6 item, paraphrase 0, arm `same 2`. In placement A, the options with examples carry descriptions such as `music_likeness: Examples: "add this song to my music"; "add this song to my catalog"; "add this song to my favorite list"`, and all others are null. In placement B, every description is null and the instruction reads:

```
What does the user want the assistant to do?

Labelled examples:
- "add this song to my music" -> music_likeness
- "add this song to my catalog" -> music_likeness
- "add this song to my favorite list" -> music_likeness
- "could you delete all events on my calendar" -> calendar_remove
...
```

## Appendix B. The manipulation rule (Run 4, Appendix B, unchanged)

1. **Display:** the TF-IDF top 20 of the 100-per-class pool, at most 3 shown per label, in rank order.
2. **Gold set:** the shown ranks whose label is the gold class (g = 3 on every Run 6 item), in the seeded order `random.Random("run4x3/<namespace>/<item id>")`.
3. **Rivals:** r1, r2, r3 = `random.Random("run4rival/<namespace>/<item id>").sample(sorted non-gold options, 3)`.
4. **Dose k:** the first k ranks of the order are manipulated, the same ranks in both placements and in every arm type:
   * `del k` removes them;
   * `dist k` relabels the j-th one to r_j;
   * `same k` relabels all of them to r1.
5. **Placement** (Run 6): the resulting (text, label) pairs are written by `place_a` (option descriptions) or by `place_b` (the block), and nothing else differs.

## Appendix C. Planning values (accuracy points; `--plan` on the cached Run 4 responses, 1,057 items)

| Dataset | n | G_eff | bare | clean A | gain(A): mean / sd / τ | penalty(A): mean / sd / τ | deletion loss a0 − D3 (A) |
|---|---|---|---|---|---|---|---|
| MASSIVE | 311 | 32.0 | 88.3 | 97.4 | 9.16 / 30.4 / 5.3 | 22.43 / 27.4 / 3.6 | 19.9 |
| LEDGAR | 380 | 17.6 | 94.3 | 96.8 | 2.50 / 17.8 / 5.4 | 4.93 / 19.1 / 0.7 | 8.0 |
| MetaTool | 366 | 15.4 | 80.6 | 91.7 | 11.07 / 40.3 / 12.5 | 12.23 / 23.6 / 5.8 | 30.3 |
| Pooled | | | | | 7.58 | **13.20** (= −X3b of Run 4) | 19.4 |

τ is the between-class SD implied by the class-cluster SE: τ² = (SE²_class − sd²/n) × G_eff, floored at 0. The source file is `experiments/results/run6_planning_from_run4.json`.
