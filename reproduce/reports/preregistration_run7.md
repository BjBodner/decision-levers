# Pre-registration: Run 7, three small tests asked for by the v9 reviews (E5, E6, E7)

MANIFEST_SHA256: e767541d2bd9645f982187c205ffb974849af43cfbfcb26c79ac3f666a79a8dc (registry_post/freeze/manifest_run7_20261110T113214Z.json)

Date: 2026-11-10. Model: TypeSafe Jev 1.13 (`jev-1.13.0`; the backend checks the returned model ID on every response). Code: `src/jev_prompt_lab/stages/run7.py`. Run script: `scripts/run_run7.sh`. Approved by the author on 2026-11-10 (budget about $4.50; hard ceiling ledger + $6). All paths are relative to the project folder.

**Freeze.** `scripts/freeze_manifest_run7.py` writes `registry_post/freeze/manifest_run7_<UTC>.json`. It hashes this file (canonical form, recipe below), the Run 7 code and run script, `registry_post/run7/run7_items.json` (item ids, stated shares, stimuli, request digests), `experiments/results/run7_planning.json`, the stimuli file, and everything the Run 6 manifest freezes (which contains the Run 4, Run 3, Gate 2 and first-Gate sets). `--live` and `--analyze` refuse unless the Run 7 manifest and the whole chain verify; `--live` also refuses if any item list or request digest differs from the frozen one.

**Hash recipe.** Normalise line endings to LF, replace the line that starts with `MANIFEST_SHA256:` by exactly `MANIFEST_SHA256: <filled at freeze>`, take the SHA-256 of the UTF-8 bytes (`python scripts/freeze_manifest_run7.py --check-deposit <file>`).

**Deposit.** LOCAL only. This file is never deposited. The manifest, written before any Run 7 request, is the time-stamped record.

**Status.** Run 7 is pre-registered for the 7 tests of Section 2 and nothing else. The run is done once and every outcome is reported. Items are not fresh: all of them were used by earlier runs (Section 0). What is new and unobserved is every Run 7 response. The paper may call the results "pre-registered (Run 7, on Run 4 / Run 6 items)", not confirmations on fresh items.

## 0. What was looked at before freezing

* **E6.** Run 4's placement-A and Run 6's placement-B outcomes on these items are known (`run6_*`). Run 6's interaction P3 was +6.42 pooled: MASSIVE +13.9, LEDGAR +4.5, MetaTool +0.8. E6 uses MASSIVE and LEDGAR because MetaTool shows no excess to explain.
* **E5.** Run 4's cached bare probabilities (label-free) select the items. Run 3's wrapper responses on Run 3's own items with bare top-1 < 0.7 gave the planning values (post hoc, one paraphrase): persona −4.3 / +2.4 and politeness −0.9 / +0.8 points on MASSIVE / MetaTool. No wrapper was ever sent on a Run 4 item.
* **E7.** Run 4's time-split bare responses and labels are known (`run4_timesplit.csv`; round 15: bare × true shares +3.2, bare × EM shares +1.5). The post hoc arms are computed from these known responses; only the stated-share responses are new.
* **No Run 7 request had been sent.** `--dry` checks that 0 of the 52,568 new requests are cached and that all 16,588 reused requests are.

## 1. Experiments, arms and items

Paraphrases 0 and 1 throughout. An item's accuracy is the mean over paraphrases of [argmax = gold] (first maximum in the response's own option order). Log p_gold uses a floor of 0.005 (half the 0.01 grid Jev returns).

### E6. Placement confounds (Run 6 items: MASSIVE 311, LEDGAR 380; 78 classes)

Run 6: the one-rival penalty, pen(P) = mean over k = 2, 3 of [acc(dist k) − acc(same k)], was 13.2 in A (examples inside the option descriptions) and 6.8 in B (a separate `Labelled examples` block). Two confounds remain: in A the rival's description is longer than the others in `same k`, and A and B differ in more than location (B writes the label after every text, `"t" -> label`, and leaves every description empty). For the four requests the penalty uses (dist 2, dist 3, same 2, same 3), the SAME (text, label) pairs are written in three new ways:

| Placement | Instruction | Option descriptions | Source |
|---|---|---|---|
| A | bare | `Examples: "t1"; "t2"` on shown options, null elsewhere | cached (Run 4) |
| B | bare + `Labelled examples:` block, `- "t" -> label` | null | cached (Run 6) |
| **Aeq** | bare | A's descriptions, every one padded with the filler `No further notes. ...` to L = the longest A description of the request; options without examples get the filler alone | new |
| **Bn** | as B | every option: the same filler, length L (the Aeq length) | new |
| **Bg** | bare + `Examples by option:` block, `- <option>: Examples: "t1"; "t2"` (A's strings, unchanged, in A's order) | null | new |

`--dry` checks on all 5,528 request sets: every Aeq description has the same length; Aeq keeps A's text; Bn's descriptions all equal length L and its instruction equals B's; Bg's lines equal A's descriptions; bare → Aeq changes only descriptions, bare → Bg only the instruction.

### E5. Wrappers on hard items (Run 4 X1 items, MASSIVE 331 + MetaTool 535 = 866; 66 classes)

* **Items:** every Run 4 fresh item of MASSIVE and MetaTool whose cached bare top-1 probability, averaged over paraphrases 0 and 1, is below 0.7 (label-free; bare accuracy on them about 41% and 51%). LEDGAR has 84 such items on 17 classes and is not used (fewer than 20 classes; its small n would dominate the pooled SE).
* **Arms:** the 10 Run 3 stimuli (5 personas P1–P5, 5 politeness lines Q1–Q5; `prefix + " " + instruction`), each under both paraphrases.
* **Control:** the bare request **re-sent now twice** (rep 1, rep 2), interleaved with the wrappers. The cached bare call is not the control: the items were selected on it (regression to the mean) and it was sent a day earlier (round 16: log-probabilities drift between re-sends). The cached call gives secondary contrasts only.
* Item value for a lever: mean over its 5 stimuli and 2 paraphrases of the wrapper, minus the mean over 2 re-sends and 2 paraphrases.

### E7. Realistic share mismatch (CFPB time split, Run 4; 1,900 evaluated items, 8 classes)

* **Items:** Run 4's 2,000 complaints received in 2026. 100 of them (seeded, `run7/e7/calibration`) are a labelled calibration sample and are not evaluated; the other 1,900 are.
* **Shares stated** (Run 1's share sentence appended to the instruction, whole percents): **S_true** (the shares of the 1,900 evaluated items; oracle), **S_stale** (the natural 2025 pool-window shares Run 4 used: credit reporting 76% against 3% in 2026; TV distance 0.727), **S_small** (the 100-item sample with add-one smoothing; TV 0.051), **S_em** (label-free Saerens EM on the cached bare outputs of the evaluated items, uniform base; TV 0.096). The four sentences are frozen in `run7_items.json`.
* **Post hoc (free, from the cached bare call):** PH_x = the bare probabilities times the shares x, renormalised.

## 2. The family (Holm over 7 tests, family-wise α = 0.05)

Primary unit: the gold class, resampled within each dataset; pooled estimate = the dataset-equal mean; 20,000 draws, seed 20261115 plus a fixed offset per test. p-values: superiority (1 + #{Δ* ≤ 0}) / (B + 1), harm (1 + #{Δ* ≥ 0}) / (B + 1), TOST max of the two one-sided p at ±margin, non-inferiority (1 + #{Δ* ≤ −margin}) / (B + 1). **Small-cluster rule:** E7 rests on 8 classes, where the class bootstrap rejected about twice as often as nominal in round 16; each E7 p-value is doubled before Holm.

| Test | Estimand | Kind, margin | Power at α/7 / α (planning) |
|---|---|---|---|
| **E5a** | persona AND politeness each within ±2 accuracy points of the re-sent bare call (IUT: p = the larger TOST p) | IUT-TOST ±2 points | 0.00 / 0.00 (persona SE 1.34, politeness 0.89) |
| **E5b** | the same for mean log p_gold | IUT-TOST ±0.10 nats | 0.90 / 0.99 |
| **E6a** | pen(Aeq) − pen(Bn) > 0: the excess of A survives non-empty, equal-length descriptions on every option in both placements | superiority | 0.92 / 0.99 (MDE80 3.9) |
| **E6b** | pen(A) − pen(Bg) > 0: the same grouped text in the instruction gives a smaller penalty than in the descriptions | superiority | 0.92 / 0.99 |
| **E7a** | S_stale − S_true < 0 | harm | 0.03 / 0.12 (SE 4.8) |
| **E7b** | \|S_small − S_true\| < 1.5 | TOST ±1.5 points | 0.67 / 0.91 |
| **E7c** | PH_em − S_true > −1.5 | non-inferiority −1.5 points | 0.33 / 0.61 |

**Margins.** ±2 accuracy points is Don't 1's margin (Runs 1, 3, 5). ±0.10 nats ≈ a 10% relative change in p_gold; smaller margins can be crossed by drift between identical re-sends (round 16: up to 0.09 nats). ±1.5 is Run 4's non-inferiority margin.

**Decision words.** A rejected test is **confirmed** (superiority, harm, non-inferiority) or **equivalent** (TOST, IUT). A test not rejected under class clusters whose near-duplicate-group p (doubled for E7) is at or below its Holm threshold is **observed (item-level only)**, never confirmed. Otherwise **not shown** (never "no effect"). Secondary estimates are **observed** at most. Qualifiers (wording only, never a decision): "not consistent across datasets" when a dataset's own estimate is on the wrong side, "not consistent across paraphrases" likewise for each paraphrase alone.

**Power note.** Planning rule as Runs 3, 4 and 6: effects shrunk by 50% from their source (E6 from Run 6's P3 on these items; E7 from the post hoc analogues on the cached bare call), sd and between-class τ from the same source; SE = sqrt(Σ sd²/n + τ²/G_eff)/K (`stages/run7.py --dry`, `power_table`).

* **E5a is not powered**, and the review's ±1 point even less so (power < 0.01). On hard items each wrapper flips many answers both ways, and MetaTool shows between-class persona effects (τ ≈ 5.7 points on 20 classes). Every hard item available in the cache with ≥ 20 classes is used (866), so more items are not available at this price. E5a will most likely be "not shown"; its 90% interval is the result to quote. ±1 is a pre-specified secondary.
* **E7a is not powered under class clusters**: share effects differ by class, and 8 classes leave the class bootstrap wide (SE about 4.8). The near-duplicate interval is secondary.
* E5b, E6a, E6b and E7b are planned near or above 0.67 at α/7.

## 3. Secondary (pre-specified; no multiplicity correction; 10,000 draws; class and near-duplicate clusters)

* Every family test under each paraphrase alone and under near-duplicate clusters.
* **E6:** pen(P) for every placement; pen(A) − pen(Aeq) (length within A); pen(Bn) − pen(B) (non-empty descriptions within B), also as TOST ±3.2 (half of Run 6's P3); pen(Bg) − pen(B) (label written once per option); pen(Aeq) − pen(B), pen(A) − pen(Bn), pen(Aeq) − pen(Bg), pen(Bn) − pen(Bg); Run 6's P3 on these items. Accuracy per cell; share of answers equal to rival r1 under `same 3`, per placement.
* **E5:** E5a at ±1; each stimulus alone; each lever against the cached bare call; A/A: re-send 1 − cached (selection regression plus a day of drift) and re-send 2 − re-send 1; top-option agreement.
* **E7:** S_true, S_stale, S_small, S_em and PH_em against bare; S_em − S_true; PH_x − S_x for each source (post hoc vs stated, Don't 2's second clause); PH_em − S_stale (recovery from stale shares); accuracy, macro-F1, worst-class recall and share of predictions equal to credit reporting per system.

## 4. Readings (from the Holm decisions alone)

| Outcome | What the paper may say |
|---|---|
| E6a and E6b confirmed | The excess comes from the rival's own option description: it survives equal-length descriptions on every option, and the same text grouped by option in the instruction does not reproduce it. Don't 6 stands as worded. |
| E6a confirmed, E6b not shown | The excess survives length matching; whether it needs the description field or only grouping under the option's name is not resolved. |
| E6a not shown | The excess is not shown once descriptions are present and equal in length; the secondary length and presence contrasts are reported, with no reading. |
| E5a / E5b equivalent | Persona and politeness stayed within ±2 points / ±0.10 nats on items the bare call was unsure of: Don't 1 is not a ceiling effect. |
| E5a not shown | "On hard items the wrapper effect was x [CI]; equivalence within ±2 was not shown." |
| E7a confirmed | Stating stale shares (previous year's window) cost x points against true shares. |
| E7b equivalent | Shares from 100 labelled recent items were as good as the true shares (within ±1.5). |
| E7c confirmed | Re-estimating shares label-free and applying them after the call was no more than 1.5 points worse than stating the true shares. |

## 5. Validity and deviations

1. Only items complete in every cell of their experiment and dataset enter; each group needs at least 98% complete items. Failed requests are re-sent (up to 3 retry passes); nothing is imputed.
2. Protocol failures (the run is then reported, not silently re-run): a manifest, item list or digest does not verify; a returned model ID differs; a group below 98% complete; spend above the session ceiling. A failed pilot stops the run before the full send and is reported, not a protocol failure.
3. **Deviations** go in a deviations table with reason and effect on each test. If an analysis bug is found after the responses are seen, the fix and both results are reported; the pre-registered code's output stays primary unless the bug makes it undefined. No re-runs for a better answer.

## 6. Budget and the `--dry` result

Price $0.042 per million input tokens. Calibrated = formula (`budget.estimate_tokens`) × per dataset the larger of Run 4's ratio and the largest billed / formula ratio on the cached cells (MASSIVE 1.84, LEDGAR 1.71, MetaTool 1.36, CFPB 1.42).

| Experiment | Dataset | New requests | Formula $ | Calibrated $ |
|---|---|---|---|---|
| E6 (Aeq, Bn, Bg) | MASSIVE | 7,464 | 0.40 | 0.729 |
| E6 (Aeq, Bn, Bg) | LEDGAR | 9,120 | 1.29 | 2.215 |
| E5 (10 wrappers, 2 re-sends) | MASSIVE | 7,944 | 0.18 | 0.328 |
| E5 | MetaTool | 12,840 | 0.22 | 0.296 |
| E7 (4 stated shares) | CFPB | 15,200 | 0.33 | 0.461 |
| **Total** | | **52,568** | **2.42** | **4.03** |

* The ledger at the dry run was $42.628. `--live` refuses above `--max-usd 5.0`; the session ceiling is ledger + $6 (about $48.63).
* **Pilot:** 20 new requests (the longest of each group: E6 4 + 4 including the longest Aeq, Bn and Bg, E5 3 + 3, E7 6) are sent first. If any fails, misses an option or returns another model ID, the run stops. The total is re-priced with the pilot's billed / formula ratios and refused if above $5.0.
* Reused, never re-sent: 11,056 A and B requests (E6), 1,732 bare requests (E5), 3,800 bare requests (E7).
* A free mock run (`--mock --items 30`, mock backend, `cache_mock.sqlite`) ran the pilot, the send and the whole analysis end to end.

## Appendix. E6 example (MASSIVE, first item, paraphrase 0, `same 2`; L = 155)

* A: `music_likeness`: `Examples: "add this song to my music"; "add this song to my catalog"; "add this song to my favorite list"`; other unshown options null.
* Aeq: `music_likeness`: the same + ` No further notes. No further notes. No further no`; `play_radio`: `No further notes. No further notes. ...` (155 characters).
* Bn: every option `No further notes. ...` (155 characters); instruction = B's.
* Bg: instruction `What does the user want the assistant to do?\n\nExamples by option:\n- music_likeness: Examples: "add this song to my music"; ...\n- calendar_remove: Examples: ...`; descriptions null.
