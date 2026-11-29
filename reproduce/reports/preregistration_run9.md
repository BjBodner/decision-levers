# Run 9 pre-registration (LOCAL): open vs closed datasets on Jev 1.13

Date: 2026-11-10 (written before any Run 9 Jev request). Approval: the author pre-approved the full run, as relayed by the coordinator on 2026-11-10 ("do not stop for approval"). Code: `src/jev_prompt_lab/stages/run9.py` (requests, sending, per-dataset progress), `run9_analysis.py` (tables, figures), `run9_generate.py` and `run9_specs.py` (closed datasets). Design and rationale: `reports/run9/design.md`. Freeze: `registry_post/run9/run9_manifest.json`, written by `--dry`. `--live` refuses unless the code hashes, the closed-item file, the blind definitions and every dataset's item ids, texts and request set match the manifest. This plan is internal: it is not publicly archived.

## 1. Question

Are the prompting effects we measured on public datasets distorted by training-data leakage? We compare the same arm definitions on three open datasets that the paper used and four closed synthetic datasets that no model can have seen.

## 2. Data

* **Open:** Run 8's fresh items, rebuilt by `run8.assemble('analyze')`: CLINC150 validation (the first 1,500 in-scope items), LEDGAR (the 555 in-scope items) and MetaTool (399 items). Pools, definitions and shares are Run 8's own. CLINC150 has no definitions, so it gets blind one-line definitions written from the label names only, by Mistral Large, following Run 3's rules (`registry_post/run9/run9_blind_definitions.json`). Its stated shares are the population shares, which are uniform because the CLINC train split is balanced.
* **Closed:** the test split of `experiments/run9_closed/full/items.jsonl`, about 1,000 items per dataset. The kNN pool is the pool split, 100 per class.
  * **KitchenOps-80:** 80 intents, mirrors CLINC150.
  * **OpsDeck-24:** 24 invented tools, mirrors MetaTool.
  * **ScotLease-25:** 25 Scottish lease clause types, mirrors LEDGAR.
  * **BeamDesk-14:** 14 synchrotron support teams, mirrors CFPB. It has no open mirror in this run, so it enters the closed pooled means only.

  Gold is the validated label (the majority rule). Definitions: the blind definitions for KitchenOps, ScotLease and BeamDesk (the same procedure as CLINC); OpsDeck's catalogue descriptions (as MetaTool's own descriptions). Stated shares: the design shares of each test set.
* The closed data are private (design.md Section 4.6). Observation tags use `r9_item`, not `item_id`, so the never-sent scans of earlier runs are unchanged.

## 3. Arms

Every request is built by `run8.cond_arm`. The arms are byte-identical to Run 8's where Run 8 sent them, so those are cache hits. The new builders are only the names-experiment renamings (`run9.extra_arm`). Two paraphrases are used, except for the wrappers, which use paraphrase 0 on the first 400 items.

| Id | Technique | Treatment − control | Items |
|---|---|---|---|
| D1 | Retrieved kNN-20 examples (dense, 100 per class) | knn100 − bare | all |
| D2 | Cryptic ids vs readable names | ids − bare | all |
| D3 | Three wrong labels vs three correct (Run 4's X3 display) | x3_dist3 − x3_clean | 3 gold examples shown |
| D4 | One-rival penalty | mean(same2, same3) − mean(dist2, dist3) | 3 gold examples shown |
| D5 | 30% confusable pool noise | nc30 − knn100 | all |
| N1 | Descriptions on readable names | names_defs − bare | all |
| N2 | True class shares stated | shares_true − bare | all |
| N3 | Persona and politeness wrappers (5 + 5 stimuli) | mean(persona, polite) − bare | first 400, paraphrase 0 |

**Names experiment (MetaTool and OpsDeck).**
* MetaTool:
  * E1: one-word − two-word;
  * E2: two-word + description − two-word;
  * E3: two-word − original CamelCase names;
  * E4: ids + description − names + description.
* OpsDeck:
  * E1: one-word (function word) − two-word;
  * E5: one-word (brand word) − two-word;
  * E2: two-word + description − two-word;
  * E4: ids + description − names + description.
* The name maps are fixed in `run9.py` (`MT_ONE`, `MT_TWO`) and in `run9_specs.py`.

## 4. Analysis

* **Item value:** the mean over paraphrases of [top option = gold]. Effects are paired by item, in accuracy points.
* **Intervals:** 90% wild-cluster restricted bootstrap-t with Webb weights. Clusters are the gold classes within each dataset, with 9,999 draws, following the round 17 and 18 conventions.
* **Pooled effects:** the dataset-equal mean within each side (open, n = 3; closed, n = 4).
* **Primary contrast per technique:** open − closed, testing the contrast of the two dataset-equal means. It is two-sided WCR, with Holm over the 8 techniques at a family-wise 0.05.
* **Secondary contrasts:**
  * the matched pairs (CLINC150 − KitchenOps, MetaTool − OpsDeck, LEDGAR − ScotLease);
  * the Spearman correlation of the 8 pooled effects, open vs closed, with a 90% pairs class bootstrap, also without D2 and D3;
  * the bare-accuracy gap, open − closed;
  * the names experiment;
  * every effect per dataset.
* **Progress:** a dataset's block is appended to `reports/run9/progress.md` when its requests are in.

**What counts as evidence that leakage distorts the findings (fixed now):**

1. **Inflated or flipped rule.** For a technique whose open effect is confirmed (its 90% interval excludes 0), there are two ways to qualify:
   * the closed interval lies wholly on the other side of 0 (sign flip);
   * the open − closed difference passes Holm and is at least 2 points and at least half the open effect.

   Either reads as "distorted on this evidence".
2. **Masked null.** For N1 to N3 (the nulls), the closed effect's interval excludes 0 in the helpful direction while the open one does not, and the difference passes Holm. This reads as "a null masked by leakage".
3. **Ranking.** If the upper end of the Spearman interval is below 0.5, the ranking is "distorted". If the lower end is at least 0.5, it is "preserved". Otherwise it is "not resolved".
4. **Bare-accuracy gap.** The gap is reported, but it is never read alone as leakage: the closed sets are synthetic and validated by LLMs, so they may be easier or harder for reasons unrelated to leakage (design.md Section 5).

None of these, given no difference, means "no leakage". It means no distortion large enough to be detected at this size. Item-level-only results are never called confirmed.

## 5. Budget and guards

* Generation plus the Jev runs are capped at $30 together. `JPL_SPEND_CEILING_USD` = ledger + $30 = $94.31, checked on every send by both stages.
* `--live` refuses when the frozen estimate is above $30.
* A 20-request pilot, stratified over datasets and conditions, goes first, and any failure stops the run.
* The returned model id is checked on every response (`jev-1.13.0`).
* Failures are re-sent once. Analyses use only items complete in both arms of a contrast.

## 6. Deviations

Every deviation is listed in `reports/run9/progress.md` and in design.md Section 10.
