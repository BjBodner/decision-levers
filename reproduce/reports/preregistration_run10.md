# Run 10 pre-registration (LOCAL): open vs closed datasets on the six other decision models

Date: 2026-11-11 (written before any Run 10 request). Approval: the author asked on 2026-11-11 to "run all the other models on these new datasets to test the main findings and techniques". Code: `src/jev_prompt_lab/stages/run10.py` (requests, sending), `run10_analysis.py` (tables, figures). Freeze: `registry_post/run10/run10_manifest.json`, written by `--dry`; `--live` refuses unless the code hashes, the closed-item file, the blind definitions, the item ids and the request set match. This plan is internal: it is not publicly archived.

## 1. Question

Do the main findings, measured on public benchmarks, hold on the four private synthetic datasets for the six other decision models (Decider, Decider Flash, OpenAI Decisions, Microsoft-Decision-1, d1-ultra, Kev-4B)? Run 9 answered this for Jev 1.13 only. Leakage could matter more for models whose training data sit closer to the benchmarks.

## 2. Data and arms

Exactly Run 9's datasets, arms, definitions, shares and name maps (`reports/preregistration_run9.md` Sections 2 and 3): the 8 techniques D1–D5, N1–N3 and the names experiment E1–E5. Items per model and dataset follow Run 8's vendor rule:
* open: CLINC-V 600, LEDGAR 400, MetaTool 399 (the same items as Run 8's vendor cells, so those cells are cache hits);
* closed: the first 600 test items of each closed dataset, in Run 9's seeded order;
* wrappers (N3): the first 400 items, paraphrase 0; every other cell: 2 paraphrases.

## 3. Analysis (per model, identical to Run 9's)

* Item value, intervals (90% wild-cluster restricted bootstrap-t, Webb weights, gold classes as clusters, 9,999 draws), pooled effects (dataset-equal means per side), and the open − closed contrast per technique, as in Run 9 Section 4.
* **Primary, per model:** open − closed for each of the 8 techniques, two-sided WCR, Holm over the 8 techniques within the model.
* **Across models:** Holm over all 6 × 8 = 48 open − closed tests jointly. A technique is called **leakage-sensitive** if its joint test rejects on at least 2 of the 6 models in the same direction; otherwise **no sign of leakage**.
* **Main findings on closed data:** for each technique, the closed pooled effect per model; the finding **holds on closed data** on a model when the closed 90% interval excludes 0 in the open effect's direction (D1 positive, D2/D3/D4/D5 negative); for N1, N2 and N3 (open effects near 0 on most models), we report the closed estimate and interval only.
* **Secondary:** per-model Spearman correlation of the 8 pooled effects, open vs closed (90% pairs class bootstrap; also without D2 and D3); sign flips (a technique whose open and closed 90% intervals both exclude 0 with opposite signs); the bare-accuracy gap, open − closed; the names experiment per model; Jev 1.13's Run 9 numbers placed alongside.
* **Exploratory (labelled so):** Run 9's matched-difficulty meta-regression (effect vs headroom with an open/closed indicator), pooled over the seven models.

## 4. Budget and stopping

* Estimate per model from the dry run; cap per model = max($0.50, 2 × estimate); Run 10 total refused above $30; session ceiling `JPL_SPEND_CEILING_USD` (ledger + $30).
* Each model's 20-request pilot must pass (no failure, model id as pinned, billed / estimated ratio within the cap). A failing model stops alone; the others continue.
* Failed requests are re-sent once. Items incomplete in either arm of a contrast are left out of that contrast and counted.

## 5. Caveats fixed in advance

* Sending the closed sets to six more APIs weakens their "closed" status for any vendor that trains on API traffic. OpenRouter requests go with `allow_fallbacks: false`; vendor training policies are not checked here and are stated as a limitation.
* ScotLease-25 is at the ceiling on Jev (99.7% bare); results are reported with and without it.
* Jev 1.13's closed cells are still about 78% complete (TypeSafe outage); its column is provisional until the relaunch completes.

## Addendum 1 (2026-11-11, before any Jev 1.14 request)

* **Jev 1.14 added**, at the author's request ("for Jev perhaps try a newer version"), because api.typesafe.ai stayed unreachable and OpenRouter serves TypeSafe's Jev 1.14 (`typesafe/jev-1.14-20261014`, provider TypeSafe; one probe request answered). Registry alias `jev-1.14-or`, its own cache id, so it is never mixed with Jev 1.13's or the TypeSafe-direct Jev 1.14 cache.
* Same battery, items and analysis as the six other models (Sections 2 and 3), on open and closed data. It joins the joint Holm family as a seventh model (7 × 8 = 56 tests); the six-model verdicts are also reported without it, as planned.
* Freeze 2 of the manifest (the run10.py edit for this addendum and the `--skip-pilot` flag for OpenAI Decisions); freeze 1 is kept as `run10_manifest_freeze1.json`.
