# Pre-registration: Run 5, a cross-model replication of the core claims

MANIFEST_SHA256: be2fe002884437690474b3807c5fcf3a8895b2d33b715736a2144a26b10332fc (registry_post/freeze/manifest_run5_20261110T010209Z.json)

Date: 2026-11-09. Status: DRAFT, not frozen. Code: `src/jev_prompt_lab/stages/run5_crossmodel.py` (cells, analysis), `src/jev_prompt_lab/model_registry.py` (models, tiers, bundles), and four new backends: `backends/openai_decisions.py`, `backends/openai_logprob.py`, `backends/checks.py` and `backends/decision_vendors.py`. Run script: `scripts/run_run5.sh`. Key check: `scripts/check_keys_run5.py`. All paths are relative to the project repository.

**Freeze (local, internal).** `scripts/freeze_manifest_run5.py` writes `registry_post/freeze/manifest_run5_<UTC>.json`. It hashes the following (SHA-256):

* this file in canonical form, with its `MANIFEST_SHA256` line replaced by `MANIFEST_SHA256: <filled at freeze>`;
* the Run 5 code and scripts listed above;
* the request digests `registry_post/run5/run5_requests.json`, which hold the bundle, each model's tier and a per-cell hash of every request;
* everything the Run 3 manifest freezes, which includes everything Gate 2 and the first Gate freeze.

`--live` refuses unless the manifest verifies and every request digest recomputed at launch equals the frozen one.

**Deposit.** None. By the author's decision this pre-registration stays local. The internal manifest is the only record that it was fixed before any Run 5 response was seen. It is not deposited publicly: no gist, no OSF, no public timestamp. Any text that cites Run 5 must say that its pre-registration was internal.

**Status of the evidence.** Run 5 is a pre-specified replication. Each model has its own small confirmatory family (Section 5). The run is done once, and every outcome is reported.

## 0. What was looked at before freezing

* **Items.** They are not fresh. Run 3 (MASSIVE, MetaTool) and Run 1 (Banking77, MetaTool T7) sent them to Jev 1.13, and those analyses unsealed their labels. They have never been sent to any other Run 5 model.
* **Jev outputs.** Jev 1.13's outputs on these items are known (Runs 1 and 3). `--dry` recomputes the Jev 1.13 effects on exactly the Run 5 subsets to plan n (Section 6). Jev 1.14's outputs are known for 1,139 of the minimal-tier requests (Run 3's optional block). Those are cache hits.
* **Other models.** No response of any other model on any Run 5 item has been seen. Before the freeze, the only calls are the free key checks and, if approved, one tiny probe per model on a synthetic three-option text that is not a Run 5 item.
* **Labels in the dry run.** The wrong-label requests depend on the gold class (Run 3's dose rule), so `--dry` builds the items unsealed. The feasible-item lists (MASSIVE 231 and MetaTool 267 of the first 300) are computed from the display and the gold label, never from an outcome.

## 1. Claims under test

| Narrative claim | Run 5 test | Datasets | Role |
|---|---|---|---|
| R1: phrasing adds nothing | Persona and politeness prefixes are each equivalent to bare (TOST, IUT over the two levers) | MASSIVE + MetaTool | **primary** |
| R2: retrieval is information | Dense kNN-20 (100 per class) beats bare | MASSIVE + MetaTool + Banking77 | **primary** |
| R2: wrong information subtracts | Relabelling the 3 gold-labelled shown examples (dose k = 3 vs k = 0) hurts | MASSIVE + MetaTool, feasible items | **primary** |
| R2: definitions replace uninformative names | Cryptic ids + definitions beat ids alone by more than 10 points | MASSIVE + MetaTool T7 | **primary** |
| R3: low label budget | At 5 per class, kNN-20 beats bare | MASSIVE + MetaTool | secondary (standard and full tiers) |
| R2, strong form | ids + definitions are non-inferior (−2) to names + definitions | MASSIVE + MetaTool T7 | secondary (full tier) |
| R2: dose shape | k = 1 and k = 2 vs k = 0 | MASSIVE + MetaTool | secondary (standard and full) |

True shares are **cut**. Under class clustering they cannot reach 80% power at any n, even at Jev's own effect size (design notes, `research_notes/Decision model benchmark candidates/cost_effective_design.md`). CFPB and LEDGAR are **dropped**. Their requests are long, their class counts low, and CFPB's rescue τ (43.4) makes that pair unreachable. Banking77 enters **for retrieval only**, because without its 77 evenly used classes the core pair cannot power retrieval under class clustering.

## 2. Models

### 2.1 Registry, tiers and the chosen bundle

Each model is a `ModelEntry` in `model_registry.py`: spec, pinned id, backend, cache id, options limit, concurrency, token estimator and required keys. A model is added or dropped by editing its entry or the bundle, never the stage. The author chose the **recommended** bundle:

| Alias | Wire model, pinned | Endpoint | Tier | Price (USD per 1M input tokens; output) | Status |
|---|---|---|---|---|---|
| jev-1.13 | `jev-1.13.0` | TypeSafe `/v1/systemone` | reference (cached) | $0.042 | reference |
| jev-1.14 | `jev-1.14.0` (returned id checked) | TypeSafe | minimal | $0.042; output free | ready |
| decider | `pplx-decider-v1.2` (versioned, not `-latest`) | Perplexity `POST /v1/decisions` | standard | $0.02; free | ready |
| decider-flash | `pplx-decider-flash-v1.2` | Perplexity | standard | $0.01; free | ready |
| luna-decisions | `gpt-6-luna` (the only snapshot) | OpenAI `POST /v1/decisions` | standard | $0.10 uncached; not charged | ready |
| ms-decision-1 | `microsoft/microsoft-decision-1`, must return `microsoft/microsoft-decision-1-20261009` | OpenRouter `POST /api/v1/systemone` | standard | $0.042; $0 | unverified |
| d1-ultra | `liquid/d1-ultra`, must return `liquid/d1-ultra-20261015` | OpenRouter System One | standard | $0.042; $0 | unverified |
| kev-4b | `jaredpalmer/kev-4b`, must return `jaredpalmer/kev-4b-20260924` (or the id) | OpenRouter System One | standard | $0.042; $0 | unverified |
| solar-decide | `upstage/solar-decide`, must return `upstage/solar-decide-20260928` (or the id) | OpenRouter System One | standard | $0.05; $0 | probe passed |
| kev, laya-local | local clones | imported (`--import-results`) | standard | $0 | exploratory |
| luna-logprob | `gpt-6-luna` chat, `reasoning_effort: "none"`, letter log-probs | OpenAI chat | not in the bundle | $0.10; $0.50 (1 token) | exploratory readout control, MetaTool only |

**Final model list (author, 2026-11-09, before any Run 5 call on a Run 5 item).** There are **7 non-Jev models**: Decider v1.2, Decider Flash, OpenAI Decisions, Microsoft-Decision-1, d1-ultra, Kev-4B and Upstage Solar Decide. Jev 1.14 is the version anchor.

* **Mercury Decide** was dropped because it is not in OpenRouter's decision-model catalogue.
* **Kev-4B** (an open-weights Jev clone hosted at $0.042) replaces it, and continues the local Kev-0.8B pilot.
* **Clef-flash** was dropped. Its paid probe on `/api/v1/systemone` returned HTTP 400 `unsupported_api` ("This model does not support /v1/decisions").
  * The catalogue lists only `/api/alpha/decisions` for it.
  * That endpoint is also the only one listed for every other decision model, including the four that do answer on System One. It is an untested route; one probe of under $0.0001 would settle it.
* **Upstage Solar Decide** fills the 7th slot. Its backbone is Solar Mini 4, not Qwen. Its OpenRouter page says it "uses the same /v1/systemone schema as Jev", so criteria carry option descriptions. Its one paid probe (2026-11-09, on a synthetic 3-option text) returned a probability for all 3 options and the canonical slug `upstage/solar-decide-20260928` from provider Upstage: 359 input tokens, $0.0000179.
  * Nace.AI Drex v2.0 (`nace-ai/drex-v2.0-20261009`, $0.06) is registered as the fallback but was not needed.
* **Keys required:** `TYPESAFE_API_KEY`, `PERPLEXITY_API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`.
* **Free check passed.** All keys are OK. Every OpenRouter id is listed in `GET /api/v1/models?output_modalities=decisions`, with its canonical slug equal to the pin and its listed price equal to the registry price.
* **Paid probes passed** for every bundle model (coordinator, 2026-11-09; Solar separately).

"Unverified" means the backend is written but untested: the endpoint, auth and response shape are confirmed only by its 20-request pilot (Section 2.3). A model that fails its pilot is dropped and reported as a deviation.

**Sources** (read 2026-11-09):

* Perplexity: API reference `docs.perplexity.ai/api-reference/decisions-post`, quickstart, and pricing `docs.perplexity.ai/docs/getting-started/pricing.md`.
* OpenAI: Decisions guide `developers.openai.com/api/docs/guides/decisions.md`, create reference, pricing `developers.openai.com/api/docs/pricing` and the GPT-6 guide.
* OpenRouter: `openrouter.ai/docs/guides/community/typesafe-sdk` (base `https://openrouter.ai/api`, `/v1/systemone`). The model pages `openrouter.ai/<slug>/api` say d1-ultra "uses the same /v1/systemone schema". The ids, canonical slugs and prices come from the public catalogue `GET https://openrouter.ai/api/v1/models?output_modalities=decisions`.
* Cloudflare (the Clef-flash request schema, which OpenRouter passes through): `developers.cloudflare.com/workers-ai/models/clef-flash/`.
* Candidate ranking and tiers: `reports/Decision model benchmark candidates.md`.

### 2.2 Request mapping and faithfulness

Every request is the Run 1 or Run 3 request, byte for byte, that Jev 1.13 answered: `state`, `instructions`, and `criteria` (option name to description, in the permuted option order). The kNN examples, the relabelled examples and the definitions all live in the option descriptions. One question is sent per request, named `q`.

* **Perplexity:** native. The body is exactly `{model, state, questions}`, with no `mode` field. Web grounding is therefore off, and its $0.001-per-search fee cannot be charged. `--dry` checks every body (26,776 at the standard tier: OFF), and every live response is checked for `search_results`. One appearing is fatal for that model.
* **OpenAI Decisions:** `state` becomes `input`, and the question becomes `{type: "choice", name: "q", instructions, choices: [{value, description}]}` in the same order. Every Run 5 lever is expressible. The probability list is not promised to cover every option, so a missing option is set to 0 and counted.
* **OpenRouter (Microsoft-Decision-1, d1-ultra, Kev-4B, Solar Decide):** the TypeSafe wire format, plus `provider: {allow_fallbacks: false}` so OpenRouter cannot silently fail over to another host. Liquid documents `{name: description}` criteria only for its 2B models. OpenRouter serves d1-ultra on the shared schema, which carries descriptions, so the levers are expressible. Whether d1-ultra reads them is part of what R2 tests.
* **Kev-4B:** natively the Jev schema, with 1-255 options and descriptions.
* **Solar Decide:** the Jev schema, per OpenRouter's page. Its probe returned all option probabilities. Its listed price ($0.05) carries a "50% off" label. If billing changes, the pilot's `usage.cost` check stops the model before its cap.
* **Clef-flash (dropped):** OpenRouter refuses it on System One.
* **Dropped for faithfulness:** none of the recommended models. `luna-logprob` (generation, letter readout, at most 20 options) is a different instrument. It is not in the bundle and can only be run as an exploratory readout control on MetaTool.

### 2.3 Pinning, pilot and caps

* **Pinning.** Every model uses a versioned name, never an alias.
  * Jev and OpenRouter: a returned id other than the pinned one stops the model. OpenRouter must return the dated canonical slug.
  * OpenAI: the returned id must start with `gpt-6-luna`.
  * Perplexity echoes the name sent, and Workers AI has no versions, so a silent change there cannot be detected.
  * The returned model id, plus OpenRouter's provider, is stored with every response and tabulated in the descriptive output.
  * One shuffled queue per model interleaves the cells in time.
* **20-request pilot.** Each model's first 20 requests, stratified across cells, are sent alone. The model stops if any of them fails, if the model id mismatches, or if grounding appears. It also stops if (billed / estimated input tokens) × (vendor-reported / registry-priced cost, where OpenRouter reports `usage.cost`) puts its estimate above its cap.
* **Per-model cap.** A model may spend at most 1.5 × its frozen dry-run estimate. The cap counts the model's own spend, so vendors running in parallel do not eat each other's caps, and it is checked on every send. If a response carries no usage, the planned token count is booked, never $0.
* **Global ceiling.** `JPL_SPEND_CEILING_USD` is the ledger at launch plus 1.5 × the bundle estimate. Every worker checks it against the shared ledger on every send. The project's $137 freeze and $150 hard stop also apply.
* **OpenRouter guard** (the account holds $20 of credit):
  * the four OpenRouter models may spend at most **$8** together in Run 5, enforced by the launcher and by the stage;
  * before each OpenRouter model's pilot, and again before its full send, the remaining credit must be at least that model's remaining cap + $2;
  * credit is measured with the free `GET /api/v1/credits` (management key) or `GET /api/v1/key`. The key's own spending limit ($50) is above the account credit, so the check uses min(key limit remaining, $20 − the key's usage);
  * the balance before and after each model, the ledger spend, and OpenRouter's billed `usage.cost` per generation are written to `experiments/results/run5_spend.jsonl`, and shown next to our estimate in the descriptive output and the launch summary.
* **Parallel execution.** `scripts/launch_run5.py` (via `run_run5.sh`) starts one worker process per vendor: TypeSafe; Perplexity (Decider, then Flash, at most 8 requests started per second against the 10 rps organisation limit); OpenAI; and OpenRouter (its four models in turn, 8 concurrent).
  * 429s are retried with backoff.
  * All workers write to the one WAL-mode SQLite cache, which has retry on lock and was used by parallel processes in earlier runs.
  * BLAS and tokenizer threads are pinned to 1.
  * A failing worker or model does not stop the others.
  * At the end the launcher runs `--analyze` and writes `run5_launch_summary.json`.

## 3. Items and cells

| Cell | Builder reused (Jev 1.13 cached) | Datasets | Minimal tier | Standard tier | Full tier |
|---|---|---|---|---|---|
| R1 phrasing: bare vs prefix, stimuli rotated over items, the item's assigned paraphrase (position mod 3) | Run 3 H1 (`stages/run3.phr_arm`) | MASSIVE, MetaTool (Run 3 items) | 600 items, 1 stimulus per lever, margin ±3 | 600 items, all 5 stimuli per lever, ±2 | 600 items, all 5 stimuli, ±2 |
| R2a retrieval: bare vs dense kNN-20 (100/class) | Run 3 `dense100`; Run 1 `GATE_b77full_gk20_dense_P100` | MASSIVE, MetaTool, Banking77 (Run 1 items) | 600 × paraphrase 0 | 600 × 2 | 600 × 2 |
| R2b wrong labels: clean TF-IDF kNN-20 (k = 0) vs dose k = 3 | Run 3 `dose_k3` (and `k1`, `k2`) | MASSIVE, MetaTool | first 150 feasible × 1 | all feasible of the first 300 (231 / 267) × 2, k = 1, 2, 3 | all 300 × 2, k = 1, 2, 3 (analysis on feasible items) |
| R2c definitions rescue: cryptic ids vs ids + definitions | Run 3 `defs_ids`; Run 1 `GATE_metatool_c_defs` (T7) | MASSIVE, MetaTool T7 | 100 × 1 | 200 × 2 | 200 × 2 |
| 5 per class: bare vs dense kNN-20 (5/class) | Run 3 `dense5` | MASSIVE, MetaTool | — | 600 × 1 | 600 × 2 |
| Definitions NI: names + defs vs ids + defs | Run 3 `defs_ni`; Run 1 T7 pair (by `orig_idx`) | MASSIVE, MetaTool T7 | — | — | 1,200 / 1,000 × 2 |

* **Feasibility.** Feasible items are those with exactly 3 gold-labelled examples shown, read from the k = 3 builder's own bookkeeping.
* **Stimuli.** At the standard and full tiers every item gets all 5 stimuli per lever (Run 3's H1 design). At the minimal tier the stimuli rotate: persona uses position mod 5 and politeness (position + 2) mod 5, so every stimulus is used equally. The code also supports S = 2 (the 10 unordered pairs in rotation), but no tier uses it.
* **Jev 1.13 coverage.** `--dry` found it to be 100% in every cell at every tier.

## 4. Common definitions

* **Item value:** the mean over the item's paraphrases of [argmax = gold], read in the request's own option order, with cryptic ids mapped back. Paired differences are in accuracy points.
* **Clusters:** the gold class, resampled within each dataset (primary), or near-duplicate groups (secondary).
* **Pooling:** the dataset-equal average of the per-dataset paired means over the datasets the model runs. A pooled draw is the mean of the datasets' independent draws.
* **R1 bootstrap (primary):** Run 3's pigeonhole bootstrap with the 3 instruction paraphrases held **fixed** as a stratum (`R1_PARA_RANDOM = False`). Each draw resamples the 5 stimuli (shared across datasets) and the classes within each dataset. Each item keeps its assigned paraphrase (position mod 3), so every paraphrase carries one third of the items. The statistic is θ*_d = Σ_i w_i Σ_{s∈S_i} W_s y_is / Σ_i w_i Σ_{s∈S_i} W_s, which equals Run 3's estimator when every stimulus is shown. **Secondary:** the same test also resampling the paraphrases (Run 3's rule, `R1_paraphrase_random` in the output).
  * Why fixed: the primary question is whether the confirmed R1 holds on another model for these instruction texts. Generalisation over paraphrases was tested on Jev in Run 3 and is reported here as a secondary result. A model that passes only under fixed paraphrases is worded accordingly (Section 10).
* **Draws:** 20,000 for the family, 10,000 for secondary analyses.
* **Complete cases:** an item enters a cell only if every request of the cell was answered.

## 5. Hypotheses, families and the cross-model rule

For each model m:

* **R1_m.** p_L = max(P(d* ≤ −margin), P(d* ≥ +margin)) for lever L ∈ {persona, politeness}, and p = max over the two levers. The margin is ±2 at the standard and full tiers. At the minimal tier it is ±3, as a go/no-go screen that is never reported as the paper's ±2 claim.
* **R2a_m.** Pooled hit(kNN-20) − hit(bare). p = P(d* ≤ 0).
* **R2b_m.** Pooled hit(k = 3) − hit(k = 0) on feasible items. p = P(d* ≥ 0).
* **R2c_m.** Pooled hit(ids + definitions) − hit(ids). p = P(d* ≤ +0.10).
* **Family: one Holm family per model** (4 tests, α = 0.05). This matches the per-model wording ("replicates on <model>"), and adding a model does not cost the others power. As a sensitivity check, Holm across every model's tests is also reported (`p_holm_all_models`).
* **Decisions** (Holm-adjusted, within the model):
  * R1: **equivalent** if rejected. Otherwise **not equivalent** if either lever's 90% interval lies wholly outside the margin, else **inconclusive**.
  * R2a and R2c: **confirmed** or **not confirmed**.
  * R2b: **confirmed (harm)** or **not confirmed**.
* **Qualifier:** "not consistent across datasets" when a dataset's own point estimate lies on the wrong side.
* **Jev 1.13 reference.** For every test, Jev 1.13's estimate on the same items and datasets is reported. The interaction (model − Jev 1.13, paired by item) is a secondary estimate.
* **Cross-model rule ("transfers"). This rule was set on 2026-11-09, before any Run 5 call to any model.** The 7 non-Jev models of the final bundle count: Decider, Decider Flash, OpenAI Decisions, Microsoft-Decision-1, d1-ultra, Kev-4B and Solar Decide. Jev 1.14 is the version anchor and is reported separately.
  * A claim **transfers** if its test is confirmed (R1: equivalent) on **at least 5 of the 7** models, and no model shows a confirmed opposite effect. For R2 an opposite effect is a 90% interval wholly on the wrong side; for R1 it is "not equivalent".
  * The threshold is ⌈2N/3⌉ of the frozen model list. `--write-requests` writes N = 7 and the threshold 5 into `run5_requests.json`, which the freeze hashes, and `--analyze` reads them from there.
  * It **partially transfers** if it is confirmed on 1 to 4 models, or if it reaches 5 while some model is opposite.
  * Otherwise it **does not transfer**.
  * The count of models whose point estimate lies on Jev's side is also reported.
  * A model dropped at its pilot leaves N unchanged and counts as not confirmed. Dropping a model never makes a claim easier to pass.

## 6. Planning and power

**Planning rule** (as in Runs 1-3). R2 effects are Jev 1.13's estimate on the same items, shrunk by 50%. For R2c the distance is that half minus 10 points. R1 uses Jev 1.13's 5-stimulus lever estimates (persona −0.37, politeness −0.05) with the tier's own bootstrap SE. Power is computed at α/4 (the Bonferroni bound for a 4-test family) and at α/2 (R2b and R2c reject with power ≈ 1, after which Holm tests the other two at ≥ α/2). The SEs assume the model's item-level variability matches Jev's. Values from `--dry` and `r1_power.py` on 2026-11-09:

| Tier | R2a retrieval (Jev +8.0) | R2b wrong labels (Jev −60.6) | R2c rescue (Jev +81) | R1 IUT, paraphrases fixed (**primary**) | R1 IUT, paraphrases resampled (secondary) |
|---|---|---|---|---|---|
| minimal (±3, S = 1) | 0.78 / 0.85 | 1.00 | 1.00 | 0.64 / 0.74 | ≈ 0.37 / 0.49 |
| standard (±2, S = 5) | 0.74 / 0.83 | 1.00 | 1.00 | **0.82 / 0.89** | 0.50 / 0.62 |
| full (±2, S = 5) | 0.74 / 0.83 | 1.00 | 1.00 | 0.82 / 0.89 | 0.50 / 0.62 |

**R1 decision (author, 2026-11-09, option A).** The design notes put R1 at 0.79 for 2 rotated stimuli, but they did not model the paraphrase factor. Under Run 3's rule (paraphrases resampled), 2 rotated stimuli at ±2 had a planning power of 0.05 / 0.26. The standard tier therefore shows all 5 stimuli to every item, and the primary bootstrap holds the paraphrases fixed. The cost is about +$1.25 for the bundle (Section 9).

## 7. Secondary analyses (pre-specified; no multiplicity correction)

* 5 per class (standard and full tiers), definitions non-inferiority (full tier), and dose steps k = 1 and k = 2 (standard and full tiers), with 90% intervals and raw p.
* R2a, R2b and R2c under each paraphrase alone (when two are run).
* All four family tests with near-duplicate-group clusters, and R1 with the paraphrases resampled (Run 3's rule).
* Interaction with Jev 1.13 for persona, politeness, retrieval, wrong labels and definitions.
* Imported local models (Kev, Laya) and luna-logprob: every test, labelled exploratory. They are not in the cross-model count.

## 8. Descriptive

Per model and retrieval dataset:

* bare and kNN-20 accuracy;
* argmax agreement with Jev 1.13 on bare requests;
* billed input tokens per request, and their ratio to Jev 1.13's;
* the returned model ids;
* failures, refusals, the OpenAI missing-option count;
* the pilot's token and price ratios;
* $ per 1,000 decisions.

## 9. Budget

**Estimator.** Each new request is priced with Jev 1.13's billed input tokens for the byte-identical request, with a floor of the request JSON's characters / 3.6. This is exact for Jev 1.14. For other vendors it stands in for their tokenizer and wrapper, and the pilot measures the real ratio. OpenAI's cached-input discount is ignored. Output is free for every model in the bundle. `--dry --all-tiers`, 2026-11-09, cache read-only:

| Model | Price per 1M in | Minimal: requests, tokens, $ | Standard: requests, tokens, $ | Bundle tier | Cap (1.5×) |
|---|---|---|---|---|---|
| jev-1.14 | $0.042 | 6,661 new (1,139 cached), 5.29M, **$0.222** | 24,058, 18.86M, $0.792 | minimal | $0.333 |
| decider | $0.02 | 7,800, 5.98M, $0.120 | 26,384, 20.38M, **$0.408** | standard | $0.611 |
| decider-flash | $0.01 | 7,800, 5.98M, $0.060 | 26,384, 20.38M, **$0.204** | standard | $0.306 |
| luna-decisions | $0.10 | 7,800, 5.99M, $0.599 | 26,384, 20.40M, **$2.040** | standard | $3.059 |
| ms-decision-1 | $0.042 | 7,800, 5.98M, $0.251 | 26,384, 20.38M, **$0.856** | standard | $1.284 |
| d1-ultra | $0.042 | 7,800, 5.98M, $0.251 | 26,384, 20.38M, **$0.856** | standard | $1.284 |
| kev-4b | $0.042 | 7,800, 5.98M, $0.251 | 26,384, 20.38M, **$0.856** | standard | $1.284 |
| solar-decide | $0.05 | 7,800, 5.98M, $0.299 | 26,384, 20.38M, **$1.019** | standard | $1.528 |
| **recommended bundle (final, 7 + Jev 1.14)** | | | | | **$6.460** estimated; caps sum to $9.690; at +40% tokens $9.04 |

* The standard tier includes R1 with all 5 stimuli (option A).
* The four OpenRouter models (Microsoft-Decision-1, d1-ultra, Kev-4B, Solar Decide) are estimated at $3.587, with caps of $5.380. That fits under the $8 OpenRouter-wide cap and the account's $20 of credit.
* Their prices were confirmed on 2026-11-09 against OpenRouter's decisions catalogue.
* Solar's one probe billed 359 input tokens for a request that Jev bills at about 300. The pilot measures the real ratio.
* The paired Jev 1.13 comparison costs $0.
* The project's $137 freeze and $150 hard stop still apply. The ledger stood at about $34.5 before Run 4.

## 10. Wording rules

| Outcome | Wording |
|---|---|
| R1 equivalent | "On <model>, persona and politeness prefixes each changed accuracy by less than 2 points (persona X [CI], politeness Y [CI]; 5 stimuli per lever resampled, the 3 instruction paraphrases fixed, class-clustered; confirmed in Run 5, internal pre-registration)." Add "and also with the paraphrases resampled" only if the secondary analysis also lies within ±2. |
| R1 at the minimal tier | "... within ±3 points (a screen, not the ±2 claim)". |
| R1 inconclusive / not equivalent | "On <model>, phrasing was not shown equivalent within ±2 (X [CI])." |
| R2 confirmed | "Retrieved examples raised <model>'s accuracy by X [CI] (Jev 1.13 on the same items: Y)"; likewise for wrong labels and definitions. |
| Cross-model | "The claim transferred to k of 7 other decision models (rule fixed before any Run 5 call: at least 5, none opposite)", or "partially" / "did not". |
| Any secondary | Estimates with intervals, never "confirmed". |
| Any | Never "no effect" for a test that was not confirmed. |

## 11. Exclusions, validity and deviations

* **Exclusions, fixed in advance:** datasets above a model's options limit; R2b items without 3 gold-labelled shown examples (counted). No item is dropped after its outputs are seen.
* **Protocol failures,** which are reported, never silently re-run:
  * the manifest or a request digest does not verify;
  * Jev 1.13 coverage is below 98% in a cell;
  * a returned model id differs from the pin;
  * a pilot failure, or Perplexity grounding detected;
  * fewer than 98% complete items in a cell after one re-send of the failed requests;
  * spend above a cap.
* **Deviations** are tabulated with their reason and their effect on each test (for example a model dropped at its pilot).

## 12. Commands

```
# before the freeze (no API call)
python -m jev_prompt_lab.stages.run5_crossmodel --dry --bundle recommended --all-tiers --write-requests
python -m jev_prompt_lab.stages.run5_crossmodel --mock --items 60 --bundle recommended --out-dir <scratch>
python scripts/check_keys_run5.py --bundle recommended                 # free
python scripts/check_keys_run5.py --bundle recommended --paid-probe    # < $0.001, only once approved
# freeze (local), then launch every vendor in parallel (models of one vendor in turn, each with its own 1.5x cap)
python scripts/freeze_manifest_run5.py
bash scripts/run_run5.sh --plan          # prints the plan and checks; launches nothing
bash scripts/run_run5.sh                 # PAID
# local clones, after the freeze
python -m jev_prompt_lab.stages.run5_crossmodel --export-requests run5_standard.jsonl --tier standard
python -m jev_prompt_lab.stages.run5_crossmodel --import-results kev kev_results.jsonl --tier standard
```

Use the project venv's `python` and set `PYTHONIOENCODING=utf-8`. `run_run5.sh` refuses to start while another stage is live, because the ledger is shared (Run 4 was live on 2026-11-09).
