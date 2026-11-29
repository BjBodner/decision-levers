# Reproducing the paper

This folder is the reproducibility package for **Rules of Thumb for Decision Models: What Makes Performance Better
(or Worse)** (paper v29). It holds the research code that ran all ten planned runs and the development screen, every
analysis plan and freeze manifest, the analysis and figure scripts, the aggregate result tables and the exact version
of every model used. With your own API keys, the code re-runs every experiment.

The folder mirrors the root of the research project, so every path in the paper's Appendices K, L and Y (for example
`src/jev_prompt_lab/stages/run8.py` or `registry_post/freeze/manifest_run8_20261110T175228Z.json`) is a path under
`reproduce/`.

## What is here, and what is not

| Included | Where |
|---|---|
| Research package `jev_prompt_lab` (backends, request builders, datasets loaders, every run stage, analyses) | `src/jev_prompt_lab/`, `pyproject.toml` |
| Code that generated, labelled and validated the four private synthetic datasets of Runs 9 and 10, with its prompt templates (the generation briefs are withheld; see below) | `src/jev_prompt_lab/stages/run9_generate.py` (generation, de-duplication, blind validation, majority labelling) |
| Launch and freeze scripts | `scripts/` (`run_run3.sh` to `run_run8.sh`, `launch_run5.py`, `launch_run8.py`, `freeze_manifest*.py`, `setup_keys.ps1`) |
| Analysis plans (pre-registrations) | `reports/preregistration*.md`; Run 9's design note `reports/run9/design.md` (private example items, label definitions, briefs and glossaries removed) |
| Run plans, frozen item-id lists and SHA-256 manifests | `registry/`, `registry_post/` |
| Analysis and figure scripts (post-hoc re-analyses `analysis_r*.py`, `plot_*.py`, `build_visuals_data_v5.py`, `run10_paper_numbers.py`, open-weight pilot code) | `experiments/` |
| Aggregate result tables: one row per test, arm, dataset or model, no per-item rows and no item text (163 files, 3.5 MB) | `experiments/results/`, plus the numbers behind each figure in `experiments/figures/**/*_values.csv` |
| Where each paper number comes from | `reports/run9/paper_v29_numbers.md` and `reports/run10/paper_v29_numbers.md` (the final paper's sources; the earlier `paper_v22_numbers.md` and `paper_v24_numbers.md` are kept), `reports/run*/open_vs_closed.md` |
| Unit tests (mock backend, no network, no key) | `tests/` |
| A check of the paper's headline numbers against the tables | `check_paper_numbers.py` |

Not included, on purpose:

* **No per-item model outputs and no caches.** The response cache (`cache.sqlite`, about 6.6 GB), embedding caches and
  per-item result files (`*_items.csv`, work pickles) are not released. Re-running the code with your own keys
  rebuilds them.
* **No dataset texts.** The loaders fetch the public datasets from Hugging Face (ids in Appendix K). The worked
  example in `../examples/real_payloads/` is the only request text in this repository.
* **The four private datasets stay private.** KitchenOps-80, OpsDeck-24, ScotLease-25 and BeamDesk-14 (Runs 9 and
  10) are kept unseen by any model or reader on purpose. Only SHA-256 hashes of their files are published
  (`closed_items_sha256` and the per-dataset `item_ids_sha256` / `texts_sha256` in `registry_post/run9/run9_manifest.json`
  and `registry_post/run10/run10_manifest.json`). No item text, example file, spot-check sheet or anything under
  `experiments/run9_closed/` is in this package. Re-running Runs 9 and 10 therefore needs freshly generated private
  sets (below); results on them will differ from the paper's, as any fresh sample would.
* **The generation briefs are withheld.** The generator code is published, but `stages/run9_specs.py` (the four
  datasets' label definitions, private generation briefs, glossaries and personas) is not: the generators copied some
  of its wording into the items, so publishing it would publish parts of the private items. The blind one-line
  definitions of Run 9 (`registry_post/run9/run9_blind_definitions.json`, written by Mistral Large from the label names
  only) stay: none of their wording occurs in any private item.
* **No keys.** Nothing here contains an API key. Keys go in `reproduce/.env` (git-ignored; template `.env.example`).

## Free checks (no key, no network, minutes on a laptop)

**1. The paper's numbers against the tables.** Standard library only:

```bash
python reproduce/check_paper_numbers.py
```

It compares 300 numbers as printed in the paper (abstract, Tables 4 and 5, Figure 1(b), Figure 3, Table 6 and the
Run 10 leakage verdicts) with the aggregate tables, rounded as the paper rounds them (halves away from zero).
Current result against the final `paper_v29.md`: **300 PASS, 0 FAIL**. It checks that the paper quotes its tables;
re-computing the statistics needs the per-item outputs, which are not released. The Run 9 tables are the complete
analysis of 2026-11-12, after the relaunch that finished the private sets.

**2. The code with the mock backend.**

```bash
cd reproduce
python -m venv .venv && . .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev,data]"
pytest -q                                              # 238 passed, 1 skipped; no key, no network
```

Several stages (`gate2`, `run5_crossmodel`, `run8`) also have a free `--mock` mode (mock backend, pseudo labels, a separate `cache_mock.sqlite`) and a
`--dry` mode that builds every request and prints the cost estimate without sending anything, for example
`python -m jev_prompt_lab.stages.run5_crossmodel --mock --items 40 --out-dir /tmp/r5`. `--dry` and `--mock` download
the public datasets on first use.

**3. The freeze manifests.**

```bash
python -I scripts/freeze_manifest_run3.py --verify     # likewise freeze_manifest.py, _gate2, _run4 ... _run8
```

On this package: the manifests of Runs 1 to 4, 6 and 7 verify (the Run 7 manifest includes
`experiments/results/run7_planning.json`, shipped for that reason). Runs 5 and 8 report one changed file,
`src/jev_prompt_lab/model_registry.py`, which was extended on 2026-11-11, after both runs, with the `jev-1.14-or` entry
for Run 10 (the same result as in the original project). The Run 9 and Run 10 manifests hash the private item files,
so they cannot be verified without them. Pre-registrations are hashed in canonical form (LF line endings, the
`MANIFEST_SHA256:` line replaced by `MANIFEST_SHA256: <filled at freeze>`); the freeze scripts do this.
`.gitattributes` keeps every file in `reproduce/` byte for byte, so the hashes hold after a clone on any platform.

## Re-running the study with your own keys (paid)

The original study spent **$95.26** by its spend ledger: $64.01 for the development screen and Runs 1 to 8, $5.87
to generate and label the private sets, $5.85 for Run 9 on Jev 1.13 and $19.53 for Run 10. Per run, from Appendix K
and the ledger:

| Run | Models | Stage (`python -m jev_prompt_lab.stages.<stage>`) | Launcher | Original cost |
|---|---|---|---|---|
| Development screen (about 60 techniques) and its follow-up rounds | Jev 1.13 (some arms 1.14) | `s0`, `s0b_confusion`, `s1_screen` and the round stages (`jpl`, `cli.py`; `scripts/run_round*.sh`) | - | $25.20 (the rest of the $64.01) |
| 1 (Gate) | Jev 1.13 | `gate` | - | $4.26 |
| 2 | Jev 1.13 | `gate2` | `scripts/run_gate2.sh` | $1.63 |
| 3 | Jev 1.13; Jev 1.14 block | `run3` | `scripts/run_run3.sh [--with-v14]` | $2.80 + $0.62 |
| 4 | Jev 1.13 | `run4` | `scripts/run_run4.sh` | $4.19 |
| 5 | 7 other decision models + Jev 1.14 | `run5_crossmodel` | `scripts/run_run5.sh`, `launch_run5.py` | $2.98 |
| 6 | Jev 1.13 | `run6` | `scripts/run_run6.sh` | $0.95 |
| 7 | Jev 1.13 | `run7` | `scripts/run_run7.sh` | $3.57 |
| 8 | Jev 1.13, 6 other decision models, chat model | `run8` | `scripts/run_run8.sh`, `launch_run8.py` | $17.81 |
| 9 (private sets: generate, label, blind definitions) | Claude Haiku 5.5, Gemini 3.1 Flash-Lite, Mistral Large (OpenRouter) | `run9_generate` | - | $5.87 |
| 9 (techniques) | Jev 1.13 | `run9` | - | $5.85 |
| 10 | 6 other decision models + Jev 1.14 (via OpenRouter) | `run10` | - | $19.53 |

Each run stage has the same shape: `--dry` (no call: builds every request, checks the manifests, prints the cost),
`--live` (paid: refuses unless its freeze manifest verifies and the estimate is under `--max-usd` / `--cap`), and
`--analyze` (reads the cache only and writes `experiments/results/<run>_*.csv`). The launch scripts run the order the
paper used: ledger read, manifest checks, live send, analysis. They call the interpreter set on their `PY=` line, the author's venv path
(`$HOME/.jev-prompt-lab/venv/Scripts/python.exe`); edit it to point at yours. The cache and spend
ledger live in `~/.jev-prompt-lab/data/` (override with `JPL_DATA_DIR`); `JPL_SPEND_CEILING_USD` caps a session.

Keys (`.env.example`, or `scripts/setup_keys.ps1`, which prompts without echo): `TYPESAFE_API_KEY` (Jev),
`PERPLEXITY_API_KEY` (Decider, Decider Flash), `OPENAI_API_KEY` (OpenAI Decisions, chat model), `OPENROUTER_API_KEY`
(Microsoft-Decision-1, d1-ultra, Kev-4B, Solar Decide, Jev 1.14 in Run 10, and the Run 9 generators and validator).

**What will differ.**

* **Models may have changed.** Every model is pinned where its provider allows it (table below), and the backends
  refuse a response that reports another model id. Perplexity's Decider models have no dated snapshot (the API echoes
  the name sent), OpenAI's gpt-6-luna has one snapshot, and OpenRouter's dated slugs may be retired. A retired or
  silently updated model gives different numbers; Jev 1.14 alone moved a wrong-label effect by 3.7 points.
* **Jev is not bit-for-bit deterministic** (Section 2.2): repeated identical requests kept the same top option for 96.8
  to 100% of requests.
* **"Fresh" item selection uses the original cache.** Runs 2 to 4 and 8 chose items that had never been sent, by
  scanning the original cache's observation log. Those frozen choices are in `registry_post/*/…_items.json` (ids and
  digests) and the stages check them; with your own empty cache, the never-sent scans will see nothing and may pick
  differently, so read each stage's docstring before a live run.
* **Runs 9 and 10 need new private sets.** Write your own `src/jev_prompt_lab/stages/run9_specs.py` (its required
  structure is documented at the top of `run9_generate.py`; without it the generator stops with a message), generate
  the sets with the shipped generator, then point Runs 9 and 10 at them:

  ```bash
  python -m jev_prompt_lab.stages.run9_generate --check-specs      # no API call
  python -m jev_prompt_lab.stages.run9_generate --plan             # item counts and cost estimate; no call
  python -m jev_prompt_lab.stages.run9_generate --probe            # one tiny call per model (cents)
  python -m jev_prompt_lab.stages.run9_generate --pilot --cap 1.00
  python -m jev_prompt_lab.stages.run9_generate --full --approved-by-author --cap <usd>
  python -m jev_prompt_lab.stages.run9 --dry                       # then --live, --analyze
  python -m jev_prompt_lab.stages.run10 --dry                      # then --live, --analyze
  ```

  The generator writes under `experiments/run9_closed/` (git-ignored here). Keep that folder private if you want
  your sets to stay unseen: the leakage firewall is described in `reports/run9/design.md` Section 4.6. Your sets'
  hashes will not match the published ones, so `run9 --dry` writes a new manifest rather than verifying the old one.

## Model versions

Every model that produced an output used in any experiment, with the exact identifier sent, the identifier the
provider returned (where it returns one), the dates of use and the source of each row. Dates are UTC, from the
spend ledger (the project notes date some of them by local time, so a few appear one day earlier there) and the response cache (`~/.jev-prompt-lab/data/cache.sqlite`, tables `spend` and `responses`, read
read-only on 2026-11-28; neither is in this package). "Returned" is the `model_ret` field of the cached responses (for OpenRouter it is
`<canonical slug>|<serving provider>`). Spend is the ledger total for that model over the whole study (all runs and the
development screen): $95.26 in all ($64.01 for Runs 1 to 8 and the screen, $11.72 for Run 9 including generation,
$19.53 for Run 10).

### Decision models (typed APIs)

| Model (paper name) | Identifier sent | Returned / pinned | Endpoint | Used in | Dates (UTC) | Spend | Source |
|---|---|---|---|---|---|---|---|
| Jev 1.13 (TypeSafe) | `jev-1.13.0` | `jev-1.13.0` (checked on every response) | `https://api.typesafe.ai/v1/systemone` | development screen, Runs 1 to 4, 6 to 9 (reference model of Runs 5, 8, 10) | 2026-11-08 to 2026-11-12 | $56.55 | `src/jev_prompt_lab/config.py` (`ModelSpec("jev-1.13", "typesafe", "jev-1.13.0")`); `model_registry.py`; cache `responses.model_ret`; paper Appendix K |
| Jev 1.14 (TypeSafe) | `jev-1.14.0` | `jev-1.14.0` (checked on every response) | `https://api.typesafe.ai/v1/systemone` | screen arms (not used in the paper), Run 3 secondary block, Run 5 | 2026-11-08 to 2026-11-10 | $1.39 | `config.py`; `model_registry.py` ("pinned jev-1.14.0"); cache |
| Jev 1.14 (via OpenRouter, Run 10) | `typesafe/jev-1.14` | pinned and returned `typesafe/jev-1.14-20261014`, provider TypeSafe | `https://openrouter.ai/api/v1/systemone` | Run 10 (TypeSafe's API was down) | 2026-11-11 | $4.74 | `model_registry.py` entry `jev-1.14-or`; `registry_post/run10/run10_manifest.json`; cache |
| Perplexity Decider v1.2 | `pplx-decider-v1.2` | `pplx-decider-v1.2` (the API echoes the name sent; no dated snapshot exists, so a silent update cannot be detected) | `https://api.perplexity.ai/v1/decisions` | Runs 5, 8, 10 | 2026-11-10 to 2026-11-11 | $2.13 | `model_registry.py` entry `decider`; `backends/perplexity.py`; cache |
| Perplexity Decider Flash (v1.2) | `pplx-decider-flash-v1.2` | `pplx-decider-flash-v1.2` (echoed, as above) | `https://api.perplexity.ai/v1/decisions` | Runs 5, 8, 10 | 2026-11-10 to 2026-11-11 | $1.07 | `model_registry.py` entry `decider-flash`; cache |
| OpenAI Decisions (gpt-6-luna) | `gpt-6-luna` on the Decisions endpoint | `gpt-6-luna` (the only snapshot; the response model must start with the id sent) | OpenAI Decisions API (`backends/openai_decisions.py`) | Runs 5, 8, 10 | 2026-11-10 to 2026-11-11 | $10.69 | `model_registry.py` entry `luna-decisions` (cache id `gpt-6-luna#decisions`); cache |
| Microsoft-Decision-1 | `microsoft/microsoft-decision-1` | pinned and returned `microsoft/microsoft-decision-1-20261009`, provider Azure | `https://openrouter.ai/api/v1/systemone` | Runs 5, 8, 10 | 2026-11-10 to 2026-11-11 | $4.12 | `model_registry.py` entry `ms-decision-1`; cache |
| Liquid d1-ultra | `liquid/d1-ultra` | pinned and returned `liquid/d1-ultra-20261015`, provider Liquid | `https://openrouter.ai/api/v1/systemone` | Runs 5, 8, 10 | 2026-11-10 to 2026-11-11 | $3.74 | `model_registry.py` entry `d1-ultra`; cache |
| Kev-4B (open-weights Jev clone, Apache-2.0) | `jaredpalmer/kev-4b` | pinned and returned `jaredpalmer/kev-4b-20260924`; served by Phala in Runs 5 and 8 (2026-11-10) and by SiliconFlow in Run 10 (2026-11-11) | `https://openrouter.ai/api/v1/systemone` | Runs 5, 8, 10 | 2026-11-10 to 2026-11-11 | $3.83 | `model_registry.py` entry `kev-4b`; cache (`model_ret` provider suffix) |
| Upstage Solar Decide (dropped) | `upstage/solar-decide` | pinned and returned `upstage/solar-decide-20260928`, provider Upstage; 3 responses cached, 17 of 20 pilot requests failed with HTTP 422 | `https://openrouter.ai/api/v1/systemone` | Run 5 pilot only; left out of Runs 8 and 10 | 2026-11-10 | $0.0001 | `model_registry.py` entry `solar-decide`; `experiments/results/run5_launch_summary.json`; cache |

Registered but never used for a result: Cloudflare Clef-flash (`cloudflare/clef-flash`, failed its probe with HTTP 400
`unsupported_api`), Inception Mercury Decide (`inception/mercury-decide-20260930`, not in OpenRouter's decisions
catalogue), Nace.AI Drex v2.0 (`nace-ai/drex-v2.0-20261009`, fallback not needed) and Cloudflare Clef (full bundle
only). No response of theirs is cached. Source: `model_registry.py`.

### Chat model read through log-probabilities

| Model | Identifier sent | Returned | Settings | Used in | Dates (UTC) | Spend | Source |
|---|---|---|---|---|---|---|---|
| OpenAI gpt-6-luna (chat completions) | `gpt-6-luna` | `gpt-6-luna` | options as letters; `max_completion_tokens` per Run 8 addendum 3, `temperature` 0, `seed` 0, `logprobs` true, `top_logprobs` 5, `reasoning_effort` "none" (cache id `gpt-6-luna#chat-lp5-none`) | Run 8 (MetaTool only) | 2026-11-10 | $1.13 | `backends/openai_logprob.py`; `stages/run8.py` (`_chat_backend_cls`, `_entry`); `model_registry.py` entry `luna-logprob`; cache |

### Language models that wrote or labelled data (Run 9 private datasets and blind definitions)

All through OpenRouter chat completions with `provider.data_collection = "deny"`.

| Role | Identifier sent | Returned | Settings | Dates (UTC) | Spend | Source |
|---|---|---|---|---|---|---|
| Generator A (items of the four private datasets) | `anthropic/claude-haiku-5.5` (Claude Haiku 5.5) | `anthropic/claude-haiku-5.5`, canonical `anthropic/claude-haiku-5.5-20261007` per the OpenRouter catalogue (`reports/run9/design.md` Section 4.1), on all 12,346 of its items in the private item file | reasoning disabled (`reasoning: {enabled: false}`), default temperature | pilot and full generation, 2026-11-11 03:59 to 05:56 | $0.87 | `src/jev_prompt_lab/stages/run9_generate.py` (`MODELS["A"]`); `gen_model` / `gen_returned` fields of the private item file (read for ids only); spend ledger alias `gen:anthropic/claude-haiku-5.5` |
| Generator B (items of the four private datasets) | `google/gemini-3.1-flash-lite` (Gemini 3.1 Flash-Lite) | `google/gemini-3.1-flash-lite`, canonical `google/gemini-3.1-flash-lite-20260507` per the catalogue (design note Section 4.1), on all 12,419 of its items in the private item file | `temperature` 1.0, reasoning effort "minimal" | 2026-11-11 03:59 to 05:56 | $1.51 | `run9_generate.py` (`MODELS["B"]`); private item file metadata; ledger alias `gen:google/gemini-3.1-flash-lite` |
| Validator V (blind label for every item; third family) | `mistralai/mistral-large-2512` (Mistral Large) | not stored per item | `temperature` 0.0 | 2026-11-11 03:59 to 05:56 | $3.47 | `run9_generate.py` (`MODELS["V"]`); ledger alias `gen:mistralai/mistral-large-2512` (stages `RUN9_GEN_PILOT`, `RUN9_GEN`) |
| Blind one-line definitions for Run 9 (CLINC150 validation split and three private sets; label names only) | `mistralai/mistral-large-2512` | not stored | at most 18 words, no other label's name | 2026-11-11 04:17 to 04:22 (file dated 2026-11-10, local) | $0.020 in the ledger (stage `RUN9_DEFS`; the file records $0.011 for the kept answers) | `registry_post/run9/run9_blind_definitions.json` (`_meta`); ledger stage `RUN9_DEFS` |
| Tie-breaker C (only where V disagreed with the intended label) | the other generator family (A or B above) | as above | as above | as above | in the generator rows | `run9_generate.py` docstring ("Label rule") |

Text written with Claude models through Claude Code; the exact model versions were not recorded:
the development screen's option components (`registry/datasets/option_components.json`), the Banking77 blind
definitions and MetaTool paraphrased definitions (`registry_post/datasets/b77full_blind_defs.json`,
`metatool_paraphrased_defs.json`, 2026-11-08), the five persona and five politeness prefixes
(`registry_post/datasets/phrasing_levers_r10.json`, 2026-11-08), Run 3's blind definitions and new instruction
paraphrases (`registry_post/run3/run3_definitions.json`, `run3_stimuli.json`, 2026-11-09), the "generated
descriptions" of the screen (`datasets/b77_text.py`) and the author red-team attack paragraphs
(`stages/adaptive.py`), and the Run 9 label sets, definitions and generation briefs (`stages/run9_specs.py`, withheld from the public package; `reports/run9/design.md` Section 4.1).

### Local models (no API)

| Model | Identifier | Revision | Used for | Source |
|---|---|---|---|---|
| bge-small embeddings | `BAAI/bge-small-en-v1.5` through fastembed 0.9.1 (ONNX export `Qdrant/bge-small-en-v1.5-onnx-Q`) | fastembed cache snapshot `aa8f8b060edb00e03bfdd08813a2949946c8ba55`; the Hugging Face repo snapshot in the local cache is `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` (not pinned in code) | dense retrieval (cosine, top 20), the fixed vote, the logistic regression, nearest centroid; Run 9 near-duplicate checks | `stages/r8_retrieval.py` (`EMB_MODEL`); paper Appendix K; local caches |
| MiniLM classifier | `sentence-transformers/all-MiniLM-L6-v2`, fine-tuned for at most 5 epochs (also the SetFit baseline) | local cache snapshot `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` (not pinned in code) | the fine-tuned local classifier; SetFit comparator | `experiments/analysis_r11.py`, `analysis_r12.py`, `analysis_r9_baselines.py` |
| TF-IDF retriever, logistic regression, nearest centroid, nearest-neighbour vote | scikit-learn 1.9.1 (TF-IDF word 1-2-grams, sublinear tf; LR with C chosen from {0.1, 1, 10, 100, 1000}) | no weights | retrieval and the local models of Section 5 | `stages/run4.py` (`lr_fit`, `centroid_fit`, `vote_fit`); paper Appendix K; manifests' `env` block |

### Open-weight models of the scoping pilot (Appendix H; CPU, no API)

| Model | Identifier | Revision | Source |
|---|---|---|---|
| Qwen2.5-0.5B-Instruct | `Qwen/Qwen2.5-0.5B-Instruct` | local cache snapshot `7ae557604adf67be50417f59c2c2f167def9a775` | `experiments/llm_replication/llm_score.py` |
| Qwen2.5-1.5B-Instruct | `Qwen/Qwen2.5-1.5B-Instruct` | local cache snapshot `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` | `experiments/llm_replication/llm_score.py` |
| Kev-0.8B | `jaredpalmer/kev-0.8b` on base `Qwen/Qwen3.5-0.8B-Base` | pinned `bf75a6a8848ea6960ff2ed108d9ed44c2941174f`; base pinned `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68` | `experiments/clones/download.py` (`PINS`) |
| Laya | `convaiinnovations/laya` | pinned `85cc74ddae6109077ebe2853a9b3077fb6606a78` | `experiments/clones/download.py` |
| OpenJev-1.7B | `alanhuangya/OpenJev-1.7B` | pinned `7418ae8b6e3b6a6507a8a58729ae491cd1c732d9` | `experiments/clones/download.py` |

Software: Python 3.12.10, numpy 2.5.4, pandas 3.1.1, scikit-learn 1.9.1, scipy 1.18.1, datasets 5.1.0, fastembed
0.9.1, httpx 0.28.1 (the `env` block of every freeze manifest).

## Licences

Code: Apache-2.0, as the rest of this repository. Dataset licences are listed in the paper's Appendix K; no dataset
text is redistributed here.
