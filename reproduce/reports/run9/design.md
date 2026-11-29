# Run 9 design: closed, held-out synthetic datasets as a leakage check, and names vs descriptions

Date: 2026-11-10. Status: designed, piloted, and (after the author's pre-approval, relayed by the coordinator) generated and run on Jev 1.13 with an 8-technique starter battery. Results: `reports/run9/open_vs_closed.md`, `reports/run9/progress.md`, `experiments/findings.md` §36. Pre-registration: `reports/preregistration_run9.md`. Code: `src/jev_prompt_lab/stages/run9_specs.py` (label sets), `run9_generate.py` (generation and QC), `run9.py` (Jev requests, sending, progress), `run9_analysis.py` (tables and figures).

**Why.** The paper's datasets are public, so vendors may have trained on them: the items, the label names, or both. If they did, the measured effects could be inflated (a model that "knows" the answer moves less, or differently, with prompt evidence), or they could be specific to memorised benchmarks. Closed datasets that no model can have seen, with the same structure but new domains and jargon, test that.

---

## 1. Inventory of the open datasets

These numbers were measured from the project's own loaders (dev namespaces, offline Hugging Face cache) and from the response cache and ledger. Text lengths are pool and dev texts after the loaders' caps.

| Dataset (loader) | Classes | Text length: chars median [p10, p90]; words median | Test items used (run) | Pool used | Structure | Techniques measured on it |
|---|---|---|---|---|---|---|
| Banking77 (`prod.b77_subset`, `gate.build_b77full`) | 77 intents | 46 [29, 100]; 9 | 2,975 (Run 1); test split exhausted | ≤ 100 per class (min 34), 7,404 | short single-intent banking queries | wrappers, retrieval, shares, definitions, wrong labels, prompt vs vote (Run 1); Run 5 vendors on re-used items |
| CLINC150 (`run8.clinc_dev`, `build_clinc_v`) | 150 intents (10 domains) | 38 [22, 60]; 8 | 4,443 (Run 1); 1,500 validation items for Jev, 600 for vendors, 400 for wrappers (Run 8) | 100 per class (the whole in-scope train split) | short assistant requests | Run 8: pool noise 10/30/50%, audit, one rival (X3), retrieval, label budget 5/20/100, baselines, capitals, packed questions, persona and politeness, placement, latency |
| MASSIVE en (`prod_ext.massive`) | 60 intents | 32 [17, 56]; 6 | 1,200 (Run 3), 1,725 (Run 4); test split exhausted | ≤ 100 per class (min 4) | short voice-assistant utterances | wrappers (10 stimuli), wrong-label dose, blind definitions (Run 3); label budget, delete/relabel/one rival (Run 4); Run 5 vendors |
| Financial tweets (`prod.tweetfin`) | 20 topics | 95 [53, 182]; 15 | 3,922 (Run 1), 1,170 (Run 2) | 44 to 100 per class | short news tweets, natural imbalance | wrappers, retrieval, shares, cascade, local combination |
| CFPB complaints (`prod.cfpb`, `run8.build_cfpb2`) | 8 products | capped at 900 chars, most narratives reach the cap (Jev bare call 488 billed tokens) | 3,067 (Run 1), 1,406 (Run 2), 1,024 (Run 3), 2,000 time split (Run 4), 2,000 time split (Run 8) | 100 per class (dev); a natural 800-row 2023 pool (Run 8) | long consumer narratives, heavy skew | shares, time splits, stale shares, local combination, cascade |
| LEDGAR (`prod.ledgar`) | 25 clause types | 542 [188, 702]; 87 | 1,200 (Run 3), 1,500 (Run 4), 555 in scope for Jev and 400 for vendors (Run 8) | 100 per class | long contract clauses, heavy-tailed | wrappers, wrong-label dose, blind definitions (Run 3); label budget, X3 (Run 4); noise, X3, ids/definitions, label budget, baselines, shares, natural pool (Run 8) |
| ToxicChat (`prod.toxicchat`) | 2 | 63 [26, 583]; 11 | 4,932 (Run 1), 2,244 (Run 2) | 100 per class | user prompts, about 7% toxic | shares, cascade, recall |
| MetaTool (`prod_ext.metatool`) | 20 tools | 107 [52, 220]; 18 | 4,384 (Run 1), 1,200 (Run 3), 2,381 (Run 4), 399 (Run 8) | 73 to 100 per class | LLM-generated queries for named tools, with descriptions | own descriptions, ids, X3, noise, retrieval, wrappers, placement, chat model (Runs 1, 3, 4, 8) |

**Billed Jev 1.13 tokens per request**, from the Run 8 cache:

| Dataset | Bare call | kNN-20 | Noise arms | X3 arms | Ids + defs / names + defs | Placement (aeq, bn) |
|---|---|---|---|---|---|---|
| CLINC-V | 1,412 | 1,484 | 1,511 to 1,647 | about 1,550 | – | 5,600 to 7,000 |
| LEDGAR | 570 | 1,280 | about 1,780 | 1,170 | 1,095 / 1,072 | – |
| MetaTool | 474 | 682 | 720 to 930 | 815 | 1,102 / 1,092 | 2,240 to 2,950 |

**Ledger.** Before Run 9 the ledger stood at $64.0126 (cache.sqlite `spend`). Run 8's Jev 1.13 work cost $8.65 for 139,909 calls, about 1,472 billed tokens per call.

---

## 2. The four closed datasets

The specs are in `run9_specs.py` (withheld from the public package: the generators copied some of its wording into the private items). Every label has three texts, kept apart on purpose:
* a public **name**;
* a public one-line **definition**, used only in the definitions arm;
* a private generation **brief**, given to the generators only, so that items are not paraphrases of the definitions. (MetaTool's queries were generated from its own descriptions, which inflates its definitions gain; paper Section 4.1.)

| Key | Domain | Mirrors | Classes | Text target | Test | Pool |
|---|---|---|---|---|---|---|
| **KitchenOps-80** (`kitchen80`) | staff requests to a commercial-kitchen assistant: recipes, HACCP logs, technique, inventory, equipment, the pass, rota, guided cook mode | CLINC150 / Banking77 / MASSIVE (60 to 150 intents) | 80 snake_case intents, with kitchen jargon (`eighty_six`, `fire_course`, `blast_chiller_cycle`) | 2 to 28 words (35% 2–6, 45% 7–14, 20% 15–28); cap 300 chars | 1,000, balanced (12–13 per class) | 100 per class = 8,000 |
| **OpsDeck-24** (`opsdeck24`) | developer requests to an internal platform assistant at an invented retailer; 24 invented DevOps/backend tools | MetaTool (20 tools) | 24 two-word invented names (brand + function word: *Mossgate Queue*, *Tarrow Keyring*), each with a one-sentence catalogue description | 6 to 45 words; cap 600 chars | 1,000, Zipf 0.6 shares (21–142 per class) | 2,400 |
| **ScotLease-25** (`scotlease25`) | clauses of Scottish commercial leases under Scots law (**country-specific**) | LEDGAR (25 clause types) | 25 Title Case clause types, **jargon-heavy**: *Irritancy*, *Tacit Relocation*, *Ish And Entry*, *Warrandice*, *Landlord's Hypothec*, *Consent To Registration*, *Cautionary Obligation* | 30 to 120 words; cap 700 chars | 1,000, Zipf 0.8 shares (15–195) | 2,500 |
| **BeamDesk-14** (`beamdesk14`) | user support tickets at an invented synchrotron light source, routed to support teams (physics) | CFPB products (8) / tweet topics (20) | 14 Title Case team names with domain jargon (*Vacuum Systems*, *Beam Delivery Optics*, *Accelerator Operations*) | 40 to 150 words; cap 900 chars | 1,000, Zipf 1.0 shares (22–308) | 1,400 |

Full label sets with definitions, briefs and confusable neighbours are in `run9_specs.py` (withheld). Each label lists two confusable neighbours, which feed the near-miss batches and the validator's guide.

**Invented names.** Every dataset has a glossary of invented names (people, firms, places, products), and generators are told to use only those or generic words. The glossaries are withheld with the specs.

Real legal and physics terms stay, because they are the jargon being tested. Real brands, facilities, firms and court cases are excluded.

**Collision check of OpsDeck's tool names** (`run9_generate.py --check-names`, free GETs): see Section 10.

**Pool size: 100 per class, not 50.** Three reasons:
1. The arms must be byte-identical to Run 8's, and Run 8's kNN-20, noise and X3 arms are defined on the first 100 per class. Run 4's X3 rule uses `P100`.
2. The paper's label budget shows that the gain still grows from 20 to 100 per class (+3.6 at 20, +4.7 at 100, Run 8). A 50-per-class pool would therefore measure a different, slightly smaller retrieval effect, by about 0.5 to 1 point.
3. Generation is cheap: about $0.0003 per kept item.

50 per class would be enough for the qualitative questions (kNN-20 shows at most 3 per label from the top 20) and for the 5-per-class budget arm. It would not be enough for the identical-arm comparison.

---

## 3. Sizes and over-generation

| Dataset | Kept target (test + pool) | Generated (× 1.35) |
|---|---|---|
| KitchenOps-80 | 9,000 | 12,150 |
| OpsDeck-24 | 3,400 | 4,590 |
| ScotLease-25 | 3,500 | 4,725 |
| BeamDesk-14 | 2,400 | 3,240 |
| **Total** | **18,300** | **24,705** (24,862 by batch rounding) |

Over-generation is 1.35×, from the pilot's drop rates (Section 8) plus a margin for de-duplication at 100+ per class.

Splits are assigned after QC. Within each class, kept items are taken in a seeded order that alternates the two generators: first the test quota, then 100 for the pool, and the rest is surplus. So both splits are about 50/50 by generator, and near-miss items fall in both splits at the same rate.

---

## 4. Generation method

### 4.1 Generators and validator

Prices are USD per 1M tokens, from the OpenRouter catalogue on 2026-11-10. They are re-checked live before every paid run, which refuses if a price rose.

| Role | Model | Family | Price in / out | Why |
|---|---|---|---|---|
| Generator A | `anthropic/claude-haiku-5.5` (canonical `-20261007`) | Anthropic | 0.10 / 0.50 | not the backbone of any tested decision model |
| Generator B | `google/gemini-3.1-flash-lite` (`-20260507`) | Google | 0.25 / 1.50 | not a backbone of any tested model; a second, different family |
| Validator V | `mistralai/mistral-large-2512` | Mistral | 0.50 / 1.50 | a third family, which labels every item blind |
| Second judge | the generator that did NOT write the item | A or B | – | used only when V disagrees |

**Excluded as generators:**
* OpenAI: gpt-6-luna is OpenAI Decisions and the chat model.
* Qwen: Decider, Decider Flash, Microsoft-Decision-1 and Kev-4B are Qwen3.5 or Qwen3.8 based.
* Liquid.

**Residual risk.**
* Jev 1.13's backbone is undisclosed, so it could share a family with A or B. Mixing two families halves that exposure, and the analysis checks effects by generator (Section 6).
* The label sets, definitions and briefs were written by Claude (the agent writing this stage). That is the same vendor as generator A, though not a tested model.
* Validation by LLMs selects items that LLMs label consistently. That can make the closed sets easier, and less noisy, than human-labelled benchmarks. So the bare-accuracy gap is not read alone as leakage.

### 4.2 Request settings

Every OpenRouter request sets the following:
* `provider.data_collection = "deny"`: only providers that neither store nor train on prompts (part of the firewall);
* `response_format` JSON;
* `usage.include` (the vendor-reported cost is logged);
* Gemini: reasoning effort "minimal";
* Haiku: reasoning disabled.

Pilot 1 showed why. Haiku spent 82,084 of 94,013 output tokens on hidden reasoning, which truncated its JSON on 21 of 36 batches. Gemini, at effort "low", spent 45 of 50 tokens on reasoning in the probe. Gemini also rejects seeds above int32, so seeds are reduced mod 2³¹ − 1.

### 4.3 Prompts

The system prompt, for generation:

> You write realistic evaluation data for a text-classification benchmark. Every item you write must clearly belong to the target class. Write the way real people in the setting write, not the way the guidance is worded. Never use real brand, product, company, facility, court-case or person names: use only the invented names you are given, or generic words. Output JSON only.

The user prompt is built by `run9_generate.gen_prompt`, one class per batch: 10 items for short-text sets, 6 for long. It contains:
* the setting and glossary;
* `TARGET CLASS` and its private brief ("do not quote it");
* `IT MUST NOT BE CONFUSED WITH`: the two neighbours' public definitions;
* for 30% of batches, a near-miss instruction: *"every item must share vocabulary or context with '<neighbour>' … so that a hasty reader might pick it, but a careful reader must still choose the target class without doubt"*;
* one line per item, assigning its voice (persona), style, length range and spelling;
* the dataset's rules. For example, for clauses: one clause type, defined terms, no heading. For tools: never name a catalogue tool;
* "no two items may start with the same three words";
* the JSON format.

Each item has a 5% chance of being asked to "mention one other topic in passing". That keeps multi-intent ambiguity low, and those items are flagged.

The validator's prompt is built by `run9_generate.val_prompt`:
* system: *"You are a careful annotator. Assign each text to exactly one label from the label guide. Use the exact label names. If a text fits no label, or two labels equally well, answer UNCLEAR. Output JSON only."*
* user: the task, the setting, the full label guide (every class: name, definition, typical content) and 8 to 15 texts from mixed classes in a seeded order.

### 4.4 Diversity

The following vary per item:
* personas (10 per dataset; withheld with the specs);
* styles (6 per dataset);
* three length buckets per dataset, with set shares;
* spelling noise, with shares per kind. For intents: 70% correct, 20% light typos, 10% careless. For clauses: 97% correct.

Each batch also varies:
* near-miss batches (30%), which cycle over both neighbours;
* seeds;
* the two generator families.

### 4.5 Quality control (`run9_generate.dedupe`, `validate`, `decide`)

1. **De-duplication within a dataset**, across all classes and both splits:
   * exact duplicates after `prod.normalize_text`;
   * TF-IDF (word 1–2-grams, sublinear) cosine ≥ 0.90, merged transitively (`prod.dedup_clusters`);
   * a bge-small embedding cosine ≥ 0.95 to an earlier item.

   A flagged item is never used. The rate of embedding neighbours at cosine ≥ 0.90 is reported as a diversity measure.
2. **Against the open datasets:** TF-IDF cosine to every text of CLINC150, Banking77, MASSIVE en, LEDGAR, MetaTool, the tweets, ToxicChat and (full run) the first 80,000 CFPB narratives. An item at ≥ 0.90 is dropped as an open twin. The 50th and 99th percentiles of the maximum cosine are reported.
3. **Label validation, majority of three:**
   * V labels every item blind.
   * If V agrees with the intended label, the item is kept.
   * Otherwise the other generator labels it blind, and the final label is whichever label at least two of {intended, V, second judge} share. The item is relabelled if that is not the intended label.
   * If all three differ, or the majority is UNCLEAR, the item is dropped. Failed V batches get one retry in batches of 5.
4. **Class balance:** final counts per class against the quotas; a short class takes all its items for the test quota first.
5. **Author spot-check:**
   * `spotcheck_sheet.csv`: every kept item, shuffled, label hidden;
   * `spotcheck_key.csv`: the key, held separately.

   Suggested: label 40 random rows per dataset blind, and compare (Section 11).

### 4.6 Leakage firewall

* **Storage.** Items exist only under `experiments/run9_closed/` and in the local response cache (`~/.jev-prompt-lab/data/cache.sqlite`). Embedding vectors (not texts) are under `~/.jev-prompt-lab/run9_emb`.
* **OneDrive.** The project folder is on OneDrive, which syncs to Microsoft's cloud. That is private, but it is a third party. Recommendation: exclude `experiments/run9_closed/` from sync, or move it to `~/.jev-prompt-lab/run9_closed` and keep only hashes in the project.
* **Who sees the items:**
  * the two generators and the validator, through OpenRouter with `data_collection: deny`;
  * Jev 1.13, through TypeSafe, whose training-on-API-traffic policy was not checked here. Check it before any extension to other models.
* **Never publish:**
  * no item text in any public repo, gist, Colab, paper appendix, Hugging Face dataset or figure;
  * the paper may describe the label sets and give aggregate numbers only;
  * the spot-check sheet and `examples.md` are marked PRIVATE.
* **Do-not-publish list.**
  * Added to `.gitignore`: `experiments/run9_closed/`, `registry_post/run9/run9_manifest.json` (it holds item-id digests only, but keep it local) and `reports/run9/*examples*`.
  * The project has no git, so the publisher skill and any export script must honour the same list.
* **Observation tags** use `r9_item` rather than `item_id`. The never-sent scans of Runs 3 to 8 therefore do not count Run 9's requests, and Run 8's `--analyze` stays reproducible.

---

## 5. Technique battery on Jev 1.13

The coordinator asked, on 2026-11-10, for an 8-technique starter battery (5 dominant effects and 3 nulls suspected of being masked), plus the names experiment. The full battery of the original brief (persona to label budget, 18 arms) is costed in Section 7 as an extension.

| Id | Technique (paper) | Arms (`run8.cond_arm`) | Open: cached in Run 8? |
|---|---|---|---|
| D1 | Do 1, retrieved kNN-20 | knn100 − bare | cached on all 3 |
| D2 | Do 2, ids vs names | ids − bare | LEDGAR, MetaTool cached; CLINC-V new |
| D3 | three wrong labels on the display (Run 3/5 display, Run 4's X3 rule) | x3_dist3 − x3_clean | cached on all 3 |
| D4 | Don't 3, the one-rival penalty | mean(same2, same3) − mean(dist2, dist3) | cached on all 3 |
| D5 | Do 3, 30% confusable pool noise | nc30 − knn100 | cached on all 3 |
| N1 | definitions on readable names (Table 6) | names_defs − bare | LEDGAR, MetaTool cached; CLINC-V new (blind definitions) |
| N2 | Don't 2, true shares (Table 6) | shares_true − bare | LEDGAR cached; CLINC-V and MetaTool new |
| N3 | Don't 1, persona and politeness | 5 persona + 5 politeness stimuli − bare, paraphrase 0, first 400 | CLINC-V, MetaTool cached; LEDGAR new |

**Matched open comparison.**
* The open requests are rebuilt by `run8.assemble('analyze')` and `run8.cond_arm`. The dry run confirmed that every Run 8 arm is a cache hit (`--dry`: CLINC-V 35,500 requests, of which only ids, names_defs and shares_true are new; LEDGAR 15,860, only the 10 wrapper cells new; MetaTool 15,400, only shares_true and the names-experiment arms new).
* The open top-ups total 16,192 requests, about $0.60 by formula.
* Not covered:
  * CFPB, the natural mirror of BeamDesk. Run 8 sent only the bare call and a natural-share kNN on its fresh items, so the whole battery on CFPB would be new (about 24,000 requests, about $1). BeamDesk enters only the closed pooled means.
  * The other arms of the original brief on the open side: placement, label budget at 5 and 100, the label-matched baseline and shuffled shares are cached for CLINC-V and LEDGAR (and placement for MetaTool) from Run 8. They need only the closed-side calls (Section 7).

---

## 6. Analysis plan (pre-registered in `reports/preregistration_run9.md`)

* **Per-technique effects:** paired by item. 90% intervals come from a wild-cluster restricted bootstrap-t with Webb weights and gold classes as clusters (round 17 and 18, `analysis_r17.wcr_ci`, copied into `run9.py` because importing it installs an offline socket guard).
* **Pooled effects:** the dataset-equal mean per side.
* **Open − closed contrast:** each dataset's item values are rescaled by D·(+1/|open|) or D·(−1/|closed|), and WCR is run on all D blocks. It is two-sided, with Holm over the 8 techniques.
* **Matched pairs:**
  * CLINC-V ↔ KitchenOps;
  * MetaTool ↔ OpsDeck;
  * LEDGAR ↔ ScotLease.
* **Ranked side-by-side table** and the Spearman correlation of the 8 pooled effects, with a pairs class bootstrap. Also without D2 and D3, whose scale (tens of points) dominates the ranking.
* **Bare-accuracy gap,** open − closed, pooled and per pair. A large open advantage on items, against similar difficulty by construction, is the classic contamination signature. Here it is confounded with synthetic and LLM-validated items, so it is reported but not decisive.
* **Effects by generator** (closed items written by A vs B) and by near-miss vs standard items (secondary).
* **Evidence of distortion** is defined before the run in prereg Section 4. In short, any of these counts:
  * a sign flip;
  * a Holm-significant difference of at least 2 points and at least half the open effect;
  * a null that is helpful on closed data only, with a significant difference;
  * a Spearman upper bound below 0.5.
* **Optional contamination probe** (not run, and cheap):
  1. **Jev-native:** bare accuracy on 500 open items and the same items paraphrased by a non-tested model, against the same on closed items. A larger drop on open items suggests string memorisation. About 2,000 calls, about $0.10.
  2. **Chat-model completion probe** on gpt-6-luna: the dataset name plus the first 60% of an item; the ROUGE-L of the continuation, open vs closed. About $0.05.

---

## 7. Experiment 2: names vs descriptions (MetaTool and OpsDeck)

**Arms** (`run9.extra_arm`):

| Dataset | Arm | Content | Status |
|---|---|---|---|
| MetaTool | w1 | one-word names (`MT_ONE`: first content word, or the second when the first collides: Finder / Helper, Purchasing / Renting, Advice / Trip) | new |
| MetaTool | w2 | two-word names (`MT_TWO`: "Research Finder", "Weather Tool") | new |
| MetaTool | w2_defs | two-word names + MetaTool's descriptions | new |
| MetaTool | bare, names_defs, ids, ids_defs | the original CamelCase names, with and without descriptions; ids alone and with descriptions | context, cached |
| OpsDeck | w1_func | one-word function names ("Queue", "Keyring") | new |
| OpsDeck | w1_brand | one-word brand names ("Mossgate", opaque) | new |
| OpsDeck | bare | two-word names ("Mossgate Queue") | new |
| OpsDeck | names_defs | two-word names + catalogue descriptions | new |
| OpsDeck | ids, ids_defs | context | new |

**Hypotheses** (fixed before the run):
* **H-E1.** One-word names lose accuracy against two-word names on both sets, most where the collision rule removes the distinguishing word (the Research, House and Trip pairs on MetaTool).
* **H-E2.** Descriptions add more on OpsDeck than on MetaTool. OpsDeck's names are less informative, and its items were not generated from the catalogue sentence. On MetaTool, its queries were generated from its descriptions, and the names may be memorised.
* **H-E3.** Brand-only names (w1_brand) score close to ids alone: an invented word carries no meaning. Function words recover most of the two-word accuracy.
* **H-E4.** On OpsDeck, the gap between ids + descriptions and names + descriptions is smaller than on MetaTool, because the brand half of the name adds nothing.

A larger names-over-ids advantage on MetaTool than on OpsDeck, with descriptions matched, would point to a memorised name-to-query association.

---

## 8. Pilot results (2026-11-10)

**Setup.**
* 3 confusable classes per dataset; the validator sees every class.
* Per class and generator: one standard and one near-miss batch of 5.
* The first class of each triple also got 20 more items per generator, as a scale probe for duplicates.
* About 100 items per dataset.
* Files: `experiments/run9_closed/pilot/v1` (first attempt) and `pilot/v2` (fixed prompts and settings).

**Pilot v1** showed two bugs. Haiku's hidden reasoning truncated its JSON, and Gemini rejected the seed. Only 184 of 400 items came back. Agreement was 92.5–100%, and 1 duplicate.

**Pilot v2:**

| Dataset | Generated | V agrees with intent (A / B) | Near-miss items: V agrees | Final label = intended | Kept | Duplicates (TF-IDF ≥ 0.9 / embedding ≥ 0.95) | Embedding neighbour ≥ 0.90 | Open twins; max cosine to open data, p50 / p99 | Words, median [p10, p90] |
|---|---|---|---|---|---|---|---|---|---|
| KitchenOps-80 | 100 | 100% of 75 validated (25 lost to HTTP 429; a retry pass added) | 100% | 100% | 75% (100% of validated) | 0 / 0 | 8% | 0; 0.16 / 0.49 | 12 [5, 27] |
| OpsDeck-24 | 100 | 87% (90% / 84%) | 86% | 93% (5 relabelled, 2 dropped) | 98% | 0 / 0 | 2% | 0; 0.16 / 0.31 | 26 [11, 45] |
| ScotLease-25 | 100 | 100% | 100% | 100% | 98% | 0 / 2 | 66% (long same-class clauses) | 0; 0.15 / 0.20 | 103 [51, 125] |
| BeamDesk-14 | 95 | 98.9% (98% / 100%) | 100% | 98.9% | 98.9% | 0 / 0 | 41% | 0; 0.11 / 0.20 | 103 [61, 136] |

**Quality gate (coordinator).** The bar was agreement of at least 85% after dropping disagreements, plus a low duplicate rate. Agreement was 93–100% and duplicates 0–2%, so the gate passed.

**What the pilot changed:**
* One OpsDeck brief overlapped a neighbouring class's description. The brief was rewritten.
* Validation retries were added for rate limits.

**Cost.**
* Pilot v2: $0.000257 per generated item ($0.000279 per kept item), generation and validation together.
* All pilot spend, including the probes, v1, and an accidental second v2 run: $0.298. The ledger went from $64.0126 to $64.3109, under the $1.00 cap.

**Example items.** Removed from this public copy: the private pilot examples (and every generated item) stay private; only SHA-256 hashes of the item files are published (see the run manifests).

---

## 9. Costs

**Prices and sources:**
* Jev 1.13: $0.042 per million billed input tokens (`model_registry.py` / `config.py`).
* Generators and validator: OpenRouter catalogue prices (Section 4.1).
* Other decision models: actual cost per call in Run 8 (`run8_spend.jsonl`):
  * Decider $2.0e-5;
  * Decider Flash $1.0e-5;
  * OpenAI Decisions $1.02e-4;
  * Microsoft-Decision-1 $3.9e-5;
  * d1-ultra $3.6e-5;
  * Kev-4B $3.7e-5.

  These are scaled by 0.54: the closed requests' mean Jev cost per call ($3.1e-5) over that of Run 8's vendor arm mix ($5.7e-5).
* "Ledger" figures are the project spend ledger (cache.sqlite), which records max(token × price, vendor-reported). For Mistral, the vendor-reported cost was about 44% of the token price, so the ledger figures are conservative.

### 9.1 Generation, actual (`experiments/run9_closed/full/spend.jsonl`)

| Dataset | Haiku: generate | Gemini: generate | Mistral: validate | Second judges | Total, ledger (vendor-reported) | Generated → kept → used | Ledger $ per used item |
|---|---|---|---|---|---|---|---|
| KitchenOps-80 | $0.184 (640 calls, 6,143 items) | $0.370 (640, 6,120) | $1.743 (774) | $0.033 | **$2.330** ($1.098) | 12,263 → 11,483 → 9,000 | $0.00026 |
| OpsDeck-24 | $0.099 (242, 2,353) | $0.182 (242, 2,308) | $0.384 (334) | $0.009 | **$0.674** ($0.507) | 4,661 → 4,606 → 3,400 | $0.00020 |
| ScotLease-25 | $0.278 (407, 2,343) | $0.469 (407, 2,363) | $0.772 (540) | $0.001 | **$1.521** ($1.169) | 4,706 → 4,278 → 3,500 | $0.00043 |
| BeamDesk-14 | $0.203 (276, 1,507) | $0.372 (276, 1,628) | $0.444 (397) | $0.003 | **$1.024** ($0.899) | 3,135 → 3,108 → 2,400 | $0.00043 |
| **All four** | $0.764 | $1.393 | $3.344 | $0.048 | **$5.549** ($3.674) | 24,765 → 23,475 → 18,300 | $0.00030 |

Other generation spend:
* pilot: $0.298;
* blind definitions: $0.020 (two runs).

The `--plan` estimate was $7.13.

### 9.2 Jev 1.13 benchmark

| Block | Requests (new) | Formula estimate | Actual |
|---|---|---|---|
| Closed, 8 techniques plus names experiment | 108,790 | $3.26 | $4.84 for both blocks together: 100,682 requests sent before the outage, all 16,192 open and 84,490 closed (ledger stage RUN9). The remaining 24,300 closed requests are projected at about $1.2 |
| Open top-up (CLINC-V ids, definitions, shares; LEDGAR wrappers; MetaTool shares, names experiment) | 16,192 | $0.60 | included above |
| Open arms reused from Run 8's cache | 50,568 | $0 | $0 |

Billing ran about 1.55 times the formula: 1,143 billed tokens per request against the formula's 735. Projected actual: about $6.0.

### 9.3 Extensions (estimates, not run)

| Extension | Requests | Estimate |
|---|---|---|
| Rest of the original battery on the closed sets, Jev (label budget at 5 and 20; label-matched random; fixed 1-shot; 30% uniform noise; shuffled shares; capitals; packed questions; neutral pads; placement A/B on KitchenOps and OpsDeck) | about 85,000 | about $4.2 |
| CFPB-2 as BeamDesk's open mirror (the 8 techniques on 1,000 of Run 8's fresh 2024 items, with a balanced dev pool) | about 26,000 | about $0.9 |
| The six other decision models on the closed sets: 8 techniques, 600 items per dataset, 2 paraphrases (wrappers 400 items, paraphrase 0) | 68,800 per model | about $9.2 (about $4.2 on OpenRouter) |
| The same models' open top-ups (CLINC-V ids and definitions, shares, wrappers on all three) | about 19,200 per model | about $4.7 |
| Contamination probes (Section 6) | about 2,500 | about $0.15 |

### 9.4 Totals

| Item | Amount |
|---|---|
| Generation (pilot, definitions, full) | $5.87 ledger |
| Jev closed benchmark and open top-up | $4.84 so far; about $6.0 when complete |
| Run 9 total so far | $10.71 (ledger $64.013 → $74.73) |
| Other-models extension | about $14 (not run) |
| Budget | $30 cap for generation plus Jev, ceiling = ledger + $30 = $94.31 |

## 10. Run log and deviations

**Timeline (2026-11-10/11, local):**

| Time | Step |
|---|---|
| 22:59 | probes |
| 23:00 | pilot v1 |
| 23:06 | pilot v2 (run twice by mistake; both runs logged) |
| — | the coordinator relayed the author's pre-approval of the full run |
| 23:12 → 00:56 | full generation: 25 min generating, 15 min de-duplication, about 60 min validation, slowed by Mistral rate limits |
| 23:18 / 23:22 | blind definitions |
| 01:11 | dry run and freeze (`registry_post/run9/run9_manifest.json`; 124,982 new requests, $3.86 by formula) |
| 01:15 | live: pilot of 20 OK; all datasets sent at once in one process (24 in flight) |
| 01:19 to 01:28 | open blocks complete |
| about 01:35 | **TypeSafe outage**: TCP connects to api.typesafe.ai time out (typesafe.ai and status.typesafe.ai answer; OpenRouter is reachable) |
| 02:17 | provisional analysis, cache only |
| 02:36 | the stuck process was stopped (responses are cached on receipt). A watcher relaunches `--live` when the API answers; the manifest still verifies, and only missing requests are sent |

**Deviations and notes:**
1. **Approval.** The original brief said to stop after the pilot for the author's approval. The coordinator then relayed the author's pre-approval ("do not stop for approval"), and the full run followed on that basis.
2. **Scope cut.** The battery was cut to the coordinator's 8 techniques plus the names experiment. The rest of the original brief's battery is costed in Section 9.3.
3. **Missing CFPB check.** The CFPB stream was unavailable to the de-duplication step: `datasets` was in offline mode at import. The open-twin check therefore covers every open dataset except CFPB. The domains do not overlap, and the 99th percentile of the maximum cosine to the other open sets was 0.19 to 0.53.
4. **Blind definitions.** For 13 of the 150 CLINC labels the blind definition fell back to the label name: three re-asks still named another label. KitchenOps, ScotLease and BeamDesk got full blind definitions.
5. **Ledger cost of validation.** The ledger records Mistral validation at the token price ($3.34), above the vendor-reported cost ($1.47).
6. **Outage.** At the outage, 24,300 of 124,982 new requests were missing, all on the closed sets:
   * KitchenOps 4,276;
   * OpsDeck 10,558;
   * ScotLease 4,726;
   * BeamDesk 4,740.

   Each arm is missing 17 to 34% of its requests (random send order). Closed effects are provisional until the relaunch completes. N3 on the closed sets is unreadable until then.
7. **Exploratory difficulty adjustment** (coordinator, after seeing the provisional blocks): a meta-regression on headroom and on bare log-odds, with and without ScotLease (a ceiling dataset, 99.7% bare), and the OpsDeck−MetaTool decomposition. It is not pre-registered, and it is labelled exploratory everywhere.

## 11. Open questions for the author

1. **Spot-check.** Label 40 blind rows per dataset from `experiments/run9_closed/full/spotcheck_sheet.csv` (key in `spotcheck_key.csv`). Validator agreement was 94–100%, but the validator is itself an LLM.
2. **OneDrive.** `experiments/run9_closed/` sits in a OneDrive-synced folder. Move it to `~/.jev-prompt-lab/run9_closed` (with hashes kept in the project), or exclude it from sync?
3. **TypeSafe data policy.** Is TypeSafe's API traffic excluded from training? If not, the closed sets are "closed" only until TypeSafe trains on them. Decide before extending to the other vendors.
4. **ScotLease-25 is at the ceiling** (99.7% bare). It cannot show helpful effects. Regenerate it harder: more near-miss pairs, shorter clauses, or drop the most distinctive classes (*Ish And Entry*, *Warrandice*)? Or keep it as a harm-only dataset?
5. **CFPB-2 as BeamDesk's open mirror** (about $0.9). Run it so that all four pairs are matched?
6. **Extensions.** Which first: the rest of the battery on Jev (about $4.2), or the six other models on the closed sets (about $14)? The provisional results show no distortion on Jev. Leakage could matter more for models whose training data is closer to the benchmarks (the Qwen-based Decider and Kev-4B).
7. **The N1 result.** Descriptions helped more on the unseen tool catalogue. Should the paper's "definitions on readable names: not shown" (Table 6) gain a qualifier: "helpful when names are invented or uninformative"? The names experiment supports that reading: brand-only names drop to 5%, and descriptions restore them.
8. **The paper.** Add Run 9 as a robustness section ("closed datasets"), or keep it as an appendix until the other models are run?

## Appendix A. Label sets

Withheld from this public copy. The label definitions, generation briefs and glossaries (`run9_specs.py`) stay private, because the generators copied some of their wording into the private items. The paper's Appendix Y describes the label sets.
