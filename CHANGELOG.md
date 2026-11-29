# Changelog

## 0.4.0 — reproducibility package

Adds `reproduce/`, the reproducibility package for the paper (v29), and syncs the repository with the final v29. The
`decision_levers` package itself is unchanged apart from the version number and one docstring.

- **Research code.** The `jev_prompt_lab` package that ran the development screen and all ten planned runs
  (`reproduce/src/`), its tests (mock backend; no key, no network), the launch and freeze scripts, and the analysis
  and figure scripts (`reproduce/experiments/*.py`, the open-weight pilot code). The folder mirrors the research
  project's root, so the paths in the paper's Appendices K, L and Y resolve under `reproduce/`.
- **Private datasets.** The code that generated, labelled and validated the four private synthetic datasets of Runs 9
  and 10 (`stages/run9_generate.py`, with its prompt templates) is included, so others can build fresh private sets.
  The generation briefs, label definitions and glossaries (`stages/run9_specs.py`) are withheld, because the
  generators copied some of their wording into the items; `run9_generate.py` documents the structure a replacement
  must have. The original items stay private: only SHA-256 hashes are published (Run 9 and Run 10 manifests); no item
  text, example file or spot-check sheet is included. Run 9's design note ships without its example items, label
  definitions, briefs and glossaries. The Run 9 blind definitions (written from label names only) stay: none of their
  wording occurs in any private item.
- **Plans and manifests.** Every pre-registration (`reproduce/reports/preregistration*.md`), the frozen item-id
  lists and the SHA-256 freeze manifests (`reproduce/registry/`, `reproduce/registry_post/`). `.gitattributes` keeps
  `reproduce/` byte for byte so the hashes survive a clone.
- **Aggregate results.** 163 result tables (3.5 MB) with one row per test, arm, dataset or model, and the numbers
  behind each figure. No per-item model outputs, response or embedding caches, or dataset texts are released.
- **`reproduce/check_paper_numbers.py`.** Compares 300 numbers as printed in the final paper v29 (abstract, Tables 4
  and 5, Figure 1(b), Figure 3, Table 6, the Run 10 leakage verdicts) with those tables: 300 pass, 0 fail.
- **Model versions.** `reproduce/README.md` lists the identifier sent, the snapshot returned and the dates of every
  model used: Jev 1.13 and 1.14 (TypeSafe and, in Run 10, OpenRouter), the six other decision models, Solar Decide
  (dropped), the gpt-6-luna chat model, the three language models that wrote and labelled the private sets, and the
  local and open-weight models with their revisions. The main README links to it.
- **Paper v29.** `paper/Rules_of_Thumb_for_Decision_Models.pdf` is now v29 (76 pages): Run 9's Jev 1.13 numbers come
  from the complete Run 9 analysis, and its new Appendix K.1 lists the model versions. Numbers from Run 9 are synced
  in the README, `docs/`, `examples/03` and the `rename_to_ids` docstring: a description on an invented catalogue
  +25.0 (was +23.8; Figure 1(b) "+11 to +25"), brand-only names 5.8% (was 5.0%), cryptic ids 2.8% (was 2.1%), the
  function word alone +0.4 [−3.4, +4.2] (was −1.5 [−7.0, +3.9]). Code behaviour is unchanged.
- **README.** A short "Reproduce the paper" section, and a pointer to the model versions.

## 0.3.1 — synced with paper v28

Synced with paper v28 (v27 and v28 revised the text after mock reviews; no new experiments). Every number added is
quoted from v28. Code behaviour is unchanged: only docs, docstrings, comments and one printed message were edited.

**Paper**

- The paper's PDF (v28) is now in the repo at `paper/Rules_of_Thumb_for_Decision_Models.pdf`, and the README has a
  short "Paper" section near the top linking to it. An arXiv link will follow. The independence statement is
  unchanged. `.gitattributes` marks `*.pdf` as binary.

**Wording changes (README, `docs/`, docstrings)**

- **Go local for privacy, not cost.** Do 5 now reads "At 100 per class, use the prompt by default; go local for
  privacy" (status "secondary and observed; match not shown"). "Privacy or cost" is gone everywhere: the local
  combination costs about half or less of the examples prompt in fees, but that saves at most about $0.07 per
  1,000 decisions, and labelling and upkeep may cost more (README, `local.py`, `examples/02`, `examples/05`).
- **Leakage leads with the planned test.** On Jev 1.13 the planned distortion test flagged nothing; on the six
  other models it flagged descriptions and the one-rival penalty (7 of 48 differences passed), so leakage isn't
  ruled out for those two. The softer reading follows: the harms held on private data and no clear effect changed
  sign on average; rank correlations (0.76 to 1.00) are called a weak check. "Leakage doesn't seem to drive the
  results" is gone. The one-rival penalty's direction argument is now marked as after the fact (the test was
  two-sided). Caveats add the language-model majority filter on the private items (README,
  `docs/what_not_to_do.md`, `docs/why_it_works.md`).
- **"Harms carried over better than gains" is scoped.** It holds for these contrasts only (6 of 6 against
  retrieval's 4 of 6), not as a rule: any model that follows its examples should show these two harms, stale
  shares didn't carry over, and descriptions on invented names helped all six. "What hurts carries over best"
  became "What hurts carried over".
- **Descriptions scoped by name clarity.** They help with vague or invented option names (+10.7 to +23.8 on two
  tool catalogues) and do about 0 on clear names (CLINC150 −1.0, LEDGAR −0.4) (README, Do 2, `docs/`,
  `examples/03`).
- **Pool-noise doses.** 10% confusable wrong labels cost −1.8 against a clean pool, and Jev's examples prompt still
  beat the bare call by 8.1; the 10% and 50% doses ran on CLINC150 and MetaTool only. 30% wrong labels cost about
  −13, the mean of six other APIs (Jev 1.13 −7.0).
- **One-rival penalty** is "a form of" the known majority-label bias, measured on a typed API. Delete vs relabel:
  deleting (lost evidence alone) cost 13.1 less than relabelling; 13.1 and 13.2 are means over the number of
  examples changed (27.6 and 20.2 with all three changed).
- **Table 2 rows matched to v28.** Do 1 "Give it information it lacks, and test the gain on your model" (realistic
  pools +1.9, +0.05, +2.6; pooled +1.1 on others; "confirmed on Jev"); Do 4 "not shown to come within 1.5 (−1.2)";
  Do 6 SD 3.5 on re-used items and 7.9 on fresh items; Don't 2 "true shares helped in Run 2 (+1.9) but not in Run
  8"; Don't 4 "not clearly on MetaTool", status "confirmed on Jev"; Don't 6 notes the 300 author-written tickets.
  "Confirmed" is defined as passing within one run's correction, not across the study.
- **Figures renumbered.** "How a call works" is now the paper's Figure 1b (the "same example" row is +1.7, measured
  directly, not +1.5 derived; rows don't stack); the worked example is Figure 2 (`examples/12`,
  `examples/real_payloads/README.md`); the cost table is Figure F.1 in Appendix F.
- **Label budget.** The gain from examples comes early (CLINC150 +5.5 at 5 per class, +6.4 at 100; LEDGAR +0.7 to
  +2.9); a classifier alone trailed the prompt by 7.5 to 7.9 points at 5 per class and 2.5 to 2.6 at 100 (replaces
  "up to 18 points below the bare call"); × a tuned classifier was −1.0 on Run 8's items and −0.6 in Run 4.
- **Smaller fixes.** Decider Flash's long-text numbers are 28.0% and 94.8% → 52.8%; identical resends kept the same
  top option for 96.8 to 100% of requests (`examples/12`, `examples/real_payloads/README.md`); the function word
  alone "wasn't clearly worse" than the full name (−1.5 [−7.0, +3.9]); "content, not wording" now reads "benign
  wording didn't move accuracy, and wording-only defences didn't stop text that claimed a wrong answer".
- Version 0.3.1 in `pyproject.toml` and `decision_levers.__version__`.

## 0.3.0 (unreleased): synced with paper v26

Synced with paper v26, "Rules of Thumb for Decision Models: What Makes Performance Better (or Worse)". Every number
in the README and docs is quoted from v26, apart from the package constant `PAPER_EXPONENTS`. Code behaviour is
unchanged: only docstrings and comments were edited.

- **v25 and v26 revisions** (first synced at v24): "ten planned runs" (eight public, two private); the one-rival
  penalty on 6 of 6 others on fresh items and 5 of 6 on private data (Kev-4B reversed); Do 5 is "local match not
  shown"; leakage is "unlikely" (rank correlations 0.76 to 1.00, 0.49 without the two largest effects; the planned
  distortion test flagged two techniques); descriptions scoped to two tool catalogues; status words defined in
  plain words; "bare call" throughout; and the paper's plainer wording ("three-example test", "unrelated
  questions", "on the central estimate", "an attack search that never saw the scores").

**Docs**

- README rewritten as a practitioner page for v26: a plain summary; "How a call works" (the paper's Figure 2, with a
  diagram of the request, where information goes and the optional pool step); the six do's and six don'ts of Table
  2 with evidence and status, each mapped to the function or example that implements it, or marked "guidance
  only"; "Which approach?" by label budget (Section 5: use the prompt at 5 per class; at 100 per class prefer it
  unless privacy rules it out); "Results across models" (Section 6) and the leakage check on four private datasets
  (Section 7), with the caveat that examples misled two models on long texts; "What didn't work" (Table 7); cost
  from the paper's Figure 4; model versions, now including Jev 1.14 and the other models the paper tested.
- Status words follow the paper: confirmed, observed, secondary, not shown. "Pre-registered" and "exploratory" are
  replaced by "planned in advance" and "observed".
- `docs/what_not_to_do.md` rewritten and shortened: pool noise and the one-rival penalty across models, placement,
  stale shares, names without meaning (the names and descriptions experiment), the long-text failure mode and the
  leakage check.
- `docs/why_it_works.md` updated: the prior and evidence idea in plain words, the Appendix I.13 model with v26's
  numbers (ε = 0.0225), placement, other models, the long-text failure mode and the leakage check.
- `docs/algorithms.md`: the cluster note in the paired bootstrap now matches v26 (gold classes in Runs 3 to 8, and
  the class bootstrap is too liberal with few classes); the tempered product is labelled observed.
- `examples/real_payloads/README.md` and `examples/12`: the worked example is the paper's Figure 3.

**Docstrings and comments (text only)**

- Package description and `__init__` docstring use the new title; version 0.3.0.
- `combine`, `local.py`, `examples/05`: the local combination trailed the prompt by 0.7 points in both fresh-item
  tests; it is no longer described as non-inferior.
- `rename_to_ids`, `examples/03`: ids with a description are one of several naming options, not the headline;
  readable names with a one-line description are the default.
- `examples/02`, `04`, `06`, `07`, `08`, `10`, `shortlist.py`, `levers.py` (wrapper and packing docstrings),
  `evaluate.holm`, `PAPER_MODEL` comment: claims and status words matched to v26.

## 0.2.0 (unreleased)

Synced with the paper's v11: Run 3 results, corrected numbers, and the repo critique of the practitioner review.
Then synced with v12: Run 4 results.

**Run 4 (paper v12)**

- README: the Run 4 rows of the results table. X3a-c confirmed (deletion costs less than relabelling; one common
  rival costs more than distinct rivals; deletion jumps at the last correct example). X1a and X1b not shown
  non-inferior on MASSIVE, LEDGAR and MetaTool. Secondary: tempered product −0.4, SuperICL below the prompt, pool
  redraws (G5's sign not stable), and the CFPB time split (no gain from retrieval with a 2025 natural-share pool on
  2026 items).
- Decision guide matched to the paper's Section 9: the bare call × centroid tip is dropped, the 5-per-class product
  is "not established", the 100-per-class branch adds Run 4 and the pool redraws, a time-split caution is added,
  wrong labels are explained as lost correct evidence plus rival evidence (C4), and "confirm before you ship" notes
  the paper's test sizes.
- `docs/why_it_works.md`: Run 4's out-of-sample check of the fitted model. `docs/what_not_to_do.md`: X3a-c and the
  time split.

**Added**

- `ClassifierFirstCascade.fit(..., cv=k, groups=..., repeats=...)`: cross-fitted threshold selection. The threshold
  is chosen on k-1 folds of the calibration items and applied to the held-out fold (whole near-duplicate groups per
  fold); `report["crossfit"]` holds the out-of-fold share sent, accuracy, recall and precision and whether the
  target is met out of fold. The in-sample report is now flagged `optimistic`.
- `ClassifierFirstCascade.fit(..., min_precision=..., positive=...)`: a minimum-precision target for a rare class,
  alone or together with `min_recall`. The report gives the rare class's recall and precision, and the full model's.
- `combine(..., weights=(a, b, c))`: the tempered product of experts; `weights="paper"` and `tempered_combine` use
  `PAPER_EXPONENTS = (0.3579, 0.1310, 0.6201)`, the paper's frozen exponents at about 100 labels per class.
  `combine` without `weights` is unchanged (the plain product of G5).
- `fit_exponents(bare, [votes, lrs], gold, cv=5, groups=...)`: fits the exponents by cross-validation (gold log-loss,
  exponents >= 0) on your own held-out items and reports the out-of-fold log-loss and accuracy next to the plain
  product's.
- `decision_levers.data.load_csv(path, text_col, label_col, where=...)` and `LabelledPool.from_csv`.
- `evaluate.class_metrics`: accuracy, macro-F1, per-class recall and worst-class recall.
- `ReplayBackend` (answers byte-identical recorded bodies offline) and `Backend.decide_wire` (send a raw body).
- `examples/11_your_own_data.py` with a 60-row hand-written CSV (`examples/data/hr_requests.csv`): split without
  near-duplicate leaks, compare bare, prompt, plain and tempered combination and a cross-fitted cascade on accuracy,
  macro-F1 and worst-class recall.
- `examples/real_payloads/flagship_banking77.json` (the paper's Figure 4 requests and recorded answers, Banking77
  CC BY 4.0) and `examples/12_replay_flagship.py`: payload diffs and recorded probabilities offline, a byte-for-byte
  rebuild check, and a re-send with `--jev` when a key is set.
- `docs/why_it_works.md`: the fitted prior × evidence model, what it predicts and where it fails.
- `scipy` as an explicit dependency (it was already required by scikit-learn).

**Changed**

- README: Run 3 results and Run 4 slots in the results table, with the paper's corrected figures (the Run 3
  dose-response as cumulative costs 2.9 / 11.4 / 38.2 with steps −2.9 / −8.5 / −26.8; at 5 per class the prompt
  +2.1 [+0.0, +4.1] over bare Jev, +12.0 being the margin over the nearest centroid only); non-inferiority reported
  only as "no more than X points below"; R1 narrowed to pre-defined benign wrappers; the Jev 1.14 check.
- Decision guide rewritten to match the paper's Figure 7: one branch at about 100 labels per class (compare on your
  own held-out data), the cascade sends forwarded items with their nearest labelled examples, class shares only if
  live traffic matches them, and the small-class recall caveat.
- README: dollars per 1,000 decisions (cost is not the deciding factor), a table of what each approach sends to the
  vendor, what the on-disk cache stores, and how to move to a new model version.
- `docs/what_not_to_do.md` and `docs/algorithms.md`: Run 3 results, the precision target, cross-fitting, the tempered
  product and exponent fitting.
- Example docstrings reworded to the same evidence language; `examples/06` shows the cross-fitted report and the
  precision target, `examples/05` the tempered product.

## 0.1.0 (2026-11-09)

First version.

- `Request` / `PackedRequest` and the `/v1/systemone` wire format (`choice` and `noul` questions).
- `JevBackend` (pinned model, retry with backoff, on-disk response cache) and an offline `MockBackend`.
- Information levers: retrieved examples, definitions, neutral-id renaming, stated class shares, post-hoc share
  correction, packing several questions about one state.
- Local models: similarity-weighted kNN vote, tuned prior-corrected logistic regression, product-of-experts
  `combine`.
- `ClassifierFirstCascade` with accuracy or rare-class recall targets.
- Labels-only shortlist.
- Evaluation: near-duplicate-aware holdout split, cluster bootstrap, TOST, Holm, A/A null controls, promotion floor,
  `compare`, `freeze`.
- Ten runnable examples on a bundled toy dataset; `docs/algorithms.md`, `docs/what_not_to_do.md`.
