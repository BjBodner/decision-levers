# decision-levers

**Rules of thumb for decision models: what makes performance better (or worse).** Starter code for the paper's
do's and don'ts, and the evaluation steps that tell a real effect from noise.

> Independent project. Not affiliated with, funded by, or endorsed by TypeSafe. 'Jev' and 'TypeSafe' are used only to name the API this code calls.

## Paper

**Rules of Thumb for Decision Models: What Makes Performance Better (or Worse)**, Benjamin Jacob Bodner
(unaffiliated independent researcher). PDF: [paper/Rules_of_Thumb_for_Decision_Models.pdf](paper/Rules_of_Thumb_for_Decision_Models.pdf)
(v29). arXiv: [arXiv:2611.39712](https://arxiv.org/abs/2611.39712).

```bibtex
@misc{bodner2026rulesofthumb,
  title         = {Rules of Thumb for Decision Models: What Makes Performance Better (or Worse)},
  author        = {Bodner, Benjamin Jacob},
  year          = {2026},
  eprint        = {2611.39712},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2611.39712}
}
```

## Reproduce the paper

[`reproduce/`](reproduce/README.md) holds the research code behind every run (the `jev_prompt_lab` package, launch
and freeze scripts), every analysis plan and SHA-256 freeze manifest, the analysis and figure scripts, the aggregate
result tables (no per-item rows, no item text) and the exact version of every model used. Free checks need no key:
`python reproduce/check_paper_numbers.py` compares 300 of the paper's numbers with those tables, and the package's
tests run on a mock backend. Re-running the study needs your own API keys (the original spend was $95.26) and may
give different numbers if a model has changed. Raw model outputs and caches are not released, and the four private
synthetic datasets of Runs 9 and 10 stay private (hashes only); the code that generated them is included, so you can
build fresh ones.

## What it found

A typed decision model takes a text and a closed list of options and returns a probability for each option. The
paper asked which changes to a request make such a model more or less accurate. It screened about 60 techniques on
TypeSafe's Jev 1.13, then re-tested the key ones in ten planned runs, with seven other decision models, a chat
model and four private synthetic datasets that no model can have seen (12 datasets in all: 8 public, 4 private).

In short: benign wording wrappers (persona, politeness, capitals) stayed within 2 points. Information helped:
retrieved labelled examples (6 to 11 points on Jev with balanced pools, less with realistic ones), and option names
that say what the option does, plus a one-line description, when names are vague or invented (+10.7 to +25.0
points on two tool catalogues, little on clear names). Wrong information hurt, most when the wrong labels all point
at one rival. With 5 labels per class, put retrieved examples in the prompt. With 100, the prompt is still the
default: combining one bare call with local models trailed it by 0.7 points in two tests, so we can't call it a
match, but it's the route when pool texts mustn't leave your machine. Sizes differ between models, so confirm on
yours. This package implements each approach and the checks.

## How a call works

One request holds the text to classify, a question and the options. Each option has a name and can carry a
description. You can add information in three places: the question's wording, a one-line definition in an
option's description, or labelled examples there. Examples come from a labelled *pool*: before the call, on your
machine, you pick the pool texts nearest to the text being classified (or random ones) and write them under their
labels. The answer is one probability per option.

```
 optional, on your machine, before the call:
 labelled pool --> pick the examples nearest to the text (or at random) ------------+
                                                                                    |
 +------------------------ the request you send --------------------------------+   |
 | text      "My card was declined at the shop."                                |   |
 | question  "Which team should handle this?"  <-- wording: persona, politeness |   |
 | options   Card Payments                                                      |   |
 |             examples     "card refused at till" ...  <---------------------------+
 |             description  "Failed card payments."  <-- one-line definition    |
 |           Refunds, Fraud  (names only; one box per option)                   |
 +------------------------------------------------------------------------------+
                                         |
                                         v
                                decision model API
                                         |
                                         v
             returned: Card Payments 0.86 | Refunds 0.09 | Fraud 0.05
```

What each addition did to accuracy against the *bare call* (the same request with nothing added), from the
paper's Figure 1b. On Jev 1.13, on Run 8's fresh CLINC150 and LEDGAR items at 100 labels per class: the same
example for every text +1.7 (one fixed example per option, measured directly: +4.6 on CLINC150, −1.3 on LEDGAR),
random pool examples +3.1, nearest pool examples +4.7 (long LEDGAR clauses gain less; over all three fresh
datasets, MetaTool included, the planned test gave +7.7). A one-line description per option: +11 to +25 on two
tool catalogues with vague or invented names, about 0 on clear names (CLINC150, LEDGAR). Persona or polite wording:
≈ 0, within 2 points on Jev. A pool with 30% wrong labels cost about −13 against a clean pool, the mean of six
other APIs (Jev 1.13 −7.0). Each row is the bare call plus one change, and the rows don't stack.

In code: `Request(state, question, options)` is the request (`state` is the text to classify), `add_examples`
fills the examples rows from a `LabelledPool`, `add_definitions` fills the descriptions, and
`backend.decide(request)` returns the probabilities.

## Rules of thumb

The paper's Table 2. Effects are accuracy points. Counts of other models are out of 7 on re-used items (Run 5), or
out of 6 on fresh items (Run 8, the stronger evidence) and on private data (Run 10). *Fresh* items are ones the
study had never sent to any model before that run.

What the status words mean:

- *Confirmed*: a test planned before the run passed, under the stricter statistics (whole gold classes resampled),
  after Holm's correction within its run. So it passed within one run, not across the whole study.
- *Observed*: found after the fact, or passed only under looser statistics (items resampled).
- *Secondary*: planned as an estimate, with no pass or fail rule.
- *Not shown*: a planned test didn't pass. That never means "no effect".
- A rule *transfers* if it's confirmed on most other models and none shows the opposite; otherwise it *partially
  transfers*.

| Rule | Evidence | Status | In this package |
|---|---|---|---|
| **Do 1.** Give it information it lacks, and test the gain on your model. | Retrieved examples on Jev: +5.9 to +11.2 with balanced pools, +7.7 on fresh items; in realistic pools +1.9 (natural shares, not shown) and +0.05 and +2.6 (time splits). 4 of 6 others on fresh items (pooled +1.1; Decider Flash −14.5), 3 of 6 on private data; two models failed on long texts | confirmed on Jev; partially transfers | `add_examples`; `examples/02` |
| **Do 2.** Name options by what they do, and add a one-line description, above all for unfamiliar, invented or brand-like names. | On Jev: one-word names −10.7 and a description +10.7 (MetaTool); on invented names, brand-only names 5.8% and a description +25.0 (+16.8 to +39.8 on 6 others); on clear names about 0 (CLINC150 −1.0, LEDGAR −0.4). Ids with descriptions: within a point of names on Jev, not shown to be no more than 2 worse on fresh items (−2.3; shown on 1 of 6 others) | secondary; names vs ids not shown | `add_definitions`, `rename_to_ids`, `map_back`; `examples/03` |
| **Do 3.** Audit your pool's labels. | 30% confusable wrong labels: −7.0 on Jev, harm on 6 of 6 others (4 fell below their bare call); at 10%, Jev's examples still beat the bare call by 8.1; auditing 10% won back about 1 on Jev | confirmed harm; audit secondary | guidance only (`LabelledPool.with_wrong_labels` simulates uniform noise; `examples/10`) |
| **Do 4.** At 5 per class, use the prompt. | +3.1 over the bare call, pools redrawn; a local shortcut was not shown to come within 1.5 (−1.2) | confirmed | `add_examples`, `LabelledPool.cap(5)`; `examples/02` |
| **Do 5.** At 100 per class, use the prompt by default; go local for privacy. | Not from a passed test: a local combination of simple models was neither shown worse nor shown to match (−0.7 [−1.6, +0.1], two fresh-item tests). It had lower worst-class recall (29.7% vs 42.8%) and fell 10.9 behind after a class-mix shift (one dataset); it sends no pool text | secondary and observed; match not shown | `combine`, `tempered_combine`; `examples/05`, `examples/11` |
| **Do 6.** Confirm on your model and version. | Gains vary by model (SD 3.5 on re-used items, 7.9 on fresh items); Jev 1.14 lost 3.7 more to wrong labels than Jev 1.13 on the same items; 100 to 200 items rank near-ties right only 56 to 64% | observed | `evaluate` (`holdout_split`, `null_controls`, `compare`, `freeze`, `holm`); `examples/09`, `examples/11` |
| **Don't 1.** Expect benign wrappers to help. | Persona, politeness, capitals, unrelated questions within ±2 on Jev; persona and politeness on 4 of 7 others; a gain of about 1 is not ruled out | confirmed | `add_persona`, `add_emphasis`, `add_politeness` (to reproduce the null); `examples/10` |
| **Don't 2.** State unmeasured shares. | On Jev: shuffled shares −1.1 vs none and −6.2 to −6.8 vs true shares; last year's shares −11.5 vs true, lower on 6 of 6 others on the central estimate; true shares helped in Run 2 (+1.9) but not in Run 8 | observed | `state_shares`, `correct_shares`; `examples/04` |
| **Don't 3.** Let wrong labels pile on a rival. | One rival vs spread: −13.8 on Jev, −2.8 to −10.1 on 6 of 6 others on fresh items; 5 of 6 on private data (Kev-4B reversed) | confirmed | guidance only (`relabel_top` in `examples/10` spreads wrong labels over rivals) |
| **Don't 4.** Assume placement is neutral. | Penalty larger inside descriptions on Jev (not clearly on MetaTool) and on 3 of 6 others; smaller on 2 | confirmed on Jev | guidance only (`add_examples` puts examples in the option descriptions; no separate block is implemented) |
| **Don't 5.** Judge rare classes by accuracy. | A cascade within 1.5 points on accuracy lost 7.3 points of toxic-class precision | observed | `evaluate.class_metrics`; `ClassifierFirstCascade(min_recall=, min_precision=)`; `examples/06`, `examples/11` |
| **Don't 6.** Treat wording as security. | A guard sentence, spotlighting and a claim field all fell to an attack search that never saw the model's scores (300 author-written tickets) | observed | guidance only |

Don't 1 covers benign wrappers only. The paper didn't vary format, option order, the option set, question polarity
or rule wording, and those can move a model a lot: rewording a ticket-priority rule moved Jev by 24 points (cited
in the paper). Test such changes as content. Details: [docs/what_not_to_do.md](docs/what_not_to_do.md).

## Which approach?

The label budget decides where your labelled data goes: into the prompt as examples, or into local models combined
with one bare call on your machine.

- **No labels.** Bare call with readable names; add a one-line description per option when names are ids, jargon,
  brands or invented (`examples/01`, `examples/03`). Don't state class shares you haven't measured. Shares
  estimated from 100 labelled recent items came within about a point of the true shares (`examples/04`).
- **About 5 labels per class: use the prompt** (`add_examples`, `examples/02`). On fresh items, with the pool
  redrawn, it beat the bare call by 3.1 points [+1.8, +4.6] (confirmed). The gain comes early: on fresh CLINC150
  items nearest examples were already 5.5 points above the bare call at 5 per class (6.4 at 100); on long LEDGAR
  clauses the gain grew from 0.7 to 2.9 (secondary). A classifier trained on the same pool, with no API call,
  trailed the prompt by 7.5 to 7.9 points at 5 per class and by 2.5 to 2.6 at 100. Two cheaper local shortcuts
  built on one bare call also trailed it: × a nearest-centroid classifier −1.2, × a tuned classifier −1.0 on the
  same items (−0.6 in Run 4). Neither planned test showed the shortcut within 1.5 points of the prompt.
- **About 20 to 100 labels per class: use the prompt by default; go local for privacy.** Over fresh CLINC150 and
  LEDGAR items the prompt kept gaining (+3.6 at 20, +4.7 at 100 per class; secondary). The local combination (one
  bare call × a nearest-neighbour vote × a tuned classifier, `combine(bare, vote, lr)`, `examples/05`) trailed the
  prompt by 0.7 points [−1.6, +0.1] in both fresh-item tests. So it may be up to about 1.6 points worse, and
  neither test showed it close enough to count as a match. Its mean worst-class recall was 29.7% against 42.8% for
  the prompt (secondary). Go local for privacy, not accuracy or cost: only the item goes to the vendor. It cost
  about half or less of what the examples prompt did in vendor fees, but that saves at most about $0.07 per 1,000
  decisions, and labelling and upkeep may cost more. If you go local, compare both on your own held-out data,
  per-class recall included (`examples/11`).
- **You must cut vendor calls.** A classifier-first cascade (`ClassifierFirstCascade`, `examples/06`) answers the
  items the local classifier is sure of and sends the rest to the prompt, with their nearest labelled examples. On
  ToxicChat it sent 8.2% of items and was no more than 1.5 points worse on accuracy (confirmed for these two
  classes), but toxic-class precision fell 7.3 points (observed). Set the threshold on recall or precision,
  cross-fitted (`cv=5`).
- **Your pool is older than your traffic.** A class-mix shift breaks local models. With a 2025 pool and 2026
  complaints, credit reporting fell from 74% of the pool to 3% of the test items, and the local combination fell
  10.9 points behind the prompt. Re-estimating the shares from unlabelled 2026 items cut the gap to 2.0 (observed),
  but on a second split (2023 to 2024) it didn't help. Score both approaches on recent held-out items.
- **Short intent sets, cost-bound.** A labels-only shortlist (`decide_with_shortlist`, `examples/07`) sends no pool
  text and lost about 2 points against the examples prompt on intent sets (observed); it hurt on topical text.

| Your situation | Try first | Example |
|---|---|---|
| No labels | Bare call; readable names; one-line descriptions for unclear names | `01`, `03` |
| About 5 labels per class | Retrieved examples in the prompt | `02` |
| About 100 labels per class | The prompt; the local combination if pool text must not leave your machine, checked on your data | `02`, `05`, `11` |
| Vendor calls must be cut | Classifier-first cascade, threshold on recall or precision, cross-fitted | `06` |
| Pool older than live traffic | Score both approaches on recent held-out items; check small-class recall | `11` (its split is random: hold out your most recent rows yourself) |
| Several decisions about the same text | Pack them into one request, main question last | `08` |
| Before shipping anything | Held-out, de-duplicated items; content-free controls; freeze; confirm | `09` |
| Your own CSV | Load, split without near-duplicate leaks, compare every approach | `11` |
| See a real request and answer | The paper's Banking77 worked example, replayed offline | `12` |

## Results across models

**Other decision models.** Run 5 sent seven other decision models the exact requests Jev 1.13 had answered, so its
verdicts aren't independent replications. Run 8 sent the key tests to six of them and a chat model, on fresh
items. Directions mostly agree, sizes differ, and the harms tested carried over more often than the retrieval
gain.

- **What hurts carried over.** Confusable pool noise and the one-rival penalty hurt on all six models on fresh
  items. Pooled over the six (observed), 30% confusable noise changed accuracy by −12.6 points [−20.9, −4.3] and
  the one-rival penalty by −6.3 [−8.4, −4.2]. With 30% confusable noise, four models fell well below their own
  bare call, by 7.5 to 27.9 points: for them a noisy pool is worse than no pool. The one-rival penalty was smaller
  on every other model than on Jev (−13.8), though scaled by each model's clean gain, Jev's loss can't be told
  apart from the two Perplexity models'. Counting each vendor family once, both harms hold on all 5 families. That
  doesn't make "harms beat gains" a rule: it holds for these contrasts (6 of 6 against retrieval's 4 of 6). Any
  model that follows its examples should show these two harms, stale shares didn't carry over, and descriptions on
  invented names helped all six.
- **Retrieved examples** helped the average model by +5.6 [+2.0, +9.3] on Run 5's re-used items (6 of 7). On fresh
  items they were confirmed on 4 of 6, the fourth only just, and Decider Flash was opposite (−14.5): it collapsed
  on LEDGAR when shown correctly labelled examples. Pooled: +1.1 [−5.8, +8.0], or +4.2 [+0.9, +7.5] without
  Decider Flash (observed).
- **Wrappers** stayed within ±2 on 4 of 7 models. **Ids with definitions** were within 2 points of names on 1 of 6,
  so readable names stay the default. **Placement** carried over only in part (larger inside descriptions on 3 of
  6, smaller on 2), so it depends on the model. **Stale shares** lowered accuracy on all six on the central
  estimate, but only two significantly, and none after one correction across models.
- **The chat model** (read by option log-probabilities, on MetaTool only) showed the retrieval gain (+12.2), the
  pool-noise harm and the one-rival penalty. That suggests, but doesn't show, that these are properties of evidence
  in the prompt rather than of typed decision APIs.

**Leakage check.** Every public benchmark may be in a vendor's training data, and leakage could inflate, shrink or
even create the effects above. So Runs 9 and 10 sent eight techniques to eight models on four private synthetic
datasets (KitchenOps-80, OpsDeck-24, ScotLease-25, BeamDesk-14) and on Run 8's fresh public items.

- **What the planned test found.** On Jev 1.13 the paper's planned distortion test flagged nothing: no
  public-minus-private difference passed the correction. On the six other models, 7 of the 48 differences passed,
  and the test flags two techniques: descriptions and the one-rival penalty. So leakage isn't ruled out for those
  two.
- **The softer reading: the harms held.** On the private sets' mean, cryptic ids, three wrong labels and pool noise
  hurt on every model, and wrappers stayed within about 1.3 points of zero. Averaged over models, no technique with
  a clear effect changed sign; over the six other models' 48 cells, one did: Kev-4B's one-rival penalty (−2.8
  public, +6.7 private). The techniques also ranked much the same on both sides (rank correlations 0.76 to 1.00),
  but over eight techniques that's a weak check, partly driven by two huge effects (0.49 to 0.94 on the six others
  without them).
- **Descriptions** helped more on private data (+7.6 against +1.0 on the six others). Leakage would predict that,
  but invented names are a simpler cause; leakage isn't ruled out. **The one-rival penalty** was smaller on private
  data on three models. The test was two-sided, so only after the fact can we say that direction doesn't fit simple
  leakage.
- Retrieved examples are the finding that weakens: +1.1 on public and +0.3 on private data on the six others, held
  on 3 of 6. Without ScotLease, which sits at the ceiling, the private mean is +5.7.

**Caveat: examples misled two models on long texts.** On ScotLease (long lease clauses), Decider Flash fell from
98.9% to 28.0% with three correctly labelled examples, yet scored 96.9% when the same examples carried wrong
labels: it steers away from the option the examples support. It fell on BeamDesk too (94.8% to 52.8%), and on
public LEDGAR (39 to 45% against 93% bare). d1-ultra fell on BeamDesk from 90.6% to 53.2% with nearest examples,
and its examples didn't help on public LEDGAR either, so this is unlikely to be leakage. **Test examples on your
model, on your longest texts, before you rely on them.** The private items were written by language models and may
be cleaner than real ones, and items without a language-model majority label were dropped, which may make the rest
easier. So public-versus-private differences mix leakage with style and difficulty.

## What didn't work

From the paper's Table 7 (Jev 1.13 unless stated; "not shown" never means "no effect"):

- Persona, politeness, capitals, unrelated questions in the same request: −0.3 to +0.3 against the bare call, and
  +1.08 [−0.02, +2.22] for persona and politeness against an equal-length neutral prefix (not shown).
- Stating true class shares: +1.9 (observed) and −0.4 (not shown). Shuffled shares: −1.1, a small harm.
- A natural-share pool: +1.9 [−0.4, +4.9] over the bare call, 1.4 below a balanced pool (not shown).
- Auditing the most-retrieved examples first instead of a random 10%: +0.3 [−0.4, +0.9] (not shown).
- Calibrating the bare call, by the bias from a content-free input (contextual) or from the batch mean (batch):
  −2.2 and +0.2; retrieval stayed 10.0 and 7.5 ahead.
- Local routes built on one bare call: the local combination at 100 per class (−0.7 in both tests) and the local
  shortcuts at 5 per class (−1.2, −0.6).
- Re-estimating shares by EM from unlabelled 2024 complaints: −0.1; worst-class recall 49.5% → 22.2%.
- Wording defences (guard sentence, spotlighting, claim field) against 100 attacks that never saw the model's
  scores: success with the true label kept was at least 38%, 15% and 55%.
- Definitions on names that were already clear: blind definitions on MetaTool's names +6.5, lost under correction;
  descriptions on CLINC150 and LEDGAR −1.0 and −0.4. Descriptions help when names are invented or say little
  (Do 2).
- Ids with definitions instead of names on fresh items: −2.3 [−3.8, −1.0] (tested for no more than 2 worse; not
  shown).
- From the development screen: dropping pool items the bare call disputes (80.0% vs 80.2%), model-written
  descriptions, definitions on top of examples (85.8% → 82.8%), and a closing reminder against injection.

## Quickstart

```bash
pip install -e ".[dev]"            # or: pip install -e ".[dense]" for dense retrieval (fastembed)
python examples/02_retrieved_examples.py           # offline mock backend, free
python examples/11_your_own_data.py --csv my.csv --text-col body --label-col queue
pytest
```

```python
from decision_levers import (ClassifierFirstCascade, LabelledPool, MockBackend, Request, TunedLR, add_examples,
                             combine, knn_vote, tempered_combine)

pool = LabelledPool.from_pairs([("I was charged twice", "Billing"), ("my parcel never came", "Shipping"),
                                ("invoice shows the wrong plan", "Billing"), ("tracking stopped updating", "Shipping")])
# or: LabelledPool.from_csv("tickets.csv", text_col="body", label_col="queue", where={"split": "train"})
req = Request(state="I was charged twice on this invoice", question="Which team should handle this ticket?",
              options=["Billing", "Shipping"])
backend = MockBackend()                 # JevBackend(PAPER_MODEL) for the real API

p_prompt = backend.decide(add_examples(req, pool))           # examples in the prompt (sends pool text)
bare = backend.decide(req)                                    # or: one bare call ...
vote = knn_vote(req.state, pool, req.options)
lr = TunedLR(pool, list(req.options)).fit().predict([req.state])[0]
p_local = combine(bare, vote, lr)                             # ... combined locally (plain product)
p_temp = tempered_combine(bare, vote, lr)                     # tempered product, the paper's frozen exponents
```

The tempered product raises the three inputs to exponents, by default `PAPER_EXPONENTS` (bare, vote, classifier),
frozen before the paper's Run 4 and fitted with its dense features. In Run 4 it was −0.4 [−1.2, +0.3] against the
prompt (secondary). Refit the exponents on your own held-out items with `fit_exponents(bare, [votes, lrs], gold,
cv=5)` and keep the plain product unless the cross-fitted log-loss is lower.

The cascade threshold is fitted on held-out items. A threshold chosen on the same items it is scored on is
optimistic, so ask for a cross-fitted estimate:

```python
cas = ClassifierFirstCascade().fit(local_answers, model_answers, gold, min_recall=0.6, min_precision=0.8,
                                   positive="toxic", cv=5, groups=near_dup_groups)
cas.report["crossfit"]        # out-of-fold share sent, accuracy, recall, precision: quote these
```

To use the real API, set `TYPESAFE_API_KEY` (or `JEV_API_KEY`) and pin the model:

```python
from decision_levers import JevBackend, PAPER_MODEL
backend = JevBackend(PAPER_MODEL)       # "jev-1.13.0"; a response from another version raises
```

Every example takes `--mock` (default, offline) or `--jev` (paid; responses are cached on disk, so reruns are free).
The mock is a keyword-overlap fake built to show the mechanics; it mimics the direction of the paper's findings by
construction, so its numbers are not evidence. Every mock run says so.

## Cost and privacy

**Cost is rarely the deciding factor.** At Jev's billed rate ($0.042 per million input tokens), every design in the
paper's label-budget comparison cost $0.013 to $0.092 per 1,000 decisions in vendor fees. Using kNN-20 instead of a
bare call adds about $0.07 per 1,000 decisions on CFPB and $0.003 to $0.009 on the intent and tool sets. The local
combination cost about half or less of what the examples prompt did, but that saves at most about $0.07 per 1,000
decisions. The other models' list prices were $0.01 to $0.10 per million input tokens. Labelling, engineering and
monitoring aren't counted and may cost more. Latency didn't separate the designs (median 0.094 s bare, 0.104 s with
kNN-20, sequential calls in one session). So go local for privacy, not cost: choose on data exposure and
small-class recall.

US dollars per 1,000 decisions, tweets | complaints on Run 2's items (the paper's Figure F.1, in Appendix F):

| Approach | Vendor cost | Sent to the vendor per decision |
|---|---|---|
| Bare call | $0.020 \| $0.022 | the item |
| Examples prompt (kNN-20) | $0.038 \| $0.092 | the item plus up to 20 labelled pool texts (at most 3 per label; 10 for two options), such as other customers' complaints |
| Local combination | $0.020 \| $0.022, plus local compute | the item |
| Classifier-first cascade | $0.013 \| $0.022 (34% \| 23% of items sent) | nothing for items answered locally; **the item plus its nearest labelled pool texts** for every forwarded item |
| Labels-only shortlist | not in the figure | nothing when one label is shortlisted; otherwise the item with the shortlisted options |

The bare call still sends the item, which may itself be sensitive. `JevBackend` caches answers on disk under
`~/.cache/decision-levers/responses.sqlite`, keyed by a SHA-256 of the request: it stores the hash, the answers and
the token counts, not the request texts, with no expiry. Delete the file to drop it. What the vendor retains is set
by its terms, not by this package.

## Model versions

`JevBackend` raises when a response reports another model id than the pinned one. That is deliberate.
`PAPER_MODEL` is `jev-1.13.0`, the version behind most of the paper's numbers.

- **Jev 1.14** (`jev-1.14.0`) agreed with Jev 1.13's bare top option on 94 to 97% of items and passed all four Run
  5 tests, but on the items both versions answered it lost 3.7 points more to wrong labels. A version change can
  move results, so re-run your held-out comparison (`examples/09`, `examples/11`) with `--jev --model <new id>`
  when the version changes, then re-pin.
- **Other models tested by the paper:** Perplexity Decider v1.2 and Decider Flash, OpenAI Decisions (gpt-6-luna),
  Microsoft-Decision-1, Liquid d1-ultra, Kev-4B (an open Jev clone) and Upstage Solar Decide (failed its Run 5
  pilot), plus OpenAI's gpt-6-luna chat model. They are not independent: Decider and Decider Flash are one family,
  and Microsoft-Decision-1 and Kev-4B share the Qwen3.5 generation.

The exact identifier, returned snapshot and dates of every model the paper used (decision models, the chat model,
the generators and validator of the private sets, local and open-weight models) are in
[reproduce/README.md#model-versions](reproduce/README.md#model-versions).

This package ships a backend for Jev only. To test another model, implement the `Backend` protocol (`decide`,
`decide_many`, `decide_packed`) for its API and run the same examples.

## Package layout

| Module | Contents |
|---|---|
| `request.py` | `Request`, `PackedRequest`, wire format, answer parsing |
| `backends.py` | `Backend` protocol, `JevBackend`, `MockBackend`, `ReplayBackend` (recorded answers); `decide_wire` for raw bodies |
| `data/` | `load_csv`; the toy dataset |
| `retrieval.py` | `LabelledPool` (`from_pairs`, `from_csv`, `cap`, `with_wrong_labels`), `TfidfRetriever`, `DenseRetriever` |
| `levers.py` | `add_examples`, `add_definitions`, `rename_to_ids`, `state_shares`, `correct_shares`, `pack_questions`; the wrapper DON'Ts |
| `local.py` | `knn_vote`, `TunedLR`, `combine` (plain or `weights=`), `tempered_combine`, `PAPER_EXPONENTS`, `fit_exponents` |
| `cascade.py` | `ClassifierFirstCascade` (accuracy, recall or precision targets; cross-fitted report) |
| `shortlist.py` | `shortlist`, `decide_with_shortlist` |
| `evaluate.py` | `holdout_split`, `paired_bootstrap`, `tost`, `holm`, `null_controls`, `promotion_floor`, `compare`, `freeze`, `class_metrics` |
| `toy.py` | a 72-ticket hand-written dataset for the examples |

`examples/real_payloads/` holds the paper's Banking77 worked example: request bodies and recorded answers (CC BY
4.0; see its README). Pseudocode for every approach and for the evaluation protocol:
[docs/algorithms.md](docs/algorithms.md). A fitted prior × evidence description of Jev, what it predicts and where
it fails: [docs/why_it_works.md](docs/why_it_works.md).

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). The Banking77 texts in `examples/real_payloads/` are
CC BY 4.0 (Casanueva et al. 2020, PolyAI).
