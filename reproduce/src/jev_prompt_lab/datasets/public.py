"""Public text datasets (Banking77, CLINC150, BoolQ). Needs `pip install -e .[data]`.

Dev items come from train splits, test items from test/validation splits; examples embedded in prompts
must come from a third, train-only pool (see `example_pool`). The download happens on first load
(Hugging Face cache); nothing here runs at import time.
"""
from __future__ import annotations

import random

from ..types import Request
from .base import Item


def _load(name: str, config: str | None = None):
    from datasets import load_dataset  # lazy: heavy import
    return load_dataset(name, config) if config else load_dataset(name)


def _sample(n_total: int, n: int, seed: int, salt: str) -> list[int]:
    idx = list(range(n_total))
    random.Random(f"{salt}/{seed}").shuffle(idx)
    return idx[:n]


B77_DEV_ZONE = 3000   # first 3,000 of the seeded train shuffle = dev items; the rest = example pool


def _b77_order(n_total: int, seed: int) -> list[int]:
    idx = list(range(n_total))
    random.Random(f"b77/dev/{seed}").shuffle(idx)      # same shuffle S0 used, so S0 items stay in the dev zone
    return idx


def banking77(n: int, seed: int, split: str = "dev", intents: list[str] | None = None) -> list[Item]:
    ds = _load("PolyAI/banking77")
    part = ds["train"] if split == "dev" else ds["test"]
    names = ds["train"].features["label"].names
    if split == "dev":
        pool = _b77_order(len(part), seed)[:B77_DEV_ZONE]
    else:
        pool = list(range(len(part)))
        random.Random(f"b77/{split}/{seed}").shuffle(pool)
    pool = [i for i in pool if intents is None or names[part[i]["label"]] in intents]
    opts = intents or names
    out = []
    for i in pool[:n]:
        row = part[i]
        req = Request(state=row["text"], qtype="choice", instructions="What is the customer asking about?",
                      criteria={o: None for o in opts})
        out.append(Item(f"b77-{split}-{i}", req, names[row["label"]], "CC BY 4.0", "BANKING77 by PolyAI, CC BY 4.0"))
    return out


def clinc150(n: int, seed: int, split: str = "dev") -> list[Item]:
    ds = _load("clinc/clinc_oos", "plus")
    part = ds["train"] if split == "dev" else ds["test"]
    names = ds["train"].features["intent"].names
    in_scope = [i for i in range(len(part)) if names[part[i]["intent"]] != "oos"]
    random.Random(f"clinc/{split}/{seed}").shuffle(in_scope)
    opts = [x for x in names if x != "oos"]
    out = []
    for i in in_scope[:n]:
        row = part[i]
        req = Request(state=row["text"], qtype="choice", instructions="What does the user want?",
                      criteria={o: None for o in opts})
        out.append(Item(f"clinc-{split}-{i}", req, names[row["intent"]], "CC BY 3.0",
                        "CLINC150 by Larson et al., CC BY 3.0"))
    return out


def boolq(n: int, seed: int, split: str = "dev") -> list[Item]:
    ds = _load("google/boolq")
    # BoolQ has train/validation only: dev <- train, test <- validation (the plan's 3,270 dev items).
    part = ds["train"] if split == "dev" else ds["validation"]
    out = []
    for i in _sample(len(part), n, seed, f"boolq/{split}"):
        row = part[i]
        q = row["question"].strip()
        q = (q[0].upper() + q[1:] + ("" if q.endswith("?") else "?"))
        req = Request(state=row["passage"], qtype="noul", instructions=q)
        out.append(Item(f"boolq-{split}-{i}", req, "true" if row["answer"] else "false", "CC BY-SA 3.0",
                        "BoolQ by Clark et al., CC BY-SA 3.0"))
    return out


def example_pool(per_class: int = 9, seed: int = 0, intents: list[str] | None = None) -> dict[str, list[str]]:
    """Banking77 train-only examples, drawn ONLY from outside the dev zone (disjoint from every dev item)."""
    ds = _load("PolyAI/banking77")
    names = ds["train"].features["label"].names
    by: dict[str, list[str]] = {n: [] for n in (intents or names)}
    for i in _b77_order(len(ds["train"]), seed)[B77_DEV_ZONE:]:
        row = ds["train"][i]
        lst = by.get(names[row["label"]])
        if lst is not None and len(lst) < per_class:
            lst.append(row["text"])
    return by


CLINC_DEV_ZONE = 3000


def clinc_pool(per_class: int = 80, seed: int = 0) -> tuple[list[str], dict[str, list[str]]]:
    """CLINC150 in-scope TRAIN texts per intent from outside the dev zone (the first 3,000 of the seeded shuffle
    that `clinc150(split='dev')` draws from), so pool and dev items are disjoint by construction."""
    ds = _load("clinc/clinc_oos", "plus")
    part = ds["train"]
    names = ds["train"].features["intent"].names
    in_scope = [i for i in range(len(part)) if names[part[i]["intent"]] != "oos"]
    random.Random(f"clinc/dev/{seed}").shuffle(in_scope)
    opts = [x for x in names if x != "oos"]
    by: dict[str, list[str]] = {o: [] for o in opts}
    for i in in_scope[CLINC_DEV_ZONE:]:
        row = part[i]
        lst = by[names[row["intent"]]]
        if len(lst) < per_class:
            lst.append(row["text"])
    return opts, by
