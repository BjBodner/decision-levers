"""Pure request -> request transforms. Each edits exactly one injection point (tested in tests/)."""
from __future__ import annotations

import random
from dataclasses import replace

from ..types import Request


def permute_options(req: Request, seed: int) -> Request:
    """Reorder choice options. Probabilities are keyed by name, so 'mapping back' is implicit."""
    if req.qtype != "choice" or not isinstance(req.criteria, dict) or len(req.criteria) < 2:
        return req
    items = list(req.criteria.items())
    random.Random(seed).shuffle(items)
    return replace(req, criteria=dict(items))


def latin_orders(k: int, n_orders: int, seed: int = 0) -> list[list[int]]:
    """Latin-square orders for <=4 options (each option appears once per position), random otherwise."""
    if k <= 4:
        return [[(i + j) % k for i in range(k)] for j in range(min(n_orders, k))]
    rng = random.Random(seed)
    out = []
    for _ in range(n_orders):
        p = list(range(k))
        rng.shuffle(p)
        out.append(p)
    return out


def apply_order(req: Request, order: list[int]) -> Request:
    items = list(req.criteria.items())
    return replace(req, criteria={items[i][0]: items[i][1] for i in order})


# ---- P1: bare names -> one-line definitions (option descriptions) -------------------------------

def add_definitions(req: Request, definitions: dict[str, str]) -> Request:
    assert req.qtype == "choice" and isinstance(req.criteria, dict)
    missing = [k for k in req.criteria if k not in definitions]
    if missing:
        raise KeyError(f"no definition for options: {missing[:5]}")
    return replace(req, criteria={k: definitions[k] for k in req.criteria})


# ---- P5/P6: k-shot embedded examples by placement -----------------------------------------------

def embed_examples(req: Request, examples: dict[str, list[str]], k: int, where: str,
                   base_definitions: dict[str, str] | None = None) -> Request:
    """Put up to k examples per option in one place: 'descriptions' | 'instructions' | 'state'.

    P5 varies k in 'descriptions'; P6 holds k=3 and varies `where`. The examples must come from the
    train-only pool, never from dev/test items (enforced by the dataset layer, asserted in tests).
    """
    assert req.qtype == "choice" and isinstance(req.criteria, dict)
    if k == 0:
        return req
    ex = {name: examples.get(name, [])[:k] for name in req.criteria}
    if where == "descriptions":
        crit = {}
        for name, d in req.criteria.items():
            base = (base_definitions or {}).get(name) or d or ""
            shots = "; ".join(f'"{e}"' for e in ex[name])
            crit[name] = (base + (" " if base else "") + f"Examples: {shots}").strip()
        return replace(req, criteria=crit)
    block = "\n".join(f'- "{e}" -> {name}' for name, es in ex.items() for e in es)
    if where == "instructions":
        return replace(req, instructions=f"{req.instructions or ''}\n\nLabelled examples:\n{block}".strip())
    if where == "state":
        return replace(req, state=f"Labelled examples:\n{block}\n\nText to classify:\n{req.state}")
    raise ValueError(where)


# ---- P7: shuffled-label control for P5 (Min et al. replication) ---------------------------------

def shuffle_example_labels(examples: dict[str, list[str]], seed: int) -> dict[str, list[str]]:
    """Keep every example text, but assign it to a different (wrong) option, deterministically."""
    names = list(examples)
    flat = [(n, e) for n in names for e in examples[n]]
    rng = random.Random(seed)
    texts = [e for _, e in flat]
    for _ in range(50):
        rng.shuffle(texts)
        if all(t not in examples[n] for (n, _), t in zip(flat, texts)):
            break
    out: dict[str, list[str]] = {n: [] for n in names}
    for (n, _), t in zip(flat, texts):
        out[n].append(t)
    return out


def token_pad(req: Request, n_words: int) -> Request:
    """Length-matched control: pad instructions with neutral filler (rules out 'longer is better')."""
    filler = " ".join(["Consider the text carefully."] * max(1, n_words // 4))
    return replace(req, instructions=f"{req.instructions or ''} {filler}".strip())
