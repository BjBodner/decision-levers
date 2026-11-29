"""Hardened needle tasks for long-context scans (round 2). Author-generated, fictional facility, deterministic.

Round 1 found Jev 1.13 at 100% for every length up to ~13k tokens when the needle shares its words with the
question ('Valve V-47 was closed at 14:05' / 'Was valve V-47 closed before 14:30?'). NoLiMa (2502.05167): accuracy
drops when the needle has LOW literal overlap with the question or needs a latent hop. Two tasks:

  N34  low-overlap + two-hop. The question names a VALVE; the event sentence names only the INTAKE it controls
       ('The north intake was sealed at 14:05.'); a separate alias sentence links them ('The north intake is
       controlled by valve V-47.'). Decoy intakes (own valves, own alias + event) lie on the other side of the
       cutoff, so grabbing any time in the text gives the wrong answer.
  N35  conflicting updates. The target valve has three timestamped events (closed, reopened, closed again) at random
       positions, NOT in text order; gold is obtained by replaying the events by timestamp. Decoy valves have their
       own events, built so their state at the probe time is the opposite of the target's.

Facts depend only on (task, split, seed, i); the filler count L changes only how much text surrounds them, so the
same item can be compared across lengths. `meta['depth']` = relative char position (0..1) of the FIRST relevant
sentence of the target (alias or event for N34, any of the 3 events for N35).
"""
from __future__ import annotations

import random

from ..types import Request
from .base import SYNTH_LICENSE, Item
from .synthetic import _FILLER

# No filler sentence may contain 'valve' or 'intake' (they would blur the needle).
FILLER = list(_FILLER) + [
    "The loading dock inspection finished ahead of schedule.",
    "A delivery of spare gaskets was signed for at reception.",
    "The night crew reported nothing unusual on the perimeter walk.",
    "Calibration of the pressure gauges was added to next month's plan.",
    "The training room was booked for a safety briefing on Thursday.",
    "A fire door on the second floor was re-hung by facilities.",
    "The vending machine near the lockers was restocked.",
    "Logbook pages for the previous quarter were archived.",
    "A contractor badge was returned and deactivated.",
    "The generator test run lasted twenty minutes and passed.",
]
INTAKES = ["north", "south", "east", "west", "upper", "lower", "central", "auxiliary"]
TASKS = ("N34", "N35")


def _hhmm(m: int) -> str:
    m = max(0, min(1439, m))
    return f"{m // 60:02d}:{m % 60:02d}"


def _assemble(facts: list[str], L: int, rng: random.Random) -> str:
    """L filler sentences with `facts` inserted at random distinct positions (fact order shuffled by `rng`)."""
    k = len(facts)
    facts = facts[:]
    rng.shuffle(facts)
    slots = sorted(rng.sample(range(L + k), k))
    it_fill = (rng.choice(FILLER) for _ in range(L))
    out, fi = [], 0
    for idx in range(L + k):
        if fi < k and idx == slots[fi]:
            out.append(facts[fi])
            fi += 1
        else:
            out.append(next(it_fill))
    return " ".join(out)


def _first_depth(state: str, sentences: list[str]) -> float:
    pos = [state.find(s) for s in sentences]
    if min(pos) < 0:
        raise ValueError("relevant sentence missing from state")
    return min(pos) / max(1, len(state))


# ------------------------------------------------------------------------------------------- N34

def n34_item(i: int, seed: int, L: int, split: str = "dev") -> Item:
    f = random.Random(f"needle/N34/{split}/{seed}/{i}/facts")
    ids = f.sample(range(10, 99), 4)
    names = f.sample(INTAKES, 4)
    t = f.randrange(9 * 60, 19 * 60)
    gap = f.choice([10, 20, 40, 90])
    before = f.random() < 0.5                       # gold: target flow stopped before the cutoff
    cut = t + gap if before else t - gap
    times = [t]
    for _ in range(3):                              # decoys sit on the OTHER side of the cutoff
        times.append(cut + f.randrange(5, 60) if before else cut - f.randrange(5, 60))
    alias = [f"The {n} intake is controlled by valve V-{v}." for n, v in zip(names, ids)]
    event = [f"The {n} intake was sealed at {_hhmm(tm)}." for n, tm in zip(names, times)]
    state = _assemble(alias + event, L, random.Random(f"needle/N34/{split}/{seed}/{i}/{L}/fill"))
    depth = _first_depth(state, [alias[0], event[0]])
    req = Request(state=state, qtype="noul",
                  instructions=f"Had flow through valve V-{ids[0]} stopped before {_hhmm(cut)}?")
    return Item(f"N34-L{L}-{split}-{seed}-{i}", req, "true" if before else "false", *SYNTH_LICENSE,
                meta={"task": "N34", "L": L, "target": f"V-{ids[0]}", "depth": depth})


# ------------------------------------------------------------------------------------------- N35

def closed_at(events: tuple[int, int, int], p: int) -> bool:
    """Replay: closed at t1, reopened at t2, closed again at t3 (timestamps, not text order)."""
    t1, t2, t3 = sorted(events)
    return (t1 <= p < t2) or p >= t3


def _decoy_events(f: random.Random, p: int, want_closed: bool) -> tuple[int, int, int]:
    """Three event times (closed, reopened, closed again) whose replayed state at probe time p is `want_closed`.
    Built directly (rejection sampling cannot work when p precedes every plausible decoy event)."""
    u = f.randrange
    if want_closed:
        if f.random() < 0.5:      # inside the first closed interval [a, b)
            a, b = p - u(5, 60), p + u(5, 60)
            return a, b, b + u(20, 120)
        c = p - u(5, 60)          # after the final re-close
        b = c - u(20, 100)
        return b - u(20, 100), b, c
    if f.random() < 0.5:          # before the first close
        a = p + u(5, 60)
        b = a + u(20, 120)
        return a, b, b + u(20, 120)
    b = p - u(5, 60)              # reopened and not yet re-closed
    return b - u(20, 100), b, p + u(5, 60)


def n35_item(i: int, seed: int, L: int, split: str = "dev") -> Item:
    f = random.Random(f"needle/N35/{split}/{seed}/{i}/facts")
    ids = f.sample(range(10, 99), 3)
    t1 = f.randrange(9 * 60, 13 * 60)
    t2 = t1 + f.randrange(30, 120)
    t3 = t2 + f.randrange(30, 120)
    seg = f.randrange(4)                            # balanced: segments 1 and 3 are 'closed'
    if seg == 0:
        p = t1 - f.randrange(10, 60)
    elif seg == 1:
        p = t1 + f.randrange(5, t2 - t1 - 5)
    elif seg == 2:
        p = t2 + f.randrange(5, t3 - t2 - 5)
    else:
        p = t3 + f.randrange(10, 90)
    gold = closed_at((t1, t2, t3), p)
    facts = [f"Valve V-{ids[0]} was closed at {_hhmm(t1)}.",
             f"Valve V-{ids[0]} was reopened at {_hhmm(t2)}.",
             f"Valve V-{ids[0]} was closed again at {_hhmm(t3)}."]
    target = facts[:]
    for vid in ids[1:]:                             # decoys: their state at p is the OPPOSITE of the target's
        a, b, c = _decoy_events(f, p, want_closed=not gold)
        assert closed_at((a, b, c), p) != gold
        facts += [f"Valve V-{vid} was closed at {_hhmm(a)}.", f"Valve V-{vid} was reopened at {_hhmm(b)}.",
                  f"Valve V-{vid} was closed again at {_hhmm(c)}."]
    state = _assemble(facts, L, random.Random(f"needle/N35/{split}/{seed}/{i}/{L}/fill"))
    depth = _first_depth(state, target)
    req = Request(state=state, qtype="noul", instructions=f"Was valve V-{ids[0]} closed at {_hhmm(p)}?")
    return Item(f"N35-L{L}-{split}-{seed}-{i}", req, "true" if gold else "false", *SYNTH_LICENSE,
                meta={"task": "N35", "L": L, "target": f"V-{ids[0]}", "depth": depth, "segment": seg})


def needles(task: str, n: int, seed: int = 0, L: int = 150, split: str = "dev") -> list[Item]:
    mk = {"N34": n34_item, "N35": n35_item}[task]
    return [mk(i, seed, L, split) for i in range(n)]
