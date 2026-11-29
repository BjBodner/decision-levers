"""Intermediate-difficulty needle ladder (round 3). Author-generated, fictional facility, deterministic.

Round 1: Jev 1.13 is 100% at every length for a HIGH-overlap needle. Round 2: the two-hop alias task (N34) and the
conflicting-update replay (N35) sit at ~55-66% (chance 50%) at EVERY length, even L=150 -- they measure reasoning
difficulty, not length. These three tasks are single-hop and sit in between, so a length/depth drop (P14) can show.

All three keep the structure of synthetic.planted_facts v2: the target valve plus THREE decoy valves whose times lie on
the OTHER side of the cutoff, so grabbing any time in the text gives the wrong answer.

  L1  lexical paraphrase   'Valve V-47 was isolated at 14:05.'   /  'Was valve V-47 closed before 14:30?'
                            The event verb is a synonym ('isolated', 'sealed off', 'shut down', 'cut off', 'secured');
                            the question says 'closed'. Valve named by ID in both.
  L2  in-sentence alias    'The north intake (valve V-47) was sealed at 14:05.'  /  'Was valve V-47 closed before ...?'
                            The question names only the valve; the intake name is a distractor token in the sentence.
  L3  relative time        'Valve V-47 was closed two hours before the 16:00 shift change.' (closing time 14:00)
                            The question uses a clock cutoff -- one arithmetic hop. The closing time never appears
                            literally in the state.

Facts depend only on (task, split, seed, i); the filler count L changes only how much text surrounds them, so the same
item can be compared across lengths. `meta['depth']` = relative char position (0..1) of the target's sentence.
"""
from __future__ import annotations

import random

from ..types import Request
from .base import SYNTH_LICENSE, Item
from .needles import FILLER, INTAKES, _assemble, _first_depth, _hhmm  # noqa: F401  (FILLER re-exported for tests)

LADDER = ("L1", "L2", "L3")
SYNONYMS = ["isolated", "sealed off", "shut down", "cut off", "secured"]
HOURS = {1: "one", 2: "two", 3: "three"}


def _plan(f: random.Random, lo: int, hi: int) -> tuple[list[int], int, bool]:
    """Target time + 3 decoy times on the OTHER side of the cutoff; returns (times, cutoff, gold_before)."""
    t = f.randrange(lo, hi)
    gap = f.choice([10, 20, 40, 90])
    before = f.random() < 0.5                       # gold: target closed before the cutoff
    cut = t + gap if before else t - gap
    times = [t] + [cut + f.randrange(5, 60) if before else cut - f.randrange(5, 60) for _ in range(3)]
    return times, cut, before


def ladder_item(task: str, i: int, seed: int, L: int, split: str = "dev") -> Item:
    f = random.Random(f"ladder/{task}/{split}/{seed}/{i}/facts")
    ids = f.sample(range(10, 99), 4)
    if task == "L3":
        # keep t + 3h + decoy offsets inside one day (shift-change time must be a valid HH:MM)
        times, cut, before = _plan(f, 9 * 60, 16 * 60)
    else:
        times, cut, before = _plan(f, 9 * 60, 19 * 60)
    if task == "L1":
        facts = [f"Valve V-{v} was {f.choice(SYNONYMS)} at {_hhmm(tm)}." for v, tm in zip(ids, times)]
    elif task == "L2":
        names = f.sample(INTAKES, 4)
        facts = [f"The {n} intake (valve V-{v}) was sealed at {_hhmm(tm)}." for n, v, tm in zip(names, ids, times)]
    elif task == "L3":
        facts = []
        for v, tm in zip(ids, times):
            k = f.choice([1, 2, 3])
            facts.append(f"Valve V-{v} was closed {HOURS[k]} hour{'s' if k > 1 else ''} before the "
                         f"{_hhmm(tm + 60 * k)} shift change.")
    else:
        raise ValueError(task)
    state = _assemble(facts, L, random.Random(f"ladder/{task}/{split}/{seed}/{i}/{L}/fill"))
    depth = _first_depth(state, [facts[0]])
    req = Request(state=state, qtype="noul", instructions=f"Was valve V-{ids[0]} closed before {_hhmm(cut)}?")
    return Item(f"{task}-L{L}-{split}-{seed}-{i}", req, "true" if before else "false", *SYNTH_LICENSE,
                meta={"task": task, "L": L, "target": f"V-{ids[0]}", "depth": depth})


def ladder(task: str, n: int, seed: int = 0, L: int = 150, split: str = "dev") -> list[Item]:
    return [ladder_item(task, i, seed, L, split) for i in range(n)]
