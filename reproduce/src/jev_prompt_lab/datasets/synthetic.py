"""Author-generated sets (the headline data). Fully deterministic given a seed; zero contamination.

Fictional company, invented names, rules-based labels. Release generators + seeds, not copies.
"""
from __future__ import annotations

import random

from ..types import Request
from .base import SYNTH_LICENSE, Item

DEPTS = ["billing", "technical", "sales", "account"]

_OPEN = ["Hi,", "Hello team,", "Hey,", "Good morning,", "To whom it may concern,"]
_NAMES = ["Mira Okafor", "Jonas Tindall", "Priya Valdez", "Tomasz Brandt", "Lena Kowalczyk", "Omar Reyes"]
_BODY = {
    "billing": ["I was charged twice for my {plan} plan this month.",
                "My invoice shows a fee I do not recognise on the {plan} plan.",
                "Please refund the duplicate payment on my {plan} subscription."],
    "technical": ["The {plan} dashboard shows a 500 error whenever I export a report.",
                  "Our integration with the {plan} API times out after the latest update.",
                  "The mobile app crashes on launch since I moved to the {plan} tier."],
    "sales": ["What would it cost to move our team from {plan} to Enterprise?",
              "Do you offer volume discounts above the {plan} seat limit?",
              "Can someone walk us through the upgrade options beyond {plan}?"],
    "account": ["I cannot reset the password on my {plan} account.",
                "Please change the owner email on our {plan} workspace.",
                "Our {plan} login keeps asking me to verify a device I no longer have."],
}
_PLANS = ["Starter", "Team", "Pro", "Scale"]


def tickets(n: int, seed: int, split: str = "dev") -> list[Item]:
    """Support tickets as JSON state, label = department. Fresh seeds per split."""
    rng = random.Random(f"tickets/{split}/{seed}")
    items = []
    for i in range(n):
        dept = rng.choice(DEPTS)
        plan = rng.choice(_PLANS)
        text = f"{rng.choice(_OPEN)} {rng.choice(_BODY[dept]).format(plan=plan)} Thanks, {rng.choice(_NAMES)}"
        state = {"customer_message": text, "plan": plan, "region": rng.choice(["EU", "US", "APAC"])}
        req = Request(state=state, qtype="choice", instructions="Which team should handle this ticket?",
                      criteria={d: None for d in DEPTS})
        items.append(Item(f"tickets-{split}-{seed}-{i}", req, dept, *SYNTH_LICENSE))
    return items


SEVERITY_LEVELS = ["Cosmetic", "Minor annoyance", "Significant disruption", "Business-critical outage"]
_COSMETIC = ["a typo on the invoice footer", "a slightly misaligned logo in the report",
             "an outdated screenshot in the help centre", "an inconsistent font in the welcome email"]
_FUNC = ["the CSV export failing", "scheduled reports skipping runs", "record sync dropping rows",
         "the search page timing out", "login emails arriving hours late", "checkout rejecting valid cards"]
_CALM = ["Just flagging something for the team.", "No rush, but wanted to mention this.",
         "Reporting this for your records."]
_ALARM = ["URGENT!!! This is unacceptable!", "I am furious about this.", "Drop everything and read this now."]
_SHARES = [1, 2, 4, 6, 10, 25, 45, 55, 70, 95]


def severity_rule(cosmetic: bool, share: int, workaround: bool) -> int:
    """Ground truth is a RULE on impact, not on tone: cosmetic=0; <5% with workaround=1; >50% without=3; else 2."""
    if cosmetic:
        return 0
    if share > 50 and not workaround:
        return 3
    if share < 5 and workaround:
        return 1
    return 2


def severity(n: int, seed: int, split: str = "dev") -> list[Item]:
    """Hardened (v2): boundary cases on share/workaround, and tone is independent of the true level."""
    rng = random.Random(f"severity2/{split}/{seed}")
    items = []
    for i in range(n):
        cosmetic = rng.random() < 0.2
        share, workaround = rng.choice(_SHARES), rng.random() < 0.5
        tone = rng.choice(_CALM + _ALARM)
        if cosmetic:
            text = f"{tone} We noticed {rng.choice(_COSMETIC)}."
        else:
            text = (f"{tone} We are seeing {rng.choice(_FUNC)}. It affects roughly {share}% of our users. "
                    + ("There is a manual workaround." if workaround else "There is no workaround."))
        lvl = severity_rule(cosmetic, share, workaround)
        req = Request(state={"customer_message": text}, qtype="score",
                      instructions="How severe is the problem the customer reports?", criteria=list(SEVERITY_LEVELS))
        items.append(Item(f"severity-{split}-{seed}-{i}", req, str(lvl), *SYNTH_LICENSE,
                          meta={"cosmetic": cosmetic, "share": share, "workaround": workaround}))
    return items


_FILLER = ["The shift handover was completed without incident.", "Maintenance logged a routine filter change.",
           "The cafeteria menu was updated for the week.", "A visitor badge was issued at the main gate.",
           "Cooling loop pressure was nominal across the afternoon.", "The east corridor lights were replaced."]


def _hhmm(m: int) -> str:
    return f"{m // 60:02d}:{m % 60:02d}"


def planted_facts(n: int, seed: int, split: str = "dev", distractor_sentences: int = 12) -> list[Item]:
    """Hardened (v2): the cutoff is 10-90 minutes from the target close time, and three DECOY valves closed
    on the opposite side of the cutoff, so a model that grabs any 'closed at' time gets it wrong."""
    rng = random.Random(f"planted2/{split}/{seed}")
    items = []
    for i in range(n):
        ids = rng.sample(range(10, 99), 4)
        target, decoys = f"V-{ids[0]}", [f"V-{d}" for d in ids[1:]]
        t = rng.randrange(9 * 60, 19 * 60)
        gap = rng.choice([10, 20, 40, 90])
        before = rng.random() < 0.5                  # gold = target closed before the cutoff
        cut = t + gap if before else t - gap
        sents = [rng.choice(_FILLER) for _ in range(distractor_sentences)]
        facts = [f"Valve {target} was closed at {_hhmm(t)}."]
        for d in decoys:                             # decoys lie on the OTHER side of the cutoff
            dt = cut + rng.randrange(5, 60) if before else cut - rng.randrange(5, 60)
            facts.append(f"Valve {d} was closed at {_hhmm(max(0, dt))}.")
        for f in facts:
            sents.insert(rng.randrange(len(sents) + 1), f)
        req = Request(state=" ".join(sents), qtype="noul",
                      instructions=f"Was valve {target} closed before {_hhmm(cut)}?")
        items.append(Item(f"planted-{split}-{seed}-{i}", req, "true" if before else "false", *SYNTH_LICENSE))
    return items


def severity_rule_alt(cosmetic: bool, share: int, workaround: bool) -> int:
    """The MISSPECIFIED rule used by N32 (thresholds 10% / 35% instead of 5% / 50%)."""
    if cosmetic:
        return 0
    if share > 35 and not workaround:
        return 3
    if share < 10 and workaround:
        return 1
    return 2
