"""Request / Record types and the six injection points."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from typing import Any

QTYPES = ("choice", "score", "noul", "box")

# The plan's six injection points. option_order is tracked separately so that a
# permutation is never mistaken for an edit to option names.
POINTS = ("instructions", "option_names", "option_descriptions", "state", "assets", "option_order")


@dataclass(frozen=True)
class Request:
    """One question about one state. r = (s, q, A) with q = (type, instructions, criteria)."""
    state: Any
    qtype: str
    instructions: str | None = None
    criteria: Any = None            # choice: {name: desc|None}; score: [levels]; noul: {"true","false"}|None
    assets: dict | None = None

    def question(self) -> dict:
        q: dict[str, Any] = {"type": self.qtype}
        if self.instructions is not None:
            q["instructions"] = self.instructions
        if self.criteria is not None:
            q["criteria"] = self.criteria
        return q

    def wire(self, model_id: str) -> dict:
        body: dict[str, Any] = {"model": model_id, "state": self.state, "questions": {"q": self.question()}}
        if self.assets:
            body["assets"] = self.assets
        return body

    def option_names(self) -> list[str]:
        if self.qtype == "choice" and isinstance(self.criteria, dict):
            return list(self.criteria)
        if self.qtype == "noul":
            return ["true", "false"]
        if self.qtype == "score" and isinstance(self.criteria, list):
            return [str(i) for i in range(len(self.criteria))]
        return []


def _crit_parts(c: Any):
    if isinstance(c, dict):
        return frozenset(c), dict(c), list(c)
    return None, c, None


def changed_points(a: Request, b: Request) -> set[str]:
    """Which injection points differ between two requests (used to test that a transform is surgical)."""
    out: set[str] = set()
    if a.instructions != b.instructions:
        out.add("instructions")
    an, ad, ao = _crit_parts(a.criteria)
    bn, bd, bo = _crit_parts(b.criteria)
    if an != bn:
        out.add("option_names")
    if ad != bd and an == bn:
        out.add("option_descriptions")
    elif ad != bd:
        out.add("option_descriptions")
    if an == bn and ao != bo:
        out.add("option_order")
    if a.state != b.state:
        out.add("state")
    if a.assets != b.assets:
        out.add("assets")
    return out


@dataclass
class Record:
    """What a backend returns: a probability per option, keyed by option NAME (so permutations map back for free)."""
    probs: dict[str, float]
    model_returned: str
    input_tokens: int
    output_tokens: int = 0
    latency_s: float = 0.0
    ts: float = 0.0

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @staticmethod
    def from_json(s: str) -> "Record":
        return Record(**json.loads(s))

    def argmax(self) -> str:
        return max(self.probs, key=self.probs.get)


def now() -> float:
    return time.time()
