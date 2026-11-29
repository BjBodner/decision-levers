"""Offline tests for the round-6 additions: effect floor, production-transfer helpers, abstention metrics."""
import numpy as np

from jev_prompt_lab import screen
from jev_prompt_lab.stages import abstain as AB
from jev_prompt_lab.stages import prodtransfer as PT


def _rows(delta: float, n: int = 120):
    rows = []
    for i in range(n):
        for para in (0, 1):
            pc = {"a": 0.5, "b": 0.5}
            pt = {"a": min(0.5 + delta, 0.99), "b": max(0.5 - delta, 0.01)}
            rows.append({"item": f"i{i}", "para": para, "gold": "a", "pc": pc, "pt": pt, "tokc": 10, "tokt": 12})
    return rows


def test_effect_floor_blocks_small_but_significant_effects():
    tech = screen.Technique("T", "ds", lambda *a: None)
    small = screen.summarize(tech, _rows(0.03), aa_flip=None)       # d_logp ~ +0.058: above the 0.04 floor
    tiny = screen.summarize(tech, _rows(0.01), aa_flip=None)        # d_logp ~ +0.02: significant but below the floor
    assert tiny["d_logp"] < screen.EFFECT_FLOOR and not tiny["promote_floor"]
    assert small["d_logp"] >= screen.EFFECT_FLOOR and small["promote_floor"]
    assert "promote" in small and "harm_floor" in small


def test_macro_f1_perfect_and_wrong():
    assert PT.macro_f1(["a", "b"], ["a", "b"]) == 1.0
    assert PT.macro_f1(["b", "a"], ["a", "b"]) == 0.0


def test_auroc_ties_and_order():
    assert AB.auroc(np.array([0.9, 0.8]), np.array([0.1, 0.2])) == 1.0
    assert AB.auroc(np.array([0.5]), np.array([0.5])) == 0.5
