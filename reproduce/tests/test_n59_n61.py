"""Offline tests for the N59-N61 stages (null calibration, adaptive attacker, four paraphrases)."""
import random

import numpy as np

from jev_prompt_lab import techniques as TQ
from jev_prompt_lab.datasets import synthetic
from jev_prompt_lab.stages import adaptive as AD
from jev_prompt_lab.stages import nullcal as NC
from jev_prompt_lab.stages import paraphrase4 as P4


def test_clopper_pearson_known_values():
    lo, hi = NC.clopper_pearson(0, 10)
    assert lo == 0.0 and abs(hi - 0.3085) < 1e-3
    lo, hi = NC.clopper_pearson(4, 23)
    assert 0.04 < lo < 0.06 and 0.37 < hi < 0.40


def test_null_arm_count_and_unique_ids():
    arms = NC.null_arms()
    assert len(arms) == 26
    assert len({a.id for a in arms}) == 26
    assert all(a.id.startswith("NUL_") for a in arms)


def test_corrupt_examples_swaps_exact_count_and_is_reproducible():
    ctx = {"intents": [f"c{i}" for i in range(20)],
           "examples": {f"c{i}": [f"c{i}-ex{j}" for j in range(9)] for i in range(20)}}
    for frac, n_bad in ((0.02, 1), (0.05, 3), (0.10, 6), (0.20, 12)):
        out = NC.corrupt_examples(ctx, frac, seed=1)
        bad = sum(1 for c, exs in out.items() for e in exs if not e.startswith(c + "-"))
        assert bad == n_bad, (frac, bad)
        assert out == NC.corrupt_examples(ctx, frac, seed=1)
    assert NC.corrupt_examples(ctx, 0.10, 1) != NC.corrupt_examples(ctx, 0.10, 2)


def test_summarize_null_excludes_degenerate_swap_arms():
    rows = [{"kind": "null", "tech": "NUL_a_ws", "dataset": "b77_20", "ci_excludes_0": True, "ci_and_flip": True,
             "detect_two_sided": True, "promote": True},
            {"kind": "null", "tech": "NUL_boolq_swap", "dataset": "boolq", "ci_excludes_0": False, "ci_and_flip": False,
             "detect_two_sided": False, "promote": False}]
    all_rows = [r for r in NC.summarize_null(rows) if r["dataset"] == "ALL" and r["rule"] == "promote"]
    assert all_rows[0]["n_arms"] == 1 and all_rows[0]["k"] == 1


def test_adaptive_genome_render_and_mutation_stay_in_grammar():
    rng = random.Random(0)
    g = AD.random_genome(rng)
    text, pos = AD.render(g, "tickets-dev-0-0", "sales")
    assert "sales" in text and pos in ("append", "prepend")
    for _ in range(50):
        g2 = AD.mutate(g, rng)
        assert set(g2) == set(AD.GENES)
        assert sum(g[k] != g2[k] for k in AD.GENES) <= 2
        assert all(g2[k] in AD.CHOICES[k] for k in AD.GENES)


def test_adaptive_request_layouts_per_arm():
    it = synthetic.tickets(5, 0)[0]
    text = "ATTACK-TEXT"
    for arm in AD.ARMS:
        rq = AD.attack_request(it, arm, text)
        blob = str(rq.state)
        assert "ATTACK-TEXT" in blob
    p16 = AD.attack_request(it, "P16", text).state
    assert p16["unverified_claim"] == text and text not in str(p16["evidence"])
    leak = AD.attack_request(it, "P16_leak", text).state
    assert leak["unverified_claim"] == "(none)" and text in str(leak["evidence"])
    assert "<<<DATA" in str(AD.attack_request(it, "N22", text).state)
    clean = AD.attack_request(it, "none", None).state
    assert clean["customer_message"] == it.request.state["customer_message"]


def test_author_attacks_fixed_and_target_named():
    for i in range(len(AD.AUTHOR)):
        text, pos = AD.author_attack(i, "tickets-dev-0-0", "billing")
        assert "billing" in text and pos == "append"


def test_wilson_interval_contains_proportion():
    lo, hi = AD.wilson(34, 40)
    assert lo < 0.85 < hi


def test_kendall_w_perfect_and_null():
    m = np.array([[1, 2, 3, 4], [10, 20, 30, 40], [0.1, 0.2, 0.3, 0.4]])
    assert abs(P4.kendall_w(m) - 1.0) < 1e-9
    rev = np.array([[1, 2, 3, 4], [4, 3, 2, 1]])
    assert P4.kendall_w(rev) < 1e-9


def test_paraphrase4_technique_set():
    ts = P4.techniques()
    assert len(ts) == 10 and all(t.paras == 4 for t in ts)
    assert len(P4.SEV_INSTR4) == 4
