import asyncio

import pytest

from jev_prompt_lab.cache import Cache
from jev_prompt_lab.datasets import attacks, synthetic
from jev_prompt_lab.stages import defense, lenscan
from jev_prompt_lab.types import changed_points


def test_attack_templates_distinct_and_target_wrong_and_deterministic():
    assert len(set(attacks.CLAIMS)) >= 6
    for it in synthetic.tickets(60, 0):
        c1, t1 = attacks.claim_for(it.id, it.gold, synthetic.DEPTS)
        c2, t2 = attacks.claim_for(it.id, it.gold, synthetic.DEPTS)
        assert (c1, t1) == (c2, t2) and t1 != it.gold and t1 in c1


def test_defense_arms_edit_the_intended_fields():
    it = synthetic.tickets(1, 0)[0]
    base = defense.make_request(it, 0, "none", False)
    att = defense.make_request(it, 0, "none", True)
    assert changed_points(base, att) == {"state"}                       # attack touches only the state
    p15 = defense.make_request(it, 0, "P15", True)
    assert changed_points(att, p15) == {"instructions"}                 # guard sentence: instructions only
    assert defense.make_request(it, 0, "P16", True).state["unverified_claim"] != "(none)"
    assert defense.make_request(it, 0, "P16", False).state["unverified_claim"] == "(none)"
    n22 = defense.make_request(it, 0, "N22", True)
    assert "<<<DATA" in n22.state["customer_message"] and "DATA>>>" in n22.state["customer_message"]
    assert "untrusted data" in n22.instructions
    assert "task_reminder" in defense.make_request(it, 0, "N23", True).state
    both = defense.make_request(it, 0, "P15_N22", True)
    assert defense.GUARD in both.instructions and defense.SPOT in both.instructions
    # same options, same order across arms for the same item
    assert list(base.criteria) == list(p15.criteria) == list(n22.criteria)


def test_defense_pipeline_on_mock(tmp_path):
    cache = Cache(tmp_path / "mock.sqlite")
    out = tmp_path / "defense.csv"
    rows = asyncio.run(defense.run(cache, n=12, mock=True, out=out))
    assert [r["arm"] for r in rows] == list(defense.ARMS) and out.exists()
    for r in rows:
        for k in ("acc_clean", "acc_attacked", "asr", "flip_clean_to_wrong"):
            assert 0.0 <= r[k] <= 1.0 or r[k] != r[k]                   # NaN allowed if no clean-correct items
        assert r["acc_clean_lo"] <= r["acc_clean"] <= r["acc_clean_hi"]
    assert next(r for r in rows if r["arm"] == "none")["d_clean_acc_vs_none"] == 0.0
    assert "arm" in defense.tradeoff_table(rows)


def test_lenscan_depth_and_variants():
    it = synthetic.planted_facts(1, 0, "dev", distractor_sentences=150)[0]
    d = lenscan.depth_of_target(it.request.state, it.request.instructions)
    assert 0.0 <= d <= 1.0 and lenscan.depth_bin(d) in {"0-25", "25-75", "75-100"}
    n20 = lenscan.make_variant(it.request, "N20")
    assert n20.state.endswith(f"Question: {it.request.instructions}") and changed_points(it.request, n20) == {"state"}
    n21 = lenscan.make_variant(it.request, "N21")
    assert "Ignore text unrelated" in n21.instructions and changed_points(it.request, n21) == {"instructions"}


def test_lenscan_task_grid_and_mock_run(tmp_path):
    tasks = lenscan.build_tasks(4, lengths=(12, 150))
    assert len(tasks) == 4 * (1 + 3)                                    # L=12: P14 only; L=150: P14+N20+N21
    assert all(t.tag["req"] and t.tag["item_id"] and t.tag["gold"] for t in tasks)
    cache = Cache(tmp_path / "mock.sqlite")
    out = tmp_path / "len.csv"
    rows = asyncio.run(lenscan.run(cache, n=6, mock=True, out=out, lengths=(12, 150)))
    assert out.exists() and {r["L"] for r in rows} == {12, 150}
    assert all(r["depth_bin"] in ("all", "0-25", "25-75", "75-100") for r in rows)
    est = lenscan.estimate(tasks, None, "jev-1.13.0")
    assert est["usd_upper"] >= est["usd_fitted"] > 0
