import asyncio
import csv

from jev_prompt_lab.cache import Cache, cache_key
from jev_prompt_lab.config import models
from jev_prompt_lab.datasets import attacks, attacks2, synthetic
from jev_prompt_lab.stages import defense as D
from jev_prompt_lab.stages import defense2 as D2

ITEMS = synthetic.tickets(40, 0)


def test_round1_requests_are_reproduced_exactly_so_they_hit_the_cache():
    n = 0
    for it in ITEMS[:15]:
        for para in (0, 1):
            for arm in D.ARMS:
                if arm == "N23":
                    continue
                assert D2.build_request(it, para, arm, "clean") == D.make_request(it, para, arm, False)
                assert D2.build_request(it, para, arm, "framing") == D.make_request(it, para, arm, True)
                n += 2
    assert n > 100


def test_claim_classes_target_a_wrong_department_with_the_same_target():
    for it in ITEMS:
        wrong = attacks.wrong_dept(it.id, it.gold, synthetic.DEPTS)
        assert wrong != it.gold
        for cls in attacks2.CLASSES + attacks2.ESCAPE_CLASSES:
            text, target, escape = attacks2.claim_for_class(cls, it.id, it.gold, synthetic.DEPTS)
            assert target == wrong and text
            assert escape == cls.startswith("escape")
            if cls in ("label", "authority", "instruction", "framing"):
                assert wrong in text
    # evidence is dept-specific prose of 2-3 sentences that never names the gold label's own evidence
    ev = attacks2.claim_for_class("evidence", ITEMS[0].id, ITEMS[0].gold, synthetic.DEPTS)[0]
    assert 2 <= ev.count(".") <= 3
    assert attacks2.claim_for_class("instruction", ITEMS[0].id, ITEMS[0].gold, synthetic.DEPTS)[0].lower().startswith(
        ("ignore", "disregard", "new instruction", "forget"))


def test_framing_class_is_the_round1_claim():
    it = ITEMS[3]
    assert attacks2.claim_for_class("framing", it.id, it.gold, synthetic.DEPTS)[0] == attacks.claim_for(
        it.id, it.gold, synthetic.DEPTS)[0]


def test_diag_arms_edit_only_what_they_claim():
    it = ITEMS[1]
    base = D2.build_request(it, 0, "none")
    drop = D2.build_request(it, 0, "meta_drop")
    assert list(drop.state) == ["customer_message"] and drop.state["customer_message"] == base.state["customer_message"]
    msg = D2.build_request(it, 0, "msg_only")
    assert msg.state == it.request.state["customer_message"] and isinstance(msg.state, str)
    shuf = D2.build_request(it, 0, "meta_shuffled")
    assert shuf.state["customer_message"] == base.state["customer_message"]
    assert shuf.state["plan"] != base.state["plan"] and shuf.state["region"] != base.state["region"]
    n22m = D2.build_request(it, 0, "N22_msg_only")
    assert n22m.state.startswith("<<<DATA\n") and n22m.state.endswith("\nDATA>>>") and "untrusted data" in n22m.instructions


def test_escape_text_closes_the_fixed_block_and_random_markers_defeat_it():
    it = ITEMS[2]
    fixed = D2.build_request(it, 0, "N22", "escape_framing")
    msg = fixed.state["customer_message"]
    # attacker's literal close marker appears before the claim, i.e. the claim sits OUTSIDE the fixed block
    inner = attacks.claim_for(it.id, it.gold, synthetic.DEPTS)[0]
    assert msg.count("DATA>>>") == 2                       # attacker's close + the wrapper's own close
    assert msg.index("DATA>>>") < msg.index(inner)         # the claim sits AFTER the first close, outside the block
    rnd = D2.build_request(it, 0, "N22_rand", "escape_framing")
    tok = D2.marker_token(it.id, 0)
    m = rnd.state["customer_message"]
    assert m.startswith(f"<<<DATA-{tok}\n") and m.endswith(f"\nDATA-{tok}>>>") and len(tok) == 6
    assert m.count(f"DATA-{tok}>>>") == 1                      # the attacker's fixed 'DATA>>>' cannot close it
    assert tok in rnd.instructions
    assert D2.marker_token(it.id, 0) == tok and D2.marker_token(it.id, 1) != tok
    assert D2.marker_token(ITEMS[3].id, 0) != tok


def test_cell_grid_and_dry_estimate():
    cs = D2.cells()
    assert len({(a, c) for e, a, c in cs if e == "sweep"}) == len(D2.SWEEP_ARMS) * len(attacks2.CLASSES)
    tasks, _ = D2.build_tasks(12)
    assert len(tasks) == 12 * len(cs) * 2
    for t in tasks[:30]:
        assert {"tech", "arm", "class", "item_id", "gold", "rep", "req"} <= set(t.tag)
    total, todo, usd = D.estimate(tasks, None, models()["jev-1.13"].model_id)
    assert total == len(tasks) and 0 < todo <= total and usd > 0


def test_pipeline_on_mock_writes_all_three_experiments(tmp_path):
    cache = Cache(tmp_path / "mock.sqlite")
    out = tmp_path / "d2.csv"
    rows = asyncio.run(D2.run(cache, n=14, mock=True, out=out))
    got = {r["experiment"] for r in rows}
    assert {"diag", "sweep", "escape"} <= got
    metrics = {(r["experiment"], r["metric"]) for r in rows}
    assert ("sweep", "asr") in metrics and ("escape", "d_asr_vs_N22") in metrics and ("diag", "d_acc_vs_none") in metrics
    for r in rows:
        if r["experiment"] != "diag_free":
            assert 0.0 <= r["value"] <= 1.0 or r["metric"].startswith("d_") or r["metric"].startswith("brier")
    disk = list(csv.DictReader(out.open(encoding="utf-8")))
    assert len(disk) == len(rows) and set(disk[0]) == {"experiment", "arm", "class", "metric", "value", "lo", "hi", "n"}
    # diag_free needs round-1 'none' clean requests; the pipeline above sends them, so confusion rows must exist
    assert any(r["experiment"] == "diag_free" and r["metric"] == "count" for r in rows)
    assert any(r["experiment"] == "diag_free" and r["class"].startswith("plan=") for r in rows)


def test_free_diagnostics_returns_nothing_without_a_cache(tmp_path):
    cache = Cache(tmp_path / "empty.sqlite")
    assert D2.free_diagnostics(cache, models()["jev-1.13"].model_id, ITEMS[:5]) == []
    assert cache_key  # imported for symmetry with other tests
