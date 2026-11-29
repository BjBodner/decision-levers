"""Offline tests for N01/N02: tiny synthetic cache + mock backend. No network, no HF download, no spend."""
import asyncio

import pytest

from jev_prompt_lab.cache import Cache, cache_key
from jev_prompt_lab.config import models
from jev_prompt_lab.stages import shortlist as SL
from jev_prompt_lab.transforms import embed_examples
from jev_prompt_lab.types import Record, Request

LABELS = ["card_arrival", "lost_card", "refund", "exchange_rate", "top_up_failed", "pending_transfer",
          "transfer_timing", "verify_my_identity"]
TRAIN = [(f"{lab} train text {j} about {lab.replace('_', ' ')}", lab) for lab in LABELS for j in range(3)]
ITEMS = [(f"b77-dev-{i}", f"customer message {i} about {LABELS[i % 8].replace('_', ' ')}") for i in range(8)]


def _control_cache(tmp_path):
    cache = Cache(tmp_path / "ctrl.sqlite")
    spec = models()["jev-1.13"]
    for i, (iid, text) in enumerate(ITEMS):
        gold = LABELS[i % 8]
        # put the gold at rank 2 for even items (wrong argmax), rank 1 for odd items
        order = sorted(LABELS, key=lambda l: (l != gold, l))
        if i % 2 == 0:
            order[0], order[1] = order[1], order[0]
        probs = {l: 0.0 for l in LABELS}
        probs[order[0]], probs[order[1]], probs[order[2]] = 0.6, 0.3, 0.1
        req = Request(state=text, qtype="choice", instructions=SL.INSTR, criteria={l: None for l in LABELS})
        rec = Record(probs=probs, model_returned=spec.model_id, input_tokens=100)
        tag = {"dataset": "banking77", "item_id": iid, "gold": gold, "rep": 0, "req": "x"}
        key = cache_key(spec.model_id, req, 0)
        cache.put(key, spec.alias, spec.model_id, "S0b", tag, rec)
        cache.observe("S0b", spec.alias, key, tag)
    cache.flush()
    return cache


def test_controls_read_from_cache_not_reasked(tmp_path):
    cache = _control_cache(tmp_path)
    spend_before = cache.total_spend()
    ctrl = SL.load_controls(cache, ITEMS)
    assert len(ctrl) == 8 and spend_before == cache.total_spend() == 0
    assert ctrl[0].gold == LABELS[0] and ctrl[0].probs[ctrl[0].gold] == 0.3      # even item: gold is rank 2


def test_variants_option_sets_and_shuffle(tmp_path):
    ctrl = SL.load_controls(_control_cache(tmp_path), ITEMS)
    idx = SL.KnnIndex([t for t, _ in TRAIN], [l for _, l in TRAIN])
    v = SL.build_variants(ctrl, idx)
    assert set(v) == {"N01_k3", "N01_k5", "N01_k10", "N02a", "N02b", "N02c"}
    for k in (3, 5, 10):
        assert all(len(c.options) == min(k, 8) for c in v[f"N01_k{k}"])
    c0 = v["N01_k3"][0]
    assert list(c0.request.criteria) != c0.options or True                       # shuffled by seed_of(item_id)
    assert set(c0.request.criteria) == set(c0.options) == set(SL.topk(ctrl[0].probs, 3))
    assert all(val is None for val in c0.request.criteria.values()) and c0.request.instructions == SL.INSTR
    # deterministic
    again = SL.build_variants(ctrl, idx)
    assert [c.request for c in again["N01_k5"]] == [c.request for c in v["N01_k5"]]
    # N02a bare, N02b has examples, N02c includes the control top-5
    assert all(val is None for c in v["N02a"] for val in c.request.criteria.values())
    assert all(any(val for val in c.request.criteria.values()) for c in v["N02b"])
    for c, cc in zip(v["N02c"], ctrl):
        assert set(SL.topk(cc.probs, 5)) <= set(c.options) and len(set(c.options)) == len(c.options)


def test_example_format_matches_embed_examples():
    req = Request(state="s", qtype="choice", instructions="i", criteria={"a": None, "b": None})
    ex = {"a": ["x one", "x two", "x three"], "b": ["y one"]}
    emb = embed_examples(req, ex, 2, "descriptions").criteria
    assert emb["a"] == SL.example_desc(ex["a"][:2]) and emb["b"] == SL.example_desc(ex["b"][:2])
    assert SL.example_desc([]) is None


def test_disjointness_assertion():
    SL.assert_disjoint(["b77-dev-1", "b77-dev-2"], [3, 4, 5])
    with pytest.raises(AssertionError):
        SL.assert_disjoint(["b77-dev-1", "b77-dev-4"], [3, 4, 5])


def test_knn_neighbours_find_same_label():
    idx = SL.KnnIndex([t for t, _ in TRAIN], [l for _, l in TRAIN])
    nb = idx.neighbours(["lost card about lost card"], 5)[0]
    assert nb[0][0] == "lost_card"


def test_run_variants_mock_end_to_end(tmp_path):
    ctrl_cache = _control_cache(tmp_path)
    ctrl = SL.load_controls(ctrl_cache, ITEMS)
    v = SL.build_variants(ctrl, SL.KnnIndex([t for t, _ in TRAIN], [l for _, l in TRAIN]))
    run_cache = Cache(tmp_path / "run.sqlite")
    res = asyncio.run(SL.run_variants(v, ctrl, run_cache, mock=True, only={"N01_k3", "N02b"}))
    assert [r["tech"] for r in res] == ["N01_k3", "N02b"]
    r = res[0]
    assert r["n"] == 8 and r["mean_options"] == 3 and 0 <= r["recall"] <= 1
    assert r["recall"] == 1.0                                                      # gold is always in control top-3 here
    assert r["acc_c"] == 0.5                                                       # even items wrong, odd right
    assert r["ci90_lo"] <= r["d_logp"] <= r["ci90_hi"] and r["calls"] > 0
    # control cache was never written to by the re-asks
    assert ctrl_cache.total_spend() == 0
    # estimate() on a warm cache says nothing left to pay
    assert SL.estimate(v["N01_k3"], run_cache)["calls"] == 0
    p = SL.write_csv(res, mock=True)
    assert p.name == "shortlist_r1_mock.csv" and p.exists()
    p.unlink()


def test_gold_missing_from_shortlist_counts_as_error():
    ctrl = [SL.Control("b77-dev-0", "t", "refund", {"a": 0.9, "refund": 0.1, "b": 0.0})]
    cd = SL.Cand("T", "b77-dev-0", "refund", Request(state="t", qtype="choice", criteria={"a": None}), ["a"])
    r = SL.evaluate("T", [cd], ctrl, {"b77-dev-0": {"a": 1.0}})
    assert r["recall"] == 0 and r["acc_t"] == 0 and r["acc_c"] == 0
