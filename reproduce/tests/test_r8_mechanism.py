"""Offline tests for the round-8 mechanism stage (N101, N102, N103, N104, N110). No network, no paid calls: the mock
backend runs into a temporary cache."""
import asyncio
import csv
import re

import numpy as np
import pytest

from jev_prompt_lab.backends.base import parse_decision_response
from jev_prompt_lab.cache import Cache, cache_key
from jev_prompt_lab.config import models
from jev_prompt_lab.datasets.base import Item
from jev_prompt_lab.stages import prodtransfer as PT
from jev_prompt_lab.stages import r8_mechanism as R
from jev_prompt_lab.types import Request

MODEL = "jev-1.13.0"


def make_ns(n_cls: int = 8, pool_n: int = 30, n_items: int = 12, name: str = "syn") -> PT.NS:
    """Synthetic multi-class task. Classes 0 and 1 share vocabulary (confusable pair); every class has its own words."""
    opts = [f"cls{c}" for c in range(n_cls)]
    pool, items = {}, []
    for c, o in enumerate(opts):
        words = f"uniq{c}a uniq{c}b uniq{c}c" + (" pairx pairy pairz" if c in (0, 1) else "")
        pool[o] = [f"{words} tok{c}_{j}" for j in range(pool_n)]
        for i in range(n_items // n_cls + 1):
            items.append((f"{words} qry{c}_{i}", o))
    items = items[:n_items] if n_items >= n_cls else items
    crit = {o: None for o in opts}
    its = [Item(f"{name}-{i}", Request(state=t, qtype="choice", instructions="Which class?", criteria=dict(crit)), g, "x", "y")
           for i, (t, g) in enumerate(items)]
    d = {"name": name, "opts": opts, "instr": ["Which class is this?", "What class does this belong to?"], "pool": pool,
         "items": its, "note": "synthetic"}
    return PT.NS(d)


@pytest.fixture(scope="module")
def ns():
    return make_ns()


def key(req) -> str:
    return cache_key(MODEL, req)


def _shown_texts(req) -> dict[str, list[str]]:
    """option name -> example texts parsed out of the criteria text."""
    out = {}
    for name, desc in req.criteria.items():
        out[name] = re.findall(r'"([^"]+)"', desc) if desc else []
    return out


def true_class(ns, text: str) -> str:
    for o, ts in ns.d["pool"].items():
        if text in ts:
            return o
    raise KeyError(text)


# ---------------------------------------------------------------------------------------------- retrieval primitives

def test_shown_set_matches_prodtransfer_gk_arm(ns):
    gk = PT.gk_arm(ns, 20, 100)
    clean_ctl = R.corrupted_arm(ns, R.pick_top(0))             # no corruption -> treatment must equal the clean request
    for item in ns.items[:6]:
        for para in (0, 1):
            bare, ref = gk(None, item, para)
            ctl, trt = clean_ctl(None, item, para)
            assert key(ctl.reqs[0]) == key(ref.reqs[0]) == key(trt.reqs[0])
            assert key(bare.reqs[0]) == key(ns.base(item, para))


def test_names_variants_reuse_the_cached_requests(ns):
    gk = PT.gk_arm(ns, 20, 100)
    item = ns.items[3]
    bare, ref = gk(None, item, 1)
    assert key(R.variant_arm(ns, "names", False, item, 1).reqs[0]) == key(bare.reqs[0])
    assert key(R.variant_arm(ns, "names", True, item, 1).reqs[0]) == key(ref.reqs[0])


def test_cap_per_label_and_fill(ns):
    pool = ns.pool(100)
    item = ns.items[0]
    sh = R.shown_indices(ns, item, pool, 20)
    assert len(sh) <= 20 and max(np.bincount([ns.opts.index(pool[0][i]) for i in sh])) <= 3
    filled = R.shown_indices(ns, item, pool, 20, fill=True)
    assert len(filled) == 20                                   # 8 classes x 3 slots = 24 >= 20
    assert max(np.bincount([ns.opts.index(pool[0][i]) for i in filled])) <= 3
    loo = R.shown_indices(ns, item.request.state, pool, 20, exclude=sh[0])
    assert sh[0] not in loo


# ---------------------------------------------------------------------------------------------- corruption counts

@pytest.mark.parametrize("frac,expected", [(0.0, 0), (0.10, 2), (0.20, 4), (0.40, 8)])
def test_shown_noise_rate_is_exact_when_20_are_shown(ns, frac, expected):
    meta = {}
    make = R.corrupted_arm(ns, R.pick_frac(frac), "uniform", fill=True, meta=meta)
    for item in ns.items:
        ctl, trt = make(None, item, 0)
        m = meta[item.id]
        assert m["S"] == 20 and m["n_wrong"] == expected and m["realised"] == frac
        # independent check on the REQUEST: shown examples whose displayed label is not their true class
        wrong = sum(true_class(ns, t) != o for o, ts in _shown_texts(trt.reqs[0]).items() for t in ts)
        assert wrong == expected
        assert sum(len(ts) for ts in _shown_texts(trt.reqs[0]).values()) == 20
        assert sum(true_class(ns, t) != o for o, ts in _shown_texts(ctl.reqs[0]).items() for t in ts) == 0
    st = R.shown_stats(meta)
    assert st["shown_wrong_min"] == st["shown_wrong_max"] == frac and st["shown_wrong_mean"] == pytest.approx(frac)
    assert st["items_exact"] == 1.0


def test_count_is_round_half_up_of_frac_times_S(ns):
    meta = {}
    make = R.corrupted_arm(ns, R.pick_frac(0.2), "uniform", fill=False, meta=meta)      # S can be < 20 here
    for item in ns.items:
        make(None, item, 0)
    for m in meta.values():
        assert m["n_wrong"] == R.half_up(0.2 * m["S"])
        assert abs(m["realised"] - 0.2) <= 0.5 / m["S"] + 1e-12
    assert R.half_up(2.5) == 3 and R.half_up(0.4 * 17) == 7


@pytest.mark.parametrize("k", [1, 3])
def test_rank_targeted_corruption_counts_and_ranks(ns, k):
    item = ns.items[2]
    pool = ns.pool(100)
    shown = R.shown_indices(ns, item, pool, 20)
    top = R.pick_top(k)(ns, item, len(shown))
    assert top == list(range(k))
    new = R.corrupt_labels(ns, item, pool, shown, top, "uniform")
    changed = [r for r in range(len(shown)) if new[r] != pool[0][shown[r]]]
    assert changed == top                                      # exactly the targeted ranks, nothing else
    rnd = R.pick_random(k)(ns, item, len(shown))
    assert len(rnd) == k and len(set(rnd)) == k and all(0 <= r < len(shown) for r in rnd)
    new_r = R.corrupt_labels(ns, item, pool, shown, rnd, "uniform")
    assert [r for r in range(len(shown)) if new_r[r] != pool[0][shown[r]]] == sorted(rnd)


def test_random_ranks_are_spread_and_deterministic(ns):
    S = 17
    first = [R.pick_random(1)(ns, type("I", (), {"id": f"it{i}"})(), S)[0] for i in range(300)]
    assert len(set(first)) > 10                                # not stuck on one rank
    again = [R.pick_random(1)(ns, type("I", (), {"id": f"it{i}"})(), S)[0] for i in range(300)]
    assert first == again


def test_corruption_is_nested_across_levels_and_paraphrases(ns):
    item = ns.items[1]
    sets, labs = [], []
    for fr in (0.1, 0.2, 0.4):
        meta = {}
        R.corrupted_arm(ns, R.pick_frac(fr), "uniform", fill=True, meta=meta)(None, item, 0)
        sets.append(set(meta[item.id]["ranks"]))
    assert sets[0] <= sets[1] <= sets[2] and [len(s) for s in sets] == [2, 4, 8]
    a, b = {}, {}
    R.corrupted_arm(ns, R.pick_frac(0.4), "uniform", fill=True, meta=a)(None, item, 0)
    R.corrupted_arm(ns, R.pick_frac(0.4), "uniform", fill=True, meta=b)(None, item, 1)
    assert a[item.id] == b[item.id]                            # same corruption for both paraphrases


def test_wrong_labels_never_equal_truth_and_cover_other_classes(ns):
    seen = set()
    for i in range(200):
        w = R.wrong_label(ns, "x", i, "cls3", "uniform")
        assert w != "cls3" and w in ns.opts
        seen.add(w)
    assert seen == set(ns.opts) - {"cls3"}


def test_confusable_noise_picks_the_nearest_class_centroid(ns):
    near = R._nearest_other_class(ns, 100)
    labels = ns.pool(100)[0]
    for i, l in enumerate(labels):
        if l == "cls0":
            assert near[i] == "cls1"                           # cls0/cls1 share vocabulary
        if l == "cls1":
            assert near[i] == "cls0"
        assert near[i] != l
    idx = labels.index("cls0")
    assert R.wrong_label(ns, "it", idx, "cls0", "confusable") == "cls1"
    # all wrong labels under confusable noise come from the nearest-class rule, not uniform draws
    meta = {}
    make = R.corrupted_arm(ns, R.pick_frac(0.4), "confusable", fill=True, meta=meta)
    for item in ns.items:
        make(None, item, 0)
    pool = ns.pool(100)
    for item in ns.items:
        shown = R.shown_indices(ns, item, pool, 20, fill=True)
        for r in meta[item.id]["ranks"]:
            assert meta[item.id]["wrong_labels"][meta[item.id]["ranks"].index(r)] == near[shown[r]]


def test_corrupted_requests_differ_from_control_only_in_labels(ns):
    item = ns.items[0]
    ctl, trt = R.corrupted_arm(ns, R.pick_top(1))(None, item, 0)
    a, b = ctl.reqs[0], trt.reqs[0]
    assert a.state == b.state and a.instructions == b.instructions and list(a.criteria) == list(b.criteria)
    ea = sorted(t for ts in _shown_texts(a).values() for t in ts)
    eb = sorted(t for ts in _shown_texts(b).values() for t in ts)
    assert ea == eb and key(a) != key(b)


# ---------------------------------------------------------------------------------------------- copying metrics

def test_copy_metrics_exact():
    meta = {"i1": {"wrong_labels": ["b"], "rest_majority": "a", "nbr_gold": True},
            "i2": {"wrong_labels": ["c"], "rest_majority": "a", "nbr_gold": False}}
    rows = [{"item": "i1", "gold": "a", "pc": {"a": .9, "b": .1, "c": 0}, "pt": {"a": .2, "b": .8, "c": 0}},     # copied b
            {"item": "i2", "gold": "a", "pc": {"a": .9, "b": .1, "c": 0}, "pt": {"a": .7, "b": .0, "c": .3}},   # stayed on majority
            {"item": "i1", "gold": "b", "pc": {"a": .1, "b": .9, "c": 0}, "pt": {"a": .1, "b": .9, "c": 0}}]    # b is gold here
    m = R.copy_metrics(rows, meta)
    assert m["copy_rate_t"] == pytest.approx(2 / 3) and m["copy_rate_c"] == pytest.approx(1 / 3)
    assert m["copy_excess"] == pytest.approx(1 / 3)
    assert m["copy_harm_t"] == pytest.approx(1 / 3)           # row 3 follows the corrupted label but it is the gold
    assert m["maj_rate_t"] == pytest.approx(1 / 3) and m["maj_rate_c"] == pytest.approx(2 / 3)
    assert m["p_wrong_t"] == pytest.approx((0.8 + 0.3 + 0.9) / 3) and m["moved_to_wrong_share"] == 1.0   # only row 1 changed its argmax, and it moved to the corrupted label
    assert m["n_rows_corrupt"] == 3


# ---------------------------------------------------------------------------------------------- N101 id maps and scoring

def test_class_ids_are_a_fixed_bijection(ns):
    ids = R.class_ids(ns)
    assert set(ids) == set(ns.opts) and len(set(ids.values())) == len(ns.opts)
    assert all(re.fullmatch(r"option_\d{2}", v) for v in ids.values())
    assert sorted(ids.values()) == [f"option_{i:02d}" for i in range(1, len(ns.opts) + 1)]
    assert R.class_ids(ns) == ids and ids != {o: f"option_{i + 1:02d}" for i, o in enumerate(ns.opts)}   # not the identity


def test_flip_names_is_a_derangement(ns):
    fl = R.flip_names(ns)
    assert set(fl) == set(ns.opts) and set(fl.values()) == set(ns.opts)
    assert all(k != v for k, v in fl.items())
    two = make_ns(n_cls=2, pool_n=10, n_items=4, name="two")
    assert R.flip_names(two) == {"cls0": "cls1", "cls1": "cls0"}              # binary: names swapped


def test_abstract_arm_shows_examples_under_ids_and_maps_back(ns):
    ids = R.class_ids(ns)
    inv = {v: k for k, v in ids.items()}
    item = ns.items[4]
    arm = R.variant_arm(ns, "abs", True, item, 0)
    req = arm.reqs[0]
    assert set(req.criteria) == set(ids.values())
    # same positional order as the base request
    assert [inv[n] for n in req.criteria] == list(ns.base(item, 0).criteria)
    shown = _shown_texts(req)
    assert any(shown.values())
    for idname, texts in shown.items():
        assert all(true_class(ns, t) == inv[idname] for t in texts)           # examples sit under THEIR class's id
    p = {n: 0.01 for n in req.criteria}
    p[ids["cls5"]] = 0.9
    out = arm.combine([p])
    assert set(out) == set(ns.opts) and max(out, key=out.get) == "cls5" and out["cls5"] == 0.9
    ctrl = R.variant_arm(ns, "abs", False, item, 0)
    assert all(d is None for d in ctrl.reqs[0].criteria.values()) and set(ctrl.reqs[0].criteria) == set(ids.values())


def test_flipped_arm_examples_contradict_names_and_scoring_uses_true_class(ns):
    fl = R.flip_names(ns)
    inv = {v: k for k, v in fl.items()}                       # displayed name -> class it really stands for
    item = ns.items[5]
    arm = R.variant_arm(ns, "flip", True, item, 0)
    req = arm.reqs[0]
    assert set(req.criteria) == set(ns.opts)                  # the names are the original names, redistributed
    for name, texts in _shown_texts(req).items():
        for t in texts:
            assert true_class(ns, t) == inv[name] and true_class(ns, t) != name      # label contradicts the name
    # a model that follows the EXAMPLES (picks the option under which the nearest example sits) is scored correct ...
    best_name = max(_shown_texts(req), key=lambda n: sum(true_class(ns, t) == item.gold for t in _shown_texts(req)[n]))
    follow = arm.combine([{n: (0.9 if n == best_name else 0.01) for n in req.criteria}])
    assert max(follow, key=follow.get) == item.gold
    # ... and a model that follows the NAMES (picks the option called like the gold class) is scored wrong
    by_name = arm.combine([{n: (0.9 if n == item.gold else 0.01) for n in req.criteria}])
    assert max(by_name, key=by_name.get) == inv[item.gold] != item.gold
    ex = R.n101_extra(R.RTech("t", "syn", None, ns=ns, params={"scheme_c": "names", "scheme_t": "flip+ex"}),
                      [{"gold": item.gold, "pc": by_name, "pt": by_name}])
    assert ex["name_follow_t"] == 1.0 and np.isnan(ex["name_follow_c"])


def test_n101_technique_set_and_controls(ns):
    techs = R.n101_techs(ns, 12, 2)
    ids = {t.id.split("N101_")[-1] for t in techs if t.kind == "pair"}
    assert ids == {k for k, *_ in R.N101_PAIRS}
    t = next(t for t in techs if t.id.endswith("abs_gk_vs_abs_bare"))
    c, tr = t.make(None, ns.items[0], 0)
    assert all(d is None for d in c.reqs[0].criteria.values()) and any(d for d in tr.reqs[0].criteria.values())
    t2 = next(t for t in techs if t.id.endswith("flip_gk_vs_names_gk"))
    c2, _ = t2.make(None, ns.items[0], 0)
    assert key(c2.reqs[0]) == key(PT.gk_arm(ns, 20, 100)(None, ns.items[0], 0)[1].reqs[0])      # cached control


# ---------------------------------------------------------------------------------------------- N103 pool cleaning

def test_pool_noise_is_exactly_30_percent_and_flag_stats_exact():
    ns = make_ns(pool_n=30)
    P = 20
    clean, noisy = ns.pool(P), ns.pool(P, 0.30, 1)
    N = len(clean[0])
    bad = [i for i in range(N) if clean[0][i] != noisy[0][i]]
    assert len(bad) == round(0.30 * N)
    # an imperfect detector: finds 3/4 of the corrupted items and wrongly flags 5 clean ones
    good = [i for i in range(N) if i not in set(bad)]
    found, false_pos = bad[: len(bad) * 3 // 4], good[:5]
    probs = []
    for i in range(N):
        p = {o: 0.01 for o in ns.opts}
        if i in found or i in false_pos:
            tgt = next(o for o in ns.opts if o != noisy[0][i])
            p[tgt] = 0.95
        else:
            p[noisy[0][i]] = 0.95
        probs.append(p)
    st = R.flag_stats(probs, noisy[0], clean[0], taus=(0.5, 0.9))
    s = st[0]
    assert s["n_corrupted"] == len(bad) and s["n_flagged"] == len(found) + 5 and s["tp"] == len(found)
    assert s["precision"] == pytest.approx(len(found) / (len(found) + 5)) and s["recall"] == pytest.approx(len(found) / len(bad))
    assert s["clean_dropped_share"] == pytest.approx(5 / len(good))
    assert s["noise_after"] == pytest.approx((len(bad) - len(found)) / (N - len(found) - 5))
    assert st[1]["n_flagged"] == s["n_flagged"] and s["auroc"] > 0.8
    assert R.flag_items(probs, noisy[0], 0.96) == []                                  # 0.95 does not exceed tau
    p2 = [{"a": 0.6, "b": 0.4}, {"a": 0.6, "b": 0.4}]
    assert R.flag_items(p2, ["a", "b"], 0.5) == [1] and R.flag_items(p2, ["a", "b"], 0.7) == []


def test_auroc_basic():
    assert R.auroc([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]) == 1.0
    assert R.auroc([0.1, 0.2, 0.9, 0.8], [1, 1, 0, 0]) == 0.0
    assert R.auroc([0.5, 0.5], [1, 0]) == 0.5 and np.isnan(R.auroc([0.5], [1]))


def test_cleaned_pool_never_shows_dropped_items_and_proxy_flags():
    ns = make_ns(pool_n=30, name="synclean")
    P = 20
    noisy = ns.pool(P, 0.30, 1)
    drop = set(range(0, len(noisy[0]), 3))
    cleaned = R.subset_pool(noisy, [i for i in range(len(noisy[0])) if i not in drop])
    dropped_texts = {noisy[1][i] for i in drop}
    make = R.pool_pair_arm(ns, noisy, cleaned)
    for item in ns.items:
        _c, t = make(None, item, 0)
        shown = {x for ts in _shown_texts(t.reqs[0]).values() for x in ts}
        assert shown and not (shown & dropped_texts)
    techs = R.n103_techs(ns, 12, 2, flagged=None)             # dry proxy: oracle drop
    assert {t.params["comparison"] for t in techs if t.kind == "pair"} == {"clean_vs_noisy30", "clean_vs_cleaned", "noisy_vs_cleaned", "clean_vs_oracle"}
    ref = next(t for t in techs if t.kind == "ref")
    assert ref.params["comparison"] == "bare_vs_gk20_P20"


def test_pool_scoring_requests_hide_the_label_and_audit_table():
    ns = make_ns(pool_n=30, name="synaudit")
    pool = ns.pool(20, 0.30, 1)
    reqs = R.pool_requests(ns, pool, "bare")
    assert len(reqs) == len(pool[1])
    for r, t in zip(reqs, pool[1]):
        assert r.state == t and all(d is None for d in r.criteria.values()) and set(r.criteria) == set(ns.opts)
    loo = R.pool_requests(ns, pool, "loo")
    assert any(any(d for d in r.criteria.values()) for r in loo)
    assert all(t not in {x for ts in _shown_texts(r).values() for x in ts} for r, t in zip(loo, pool[1]))   # leave-one-out
    rows = [("a", "t1"), ("a", "t2"), ("b", "t3"), ("a", "t4")]
    probs = [{"a": 0.97, "b": 0.03}, {"a": 0.05, "b": 0.95}, {"a": 0.4, "b": 0.6}, {"a": 0.02, "b": 0.98}]
    fl, summ = R.audit_table(rows, probs, tau=0.9, top=10)
    assert [r["text"] for r in fl] == ["t4", "t2"] and summ["n_flagged"] == 2 and fl[0]["rank_of_given"] == 2


# ---------------------------------------------------------------------------------------------- N104

def _resp(model_returned="jev-1.13.0", names=("A", "B")):
    return {"model": model_returned, "answers": {"q": {"type": "choice", "probabilities": {n: 1 / len(names) for n in names}},
                                                  "c1": {"type": "noul", "noul": 0.2}}, "usage": {"input_tokens": 500}}


def test_multirequest_wire_order_and_backward_compatibility(ns):
    b = ns.base(ns.items[0], 0)
    solo = R.as_multi(b)
    assert solo.wire(MODEL) == b.wire(MODEL) and key(solo) == key(b)            # zero companions == the plain request
    m = R.as_multi(b, R.GENERIC_QS[:3])
    qs = m.wire(MODEL)["questions"]
    assert list(qs) == ["q", "c1", "c2", "c3"] and qs["q"] == b.question()
    last = R.as_multi(b, R.GENERIC_QS[:3], probe_last=True).wire(MODEL)["questions"]
    assert list(last) == ["c1", "c2", "c3", "q"]
    assert key(m) != key(b) and key(m) != key(R.as_multi(b, R.GENERIC_QS[:3], True))
    assert m.option_names() == b.option_names()
    rec = parse_decision_response(m, _resp(names=tuple(b.option_names())), 0.0)           # backend reads only "q"
    assert set(rec.probs) == set(b.option_names()) and rec.input_tokens == 500
    assert qs["c3"]["criteria"] == ["not urgent", "somewhat urgent", "very urgent"] and "criteria" not in qs["c1"]


def test_fan_leak_overlap_and_pack_arms(ns):
    item = ns.items[2]
    b = ns.base(item, 0)
    c, t = R.fan_arm(ns, 4)(None, item, 0)
    assert key(c.reqs[0]) == key(b) and list(t.reqs[0].wire(MODEL)["questions"]) == ["q", "c1", "c2", "c3"]
    c, t = R.leak_arm(ns)(None, item, 0)
    qs = t.reqs[0].wire(MODEL)["questions"]
    assert all(d is None for d in qs["q"]["criteria"].values()) and any(qs["ex"]["criteria"].values())      # probe bare, companion has examples
    c, t = R.leak_arm(ns, reverse=True)(None, item, 0)
    qs = t.reqs[0].wire(MODEL)["questions"]
    assert any(qs["q"]["criteria"].values()) and all(d is None for d in qs["bare"]["criteria"].values())
    assert key(c.reqs[0]) == key(PT.gk_arm(ns, 20, 100)(None, item, 0)[1].reqs[0])
    c, t = R.overlap_arm(ns)(None, item, 0)
    assert re.fullmatch(r"Is this text about cls\d\?", t.reqs[0].wire(MODEL)["questions"]["ov"]["instructions"])
    gm = {}
    c, t = R.pack_arm(ns, 3, gm)(None, item, 1)
    w = t.reqs[0].wire(MODEL)
    assert list(w["state"]) == ["item_1", "item_2", "item_3"] and w["state"]["item_1"] == item.request.state
    assert list(w["questions"]) == ["q", "q2", "q3"] and w["questions"]["q"]["instructions"].endswith("Consider only item_1.")
    assert w["questions"]["q3"]["instructions"].endswith("Consider only item_3.")
    assert gm[(item.id, 1)][0] == item.id and len(gm[(item.id, 1)]) == 3
    c1, t1 = R.pack_arm(ns, 1, {})(None, item, 0)
    assert list(t1.reqs[0].wire(MODEL)["questions"]) == ["q"] and key(c1.reqs[0]) == key(ns.base(item, 0))


def test_tv_distance_and_n104_extra(ns):
    assert R.tv_distance({"a": 1.0, "b": 0.0}, {"a": 0.5, "b": 0.5}) == 0.5
    assert R.tv_distance({"a": 1.0}, {"b": 1.0}) == 1.0
    rows = [{"item": "x", "para": 0, "pc": {"a": 1.0, "b": 0.0}, "pt": {"a": 0.8, "b": 0.2}, "tokc": 300, "tokt": 800},
            {"item": "y", "para": 0, "pc": {"a": 0.5, "b": 0.5}, "pt": {"a": 0.5, "b": 0.5}, "tokc": 300, "tokt": 800}]
    t = R.RTech("t", "syn", None, ns=ns, exp="n104", meta={("x", 0): ["x", "y"], ("y", 0): ["y", "x"]},
                params={"mode": "pack", "k": 2})
    e = R.n104_extra(t, rows)
    assert e["tv_mean"] == pytest.approx(0.1) and e["shared_tok_per_q"] == 400 and e["sep_tok_per_q"] == 300
    assert e["token_saving"] == pytest.approx(1 - 400 / 300)                  # negative: packing cost MORE here


# ---------------------------------------------------------------------------------------------- end to end (mock backend)

def _run_mock(techs, tmp_path):
    cache = Cache(tmp_path / "mock.sqlite")
    res = asyncio.run(R.execute(techs, cache, cap=5.0, mock=True))
    cache.flush()
    return cache, res


def test_end_to_end_mock_all_techniques_write_csv(tmp_path):
    ns = make_ns(n_items=12, name="e2e")
    cache, _ = None, None
    for exp, techs, extra in (
            ("n101", R.n101_techs(ns, 12, 2), R.n101_extra),
            ("n102", R.n102_techs(ns, 12, 2, "confusable"), R.n102_extra),
            ("n110", R.n110_techs(ns, 12, 2, True), R.n110_extra),
            ("n103", R.n103_techs(ns, 12, 2, flagged={0, 1, 2}), None),
            ("n104", R.n104_techs(ns, 12, 2), R.n104_extra)):
        cache, res = _run_mock(techs, tmp_path)
        assert all(not isinstance(r, Exception) for _, r in res), [r for _, r in res if isinstance(r, Exception)]
        rows = R.summarise_results(res, exp, extra, {"cache": cache, "spec": models()["jev-1.13"], "sep_items": 4})
        {"n102": R.post_n102, "n110": R.post_n110}.get(exp, lambda r: None)(rows)
        out = tmp_path / f"{exp}.csv"
        R.write_csv(out, rows, R._fields(exp))
        with out.open(encoding="utf-8") as f:
            got = list(csv.DictReader(f))
        assert len(got) == len(rows) > 0 and set(R._fields(exp)) == set(got[0])
        assert all(r["exp"] == exp and r["acc_c"] != "" for r in got)
    # N110 exactness survives the whole pipeline
    n110 = list(csv.DictReader((tmp_path / "n110.csv").open(encoding="utf-8")))
    levels = {(r["noise"], r["shown_wrong_target"]): float(r["shown_wrong_mean"]) for r in n110 if r["shown_wrong_target"]}
    assert levels[("uniform", "0.1")] == pytest.approx(0.1) and levels[("confusable", "0.4")] == pytest.approx(0.4)
    assert all(r["acc_bare"] != "" for r in n110)
    n102 = list(csv.DictReader((tmp_path / "n102.csv").open(encoding="utf-8")))
    assert {r["comparison"] for r in n102} == {"top1", "top3", "rand1", "rand3"} and all(r["copy_rate_t"] != "" for r in n102)
    n104 = list(csv.DictReader((tmp_path / "n104.csv").open(encoding="utf-8")))
    assert any(r["comparison"] == "pack_k4" and float(r["tv_mean"]) >= 0 for r in n104)


def test_dry_report_makes_no_writes_and_reports_hits(tmp_path, capsys):
    ns = make_ns(n_items=12, name="dry")
    cache = Cache(tmp_path / "dry.sqlite")
    args = R.make_parser().parse_args(["--items", "12", "--datasets", "dry"])
    R._NS_CACHE[("dry", 12)] = ns
    plans = R.build_plan(args, ["n101", "n102", "n110", "n103", "n104"])
    before = cache.db.execute("select count(*) from responses").fetchone()[0]
    spec = models()["jev-1.13"]
    s1 = R.dry_report(plans, cache, spec)
    assert cache.db.execute("select count(*) from responses").fetchone()[0] == before == 0
    assert all(v["unique"] > 0 and v["cached"] == 0 and v["new"] == v["unique"] and v["est_usd"] > 0 for v in s1.values())
    out = capsys.readouterr().out
    assert "TOTAL est" in out and "[n104]" in out
    # warm the cache with the n110 controls (bare + clean gk20 are shared with N102/N101) and check hits are detected
    _run_mock(R.n110_techs(ns, 12, 2, True)[1:2], tmp_path)      # the REF technique only
    cache2 = Cache(tmp_path / "mock.sqlite")
    s2 = R.dry_report({"n110": plans["n110"]}, cache2, spec)
    assert s2["n110"]["cached"] > 0 and s2["n110"]["new"] < s2["n110"]["unique"]


def test_cli_defaults_to_dry():
    a = R.make_parser().parse_args([])
    assert not a.live and not a.mock and a.items == 400 and a.paras == 2 and a.select == "gk"
    assert R.DEFAULT_DS["n104"] == ["tweetfin", "cfpb"] and "toxicchat" in R.DEFAULT_DS["n110"]


def test_top1_duplicate_flag_and_nodup_metrics():
    ns = make_ns(name="dupns")
    dup_text = ns.d["pool"]["cls2"][5]
    dup = Item("dupns-dup", Request(state=dup_text.upper(), qtype="choice", instructions="Which class?",
                                    criteria={o: None for o in ns.opts}), "cls2", "x", "y")
    meta = {}
    make = R.corrupted_arm(ns, R.pick_top(1), "uniform", meta=meta)
    make(None, dup, 0)
    make(None, ns.items[0], 0)
    assert meta[dup.id]["top1_dup"] is True and meta[dup.id]["top1_sim"] > 0.99
    assert meta[ns.items[0].id]["top1_dup"] is False
    t = R.RTech("t", "dupns", None, ns=ns, meta=meta)
    good = {"a": 0.9, "b": 0.1}
    bad = {"a": 0.1, "b": 0.9}
    meta[dup.id].update(wrong_labels=["b"], rest_majority="a")
    meta[ns.items[0].id].update(wrong_labels=["b"], rest_majority="a")
    rows = [{"item": dup.id, "para": 0, "gold": "a", "pc": good, "pt": bad},
            {"item": ns.items[0].id, "para": 0, "gold": "a", "pc": good, "pt": good}]
    out = R.n102_extra(t, rows)
    assert out["n_top1_dup_items"] == 1 and out["d_acc_nodup"] == 0.0 and out["copy_excess_nodup"] == 0.0
    assert out["copy_excess"] == pytest.approx(0.5) and out["d_logp_nodup"] == pytest.approx(0.0)
