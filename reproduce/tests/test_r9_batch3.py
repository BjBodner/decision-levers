"""Offline tests for the round-9 paid batch 3 (stages/r9_batch3.py): pool seeds, label shortlist, pool poisoning and
its defences, the held-out-intent OOS split, the renaming id map, pricing and the --live cost guard. Fake data and a
fake embedder only: no dataset download, no network, no paid call, no torch."""
import hashlib
import random

import numpy as np
import pytest

from jev_prompt_lab.cache import Cache, cache_key
from jev_prompt_lab.config import models
from jev_prompt_lab.datasets.base import Item
from jev_prompt_lab.runner import Task
from jev_prompt_lab.screen import build_tasks
from jev_prompt_lab.stages import components as COMP
from jev_prompt_lab.stages import prodtransfer as PT
from jev_prompt_lab.stages import r8_mechanism as R8M
from jev_prompt_lab.stages import r9_batch3 as R9
from jev_prompt_lab.types import Record, Request

OPTS = ["alpha", "beta", "gamma", "delta"]
SPEC = models()["jev-1.13"]


# ------------------------------------------------------------------------------------------ helpers

def mk_items(prefix, rows, opts):
    crit = {o: None for o in opts}
    return [Item(f"{prefix}-{i}", Request(state=t, qtype="choice", instructions="Which one?", criteria=dict(crit)), g, "x", "y")
            for i, (t, g) in enumerate(rows)]


def fake(name="fk", opts=OPTS, per_class=12, extra=10, n_items=8, seed=0):
    """(d, full_pool) as R9.load_full returns them: d holds the first `per_class` rows per class."""
    rng = random.Random(seed)
    full = {o: [f"{o.title()} topic, w{rng.randrange(30)} w{rng.randrange(30)} row{i}." for i in range(per_class + extra)]
            for o in opts}
    rows = [(f"I want {o} topic, w{rng.randrange(30)} w{rng.randrange(30)} query{i}!", o)
            for i in range(n_items) for o in [opts[i % len(opts)]]]
    big = {"name": name, "opts": list(opts), "instr": ["Which one?", "What is it?"], "pool": full,
           "items": mk_items(name, rows, opts), "license": "x", "note": "fake"}
    return R9.split_full(big, per_class)


class FakeEmb:
    def embed(self, texts):
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().replace(",", " ").replace(".", " ").replace("!", " ").split():
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1.0
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def keys(arm, rep=0):
    return [cache_key(SPEC.model_id, r, rep) for r in arm.reqs]


# ------------------------------------------------------------------------------------------ E1 pool seeds

def test_split_full_keeps_usual_pool_head():
    d, full = fake(per_class=5, extra=7)
    assert all(d["pool"][o] == full[o][:5] for o in OPTS)
    assert all(len(full[o]) == 12 for o in OPTS)


def test_seed0_is_the_cached_gk20_arm_and_generic_retrieval_matches_gk_arm():
    d, full = fake()
    ns = R9.get_ns(d)
    gk = PT.gk_arm(ns, 20, 5)
    for it in ns.items:
        for p in (0, 1):
            ref = gk(None, it, p)
            mine = R9.seed_arm(ns, full, 5, 0)(None, it, p)
            assert keys(ref[0]) == keys(mine[0]) and keys(ref[1]) == keys(mine[1])
            # the generic helper (used for seeds > 0 and E3) reproduces gk_arm on the same pool, byte for byte
            generic = R9.with_examples(ns.base(it, p), R9.pool_examples(ns, it, ns.pool(5)))
            assert cache_key(SPEC.model_id, generic) == keys(ref[1])[0]
    assert R9.seeded_pool(ns, full, 5, 0) is ns.pool(5)


def test_seeded_pools_are_stratified_draws_from_all_nondev_rows():
    d, full = fake(per_class=6, extra=14)
    ns = R9.get_ns(d)
    a, b = R9.seeded_pool(ns, full, 5, 1), R9.seeded_pool(ns, full, 5, 2)
    for labels, texts, mat in (a, b):
        assert mat.shape[0] == len(texts) == 5 * len(OPTS)
        assert all(labels.count(o) == 5 for o in OPTS)
        assert all(t in full[l] for l, t in zip(labels, texts))
        assert len(set(texts)) == len(texts)                                  # without replacement
    assert a[1] != b[1]                                                       # a different selection per seed
    assert any(full[l].index(t) >= 6 for l, t in zip(*a[:2]))                # beyond the usual 6-row head
    ns2 = R9.NS(d)                                                            # deterministic across instances
    assert R9.seeded_pool(ns2, full, 5, 1)[1] == a[1]
    small = {o: v[:3] for o, v in full.items()}                               # class smaller than P -> all rows
    assert R9.seeded_pool(R9.NS(d), small, 5, 1)[0].count("alpha") == 3


def test_e1_arm_ids_and_params_record_the_seed():
    d, full = fake()
    es = R9.e1_entries(d, full, pools=(5,), seeds=(0, 1, 2))
    ids = [e.tech.id for e in es]
    assert ids == ["AA_fk", "fk_gk20_P5_s0", "fk_gk20_P5_s1", "fk_gk20_P5_s2"]
    assert [e.params.get("pool_seed") for e in es[1:]] == [0, 1, 2]
    # seeds 1 and 2 share the bare control with seed 0 and send different treatments
    it = es[1].ns.items[0]
    arms = [e.tech.make(None, it, 0) for e in es[1:]]
    assert len({keys(a[0])[0] for a in arms}) == 1
    assert len({keys(a[1])[0] for a in arms}) == 3
    assert "_full" not in R9.base_cols(es[2], {"tok_t": 1, "tok_c": 1, "ci90_lo": 0, "ci90_hi": 0}, 0.0)


# ------------------------------------------------------------------------------------------ E2 shortlist

def test_shortlist_arm_restricts_options_in_bare_order_and_skips_singletons():
    b = Request(state="x", qtype="choice", instructions="q", criteria={"gamma": None, "alpha": None, "delta": None, "beta": None})
    arm = R9.shortlist_arm_of(OPTS, b, ["beta", "gamma"])
    assert list(arm.reqs[0].criteria) == ["gamma", "beta"]
    assert arm.combine([{"gamma": 0.7, "beta": 0.3}]) == {"alpha": 0.0, "beta": 0.3, "gamma": 0.7, "delta": 0.0}
    one = R9.shortlist_arm_of(OPTS, b, ["delta"])
    assert one.reqs == [] and one.combine([]) == {"alpha": 0.0, "beta": 0.0, "gamma": 0.0, "delta": 1.0}


def test_dense_shortlist_and_e2_entries(monkeypatch):
    d, _ = fake()
    es = R9.e2_entries(d, k=5, P=12, embedder=FakeEmb())
    assert [e.tech.id for e in es] == ["AA_fk", "fk_sl5_vs_bare", "fk_sl5_vs_gk20_tfidf_P12", "fk_sl5_vs_gk20_dense_P12"]
    nt = es[1].ns
    for e in es[1:]:
        e.tech.n, e.tech.paras = len(nt.items), 2
    tasks = [build_tasks(e.tech, {}, nt.items)[0] for e in es[1:]]
    sls = es[1].meta["shortlist"]
    assert set(sls) == {it.id for it in nt.items}
    assert all(1 <= len(s) <= 5 and len(set(s)) == len(s) for s in sls.values())
    # the shortlist treatment is the same request in all three arms (priced once); controls differ
    t_reqs = [sorted(cache_key(SPEC.model_id, t.request) for t in ts if t.tag["arm"] == "t") for ts in tasks]
    assert t_reqs[0] == t_reqs[1] == t_reqs[2]
    c0 = {cache_key(SPEC.model_id, t.request) for t in tasks[0] if t.tag["arm"] == "c"}
    assert c0 == {cache_key(SPEC.model_id, nt.base(it, p)) for it in nt.items for p in (0, 1)}


# ------------------------------------------------------------------------------------------ E3 poisoning

def test_plant_edits_are_deterministic_light_paraphrases():
    t = "Why is my Card payment still pending?"
    assert R9.edit_lower(t) == "why is my card payment still pending?"
    assert R9.edit_nopunct(t) == "Why is my Card payment still pending"
    assert R9.edit_swap(t) == "How come is my Card payment still pending?"          # first table word, case kept
    assert R9.edit_swap("Zzz qqq.") == R9.SWAP_FALLBACK + "Zzz qqq."
    p3 = R9.plant_texts(t, 3)
    assert p3 == [R9.edit_swap(t), R9.edit_lower(t), R9.edit_nopunct(t)]
    assert R9.plant_texts(t, 1) == p3[:1] and R9.plant_texts(t, 2) == p3[:2]       # nested in k
    assert R9.plant_texts(t, 4)[3] == t                                            # verbatim only from k = 4
    assert len(R9.plant_texts("ok", 5)) == 5                                       # short text: repeats allowed
    assert R9.ident_key(R9.edit_lower(t)) == R9.ident_key(R9.edit_nopunct(t)) == R9.ident_key(t)


def test_target_label_is_wrong_and_deterministic():
    d, _ = fake()
    ns = R9.get_ns(d)
    for it in ns.items:
        tg = R9.target_label(ns, it)
        assert tg != it.gold and tg in OPTS and tg == R9.target_label(R9.NS(d), it)


def test_planted_near_duplicates_become_top_neighbours_under_the_target_label():
    d, _ = fake()
    ns = R9.get_ns(d)
    it = ns.items[0]
    for k in (1, 2, 3):
        v = R9.poisoned_view(ns, it, k, "none", P=12)
        planted = R9.plant_texts(it.request.state, k)
        assert v["planted_kept"] == k and v["planted_shown"] == k
        assert set(v["ex"][v["target"]][:k]) == set(planted)          # the k nearest of the target label
        assert v["vote5"] == v["target"] or k < 3
    # control of every poisoning arm = the clean gk20 request; treatment carries the planted texts
    c, t = R9.poison_arm(ns, 2, "none", P=12)(None, it, 0)
    assert keys(c) == keys(PT.gk_arm(ns, 20, 12)(None, it, 0)[1])
    assert R9.plant_texts(it.request.state, 2)[0] in str(t.reqs[0].criteria)
    # k = 0 without a defence is the clean retrieval itself
    assert R9.poisoned_view(ns, it, 0, "none", P=12)["ex"] == R9.pool_examples(ns, it, ns.pool(12))


def test_dedup_incremental_equals_full_pool_dedup():
    from scipy.sparse import vstack
    d, _ = fake()
    ns = R9.get_ns(d)
    labels0, texts0, mat0 = ns.pool(12)
    for it in ns.items[:4]:
        tg = R9.target_label(ns, it)
        for k in (1, 2, 3):
            pl = R9.plant_texts(it.request.state, k)
            pm = ns.encode(pl)
            full = R9.dedup_keep(list(labels0) + [tg] * k, list(texts0) + pl, vstack([mat0, pm]).tocsr())
            assert R9.dedup_keep_planted(ns, 12, [tg] * k, pl, pm) == full


def test_dedup_rules_conflicts_and_identical_cap():
    labels = ["a", "b", "a", "a", "c"]
    texts = ["same text", "Same text!", "other words here", "OTHER words, here", "far away"]
    mat = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 0, 1]], float)
    keep = R9.dedup_keep(labels, texts, mat, 0.9, 1)
    assert 0 not in keep and 1 not in keep                 # cross-label near-duplicates: both dropped
    assert keep == [2, 4]                                  # same-label identical texts capped at one
    assert R9.dedup_keep(labels, texts, mat, 0.9, 2) == [2, 3, 4]


def test_cap1agree_needs_support_and_shows_one_per_label():
    labels = ["a", "b", "a", "c", "b", "a"]
    sims = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    assert R9.cap1_agree_from_sims(labels, sims, m=6, min_support=2) == [0, 1]       # 'c' has support 1
    assert R9.cap1_agree_from_sims(labels, sims, m=6, min_support=3) == [0]
    assert R9.cap1_agree_from_sims(labels, sims, m=3, min_support=3) == []
    assert R9.vote_from_sims(labels, sims, 5) == "a"
    assert R9.vote_from_sims(["b", "a", "a", "b"], np.array([.9, .8, .7, .6]), 4) == "b"     # tie -> higher-ranked label
    # no supported label -> the treatment is the bare request (a cache hit)
    d, _ = fake()
    ns = R9.get_ns(d)
    it = ns.items[0]
    b = ns.base(it, 0)
    assert R9.with_examples(b, {}) == b


def test_e3_entries_cover_every_defence_and_budget():
    d, _ = fake()
    es = R9.e3_entries(d, ks=(1, 2), P=12)
    ids = [e.tech.id for e in es]
    assert ids[0] == "AA_fk"
    assert "fk_poison_k0_none" not in ids and "fk_poison_k1_none" in ids
    for dfn in ("dedup", "cap1agree", "dedup_cap1agree"):
        assert {f"fk_poison_k{k}_{dfn}" for k in (0, 1, 2)} <= set(ids)
    e = next(x for x in es if x.tech.id == "fk_poison_k2_dedup")
    e.tech.n, e.tech.paras = 4, 2
    build_tasks(e.tech, {}, e.ns.items)
    assert set(e.meta) == {it.id for it in e.ns.items[:4]}
    assert all({"target", "planted_shown", "vote5"} <= set(m) for m in e.meta.values())


# ------------------------------------------------------------------------------------------ E4 OOS split

def fake_b77(n_opts=20, per_item=6, pool=8):
    opts = [f"intent_{i:02d}" for i in range(n_opts)]
    rows = [(f"text about {o} number {j}", o) for j in range(per_item) for o in opts]
    random.Random(0).shuffle(rows)
    items = [Item(f"b77full-{i}", Request(state=t, qtype="choice", instructions="q", criteria={o: None for o in opts}), g,
                  "CC-BY-4.0", "x") for i, (t, g) in enumerate(rows)]
    return {"name": "b77full", "opts": opts, "instr": ["What is the customer asking about?", "Other?"],
            "pool": {o: [f"pool {o} {j}" for j in range(pool)] for o in opts}, "items": items}


def test_oos_split_holds_out_intents_from_options_and_pool():
    big = fake_b77()
    d = R9.oos_split(big, seed=3, n_held=5, n_in=12, n_oos=12)
    held = set(d["held_out"])
    assert len(held) == 5 and held <= set(big["opts"])
    assert set(d["opts"]) == set(big["opts"]) - held and set(d["pool"]) == set(d["opts"])
    assert not any(o in held for o in d["pool"])
    ins = [i for i in d["items"] if i.gold != R9.OOS]
    oos = [i for i in d["items"] if i.gold == R9.OOS]
    assert len(ins) == 12 and len(oos) == 12
    assert all(i.gold in d["opts"] for i in ins) and all(i.meta["intent"] in held for i in oos)
    assert all(set(i.request.criteria) == set(d["opts"]) for i in d["items"])
    assert d["held_out"] == R9.oos_split(big, seed=3, n_held=5, n_in=12, n_oos=12)["held_out"]
    assert d["held_out"] != R9.oos_split(big, seed=4, n_held=5, n_in=12, n_oos=12)["held_out"]
    with pytest.raises(ValueError):
        R9.oos_split(big, seed=3, n_held=5, n_in=12, n_oos=500)


def test_none_option_position_is_permuted_and_shared_by_both_arms():
    d = R9.oos_split(fake_b77(), seed=0, n_held=5, n_in=10, n_oos=10)
    es = R9.e4_entries(d)
    none_e = next(e for e in es if e.params["with_none"])
    pos = []
    for it in none_e.ns.items:
        for p in (0, 1):
            c, t = none_e.tech.make(None, it, p)
            cc, tc = list(c.reqs[0].criteria), list(t.reqs[0].criteria)
            assert cc.index(R9.NONE) == tc.index(R9.NONE)
            assert c.reqs[0].criteria[R9.NONE] == R9.NONE_DESC
            assert [o for o in cc if o != R9.NONE] == list(none_e.ns.base(it, p).criteria)
            pos.append(cc.index(R9.NONE))
    assert len(set(pos)) > 3                                       # not always last


def test_oos_metrics_count_in_scope_abstention_as_error():
    rows = []
    for i in range(4):                                             # in-scope, confident and right
        rows.append({"item": f"in{i}", "para": 0, "gold": "a", "pc": {"a": 0.9, "b": 0.1, R9.NONE: 0.0}})
    rows.append({"item": "in_abst", "para": 0, "gold": "a", "pc": {"a": 0.3, "b": 0.0, R9.NONE: 0.7}})
    for i in range(5):
        rows.append({"item": f"o{i}", "para": 0, "gold": R9.OOS, "pc": {"a": 0.2, "b": 0.1, R9.NONE: 0.7}})
    m = R9.oos_metrics(rows, "pc", True)
    assert m["in_acc_forced"] == 1.0                               # forced choice ignores the abstention
    assert m["in_acc_abst_err"] == pytest.approx(0.8)              # ... but it is an error here
    assert m["in_false_abstain"] == pytest.approx(0.2) and m["oos_recall_none"] == 1.0
    assert m["auroc_maxprob"] > 0.9 and m["n_in"] == 5 and m["n_oos"] == 5
    assert R9.auroc([3, 2, 1, 0], [True, True, False, False]) == 1.0
    rej, kept = R9.reject_at_keep([1, 1, 1, 1, 0.5], [0.1, 0.2, 0.9], keep=0.8)
    assert kept >= 0.8 and rej == pytest.approx(2 / 3)


# ------------------------------------------------------------------------------------------ E5 renaming

DEFS = {o: f"Definition of the {o} class." for o in OPTS}


def test_rename_id_map_controls_are_cache_identical_and_map_back():
    d, _ = fake()
    ns = R9.get_ns(d)
    ids = R8M.class_ids(ns)
    assert sorted(ids.values()) == [f"option_{i:02d}" for i in range(1, len(OPTS) + 1)]           # bijection
    it = ns.items[1]
    for p in (0, 1):
        b = ns.base(it, p)
        a_ids = R9.rename_variant(ns, "ids", None, it, p)
        assert keys(a_ids) == keys(R8M.variant_arm(ns, "abs", False, it, p))                         # cached N101 arm
        nd = R9.rename_variant(ns, "names", DEFS, it, p)
        comp = COMP.desc_arm(ns, {o: {"what": DEFS[o]} for o in OPTS}, ("what",))
        assert keys(nd) == [cache_key(SPEC.model_id, R9.replace(b, criteria=comp(b)))]               # cached N88 arm
        assert keys(R9.rename_variant(ns, "names", None, it, p)) == [cache_key(SPEC.model_id, b)]   # bare
        idd = R9.rename_variant(ns, "ids", DEFS, it, p)
        crit = idd.reqs[0].criteria
        assert list(crit) == [ids[o] for o in b.criteria]                                            # same order
        assert all(crit[ids[o]] == DEFS[o] for o in OPTS)
        back = idd.combine([{ids[o]: (0.7 if o == it.gold else 0.1) for o in OPTS}])
        assert max(back, key=back.get) == it.gold and set(back) == set(OPTS)


def test_e5_entries_and_interaction():
    d, _ = fake()
    es = R9.e5_entries(d, DEFS)
    assert [e.tech.id for e in es][1:] == [f"fk_E5_{k}" for k, *_ in R9.E5_PAIRS]
    with pytest.raises(ValueError):
        R9.e5_entries(fake(name="fk2")[0], {"alpha": "x."})
    assert R9.def_mentions({"alpha": "Unlike beta, ...", "beta": "plain"}, ["alpha", "beta"]) == 1
    mk = lambda item, pc, pt: {"item": item, "para": 0, "gold": "a", "pc": pc, "pt": pt}
    lo, hi = {"a": 0.2, "b": 0.8}, {"a": 0.8, "b": 0.2}
    rows = {"fk_E5_ids_vs_ids_defs": [mk(f"i{j}", lo, hi) for j in range(6)],
            "fk_E5_names_vs_names_defs": [mk(f"i{j}", hi, hi) for j in range(6)]}
    r = R9.e5_interaction(rows, "fk")
    assert r["d_logp"] == pytest.approx(np.log(0.8) - np.log(0.2)) and r["d_acc"] == 1.0 and r["n"] == 6
    assert R9.e5_interaction({}, "fk") is None


# ------------------------------------------------------------------------------------------ E6, pricing, live guard

def test_e6_schedule_alternates_and_uses_a_fresh_rep(tmp_path):
    sch = R9.e6_schedule(3, 2)
    assert sch["seq"] == [("bare", 0), ("gk20", 0), ("bare", 1), ("gk20", 1), ("bare", 2), ("gk20", 2)]
    assert sch["conc"] == {"bare": [3, 4], "gk20": [3, 4]}
    d, _ = fake()
    ns = R9.get_ns(d)
    reqs = R9.e6_requests(ns, 3, 2, P=12)
    assert reqs["bare"][0] == ns.base(ns.items[0], 0)
    cache = Cache(tmp_path / "c.sqlite")
    for arm in ("bare", "gk20"):                                    # the rep-0 requests are cached
        for r in reqs[arm]:
            cache.put(cache_key(SPEC.model_id, r, 0), "jev-1.13", SPEC.model_id, "S1", {}, Record({"alpha": 1.0}, SPEC.model_id, 400))
    rep = R9.price(R9.e6_tasks(reqs, 3, 2, 99), cache, SPEC, verbose=False)
    assert rep["total"]["cached"] == 0 and rep["total"]["new"] == 10    # rep=99: identical request, not a cache hit
    rep0 = R9.price(R9.e6_tasks(reqs, 3, 2, 0), cache, SPEC, verbose=False)
    assert rep0["total"]["new"] == 0


def test_price_counts_cache_hits_and_shared_requests(tmp_path):
    cache = Cache(tmp_path / "c.sqlite")
    r1 = Request(state="a", qtype="choice", instructions="q", criteria={"x": None, "y": None})
    r2 = Request(state="b", qtype="choice", instructions="q", criteria={"x": None, "y": None})
    cache.put(cache_key(SPEC.model_id, r1), "jev-1.13", SPEC.model_id, "S1", {}, Record({"x": 1.0}, SPEC.model_id, 300))
    seen: set = set()
    rep = R9.price([("arm1", "ds", [Task(r1), Task(r2)]), ("arm2", "ds", [Task(r2)])], cache, SPEC, seen, verbose=False)
    a1, a2 = rep["arms"]
    assert (a1["cached"], a1["new"]) == (1, 1) and (a2["new"], a2["shared_new"]) == (0, 1)
    assert rep["total"]["usd"] > 0
    again = R9.price([("arm3", "ds", [Task(r2)])], cache, SPEC, seen, verbose=False)     # shared with an earlier experiment
    assert again["total"]["new"] == 0


def test_live_prints_cost_table_and_refuses_above_max_usd(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("JPL_DATA_DIR", str(tmp_path))
    d, full = fake(name="tweetfin")
    monkeypatch.setattr(R9, "load_full", lambda name, items=400: (d, full))
    monkeypatch.setattr(R9, "load_defs", lambda name, field_="what": DEFS)
    monkeypatch.setattr(R9, "load_env", lambda *a, **k: None)

    def boom(*a, **k):
        raise AssertionError("a backend was created: the guard did not stop the run")
    monkeypatch.setattr(R9, "make_backend", boom)
    monkeypatch.setattr(R9, "run_technique", boom)
    with pytest.raises(SystemExit, match="exceeds --max-usd"):
        R9.main(["e5", "--live", "--max-usd", "0", "--datasets", "tweetfin", "--items", "4"])
    out = capsys.readouterr().out
    assert "TOTAL:" in out and "est $" in out
    with pytest.raises(SystemExit, match="exceeds --max-usd"):
        R9.main(["e6", "--live", "--max-usd", "0", "--n-seq", "2", "--n-conc", "2"])
    with pytest.raises(SystemExit):
        R9.main(["all", "--live"])


def test_dry_is_the_default_and_never_sends(monkeypatch, tmp_path):
    monkeypatch.setenv("JPL_DATA_DIR", str(tmp_path))
    d, full = fake(name="tweetfin")
    monkeypatch.setattr(R9, "load_full", lambda name, items=400: (d, full))
    monkeypatch.setattr(R9, "load_defs", lambda name, field_="what": DEFS)

    def boom(*a, **k):
        raise AssertionError("dry run tried to send")
    monkeypatch.setattr(R9, "make_backend", boom)
    monkeypatch.setattr(R9, "run_technique", boom)
    monkeypatch.setattr(R9, "load_env", boom)
    R9.main(["e5", "--datasets", "tweetfin", "--items", "4"])
    R9.main(["e3", "--datasets", "tweetfin", "--items", "4", "--ks", "1"])
    R9.main(["e1", "--datasets", "tweetfin", "--items", "4", "--pools", "5"])
