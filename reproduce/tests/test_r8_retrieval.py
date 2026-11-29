"""Offline tests for the round-8 retrieval stages (r8_retrieval.py), the de-duplicated splits (datasets/prod.py) and the
optional dense retriever of prodtransfer.NS. Mock data and a tiny fake embedder only: no network, no paid call."""
import hashlib
import random
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from jev_prompt_lab.cache import Cache, cache_key
from jev_prompt_lab.config import models
from jev_prompt_lab.datasets import prod
from jev_prompt_lab.datasets.base import Item
from jev_prompt_lab.screen import build_tasks
from jev_prompt_lab.stages import components as COMP
from jev_prompt_lab.stages import prodtransfer as PT
from jev_prompt_lab.stages import r8_retrieval as R8
from jev_prompt_lab.types import Record, Request

OPTS = ["alpha", "beta", "gamma"]


# ------------------------------------------------------------------------------------------ helpers

def fake_backend(texts):
    """Bag-of-words hashed into 64 dims: texts that share words are close."""
    out = np.zeros((len(texts), 64), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in t.lower().split():
            out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1.0
    return out


class FakeEmb:
    def __init__(self):
        self.texts = 0

    def embed(self, texts):
        self.texts += len(texts)
        v = fake_backend(list(texts))
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def mk_items(prefix, rows, opts):
    crit = {o: None for o in opts}
    return [Item(f"{prefix}-{i}", Request(state=t, qtype="choice", instructions="Which one?", criteria=dict(crit)), g, "x", "y")
            for i, (t, g) in enumerate(rows)]


def fake_d(name="fk", n_items=8, per_class=20, opts=OPTS, seed=0, salt=None):
    rng = random.Random(seed)
    pool = {o: [f"{o} topic word{rng.randrange(40)} word{rng.randrange(40)} sample{i}" for i in range(per_class)] for o in opts}
    rows = [(f"{o} topic word{rng.randrange(40)} word{rng.randrange(40)} query{i}", o)
            for i in range(n_items) for o in [opts[i % len(opts)]]]
    d = {"name": name, "opts": list(opts), "instr": ["Which one?", "What is it?"], "pool": pool,
         "items": mk_items(name, rows, opts), "license": "x", "note": "fake"}
    if salt:
        d["salt"] = salt
    return d


# ------------------------------------------------------------------------------------------ N92b: clustering

def test_normalize_text_strips_urls_tickers_and_case():
    a = prod.normalize_text("BREAKING $AAPL jumps 5%  https://t.co/xyz")
    b = prod.normalize_text("breaking $TSLA jumps 5% http://other.example/a?b=1")
    assert a == b == "breaking jumps 5%"
    assert prod.normalize_text("Pay $500 now") == "pay $500 now"             # dollar amounts are kept


def _chain_texts():
    shared = [f"w{i}" for i in range(40)]
    a = " ".join(shared)
    b_ = list(shared); b_[10] = "x1"
    c_ = list(b_); c_[25] = "x2"                         # one more change: near b, further from a
    others = [" ".join(f"o{j}_{k}" for k in range(20)) for j in range(6)]
    return a, " ".join(b_), " ".join(c_), others


def test_dedup_clusters_exact_near_chain_and_separate():
    a, b, c, others = _chain_texts()
    texts = [a, others[0], b, a.upper() + " https://t.co/1", c, others[1], others[2]]
    from sklearn.feature_extraction.text import TfidfVectorizer
    X = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode").fit_transform(
        [prod.normalize_text(t) for t in texts]).toarray()
    cos = lambda i, j: float(X[i] @ X[j] / np.linalg.norm(X[i]) / np.linalg.norm(X[j]))
    assert cos(0, 2) >= 0.9 and cos(2, 4) >= 0.9 and cos(0, 4) < 0.9           # a~b, b~c, a !~ c
    cl = prod.dedup_clusters(texts, 0.9, cache=False)
    assert cl[0] == cl[3]                                  # exact duplicate (case, URL)
    assert cl[0] == cl[2] == cl[4]                         # transitive union a-b-c
    assert len({cl[1], cl[5], cl[6], cl[0]}) == 4          # unrelated texts stay apart
    assert set(cl) == set(range(len(set(cl))))                                   # contiguous ids
    strict = prod.dedup_clusters(texts, 0.99, cache=False)                      # only exact duplicates at a strict threshold
    assert strict[0] == strict[3] and strict[0] != strict[2]


def test_near_pairs_exact_against_brute_force_with_common_terms():
    from sklearn.feature_extraction.text import TfidfVectorizer
    rng = random.Random(3)
    vocab = [f"v{i}" for i in range(80)]
    common = ["the", "of", "and", "to", "in"]
    docs = []
    for i in range(320):
        base = [rng.choice(vocab) for _ in range(25)] + [rng.choice(common) for _ in range(10)]
        docs.append(" ".join(base))
        if i % 9 == 0:                                      # plant a near duplicate
            near = list(base)
            near[rng.randrange(len(near))] = "zzz"
            docs.append(" ".join(near))
    X = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, dtype=np.float32).fit_transform(docs).tocsr()
    S = (X @ X.T).tocoo()
    m = (S.data >= 0.9 - 1e-6) & (S.col > S.row)
    ref = set(zip(S.row[m].tolist(), S.col[m].tolist()))
    r, c = prod._near_pairs(X, 0.9)
    assert ref and set(zip(r.tolist(), c.tolist())) == ref


def template_rows(n_templates=12, copies=3, n_unique=40, seed=1):
    rng = random.Random(seed)
    rows = []
    for t in range(n_templates):
        body = " ".join(f"t{t}w{k}" for k in range(25))
        for c in range(copies):
            rows.append((body + f" https://t.co/{c}", OPTS[t % 3]))
    for u in range(n_unique):
        rows.append((" ".join(f"u{u}x{rng.randrange(10**6)}" for _ in range(15)), OPTS[u % 3]))
    return rows


@pytest.mark.parametrize("policy", ["dev_drops", "pool_drops"])
def test_split_dedup_never_puts_a_cluster_on_both_sides(policy):
    rows = template_rows()
    test, pool, info = prod.split_dedup(rows, 20, 100, 0, "fk_test", OPTS, policy=policy)
    assert len(test) == 20
    pool_texts = [t for o in OPTS for t in pool[o]]
    all_cl = prod.dedup_clusters([t for t, _ in test] + pool_texts, cache=False)
    dev_c, pool_c = set(all_cl[:len(test)]), set(all_cl[len(test):])
    assert not (dev_c & pool_c)
    assert info["rows_merged"] == info["rows"] - info["clusters"] and info["multi_clusters"] == 12
    assert info["dev_kept"] + info["dev_refilled"] == 20 or policy == "pool_drops"
    assert prod.PRIORS["fk_test" + ("_nd" if policy == "dev_drops" else "_ndp")]
    assert abs(sum(prod.REST_PRIORS["fk_test" + ("_nd" if policy == "dev_drops" else "_ndp")].values()) - 1) < 1e-9


def test_dev_drops_dev_is_free_of_twins_and_counts_add_up():
    rows = template_rows()
    test, pool, info = prod.split_dedup(rows, 20, 100, 0, "fk_cnt", OPTS)
    assert info["dev_candidates"] == 20 and info["dev_kept"] + info["dev_dropped"] == 20
    assert info["dev_refilled"] == info["dev_dropped"]                          # enough singletons to refill
    # no dev text has an exact/near twin in the pool; refilled dev rows are singleton clusters
    pool_norm = {prod.normalize_text(t) for o in OPTS for t in pool[o]}
    assert all(prod.normalize_text(t) not in pool_norm for t, _ in test)
    note = prod.dedup_note(info)
    assert "dev kept" in note and "rows merged" in note


def test_dev_drops_keeps_the_original_pool_head_and_surviving_dev_items():
    """Surviving dev items must keep their original retrieval requests: same pool head, same shuffled position."""
    rows = template_rows(12, 3, 60)
    n_test, cap = 20, 4
    ref_test, ref_pool = prod._split(rows, n_test, cap, 0, "fk_head", OPTS)
    test, pool, info = prod.split_dedup(rows, n_test, cap, 0, "fk_head", OPTS)
    assert info["dev_dropped"] > 0 and pool == ref_pool
    kept_pos = [p for p in info["dev_pos"] if p < n_test]
    assert [test[info["dev_pos"].index(p)] for p in kept_pos] == [ref_test[p] for p in kept_pos]
    assert all(p >= n_test for p in info["dev_pos"][info["dev_kept"]:])             # refills come from outside the candidates


def test_pool_drops_keeps_the_original_dev_and_removes_twins():
    rows = template_rows()
    ref_test, ref_pool = prod._split(rows, 20, 100, 0, "fk_ref", OPTS)
    test, pool, info = prod.split_dedup(rows, 20, 100, 0, "fk_ref", OPTS, policy="pool_drops")
    assert test == ref_test                                                     # same shuffle, same dev rows
    assert info["pool_rows_removed"] >= 0
    ref_n = sum(len(v) for v in ref_pool.values())
    assert sum(len(v) for v in pool.values()) <= ref_n


def test_split_default_path_is_unchanged():
    """The default _split must be exactly the pre-round-8 algorithm (existing cache hits depend on it)."""
    rows = template_rows(8, 3, 30)
    salt, n_test, seed = "fk_old", 15, 0
    rr = list(rows)
    cnt = Counter(g for _, g in rr)
    random.Random(f"{salt}/{seed}").shuffle(rr)
    ref_test, rest = rr[:n_test], rr[n_test:]
    ref_pool = {o: [] for o in OPTS}
    for t, g in rest:
        if len(ref_pool[g]) < 5:
            ref_pool[g].append(t)
    test, pool = prod._split(rows, n_test, 5, seed, salt, OPTS)
    assert test == ref_test and pool == ref_pool
    assert prod.PRIORS[salt] == {o: cnt[o] / len(rows) for o in OPTS}
    rest_cnt = Counter(g for _, g in rest)
    assert prod.REST_PRIORS[salt] == {o: rest_cnt[o] / len(rest) for o in OPTS}
    t2, p2 = prod._split(rows, n_test, 5, seed, salt, OPTS, dedup=True)           # the optional mode
    assert len(t2) == n_test and prod.DEDUP_INFO[salt + "_nd"]["rows"] == len(rows)


def test_dedup_variant_keeps_ids_requests_and_resets_capture():
    rows = template_rows()

    def builder(n_test=20, seed=0, pool_max=100):
        test, pool = prod._split(rows, n_test, pool_max, seed, "fk_var", OPTS)
        return {"name": "fk", "opts": OPTS, "instr": ["Which one?", "What is it?"], "pool": pool, "license": "L",
                "items": prod._items("fk", test, OPTS, "Which one?", "L", "A"), "note": "base"}

    orig = builder(n_test=20)
    nd = prod.dedup_variant(builder, n_test=20)
    assert prod._CAPTURE is None
    assert nd["name"] == "fk_nd" and nd["salt"] == "fk_var_nd" and "no-dup split" in nd["note"] and nd["note"].startswith("base")
    assert len(nd["items"]) == 20 and nd["dedup"]["policy"] == "dev_drops"
    by_id = {i.id: i for i in orig["items"]}
    kept = [i for i in nd["items"] if i.id in by_id]
    assert len(kept) == nd["dedup"]["dev_kept"] > 0
    for i in kept:                                                                # same id, text, request -> bare cache hit
        assert i.request == by_id[i.id].request and i.gold == by_id[i.id].gold
    assert all(i.meta["cluster"] is not None for i in nd["items"])
    assert len({i.id for i in nd["items"]}) == 20
    nd2 = prod.dedup_variant(builder, policy="pool_drops", n_test=20)
    assert nd2["name"] == "fk_ndp" and [i.id for i in nd2["items"]] == [i.id for i in orig["items"]]


# ------------------------------------------------------------------------------------------ N100: dense retriever

def test_dense_embedder_disk_cache_normalised_and_order_preserving(tmp_path):
    calls = []

    def backend(texts):
        calls.append(list(texts))
        return fake_backend(texts)

    e = R8.DenseEmbedder(cache_dir=tmp_path, backend=backend)
    v = e.embed(["a b c", "d e", "a b c"])
    assert v.shape == (3, 64) and np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
    assert np.allclose(v[0], v[2]) and len(calls) == 1 and len(calls[0]) == 2          # duplicate sent once
    e.embed(["a b c", "d e"])
    assert len(calls) == 1                                                             # memory hit
    e2 = R8.DenseEmbedder(cache_dir=tmp_path, backend=lambda t: (_ for _ in ()).throw(AssertionError("model called")))
    assert np.allclose(e2.embed(["d e"])[0], v[1], atol=1e-6)                          # disk hit, new instance
    assert R8.DenseEmbedder.text_hash("x") == hashlib.sha256(b"x").hexdigest()
    assert (tmp_path / "BAAI_bge-small-en-v1.5.sqlite").exists()


def test_ns_default_retriever_unchanged_and_dense_option():
    d = fake_d("fk_ns")
    nt = PT.NS(d)
    assert nt.retriever == "tfidf"
    item = d["items"][0]
    labels, texts, mat = nt.pool(100)
    ref = (mat @ nt.tf.transform([item.request.state]).T).toarray().ravel()
    assert np.array_equal(nt.query_sims(mat, item.request.state), ref)                 # identical to the old inline expression
    nd = PT.NS(d, retriever="dense", embedder=FakeEmb())
    _, _, md = nd.pool(100)
    assert isinstance(md, np.ndarray) and md.shape == (len(texts), 64)
    sims = nd.query_sims(md, item.request.state)
    assert sims.shape == (len(texts),) and sims.max() <= 1.0 + 1e-5
    with pytest.raises(ValueError):
        PT.NS(d, retriever="bm25")


def test_dense_gk_arm_retrieves_nearest_by_cosine():
    pool = {"alpha": ["red apple fruit", "red fire truck", "quiet river"], "beta": ["blue ocean wave", "blue sky cloud", "hot sun"],
            "gamma": ["green leaf plant", "green grass field", "cold ice"]}
    items = mk_items("q", [("blue ocean wave today", "beta")], OPTS)
    d = {"name": "q", "opts": OPTS, "instr": ["I?", "J?"], "pool": pool, "items": items, "note": ""}
    ns = PT.NS(d, retriever="dense", embedder=FakeEmb())
    ex = R8.retrieved_examples(ns, items[0], 100, m=1)
    assert ex == {"beta": ["blue ocean wave"]}
    ctl, trt = PT.gk_arm(ns, 1, 100)(None, items[0], 0)
    assert trt.reqs[0].criteria["beta"] == 'Examples: "blue ocean wave"'
    assert ctl.reqs[0] == ns.base(items[0], 0)


def test_retrieved_examples_match_gk_arm_exactly_for_both_retrievers():
    d = fake_d("fk_eq", n_items=6)
    for retr, emb in (("tfidf", None), ("dense", FakeEmb())):
        ns = PT.NS(d, retriever=retr, embedder=emb)
        for P in (5, 100):
            for it in d["items"]:
                _, trt = PT.gk_arm(ns, 20, P)(None, it, 1)
                _, mine = R8.examples_arm(ns, lambda x: R8.retrieved_examples(ns, x, P))(None, it, 1)
                assert trt.reqs[0] == mine.reqs[0]


# ------------------------------------------------------------------------------------------ N100: label-matched control

def test_label_matched_control_matches_label_multiset_and_differs_in_text():
    d = fake_d("fk_lm", n_items=9)
    for retr, emb in (("tfidf", None), ("dense", FakeEmb())):
        ns = PT.NS(d, retriever=retr, embedder=emb)
        labels, texts, _ = ns.pool(100)
        for it in d["items"]:
            shown = R8.retrieved_examples(ns, it, 100)
            lm = R8.label_matched_examples(ns, it, shown, 100, retr)
            assert {l: len(v) for l, v in lm.items()} == {l: len(v) for l, v in shown.items()}
            for lab, got in lm.items():
                assert set(got).isdisjoint(shown[lab])                              # not the retrieved texts
                assert set(got) <= {t for l, t in zip(labels, texts) if l == lab}   # a pool text of that very label
                assert len(set(got)) == len(got)
            assert lm == R8.label_matched_examples(ns, it, shown, 100, retr)         # reproducible
        a = R8.label_matched_examples(ns, d["items"][0], R8.retrieved_examples(ns, d["items"][0], 100), 100, retr)
        b = R8.label_matched_examples(ns, d["items"][1], R8.retrieved_examples(ns, d["items"][1], 100), 100, retr)
        assert a != b


def test_label_matched_falls_back_when_a_class_is_too_small():
    d = fake_d("fk_small", per_class=3)
    ns = PT.NS(d)
    shown = {"alpha": list(d["pool"]["alpha"])}                                       # all 3 alpha texts shown
    lm = R8.label_matched_examples(ns, d["items"][0], shown, 100, "tfidf")
    assert len(lm["alpha"]) == 3                                                      # filled from the shown ones


# ------------------------------------------------------------------------------------------ N89: priors

def test_prior_sentence_is_byte_identical_to_components_instr_text(monkeypatch):
    shares = {"x": 0.5, "y": 0.3, "z": 0.2}
    monkeypatch.setitem(prod.PRIORS, "tweetfin", shares)
    ns = SimpleNamespace(name="tweetfin")
    base = "What is the topic of this financial news tweet?"
    assert COMP.instr_text(ns, ("priors",), base) == R8.with_sentence(base, R8.prior_sentence(shares))
    d = {"name": "tweetfin"}
    assert R8.prior_sentence(shares) == "Approximate share of past cases by option: x 50%, y 30%, z 20%."


def test_prior_variants_uniform_inverted_shuffled_wrong_prevalence():
    shares = {"a": 0.5, "b": 0.25, "c": 0.15, "d": 0.07, "e": 0.03}
    u = R8.uniform_priors(shares)
    assert abs(sum(u.values()) - 1) < 1e-9 and len(set(u.values())) == 1
    inv = R8.inverted_priors(shares)
    assert sorted(inv.values()) == sorted(shares.values())                            # same values, re-assigned
    assert inv["a"] == 0.03 and inv["e"] == 0.5 and inv["c"] == 0.15
    sh = R8.shuffled_priors(shares, "s")
    assert sorted(sh.values()) == sorted(shares.values()) and all(sh[o] != shares[o] for o in shares)   # a derangement
    assert sh == R8.shuffled_priors(shares, "s")                                       # deterministic
    binary = {"toxic": 0.09, "not toxic": 0.91}
    w = R8.wrong_prevalence(binary, 0.5)
    assert w == {"toxic": 0.5, "not toxic": 0.5}
    assert R8.wrong_prevalence(binary, 0.3)["toxic"] == 0.3
    assert R8.inverted_priors(binary) == {"toxic": 0.91, "not toxic": 0.09}
    assert R8.shuffled_priors({"x": 0.5, "y": 0.5}, "s") == {"x": 0.5, "y": 0.5}      # nothing to shuffle (ties)


def test_filler_is_length_matched_and_information_free():
    shares = {f"Option number {i}": v for i, v in enumerate([0.4, 0.2, 0.15, 0.1, 0.08, 0.04, 0.02, 0.01])}
    true = R8.prior_sentence(shares)
    f = R8.filler_sentence(len(true), "t")
    assert abs(len(f) - len(true)) <= 12 and f.endswith(".") and not any(ch.isdigit() for ch in f)
    assert not any(o.lower() in f.lower() for o in ["alpha", "toxic", "dividend", "earnings", "macro", "fraud"])
    assert f == R8.filler_sentence(len(true), "t") and f.startswith("Please read the whole text")
    assert abs(len(R8.filler_sentence(60)) - 60) <= 12


def _priors_d(monkeypatch, opts, shares, rest, name="fkp"):
    monkeypatch.setitem(prod.PRIORS, name + "_s", shares)
    monkeypatch.setitem(prod.REST_PRIORS, name + "_s", rest)
    return fake_d(name, opts=opts, salt=name + "_s")


def test_priors_entries_multiclass_and_binary(monkeypatch):
    shares = {"alpha": 0.6, "beta": 0.3, "gamma": 0.1}
    d = _priors_d(monkeypatch, OPTS, shares, {"alpha": 0.5, "beta": 0.3, "gamma": 0.2})
    ents = R8.priors_entries(d)
    ids = {e.tech.id for e in ents}
    for k in ("true_all", "true_rest", "uniform", "shuffled", "inverted", "filler", "true_all_vs_filler", "true_all_vs_shuffled",
              "true_all_gk20_vs_bare", "true_all_gk20_vs_gk20", "shuffled_gk20_vs_gk20"):
        assert f"fkp_prior_{k}" in ids, k
    assert "fkp_prior_wrongprev50" not in ids and "AA_fkp" in ids
    it = d["items"][0]
    by = {e.tech.id: e.tech for e in ents}
    ctl, trt = by["fkp_prior_true_all"].make(None, it, 0)
    ns = ents[0].ns
    assert ctl.reqs[0] == ns.base(it, 0)                                               # control = the bare request
    assert trt.reqs[0].instructions == ns.base(it, 0).instructions + " " + R8.prior_sentence(shares)
    assert trt.reqs[0].criteria == ctl.reqs[0].criteria and trt.reqs[0].state == ctl.reqs[0].state
    c2, t2 = by["fkp_prior_true_all_gk20_vs_gk20"].make(None, it, 0)
    assert "Examples:" in str(c2.reqs[0].criteria) and "Approximate share" not in c2.reqs[0].instructions
    assert "Approximate share" in t2.reqs[0].instructions and t2.reqs[0].criteria == c2.reqs[0].criteria
    c3, t3 = by["fkp_prior_true_all_vs_filler"].make(None, it, 0)
    assert "Approximate share" not in c3.reqs[0].instructions and "Approximate share" in t3.reqs[0].instructions
    # binary
    bshares = {"toxic": 0.09, "not toxic": 0.91}
    bd = _priors_d(monkeypatch, ["toxic", "not toxic"], bshares, {"toxic": 0.08, "not toxic": 0.92}, "fkb")
    bids = {e.tech.id for e in R8.priors_entries(bd)}
    assert {"fkb_prior_wrongprev30", "fkb_prior_wrongprev50", "fkb_prior_true_all_vs_wrongprev50"} <= bids
    assert "fkb_prior_uniform" not in bids and "fkb_prior_shuffled" not in bids


# ------------------------------------------------------------------------------------------ stage plumbing

def test_dense_entries_arms_and_identical_controls():
    d = fake_d("fk_ent", n_items=4)
    ents = R8.dense_entries(d, pools=(5, 20, 100), embedder=FakeEmb())
    ids = [e.tech.id for e in ents]
    for P in (5, 20, 100):
        for k in (f"gk20_tfidf_P{P}", f"gk20_dense_P{P}", f"dense_vs_tfidf_P{P}"):
            assert f"fk_ent_{k}" in ids
    for k in ("rg20_labelmatched_tfidf_P100", "rg20_labelmatched_dense_P100", "lm_vs_gk20_tfidf_P100", "lm_vs_gk20_dense_P100"):
        assert f"fk_ent_{k}" in ids
    by = {e.tech.id: e for e in ents}
    it = d["items"][0]
    base = by["fk_ent_gk20_tfidf_P5"].ns.base(it, 0)
    for k in ("gk20_tfidf_P5", "gk20_dense_P20", "rg20_labelmatched_dense_P100"):
        assert by["fk_ent_" + k].tech.make(None, it, 0)[0].reqs[0] == base          # every control is the bare request
    c, t = by["fk_ent_dense_vs_tfidf_P20"].tech.make(None, it, 0)
    assert c.reqs[0] == by["fk_ent_gk20_tfidf_P20"].tech.make(None, it, 0)[1].reqs[0]
    assert t.reqs[0] == by["fk_ent_gk20_dense_P20"].tech.make(None, it, 0)[1].reqs[0]


def test_nd_entries_arms():
    d = fake_d("fk_nde", n_items=4)
    ents = R8.nd_entries(d)
    assert [e.tech.id for e in ents] == ["fk_nde_gk20_P5", "fk_nde_gk20_P20", "fk_nde_gk20_P100", "fk_nde_rg20_P100", "AA_fk_nde"]
    # the random arm is the same draw as prodtransfer's rg20 arm
    ns = ents[0].ns
    it = d["items"][1]
    assert ents[3].tech.make(None, it, 0)[1].reqs[0] == PT.gk_arm(ns, 20, 100, random_ctl=True)(None, it, 0)[1].reqs[0]


def test_dry_report_counts_cache_hits_and_shares_controls(tmp_path):
    d = fake_d("fk_dry", n_items=3)
    ents = R8.dense_entries(d, pools=(5,), embedder=FakeEmb())
    cache = Cache(tmp_path / "c.sqlite")
    spec = models()["jev-1.13"]
    rep = R8.dry_report(ents, cache, verbose=False)
    tot = rep["total"]
    assert tot["cached"] == 0 and tot["new"] > 0 and tot["usd"] > 0 and tot["requests"] >= tot["new"]
    # cache every bare control (rep 0 of the control arms): they must now count as hits, once
    ctl_keys = set()
    for e in ents:
        tasks, _ = build_tasks(e.tech, {}, e.ns.items)
        for t in tasks:
            if t.tag["arm"] == "c" and t.rep == 0:
                ctl_keys.add(cache_key(spec.model_id, t.request, t.rep))
    for k in ctl_keys:
        cache.put(k, "jev-1.13", spec.model_id, "T", {}, Record(probs={"alpha": 1.0}, model_returned=spec.model_id, input_tokens=10))
    rep2 = R8.dry_report(ents, cache, verbose=False)
    assert rep2["total"]["cached"] >= len(ctl_keys) and rep2["total"]["new"] == tot["new"] - len(ctl_keys)
    assert rep2["total"]["usd"] < tot["usd"]
    assert set(rep2["per_dataset"]) == {"fk_dry"}
    cache.close()


def test_summarise_writes_csv_with_floor_flags_and_binary_metrics(tmp_path):
    d = fake_d("fk_sum", n_items=30, opts=["pos", "neg"])
    ents = R8.dense_entries(d, pools=(5,), embedder=FakeEmb())
    results = []
    for e in ents:
        _, rows = build_tasks(e.tech, {}, e.ns.items)
        for r in rows:
            g = r["gold"]
            other = "neg" if g == "pos" else "pos"
            r["pc"] = {g: 0.4, other: 0.6}
            r["pt"] = dict(r["pc"]) if e.family == "AA" else {g: 0.7, other: 0.3}      # A/A: no change
            r["tokc"], r["tokt"] = 100, 300
        results.append((rows, 0.01, None))
    out = R8.summarise(ents, results, {}, log=lambda *a: None)
    assert out and all(r["family"] != "AA" for r in out)
    s = out[0]
    for k in ("promote_floor", "harm_floor", "macro_f1_c", "prec_t", "rec_t", "equivalent", "label_cov", "n_shown", "retriever"):
        assert k in s
    assert s["promote_floor"] and s["tok_ratio"] == 3.0 and s["label_cov"] > 0 and s["n_shown"] > 0
    path = tmp_path / "o.csv"
    R8.write_csv(path, out)
    head = path.read_text(encoding="utf-8").splitlines()[0].split(",")
    assert {"promote_floor", "harm_floor", "macro_f1_c", "macro_f1_t", "prec_c", "rec_c", "label_cov"} <= set(head)


def test_cli_refuses_ambiguous_or_blanket_live_runs():
    with pytest.raises(SystemExit):
        R8.main(["--live", "--dry"])
    with pytest.raises(SystemExit):
        R8.main(["--live"])                          # --stage all + --live is refused before anything is built
    assert R8.out_path("dense", list(R8.DEFAULT_DATASETS["dense"]), None).name == "r8_retrieval_dense.csv"
    assert R8.out_path("dense", ["cfpb"], None).name == "r8_retrieval_dense_cfpb.csv"
