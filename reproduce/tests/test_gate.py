"""Offline tests for the pre-registered Gate run: freeze manifest, sealed labels, test/pool disjointness and de-duplication,
arm builders identical to the dev builders, the fixed vote, and the pre-registered decision rule. No network, no API."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from jev_prompt_lab.datasets import gate as G
from jev_prompt_lab.datasets import prod
from jev_prompt_lab.stages import gate as S

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import freeze_manifest as FM  # noqa: E402

OPTS = ["card_lost", "card_arrival", "exchange_rate"]
POOL = {
    "card_lost": ["I lost my card yesterday and need a new one", "my card was stolen at the station",
                  "someone took my wallet with the card inside", "card missing after the trip"],
    "card_arrival": ["when will my new card arrive in the post", "my card has not arrived yet",
                     "how long does card delivery take", "still waiting for the card to be delivered"],
    "exchange_rate": ["what exchange rate do you use for euros", "the rate for dollars looks wrong",
                      "how is the currency conversion rate set", "why did I get a bad exchange rate"],
}
DEV_ROWS = [("I cannot find my card anywhere", "card_lost"), ("is my card in the mail yet", "card_arrival"),
            ("which rate applies to pounds", "exchange_rate"), ("card got stolen on the bus", "card_lost")]
INSTR = ["What is the customer asking about?", "What does this banking customer need help with?"]


def toy_dev(name: str = "toy") -> dict:
    items = prod._items(name, DEV_ROWS, OPTS, INSTR[0], "CC", "toy")
    prod.PRIORS[name] = {"card_lost": 0.5, "card_arrival": 0.3, "exchange_rate": 0.2}
    prod.REST_PRIORS[name] = {"card_lost": 0.5, "card_arrival": 0.3, "exchange_rate": 0.2}
    return {"name": name, "opts": list(OPTS), "instr": list(INSTR), "pool": {k: list(v) for k, v in POOL.items()},
            "items": items, "license": "CC", "note": "toy", "salt": name,
            "definitions": {"card_lost": "The card is lost or stolen.", "card_arrival": "A new card has not arrived.",
                            "exchange_rate": "Questions about currency conversion rates."}}


TEST_CANDS = [(0, "my card was stolen at the station", "card_lost"),                          # exact pool twin
              (1, "My card was STOLEN at the station!", "card_lost"),                         # exact after normalisation
              (2, "what exchange rate do you use for euros please", "exchange_rate"),         # near twin (cos >= 0.9)
              (3, "the delivery of my replacement card is late", "card_arrival"),
              (4, "do you charge a fee for converting yen", "exchange_rate"),
              (5, "I think I left my card in a taxi", "card_lost"),
              (6, "I think I left my card in a taxi", "card_lost"),                           # internal duplicate of 5
              (7, "Card got stolen on the bus.", "card_lost")]                                # twin of a DEV item


def toy_set(unseal: bool = False, label_ok=None, key: str = "toy") -> G.GateSet:
    dev = toy_dev(key)
    cands = [(i, t, g if unseal else None) for i, t, g in TEST_CANDS]
    return G.finish(key, dev, cands, unseal=unseal, label_ok=label_ok, lic="CC", attr="toy", src="toy test")


def fake_embedder(tmp_path):
    from jev_prompt_lab.stages.r8_retrieval import DenseEmbedder

    def back(texts):
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for j, t in enumerate(texts):
            for w in t.lower().split():
                out[j, int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1.0
        return out + 1e-3
    return DenseEmbedder(model="fake-test-model", cache_dir=tmp_path, backend=back)


def wire(arm):
    return [json.dumps(r.wire("jev-1.13.0"), sort_keys=False) for r in arm.reqs] + [arm.rep]


# ------------------------------------------------------------------------------------------ freeze manifest

def _mini_repo(tmp_path: Path) -> list[str]:
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "preregistration.md").write_text("# prereg\n", encoding="utf-8")
    (tmp_path / "registry" / "datasets").mkdir(parents=True)
    (tmp_path / "registry" / "datasets" / "a.json").write_text("{}", encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "code.py").write_text("x = 1\n", encoding="utf-8")
    return ["reports/preregistration.md", "src/code.py"]


def test_manifest_write_and_verify(tmp_path):
    code = _mini_repo(tmp_path)
    path = FM.write(tmp_path, code_files=code)
    man = json.loads(path.read_text(encoding="utf-8"))
    assert set(man["files"]) == {"reports/preregistration.md", "src/code.py", "registry/datasets/a.json"}
    assert man["aggregate_sha256"] == FM.aggregate(man["files"])
    ok, probs, _ = FM.verify(path, tmp_path)
    assert ok and not probs
    assert FM.latest(tmp_path / "registry" / "freeze") == path
    # a manifest in registry/freeze is not itself frozen, so a second freeze does not invalidate the first
    ok2, _, _ = FM.verify(path, tmp_path)
    assert ok2


def test_manifest_detects_change_addition_and_removal(tmp_path):
    code = _mini_repo(tmp_path)
    path = FM.write(tmp_path, code_files=code)
    (tmp_path / "src" / "code.py").write_text("x = 2\n", encoding="utf-8")
    ok, probs, _ = FM.verify(path, tmp_path)
    assert not ok and "changed: src/code.py" in probs
    (tmp_path / "src" / "code.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "registry" / "datasets" / "new.json").write_text("{}", encoding="utf-8")
    ok, probs, _ = FM.verify(path, tmp_path)
    assert not ok and "added: registry/datasets/new.json" in probs
    (tmp_path / "registry" / "datasets" / "new.json").unlink()
    (tmp_path / "registry" / "datasets" / "a.json").unlink()
    ok, probs, _ = FM.verify(path, tmp_path)
    assert not ok and "missing: registry/datasets/a.json" in probs


def test_manifest_detects_edited_manifest(tmp_path):
    code = _mini_repo(tmp_path)
    path = FM.write(tmp_path, code_files=code)
    man = json.loads(path.read_text(encoding="utf-8"))
    man["files"]["src/code.py"] = "0" * 64
    path.write_text(json.dumps(man), encoding="utf-8")
    ok, probs, _ = FM.verify(path, tmp_path)
    assert not ok


def test_live_and_analyze_refuse_without_a_valid_manifest(tmp_path):
    bogus = tmp_path / "manifest_missing.json"
    for mode in ("--live", "--analyze"):
        with pytest.raises(SystemExit) as e:
            S.main([mode, "--manifest", str(bogus)])
        assert "REFUSED" in str(e.value)
    with pytest.raises(SystemExit):
        S.require_frozen(str(bogus))


def test_frozen_file_list_covers_gate_code_and_builders():
    for rel in ("reports/preregistration.md", "src/jev_prompt_lab/datasets/gate.py", "src/jev_prompt_lab/stages/gate.py",
                "scripts/freeze_manifest.py", "src/jev_prompt_lab/stages/prodtransfer.py", "src/jev_prompt_lab/stages/r8_retrieval.py",
                "src/jev_prompt_lab/stages/r8_mechanism.py", "src/jev_prompt_lab/stages/round7.py", "src/jev_prompt_lab/stages/newdata.py",
                "src/jev_prompt_lab/screen.py", "src/jev_prompt_lab/types.py", "src/jev_prompt_lab/transforms/core.py",
                "src/jev_prompt_lab/datasets/prod.py", "src/jev_prompt_lab/datasets/prod_ext.py"):
        assert rel in FM.CODE_FILES
    for rel in FM.CODE_FILES:
        assert (ROOT / rel).is_file(), rel


# ------------------------------------------------------------------------------------------ sealed labels, dedup, disjointness

def test_labels_are_sealed_by_default_and_unseal_needs_the_manifest():
    gs = toy_set()
    assert gs.sealed and all(it.gold == G.SEALED for it in gs.items)
    with pytest.raises(G.SealedError):
        G._guard(True, False)
    for key in G.BUILDERS:                         # the guard runs before any download
        with pytest.raises(G.SealedError):
            G.build(key, unseal=True)


def test_pool_twins_are_removed_not_reassigned():
    gs = toy_set()
    origs = {it.meta["orig_idx"] for it in gs.items}
    assert origs == {3, 4, 5, 6}
    assert gs.info["removed_twins"] == 4 and gs.info["candidates"] == len(TEST_CANDS)
    pool_keys = {G.norm_key(t) for v in gs.dev["pool"].values() for t in v}
    dev_keys = {G.norm_key(it.request.state) for it in gs.dev["items"]}
    assert not any(G.norm_key(it.request.state) in pool_keys | dev_keys for it in gs.items)
    assert gs.dev["pool"] == POOL                  # the pool is untouched


def test_near_twin_threshold():
    pool = [t for v in POOL.values() for t in v]
    flags = G.pool_twins(["what exchange rate do you use for euros please", "how do I close my account"], pool)
    assert flags == [True, False]
    assert G.pool_twins(["what exchange rate do you use for euros please"], pool, thresh=0.999) == [False]


def test_internal_duplicates_share_a_bootstrap_cluster():
    gs = toy_set()
    by = {it.meta["orig_idx"]: it.meta["cluster"] for it in gs.items}
    assert by[5] == by[6] and by[3] != by[4]


def test_order_is_label_free_nested_and_shared_by_variants():
    a, b = toy_set(unseal=False), toy_set(unseal=True)
    assert [i.id for i in a.items] == [i.id for i in b.items]
    assert a.info["candidates_digest"] == b.info["candidates_digest"]
    c = G.finish("toy_c", toy_dev("toy_c"), [(i, t, None) for i, t, _ in TEST_CANDS], unseal=False, label_ok=None, lic="", attr="",
                 src="", order_name="toy")
    assert [i.meta["orig_idx"] for i in c.items] == [i.meta["orig_idx"] for i in a.items]


def test_label_filter_only_when_unsealed():
    keep = lambda g: g != "exchange_rate"
    sealed = toy_set(unseal=False, label_ok=keep)
    opened = toy_set(unseal=True, label_ok=keep)
    assert len(sealed.items) == 4 and len(opened.items) == 3
    assert all(it.gold != "exchange_rate" for it in opened.items)
    assert opened.info["candidates_digest"] == sealed.info["candidates_digest"]


def test_gate_items_use_dev_options_and_first_paraphrase():
    gs = toy_set()
    for it in gs.items:
        assert it.request.instructions == INSTR[0] and list(it.request.criteria) == OPTS
        assert it.id.startswith("toy-test-")


# ------------------------------------------------------------------------------------------ builders identical to dev

def _bundle(tmp_path, unseal=True):
    gs = toy_set(unseal=unseal)
    emb = fake_embedder(tmp_path)
    return gs, S.gate_ns(gs, "tfidf"), S.gate_ns(gs, "dense", emb), emb


def test_gate_vectorizer_is_the_dev_vectorizer(tmp_path):
    from jev_prompt_lab.stages.prodtransfer import NS
    gs, ns, _nd, _ = _bundle(tmp_path)
    dev_ns = NS(gs.dev)
    assert ns.tf.vocabulary_ == dev_ns.tf.vocabulary_          # no confirmatory text entered the retriever
    assert [i.id for i in ns.items] == [i.id for i in gs.items]


@pytest.mark.parametrize("builder", ["gk_tfidf", "gk_dense", "top3", "priors", "persona", "caps", "polite", "fan8", "fan8_last", "defs"])
def test_arm_builders_identical_to_dev_builders(tmp_path, builder):
    from jev_prompt_lab.stages import r8_mechanism as RM
    from jev_prompt_lab.stages import r8_retrieval as RR
    from jev_prompt_lab.stages.newdata import battery
    from jev_prompt_lab.stages.prodtransfer import NS, gk_arm
    from jev_prompt_lab.stages.round7 import phrasing_arms
    gs, ns, nd, emb = _bundle(tmp_path)
    tech = S.build_arm(S.ArmSpec("GATE_x", "toy", builder, 10, "primary", ""), ns, nd)
    dev_ns = NS(gs.dev)
    if builder == "gk_tfidf":
        ref = gk_arm(dev_ns, 20, 100)
    elif builder == "gk_dense":
        ref = next(e.tech.make for e in RR.dense_entries(gs.dev, (100,), emb) if e.tech.id == "toy_gk20_dense_P100")
    elif builder == "top3":
        ref = next(t.make for t in RM.n102_techs(dev_ns, 4, 2) if t.id == "R8M_toy_N102_top3_uniform")
    elif builder == "priors":
        ref = next(e.tech.make for e in RR.priors_entries(gs.dev) if e.tech.id == "toy_prior_true_all_vs_shuffled")
    elif builder in ("persona", "caps", "polite"):
        ref = next(t.make for t in phrasing_arms(dev_ns) if t.id == f"R7E_toy_{builder}")
    elif builder in ("fan8", "fan8_last"):
        ref = next(t.make for t in RM.n104_techs(dev_ns, 4, 2)
                   if t.id == ("R8M_toy_N104_fan_k8_last" if builder == "fan8_last" else "R8M_toy_N104_fan_k8"))
    else:
        ref = next(t.make for t in battery(dev_ns, 4) if t.id == "ND_toy_defs")
    for item in gs.dev["items"]:                      # same dev item -> byte-identical control and treatment requests
        for para in (0, 1):
            g_c, g_t = tech.make({}, item, para)
            r_c, r_t = ref({}, item, para)
            assert wire(g_c) == wire(r_c) and wire(g_t) == wire(r_t)
    assert tech.paras == 2 and tech.id == "GATE_x"
    for item in gs.items:                             # confirmatory items build too, with the dev option set
        c, t = tech.make({}, item, 0)
        assert set(c.reqs[0].option_names()) == set(OPTS)


def test_unknown_builder_is_rejected(tmp_path):
    _gs, ns, nd, _ = _bundle(tmp_path)
    with pytest.raises(ValueError):
        S.build_arm(S.ArmSpec("GATE_x", "toy", "nope", 1, "primary", ""), ns, nd)


# ------------------------------------------------------------------------------------------ the fixed vote

def test_vote_probs_weighting_and_prior_correction():
    sims = np.array([0.9, 0.6, 0.5, -0.5])
    labels = ["a", "b", "b", "a"]
    p = S.vote_probs(sims, labels, ["a", "b"], k=3, eps=1e-3)
    assert abs(sum(p.values()) - 1) < 1e-9 and p["a"] < p["b"]      # 0.9 vs 0.6 + 0.5; the negative 4th is outside k=3
    p1 = S.vote_probs(sims, labels, ["a", "b"], k=1)
    assert max(p1, key=p1.get) == "a"
    pc = S.vote_probs(sims, labels, ["a", "b"], k=3, prior={"a": 0.9, "b": 0.1}, pool_share={"a": 0.5, "b": 0.5})
    assert max(pc, key=pc.get) == "a"                                # the prior moves the decision
    same = S.vote_probs(sims, labels, ["a", "b"], k=3, prior={"a": 0.5, "b": 0.5}, pool_share={"a": 0.5, "b": 0.5})
    assert all(abs(same[o] - p[o]) < 1e-9 for o in p)               # uniform prior = no correction


def test_votes_for_gate_items(tmp_path):
    gs, _ns, nd, _ = _bundle(tmp_path)
    v = S.votes_for(nd, gs, 10)
    assert set(v) == {it.id for it in gs.items}
    assert all(abs(sum(p.values()) - 1) < 1e-9 and set(p) == set(OPTS) for p in v.values())


# ------------------------------------------------------------------------------------------ the pre-registered rule

def test_family_is_the_preregistered_one():
    assert len(S.TESTS) == 15 and len(set(S.FAMILY)) == 15
    assert sorted({t.hyp for t in S.TESTS}) == [f"H{i}" for i in range(1, 9)]
    used = set()
    for t in S.TESTS:
        for c in t.comps:
            assert c.arm in S.ARM
            used.add(c.arm)
            if c.ref.startswith("arm:"):
                assert c.ref[4:] in S.ARM
                used.add(c.ref[4:])
        assert t.kind in ("sup", "harm", "tost", "noninf")
        if t.kind in ("tost", "noninf"):
            assert t.margin == S.MARGIN == 0.02
    primary = {a.id for a in S.ARMS if a.role == "primary"}
    assert primary <= used | {"GATE_b77full_gk20_tfidf_P100", "GATE_tweetfin_gk20_tfidf_P100"}
    assert S.PARAS == 2 and S.ALPHA == 0.05 and S.LOGP_CLIP == 0.01 and S.VOTE_K == 10


def test_holm():
    h = S.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert h["a"]["reject"] and not h["c"]["reject"] and not h["b"]["reject"]
    assert abs(h["a"]["p_holm"] - 0.03) < 1e-12 and abs(h["c"]["p_holm"] - 0.06) < 1e-12 and abs(h["b"]["p_holm"] - 0.06) < 1e-12
    h2 = S.holm({"a": 0.001, "b": 0.02, "c": 0.04})
    assert all(v["reject"] for v in h2.values())


def test_bootstrap_and_p_values():
    rng = np.random.default_rng(0)
    v = rng.normal(0.05, 0.3, 2000)
    cl = [f"g{i // 2}" for i in range(2000)]
    d = S.boot_means(v, cl, draws=2000, seed=1)
    assert abs(d.mean() - v.mean()) < 0.005 and 0.004 < d.std() < 0.012
    assert S.p_value("sup", d) < 0.001 and S.p_value("harm", d) > 0.99
    z = S.boot_means(np.zeros(500), [str(i) for i in range(500)], draws=1000)
    assert S.p_value("tost", z, 0.02) == 1 / 1001 and S.p_value("noninf", z, 0.02) == 1 / 1001


def test_score_test_and_decisions(tmp_path):
    gs, ns, nd, _ = _bundle(tmp_path)
    bd = S.Bundle(sets={"tweetfin": gs}, ns={"tweetfin": ns}, nsd={"tweetfin": nd})
    many = []
    for k in range(400):
        it = gs.items[k % len(gs.items)]
        many.append(type(it)(f"{it.id}-{k}", it.request, it.gold, it.license, it.attribution, {**it.meta, "cluster": f"c{k}"}))
    ns.items = many
    rng = np.random.default_rng(3)
    gain = {it.id: {"gold": it.gold, "n_para": 2, "acc_c": 0.0, "acc_t": float(rng.random() < 0.6), "lp_c": -1.0, "lp_t": -0.5,
                    "br_c": 0.5, "br_t": 0.3} for it in many}
    same = {it.id: {"gold": it.gold, "n_para": 2, "acc_c": 1.0, "acc_t": 1.0, "lp_c": -0.1, "lp_t": -0.1, "br_c": 0.1, "br_t": 0.1}
            for it in many}
    tables = {"GATE_tweetfin_gk20_tfidf_P100": gain, "GATE_tweetfin_persona": same}
    sup = S.score_test(S.TestSpec("X1", "H1", "sup", (S.Comp("GATE_tweetfin_gk20_tfidf_P100"),)), tables, {}, bd)
    assert sup["estimate"] > 0.5 and sup["p_raw"] < 1e-3 and S.decide(sup, True) == "confirmed"
    eq = S.score_test(S.TestSpec("X6", "H6", "tost", (S.Comp("GATE_tweetfin_persona"),), margin=0.02), tables, {}, bd)
    assert eq["estimate"] == 0 and eq["p_raw"] < 1e-3 and S.decide(eq, True) == "equivalent"
    far = S.score_test(S.TestSpec("X6b", "H6", "tost", (S.Comp("GATE_tweetfin_gk20_tfidf_P100"),), margin=0.02), tables, {}, bd)
    assert S.decide(far, False) == "not equivalent"
    br = S.score_test(S.TestSpec("X1b", "H1", "sup", (S.Comp("GATE_tweetfin_gk20_tfidf_P100"),)), tables, {}, bd, metric="br")
    assert br["estimate"] > 0                                           # Brier gain is positive when Brier falls


def test_dry_estimate_on_toy_bundle(tmp_path):
    gs, ns, nd, _ = _bundle(tmp_path, unseal=False)
    bd = S.Bundle(sets={"tweetfin": gs}, ns={"tweetfin": ns}, nsd={"tweetfin": nd})
    for aid in ("GATE_tweetfin_gk20_tfidf_P100", "GATE_tweetfin_persona", "GATE_tweetfin_fan_k8"):
        bd.techs[aid] = S.build_arm(S.ARM[aid], ns, nd)

    class Empty:
        def get(self, key):
            return None
    est = S.estimate(bd, Empty(), list(bd.techs))
    first, second = est["arms"][0], est["arms"][1]
    assert first["new"] == first["unique"] and first["est_usd"] > 0
    assert second["shared_with_earlier"] == 2 * len(gs.items)          # the bare control is counted once, with the first arm
    assert est["total_usd"] == pytest.approx(sum(r["est_usd"] for r in est["arms"]))
