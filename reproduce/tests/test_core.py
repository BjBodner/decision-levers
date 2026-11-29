import asyncio

import pytest

from jev_prompt_lab.analysis import metrics as M
from jev_prompt_lab.backends.base import parse_decision_response
from jev_prompt_lab.backends.mock import MockBackend
from jev_prompt_lab.backends.openai_compat import render_prompt
from jev_prompt_lab.budget import BudgetError, BudgetGuard
from jev_prompt_lab.cache import Cache, cache_key
from jev_prompt_lab.config import models
from jev_prompt_lab.datasets import synthetic
from jev_prompt_lab.runner import Task, plan, run_tasks
from jev_prompt_lab.transforms import (add_definitions, embed_examples, permute_options, shuffle_example_labels,
                                       token_pad)
from jev_prompt_lab.types import Request, changed_points

BASE = Request(state="my card has not arrived", qtype="choice", instructions="What is this about?",
               criteria={"card_arrival": None, "lost_card": None, "refund": None})
DEFS = {"card_arrival": "Card has not arrived", "lost_card": "Card is lost", "refund": "Wants money back"}
EX = {"card_arrival": ["where is my card", "card never came", "still waiting for card"],
      "lost_card": ["i lost my card", "card is missing", "cannot find my card"],
      "refund": ["refund please", "money back", "reverse this charge"]}


# ---- fixtures are the verbatim response examples from the vendors' docs ----
JEV_DOC = {"model": "jev-1.13.0", "answers": {"q": {"type": "choice", "choice": "technical", "confidence": 1.0,
           "probabilities": {"technical": 1.0, "billing": 0.0, "sales": 0.0}}}, "usage": {"input_tokens": 428, "output_tokens": 73}}
PPLX_NOUL = {"model": "pplx-decider-latest", "answers": {"q": {"type": "noul", "noul": 0.9424522889347015}},
             "usage": {"input_tokens": 367, "output_tokens": 3}}
PPLX_SCORE = {"model": "x", "answers": {"q": {"type": "score", "score": 1.78, "confidence": 0.78,
              "legend": {"0": "a", "1": "b", "2": "c"}, "probabilities": {"0": 0.008, "1": 0.199, "2": 0.792}}},
              "usage": {"input_tokens": 1, "output_tokens": 1}}


def test_parse_choice_noul_score():
    r = parse_decision_response(BASE, JEV_DOC, 0.1)
    assert r.probs["technical"] == 1.0 and r.model_returned == "jev-1.13.0" and r.input_tokens == 428
    n = parse_decision_response(BASE, PPLX_NOUL, 0.1)
    assert n.probs["true"] == pytest.approx(0.9424522889347015) and n.probs["true"] + n.probs["false"] == pytest.approx(1)
    s = parse_decision_response(BASE, PPLX_SCORE, 0.1)
    assert set(s.probs) == {"0", "1", "2"}


def test_cache_key_distinguishes_permutations_and_reps():
    perm = permute_options(BASE, seed=1)
    assert list(perm.criteria) != list(BASE.criteria)
    assert cache_key("m", BASE) != cache_key("m", perm), "option ORDER must change the key"
    assert cache_key("m", BASE, 0) != cache_key("m", BASE, 1)
    assert cache_key("m", BASE) == cache_key("m", BASE)


def test_transforms_edit_exactly_one_injection_point():
    assert changed_points(BASE, permute_options(BASE, 1)) == {"option_order"}
    assert changed_points(BASE, add_definitions(BASE, DEFS)) == {"option_descriptions"}
    assert changed_points(BASE, token_pad(BASE, 20)) == {"instructions"}
    assert changed_points(BASE, embed_examples(BASE, EX, 3, "instructions")) == {"instructions"}
    assert changed_points(BASE, embed_examples(BASE, EX, 3, "state")) == {"state"}
    assert changed_points(BASE, embed_examples(BASE, EX, 3, "descriptions", DEFS)) == {"option_descriptions"}
    assert embed_examples(BASE, EX, 0, "state") == BASE


def test_shuffled_labels_keep_texts_but_move_them():
    sh = shuffle_example_labels(EX, seed=0)
    assert sorted(t for v in sh.values() for t in v) == sorted(t for v in EX.values() for t in v)
    assert all(t not in EX[n] for n, v in sh.items() for t in v)


def test_synthetic_deterministic_and_labelled():
    a, b = synthetic.tickets(20, 1), synthetic.tickets(20, 1)
    assert [i.request for i in a] == [i.request for i in b]
    assert synthetic.tickets(20, 1, "test")[0].id != a[0].id
    assert all(i.gold in synthetic.DEPTS for i in a)
    pf = synthetic.planted_facts(10, 0)
    assert all(i.gold in ("true", "false") for i in pf)
    sv = synthetic.severity(10, 0)
    assert all(i.request.qtype == "score" and i.gold in "0123" for i in sv)


def test_metrics():
    ps = [{"a": 0.9, "b": 0.1}, {"a": 0.2, "b": 0.8}, {"a": 0.6, "b": 0.4}]
    g = ["a", "b", "b"]
    assert M.accuracy(ps, g) == pytest.approx(2 / 3)
    assert M.brier(ps[0], "a") == pytest.approx(0.02)
    assert M.flip_rate(ps, ps) == 0
    assert 0 <= M.ece_grid(ps, g) <= 1
    # perfectly calibrated coin-flip model: excess ECE should be ~0, raw ECE is the positive null
    rng_ps = [{"a": 0.7, "b": 0.3}] * 400
    gold = ["a"] * 280 + ["b"] * 120
    assert abs(M.ece_excess(rng_ps, gold, draws=50)) < 0.05
    n10, n01, p = M.mcnemar_exact([True] * 10 + [False] * 2, [False] * 10 + [True] * 2)
    assert (n10, n01) == (10, 2) and p < 0.05
    assert M.mcnemar_exact([True, False], [True, False])[2] == 1.0
    m, lo, hi = M.paired_bootstrap([0.1] * 50 + [0.0] * 50, resamples=500)
    assert lo < m < hi
    # plan power table: 5 points, 10% discordant -> ~310
    assert abs(M.mcnemar_n(0.05, 0.10) - 310) <= 5
    assert abs(M.mcnemar_n(0.02, 0.08) - 1570) <= 10


def test_render_prompt_letters():
    p, letters = render_prompt(add_definitions(BASE, DEFS))
    assert letters == {"A": "card_arrival", "B": "lost_card", "C": "refund"} and "A. card_arrival: Card has not arrived" in p


def _tasks(n=6):
    return [Task(r, {"dataset": "t", "item_id": f"i{i}", "gold": "billing", "rep": rep}, rep=rep)
            for i, r in enumerate(i.request for i in synthetic.tickets(n, 0)) for rep in (0, 1)]


def test_runner_caches_and_never_pays_twice(tmp_path):
    cache = Cache(tmp_path / "c.sqlite")
    spec = models()["jev-1.13"]
    be = MockBackend(spec)
    guard = BudgetGuard(cache)
    tasks = _tasks()
    r1 = asyncio.run(run_tasks(tasks, be, cache, guard, "S0"))
    calls = be.calls
    assert r1.sent == len(tasks) and calls == len(tasks)
    r2 = asyncio.run(run_tasks(tasks, be, cache, guard, "S0"))
    assert r2.sent == 0 and be.calls == calls
    assert cache.total_spend() > 0
    _, rep = plan(tasks, be, cache)
    assert rep.total == len(tasks) and rep.cached == len(tasks)


def test_identical_requests_pay_once_but_every_item_is_logged(tmp_path):
    cache = Cache(tmp_path / "c.sqlite")
    be = MockBackend(models()["jev-1.13"])
    req = synthetic.tickets(1, 0)[0].request
    tasks = [Task(req, {"dataset": "t", "item_id": f"dup{i}", "gold": "billing", "rep": 0}) for i in range(5)]
    asyncio.run(run_tasks(tasks, be, cache, BudgetGuard(cache), "S0"))
    assert be.calls == 1
    assert sorted(t["item_id"] for *_, t, _r in cache.rows("S0")) == [f"dup{i}" for i in range(5)]


def test_budget_freeze_and_hard_stop(tmp_path, monkeypatch):
    monkeypatch.delenv("JPL_SPEND_CEILING_USD", raising=False)   # a session ceiling in the shell must not leak in
    cache = Cache(tmp_path / "c.sqlite")
    cache.add_spend(0, "x", "S1", 0, 0, 137.5)
    g = BudgetGuard(cache)
    with pytest.raises(BudgetError):
        g.check("S1")
    g.check("S3")                       # confirmation may continue past the freeze
    with pytest.raises(BudgetError):
        g.check("S3", 13.0)             # but not past the $150 hard stop


def test_cell_cap_refuses_runaway(tmp_path):
    cache = Cache(tmp_path / "c.sqlite")
    be = MockBackend(models()["jev-1.13"])
    with pytest.raises(BudgetError):
        asyncio.run(run_tasks(_tasks(), be, cache, BudgetGuard(cache), "S0", cell_cap_usd=1e-12))
