import asyncio
import re

from jev_prompt_lab.cache import Cache
from jev_prompt_lab.datasets import needles2 as N2
from jev_prompt_lab.stages import lenscan3

SYN = "|".join(re.escape(s) for s in N2.SYNONYMS)


def _q(it):
    q = it.request.instructions
    v = re.search(r"valve (V-\d+)", q).group(1)
    qh, qm = re.search(r"before (\d\d):(\d\d)", q).groups()
    return v, int(qh) * 60 + int(qm)


def _m(h, m):
    return int(h) * 60 + int(m)


def test_l1_synonym_single_hop_and_decoys_opposite():
    golds = []
    for it in N2.ladder("L1", 40, 0, 150):
        st = it.request.state
        v, cut = _q(it)
        assert "closed" not in st, "L1 uses synonyms only: no literal 'closed' anywhere (filler included)"
        ev = {vid: _m(h, mi) for vid, _, h, mi in re.findall(rf"Valve (V-\d+) was ({SYN}) at (\d\d):(\d\d)\.", st)}
        assert len(ev) == 4 and v in ev
        gold = it.gold == "true"
        assert (ev[v] < cut) == gold
        assert all((t < cut) != gold for vid, t in ev.items() if vid != v), "decoys on the other side of the cutoff"
        golds.append(it.gold)
    assert 0.3 < golds.count("true") / len(golds) < 0.7


def test_l2_alias_in_sentence_question_names_only_valve():
    for it in N2.ladder("L2", 40, 0, 150):
        st, q = it.request.state, it.request.instructions
        v, cut = _q(it)
        assert "intake" not in q
        ev = {vid: (name, _m(h, mi)) for name, vid, h, mi in
              re.findall(r"The (\w+) intake \(valve (V-\d+)\) was sealed at (\d\d):(\d\d)\.", st)}
        assert len(ev) == 4 and v in ev
        gold = it.gold == "true"
        assert (ev[v][1] < cut) == gold
        assert all((t < cut) != gold for vid, (_, t) in ev.items() if vid != v)
        assert len({name for name, _ in ev.values()}) == 4


def test_l3_relative_time_arithmetic_hop():
    words = {w: k for k, w in N2.HOURS.items()}
    for it in N2.ladder("L3", 60, 0, 150):
        st = it.request.state
        v, cut = _q(it)
        ev = {}
        for vid, w, h, mi in re.findall(
                r"Valve (V-\d+) was closed (one|two|three) hours? before the (\d\d):(\d\d) shift change\.", st):
            ev[vid] = _m(h, mi) - 60 * words[w]                      # the arithmetic hop the model must do
        assert len(ev) == 4 and v in ev and all(0 <= t < 1440 for t in ev.values())
        gold = it.gold == "true"
        assert (ev[v] < cut) == gold
        assert all((t < cut) != gold for vid, t in ev.items() if vid != v)
        # the closing time itself never appears literally in the target sentence
        target_sentence = re.search(rf"Valve {v} was closed [^.]*\.", st).group(0)
        assert f"{ev[v] // 60:02d}:{ev[v] % 60:02d}" not in target_sentence


def test_deterministic_and_paired_across_lengths():
    for task in N2.LADDER:
        a, b = N2.ladder(task, 5, 1, 150), N2.ladder(task, 5, 1, 150)
        assert [i.request for i in a] == [i.request for i in b]
        long = N2.ladder(task, 5, 1, 600)
        assert [i.gold for i in a] == [i.gold for i in long]                  # same facts, more filler
        assert [i.request.instructions for i in a] == [i.request.instructions for i in long]
        assert all(len(l.request.state) > len(s.request.state) * 2 for s, l in zip(a, long))


def test_depth_in_range_and_spread():
    for task in N2.LADDER:
        ds = [i.meta["depth"] for i in N2.ladder(task, 60, 0, 600)]
        assert all(0.0 <= d < 1.0 for d in ds)
        assert min(ds) < 0.25 and max(ds) > 0.5


def test_no_filler_blurs_the_needle():
    assert not any(w in s.lower() for s in N2.FILLER for w in ("valve", "intake", "closed", "shift change"))


def test_grid_variants_and_tags():
    tasks = lenscan3.build_tasks(2, lengths=(12, 600))
    by = {(t.tag["task"], t.tag["L"], t.tag["variant"]) for t in tasks}
    assert ("L1", 12, "P14") in by and ("L1", 12, "N20") not in by
    assert {(task, 600, v) for task in N2.LADDER for v in lenscan3.VARIANTS} <= by
    n20 = next(t for t in tasks if t.tag["variant"] == "N20")
    assert n20.request.state.endswith("Question: " + n20.request.instructions)
    n21 = next(t for t in tasks if t.tag["variant"] == "N21")
    assert "ignore all other text" in n21.request.instructions
    for t in tasks:
        assert {"tech", "arm", "item_id", "gold", "rep", "req", "L", "depth"} <= set(t.tag)


def test_mitigation_cells_only_below_ceiling_and_long():
    acc = {("L1", 12): 0.5, ("L1", 600): 0.99, ("L2", 600): 0.90, ("L3", 1500): 0.949, ("L3", 150): 0.6}
    assert lenscan3.select_cells(acc) == {("L2", 600), ("L3", 1500)}
    only = lenscan3.build_tasks(2, lengths=(600, 1500), variants=("N20",), cells={("L2", 600)})
    assert {(t.tag["task"], t.tag["L"]) for t in only} == {("L2", 600)}


def test_mock_end_to_end(tmp_path):
    cache = Cache(tmp_path / "cache_mock.sqlite")
    out = tmp_path / "lenscan3.csv"
    rows = asyncio.run(lenscan3.run(cache, n=4, mock=True, out=out, lengths=(12, 600)))
    assert out.exists()
    alls = [r for r in rows if r["depth_bin"] == "all"]
    assert {(r["task"], r["variant"], r["L"]) for r in alls} == {
        (t, v, L) for t in N2.LADDER for L in (12, 600) for v in lenscan3.VARIANTS if not (L == 12 and v != "P14")}
    assert all(r["n"] == 4 for r in alls)
