import asyncio
import re

from jev_prompt_lab.cache import Cache
from jev_prompt_lab.datasets import needles as ND
from jev_prompt_lab.stages import lenscan2


def test_n34_two_hop_low_overlap_and_decoys():
    for it in ND.needles("N34", 20, 0, 150):
        st, q = it.request.state, it.request.instructions
        v = re.search(r"valve (V-\d+)", q).group(1)
        m = re.search(rf"The (\w+) intake is controlled by valve {v}\.", st)
        assert m, "alias sentence for the target valve must be in the state"
        intake = m.group(1)
        ev = re.search(rf"The {intake} intake was sealed at (\d\d):(\d\d)\.", st)
        assert ev, "event sentence uses only the intake alias"
        assert v not in ev.group(0) and "valve" not in ev.group(0), "no literal overlap with the question"
        t = int(ev.group(1)) * 60 + int(ev.group(2))
        qh, qm = re.search(r"before (\d\d):(\d\d)", q).groups()
        cut = int(qh) * 60 + int(qm)
        assert (t < cut) == (it.gold == "true")
        # decoys lie on the other side of the cutoff
        for n, h, mi in re.findall(r"The (\w+) intake was sealed at (\d\d):(\d\d)\.", st):
            if n != intake:
                assert ((int(h) * 60 + int(mi)) < cut) != (it.gold == "true")


def test_n35_gold_by_replay_and_decoys_opposite():
    golds = []
    for it in ND.needles("N35", 40, 0, 150):
        st, q = it.request.state, it.request.instructions
        v = re.search(r"valve (V-\d+)", q).group(1)
        p = int(q[-6:-4]) * 60 + int(q[-3:-1])
        ts = sorted(int(h) * 60 + int(m) for h, m in
                    re.findall(rf"Valve {v} was (?:closed|reopened|closed again) at (\d\d):(\d\d)\.", st))
        assert len(ts) == 3 and len(set(ts)) == 3
        assert ND.closed_at(tuple(ts), p) == (it.gold == "true")
        for vid in set(re.findall(r"Valve (V-\d+) was", st)) - {v}:
            dts = tuple(int(h) * 60 + int(m) for h, m in
                        re.findall(rf"Valve {vid} was (?:closed|reopened|closed again) at (\d\d):(\d\d)\.", st))
            assert ND.closed_at(dts, p) != (it.gold == "true")
        golds.append(it.gold)
    assert 0.3 < golds.count("true") / len(golds) < 0.7


def test_deterministic_and_paired_across_lengths():
    a, b = ND.needles("N34", 5, 1, 150), ND.needles("N34", 5, 1, 150)
    assert [i.request for i in a] == [i.request for i in b]
    long = ND.needles("N34", 5, 1, 600)
    assert [i.gold for i in a] == [i.gold for i in long]                       # same facts, more filler
    assert [i.request.instructions for i in a] == [i.request.instructions for i in long]
    assert all(len(l.request.state) > len(s.request.state) * 2 for s, l in zip(a, long))


def test_depth_is_position_of_first_relevant_sentence():
    for task in ND.TASKS:
        for it in ND.needles(task, 10, 0, 600):
            assert 0.0 <= it.meta["depth"] < 1.0
    # depths spread over the document
    ds = [i.meta["depth"] for i in ND.needles("N35", 60, 0, 600)]
    assert min(ds) < 0.25 and max(ds) > 0.5


def test_no_filler_blurs_the_needle():
    assert not any(w in s.lower() for s in ND.FILLER for w in ("valve", "intake"))


def test_variants_and_task_grid():
    tasks = lenscan2.build_tasks(2, lengths=(150, 600))
    by = {(t.tag["task"], t.tag["L"], t.tag["variant"]) for t in tasks}
    assert ("N34", 150, "P14") in by and ("N34", 150, "N20") not in by
    assert {("N35", 600, v) for v in lenscan2.VARIANTS} <= by
    n20 = next(t for t in tasks if t.tag["variant"] == "N20")
    assert n20.request.state.endswith("Question: " + n20.request.instructions)
    n21 = next(t for t in tasks if t.tag["variant"] == "N21" and t.tag["task"] == "N34")
    assert "the intake it controls" in n21.request.instructions
    n21b = next(t for t in tasks if t.tag["variant"] == "N21" and t.tag["task"] == "N35")
    assert "intake" not in n21b.request.instructions and "ignore all other text" in n21b.request.instructions
    for t in tasks:
        assert {"tech", "arm", "item_id", "gold", "rep", "req", "L"} <= set(t.tag)


def test_longest_request_builds_under_limit():
    it = ND.needles("N34", 1, 0, 3000)[0]
    toks = 292 + len(it.request.state) / lenscan2.CHARS_PER_TOKEN_MEASURED
    assert toks < lenscan2.PER_QUESTION_LIMIT


def test_mock_end_to_end(tmp_path):
    cache = Cache(tmp_path / "cache_mock.sqlite")
    out = tmp_path / "lenscan2.csv"
    rows = asyncio.run(lenscan2.run(cache, n=4, mock=True, out=out, lengths=(150, 600)))
    assert out.exists()
    alls = [r for r in rows if r["depth_bin"] == "all"]
    assert {(r["task"], r["variant"], r["L"]) for r in alls} == {
        (t, v, L) for t in ("N34", "N35") for L in (150, 600) for v in lenscan2.VARIANTS if not (L == 150 and v != "P14")}
    assert all(r["n"] == 4 for r in alls)
