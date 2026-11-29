"""Shared request set for the open-clone pilot (round 14, backlog M07/M08).

Reads the byte-identical Jev requests exported by experiments/llm_replication/export_requests.py (paraphrase 0, cached
Jev 1.13 vectors attached) and selects the pre-registered arms (prereg.json) on the first N items. One clone-only arm is
derived without changing any exported text: `abs_def_vs_abs_bare` renames def_what's treatment request (names +
definitions) with the same item's N101 id map, so the definitions are byte-identical to def_what and the ids and option
order are byte-identical to the N101 abstract-id request.

No network, no model: pure JSON. Importable from any venv (stdlib only).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXPORT = ROOT / "experiments" / "llm_replication" / "export"
SCORES = HERE / "scores"
DATASETS = ["b77_20", "tweetfin"]
N_ITEMS = 120
ARMS = ["knn20_P100", "top3_wrong", "phr_persona", "role_expert", "prior_true_all_vs_shuffled",
        "N101_abs_bare_vs_names_bare", "N101_abs_gk_vs_abs_bare", "def_what", "abs_def_vs_abs_bare"]
DERIVED = {"abs_def_vs_abs_bare"}


def rid(rj: dict) -> str:
    """Same request hash as export_requests.rid."""
    return hashlib.sha1(json.dumps(rj, ensure_ascii=False, sort_keys=False).encode("utf-8")).hexdigest()[:16]


def load(ds: str, n_items: int = N_ITEMS) -> dict:
    """-> {"opts", "requests" (exported + derived), "jev", "arms": {arm: {"src", "rows"}}} restricted to the first n items."""
    ex = json.loads((EXPORT / f"{ds}.json").read_text(encoding="utf-8"))
    reqs = dict(ex["requests"])
    arms = {}
    for a in ARMS:
        if a in DERIVED:
            continue
        v = ex["arms"][a]
        arms[a] = {"src": v["src"], "rows": v["rows"][:n_items]}
    # derived: ids + definitions vs ids bare
    rows = []
    for rd, ra in zip(ex["arms"]["def_what"]["rows"][:n_items], ex["arms"]["N101_abs_bare_vs_names_bare"]["rows"][:n_items]):
        assert rd["item"] == ra["item"] and rd["gold"] == ra["gold"]
        qd, qa = reqs[rd["t"]], reqs[ra["t"]]
        m = ra["mt"]                                              # true class -> displayed id
        assert all(rd["mt"][k] == k for k in rd["mt"]), "def_what must show the true names"
        assert qd["state"] == qa["state"] and qd["instructions"] == qa["instructions"]
        crit = [[m[name], desc] for name, desc in qd["criteria"]]
        assert [c[0] for c in crit] == [c[0] for c in qa["criteria"]], "id order must equal the N101 request's"
        assert all(c[1] is None for c in qa["criteria"])
        rj = {"state": qd["state"], "instructions": qd["instructions"], "criteria": crit}
        h = rid(rj)
        reqs.setdefault(h, rj)
        rows.append({"item": ra["item"], "gold": ra["gold"], "c": ra["t"], "t": h, "mc": m, "mt": m})
    arms["abs_def_vs_abs_bare"] = {"src": "derived: def_what.t renamed by N101_abs_bare_vs_names_bare.mt; control N101 abs bare", "rows": rows}
    return {"dataset": ds, "opts": ex["opts"], "requests": reqs, "jev": ex["jev"], "arms": arms}


def needed(d: dict) -> list[str]:
    """Unique request hashes in item-major order (requests of one item are adjacent)."""
    out, seen = [], set()
    n = max(len(v["rows"]) for v in d["arms"].values())
    for i in range(n):
        for a in ARMS:
            rows = d["arms"][a]["rows"]
            if i < len(rows):
                for h in (rows[i]["c"], rows[i]["t"]):
                    if h not in seen:
                        seen.add(h)
                        out.append(h)
    return out


def render(v, indent: int = 0) -> str:
    """kev/api.py render() (identical in OpenJev wev/api.py): flatten str | object | array into the text the model sees."""
    pad = "  " * indent
    if v is None:
        return ""
    if isinstance(v, (str, int, float, bool)):
        return str(v)
    if isinstance(v, list):
        return "\n".join(f"{pad}- {render(x, indent + 1).lstrip()}" for x in v)
    return "\n".join(f"{pad}{k}:\n{render(x, indent + 1)}" if isinstance(x, (dict, list)) else f"{pad}{k}: {render(x)}"
                     for k, x in v.items())


def wire(rq: dict) -> dict:
    """The exact /v1/systemone body Jev received (types.Request.wire): one choice question 'q'."""
    return {"state": rq["state"], "questions": {"q": {"type": "choice", "instructions": rq["instructions"],
                                                      "criteria": {k: v for k, v in rq["criteria"]}}}}


def done_hashes(path: Path) -> set:
    s = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                s.add(json.loads(line)["h"])
            except Exception:
                pass
    return s


if __name__ == "__main__":
    for ds in DATASETS:
        d = load(ds)
        nd = needed(d)
        cov = {a: sum(r["c"] in d["jev"] and r["t"] in d["jev"] for r in v["rows"]) for a, v in d["arms"].items()}
        print(ds, "unique requests", len(nd), "jev coverage", cov)
