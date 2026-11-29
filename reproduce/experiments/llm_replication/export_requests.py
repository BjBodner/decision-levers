"""Export the EXACT requests of the Jev arms (same dev items, pools, retrieved neighbours, paraphrase 0) to JSON, so an
open-weight LLM can score them in a separate venv. Also attaches the cached Jev 1.13 probability vector for every
request that is already in the response cache (read-only SQLite; no API call, no write).

Run with the MAIN venv (it imports the project's own dataset builders and arm constructors):
    C:/Users/user/.jev-prompt-lab/venv/Scripts/python.exe experiments/llm_replication/export_requests.py --items 200
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jev_prompt_lab.cache import cache_key                      # noqa: E402
from jev_prompt_lab.config import data_dir                      # noqa: E402
from jev_prompt_lab.datasets import prod, prod_ext              # noqa: E402
from jev_prompt_lab.stages import components as C               # noqa: E402
from jev_prompt_lab.stages import newdata as ND                 # noqa: E402
from jev_prompt_lab.stages import r8_mechanism as M             # noqa: E402
from jev_prompt_lab.stages import r8_retrieval as R             # noqa: E402
from jev_prompt_lab.stages import round7 as R7                  # noqa: E402
from jev_prompt_lab.stages.prodtransfer import NS, gk_arm       # noqa: E402

JEV_ID = "jev-1.13.0"
OUT = HERE / "export"


def req_json(r) -> dict:
    crit = r.criteria
    return {"state": r.state, "instructions": r.instructions,
            "criteria": [[k, v] for k, v in crit.items()] if isinstance(crit, dict) else crit}


def rid(rj: dict) -> str:
    return hashlib.sha1(json.dumps(rj, ensure_ascii=False, sort_keys=False).encode("utf-8")).hexdigest()[:16]


class Exporter:
    def __init__(self, name: str, ns: NS, n: int, db):
        self.name, self.ns, self.n, self.db = name, ns, n, db
        self.requests: dict[str, dict] = {}
        self.jev: dict[str, dict] = {}
        self.arms: dict[str, list] = {}

    def side(self, arm):
        assert len(arm.reqs) == 1, "only single-request arms are exported"
        r = arm.reqs[0]
        rj = req_json(r)
        h = rid(rj)
        self.requests.setdefault(h, rj)
        probe = {k: k for k in r.criteria}
        orig_to_shown = arm.combine([probe])                    # identity, or {true class: displayed name} for renames
        if self.db is not None and h not in self.jev:
            row = self.db.execute("SELECT record FROM responses WHERE key=?", (cache_key(JEV_ID, r, arm.rep),)).fetchone()
            if row:
                self.jev[h] = json.loads(row[0])["probs"]
        return h, orig_to_shown

    def add(self, arm_name: str, make, src: str):
        rows = []
        for it in self.ns.items[: self.n]:
            ca, ta = make({}, it, 0)
            hc, mc = self.side(ca)
            ht, mt = self.side(ta)
            rows.append({"item": it.id, "gold": it.gold, "c": hc, "t": ht, "mc": mc, "mt": mt})
        self.arms[arm_name] = {"src": src, "rows": rows}

    def dump(self, extra: dict):
        OUT.mkdir(parents=True, exist_ok=True)
        cov = {a: sum(r["c"] in self.jev and r["t"] in self.jev for r in v["rows"]) for a, v in self.arms.items()}
        obj = {"dataset": self.name, "opts": list(self.ns.opts), "n": self.n, "paraphrase": 0, "arms": self.arms,
               "requests": self.requests, "jev": self.jev, "jev_cache_coverage": cov, **extra}
        (OUT / f"{self.name}.json").write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
        print(f"{self.name}: {len(self.requests)} unique requests, {len(self.jev)} with cached Jev probs; coverage {cov}", flush=True)


def pick(techs, tid):
    for t in techs:
        tt = t.tech if hasattr(t, "tech") else t
        if tt.id == tid:
            return tt.make
    raise KeyError(tid)


def main_ds(name: str, n: int, db, comps_all):
    d = prod.BUILDERS[name](n_test=400)                         # same 400-item build as the Jev runs; first n used
    ns = NS(d)
    ex = Exporter(name, ns, n, db)
    ex.add("knn20_P5", gk_arm(ns, 20, 5), "prodtransfer.gk_arm(m=20,P=5)")
    ex.add("knn20_P100", gk_arm(ns, 20, 100), "prodtransfer.gk_arm(m=20,P=100)")
    ex.add("rand20_P100", gk_arm(ns, 20, 100, random_ctl=True), "prodtransfer.gk_arm(random_ctl=True)")
    lm = R.examples_arm(ns, lambda it: R.label_matched_examples(ns, it, R.retrieved_examples(ns, it, 100), 100, "tfidf"))
    ex.add("labelmatched_P100", lm, "r8_retrieval.label_matched_examples (tfidf)")
    ex.add("lm_vs_knn", R.paired(lm, gk_arm(ns, 20, 100)), "r8_retrieval.paired(lm, gk20)")
    ex.add("top3_wrong", M.corrupted_arm(ns, M.pick_top(3), "uniform"), "r8_mechanism N102 top3 uniform (control = clean kNN)")
    ex.add("rand3_wrong", M.corrupted_arm(ns, M.pick_random(3), "uniform"), "r8_mechanism N102 rand3 uniform (control = clean kNN)")
    ex.add("top1_wrong", M.corrupted_arm(ns, M.pick_top(1), "uniform"), "r8_mechanism N102 top1 uniform (control = clean kNN)")
    pe = R.priors_entries(d, pools=(100,))
    for k in ("true_all", "shuffled", "true_all_vs_shuffled", "filler"):
        ex.add(f"prior_{k}", pick(pe, f"{name}_prior_{k}"), f"r8_retrieval.priors_entries {name}_prior_{k}")
    ct = C.techniques(ns, comps_all[name])
    ex.add("def_what", pick(ct, f"R8_{name}_A_add_what"), "components A_add_what")
    ex.add("role_expert", pick(ct, f"R8_{name}_B_add_role"), "components B_add_role")
    for key in ("abs_bare_vs_names_bare", "abs_gk_vs_abs_bare", "abs_gk_vs_names_gk"):
        ex.add(f"N101_{key}", pick(M.n101_techs(ns, 400, 2), f"R8M_{name}_N101_{key}"), f"r8_mechanism N101 {key}")
    ph = R7.phrasing_arms(ns)
    for k in ("persona", "polite"):
        ex.add(f"phr_{k}", pick(ph, f"R7E_{name}_{k}"), f"round7 phrasing {k}")
    ex.dump({"priors": prod.PRIORS.get(R.SALT_OF[name], {})})


def metatool(n: int, db):
    for key in ("metatool_c", "metatool"):
        nn = prod_ext.default_n(prod_ext.PARENT[key], None)
        d = prod_ext.EXT_BUILDERS[key](n_test=nn)
        ns = NS(d)
        ex = Exporter(key, ns, n, db)
        bat = ND.battery(ns, nn)
        for tid in ("defs", "gk20_P100"):
            ex.add(tid, pick(bat, f"ND_{key}_{tid}"), f"newdata battery ND_{key}_{tid}")
        ex.dump({})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", type=int, default=200)
    ap.add_argument("--datasets", default="b77_20,tweetfin,cfpb,metatool")
    a = ap.parse_args()
    p = data_dir() / "cache.sqlite"
    db = sqlite3.connect(p.as_uri() + "?mode=ro", uri=True, timeout=30) if p.exists() else None
    comps_all = json.load(open(ROOT / "registry" / "datasets" / "option_components.json", encoding="utf-8"))
    for nm in a.datasets.split(","):
        if nm == "metatool":
            metatool(a.items, db)
        else:
            main_ds(nm, a.items, db, comps_all)


if __name__ == "__main__":
    main()
