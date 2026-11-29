"""Gate 2: FRESH confirmatory items, i.e. Gate test items that have never been sent in any request (reports/preregistration_gate2.md).
No model call happens here; the response cache is opened read-only (SQLite mode=ro).

A Gate 2 item is a Gate item (datasets/gate.py: same source split, same pool / dev-item twin removal, same fixed seeded order)
that also passes two label-free rules:

  R1  never sent: its item id ('<key>-test-<row>') appears in no tag of the cache's observation log (table `obs`, one row
      per (stage, request, item) ever logged), except tags written by Gate 2 itself (tech id prefix 'G2_');
  R2  no sent twin: its normalised text is not equal to, and its TF-IDF cosine (word 1-2-grams, sublinear tf, the Gate twin
      rule `gate.pool_twins`, threshold 0.9) is below 0.9 to, the text of every SENT Gate item of the same dataset.
      (An identical text was already answered: its bare request is a cache hit. Near twins are removed for the same reason
      the Gate removed dev-item twins.)

R1 and R2 are applied to the SEALED Gate candidates (labels never read), so the fresh list is label-free and can be frozen
before the run (registry_post/gate2/gate2_items.json). After unsealing, the Gate's label-defined filter (CFPB: product among
the dev top 8) is applied exactly as in the Gate, and the near-duplicate groups (the bootstrap clusters) are recomputed on
the fresh items alone.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field, replace
from pathlib import Path

from . import gate as G
from .base import Item

SEED2 = "2026-11-09"
KEYS = ("tweetfin", "cfpb", "toxicchat")
OWN_TECH_PREFIX = "G2_"            # Gate 2's own technique ids; their tags are ignored by the never-sent rule


@dataclass
class Gate2Set:
    key: str
    gate: G.GateSet                 # the Gate set it was drawn from (sealed or unsealed)
    items: list                     # fresh Items, Gate order, clusters recomputed on the fresh items
    info: dict = field(default_factory=dict)

    @property
    def gs(self) -> G.GateSet:
        """A GateSet view (dev namespace + fresh items) for stages.gate.gate_ns / votes_for / class_prior."""
        return replace(self.gate, items=list(self.items), info=dict(self.gate.info, gate2=self.info))


# ------------------------------------------------------------------------------------------ the never-sent rule (R1)

def sent_test_ids(cache_path: Path | str, own_prefix: str = OWN_TECH_PREFIX) -> dict:
    """Every Gate test item id that appears in the cache's observation log, by dataset key and by technique id.
    Read-only (SQLite URI mode=ro). Tags written by Gate 2 itself (tech starting with `own_prefix`) are skipped, so the
    rule gives the same answer before and after the Gate 2 run."""
    p = Path(cache_path)
    if not p.exists():
        raise FileNotFoundError(f"response cache not found: {p}")
    db = sqlite3.connect(p.as_uri() + "?mode=ro", uri=True, timeout=60)
    by_key: dict[str, set] = {}
    by_tech: dict[str, set] = {}
    own: dict[str, set] = {}
    n_rows = 0
    try:
        for (tag,) in db.execute("SELECT tag FROM obs WHERE tag LIKE '%-test-%'"):
            try:
                d = json.loads(tag)
            except (TypeError, ValueError):
                continue
            iid = str(d.get("item_id") or d.get("item") or "")
            if "-test-" not in iid:
                continue
            n_rows += 1
            tech = str(d.get("tech", ""))
            key = iid.split("-test-")[0]
            if tech.startswith(own_prefix):
                own.setdefault(key, set()).add(iid)
                continue
            by_key.setdefault(key, set()).add(iid)
            by_tech.setdefault(tech, set()).add(iid)
        n_obs = db.execute("SELECT COUNT(*) FROM obs").fetchone()[0]
    finally:
        db.close()
    return {"by_key": by_key, "by_tech": by_tech, "own": own, "n_test_rows": n_rows, "n_obs_rows": n_obs}


def sent_digest(ids) -> str:
    return G.digest(sorted(ids))


# ------------------------------------------------------------------------------------------ selection (R1 + R2)

def select_fresh(sealed: G.GateSet, sent_ids: set) -> tuple[list[str], dict]:
    """Fresh item ids (Gate order) and removal statistics, from the SEALED Gate set (label-free)."""
    if not sealed.sealed:
        raise ValueError("select_fresh must run on the sealed Gate set (the fresh list is label-free by construction)")
    items = list(sealed.items)
    ids = {it.id for it in items}
    sent_items = [it for it in items if it.id in sent_ids]
    cand = [it for it in items if it.id not in sent_ids]
    tw = G.pool_twins([str(c.request.state) for c in cand], [str(s.request.state) for s in sent_items]) if cand else []
    fresh = [c for c, t in zip(cand, tw) if not t]
    info = {"gate_items_sealed": len(items), "sent": len(sent_items), "sent_ids_not_in_gate_items": len(set(sent_ids) - ids),
            "after_never_sent": len(cand), "removed_sent_twins": len(cand) - len(fresh), "fresh_sealed": len(fresh),
            "fresh_digest": G.digest(f"{it.id}\t{G.norm_key(it.request.state)}" for it in fresh),
            "sent_digest": sent_digest(s.id for s in sent_items)}
    return [it.id for it in fresh], info


def with_fresh_clusters(items: list) -> list:
    """Items with meta['cluster'] = near-duplicate group computed on these items alone (Gate rule, cos >= 0.9, transitive);
    the Gate's own group id is kept as meta['gate_cluster']."""
    groups = G.internal_groups([str(it.request.state) for it in items]) if items else []
    out = []
    for it, g in zip(items, groups):
        m = dict(it.meta)
        m["gate_cluster"] = m.get("cluster")
        m["cluster"] = "f" + g
        out.append(Item(it.id, it.request, it.gold, it.license, it.attribution, m))
    return out


def build(key: str, sent_ids: set | None = None, frozen_ids: list[str] | None = None, unseal: bool = False,
          manifest_ok: bool = False, sealed: G.GateSet | None = None) -> Gate2Set:
    """The Gate 2 set of one dataset. The fresh list comes from R1 + R2 on the sealed Gate set (`sent_ids` given), or from
    the frozen list (`frozen_ids`, used by --live / --analyze after it has been checked). Labels are unsealed only with
    manifest_ok (the caller verified both freeze manifests)."""
    if key not in KEYS:
        raise KeyError(f"unknown Gate 2 dataset {key!r}; choose from {', '.join(KEYS)}")
    sealed = sealed or G.build(key, unseal=False)
    if sent_ids is not None:
        fresh_ids, info = select_fresh(sealed, sent_ids)
    elif frozen_ids is not None:
        fresh_ids, info = list(frozen_ids), {"fresh_sealed": len(frozen_ids), "from": "frozen list"}
    else:
        raise ValueError("give sent_ids (selection) or frozen_ids (frozen list)")
    want = set(fresh_ids)
    if unseal:
        full = G.build(key, unseal=True, manifest_ok=manifest_ok)
        items = [it for it in full.items if it.id in want]
        info["label_filtered"] = len(fresh_ids) - len(items)
        base = full
    else:
        items = [it for it in sealed.items if it.id in want]
        base = sealed
    info["items"] = len(items)
    items = with_fresh_clusters(items)
    info["groups"] = len({it.meta["cluster"] for it in items})
    info["sealed"] = not unseal
    return Gate2Set(key, base, items, info)
