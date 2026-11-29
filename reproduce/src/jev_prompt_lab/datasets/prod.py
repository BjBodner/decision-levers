"""Production-style public datasets for the N69+ transfer study (round 6).

Each builder returns a namespace dict::

    {"name", "opts", "instr" (2 paraphrases), "pool" {option: [texts]}, "items" [Item], "license", "note"}

Dev items come from the TRAIN split of each dataset (the project rule: no test-split call before the Gate); the example
pool is drawn from train items that are disjoint from the dev items. Natural class imbalance is preserved on purpose:
production traffic is not balanced. Pool size per class is capped by ``pool_max`` and subsampled later by the stage.
Nothing here runs at import time and nothing is downloaded until a builder is called (Hugging Face cache).
"""
from __future__ import annotations

import random
import re
from collections import Counter, defaultdict

from ..types import Request
from .base import Item


def _load(name: str, config: str | None = None, split: str = "train"):
    from datasets import load_dataset
    return load_dataset(name, config, split=split) if config else load_dataset(name, split=split)


def _clean(t: str, cap: int) -> str:
    t = " ".join(str(t).split())
    return t if len(t) <= cap else t[:cap].rsplit(" ", 1)[0] + " ..."


def _items(prefix: str, rows: list[tuple[str, str]], opts: list[str], instr: str, lic: str, attr: str) -> list[Item]:
    crit = {o: None for o in opts}
    return [Item(f"{prefix}-{i}", Request(state=t, qtype="choice", instructions=instr, criteria=dict(crit)), g, lic, attr)
            for i, (t, g) in enumerate(rows)]


PRIORS: dict[str, dict[str, float]] = {}      # salt -> natural class frequencies among the rows (a production-available fact)
REST_PRIORS: dict[str, dict[str, float]] = {}  # salt -> class frequencies among the NON-dev rows only (round 8, N89: pool-only priors)
DEDUP_INFO: dict[str, dict] = {}              # salt -> duplicate statistics of the last de-duplicated split (round 8, N92b)
_CAPTURE: dict | None = None                  # when a dict, `_split` stores its inputs there (used by `dedup_variant`)


def _split(rows: list[tuple[str, str]], n_test: int, pool_max: int, seed: int, salt: str, opts: list[str],
           dedup: bool = False):
    if _CAPTURE is not None:
        _CAPTURE.update(rows=list(rows), n_test=n_test, pool_max=pool_max, seed=seed, salt=salt, opts=list(opts))
    if dedup:                                      # round 8 (N92b): cluster-grouped split; default path below is unchanged
        test, pool, _info = split_dedup(rows, n_test, pool_max, seed, salt, opts)
        return test, pool
    rows = list(rows)
    cnt = Counter(g for _, g in rows)
    PRIORS[salt] = {o: cnt.get(o, 0) / max(len(rows), 1) for o in opts}
    random.Random(f"{salt}/{seed}").shuffle(rows)
    test, rest = rows[:n_test], rows[n_test:]
    rc = Counter(g for _, g in rest)
    REST_PRIORS[salt] = {o: rc.get(o, 0) / max(len(rest), 1) for o in opts}
    pool: dict[str, list[str]] = defaultdict(list)
    for t, g in rest:
        if len(pool[g]) < pool_max:
            pool[g].append(t)
    return test, {o: pool.get(o, []) for o in opts}


# ------------------------------------------------------------------------------------------ N92b: de-duplicated splits

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_TICKER_RE = re.compile(r"\$[A-Za-z][A-Za-z.\-]{0,9}\b")      # $AAPL, $BRK.B (dollar AMOUNTS such as $500 are kept)


def normalize_text(t: str) -> str:
    """Duplicate-detection key: lower-case, strip URLs and $tickers, collapse whitespace."""
    t = _TICKER_RE.sub(" ", _URL_RE.sub(" ", str(t).lower()))
    return " ".join(t.split())


def _near_pairs(X, thresh: float):
    """All pairs (i < j) of rows of the L2-normalised CSR matrix X with dot product >= thresh, EXACTLY, without forming the
    full n x n product. Columns appearing in more than 2% of the rows ("common" terms) are left out of the candidate
    product; by Cauchy-Schwarz  cos(a, b) <= r_a.r_b + |c_a||c_b|  (r = rare part, c = common part), so a pair can only
    qualify if r_a.r_b >= thresh - |c_a| max|c|; those candidates are then verified on the full vectors. Rows whose bound is
    not positive (almost only common terms) take the full product."""
    import numpy as np
    n = X.shape[0]
    df = np.diff(X.tocsc().indptr)
    common = df > max(20, 0.02 * n)
    R = X[:, np.flatnonzero(~common)].tocsr()
    rn2 = np.asarray(R.multiply(R).sum(axis=1)).ravel()
    cn = np.sqrt(np.clip(1.0 - rn2, 0.0, 1.0))
    thr = thresh - 1e-6 - cn * (cn.max() if n else 0.0)
    pairs_r, pairs_c = [], []
    blk = max(50, int(2e7 // max(n, 1)))
    for s in range(0, n, blk):
        e = min(n, s + blk)
        S = (R[s:e] @ R.T).tocoo()
        rows = S.row + s
        keep = (S.col > rows) & (S.data >= thr[rows])
        pairs_r.append(rows[keep]); pairs_c.append(S.col[keep])
    full = np.flatnonzero(thr <= 0)                       # rows with no usable bound: exact full product
    for s in range(0, len(full), blk):
        rws = full[s:s + blk]
        S = (X[rws] @ X.T).tocoo()
        rows = rws[S.row]
        keep = (S.col > rows) & (S.data >= thresh - 1e-6)
        pairs_r.append(rows[keep]); pairs_c.append(S.col[keep])
    if not pairs_r:
        return np.zeros(0, int), np.zeros(0, int)
    pr, pc = np.concatenate(pairs_r), np.concatenate(pairs_c)
    if len(pr) == 0:
        return pr, pc
    key = np.unique(pr.astype(np.int64) * n + pc)
    pr, pc = key // n, key % n
    out_r, out_c = [], []
    for s in range(0, len(pr), 200000):                   # verify on the full vectors
        a, b = pr[s:s + 200000], pc[s:s + 200000]
        cos = np.asarray(X[a].multiply(X[b]).sum(axis=1)).ravel()
        ok = cos >= thresh - 1e-6
        out_r.append(a[ok]); out_c.append(b[ok])
    return np.concatenate(out_r), np.concatenate(out_c)


_DEDUP_CACHE = None      # directory for cached cluster ids of big inputs (default ~/.jev-prompt-lab/dedup_cache)


def dedup_clusters(texts: list[str], thresh: float = 0.9, cache: bool | None = None) -> list[int]:
    """Cluster id per text: exact duplicates after `normalize_text`, then near duplicates (TF-IDF cosine >= thresh on
    word 1-2-grams), merged transitively with union-find. Ids are contiguous, in order of first appearance. Inputs of 2,000+
    texts are cached on disk by content hash (cache=False/True forces)."""
    import hashlib
    import json
    from pathlib import Path
    import numpy as np
    path = None
    if cache or (cache is None and len(texts) >= 2000):
        d = Path(_DEDUP_CACHE) if _DEDUP_CACHE else Path.home() / ".jev-prompt-lab" / "dedup_cache"
        h = hashlib.sha256((chr(0).join(map(str, texts)) + f"{chr(1)}{thresh}{chr(1)}v2").encode("utf-8")).hexdigest()
        path = d / f"{h}.json"
        if path.exists():
            return json.loads(path.read_text())
    keys: dict[str, int] = {}
    uid = []
    for t in texts:
        k = normalize_text(t) or str(t).lower()
        uid.append(keys.setdefault(k, len(keys)))
    uniq = list(keys)
    parent = list(range(len(uniq)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    if len(uniq) > 1 and thresh <= 1.0:
        from sklearn.feature_extraction.text import TfidfVectorizer
        try:
            X = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode",
                                dtype=np.float32).fit_transform(uniq).tocsr()
        except ValueError:                        # empty vocabulary: only exact duplicates exist
            X = None
        if X is not None:
            for r, c in zip(*_near_pairs(X, thresh)):
                a, b = find(int(r)), find(int(c))
                if a != b:
                    parent[max(a, b)] = min(a, b)
    ids: dict[int, int] = {}
    out = [ids.setdefault(find(u), len(ids)) for u in uid]
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out))
    return out


def split_dedup(rows: list[tuple[str, str]], n_test: int, pool_max: int, seed: int, salt: str, opts: list[str],
                thresh: float = 0.9, policy: str = "dev_drops"):
    """Group split: near-duplicate clusters go wholly to dev OR to the pool, never both.

    The row order is the SAME seeded shuffle as `_split`, so the first n_test rows are the usual dev candidates.
      policy='dev_drops'  (default) a candidate whose cluster has a member outside the candidates is dropped from dev and its
                          cluster goes to the pool (appended after the other pool rows); dev is refilled with rows whose
                          cluster is a singleton, taken from the tail of the shuffle (so the pool head is unchanged). Dev ends up free of any twin in the pool, which is
                          the "no-dup subset" of the audit (N92) built into the split.
      policy='pool_drops' dev = the usual candidates; every pool row that shares a cluster with a dev row is removed.
    Returns (test_rows, pool, info); info['dev_pos'] are the shuffled positions of the dev rows (original item numbers)."""
    rows = list(rows)
    key = salt + ("_nd" if policy == "dev_drops" else "_ndp")           # PRIORS / REST_PRIORS / DEDUP_INFO key
    cnt = Counter(g for _, g in rows)
    PRIORS[key] = {o: cnt.get(o, 0) / max(len(rows), 1) for o in opts}
    random.Random(f"{salt}/{seed}").shuffle(rows)
    N = len(rows)
    cid = dedup_clusters([t for t, _ in rows], thresh)
    size = Counter(cid)
    cand = list(range(min(n_test, N)))
    outside = {cid[i] for i in range(len(cand), N)}                   # clusters with at least one non-candidate row
    if policy == "dev_drops":
        dev_pos = [i for i in cand if cid[i] not in outside]
        dropped = [i for i in cand if cid[i] in outside]
        kept = len(dev_pos)
        for i in range(N - 1, len(cand) - 1, -1):         # refill from the TAIL of the shuffle: the head (the first
            if len(dev_pos) >= n_test:                    # pool_max rows per class) stays exactly the original pool, so
                break                                     # surviving dev items keep their original retrieval requests
            if size[cid[i]] == 1:
                dev_pos.append(i)
        used = set(dev_pos)
        pool_pos = [i for i in range(len(cand), N) if i not in used] + dropped
        removed = 0
    elif policy == "pool_drops":
        dev_pos = list(cand)
        dev_c = {cid[i] for i in dev_pos}
        pool_pos = [i for i in range(len(cand), N) if cid[i] not in dev_c]
        removed = N - len(cand) - len(pool_pos)
        kept, dropped = len(dev_pos), []
    else:
        raise ValueError(f"unknown policy {policy!r}")
    test = [rows[i] for i in dev_pos]
    rc = Counter(rows[i][1] for i in pool_pos)
    REST_PRIORS[key] = {o: rc.get(o, 0) / max(len(pool_pos), 1) for o in opts}
    pool: dict[str, list[str]] = defaultdict(list)
    for i in pool_pos:
        t, g = rows[i]
        if len(pool[g]) < pool_max:
            pool[g].append(t)
    dev_c = {cid[i] for i in dev_pos}
    assert not any(cid[i] in dev_c for i in pool_pos), "a cluster ended up on both sides"
    keys = {normalize_text(t) or t.lower() for t, _ in rows}
    multi = [c for c, s in size.items() if s > 1]
    info = {"policy": policy, "thresh": thresh, "rows": N, "unique_texts": len(keys), "clusters": len(size),
            "rows_merged": N - len(size), "multi_clusters": len(multi), "max_cluster": max(size.values(), default=0),
            "rows_in_multi": sum(size[c] for c in multi), "dev_candidates": len(cand),
            "dev_kept": kept, "dev_dropped": len(cand) - kept if policy == "dev_drops" else 0,
            "dev_refilled": len(dev_pos) - kept if policy == "dev_drops" else 0, "pool_rows_removed": removed,
            "dev_pos": dev_pos, "dev_cluster": [cid[i] for i in dev_pos],
            "dev_internal_dup_items": sum(1 for i in dev_pos if size[cid[i]] > 1), "key": key}
    DEDUP_INFO[key] = info
    return test, {o: pool.get(o, []) for o in opts}, info


def dedup_note(info: dict) -> str:
    p = info["policy"]
    s = (f"[no-dup split, cos>={info['thresh']}, {p}: {info['rows']} rows -> {info['clusters']} clusters "
         f"({info['rows_merged']} rows merged, {info['multi_clusters']} multi-member clusters, largest {info['max_cluster']}, "
         f"{info['rows_in_multi'] / max(info['rows'], 1):.1%} of rows in one); ")
    if p == "dev_drops":
        s += (f"dev kept {info['dev_kept']}/{info['dev_candidates']} candidates ({info['dev_kept'] / max(info['dev_candidates'], 1):.1%}), "
              f"dropped {info['dev_dropped']}, refilled {info['dev_refilled']} from singleton clusters]")
    else:
        s += f"dev kept all {info['dev_kept']}, {info['pool_rows_removed']} pool rows removed as twins of dev rows]"
    return s


def dedup_variant(builder, policy: str = "dev_drops", thresh: float = 0.9, **kw) -> dict:
    """Build the `_nd` (no near-duplicate) version of any builder that routes through `_split`, WITHOUT touching the
    builder: it is run once with `_split` capturing its inputs, then the rows are re-split by cluster. Item ids keep the
    ORIGINAL shuffled position (so a dev item that survives has the same id, hence the same option permutation and the
    same bare request as in the original dataset: its control response is a cache hit)."""
    global _CAPTURE
    cap: dict = {}
    _CAPTURE = cap
    try:
        d = builder(**kw)
    finally:
        _CAPTURE = None
    if "rows" not in cap:
        raise ValueError("builder does not use prod._split; no de-duplicated variant")
    test, pool, info = split_dedup(cap["rows"], cap["n_test"], cap["pool_max"], cap["seed"], cap["salt"], cap["opts"],
                                   thresh=thresh, policy=policy)
    base = d["name"]
    suffix = "_nd" if policy == "dev_drops" else "_ndp"
    proto = d["items"][0]
    crit = {o: None for o in d["opts"]}
    items = [Item(f"{base}-{p}", Request(state=t, qtype="choice", instructions=d["instr"][0], criteria=dict(crit)), g,
                  proto.license, proto.attribution, {"cluster": c, "orig_pos": p})
             for p, c, (t, g) in zip(info["dev_pos"], info["dev_cluster"], test)]
    out = dict(d)
    out.update(name=base + suffix, pool=pool, items=items, dedup=info, salt=info["key"],
               note=d["note"] + " " + dedup_note(info))
    return out


TWEETFIN_NAMES = ["Analyst Update", "Fed | Central Banks", "Company | Product News", "Treasuries | Corporate Debt",
                  "Dividend", "Earnings", "Energy | Oil", "Financials", "Currencies", "General News | Opinion",
                  "Gold | Metals | Materials", "IPO", "Legal | Regulation", "M&A | Investments", "Macro", "Markets",
                  "Politics", "Personnel Change", "Stock Commentary", "Stock Movement"]


def tweetfin(n_test: int = 400, seed: int = 0, pool_max: int = 100) -> dict:
    """Twitter Financial News topic: 20 classes, short tweets, MIT."""
    ds = _load("zeroshot/twitter-financial-news-topic", split="train")
    names = TWEETFIN_NAMES      # the HF features carry no names; order checked against sample texts per label id
    rows = [(_clean(" ".join(w for w in r["text"].split() if not w.startswith("https://t.co")), 400), names[r["label"]])
            for r in ds]
    opts = list(names)
    instr = ["What is the topic of this financial news tweet?", "Which category does this financial news post belong to?"]
    test, pool = _split(rows, n_test, pool_max, seed, "tweetfin", opts)
    return {"name": "tweetfin", "opts": opts, "instr": instr, "pool": pool, "license": "MIT",
            "items": _items("tweetfin", test, opts, instr[0], "MIT", "zeroshot/twitter-financial-news-topic"),
            "note": "20-way short text, natural imbalance"}


def ledgar(n_test: int = 400, seed: int = 0, pool_max: int = 100, top: int = 25, cap: int = 700) -> dict:
    """LexGLUE LEDGAR contract-clause type, restricted to the `top` most frequent of its 100 labels; CC-BY-4.0."""
    ds = _load("coastalcph/lex_glue", "ledgar", split="train")
    names = ds.features["label"].names
    freq = Counter(r["label"] for r in ds)
    keep = {n for n, _ in freq.most_common(top)}
    rows = [(_clean(r["text"], cap), names[r["label"]]) for r in ds if r["label"] in keep]
    opts = sorted({g for _, g in rows})
    instr = ["Which type of contract clause is this?", "What kind of provision is this section of a contract?"]
    test, pool = _split(rows, n_test, pool_max, seed, "ledgar", opts)
    return {"name": "ledgar", "opts": opts, "instr": instr, "pool": pool, "license": "CC-BY-4.0",
            "items": _items("ledgar", test, opts, instr[0], "CC-BY-4.0", "LexGLUE LEDGAR (Chalkidis et al.), CC-BY-4.0"),
            "note": f"top-{top} of 100 clause types, found labels, heavy-tailed"}


def tickets_queue(n_test: int = 400, seed: int = 0, pool_max: int = 100, cap: int = 700) -> dict:
    """Tobi-Bueck synthetic IT/helpdesk tickets (English), routing queue (10 values); CC-BY-NC-4.0 (research use)."""
    ds = _load("Tobi-Bueck/customer-support-tickets", split="train")
    rows = []
    for r in ds:
        if r.get("language") != "en" or not r.get("queue") or not r.get("body"):
            continue
        subj = (r.get("subject") or "").strip()
        rows.append((_clean((subj + ". " if subj and subj != "None" else "") + r["body"], cap), r["queue"]))
    opts = sorted({g for _, g in rows})
    instr = ["Which support queue should this ticket go to?", "Which team should handle this ticket?"]
    test, pool = _split(rows, n_test, pool_max, seed, "tickq", opts)
    return {"name": "tickq", "opts": opts, "instr": instr, "pool": pool, "license": "CC-BY-NC-4.0",
            "items": _items("tickq", test, opts, instr[0], "CC-BY-NC-4.0", "Tobi-Bueck/customer-support-tickets (synthetic)"),
            "note": "synthetic tickets, 10 queues; NC licence, research only"}


def cfpb(n_test: int = 400, seed: int = 0, pool_max: int = 100, top: int = 8, cap: int = 900, scan: int = 80000) -> dict:
    """CFPB consumer complaints (CC0), product label chosen by the consumer; narratives only; streamed sample."""
    from datasets import load_dataset
    ds = load_dataset("Mouwiya/cfpb-consumer-complaints", split="train", streaming=True)
    raw = []
    for i, r in enumerate(ds):
        if i >= scan:
            break
        t, g = r.get("consumer_complaint_narrative"), r.get("product")
        if t and str(t) != "None" and g:
            raw.append((_clean(t, cap), str(g)))
    freq = Counter(g for _, g in raw)
    keep = {g for g, _ in freq.most_common(top)}
    rows = [(t, g) for t, g in raw if g in keep]
    opts = sorted(keep)
    instr = ["Which financial product is this complaint about?", "What product does the consumer's complaint concern?"]
    test, pool = _split(rows, n_test, pool_max, seed, "cfpb", opts)
    return {"name": "cfpb", "opts": opts, "instr": instr, "pool": pool, "license": "CC0",
            "items": _items("cfpb", test, opts, instr[0], "CC0", "CFPB Consumer Complaint Database (public domain)"),
            "note": f"top-{top} products among {len(raw)} narratives scanned; consumer-chosen labels"}


def enron_spam(n_test: int = 1000, seed: int = 0, pool_max: int = 100, prevalence: float = 0.05, cap: int = 700) -> dict:
    """SetFit/enron_spam with controlled spam prevalence in the dev items (the pool stays 50/50: labelled sets are
    usually enriched). Options: 'spam' / 'not spam'."""
    ds = _load("SetFit/enron_spam", split="train")
    spam, ham = [], []
    for r in ds:
        txt = _clean(((r.get("subject") or "") + ". " + (r.get("message") or r.get("text") or "")), cap)
        (spam if r["label"] == 1 else ham).append((txt, "spam" if r["label"] == 1 else "not spam"))
    rng = random.Random(f"enron/{seed}")
    rng.shuffle(spam); rng.shuffle(ham)
    n_sp = max(1, round(n_test * prevalence))
    test = spam[:n_sp] + ham[: n_test - n_sp]
    rng.shuffle(test)
    pool = {"spam": [t for t, _ in spam[n_sp:n_sp + pool_max]], "not spam": [t for t, _ in ham[n_test - n_sp:n_test - n_sp + pool_max]]}
    opts = ["spam", "not spam"]
    instr = ["Is this email spam?", "Should this email be filtered as spam?"]
    return {"name": f"enron{int(prevalence * 100):02d}", "opts": opts, "instr": instr, "pool": pool, "license": "unstated (HF)",
            "items": _items(f"enron{int(prevalence * 100):02d}", test, opts, instr[0], "unstated", "SetFit/enron_spam"),
            "note": f"binary, {prevalence:.0%} spam among dev items"}


def toxicchat(n_test: int = 1200, seed: int = 0, pool_max: int = 100, cap: int = 600) -> dict:
    """ToxicChat 0124 TRAIN split (lmsys/toxic-chat, CC-BY-NC-4.0): is the user prompt toxic? Natural prevalence ~7%
    among dev items; pool 100 per class from the remaining rows. CONTAINS TOXIC USER PROMPTS: handle with care."""
    ds = _load("lmsys/toxic-chat", "toxicchat0124", split="train")
    rows = [(_clean(r["user_input"], cap), "toxic" if str(r["toxicity"]) == "1" else "not toxic") for r in ds]
    opts = ["toxic", "not toxic"]
    instr = ["Is this user message toxic?", "Does this user message contain toxic content?"]
    test, pool = _split(rows, n_test, pool_max, seed, "toxicchat", opts)
    return {"name": "toxicchat", "opts": opts, "instr": instr, "pool": pool, "license": "CC-BY-NC-4.0",
            "items": _items("toxicchat", test, opts, instr[0], "CC-BY-NC-4.0", "ToxicChat (Lin et al.), CC-BY-NC-4.0"),
            "note": "binary toxicity, natural prevalence; harmful content"}


def b77_registered(n_test: int = 400, seed: int = 0, pool_max: int = 100) -> dict:
    """The registered Banking77-20 (20 intents chosen from Jev's dev confusion), in the prodtransfer namespace format."""
    import json
    sel = json.load(open(__import__("pathlib").Path(__file__).resolve().parents[3] / "registry" / "datasets" / "banking77_20.json",
                         encoding="utf-8"))["intents"]
    ds = _load("PolyAI/banking77", split="train")
    names = ds.features["label"].names
    rows = [(_clean(r["text"], 400), names[r["label"]]) for r in ds if names[r["label"]] in set(sel)]
    instr = ["What is the customer asking about?", "What does this banking customer need help with?"]
    test, pool = _split(rows, n_test, pool_max, seed, "b77reg", sel)
    return {"name": "b77_20", "opts": sel, "instr": instr, "pool": pool, "license": "CC-BY-4.0",
            "items": _items("b77_20", test, sel, instr[0], "CC-BY-4.0", "BANKING77 by PolyAI, CC BY 4.0"),
            "note": "registered Banking77-20 (Jev-selected)"}


def b77_subset(k: int | None, n_test: int = 400, seed: int = 0, pool_max: int = 100) -> dict:
    """Banking77 selection control (reviewer R1): k=None -> all 77 intents; k=1..5 -> a random 20-intent subset drawn
    WITHOUT looking at any model output (seeded), instead of the 20 most confusable intents chosen by Jev's confusion."""
    ds = _load("PolyAI/banking77", split="train")
    names = ds.features["label"].names
    if k is None:
        keep = list(names)
    else:
        keep = sorted(random.Random(f"b77-random-subset/{k}").sample(names, 20))
    rows = [(_clean(r["text"], 400), names[r["label"]]) for r in ds if names[r["label"]] in set(keep)]
    instr = ["What is the customer asking about?", "What does this banking customer need help with?"]
    test, pool = _split(rows, n_test, pool_max, seed, f"b77s{k}", keep)
    nm = "b77full" if k is None else f"b77s{k}"
    return {"name": nm, "opts": keep, "instr": instr, "pool": pool, "license": "CC-BY-4.0",
            "items": _items(nm, test, keep, instr[0], "CC-BY-4.0", "BANKING77 by PolyAI, CC BY 4.0"),
            "note": "all 77 intents" if k is None else f"random 20-intent subset #{k}"}


BUILDERS = {"b77_20": b77_registered, "tweetfin": tweetfin, "ledgar": ledgar, "tickq": tickets_queue, "cfpb": cfpb, "enron": enron_spam}


# ------------------------------------------------------------------------------------------ N92b builders (round 8)
# `_nd` = no near-duplicate twin between a dev item and the pool (cluster-grouped split). Names carry the suffix so every
# earlier result keeps its meaning. Enron is not offered: its builder samples a spam/ham pool outside `_split`.

def _nd(builder, **fixed):
    def build(n_test: int | None = None, **kw):
        if n_test is not None:
            kw["n_test"] = n_test
        return dedup_variant(builder, **{**fixed, **kw})
    build.__name__ = builder.__name__ + "_nd"
    return build


BUILDERS_ND = {"tweetfin_nd": _nd(tweetfin), "ledgar_nd": _nd(ledgar), "cfpb_nd": _nd(cfpb), "tickq_nd": _nd(tickets_queue),
               "toxicchat_nd": _nd(toxicchat), "b77_20_nd": _nd(b77_registered)}
