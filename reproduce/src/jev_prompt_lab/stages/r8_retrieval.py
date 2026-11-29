"""Round 8, retrieval side: N100 (dense retriever), N92b (de-duplicated splits), N89 (prior controls). Jev 1.13, dev split.

Three experiments, one module, one entry point per experiment (`--stage`). Every arm is a Technique of the S1 engine
(control Arm, treatment Arm, same dev items, 2 instruction paraphrases); the control of almost every arm is the bare
request already in the cache, so a run only pays for the treatments. `--dry` prices a stage and counts cache hits
without any network call; `--live` is the only mode that can spend.

N100  --stage dense   (b77_20, tweetfin, ledgar, cfpb, toxicchat; clinc on request; P = 5, 20, 100 per class)
    {ds}_gk20_tfidf_P{P}      bare -> TF-IDF global-kNN-20 (identical requests to prodtransfer's gk20: cache hits)
    {ds}_gk20_dense_P{P}      bare -> the same retrieval with bge-small-en-v1.5 neighbours
    {ds}_dense_vs_tfidf_P{P}  TF-IDF kNN -> dense kNN on the identical items (no new requests)
    {ds}_rg20_labelmatched_{tfidf,dense}_P100
                              bare -> RANDOM pool texts whose label multiset equals the one the retriever showed
                              (controls the "label shortlist" confound of the audit, C1)
    {ds}_lm_vs_gk20_{tfidf,dense}_P100
                              label-matched random -> retrieved: relevance of the text given the same labels
N92b  --stage nd      tweetfin_nd, ledgar_nd, cfpb_nd, tickq_nd, toxicchat_nd (cluster-grouped dev/pool splits):
    bare -> gk20 (TF-IDF, P = 5/20/100), bare -> rg20_P100, plus the A/A floor.
N89   --stage priors  tweetfin, cfpb, b77_20, toxicchat. Control = bare; treatment = the instruction plus ONE sentence:
    true_all (shares over all rows: what components.B_add_priors used), true_rest (shares over the non-dev rows only),
    uniform / shuffled (multi-class), wrongprev30 / wrongprev50 (binary), inverted, a length-matched information-free
    filler, and prior + gk20 retrieval (vs bare and vs gk20 alone), plus direct paired contrasts that cost nothing.

    python -m jev_prompt_lab.stages.r8_retrieval --stage dense  --dry
    python -m jev_prompt_lab.stages.r8_retrieval --stage dense  --live
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import random
import re
import sqlite3
import time
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from ..backends import make_backend
from ..budget import cost_usd, estimate_tokens
from ..cache import Cache, cache_key
from ..config import ROOT, data_dir, load_env, models
from ..datasets import prod
from ..screen import EQUIV_MARGIN, Technique, build_tasks, run_technique, seed_of, single, summarize
from .prodtransfer import NS, _crit, extras, lr_baseline

RESULTS = ROOT / "experiments" / "results"
POOLS = (5, 20, 100)
EMB_DIR = Path.home() / ".jev-prompt-lab" / "emb_cache"
EMB_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_DATASETS = {"dense": ("b77_20", "tweetfin", "ledgar", "cfpb", "toxicchat"),
                    "nd": ("tweetfin_nd", "ledgar_nd", "cfpb_nd", "tickq_nd", "toxicchat_nd"),
                    "priors": ("tweetfin", "cfpb", "b77_20", "toxicchat")}
ITEMS = {"toxicchat": 1200, "toxicchat_nd": 1200, "clinc": 300}      # dev items per dataset (as in the earlier runs); others 400
SALT_OF = {"b77_20": "b77reg", "tweetfin": "tweetfin", "ledgar": "ledgar", "tickq": "tickq", "cfpb": "cfpb",
           "toxicchat": "toxicchat"}
CLINC_INSTR = ["What does the user want?", "Which request type does the user's message match?"]


# ------------------------------------------------------------------------------------------ dense embedder (N100)

class DenseEmbedder:
    """Sentence embeddings with an on-disk cache keyed by the SHA-256 of the text (one SQLite file per model under
    `cache_dir`, default ~/.jev-prompt-lab/emb_cache). Vectors are L2-normalised, so a dot product is the cosine.
    `backend` (callable list[str] -> (n, dim) array) replaces fastembed; tests use it with a tiny fake model."""

    def __init__(self, model: str = EMB_MODEL, cache_dir: Path | str | None = None, backend=None, batch_size: int = 64):
        self.model, self.batch_size, self._backend, self._model = model, batch_size, backend, None
        self.dir = Path(cache_dir) if cache_dir is not None else EMB_DIR
        self.dir.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.dir / (re.sub(r"[^A-Za-z0-9._-]+", "_", model) + ".sqlite")), timeout=60)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS emb(h TEXT PRIMARY KEY, dim INTEGER, v BLOB)")
        self.db.commit()
        self.calls = 0                       # number of texts sent to the model (cache misses), for tests and logs
        self._mem: dict[str, np.ndarray] = {}

    @staticmethod
    def text_hash(t: str) -> str:
        return hashlib.sha256(t.encode("utf-8")).hexdigest()

    def _compute(self, texts: list[str]) -> np.ndarray:
        if self._backend is not None:
            return np.asarray(self._backend(texts), dtype=np.float32)
        if self._model is None:
            from fastembed import TextEmbedding
            self._model = TextEmbedding(self.model)
        return np.array(list(self._model.embed(texts, batch_size=self.batch_size)), dtype=np.float32)

    def embed(self, texts: list[str]) -> np.ndarray:
        texts = [str(t) for t in texts]
        hs = [self.text_hash(t) for t in texts]
        need = [h for h in dict.fromkeys(hs) if h not in self._mem]
        for i in range(0, len(need), 500):
            chunk = need[i:i + 500]
            for h, dim, blob in self.db.execute(f"SELECT h, dim, v FROM emb WHERE h IN ({','.join('?' * len(chunk))})", chunk):
                self._mem[h] = np.frombuffer(blob, dtype=np.float32, count=dim).copy()
        missing = [h for h in dict.fromkeys(hs) if h not in self._mem]
        if missing:
            first = {h: t for h, t in zip(hs, texts)}
            todo = [first[h] for h in missing]
            vecs = self._compute(todo)
            vecs = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)
            self.calls += len(todo)
            for h, v in zip(missing, vecs):
                self._mem[h] = v.astype(np.float32)
            for attempt in range(60):
                try:
                    self.db.executemany("INSERT OR IGNORE INTO emb(h, dim, v) VALUES (?,?,?)",
                                        [(h, int(self._mem[h].shape[0]), self._mem[h].tobytes()) for h in missing])
                    self.db.commit()
                    break
                except sqlite3.OperationalError as e:           # another process writes the same file
                    if "locked" not in str(e) and "busy" not in str(e):
                        raise
                    time.sleep(0.25 + 0.05 * attempt)
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        return np.stack([self._mem[h] for h in hs])


_DEFAULT: DenseEmbedder | None = None


def default_embedder() -> DenseEmbedder:
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = DenseEmbedder()
    return _DEFAULT


# ------------------------------------------------------------------------------------------ namespaces

def clinc_namespace(n_test: int = 300, seed: int = 0, pool_per_class: int = 80) -> dict:
    """CLINC150 'plus' in the prodtransfer namespace format, with the instructions, items and pool of the S1 CLINC arms
    (techniques.CLINC), so bare requests and TF-IDF kNN requests are cache hits."""
    from ..datasets import public
    opts, pool = public.clinc_pool(per_class=pool_per_class, seed=seed)
    return {"name": "clinc", "opts": opts, "instr": CLINC_INSTR, "pool": pool, "items": public.clinc150(n_test, seed, "dev"),
            "license": "CC BY 3.0", "note": "150 in-scope intents, pool 80/class, S1 pool and item set", "tf_pool_only": True}


def build_namespace_dict(name: str, items: int | None = None) -> dict:
    n = items or ITEMS.get(name, 400)
    if name in prod.BUILDERS_ND:
        return prod.BUILDERS_ND[name](n_test=n)
    if name == "toxicchat":
        return prod.toxicchat(n_test=n)
    if name == "clinc":
        return clinc_namespace(n_test=n)
    return prod.BUILDERS[name](n_test=n)


def make_ns(d: dict, retriever: str = "tfidf", embedder=None) -> NS:
    ns = NS(d, retriever=retriever, embedder=embedder)
    if d.get("tf_pool_only"):                      # S1 CLINC arms fitted TF-IDF on the pool only, without accent stripping
        from sklearn.feature_extraction.text import TfidfVectorizer
        ns.tf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit([t for o in ns.opts for t in d["pool"][o]])
        ns.cache.clear()
    return ns


@dataclass
class Entry:
    ns: NS
    tech: Technique
    exp: str
    family: str
    retriever: str = ""
    pool: int = 0
    extra: dict = field(default_factory=dict)


# ------------------------------------------------------------------------------------------ example selection

def per_label_cap(ns: NS) -> int:
    return 10 if len(ns.opts) == 2 else 3             # same rule as prodtransfer.gk_arm


def _group(ns: NS, labels, texts, idx) -> dict[str, list[str]]:
    ex: dict[str, list[str]] = {}
    cap = per_label_cap(ns)
    for i in idx:
        if len(ex.setdefault(labels[i], [])) < cap:
            ex[labels[i]].append(texts[i])
    return ex


def retrieved_examples(ns: NS, item, P: int, m: int = 20) -> dict[str, list[str]]:
    """The examples prodtransfer.gk_arm shows (top-m by similarity, at most per_label_cap per label), as {label: [texts]}."""
    labels, texts, mat = ns.pool(P)
    sims = ns.query_sims(mat, item.request.state)
    return _group(ns, labels, texts, np.argsort(-sims)[:m])


def label_matched_examples(ns: NS, item, shown: dict[str, list[str]], P: int, tag: str) -> dict[str, list[str]]:
    """Random pool texts with EXACTLY the label multiset of `shown`: for each label that received k examples, k random pool
    texts of that label, excluding the texts that were shown. Falls back to the shown ones only if a class is too small."""
    labels, texts, _ = ns.pool(P)
    by: dict[str, list[int]] = defaultdict(list)
    for i, l in enumerate(labels):
        by[l].append(i)
    rng = random.Random(seed_of(f"rglm/{tag}/{item.id}"))
    out: dict[str, list[str]] = {}
    for lab, got in shown.items():
        k, taken = len(got), set(got)
        cand = [i for i in by[lab] if texts[i] not in taken]
        pick = rng.sample(cand, min(k, len(cand)))
        if len(pick) < k:
            pick += rng.sample([i for i in by[lab] if i not in pick], k - len(pick))
        out[lab] = [texts[i] for i in pick]
    return out


def examples_arm(ns: NS, ex_fn):
    """bare -> bare + examples chosen by ex_fn(item), shown under their labels exactly as gk_arm does."""
    memo: dict[str, dict] = {}

    def make(ctx, item, para):
        b = ns.base(item, para)
        if item.id not in memo:
            memo[item.id] = ex_fn(item)
        return single(b), single(replace(b, criteria=_crit(b, memo[item.id])))
    return make


def paired(make_a, make_b):
    """control = treatment of make_a, treatment = treatment of make_b (a contrast between two arms already priced)."""
    def make(ctx, item, para):
        return make_a(ctx, item, para)[1], make_b(ctx, item, para)[1]
    return make


def aa_tech(ns: NS) -> Technique:
    return Technique(f"AA_{ns.name}", ns.name, lambda ctx, it, p: (single(ns.base(it, p)), single(ns.base(it, p), rep=1)),
                     f"{ns.name}: A/A floor")


# ------------------------------------------------------------------------------------------ N100 entries

def dense_entries(d: dict, pools=POOLS, embedder=None, m: int = 20) -> list[Entry]:
    """Arms of N100 for one dataset. `d` is shared by both namespaces, so every control is the same bare request."""
    emb = embedder or default_embedder()
    emb.embed([t for o in d["opts"] for t in d["pool"][o]] + [i.request.state for i in d["items"]])   # one batch, then cache hits
    nt, nd = make_ns(d, "tfidf"), make_ns(d, "dense", emb)
    n = nt.name
    out: list[Entry] = []

    def add(tid, ns, make, family, retr, P, hyp):
        out.append(Entry(ns, Technique(f"{n}_{tid}", n, make, hyp), "dense", family, retr, P))

    gk = {}
    for P in pools:
        for retr, ns in (("tfidf", nt), ("dense", nd)):
            gk[retr, P] = examples_arm(ns, lambda it, ns=ns, P=P: retrieved_examples(ns, it, P, m))
            add(f"gk20_{retr}_P{P}", ns, gk[retr, P], "gk20", retr, P, f"{n}: global kNN {m} from {P}/class, {retr} neighbours, vs bare")
        add(f"dense_vs_tfidf_P{P}", nd, paired(gk["tfidf", P], gk["dense", P]), "retriever_contrast", "dense", P,
            f"{n}: dense kNN vs TF-IDF kNN on identical items (P={P})")
    P = max(pools)
    for retr, ns in (("tfidf", nt), ("dense", nd)):
        lm = examples_arm(ns, lambda it, ns=ns, retr=retr: label_matched_examples(
            ns, it, retrieved_examples(ns, it, P, m), P, retr))
        add(f"rg20_labelmatched_{retr}_P{P}", ns, lm, "labelmatched", retr, P,
            f"{n}: random pool texts with the {retr} neighbours' label multiset, vs bare")
        add(f"lm_vs_gk20_{retr}_P{P}", ns, paired(lm, gk[retr, P]), "relevance_given_labels", retr, P,
            f"{n}: retrieved texts vs label-matched random texts ({retr}); same labels shown")
    out.append(Entry(nt, aa_tech(nt), "dense", "AA"))
    return out


def neighbour_overlap(nt: NS, nd: NS, P: int = 100, m: int = 20, limit: int = 100) -> dict:
    """Mean fraction of the TF-IDF neighbours (top-m, before the per-label cap) that the dense retriever also returns, and
    how often the top-1 neighbour agrees; on the first `limit` dev items."""
    labels, texts, mt = nt.pool(P)
    _, _, md = nd.pool(P)
    ov, top1 = [], []
    for it in nt.items[:limit]:
        a = np.argsort(-nt.query_sims(mt, it.request.state))[:m]
        b = np.argsort(-nd.query_sims(md, it.request.state))[:m]
        ov.append(len(set(a) & set(b)) / m)
        top1.append(float(a[0] == b[0]))
    return {"overlap_at_m": float(np.mean(ov)), "top1_agree": float(np.mean(top1))}


# ------------------------------------------------------------------------------------------ N92b entries

def nd_entries(d: dict, pools=POOLS) -> list[Entry]:
    ns = make_ns(d, "tfidf")
    n = ns.name
    out = []
    for P in pools:
        out.append(Entry(ns, Technique(f"{n}_gk20_P{P}", n, examples_arm(ns, lambda it, P=P: retrieved_examples(ns, it, P)),
                                       f"{n}: TF-IDF global kNN 20 from {P}/class vs bare, de-duplicated split"),
                         "nd", "gk20", "tfidf", P))
    rg = examples_arm(ns, lambda it: _group(ns, *_rand(ns, it)))
    out.append(Entry(ns, Technique(f"{n}_rg20_P100", n, rg, f"{n}: 20 random pool examples vs bare, de-duplicated split"),
                     "nd", "rg20", "random", 100))
    out.append(Entry(ns, aa_tech(ns), "nd", "AA"))
    return out


def _rand(ns: NS, item, m: int = 20):
    """Same draw as prodtransfer.gk_arm(random_ctl=True): m random P=100 pool rows, seeded by the item id."""
    labels, texts, _ = ns.pool(100)
    idx = random.Random(seed_of("rg" + item.id)).sample(range(len(texts)), min(m, len(texts)))
    return labels, texts, idx


# ------------------------------------------------------------------------------------------ N89 priors

NEUTRAL = ("please read the whole text carefully and take your time before you give an answer to the question because every "
           "case is handled in the order in which it arrived by a reviewer who follows the usual process without any hurry "
           "and checks the work twice on a normal day at the office while keeping a calm and steady pace through the list").split()


def prior_sentence(shares: dict[str, float]) -> str:
    """The sentence components.instr_text('priors') appends (byte-identical): options by decreasing share, 0-decimal %."""
    top = sorted(shares.items(), key=lambda kv: -kv[1])
    return "Approximate share of past cases by option: " + ", ".join(f"{o} {100 * v:.0f}%" for o, v in top) + "."


def with_sentence(instr: str, sentence: str) -> str:
    return instr + " " + sentence


def uniform_priors(shares: dict[str, float]) -> dict[str, float]:
    return {o: 1.0 / len(shares) for o in shares}


def inverted_priors(shares: dict[str, float]) -> dict[str, float]:
    """Rank reversal: the most frequent option gets the smallest share, the least frequent gets the largest."""
    order = sorted(shares, key=lambda o: -shares[o])
    vals = sorted(shares.values(), reverse=True)
    return {o: vals[len(vals) - 1 - i] for i, o in enumerate(order)}


def shuffled_priors(shares: dict[str, float], seed: str, tries: int = 200) -> dict[str, float]:
    """The true values assigned to other options: a derangement of the option list, taking the one (of `tries` random
    ones) that moves the shares furthest (largest L1 distance), so the statement is as wrong as a permutation can be."""
    opts = list(shares)
    k = len(opts)
    if k < 2:
        return dict(shares)
    rng = random.Random(seed)
    best, best_d = None, -1.0
    for _ in range(tries):
        perm = list(range(k))
        rng.shuffle(perm)
        if any(perm[i] == i for i in range(k)):
            continue
        dist = sum(abs(shares[opts[i]] - shares[opts[perm[i]]]) for i in range(k))
        if dist > best_d:
            best, best_d = perm, dist
    if best is None:                                   # k == 2 or unlucky: cyclic shift is a derangement
        best = [(i + 1) % k for i in range(k)]
    return {opts[i]: shares[opts[best[i]]] for i in range(k)}


def wrong_prevalence(shares: dict[str, float], prevalence: float) -> dict[str, float]:
    """Binary task: the rarer option is stated to have the given prevalence (true toxic share ~9%)."""
    pos = min(shares, key=shares.get)
    return {o: (prevalence if o == pos else 1.0 - prevalence) for o in shares}


def filler_sentence(target_len: int, seed: str = "filler") -> str:
    """Information-free sentence of (about) `target_len` characters: neutral words, no digits, no option vocabulary.
    Always the same text, truncated or cycled to the length (`seed` is kept for call-site symmetry)."""
    words, cur, i = [], 0, 0
    while True:
        w = NEUTRAL[i % len(NEUTRAL)]
        add = len(w) + (1 if words else 0)
        if cur + add > target_len - 1:
            break
        words.append(w); cur += add; i += 1
    s = " ".join(words)
    return (s[:1].upper() + s[1:] + ".") if s else "."


def displayed(shares: dict[str, float]) -> dict[str, int]:
    return {o: int(f"{100 * v:.0f}") for o, v in shares.items()}


def prior_variants(d: dict, shares: dict, rest: dict) -> dict[str, dict[str, float]]:
    binary = len(shares) == 2
    v = {"true_all": shares, "true_rest": rest}
    if binary:
        v["wrongprev30"] = wrong_prevalence(shares, 0.30)
        v["wrongprev50"] = wrong_prevalence(shares, 0.50)          # = uniform for two options
    else:
        v["uniform"] = uniform_priors(shares)
        v["shuffled"] = shuffled_priors(shares, f"shuffle/{d['name']}")
    v["inverted"] = inverted_priors(shares)
    return v


def priors_entries(d: dict, pools=POOLS) -> list[Entry]:
    ns = make_ns(d, "tfidf")
    n = ns.name
    salt = d.get("salt") or SALT_OF[n]
    shares, rest = prod.PRIORS[salt], prod.REST_PRIORS[salt]
    variants = prior_variants(d, shares, rest)
    true_sent = prior_sentence(shares)
    sents = {k: prior_sentence(v) for k, v in variants.items()}
    sents["filler"] = filler_sentence(len(true_sent), f"filler/{n}")
    out: list[Entry] = []

    def vs_bare(sentence):
        def make(ctx, item, para):
            b = ns.base(item, para)
            return single(b), single(replace(b, instructions=with_sentence(b.instructions, sentence)))
        return make

    def tech(tid, make, hyp, family):
        out.append(Entry(ns, Technique(f"{n}_prior_{tid}", n, make, hyp), "priors", family, "", 0,
                         {"sentence": sents.get(tid.split("_vs_")[0], "")}))

    for k, s in sents.items():
        tech(k, vs_bare(s), f"{n}: instruction + prior sentence '{k}' vs bare", k)
    wrong = "wrongprev50" if "wrongprev50" in sents else "shuffled"
    # information beyond the other treatments: direct paired contrasts, no new requests
    tech("true_all_vs_filler", paired(vs_bare(sents["filler"]), vs_bare(sents["true_all"])),
         f"{n}: true priors vs token-matched filler", "contrast")
    tech(f"true_all_vs_{wrong}", paired(vs_bare(sents[wrong]), vs_bare(sents["true_all"])),
         f"{n}: true priors vs wrong priors ({wrong})", "contrast")
    # prior + retrieval
    P = max(pools)
    ex_fn = lambda it: retrieved_examples(ns, it, P)
    gk = examples_arm(ns, ex_fn)

    def combo(sentence):
        def make(ctx, item, para):
            b = ns.base(item, para)
            ex = gk(ctx, item, para)[1].reqs[0].criteria
            return single(b), single(replace(b, instructions=with_sentence(b.instructions, sentence), criteria=ex))
        return make

    tech("true_all_gk20_vs_bare", combo(sents["true_all"]), f"{n}: true priors + gk20 retrieval vs bare", "combo")
    tech("true_all_gk20_vs_gk20", paired(gk, combo(sents["true_all"])), f"{n}: true priors added on top of gk20 retrieval",
         "combo")
    tech(f"{wrong}_gk20_vs_gk20", paired(gk, combo(sents[wrong])), f"{n}: WRONG priors ({wrong}) added on top of gk20 retrieval",
         "combo")
    out.append(Entry(ns, aa_tech(ns), "priors", "AA"))
    return out


# ------------------------------------------------------------------------------------------ stage assembly

def build_entries(stage: str, names: list[str], items: int | None, pools, embedder=None, log=print) -> tuple[list[Entry], list[dict]]:
    entries: list[Entry] = []
    dicts = []
    for nm in names:
        d = build_namespace_dict(nm, items)
        dicts.append(d)
        log(f"loaded {d['name']}: {len(d['opts'])} options, {len(d['items'])} items ({d['note']})")
        if stage == "dense":
            entries += dense_entries(d, pools, embedder)
        elif stage == "nd":
            entries += nd_entries(d, pools)
        elif stage == "priors":
            entries += priors_entries(d, pools)
        else:
            raise ValueError(stage)
    n = items
    for e in entries:
        e.tech.n = n or ITEMS.get(e.ns.name, 400)
    return entries, dicts


# ------------------------------------------------------------------------------------------ dry run

def dry_report(entries: list[Entry], cache: Cache, alias: str = "jev-1.13", verbose: bool = True, log=print) -> dict:
    """Price a stage with the mock backend's estimator and the real cache, read-only: for every arm the number of requests,
    how many are already cached, how many are new, and the estimated cost of the new ones. Identical requests shared
    between arms (every bare control) are counted once, against the first arm that needs them."""
    spec = models()[alias]
    hit_memo: dict[str, bool] = {}
    seen: set[str] = set()
    per_ds: dict[str, dict] = defaultdict(lambda: {"arms": 0, "requests": 0, "cached": 0, "new": 0, "usd": 0.0})
    arms = []
    for e in entries:
        tasks, _ = build_tasks(e.tech, {}, e.ns.items)
        uniq = {}
        for t in tasks:
            uniq.setdefault(cache_key(spec.model_id, t.request, t.rep), t)
        c = nw = shared = 0
        usd = 0.0
        for k, t in uniq.items():
            if k not in hit_memo:
                hit_memo[k] = cache.get(k) is not None
            if hit_memo[k]:
                c += 1
            elif k in seen:
                shared += 1
            else:
                nw += 1
                usd += cost_usd(spec, estimate_tokens(t.request, spec.model_id))
            seen.add(k)
        row = {"tech": e.tech.id, "dataset": e.ns.name, "requests": len(tasks), "unique": len(uniq), "cached": c, "new": nw,
               "shared_new": shared, "usd": usd}
        arms.append(row)
        s = per_ds[e.ns.name]
        s["arms"] += 1; s["requests"] += len(tasks); s["cached"] += c; s["new"] += nw; s["usd"] += usd
    tot = {"arms": len(arms), "requests": sum(a["requests"] for a in arms), "cached": sum(a["cached"] for a in arms),
           "new": sum(a["new"] for a in arms), "usd": sum(a["usd"] for a in arms)}
    if verbose:
        log(f"{'arm':<46}{'requests':>9}{'cached':>8}{'new':>7}{'est $':>9}")
        for a in arms:
            log(f"{a['tech']:<46}{a['requests']:>9}{a['cached']:>8}{a['new']:>7}{a['usd']:>9.4f}"
                + (f"  (+{a['shared_new']} shared with an earlier arm)" if a["shared_new"] else ""))
        log("per dataset:")
        for k, s in per_ds.items():
            log(f"  {k:<14} arms {s['arms']:>3}  requests {s['requests']:>6}  cache hits {s['cached']:>6}  new {s['new']:>6}  est ${s['usd']:.3f}")
        log(f"TOTAL: {tot['arms']} arms, {tot['requests']} requests, {tot['cached']} unique cache hits, "
            f"{tot['new']} NEW unique requests, estimated cost ${tot['usd']:.3f}")
    return {"arms": arms, "per_dataset": dict(per_ds), "total": tot}


# ------------------------------------------------------------------------------------------ results

FIELDS = ["tech", "exp", "family", "dataset", "retriever", "n_options", "pool_per_class", "n", "acc_c", "acc_t", "d_acc",
          "macro_f1_c", "macro_f1_t", "prec_c", "prec_t", "rec_c", "rec_t", "f1pos_c", "f1pos_t", "ap_c", "ap_t",
          "brier_c", "brier_t", "sel_acc80_c", "sel_acc80_t", "conf_mean_c", "conf_mean_t", "d_logp", "ci90_lo", "ci90_hi",
          "d_p_gold", "d_brier", "flip", "aa_flip", "para_signs", "tok_c", "tok_t", "tok_ratio", "label_cov", "n_shown",
          "promote", "harm", "promote_floor", "harm_floor", "equivalent", "dedup_rows_merged", "dedup_dev_kept",
          "dedup_dev_candidates", "cost_usd", "sentence", "hypothesis"]


def shown_stats(rows: list[dict]) -> dict:
    """Label coverage and number of example texts in the treatment requests (arms without examples give 0)."""
    cov, nsh = [], []
    for r in rows:
        crit = r["t"].reqs[0].criteria
        ex = [v for v in crit.values() if isinstance(v, str) and v.startswith("Examples: ")]
        cov.append(len(ex)); nsh.append(sum(v.count('"; "') + 1 for v in ex))
    return {"label_cov": float(np.mean(cov)) if cov else 0.0, "n_shown": float(np.mean(nsh)) if nsh else 0.0}


def summarise(entries: list[Entry], results: list, dicts_by_name: dict[str, dict] | None = None, log=print) -> list[dict]:
    """results[i] = (rows, cost, report) or an Exception for entries[i]."""
    aa: dict[str, float] = {}
    for e, r in zip(entries, results):
        if e.family == "AA" and not isinstance(r, Exception):
            aa[e.ns.name] = summarize(e.tech, r[0], None)["flip"]
    out = []
    for e, r in zip(entries, results):
        if isinstance(r, Exception):
            log(f"{e.tech.id:<46} ERROR {type(r).__name__}: {str(r)[:160]}")
            continue
        if e.family == "AA":
            continue
        rows, cost, _ = r
        s = summarize(e.tech, rows, aa.get(e.ns.name))
        s.update(extras(rows))
        s.update(shown_stats(rows))
        s.update({"exp": e.exp, "family": e.family, "retriever": e.retriever, "pool_per_class": e.pool,
                  "n_options": len(e.ns.opts), "cost_usd": round(cost, 4), "hypothesis": e.tech.hypothesis,
                  "tok_ratio": s["tok_t"] / max(s["tok_c"], 1), "sentence": e.extra.get("sentence", ""),
                  "equivalent": bool(-EQUIV_MARGIN < s["ci90_lo"] and s["ci90_hi"] < EQUIV_MARGIN)})
        dd = (dicts_by_name or {}).get(e.ns.name, {}).get("dedup")
        if dd:
            s.update({"dedup_rows_merged": dd["rows_merged"], "dedup_dev_kept": dd["dev_kept"],
                      "dedup_dev_candidates": dd["dev_candidates"]})
        out.append(s)
        flag = ("PROMOTE+floor" if s["promote_floor"] else "HARM+floor" if s["harm_floor"] else
                "equivalent" if s["equivalent"] else "-")
        log(f"{e.tech.id:<46} acc {s['acc_c']:.3f}->{s['acc_t']:.3f} mF1 {s['macro_f1_c']:.3f}->{s['macro_f1_t']:.3f} "
            f"dlogp {s['d_logp']:+.3f} [{s['ci90_lo']:+.3f},{s['ci90_hi']:+.3f}] tok {s['tok_c']:.0f}->{s['tok_t']:.0f} {flag}")
    return out


def write_csv(path: Path, rows: list[dict], fields=FIELDS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for s in rows:
            s = dict(s)
            s["para_signs"] = json.dumps(s.get("para_signs"))
            w.writerow(s)


def baseline_rows(entries: list[Entry], embedder=None) -> list[dict]:
    """Offline supervised comparators on the SAME pools: logistic regression on TF-IDF and on dense embeddings."""
    seen, rows = set(), []
    for e in entries:
        if e.ns.name in seen:
            continue
        seen.add(e.ns.name)
        for r in lr_baseline(e.ns):
            rows.append(r)
        dn = NS(e.ns.d, retriever="dense", embedder=embedder or default_embedder())
        for r in lr_baseline(dn):
            r["model"] = "dense_logreg"; rows.append(r)
    return rows


# ------------------------------------------------------------------------------------------ main

def out_path(stage: str, names: list[str], arg: str | None) -> Path:
    if arg:
        return Path(arg)
    tag = "" if tuple(names) == DEFAULT_DATASETS[stage] else "_" + "-".join(names)
    return RESULTS / f"r8_retrieval_{stage}{tag}.csv"


async def run_stage(stage: str, args) -> list[dict]:
    names = [x.strip() for x in (args.datasets or ",".join(DEFAULT_DATASETS[stage])).split(",") if x.strip()]
    pools = tuple(int(x) for x in args.pools.split(","))
    if args.live:
        load_env()                                    # API keys are only read for a live run; --dry never touches them
    cache = Cache(data_dir() / "cache.sqlite")
    entries, dicts = build_entries(stage, names, args.items, pools)
    if args.arms:
        rx = re.compile(args.arms)
        entries = [e for e in entries if rx.search(e.tech.id)]
    print(f"[{stage}] {len(entries)} arms over {len(names)} datasets")
    if stage == "dense":
        for d in dicts:
            nt, nd = make_ns(d, "tfidf"), make_ns(d, "dense", default_embedder())
            ov = neighbour_overlap(nt, nd, P=max(pools))
            print(f"  {d['name']:<10} TF-IDF vs dense neighbours: top-20 overlap {ov['overlap_at_m']:.2f}, top-1 agree {ov['top1_agree']:.2f}")
    if stage == "priors":
        for e in entries:
            if e.extra.get("sentence"):
                print(f"  {e.tech.id}: {e.extra['sentence'][:230]}")
    rep = dry_report(entries, cache, verbose=True)
    if not args.live:
        return []
    if rep["total"]["usd"] > args.max_usd:
        raise SystemExit(f"estimated ${rep['total']['usd']:.3f} exceeds --max-usd {args.max_usd}; raise it explicitly to proceed")
    results = await asyncio.gather(*(run_technique(e.tech, {}, e.ns.items, cache, alias="jev-1.13", cap=args.cap)
                                     for e in entries), return_exceptions=True)
    by_name = {d["name"]: d for d in dicts}
    out = summarise(entries, results, by_name)
    cache.flush()
    path = out_path(stage, names, args.out)
    write_csv(path, out)
    if not args.no_baselines:
        base = baseline_rows(entries)
        if base:
            write_csv(path.with_name(path.stem + "_baselines.csv"), base, list(base[0]))
            for r in base:
                print(f"  LR {r['model']:<13} {r['dataset']:<12} P={r['pool_per_class']:<4} acc {r['acc']:.3f} macroF1 {r['macro_f1']:.3f}")
    print(f"wrote {path}; spent so far ${cache.total_spend():.3f}")
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", choices=["dense", "nd", "priors", "all"], default="all")
    ap.add_argument("--datasets", default="", help="comma list; default per stage; 'clinc' (dense) is opt-in")
    ap.add_argument("--pools", default=",".join(map(str, POOLS)))
    ap.add_argument("--items", type=int, default=None, help="dev items per dataset (default 400; toxicchat 1200; clinc 300)")
    ap.add_argument("--arms", default="", help="regex: run only matching arm ids")
    ap.add_argument("--out", default=None)
    ap.add_argument("--cap", type=float, default=1.0, help="per-arm spend cap in USD")
    ap.add_argument("--max-usd", type=float, default=3.0, help="--live aborts if the stage estimate exceeds this")
    ap.add_argument("--no-baselines", action="store_true")
    ap.add_argument("--dry", action="store_true", help="price only: mock backend, cache read-only (default)")
    ap.add_argument("--live", action="store_true", help="SPENDS MONEY: send the new requests to Jev")
    a = ap.parse_args(argv)
    if a.live and a.dry:
        ap.error("--dry and --live are exclusive")
    if a.live and a.stage == "all":
        ap.error("--live needs one --stage (dense, nd or priors)")
    for st in (["dense", "nd", "priors"] if a.stage == "all" else [a.stage]):
        if a.stage == "all" and a.datasets:
            ap.error("--datasets needs one --stage")
        asyncio.run(run_stage(st, a))


if __name__ == "__main__":
    main()
