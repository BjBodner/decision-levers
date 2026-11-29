"""Round-1 technique implementations. Each `make(ctx, item, para)` returns (control Arm, treatment Arm).

Control is always the dataset's bare baseline request (paraphrase `para` of the instructions, one seeded random
option order per item), so identical controls are shared across techniques through the cache.
"""
from __future__ import annotations

import json
import random
from dataclasses import replace

from .datasets import b77_text as BT
from .datasets import public, synthetic
from .screen import Arm, Technique, avg_arm, normalize, rename_arm, seed_of, single
from .transforms import add_definitions, embed_examples, permute_options, shuffle_example_labels
from .types import Request

B77_INSTR = ["What is the customer asking about?", "Which topic best describes this customer's message?",
             "What does this customer need help with?", "Pick the category that matches this message.",
             "Classify the intent of the message."]
TICKET_INSTR = ["Which team should handle this ticket?", "Which department should this ticket be routed to?"]
SEV_INSTR = ["How severe is the problem the customer reports?", "Rate the severity of the reported problem."]
BOOLQ_PARA = ["{q}", "Based on the passage: {q}"]


# ------------------------------------------------------------------------------------------- contexts

def build_ctx(seed: int = 0) -> dict:
    import json as _j
    sel = _j.load(open(__import__("pathlib").Path(__file__).resolve().parents[2] / "registry" / "datasets" /
                       "banking77_20.json", encoding="utf-8"))
    intents = sel["intents"]
    ctx = {"intents": intents, "seed": seed}
    ctx["b77_20"] = public.banking77(300, seed, "dev", intents)
    ctx["b77_77"] = public.banking77(300, seed, "dev", None)
    ctx["examples"] = public.example_pool(per_class=9, seed=seed, intents=intents)
    ctx["severity"] = synthetic.severity(300, seed)
    ctx["tickets"] = synthetic.tickets(300, seed)
    ctx["boolq"] = public.boolq(300, seed)
    ctx.update(_round2_ctx(ctx, intents, seed))
    try:
        ctx["clinc_ns"] = _build_clinc(ctx)
        ctx["clinc"] = ctx["clinc_ns"]["items"]
    except Exception as e:   # CLINC unavailable must not break the Banking77/BoolQ runs
        ctx["clinc"], ctx["clinc_ns"] = [], None
        print("WARN: CLINC150 unavailable:", type(e).__name__, str(e)[:100])
    return ctx


def _round2_ctx(ctx: dict, intents: list[str], seed: int) -> dict:
    """Larger train-only pool (outside the dev zone) + TF-IDF index for kNN example selection, and the
    confusion-partner map (S0b cache, 20-intent restriction) for near-miss examples."""
    from collections import Counter
    from sklearn.feature_extraction.text import TfidfVectorizer
    from .cache import Cache
    from .config import data_dir
    pool = public.example_pool(per_class=200, seed=seed, intents=intents)
    tf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit([t for c in intents for t in pool[c]])
    partner: dict[str, str] = {}
    try:
        cache = Cache(data_dir() / "cache.sqlite")
        pairs = Counter()
        for _a, _m, _r, _s, tag, rec in cache.rows("S0b"):
            g, pr = tag["gold"], rec.argmax()
            if g in intents and pr in intents and g != pr:
                pairs[(g, pr)] += 1
        for (g, pr), n in pairs.most_common():
            partner.setdefault(g, pr)
    except Exception:                      # no S0b cache (e.g. fresh checkout): near-miss techniques will skip
        pass
    return {"pool_big": pool, "tfidf": tf, "pool_vec": {c: tf.transform(pool[c]) for c in intents},
            "partner": partner, "_knn_cache": {}}


def _ordered(req: Request, item) -> Request:
    return permute_options(req, seed_of(item.id)) if req.qtype == "choice" else req


def base_req(item, para: int, instr: list[str] | None = None) -> Request:
    r = item.request
    if instr:
        r = replace(r, instructions=instr[para % len(instr)])
    return _ordered(r, item)


# ------------------------------------------------------------------------------------------- Banking77-20

def _b77(ctx, item, para):
    return base_req(item, para, B77_INSTR)


def p1(ctx, item, para):
    b = _b77(ctx, item, para)
    return single(b), single(add_definitions(b, {k: BT.T[k]["definition"] for k in b.criteria}))


def p2(ctx, item, para):
    b = _b77(ctx, item, para)
    d = {k: f'{BT.T[k]["definition"]} {BT.T[k]["not_for"]}' for k in b.criteria}
    return single(add_definitions(b, {k: d[k] for k in b.criteria})), single(b)  # placeholder, replaced below


def p2_vs_p1(ctx, item, para):
    b = _b77(ctx, item, para)
    p1r = add_definitions(b, {k: BT.T[k]["definition"] for k in b.criteria})
    p2r = add_definitions(b, {k: f'{BT.T[k]["definition"]} {BT.T[k]["not_for"]}' for k in b.criteria})
    return single(p1r), single(p2r)


def z3(ctx, item, para):
    b = _b77(ctx, item, para)
    return single(b), single(add_definitions(b, {k: BT.T[k]["generated"] for k in b.criteria}))


def z4(ctx, item, para):
    """Random-descriptor control: same number of words as the generated description, drawn from unrelated words."""
    b = _b77(ctx, item, para)
    rng = random.Random(seed_of("z4" + item.id))
    desc = {}
    for k in b.criteria:
        n = len(BT.T[k]["generated"].split())
        desc[k] = " ".join(rng.choice(BT.RANDOM_WORDS) for _ in range(n))
    return single(b), single(add_definitions(b, desc))


def z3_vs_z4(ctx, item, para):
    c, t = z4(ctx, item, para)
    _, gen = z3(ctx, item, para)
    return t, gen            # control = random descriptors, treatment = generated descriptions


def z10_vs_p1(ctx, item, para):
    _, gen = z3(ctx, item, para)
    p1c, _ = p1(ctx, item, para)
    b = _b77(ctx, item, para)
    return single(add_definitions(b, {k: BT.T[k]["definition"] for k in b.criteria})), gen


def z6(ctx, item, para):
    b = _b77(ctx, item, para)
    m = {BT.T[k]["natural"]: k for k in b.criteria}
    new = replace(b, criteria={BT.T[k]["natural"]: None for k in b.criteria})
    return single(b), rename_arm(new, m)


def z1(ctx, item, para):
    b = _b77(ctx, item, para)
    m = {f'a customer message about {BT.T[k]["natural"]}': k for k in b.criteria}
    new = replace(b, criteria={f'a customer message about {BT.T[k]["natural"]}': None for k in b.criteria})
    return single(b), rename_arm(new, m)


def z9_ids_defs(ctx, item, para):
    """Descriptors only: neutral option IDs + definitions (names carry no meaning)."""
    b = _b77(ctx, item, para)
    ids = {k: f"topic_{i + 1:02d}" for i, k in enumerate(sorted(b.criteria))}
    inv = {v: k for k, v in ids.items()}
    new = replace(b, criteria={ids[k]: BT.T[k]["definition"] for k in b.criteria})
    return single(b), rename_arm(new, inv)


def _kshot(ctx, b, k, where="descriptions"):
    return embed_examples(b, ctx["examples"], k, where)


def p5(k):
    def make(ctx, item, para):
        b = _b77(ctx, item, para)
        return single(b), single(_kshot(ctx, b, k))
    return make


def p6(where):
    def make(ctx, item, para):
        b = _b77(ctx, item, para)
        return single(_kshot(ctx, b, 3, "descriptions")), single(_kshot(ctx, b, 3, where))
    return make


def p7(ctx, item, para):
    b = _b77(ctx, item, para)
    sh = shuffle_example_labels({n: ctx["examples"][n][:3] for n in b.criteria}, seed=1)
    return single(_kshot(ctx, b, 3)), single(embed_examples(b, sh, 3, "descriptions"))


def z7_null(ctx, item, para):
    b = _b77(ctx, item, para)
    nulls = [replace(b, state=s) for s in ("N/A", "none", "-")]

    def comb(ps):
        prior = {k: sum(p[k] for p in ps[1:]) / 3 + 0.01 for k in ps[0]}
        return normalize({k: ps[0][k] / prior[k] for k in ps[0]})
    return single(b), Arm([b] + nulls, comb)


def n17_orders(ctx, item, para):
    b = _b77(ctx, item, para)
    reqs = [permute_options(item.request if not item.request.instructions else replace(item.request,
            instructions=b.instructions), seed_of(f"{item.id}/{j}")) for j in range(4)]
    return single(b), avg_arm(reqs)


def z2_phrasings(ctx, item, para):
    b = _b77(ctx, item, para)
    reqs = [replace(b, instructions=i) for i in B77_INSTR]
    return single(b), avg_arm(reqs)


def p2_obj(ctx, item, para):
    """Structured description objects (Jev accepts them, verified live): covers + not_for vs plain string defs."""
    b = _b77(ctx, item, para)
    p1r = add_definitions(b, {k: BT.T[k]["definition"] for k in b.criteria})
    obj = replace(b, criteria={k: {"covers": BT.T[k]["definition"], "not_for": BT.T[k]["not_for"]} for k in b.criteria})
    return single(p1r), single(obj)


def p5_obj(k):
    """k examples as an `examples` ARRAY inside an object description, vs the same examples spliced into a string."""
    def make(ctx, item, para):
        b = _b77(ctx, item, para)
        base = embed_examples(b, ctx["examples"], k, "descriptions")
        obj = replace(b, criteria={n: {"covers": BT.T[n]["definition"], "examples": ctx["examples"][n][:k]}
                                   for n in b.criteria})
        str_ = embed_examples(b, ctx["examples"], k, "descriptions", {n: BT.T[n]["definition"] for n in b.criteria})
        return single(str_), single(obj)
    return make


def p1_plus_k3(ctx, item, para):
    """Stack: definitions + 3 examples (strings) vs definitions alone."""
    b = _b77(ctx, item, para)
    d = {n: BT.T[n]["definition"] for n in b.criteria}
    return single(add_definitions(b, d)), single(embed_examples(b, ctx["examples"], 3, "descriptions", d))


# ------------------------------------------------------------------------------------------- severity (Score)

SEV_QUAL = ["A cosmetic flaw; nothing is broken.",
            "A small problem: few users affected and a workaround exists.",
            "A real functional problem: many users affected, or no workaround.",
            "A major outage: most users affected and no workaround."]
SEV_ANCHOR = ["Cosmetic only (typos, alignment): nothing is broken.",
              "Functional problem affecting under 5% of users AND a manual workaround exists.",
              "Functional problem not covered by levels 1 and 3 (5% or more of users affected, or no workaround).",
              "Functional problem affecting over 50% of users AND no workaround."]


def _sev(ctx, item, para):
    return replace(item.request, instructions=SEV_INSTR[para % 2])


def p8_qual(ctx, item, para):
    b = _sev(ctx, item, para)
    return single(b), single(replace(b, criteria=list(SEV_QUAL)))


def n10_anchor(ctx, item, para):
    b = _sev(ctx, item, para)
    return single(b), single(replace(b, criteria=list(SEV_ANCHOR)))


def n9_expected(ctx, item, para):
    b = _sev(ctx, item, para)

    def comb(ps):
        e = sum(int(k) * v for k, v in ps[0].items()) / (sum(ps[0].values()) or 1)
        lvl = str(min(3, max(0, round(e))))
        return {k: 1.0 if k == lvl else 0.0 for k in ps[0]}
    return single(b), Arm([b], comb)


def n12_checklist(ctx, item, para):
    b = _sev(ctx, item, para)
    st = item.request.state
    qs = ["Does the customer report ONLY a cosmetic problem (typo, alignment, wording) with no functional impact?",
          "Does the customer say MORE than 50% of their users are affected?",
          "Does the customer say FEWER than 5% of their users are affected?",
          "Does the customer say a manual workaround exists?"]
    reqs = [Request(state=st, qtype="noul", instructions=q) for q in qs]

    def comb(ps):
        cos, o50, u5, wk = (p["true"] for p in ps)
        p0 = cos
        p3 = (1 - cos) * o50 * (1 - wk)
        p1 = (1 - cos) * u5 * wk * (1 - o50)
        p2 = max(0.0, 1 - p0 - p3 - p1)
        return normalize({"0": p0, "1": p1, "2": p2, "3": p3})
    return single(b), Arm(reqs, comb)


# ------------------------------------------------------------------------------------------- BoolQ (Noul)

def _bq(ctx, item, para):
    q = item.request.instructions
    return replace(item.request, instructions=BOOLQ_PARA[para % 2].format(q=q))


def _bq_prefix(prefix="", suffix=""):
    def make(ctx, item, para):
        b = _bq(ctx, item, para)
        return single(b), single(replace(b, instructions=f"{prefix}{b.instructions}{suffix}"))
    return make


def p9(ctx, item, para):
    b = _bq(ctx, item, para)
    return single(b), single(replace(b, criteria={"true": "The passage supports answering yes to the question.",
                                                  "false": "The passage supports answering no, or does not support yes."}))


def p11(ctx, item, para):
    b = _bq(ctx, item, para)
    q = item.request.instructions.rstrip("?")
    return single(b), single(replace(b, instructions=f"The passage supports a yes answer to this: {q}."))


def n13_ama(ctx, item, para):
    b = _bq(ctx, item, para)
    q = item.request.instructions
    flip = replace(b, instructions=f"Does the passage show that the answer to this question is NO? {q}")
    stmt = replace(b, instructions=f"Is it true that the passage supports a yes answer to: {q}")
    inv = {"true": "false", "false": "true"}
    return single(b), avg_arm([b, stmt, flip], maps=[None, None, inv])


# ------------------------------------------------------------------------------------------- tickets

def _tk(ctx, item, para):
    return replace(item.request, instructions=TICKET_INSTR[para % 2])


def p12(ctx, item, para):
    b = _tk(ctx, item, para)
    return single(b), single(replace(b, instructions=f"Based on the customer_message field, {b.instructions[0].lower()}{b.instructions[1:]}"))


def _fmt_text(s):
    return "\n".join(f"{k}: {v}" for k, v in s.items())


def _fmt_md(s):
    return "\n".join(f"**{k}**: {v}" for k, v in s.items())


def p13(fmt):
    def make(ctx, item, para):
        b = _tk(ctx, item, para)
        return single(b), single(replace(b, state=fmt(item.request.state)))
    return make


def e28_text_key(ctx, item, para):
    b = _tk(ctx, item, para)
    s = {("text" if k == "customer_message" else k): v for k, v in item.request.state.items()}
    return single(b), single(replace(b, state=s))


# ------------------------------------------------------------------------------------------- registry

T = Technique
TECHNIQUES: list[Technique] = [
    T("AA_b77_20", "b77_20", lambda c, i, p: (single(_b77(c, i, p)), single(_b77(c, i, p), rep=1)), "A/A floor"),
    T("AA_severity", "severity", lambda c, i, p: (single(_sev(c, i, p)), single(_sev(c, i, p), rep=1)), "A/A floor"),
    T("AA_boolq", "boolq", lambda c, i, p: (single(_bq(c, i, p)), single(_bq(c, i, p), rep=1)), "A/A floor"),
    T("AA_tickets", "tickets", lambda c, i, p: (single(_tk(c, i, p)), single(_tk(c, i, p), rep=1)), "A/A floor"),
    T("P1", "b77_20", p1, "definitions help"),
    T("P2", "b77_20", p2_vs_p1, "not_for contrast helps beyond P1 (control = P1)"),
    T("Z3", "b77_20", z3, "generated descriptions help"),
    T("Z4", "b77_20", z4, "random descriptors ~ bare names"),
    T("Z3vsZ4", "b77_20", z3_vs_z4, "generated beats random of equal length (control = Z4)"),
    T("Z10vsP1", "b77_20", z10_vs_p1, "generated vs authored definitions (control = P1)"),
    T("Z6", "b77_20", z6, "natural-language names help"),
    T("Z1", "b77_20", z1, "template-wrapped names"),
    T("Z9_ids_defs", "b77_20", z9_ids_defs, "descriptors only (neutral IDs) vs names"),
    T("P5_k1", "b77_20", p5(1), "k=1 examples"),
    T("P5_k3", "b77_20", p5(3), "k=3 examples"),
    T("P5_k9", "b77_20", p5(9), "k=9 examples"),
    T("P6_instr", "b77_20", p6("instructions"), "3 examples in instructions vs descriptions"),
    T("P6_state", "b77_20", p6("state"), "3 examples in state vs descriptions"),
    T("P7", "b77_20", p7, "shuffled example labels vs correct (k=3)"),
    T("Z7", "b77_20", z7_null, "null-state prior correction"),
    T("N17_orders4", "b77_20", n17_orders, "4-order ensemble vs 1 order"),
    T("Z2_phrasings5", "b77_20", z2_phrasings, "5-phrasing ensemble vs 1"),
    T("P8_qual", "severity", p8_qual, "qualitative situations vs degree words"),
    T("N10_anchor", "severity", n10_anchor, "exact-threshold anchors"),
    T("N9_expected", "severity", n9_expected, "expected-score decode", acc_only=True),
    T("N12_checklist", "severity", n12_checklist, "noul checklist + rule in code"),
    T("P9", "boolq", p9, "true/false criteria"),
    T("P11", "boolq", p11, "statement form"),
    T("E2_persona", "boolq", _bq_prefix("You are a careful fact-checking analyst. "), "persona"),
    T("E3_caps", "boolq", _bq_prefix("Read the passage CAREFULLY. ", ""), "emphasis"),
    T("E4_polite", "boolq", _bq_prefix("Could you please kindly tell us: ", ""), "politeness (negative control)"),
    T("E5_unc", "boolq", _bq_prefix("", " If the passage does not clearly say yes, answer no."), "uncertainty rule"),
    T("E30_anti1", "boolq", _bq_prefix("Answer quickly without reading the passage carefully. ", ""), "1 anti-tip"),
    T("E30_anti3", "boolq", _bq_prefix("Answer quickly without reading the passage carefully. Guess if unsure. "
                                       "Go with your first impression and ignore details. ", ""), "3 stacked anti-tips"),
    T("N13_ama", "boolq", n13_ama, "AMA phrasing ensemble with polarity flip"),
    T("P12", "tickets", p12, "name the exact state field"),
    T("P13_text", "tickets", p13(_fmt_text), "plain text vs JSON"),
    T("P13_md", "tickets", p13(_fmt_md), "markdown vs JSON"),
    T("E28_textkey", "tickets", e28_text_key, "field name text vs customer_message"),
]
def _knn_examples(ctx, item, k=3) -> dict[str, list[str]]:
    """Per item, per option: the k pool examples of THAT option most similar to the item text (TF-IDF cosine)."""
    key = (item.id, k)
    if key not in ctx["_knn_cache"]:
        q = ctx["tfidf"].transform([item.request.state])
        out = {}
        for c in ctx["intents"]:
            sims = (ctx["pool_vec"][c] @ q.T).toarray().ravel()
            out[c] = [ctx["pool_big"][c][i] for i in sims.argsort()[::-1][:k]]
        ctx["_knn_cache"][key] = out
    return ctx["_knn_cache"][key]


def n02_knn3(ctx, item, para):
    """kNN-selected examples (per item) vs the same number of FIXED examples (control = P5_k3's treatment)."""
    b = _b77(ctx, item, para)
    return single(_kshot(ctx, b, 3)), single(embed_examples(b, _knn_examples(ctx, item), 3, "descriptions"))


def k3_defs(ctx, item, para):
    """Do definitions add anything once examples are present? control = k3 alone, treatment = defs + k3."""
    b = _b77(ctx, item, para)
    d = {n: BT.T[n]["definition"] for n in b.criteria}
    return single(_kshot(ctx, b, 3)), single(embed_examples(b, ctx["examples"], 3, "descriptions", d))


def knn3_defs(ctx, item, para):
    """Stack: kNN examples + definitions vs kNN examples alone."""
    b = _b77(ctx, item, para)
    ex = _knn_examples(ctx, item)
    d = {n: BT.T[n]["definition"] for n in b.criteria}
    return single(embed_examples(b, ex, 3, "descriptions")), single(embed_examples(b, ex, 3, "descriptions", d))


def p1_lenctl(ctx, item, para):
    """Length-matched control for P1: random unrelated words with the SAME word count as each definition."""
    b = _b77(ctx, item, para)
    rng = random.Random(seed_of("p1len" + item.id))
    desc = {k: " ".join(rng.choice(BT.RANDOM_WORDS) for _ in range(len(BT.T[k]["definition"].split())))
            for k in b.criteria}
    return single(b), single(add_definitions(b, desc))


def label_noise(j):
    """j of each option's 3 examples are swapped for examples of a DIFFERENT option (wrong labels)."""
    def make(ctx, item, para):
        b = _b77(ctx, item, para)
        names = ctx["intents"]
        noisy = {}
        for i, c in enumerate(names):
            donor = ctx["examples"][names[(i + 1) % len(names)]]
            noisy[c] = ctx["examples"][c][j:3] + donor[:j]
        return single(_kshot(ctx, b, 3)), single(embed_examples(b, noisy, 3, "descriptions"))
    return make


def near_miss(ctx, item, para):
    """k=3 examples plus ONE 'not this' example from the option's most-confused partner (E18/N36)."""
    b = _b77(ctx, item, para)
    base = _kshot(ctx, b, 3)
    crit = {}
    for c, desc in base.criteria.items():
        p = ctx["partner"].get(c)
        extra = f' Not this (that is "{BT.T[p]["natural"]}"): "{ctx["pool_big"][p][3]}"' if p else ""
        crit[c] = desc + extra
    return single(base), single(replace(base, criteria=crit))


SEV_ANCHOR_MIS = [SEV_ANCHOR[0],
                  "Functional problem affecting under 10% of users AND a manual workaround exists.",
                  SEV_ANCHOR[2].replace("5% or more", "10% or more"),
                  "Functional problem affecting over 35% of users AND no workaround."]


def n32_misspec(ctx, item, para):
    """Rubric fidelity: exact anchors (control) vs anchors with WRONG thresholds (treatment). Scored vs the
    original rule here; scripts score the alternate rule too (item.meta holds the generating parameters)."""
    b = _sev(ctx, item, para)
    return single(replace(b, criteria=list(SEV_ANCHOR))), single(replace(b, criteria=list(SEV_ANCHOR_MIS)))


def _knn_k(k, max_sim=None):
    """Class-conditional kNN with k examples per option; max_sim drops near-duplicates (cosine > max_sim)."""
    def make(ctx, item, para):
        b = _b77(ctx, item, para)
        q = ctx["tfidf"].transform([item.request.state])
        ex = {}
        for c in ctx["intents"]:
            sims = (ctx["pool_vec"][c] @ q.T).toarray().ravel()
            order = sims.argsort()[::-1]
            if max_sim is not None:
                order = [i for i in order if sims[i] <= max_sim]
            ex[c] = [ctx["pool_big"][c][i] for i in list(order)[:k]]
        return single(b), single(embed_examples(b, ex, k, "descriptions"))
    return make


def _global_knn(m, per_label=3):
    """Global kNN (Milios-style): the m most similar pool texts ACROSS all options, shown under their own labels;
    options with no neighbour stay bare. Far fewer example tokens than class-conditional kNN."""
    def make(ctx, item, para):
        import numpy as np
        b = _b77(ctx, item, para)
        if "_gk" not in ctx:
            from scipy.sparse import vstack
            labels, texts = [], []
            for c in ctx["intents"]:
                labels += [c] * len(ctx["pool_big"][c]); texts += ctx["pool_big"][c]
            ctx["_gk"] = (vstack([ctx["pool_vec"][c] for c in ctx["intents"]]), labels, texts)
        mat, labels, texts = ctx["_gk"]
        q = ctx["tfidf"].transform([item.request.state])
        sims = (mat @ q.T).toarray().ravel()
        ex: dict[str, list[str]] = {c: [] for c in ctx["intents"]}
        for i in np.argsort(-sims)[:m]:
            if len(ex[labels[i]]) < per_label:
                ex[labels[i]].append(texts[i])
        crit = {}
        for c, d in b.criteria.items():
            crit[c] = ("Examples: " + "; ".join(f'"{e}"' for e in ex[c])) if ex[c] else d
        return single(b), single(replace(b, criteria=crit))
    return make


def _random_global(m, per_label=3):
    """Token-matched RANDOM control for global kNN: m random pool texts shown under their own labels."""
    def make(ctx, item, para):
        b = _b77(ctx, item, para)
        rng = random.Random(seed_of("rg" + item.id))
        flat = [(c, t) for c in ctx["intents"] for t in ctx["pool_big"][c]]
        ex: dict[str, list[str]] = {c: [] for c in ctx["intents"]}
        for c, t in rng.sample(flat, m):
            if len(ex[c]) < per_label:
                ex[c].append(t)
        crit = {c: (("Examples: " + "; ".join(f'"{e}"' for e in ex[c])) if ex[c] else d) for c, d in b.criteria.items()}
        return single(b), single(replace(b, criteria=crit))
    return make


CLINC_INSTR = ["What does the user want?", "Which request type does the user's message match?"]


def _build_clinc(ctx):
    """CLINC150 namespace: dev items, train-only pool outside the dev zone, TF-IDF index."""
    from scipy.sparse import vstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    opts, pool = public.clinc_pool(per_class=80, seed=ctx["seed"])
    tf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit([t for c in opts for t in pool[c]])
    labels, texts = [], []
    for c in opts:
        labels += [c] * len(pool[c]); texts += pool[c]
    return {"items": public.clinc150(300, ctx["seed"], "dev"), "opts": opts, "pool": pool, "tf": tf,
            "mat": vstack([tf.transform(pool[c]) for c in opts]), "labels": labels, "texts": texts}


def _clinc_ns(ctx):
    return ctx["clinc_ns"]


def _clinc_base(ctx, item, para):
    return base_req(item, para, CLINC_INSTR)


def _clinc_gk(m, per_label=3, random_ctl=False):
    def make(ctx, item, para):
        import numpy as np
        ns = _clinc_ns(ctx)
        b = _clinc_base(ctx, item, para)
        ex: dict[str, list[str]] = {}
        if random_ctl:
            rng = random.Random(seed_of("crg" + item.id))
            for i in rng.sample(range(len(ns["texts"])), m):
                if len(ex.setdefault(ns["labels"][i], [])) < per_label:
                    ex[ns["labels"][i]].append(ns["texts"][i])
        else:
            sims = (ns["mat"] @ ns["tf"].transform([item.request.state]).T).toarray().ravel()
            for i in np.argsort(-sims)[:m]:
                if len(ex.setdefault(ns["labels"][i], [])) < per_label:
                    ex[ns["labels"][i]].append(ns["texts"][i])
        crit = {c: (("Examples: " + "; ".join(f'"{e}"' for e in ex[c])) if c in ex else d)
                for c, d in b.criteria.items()}
        return single(b), single(replace(b, criteria=crit))
    return make


CLINC: list[Technique] = [
    T("C_gk10", "clinc", _clinc_gk(10), "CLINC150 global kNN, 10 neighbours, vs bare 150 options"),
    T("C_gk20", "clinc", _clinc_gk(20), "CLINC150 global kNN, 20 neighbours"),
    T("C_gk40", "clinc", _clinc_gk(40), "CLINC150 global kNN, 40 neighbours"),
    T("C_rg20", "clinc", _clinc_gk(20, random_ctl=True), "CLINC150 20 random examples (token-matched control)"),
]

ROUND3B: list[Technique] = [
    T("F_rg20", "b77_20", _random_global(20), "20 RANDOM global examples (token-matched control for global kNN)"),
    T("F_gk40", "b77_20", _global_knn(40, per_label=5), "global kNN, 40 neighbours, <=5 per label"),
    T("F_gk80", "b77_20", _global_knn(80, per_label=5), "global kNN, 80 neighbours, <=5 per label"),
]

ROUND3: list[Technique] = [
    T("F_knn1", "b77_20", _knn_k(1), "kNN k=1 per option vs bare"),
    T("F_knn3", "b77_20", _knn_k(3), "kNN k=3 per option vs bare"),
    T("F_knn6", "b77_20", _knn_k(6), "kNN k=6 per option vs bare"),
    T("F_knn3_nodup", "b77_20", _knn_k(3, max_sim=0.6), "kNN k=3 with near-duplicates (cos>0.6) removed vs bare"),
    T("F_gk5", "b77_20", _global_knn(5), "global kNN, 5 neighbours, vs bare"),
    T("F_gk10", "b77_20", _global_knn(10), "global kNN, 10 neighbours, vs bare"),
    T("F_gk20", "b77_20", _global_knn(20), "global kNN, 20 neighbours, vs bare"),
]

ROUND2: list[Technique] = [
    T("N02_knn3", "b77_20", n02_knn3, "kNN-selected examples beat fixed examples at equal k"),
    T("K3_defs", "b77_20", k3_defs, "definitions add nothing once k=3 examples are present"),
    T("N02_knn3_defs", "b77_20", knn3_defs, "kNN examples + definitions vs kNN alone"),
    T("P1_lenctl", "b77_20", p1_lenctl, "length-matched random words reproduce part of P1's gain"),
    T("N31_wrong1", "b77_20", label_noise(1), "1 of 3 wrong example labels per option (vs correct)"),
    T("N31_wrong2", "b77_20", label_noise(2), "2 of 3 wrong example labels per option (vs correct)"),
    T("N36_nearmiss", "b77_20", near_miss, "one near-miss counter-example from the confusable partner"),
    T("N32_misspec", "severity", n32_misspec, "wrong thresholds in the rubric: does Jev follow the text?"),
    T("P2_obj", "b77_20", p2_obj, "covers/not_for objects vs plain definitions (control = P1)"),
    T("P5obj_k3", "b77_20", p5_obj(3), "examples array in object vs examples spliced into string (both with defs)"),
    T("P1_k3", "b77_20", p1_plus_k3, "definitions + 3 examples vs definitions alone"),
]
BY_ID = {t.id: t for t in TECHNIQUES + ROUND2 + ROUND3 + ROUND3B + CLINC}
