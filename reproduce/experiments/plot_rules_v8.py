"""Figure A.2 v8 (paper v20; review v12 and audit_v12): as v7, with Do 5 reading "Prefer the prompt unless privacy rules
it out" (latency does not separate the designs), Run 8's L1 and L2 printed to one decimal like Run 4 (L-13), Do 3's
transfer label scoped to the harm (the audit was tested on Jev only), Don't 4 naming Run 4 as the source of the
descriptions arm, the legend covering "not shown" evidence (L-8), and G4a-b traced as observed, item-level only (L-9).
Printed numbers are checked against paper_v20.md. Writes experiments/figures/visuals/v5_rules_v8.{png,pdf,_values.csv}.

"Figure A.2 v7 (paper v19; review v11 item 8): the rules as a decision flow in Table 2's numbering (Do 1-6,
Don't 1-6), replacing v6's eleven-rule numbering. The fork is Do 4 (about 5 per class: use the prompt; Run 8 L3
+3.1 confirmed) and Do 5 (about 100: prefer the prompt unless privacy or latency rule it out; both fresh-item tests
-0.7, not shown). The post-hoc pooled -0.03 is no longer printed. The cascade is Don't 5; the Do rail is Do 1, 2, 3, 6;
the Don't rail is Don't 1, 2 (with the class-mix shift), 3 (one rival), 4 (placement) and 6 (security). "Within 1.1
points" and "came close or ahead" are reworded (audit_v11 L-13). Printed numbers are checked against paper_v18.md
(the numbers are unchanged in v19). Writes experiments/figures/visuals/v5_rules_v7.{png,pdf,_values.csv}.

v6: the eleven rules as a decision flow, worded as in paper_v16.md. 7.2 in wide.

    python experiments/plot_rules_v6.py

Changes from plot_v5_rules_v5.py (the [REDRAW: ...] note on Figure 7's caption in paper/paper_v16.md):
  * all eleven rules: Do 1, 2, 3, 5 on the Do rail; Do 4 heads the fork; Don't 1, 2, 4, 5 and the new Don't 6 on the
    Don't rail; Don't 3 in the cascade box. Each rule's headline is section 9's bold sentence, verbatim;
  * transfer labels from Run 5 under Do 1, Do 2, Do 3 and Don't 1, plus a Run 5 footnote. Do 2 carries the frozen
    verdict "transfers: 6 of 7" with "5 of 7 excluding OpenAI's incomplete cells" as the sensitivity;
  * the fork follows v16: at about 5 per class the prompt beats the bare call but one bare call x centroid came close
    or ahead; at about 100 the fresh-item test was not shown and the pooled difference is small;
  * Do and Don't rails have the same width, type, bar and header, and nearly the same height;
  * the canvas is sized for paper/latex/md2tex.py's rule (height capped at 0.72 x \\linewidth), so text prints at
    about 90% of its design size: 7.5 pt notes print at about 6.8 pt, against 6.2 pt for v5.
Round 16 (2026-11-10): tests that pass only with item-level clusters are reported as observed, not confirmed
(paper section 2.3; experiments/results/r16_e1_stress_null.csv). So the about-5 box now prints "observed, item-level
only" for Run 2 and is dashed, and Don't 2 (T5, G2, both item-level only) is dashed on the Don't rail.
Every printed number is read from experiments/results/ (visuals_data_v5.csv rows keep their own source columns; Run 5,
Run 6, round-15 and production-transfer rows are read from their files here) and is checked to appear in
paper/paper_v16.md. Writes experiments/figures/visuals/v5_rules_v6.{png,pdf} and v5_rules_v6_values.csv.
No API call.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visuals_style import *  # noqa: F401,F403,E402

NAME = "v5_rules_v8"
use_data("visuals_data_v5.csv")
PAPER = (ROOT / "paper" / "paper_v20.md").read_text(encoding="utf-8")

# ---------------------------------------------------------------- value trace
TRACE: list[dict] = []


def rec(key, printed, value, source_file, locator, status="", ci_lo="", ci_hi="", note=""):
    """Record one printed number; fail if its printed form does not occur in paper_v16.md."""
    plain = printed.replace(MINUS, "-")
    if printed not in PAPER and plain not in PAPER:
        raise SystemExit(f"printed value {printed!r} ({key}) not found in paper_v16.md")
    TRACE.append(dict(key=key, printed_as=printed, value=value, ci_lo=ci_lo, ci_hi=ci_hi, status=status,
                      source_file=source_file, source_locator=locator, note=note))
    return printed


def recv(key, printed, note=""):
    """Record a visuals_data_v5.csv row (its own source file and locator) under a printed form."""
    v(key)
    r = used[key]
    return rec(key, printed, r["value"], r["source_file"], r["source_locator"], r["status"], r["ci_lo"], r["ci_hi"],
               note or "via experiments/results/visuals_data_v5.csv")


def a(x, nd=1):
    return num(x, nd, mode="away")


def sa(x, nd=1):
    return sgn(x, nd, mode="away")


def rows(name):
    with open(RES / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- numbers
# fork, about 5
g4 = sorted([v("G4a:vs_bare5:tweetfin"), v("G4b:vs_bare5:cfpb")])
run2_range = f"+{a(g4[0], 0)} to +{a(g4[1], 0)}"
recv("G4a:vs_bare5:tweetfin", run2_range, "Run 2 prompt minus bare at 5 per class (tweets); whole points")
recv("G4b:vs_bare5:cfpb", run2_range, "Run 2 prompt minus bare at 5 per class (CFPB); whole points")
cent2 = -v("p5_prompt_minus_bare_x_centroid")
cent2_s = recv("p5_prompt_minus_bare_x_centroid", f"+{a(cent2)}", "negated: bare x centroid minus prompt (Run 2)")
cent4_s = recv("R4_X1a_cent", sa(v("R4_X1a_cent")), "bare x centroid minus prompt at 5 per class (Run 4)")

# fork, about 100
x1b, x1b_ci = v("R4_X1b"), ci("R4_X1b")
fresh_s = recv("R4_X1b", f"{sa(x1b)} [{sa(x1b_ci[0])}, {sa(x1b_ci[1])}]", "Run 4 X1b, fresh items, not shown")
# v7: Run 8's fresh-item tests (run8_primary.csv) replace the post-hoc pooled estimates in the fork
r8 = {r["test"]: r for r in rows("run8_primary.csv") if r["model"] == "jev-1.13" and r["analysis"] == "primary"}


def r8rec(test, printed, note):
    r = r8[test]
    return rec(f"run8_{test}", printed, r["estimate"], "experiments/results/run8_primary.csv",
               f"model=jev-1.13; test={test}; analysis=primary; estimate x 100", r["decision"], r["ci90_lo"],
               r["ci90_hi"], note)


def p100(test, c="estimate"):
    return float(r8[test][c]) * 100


l1_s = r8rec("L1", f"{sa(p100('L1'))} [{sa(p100('L1', 'ci90_lo'))}, {sa(p100('L1', 'ci90_hi'))}]",
             "Run 8 local combination minus prompt at 100 per class (within ±1 not shown)")
l2_s = r8rec("L2", sa(p100("L2")), "Run 8 bare x centroid minus prompt at 5 per class (not shown)")
l3_s = r8rec("L3", sa(p100("L3")), "Run 8 prompt minus bare at 5 per class (confirmed)")
wcp_s = recv("R4_wcr100_prompt", f"{a(v('R4_wcr100_prompt'))}%")
wcc_s = recv("R4_wcr100_product", f"{a(v('R4_wcr100_product'))}%")

# cascade (Don't 3)
sent_s = recv("G1c_share_sent", f"{a(v('G1c_share_sent'), 0)}%")
m_g1_s = recv("margin_G1c", a(v("margin_G1c")))
prec_key = "tox2_G1c cascade (frozen threshold):precision:minus_knn20"
prec_s = recv(prec_key, a(-v(prec_key) * 100), "x 100, sign dropped ('fell')")

# Do 1
t1 = sorted([v("T1a"), v("T1b"), v("T1c")])
t1_s = f"+{num(t1[0])} to +{num(t1[2])}"
for k in ("T1a", "T1b", "T1c"):
    recv(k, t1_s, "range over the three Run 1 retrieval gains (frozen rounding)")

# Run 5 transfer verdicts
tr = {r["test"]: r for r in rows("run5_transfer.csv")}
prim = rows("run5_primary.csv")
std = [r for r in prim if r["model"] != "jev-1.14"]          # the seven other models of the standard tier
n_models = int(tr["R2a"]["N_models"])
assert n_models == len({r["model"] for r in std}) == 7


def n_conf(test):
    return len(json.loads(tr[test]["confirmed_on"]))


def tr_rec(test, printed, note):
    return rec(f"run5_{test}_confirmed_on", printed, n_conf(test), "experiments/results/run5_transfer.csv",
               f"test={test}; len(confirmed_on) of N_models={n_models}; verdict={tr[test]['verdict']}",
               "Run 5 frozen verdict", note=note)


def of7(test, note):
    return tr_rec(test, "%d of %d" % (n_conf(test), n_models), note)


holm_all = sum(1 for r in std if r["test"] == "R2a" and r["reject_all_models"] == "True")
holm_s = rec("run5_R2a_holm_all_models", "%d of %d" % (holm_all, n_models), holm_all,
             "experiments/results/run5_primary.csv",
             "test=R2a; count reject_all_models=True over the seven standard-tier models", "sensitivity (pre-registered)")
do1_tr = "(transfers: %s; %s under one correction across models)" % (of7("R2a", "Do 1 transfer"), holm_s)

excl = n_conf("R2c") - 1  # OpenAI's (luna-decisions) definitions cells fell below 98% complete (run5_run_meta.json)
meta = (RES / "run5_run_meta.json").read_text(encoding="utf-8")
assert "luna-decisions (standard) R5_massive_defs: 123/200" in meta and "R5_metatool_c_defs: 167/200" in meta
excl_s = rec("run5_R2c_excl_openai", "%d of %d" % (excl, n_models), excl,
             "experiments/results/run5_transfer.csv; experiments/results/run5_run_meta.json",
             "R2c confirmed_on minus luna-decisions, whose definitions cells were 123/200 and 167/200 complete (< 98%)",
             "sensitivity", note="frozen verdict 6 of 7; 5 of 7 excluding OpenAI's incomplete cells (coordinator wording)")
do2_tr = "(transfers: %s; %s excluding OpenAI's incomplete cells)" % (of7("R2c", "Do 2 frozen verdict"), excl_s)
do3_tr = "(transfers: %s, the harm; the audit was tested on Jev only)" % of7("R2b", "Do 3 transfer")
inconcl = sum(1 for r in std if r["test"] == "R1" and r["decision"] == "inconclusive" and int(r["n_items"]) > 0)
inc_s = rec("run5_R1_inconclusive", "%d inconclusive" % inconcl, inconcl, "experiments/results/run5_primary.csv",
            "test=R1; decision=inconclusive among completed models (n_items > 0)", "Run 5")
dont1_tr = "(partially transfers: %s; %s)" % (of7("R1", "Don't 1 transfer"), inc_s)
completed = sum(1 for m in {r["model"] for r in std} if all(int(r["n_items"]) > 0 for r in std if r["model"] == m))
rec("run5_completed_models", "six completed", completed, "experiments/results/run5_primary.csv",
    "models with n_items > 0 in every test (solar-decide dropped at its pilot)", "Run 5")
assert completed == 6

# Do 2
h3b_s = recv("R3_H3b", a(-v("R3_H3b")), "ids+defs minus names+defs, sign dropped ('within')")

# Do 3: realistic pool (production transfer, 30% wrong labels) and the constructed display
wr30 = [r for r in rows("prodtransfer_r6_text.csv") if r["tech"].endswith("_gk20_P100_wr30")]
costs = sorted(-float(r["d_acc"]) * 100 for r in wr30)
pool30_s = f"{sa(-costs[0])} to {sa(-costs[-1])}"
rec("prodtransfer_r6_wr30_range", pool30_s, f"{costs[0]:.3f}..{costs[-1]:.3f}", "experiments/results/prodtransfer_r6_text.csv",
    "tech=*_gk20_P100_wr30 (tweetfin, ledgar, tickq, cfpb); -d_acc x 100, min and max", "observed (development)")
disp_s = recv("R3_H2_step_0->3", a(v("R3_H2_step_0->3")), "cumulative cost of three relabels, constructed display")

# Do 5: near-tied designs at 100 to 200 held-out items
nt = [float(r["p_right_sign"]) * 100 for r in rows("r15_heldout_pairs.csv")
      if r["table"] == "paired comparison, mean over datasets" and r["budget"] == "100"
      and r["pair"] in ("prompt - product", "prompt - cascade") and r["n_heldout"] in ("100", "200")]
assert len(nt) == 4
near_s = f"{a(min(nt), 0)} to {a(max(nt), 0)}%"
rec("r15_heldout_neartie_right_sign", near_s, f"{min(nt):.1f}..{max(nt):.1f}", "experiments/results/r15_heldout_pairs.csv",
    "table=paired comparison, mean over datasets; budget=100; pair in (prompt - product, prompt - cascade); "
    "n_heldout in (100, 200); p_right_sign", "observed (post hoc, round 15)")

# design parameters printed as words or labels
rec("run5_n_models", "seven other models", n_models, "experiments/results/run5_transfer.csv", "N_models", "Run 5")
wr_share = {r["tech"].rsplit("_wr", 1)[1] for r in wr30}
assert wr_share == {"30"}
rec("prodtransfer_r6_wrong_share", "30% wrong", 30, "experiments/results/prodtransfer_r6_text.csv",
    "tech suffix _wr30 = 30% of pool labels relabelled at random", "design")
rec("r15_heldout_n", "100 to 200 held-out items", "100, 200", "experiments/results/r15_heldout_pairs.csv",
    "n_heldout in (100, 200)", "design")

# Don't 1, Don't 5, Don't 6
m_eq_s = recv("margin_H1", f"±{a(v('margin_H1'), 0)}")
ts0_s = recv("R4_TS_product_minus_prompt", sa(v("R4_TS_product_minus_prompt")))
ts1_s = recv("R15_TS_EM_product_minus_prompt", sa(v("R15_TS_EM_product_minus_prompt")))
p6a = next(r for r in rows("run6_secondary.csv") if r["test"].startswith("A X3b") and r["scheme"] == "class")
p6b = next(r for r in rows("run6_primary.csv") if r["test"] == "P2" and r["scheme"] == "class")
p6i = next(r for r in rows("run6_primary.csv") if r["test"] == "P3" and r["scheme"] == "class")
r6a_s = rec("run6_penalty_inside", sa(float(p6a["estimate"]) * 100), p6a["estimate"], "experiments/results/run6_secondary.csv",
            "test='A X3b: mean_k (S_k - R_k), k = 2, 3 (cached)'; scheme=class; estimate x 100", "Run 6 (confirmed P3)",
            p6a["ci90_lo"], p6a["ci90_hi"])
r6b_s = rec("run6_penalty_block", sa(float(p6b["estimate"]) * 100), p6b["estimate"], "experiments/results/run6_primary.csv",
            "test=P2; scheme=class; estimate x 100", "confirmed", p6b["ci90_lo"], p6b["ci90_hi"])
pdset = json.loads(p6i["per_dataset"])
n_ds = sum(1 for d in pdset.values() if d["ci90"][0] > 0)
words = {2: "two", 3: "three"}
ds_s = rec("run6_P3_datasets", f"{words[n_ds]} of {words[len(pdset)]} datasets", n_ds, "experiments/results/run6_primary.csv",
           "test=P3; scheme=class; per_dataset with ci90 above 0 (MASSIVE, LEDGAR; not MetaTool)", "confirmed")

# ---------------------------------------------------------------- canvas and helpers
W, H = 7.3, 5.39
fig, ax = canvas(W, H)
fig.canvas.draw()
LH = {T_TITLE: 0.175, T_BODY: 0.156, T_NOTE: 0.144}
boxes = []
_wcache: dict = {}


def width_of(s, size, weight="normal"):
    k = (s, size, weight)
    if k not in _wcache:
        t = txt(ax, 0, 0, s, size=size, weight=weight)
        _wcache[k] = ext(t).width
        t.remove()
    return _wcache[k]


def greedy(s, maxw, size, weight):
    out, cur = [], ""
    for word in s.split(" "):
        trial = (cur + " " + word).strip()
        if cur and width_of(trial, size, weight) > maxw:
            out.append(cur)
            cur = word
        else:
            cur = trial
    out.append(cur)
    return out


def wrap(s, maxw, size, weight="normal"):
    """Greedy line count, then the narrowest measure that keeps it: balanced lines, no one-word widows."""
    n = len(greedy(s, maxw, size, weight))
    if n == 1:
        return [s]
    lo, hi = maxw * 0.4, maxw
    for _ in range(14):
        mid = (lo + hi) / 2
        if len(greedy(s, mid, size, weight)) > n:
            lo = mid
        else:
            hi = mid
    return greedy(s, hi, size, weight)


NB = " "


def keep(s_):
    """Join a number with its interval, a range's ends and 'N of 7' with non-breaking spaces (display only)."""
    import re
    s_ = re.sub(r"(\S) \[", lambda m: m.group(1) + NB + "[", s_)
    s_ = re.sub(r"\[([^\]]*)\]", lambda m: "[" + m.group(1).replace(" ", NB) + "]", s_)
    s_ = re.sub(r"(\d) (of|to) ([+−]?\d)", lambda m: m.group(1) + NB + m.group(2) + NB + m.group(3), s_)
    s_ = re.sub(r"(\d) → ", lambda m: m.group(1) + NB + "→" + NB, s_)
    return s_


def block(x, y, maxw, parts, draw=True):
    """parts: (text, size, weight, color). Wraps top-down from the first line's centre y; returns next y."""
    arts = []
    for s, size, weight, color in parts:
        for ln in wrap(keep(s), maxw, size, weight):
            if draw:
                arts.append(txt(ax, x, y, ln, size=size, weight=weight, color=color))
            y -= LH[size]
    return y, arts


PAD, TOP_IN = 0.09, 0.12


def card_h(w, parts):
    y_end, _ = block(0, -TOP_IN, w - 2 * PAD, parts, draw=False)
    return -y_end + 0.03


def card(x0, y_top, w, ec, dashed, parts, h=None):
    nat = card_h(w, parts)
    h = h or nat
    _, arts = block(x0 + PAD, y_top - TOP_IN - (h - nat) / 2, w - 2 * PAD, parts)  # centred when stretched
    rbox(ax, x0, y_top - h, w, h, ec=ec, lw=1.1, dashed=dashed, r=0.05)
    boxes.append((x0, y_top - h, w, h, arts))
    return y_top - h


# ---------------------------------------------------------------- root of the fork
M, GAP = 0.05, 0.16
CW = (W - 2 * M - GAP) / 2
LX, RX = M, M + CW + GAP
txt(ax, W / 2, H - 0.12, "Do 4 and Do 5 · Labelled examples: in the prompt, or combined on your machine?",
    size=T_TITLE, weight="semibold", ha="center")
QY = H - 0.3
q = txt(ax, W / 2, QY, "How many labelled examples per class do you have?", size=T_BODY, ha="center")
qb = ext(q)
BOX_TOP = H - 0.56
arrow(ax, qb.x0 - 0.05, QY, LX + CW / 2, BOX_TOP + 0.01, head=4.5)
arrow(ax, qb.x1 + 0.05, QY, RX + CW / 2, BOX_TOP + 0.01, head=4.5)
# branch labels sit outside their arrows, at the arrows' mid-height
for x_a, x_b, s_, ha_ in ((qb.x0 - 0.05, LX + CW / 2, "about 5", "right"), (qb.x1 + 0.05, RX + CW / 2, "about 100", "left")):
    xm = (x_a + x_b) / 2
    txt(ax, xm + (-0.1 if ha_ == "right" else 0.1), (QY + BOX_TOP) / 2 - 0.01, s_, size=T_NOTE, weight="semibold",
        ha=ha_)

left_parts = [
    ("Do 4 · Use the prompt: it beats the bare call", T_BODY, "semibold", INK),
    (f"Run 8 {l3_s} (confirmed); Run 2 {run2_range}, observed, item-level only; Runs 3 and 4 secondary",
     T_NOTE, "normal", INK),
    ("One bare call × centroid on your machine trailed the prompt; within 1.5 points was not shown",
     T_BODY, "semibold", INK),
    (f"Run 8 {l2_s} (not shown); Run 4 {cent4_s} (secondary); Run 2 {cent2_s} (observed, chosen after scoring)",
     T_NOTE, "normal", INK),
]
right_parts = [
    ("Do 5 · Prefer the prompt unless privacy rules it out", T_BODY, "semibold", INK),
    (f"One bare call × vote × classifier minus the prompt: Run 4 {fresh_s}, Run 8 {l1_s}; neither shown to "
     "match the prompt", T_NOTE, "normal", INK),
    ("The local route sends no pool text, but loses small classes", T_BODY, "semibold", INK),
    (f"(worst-class recall {wcp_s} vs {wcc_s}, secondary)", T_NOTE, "normal", INK),
]
hb = max(card_h(CW, left_parts), card_h(CW, right_parts))
yl = card(LX, BOX_TOP, CW, GREEN, False, left_parts, h=hb)  # v7: Do 4 rests on Run 8's confirmed L3
yr = card(RX, BOX_TOP, CW, PURPLE, True, right_parts, h=hb)

# ---------------------------------------------------------------- cascade (Don't 3)
CAS_TOP = yr - 0.16
arrow(ax, RX + CW / 2, yr - 0.005, RX + CW / 2, CAS_TOP + 0.005, head=4)
yc = card(M, CAS_TOP, W - 2 * M, ORANGE, True, [
    ("Must you cut vendor calls? Classifier-first cascade · Don't 5 · Judge rare classes by accuracy",
     T_BODY, "semibold", INK),
    ("The classifier answers when it is sure; the other items go to the prompt with their nearest labelled examples. "
     f"ToxicChat: {sent_s} sent, accuracy no more than {m_g1_s} points below the prompt (confirmed), but toxic-class "
     f"precision fell {prec_s} points (observed). Measure precision and recall at your operating point.",
     T_NOTE, "normal", INK),
])

# ---------------------------------------------------------------- rails
RY = yc - 0.12
do = [
    ("Do 1 · Give the model information it lacks", f"Retrieved examples {t1_s} {do1_tr}", False),
    ("Do 2 · Use readable names; define cryptic ids in one line",
     f"Ids with definitions {h3b_s} points worse than names (no more than 2 worse) {do2_tr}", False),
    ("Do 3 · Audit your pool's labels, and drop what you doubt",
     f"30% wrong in a realistic pool {pool30_s}; constructed display up to {disp_s} {do3_tr}", False),
    ("Do 6 · Confirm on the model and version you deploy",
     "100 to 200 held-out items get a large gain's sign right 79 to 97% of the time; near-ties only " + near_s, True),
]
x3b_s = rec("run4_X3b_one_rival", a(-float(p6a["estimate"]) * 100), p6a["estimate"],
            "experiments/results/run6_secondary.csv", "test='A X3b' (Run 4's X3b, cached); scheme=class; -estimate x 100",
            "confirmed (Run 4 X3b)", p6a["ci90_lo"], p6a["ci90_hi"])
dont = [
    ("Don't 1 · Expect benign wrappers to help",
     f"All within {m_eq_s} points {dont1_tr}", False),
    ("Don't 2 · State unmeasured class shares; re-estimate after a shift",
     f"Class-mix shift: local combination minus prompt {ts0_s} → {ts1_s} after re-estimating the shares (one dataset)", True),
    ("Don't 3 · Let wrong labels pile on one rival",
     f"Run 4: one rival cost {x3b_s} points more than spread", False),
    ("Don't 4 · Assume placement is neutral: test it on your model",
     f"Jev 1.13: one-rival penalty {r6a_s} inside option descriptions (Run 4), {r6b_s} in a separate block (Run 6); {ds_s}",
     False),
    ("Don't 6 · Treat prompt wording as a security boundary", "Guard, spotlighting and claim field all fell", True),
]
rail_cols = [(LX, "Do, at any budget", GREEN, do), (RX, "Don't, at any budget", VERM, dont)]
ends = []
for x0, head, c, items in rail_cols:
    line(ax, [x0, x0 + CW], [RY, RY], color=c, lw=1.6)
    txt(ax, x0, RY - 0.12, head, size=T_TITLE, weight="semibold")
    y = RY - 0.30
    for title, sub, dashed in items:
        parts = [(title, T_BODY, "semibold", INK)]
        if sub:
            # a transfer label that would share a wrapped line with the evidence gets a line of its own
            cut = max(sub.find(" (transfers"), sub.find(" (partially"))
            if cut > 0 and width_of(keep(sub), T_NOTE) > CW - 0.13:
                parts += [(sub[:cut], T_NOTE, "normal", MUTED), (sub[cut + 1:], T_NOTE, "normal", MUTED)]
            else:
                parts.append((sub, T_NOTE, "normal", MUTED))
        y_top = y
        y, arts = block(x0 + 0.11, y, CW - 0.13, parts)
        bar3(ax, x0 + 0.02, y + LH[T_NOTE] - 0.06, y_top + 0.07, c, dashed=dashed)
        for tt in arts:
            if ext(tt).x1 > x0 + CW + 0.001:
                raise SystemExit(f"rail text leaves its column: {tt.get_text()!r}")
        y -= 0.055
    ends.append(y)
    print(f"{head} rail ends at {y:.2f} in")

yf = min(ends) - 0.02
txt(ax, M, yf, "Transfer labels · Run 5: seven other models, six completed; all answered the same items",
    size=T_NOTE, color=MUTED)
txt(ax, W - M, yf, "Solid: confirmed · dashed: secondary, observed or not shown", size=T_NOTE, color=MUTED, ha="right")
print(f"footnote at {yf:.2f} in (bottom margin)")
if yf < 0.08:
    raise SystemExit(f"content runs off the bottom: footnote at {yf:.2f} in")

for x0, y0, w, h, arts in boxes:
    for t in arts:
        bb = ext(t)
        if bb.x1 > x0 + w - 0.03 or bb.y0 < y0 + 0.01:
            raise SystemExit(f"text spills out of its box: {t.get_text()!r}")

# printed size under md2tex.py's rule: width = min(1, 0.72 / aspect) x \linewidth (6.5 in)
aspect = H / W
scale = (min(1.0, round(0.72 / aspect, 2)) if aspect > 0.72 else 1.0) * 6.5 / W
print(f"aspect {aspect:.3f}; prints at {scale:.3f} of design size: notes {T_NOTE * scale:.2f} pt, "
      f"body {T_BODY * scale:.2f} pt")

for _r in TRACE:  # audit_v12 L-9: G4a-b passed only with item-level clusters
    if _r["key"].startswith("G4"):
        _r["status"] = "observed (item-level only)"
used.clear()  # the trace below replaces visuals_style's: one row per printed number
save(fig, NAME)
out = OUTDIR / f"{NAME}_values.csv"
with open(out, "w", newline="", encoding="utf-8") as f:
    w_ = csv.DictWriter(f, fieldnames=list(TRACE[0].keys()))
    w_.writeheader()
    w_.writerows(TRACE)
print(f"wrote {out.relative_to(ROOT)} ({len(TRACE)} rows)")



