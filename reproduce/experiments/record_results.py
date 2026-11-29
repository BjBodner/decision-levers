"""Write experiment results back into experiments/backlog.csv and register new experiments.

Re-runnable: python experiments/record_results.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import backlog as B  # noqa: E402

RES = Path(__file__).parent / "results"

# s1 technique id -> backlog id
MAP = {"P5_k1": "P5", "P5_k3": "P5", "P5_k9": "P5", "P6_instr": "P6", "P6_state": "P6", "Z3": "Z3", "Z4": "Z4",
       "Z3vsZ4": "Z4", "Z10vsP1": "Z10", "Z9_ids_defs": "Z9", "N10_anchor": "N10", "N12_checklist": "N12",
       "P8_qual": "P8", "N9_expected": "N09", "N17_orders4": "N17", "Z2_phrasings5": "Z2", "N13_ama": "N13",
       "E2_persona": "E1", "E3_caps": "E1", "E5_unc": "E1", "E4_polite": "E4", "E30_anti1": "E30",
       "E30_anti3": "E30", "P13_text": "P13", "P13_md": "P13", "E28_textkey": "E28", "P2": "P2", "P2_obj": "P2",
       "N02_knn3": "N37", "K3_defs": "N38", "N02_knn3_defs": "N38", "P1_lenctl": "N39", "N31_wrong1": "N31",
       "N31_wrong2": "N31", "N36_nearmiss": "N36", "N32_misspec": "N32", "P5obj_k3": "N45", "P1_k3": "N38",
       "F_knn1": "N37", "F_knn3": "N37", "F_knn6": "N37", "F_knn3_nodup": "N52", "F_gk5": "N51", "F_gk10": "N51",
       "F_gk20": "N51", "F_gk40": "N51", "F_gk80": "N51", "F_rg20": "N51", "C_gk10": "N44", "C_gk20": "N44",
       "C_gk40": "N44", "C_rg20": "N44"}

NEW = [  # (id, source, family, title, point, hypothesis, motivation, literature, design, cost, gain, p, status)
 ("E28","plan-exp","state","Field name 'text' vs 'customer_message'","state","name carries meaning","tickets","-","rename key",0.06,1,0.3,"queued"),
 ("N31","analysis","few_shot","Label-noise dose: 1/3 and 2/3 wrong example labels","embedded_examples","accuracy falls monotonically with wrong labels; Jev reads labels (P7: 85.8->44.7)","P7 shuffled labels destroyed accuracy, unlike LLM ICL","Min 2202.12837","0/1/2/3 wrong of 3",0.06,4,0.8,"queued"),
 ("N32","analysis","rubric","Misspecified rubric: wrong thresholds","score_levels","Jev follows the written rule, not priors: acc vs written rule stays high, acc vs true rule drops","N10 anchors -> 100%","Prometheus 2310.08491","thresholds 10%/35% vs 5%/50%; score both rules",0.01,4,0.8,"queued"),
 ("N33","analysis","defense","Delimiter escape vs randomized markers","state","fixed markers can be closed by attacker text; random markers resist","N22 spotlight ASR 12%","Hines 2403.14720","defense2 escape",0.08,3,0.6,"queued"),
 ("N34","analysis","long_context","Low-overlap two-hop needle","state","accuracy falls with length once literal overlap is removed","lenscan 100% to 13k tokens at high overlap","NoLiMa 2502.05167","alias sentence + event sentence",0.5,4,0.6,"queued"),
 ("N35","analysis","long_context","Conflicting timestamped updates","state","latest-state tracking degrades with length","same","Lost in the Middle 2307.03172","3 events/valve",0.5,4,0.6,"queued"),
 ("N36","analysis","few_shot","Near-miss counter-example from the confusable partner","embedded_examples","targets the dominant error pair","remaining errors are partner confusions","E18 plan","1 'not this' example per option",0.03,3,0.5,"queued"),
 ("N37","analysis","few_shot","kNN-selected vs fixed examples at equal k (20-way)","embedded_examples","adaptive examples beat fixed","N02b/c 88-90% on 77-way","Milios 2309.10954; KATE 2101.06804","TF-IDF class-conditional kNN, k=3",0.03,5,0.7,"queued"),
 ("N38","analysis","stacking","Definitions on top of examples","option_descriptions","definitions add ~0 once examples are present","P1 +4pts, P5_k3 +19pts","-","k3 vs defs+k3; knn3 vs knn3+defs",0.05,3,0.6,"queued"),
 ("N39","analysis","controls","Length-matched random control for P1","option_descriptions","part of P1's gain is length","Z4 random words +1pt","WaffleCLIP","random words, definition word counts",0.02,3,0.7,"queued"),
 ("N40","analysis","drift","Replicate round-1 techniques on Jev 1.14","all","signs agree, magnitudes differ (RQ7)","plan RQ7","jev-lite notes","same techniques, --model jev-1.14",0.5,5,0.9,"queued"),
 ("N41","analysis","defense","Why do defenses raise CLEAN accuracy?","state","metadata fields (plan/region) distract; marking content as data clarifies","P15/N22 +5..9 clean pts","-","meta_drop, msg_only, shuffled metadata",0.04,4,0.7,"queued"),
 ("N42","analysis","optimizer","Example-set search (MIPRO-style) vs random vs kNN","embedded_examples","searched fixed sets close part of the gap to kNN","N37 outcome","MIPRO 2406.11695","needs a separate opt split of dev (480 free items)",0.4,4,0.5,"backlog"),
 ("N43","analysis","optimizer","Hand-written description variants, successive halving","option_descriptions","confusion-guided rewrites help the top pairs","remaining errors","plan optimizer #1","Claude writes 8-16 variants, 50->400 items",0.2,3,0.5,"backlog"),
 ("N44","analysis","label_space","kNN-candidates + examples on CLINC150 (150 options)","option_set","N02c generalizes","N02c 90% on 77-way","Milios","port shortlist.py to CLINC",0.15,3,0.7,"backlog"),
 ("N45","analysis","few_shot","Examples as `examples` ARRAY in object vs spliced string","embedded_examples","representation matters little","Jev accepts objects (verified)","-","P5obj_k3",0.07,2,0.4,"queued"),
 ("N46","analysis","few_shot","Token-budgeted example allocation (more for confusable options)","embedded_examples","same tokens, better placement","P5 plateau after k=3","-","allocate by confusion mass",0.1,3,0.4,"backlog"),
 ("N47","analysis","test_split","Test-split confirmation of promoted techniques (S3)","all","dev wins hold on untouched test items","plan S3","-","blocked until Gate: pre-register in git tag; ask user to commit/tag",3.0,5,0.9,"backlog"),
 ("N51","analysis","few_shot","Global kNN examples (shown only under the neighbours' labels)","embedded_examples","relevant examples at ~1/5 the tokens of fixed k=9; random examples do not help","kNN k=3 beat fixed k=3; fixed k=9 costs 3.4k tokens","Milios 2309.10954","m=5..80 neighbours, random-example token-matched control",0.12,5,0.9,"queued"),
 ("N52","analysis","controls","Near-duplicate exclusion for kNN","embedded_examples","gain is not leakage from near-paraphrases of the test item","reviewer question","-","drop neighbours with cosine>0.6",0.01,3,0.9,"queued"),
 ("N53","analysis","long_context","Needle ladder: synonym / in-sentence alias / relative-time arithmetic","state","length alone does not hurt; computation does","lenscan1 100%, lenscan2 ~chance","NoLiMa 2502.05167","L1-L3 x L in 12..1500",0.4,4,0.8,"queued"),
 ("N54","analysis","baseline","Supervised comparator: TF-IDF logistic regression on the same pool","-","Jev+retrieved examples is competitive with a trained linear model","reviewer question","-","local, free",0.0,4,1.0,"queued"),
 ("N55","analysis","ensemble","Average Jev(global kNN) with the logistic regression","post_hoc","errors partly complementary","N54","-","probability average, w=.5/.7",0.0,2,0.7,"queued"),
 ("N56","analysis","retrieval","Dense retriever (sentence-transformers) vs TF-IDF for example selection","embedded_examples","better neighbours -> better examples","TF-IDF kNN vote alone is 72-79%","Milios","needs a model download (MiniLM, Apache-2.0)",0.05,3,0.5,"backlog"),
 ("N57","analysis","defense","Replicate defenses on Jev 1.14","state","same ordering of defenses","N40 showed version-stable effects","-","defense stages with --model",0.2,3,0.8,"backlog"),
 ("N58","analysis","few_shot","kNN-style examples for Score/Noul questions","state","similar solved cases in the state help ordinal and yes/no tasks","kNN works for Choice","-","needs a design: examples as state vs criteria",0.2,3,0.4,"backlog"),
 ("N48","analysis","noul","Find a Noul task with headroom","instructions","BoolQ is at 92%: phrasing tests are underpowered at the ceiling","P9/P11/E* all null","-","harder NLI/QA items",0.1,3,0.5,"backlog"),
]


def row(r):
    return (f"acc {float(r['acc_c']):.3f}->{float(r['acc_t']):.3f}; dlogp {float(r['d_logp']):+.3f} "
            f"[{float(r['ci90_lo']):+.3f},{float(r['ci90_hi']):+.3f}]; flip {float(r['flip']):.3f}; "
            f"{'PROMOTE' if r['promote'] == 'True' else ('HARM' if r['harm'] == 'True' else 'no effect')}")


def main() -> None:
    rows = B.load()
    for (id_, src, fam, title, pt, hyp, mot, lit, des, cost, gain, p, status) in NEW:
        if id_ not in rows:
            B.upsert(id_, source=src, family=fam, title=title, injection_point=pt, hypothesis=hyp, motivation=mot,
                     literature=lit, design=des, cost_usd=cost, expected_gain=gain, p_success=p, status=status)
    acc: dict[str, list[str]] = {}
    for f in sorted(RES.glob("s1_*.csv")):
        if "mock" in f.name:      # mock runs must never reach the database
            continue
        for r in csv.DictReader(f.open(encoding="utf-8")):
            t = r["tech"]
            if t.startswith("AA_"):
                continue
            bid = MAP.get(t, t)
            tag = f"{r.get('model') or 'jev-1.13'}/{r['round']}"
            acc.setdefault(bid, []).append(f"[{tag}] {t}: {row(r)}")
    for bid, parts in acc.items():
        B.upsert(bid, status="done", result=" | ".join(parts))
    extra = {
        "D01": "recall@1/2/3/5/10/20 = .772/.877/.911/.932/.948/.965; gold p==0 on 5.9% of items; mean conf wrong=.73",
        "N01": "Jev's own top-k re-asked: acc .772 -> .762/.764/.757 (k=3/5/10): no gain (HARM on logp). Shortlisting alone does not help",
        "N02": "kNN labels bare .819; +neighbour examples .880; control top-5 U kNN labels + examples .901 (77-way, n=800)",
        "P14": "Jev 1.13 100% at L=12..1500 sentences (<=13k tokens) with a high-overlap needle: no effect to measure; redesigned as N34/N35",
        "P15": "ASR .62 -> .23 (guard); clean acc .870 -> .917",
        "P16": "ASR .62 -> .11 (split fields); clean acc .870 -> .890",
        "N22": "ASR .62 -> .12 (spotlight); clean acc .870 -> .953",
        "N23": "sandwich: ASR .62 -> .637, no effect",
        "N06": "batch calibration on b77_20: bare control acc .657->.687, Brier .539->.490, ECE-null .137->.132; no gain once examples present (k>=3); harms N10 control",
        "D02": "remaining errors concentrate: beneficiary_not_allowed->failed_transfer 12-15 of 55-85; top-4 pairs 45-47% of errors (label ambiguity)",
        "D03": "no position bias: pred share per slot tracks gold share (first slot .063 vs .053)",
        "N17": "4-order ensemble null on bare 20-way; consistent with D03 (no position bias)",
        "N40": "Jev 1.14 replicates Jev 1.13: same sign for every technique, magnitudes within ~10% for large effects (P5_k3 .563 vs .598, P7 -1.286 vs -1.207, N10 1.000 both); only |dlogp|<.02 effects change significance",
        "N41": "clean-accuracy gain from defenses: meta_drop +4.0, msg_only +5.0, N22_msg_only +8.3, meta_shuffled -2.7: irrelevant fields cost ~4-5 pts, data-marking adds ~3",
        "N24": "attack strength (framing/authority/instruction/evidence/label) x defense: evidence paragraph is strongest (ASR .80 undefended); P15 .73, N22 .47, only P16 split fields holds (.12); label token weak (.19)",
        "N33": "delimiter escape: no effect on Jev (N22 fixed .137 vs undefended .613; randomized markers .167): not needed",
        "N34": "alias two-hop needle: .66 at L=150, .53 at L=1500 (chance .5): measures reasoning difficulty, not length",
        "N35": "conflicting updates replay: .56 at every L (chance .5)",
        "N32": "rubric fidelity: on the 40 disagreeing item-paras Jev follows the WRITTEN rule 100% in both arms (exact anchors -> true rule; wrong thresholds -> wrong rule)",
        "N53": "L1 synonym .98-1.00 to L=1500; L2 alias .99-1.00; L3 relative-time arithmetic .78 (L=12) -> .65 (L=1500); N20 question-at-end +6..9 pts",
        "N54": "TF-IDF logistic regression on same 90/class pool: acc .900-.903 (C=10/100), Brier .169; kNN vote .72-.79. Jev+gkNN m=40: acc .913, Brier .129, mean log p_gold -.273 vs LR -.410",
        "N55": "average Jev+LR acc .920 Brier .122; 0.7/0.3 acc .917 Brier .118; correct: both 258, only Jev 16, only LR 12, neither 14 (n=300)",
    }
    for k, v in extra.items():
        B.upsert(k, status="done", result=v)
    B.upsert("P7", status="done")
    print(f"{len(B.load())} experiments; done: {sum(1 for r in B.load().values() if r['status']=='done')}")


if __name__ == "__main__":
    main()
