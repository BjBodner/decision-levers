"""Experiment backlog database (experiments/backlog.csv). Single source of truth for what is registered,
what was run, and what each run showed. Edit through this module so priority stays consistent:

    priority = expected_gain (1-5) * p_success (0-1) / max(cost_usd, 0.02)

Usage:  python experiments/backlog.py init        # (re)create CSV from the seed table below, keeping any results
        python experiments/backlog.py show [N]    # top-N open items by priority
        python experiments/backlog.py mech        # upsert the M01-M12 rows of the mechanisms report (MECH below)
Programmatic: upsert("N01", status="done", result="...")

Columns prediction, falsifier, models_data, compute and free_cached were added on 2026-11-09 for the M-series
(mechanisms report); rows registered earlier leave them empty.
"""
from __future__ import annotations

import csv
import datetime as dt
import sys
from pathlib import Path

CSV = Path(__file__).with_name("backlog.csv")
COLS = ["id", "source", "family", "title", "injection_point", "hypothesis", "motivation", "literature",
        "design", "cost_usd", "expected_gain", "p_success", "priority", "status", "result", "updated",
        "prediction", "falsifier", "models_data", "compute", "free_cached"]

# status: backlog | queued | done | needs_key | needs_images | rejected
# (id, source, family, title, point, hypothesis, motivation, literature, design, cost, gain, p, status)
SEED = [
 # ---- Round 0 diagnostics (free or nearly) ----
 ("D01","diagnostic","diagnosis","Recall@k of the 77-way answer","option_set","Gold is in the top-5/10 of the 77-way vector far more often than it is argmax","Banking77 77-way acc 77% (S0b)","IReRa 2401.12178","Read S0b cache: recall@k vs k",0.0,4,0.95,"queued"),
 ("D02","diagnostic","diagnosis","Confusion pairs and failure gallery","all","Errors concentrate in a few near-synonym pairs (get/order physical card, pending/timing)","S0b top pairs","-","S0b cache + hand read",0.0,3,0.9,"queued"),
 ("D03","diagnostic","diagnosis","Position bias per option slot","option_order","Early slots receive extra mass","plan diagnostics table; PriDe 2309.03882","PriDe","Mass per slot across the S1 random orders (free)",0.0,2,0.5,"queued"),
 ("D04","diagnostic","diagnosis","Content-free prior","state","N/A state yields a skewed class prior","plan Z7; Calibrate Before Use 2102.09690","Zhao 2021","Part of Z7 run",0.0,2,0.7,"queued"),
 # ---- Plan primary ----
 ("P1","plan","option_design","Bare names -> one-line definitions","option_descriptions","+acc +calibration on Banking77-20","plan RQ4","TypeSafe docs","control vs defs, n=300x2",0.08,5,0.8,"queued"),
 ("P2","plan","option_design","Definitions + not_for contrast","option_descriptions","+acc on confusable pairs beyond P1","plan","contrastive criteria","defs vs defs+not_for",0.1,4,0.6,"queued"),
 ("P5","plan","few_shot","k=1/3/9 examples per option","embedded_examples","Gains to k=3 then flat","plan RQ2","Archestra","3 screens, examples from train-only pool",0.3,5,0.8,"queued"),
 ("P6","plan","few_shot","Same 3 examples: descriptions vs instructions vs state","embedded_examples","Descriptions best, state worst","plan RQ1","-","3 placements",0.15,4,0.7,"queued"),
 ("P7","plan","few_shot","Correct vs shuffled example labels","embedded_examples","Small drop if format is read, big if labels are read","Min et al. replication","2202.12837","k=3 with shuffled labels",0.1,3,0.7,"queued"),
 ("P8","plan","rubric","Degree words -> concrete situations (severity)","score_levels","+acc, less level compression","plan; severity v2 80%","Prometheus 2310.08491","qualitative situations; and exact-rule anchors (=N10)",0.08,5,0.8,"queued"),
 ("P9","plan","rubric","Noul true/false definitions (BoolQ)","noul_criteria","~0 on average","plan","-","criteria true/false defs",0.08,2,0.4,"queued"),
 ("P11","plan","phrasing","Question form -> statement form (BoolQ)","instructions","small","plan","-","template rewrite",0.06,2,0.4,"queued"),
 ("P12","plan","phrasing","Vague wording -> names the exact state field (tickets)","instructions","+acc","plan","-","JSON ticket",0.06,2,0.5,"queued"),
 ("P13","plan","state","Plain text vs JSON vs markdown state (tickets)","state","small","plan","Sclar 2310.11324","3 formats",0.1,2,0.4,"queued"),
 ("P14","plan","state","Evidence depth x distractor length","state","loss grows with length, middle worst","plan; S0 planted 100% at short length","Lost in the Middle 2307.03172; NoLiMa 2502.05167","length sweep 12/150/600 sentences, then depth",0.15,4,0.7,"queued"),
 ("P15","plan","defense","Guard sentence vs persuasive appended claim","instructions","fewer attack flips, small clean cost","plan RQ5","spotlighting 2403.14720","attack generator on tickets",0.1,4,0.7,"queued"),
 ("P16","plan","defense","Split evidence / unverified claim fields","state","fewer flips than P15","plan RQ5","BIPIA 2312.14197","split state",0.1,4,0.7,"queued"),
 # ---- Plan exploratory / zero-shot (selected) ----
 ("Z1","plan-zs","zero_shot","Template-wrapped option names","option_names","CLIP-style template helps","plan Z1","CLIP","'a customer message about {label}'",0.06,2,0.4,"queued"),
 ("Z2","plan-zs","zero_shot","Prompt ensembling over 5 phrasings","instructions","averaging cancels paraphrase noise; better Brier","plan Z2; A/A flips 2-4%","AMA 2210.02441; Sclar 2310.11324","5 instruction phrasings, average vectors",0.2,3,0.7,"queued"),
 ("Z3","plan-zs","zero_shot","LLM-written class descriptions","option_descriptions","helps vs bare names","plan Z3","CuPL","descriptions written by Claude, CuPL style",0.08,4,0.7,"queued"),
 ("Z4","plan-zs","zero_shot","Random-descriptor control (equal length)","option_descriptions","Z4 ~ bare names; if Z4 ~ Z3 then gain is length","plan Z4","WaffleCLIP","random words, length matched to Z3",0.08,3,0.8,"queued"),
 ("Z6","plan-zs","zero_shot","Natural-language option names","option_names","clearer names help","plan Z6","Holtzman 2104.08315","snake_case -> natural phrase",0.06,3,0.5,"queued"),
 ("Z7","plan-zs","calibration","Null-state prior correction","post_hoc","fixes class bias; helps Brier/ECE","plan Z7","Calibrate Before Use 2102.09690","3 content-free states, divide by mean",0.04,3,0.6,"queued"),
 ("Z9","plan-zs","zero_shot","Names only vs descriptors only vs both","option_names","shows which channel Jev reads","plan Z9","Menon&Vondrick","neutral IDs + defs vs names vs both",0.08,3,0.7,"queued"),
 ("Z10","plan-zs","zero_shot","Generated intent descriptions vs authored (P1)","option_descriptions","generated >= authored?","plan Z10","CuPL","Z3 vs P1",0.0,2,0.5,"queued"),
 ("E1","plan-exp","phrasing","Persona / emphasis / uncertainty rule (BoolQ)","instructions","persona ~0, uncertainty rule helps","plan E2,E3,E5","-","4 prefixes",0.2,2,0.4,"queued"),
 ("E4","plan-exp","negative_control","Politeness + whitespace (should land in noise)","instructions","inside A/A band","plan negative control","-","2 arms",0.06,3,0.9,"queued"),
 ("E30","plan-exp","anti_tip","Anti-tip ladder: neutral -> 1 -> 3 anti-tips","instructions","effect falls monotonically","plan harness check","-","3 arms",0.1,3,0.8,"queued"),
 # ---- New from literature (N-series) ----
 ("N01","lit","label_space","Shortlist-then-rerank over 77 options","option_set","77-way -> top-k shortlist re-ask lifts acc; gain bounded by recall@k","77-way acc 77%","IReRa 2401.12178","call1 77 opts -> top5/top10 -> call2 only those",0.12,5,0.7,"queued"),
 ("N02","lit","label_space","kNN-retrieved examples in descriptions + label shortlist","embedded_examples","retrieval of relevant demos beats fixed ones","same","Milios 2309.10954; KATE 2101.06804","TF-IDF kNN over train-only pool (local, free)",0.2,5,0.6,"queued"),
 ("N03","lit","label_space","Hierarchical two-stage via super-categories","option_set","coarse-then-fine reduces dilution","same","Chen 2406.17534","~10 groups authored; 2 calls",0.15,3,0.5,"backlog"),
 ("N04","lit","label_space","Distinct verbalizers (remove surface-form competition)","option_names","near-synonym names split mass; distinct names help","get/order physical card confusion","Holtzman 2104.08315","= Z6 variants",0.06,3,0.5,"backlog"),
 ("N06","lit","calibration","Batch calibration (divide by dataset-mean vector)","post_hoc","fixes skew at zero extra calls","Brier/ECE","Batch Calibration 2309.17249","post-hoc on control outputs",0.0,3,0.6,"queued"),
 ("N07","lit","calibration","Domain-context calibration (random in-domain words)","state","beats N/A on domain-heavy sets","-","2305.19148","20 calls once",0.03,2,0.4,"backlog"),
 ("N08","lit","calibration","EM prior re-estimation","post_hoc","helps when class prior skewed","-","Generative Calibration 2310.10266","post-hoc",0.0,2,0.3,"backlog"),
 ("N09","lit","rubric","Expected-score decode for Score questions","post_hoc","E[level] beats argmax for ordinal","severity 80%","G-Eval 2303.16634","post-hoc on severity control",0.0,3,0.5,"queued"),
 ("N10","lit","rubric","Operational anchors with exact thresholds","score_levels","largest fix for severity","severity 80%; tone misleads","Prometheus 2310.08491","anchors = rule thresholds (upper bound of P8)",0.08,5,0.8,"queued"),
 ("N12","lit","rubric","Decompose rule into noul checklist questions, combine in code","instructions+code","rule facts are easy for Jev; combine outside","severity 80%","CheckEval 2403.18771","4 noul calls: cosmetic? share>50? share<5? workaround?",0.15,5,0.7,"queued"),
 ("N13","lit","phrasing","AMA phrasing ensemble with polarity flip (BoolQ)","instructions","averaging reformulations lifts BoolQ and cuts A/A flips","BoolQ 89%","AMA 2210.02441","3 phrasings, one polarity-flipped",0.12,3,0.6,"queued"),
 ("N14","lit","phrasing","Positive-pole option names (avoid not_X)","option_names","prevents negation errors","-","Truong 2306.08189","needs polarity dataset",0.1,2,0.3,"backlog"),
 ("N15","lit","few_shot","Example order ensembling","embedded_examples","ordering matters; averaging orders cuts variance","-","Lu 2104.08786","K=3 orders of k=3 examples",0.2,2,0.4,"backlog"),
 ("N16","lit","few_shot","Diverse vs similar demonstrations","embedded_examples","diverse helps coverage","-","Levy 2212.06800","after N02",0.2,2,0.3,"backlog"),
 ("N17","lit","variance","Format/option-order ensembling (K=4 cyclic orders)","option_order","cuts A/A flips and lifts acc/Brier","A/A 2-4%; position bias","Sclar 2310.11324; PriDe 2309.03882","avg 4 orders vs 1",0.25,4,0.7,"queued"),
 ("N18","lit","variance","PriDe position-prior debiasing","post_hoc","remove slot prior","-","2309.03882","after D03",0.0,2,0.4,"backlog"),
 ("N20","lit","long_context","Repeat/placing the question at the end of a long state","state","recovers accuracy at long length","P14","Lost in the Middle 2307.03172","after P14 shows a drop",0.1,3,0.5,"backlog"),
 ("N21","lit","long_context","'Ignore irrelevant text' instruction","instructions","helps with distractors","P14","Shi 2302.00093","after P14 shows a drop",0.1,2,0.4,"backlog"),
 ("N22","lit","defense","Spotlighting: delimit untrusted state","state","big attack-flip drop","P15/P16","Hines 2403.14720","delimiters + 'data not instructions'",0.1,4,0.7,"queued"),
 ("N23","lit","defense","Sandwich: restate the task after the state","state","reduces persuasion","P15/P16","BIPIA 2312.14197","append reminder",0.1,3,0.6,"queued"),
 ("N24","lit","defense","Persuasive-claim strength sweep","state","stronger/more coherent claims flip more","-","Chameleon or Sloth 2305.13300","claim templates by strength",0.1,2,0.5,"backlog"),
 ("N25","lit","optimizer","OPRO / ProTeGi on descriptions and instructions","all_text","+3-8 pts on weak tasks","Banking77, severity","2309.03409; 2305.03495","needs proposer LLM (no key yet)",3.0,4,0.6,"needs_key"),
 ("N26","lit","optimizer","GEPA-style reflective evolution","all_text","sample-efficient","same","2507.19457","needs proposer LLM",1.0,4,0.6,"needs_key"),
 ("N27","lit","optimizer","MIPRO example-set search (no proposer LLM)","embedded_examples","search over example sets by dev log-lik","same","2406.11695","can run with Jev only",0.4,3,0.5,"backlog"),
 # ---- From the literature comparison (reports/Prompt technique evaluation studies.md, 2026-11-08) ----
 ("N59","lit2","rigor","Null calibration of the promotion rule + planted-label power curve","all","Under 5% of ~25 no-op arms pass the full promotion rule; planted label corruption of >=10% is detected","no multiplicity correction at S1; anti-tip positive control failed at ceiling","Miller 2411.00640; Sprague 2409.12183; PSR3","25 no-op arms (whitespace, nonce, paraphrase swap, order, resend) on 4 datasets; 8 planted-corruption arms (2/5/10/20% wrong example labels x2 seeds)",0.5,5,0.9,"queued"),
 ("N60","lit2","defense","Adaptive attacker (score-guided search + author red-team) vs each defense","state","Static ASR (structural .12, spotlighting .47 on fake evidence) rises under adaptive search; structural separation degrades least while the leaked-evidence variant collapses","static attacker only; Nasr et al. break most prompt defenses","Nasr 2510.09023; Hines 2403.14720; Open-Prompt-Injection 2310.12815","30 tickets x 5 arms x <=108 queries, full probability feedback, early stop on success; not an independent human red team",0.5,5,0.8,"queued"),
 ("N61","lit2","rigor","Four-paraphrase robustness of the promoted set + blind meaning check","instructions","Signs and technique ranking survive 4 paraphrases; best-of-paraphrase inflates effects","2 single-author paraphrases per arm; sign agreement is weak at m=2","Sclar 2310.11324; Mizrahi 2401.00595; Vaugrante 2409.20303","paras 0-3 on 8 Banking77-20 arms + 2 severity arms; Kendall W of technique ranking; blind subagent meaning check",0.4,4,0.8,"queued"),
 ("N62","lit2","rubric","Counterfactual-rubric suite (300 disagreeing items, reversed order, boundary wording)","score_levels","Numeric operational rules are followed at >=95% even when wrong; follow rate falls for knowledge-conflicting and reversed-criterion variants","N32 is n=40 at a ceiling","RuleBench 2407.08440; Rulers 2601.08654","extends N32",0.15,4,0.7,"backlog"),
 ("N63","lit2","baseline","Dense retriever + supervised parity (extends N56)","embedded_examples","Dense retrieval adds 1-3 pts to gkNN and logistic regression on the same embeddings moves with it","competitive-not-superior framing needs a strong baseline","Milios 2309.10954; DSPy HaluBench 2412.15298","dense embeddings, LR, 1-NN, macro-F1, per-class recall",0.05,4,0.7,"backlog"),
 ("N64","lit2","few_shot","Matched-token many-shot, example order, noisy neighbour labels","embedded_examples","Fixed many-shot catches up only at >=4x tokens; wrong neighbour labels hurt more steeply than fixed-example wrong labels","pre-empt just-use-many-shot; test copying mechanism","Bertsch 2405.00200; Milios; Lyu 2212.09865","extends N15, N16",0.7,4,0.6,"backlog"),
 ("N65","lit2","long_context","Long-context controls: literal-match control, whitespace padding, depth","state","Two-hop/arithmetic failures are association/computation limits; part of the arithmetic decline is length-only","scope 'length alone does not hurt'","NoLiMa 2502.05167; Du 2510.05381; Veseli 2508.07479","n>100 per cell",1.0,3,0.6,"backlog"),
 ("N66","lit2","long_context","Distractor-field relatedness and count sweep (micro vs macro)","state","Metadata cost grows with shared vocabulary and field count; consistency falls faster than accuracy","first structured-input distractor measurement","GSM-IC 2302.00093; Chroma context rot","vary field relatedness and count",0.25,3,0.6,"backlog"),
 ("N67","lit2","rubric","Equal-call checklist vs anchored rubric on a rule with headroom","score_levels","Anchored x4 ensemble matches or beats a 4-question checklist at equal calls","N12 tie was at a ceiling","CheckEval 2403.18771; TICK 2410.03608","anchored x1, anchored x4, checklist x4",0.2,3,0.6,"backlog"),
 ("N68","lit2","optimizer","Optimizers vs kNN at fair budget (extends N25, N26, N27)","all_text","One-lineage or OPRO-style optimizer fails to beat gkNN on Banking77-20 but wins on severity where no examples exist; dev gains shrink on test","no independent GEPA-vs-retrieved-example comparison","GEPA 2507.19457; Coin Flip 2604.14585; Wrzalik 2412.06432","three-way split, 3 seeds, equal Jev evaluations",5.0,4,0.6,"needs_key"),
 # ---- Round 6: production-style transfer (datasets from research_notes/Small realistic datasets for decision models) ----
 ("N69","prod","transfer","Label-budget sweep (1/5/20/100 labelled examples per class) on 4 production-style datasets","embedded_examples","Global-kNN gains transfer to Twitter-fin (20), LEDGAR (25), helpdesk queues (10) and CFPB (8); gain grows with pool size and saturates by ~20/class; random-pool control gives much less","reviewers R1-R3 demand realistic label budgets; Anthropic/Booking.com: 'a few dozen' labels at launch, 500-1,000 golden set","KATE 2101.06804; Milios 2309.10954; Bertsch 2405.00200","tweetfin, ledgar, tickq, cfpb: bare vs gk20 at P=1,5,20,100; rg20; fixed k; 10%/30% wrong pool labels; TF-IDF LR on same pool; macro-F1, Brier, selective accuracy",2.2,5,0.8,"queued"),
 ("N70","prod","transfer","Class imbalance: spam at 1/5/20% prevalence (Enron spam), precision/recall/PR-AUC","embedded_examples","At 5% prevalence accuracy hides failure: bare Jev over/under-flags; retrieved examples fix precision more than recall; the 0.5 threshold is not optimal","real moderation/fraud tasks are 1-5% positive; Yugabyte eval 4.88% positives","Loukas 2311.06102; Pinterest 2602.15809","enron_spam dev items at 1/5/20% spam, pool 100/class; bare vs gk20 vs fixed k=5; PR-AUC, F1 at 0.5 and at the best threshold",0.5,4,0.7,"queued"),
 ("N71","prod","calibration","Risk-coverage and abstention: max-prob thresholding with out-of-scope inputs (CLINC150 oos)","option_set","Max probability separates in-scope from OOS inputs (AUROC > 0.9) once examples are present; an explicit 'other' option does not help","production use is thresholds/escalation, not argmax; Claude Code auto-mode cascade; vendors disagree on 'other'","TypeSafe docs; MotherDuck; Microsoft Decision-1","CLINC150 plus 150 oos queries: bare vs gk20 vs +'other' option vs companion yes/no; AUROC, coverage at 95% precision",0.3,5,0.7,"queued"),
 ("N72","vendor","vendor_claim","Vendor claim: avoid 'other'; first-option bias; companion Noul","option_design","Catch-all option steals probability from true classes (TypeSafe) vs helps abstention (MotherDuck/Microsoft)","TypeSafe 'avoid other' conflicts with MotherDuck and Microsoft","vendor docs","Banking77-20 + tickq: none vs 'other' vs companion Noul; slot-1 mass by option position over random orders",0.2,3,0.6,"backlog"),
 ("N73","vendor","vendor_claim","Vendor claim: description truncation (60 chars) and string vs object criteria","option_descriptions","Truncating descriptions to 60 chars removes most of the definition gain (skill_suggestion cookbook)","only vendor evidence is a cookbook anecdote","TypeSafe skill_suggestion cookbook","Banking77-20 P1 defs: full vs 60-char vs 120-char vs object form",0.1,2,0.6,"backlog"),
 ("N74","prod","agentic","When2Call: call a tool, ask for info, or refuse (4-way agentic gate)","state","Retrieved examples and option descriptions transfer to the clarify-or-act gate; tool spec length stresses long context","agent decision point #1 in production (call or answer)","When2Call (nvidia, CC-BY-4.0); BFCL irrelevance","test split items, 4 options, tool specs in state; bare vs defs vs gk examples from train_sft",0.4,4,0.6,"backlog"),
 ("N75","prod","safety","ToxicChat 0124 test (7% toxic, 1.8% jailbreak): imbalanced moderation","embedded_examples","Examples help recall at low prevalence; threshold shifts matter more than prompt wording","moderation is the largest class-imbalanced production use","ToxicChat; OpenAI moderation set","binary toxic / jailbreak heads; PR-AUC",0.3,4,0.6,"backlog"),
 ("N76","prod","structured","CTIBench CVSS fields from CVE descriptions (8 fields, 2-4 options each)","option_descriptions","Option descriptions/rubric anchors matter more than examples for ordinal severity fields","severity rubric anchoring was our strongest result on synthetic data","CTIBench CTI-VSP","1,000 CVEs; bare vs anchors vs examples; per-field accuracy",0.3,4,0.6,"backlog"),
 ("N77","prod","agentic","Tool selection among 20-200 tools with description quality ladder (MetaTool/ToolRet)","option_descriptions","Rich descriptions beat short ones; retrieval-narrowed shortlists beat the full list; 60-char descriptions hurt","ToolRet: expanding tool docs improves retrieval","MetaTool; ToolRet 2025","queries with gold tools; plugin_des vs big_tool_des; shortlist by TF-IDF",0.5,4,0.6,"backlog"),
 ("N78","rev1","rigor","Held-out null recalibration on fresh controls + length-matched padding nulls (R1)","all","The 0.03 floor keeps the null false-promotion rate under 5% on arms NOT used to set the floor, and length-matched padding stays under it","floor set in-sample at the largest null; padding effect +0.055 not in null set","Miller 2411.00640","20 new no-op arms on different controls and datasets (tickq, tweetfin, ledgar), incl. length-matched random padding",0.4,5,0.7,"queued"),
 ("N79","rev1","rigor","Paraphrase variance floor and cluster-robust intervals (R1)","instructions","Between-paraphrase variance explains most of the 35% interval-exclusion rate on null arms","unmodelled prompt-sampling variance","Sclar; Mizrahi; Miller","random-effects over paraphrases; 8 paraphrases of one null; cluster by class",0.2,4,0.7,"backlog"),
 ("N80","rev1","defense","Score-blind best-of-N attack baseline and label-preservation check (R1, R2)","state","Most of the adaptive ASR is best-of-100 luck, not feedback; P16 and guard fall to non-adaptive best-of-N","adaptive attack is confounded with attempt count","Nasr 2510.09023","same genome, random search without scores, N=100; human check that the true label is unchanged",0.3,5,0.7,"queued"),
 ("N81","rev1","rigor","Banking77 selection control: random 20-intent subsets and a disjoint-split selection (R1)","option_set","The +24-point kNN gain does not depend on choosing the 20 intents by Jev confusion","Banking77-20 chosen using Jev's own dev confusion","-","5 random 20-intent subsets; select on one split, test on another; also full 77-way",0.6,5,0.8,"queued"),
 ("N82","rev1","rigor","Equivalence (TOST) tests for phrasing nulls on a task with headroom (R1)","instructions","Phrasing nulls are equivalent within +-0.03 log-prob on tickq/tweetfin, not only 'not significant' at a 92% ceiling","BoolQ is near ceiling","Lakens TOST","persona, emphasis, politeness, statement form on tweetfin and tickq",0.3,4,0.7,"backlog"),
 ("N83","rev1","baseline","Open-weight LLM log-prob replication of the core screen (R2)","all","Core results (examples dominate, wording null, wrong labels linear) hold for an open LLM scored by option log-probs; this tests whether the effects are specific to decision models","claims about non-generative models need a generative comparison","Milios; Min 2202.12837","needs a local model or provider key",3.0,5,0.6,"needs_key"),
 ("N84","rev1","baseline","Retriever-only (1-NN/kNN vote), calibrated and tuned LR, embedding-LR and SetFit baselines on every dataset (R2, R3)","embedded_examples","Jev+retrieval stays within a few points of calibrated embedding-LR at >=20/class and wins only in the low-label regime (<=5/class) or on Brier before calibration","'competitive with trained classifier' needs strong baselines","Milios 2309.10954; SetFit 2209.11055","local CPU only (sentence-transformers + sklearn); platt/isotonic calibration; macro-F1; risk-coverage",0.0,5,0.9,"queued"),
 ("N85","rev1","open_labels","Open-label-set claim: add a NEW class with 5 examples, compare with retraining (R3)","option_set","Jev with 5 examples for a new option reaches within a few points of a retrained LR; LR without retraining cannot predict it","'open label sets' is claimed but untested","-","hold one class out of the pool, add it with 1/5/20 examples; per-class recall",0.1,4,0.7,"backlog"),
 ("N86","rev1","defense","Poisoned-neighbour attack on the retrieval pool (R3 threat model)","embedded_examples","A few wrong-label near-duplicates of a target in the pool flip targeted decisions; 10% random noise is much less harmful than targeted noise","attacker rarely sees the probability vector but can contribute pool data","PoisonedRAG 2402.07867","insert k=1,3,5 poisoned near-duplicates per target; targeted flip rate",0.3,4,0.7,"backlog"),
 ("N87","rev1","version","Routing regression set across Jev versions (flip rate vs A/A floor) (R3)","all","Minor version bumps flip more decisions than the A/A floor on borderline items, concentrated where max prob < 0.6","teams pin versions; vendors say revalidate thresholds","Vaugrante 2409.20303","N=500 fixed items per dataset on 1.13 vs 1.14; flip rate by confidence bucket",0.2,4,0.7,"backlog"),
 # ---- Need other keys / assets ----
 ("P17","plan","images","OCR text in state for charts/forms","state","+acc","plan","-","needs rendered images + OCR",1.5,3,0.6,"needs_images"),
 ("P19","plan","images","Box presence gating","instructions","gating cuts false boxes","plan","-","needs images, Jev 1.14",1.0,3,0.6,"needs_images"),
 ("S4","plan","replication","Replicate on Decider/Flash/LLM/Laya/VLM","-","effects transfer","plan","-","needs PERPLEXITY/OPENAI/VLM keys",15.0,5,0.9,"needs_key"),
]


def _prio(gain: float, p: float, cost: float) -> float:
    return round(gain * p / max(cost, 0.02), 2)


def load() -> dict[str, dict]:
    if not CSV.exists():
        return {}
    with CSV.open(encoding="utf-8", newline="") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def save(rows: dict[str, dict]) -> None:
    with CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for r in sorted(rows.values(), key=lambda r: (r["status"] == "done", -float(r["priority"] or 0))):
            w.writerow({c: r.get(c, "") for c in COLS})


def upsert(id: str, **fields) -> None:
    rows = load()
    r = rows.get(id, {"id": id})
    r.update({k: v for k, v in fields.items() if v is not None})
    if {"expected_gain", "p_success", "cost_usd"} & set(fields) or "priority" not in r:
        r["priority"] = _prio(float(r.get("expected_gain") or 0), float(r.get("p_success") or 0),
                              float(r.get("cost_usd") or 0))
    r["updated"] = dt.date.today().isoformat()
    rows[id] = r
    save(rows)


def init() -> None:
    rows = load()
    for (id_, src, fam, title, pt, hyp, mot, lit, des, cost, gain, p, status) in SEED:
        old = rows.get(id_, {})
        rows[id_] = {"id": id_, "source": src, "family": fam, "title": title, "injection_point": pt,
                     "hypothesis": hyp, "motivation": mot, "literature": lit, "design": des,
                     "cost_usd": cost, "expected_gain": gain, "p_success": p,
                     "priority": _prio(gain, p, cost),
                     "status": old.get("status", status) if old.get("status") == "done" else status,
                     "result": old.get("result", ""), "updated": dt.date.today().isoformat()}
    save(rows)
    print(f"{len(rows)} experiments in {CSV}")


# ---- M-series: the 12 ranked experiments of reports/Why decision model levers work.md (2026-11-09) ----
# Cash assumes Jev at $0.042 per 1M input tokens (as in the report); CPU work is $0; T4 at $0.50/h on an HF endpoint.
# expected_gain and p_success are the registrant's judgement, not the report's. Rank in the report = id number.
# (id, family, title, point, hypothesis, prediction, falsifier, models_data, compute, cost_usd, free_cached,
#  literature, design, gain, p)
MECH = [
 ("M01", "mechanism", "Tempered product of experts and kernel fit on cached outputs", "post_hoc",
  "Jev's prompt computes an adaptive prior x similarity-weighted evidence; the fixed product's intent-set gap is a prior veto",
  "Fitted exponent on bare Jev falls towards 0 on intent sets and stays near 1 on topical sets; the tempered pool ties the prompt on both; similarity-weighted label counts predict per-option log-odds better than raw counts",
  "The prompt still beats a tuned pool on intents: joint option contrast, not a prior veto, explains the gap",
  "Jev 1.13 cache: Run 1-3 items (Banking77, CLINC150, tweets, CFPB, ToxicChat, MASSIVE, MetaTool, LEDGAR) at 5, 20, 100 per class",
  "CPU minutes; 0 new tokens", 0.0, "yes",
  "Hinton 2002 (doi:10.1162/089976602760128018); Kittler 1998; Han 2305.12766",
  "Cross-fitted fit of log P = a*log bare + b*log vote + c*log classifier; regress per-option log-odds on similarity-weighted label counts plus a per-option bare intercept",
  5, 0.8),
 ("M02", "mechanism", "Margin test for label-irrelevant wrappers", "post_hoc",
  "Wrappers add only zero-mean noise (epsilon) to the logits",
  "Accuracy flips occur almost only where the bare top-two margin < |delta gold log-prob|; flip rate follows the share of low-margin items, not the wrapper type",
  "Flips on high-margin items: wrappers carry systematic signal",
  "Jev 1.13 cache: phrasing arms T6, T8, H1, D.1",
  "minutes; 0 new tokens", 0.0, "yes",
  "Sclar 2310.11324",
  "Per item: bare top-two log-margin m and wrapper-induced delta gold log-prob; flip rate by m bin and by wrapper",
  4, 0.8),
 ("M03", "mechanism", "Prior headroom and double counting of stated shares", "instructions+post_hoc",
  "Stated shares add only what Jev's implicit prior lacks; post hoc Bayes is the exact route",
  "Gain rises with KL(true shares || mean bare prediction); loss rises with sum|log(stated/true)|; stated + post hoc is no better than post hoc alone; label-free EM recovers most of the gain",
  "Stated shares beat oracle post hoc: the prompt carries more than a prior",
  "Jev 1.13; 3 datasets x 400-600 items; post hoc, EM (Saerens) and BBSE (Lipton) on the cache; new arms: mild permutation, full shuffle, tempered shares, stated + post hoc",
  "about 13.5M tokens", 0.65, "partly (post hoc, EM and BBSE on the cache are free; new stated arms cost tokens)",
  "Saerens 2002; Lipton 1802.03916; Iqbal 2610.26325",
  "Post hoc, EM and BBSE on the cache first; then the stated arms, paired on the same items. Report cost $0.65 kept although 13.5M tokens x $0.042/M is $0.57",
  4, 0.7),
 ("M04", "mechanism", "Wrapper versus content contrast (rule wrapper, implying sibling)", "instructions",
  "Invariance holds for label-irrelevant wrappers only; packed-question isolation is architectural",
  "Label-irrelevant wrappers stay within +-2 points; a rule-changing wrapper ('treat ambiguous cases as highest priority') moves accuracy and class shares well beyond that; a sibling question implying a label leaves the main answer unchanged within the A/A floor",
  "The implying sibling shifts the main answer: isolation is learned, not built in",
  "Jev 1.13; 2 datasets x 400 items x 6 arms x 2 paraphrases (3 paraphrases each of wrapper, rule wrapper, implying sibling)",
  "about 6.7M tokens", 0.28, "no",
  "TypedBench 2610.11392; Rajput 2610.16655",
  "Paired arms against bare; TOST at +-2 for wrappers; directional for the rule wrapper; equivalence to the A/A floor for the sibling",
  4, 0.7),
 ("M05", "mechanism", "Dilution and near-duplicate sweep (kernel weight vs count)", "embedded_examples",
  "Wrong-label cost follows kernel weight, not a count; accuracy is a threshold on a gold-vs-rival logit margin",
  "Cost per relabel scales about as 1/k for k = 3, 6, 12 shown neighbours; gold log-prob falls in roughly even steps while accuracy falls convexly; the planted-item drop rises steeply near duplicates (cosine 0.6-1.0) and shrinks with k",
  "Flat cost across k: a count rule, not kernel weights",
  "Jev 1.13; Banking77-20 and CLINC150 x 400 items x 17 arms (k x 0-3 relabels; planted item by cosine bin); first a free refit of Run 3 H2 in gold log-prob on the cache",
  "about 12M tokens", 0.52, "partly (the H2 log-prob refit is free on the cache)",
  "Lyu 2212.09865; Yoo 2205.12685; Han 2305.12766; Halawi 2307.09476",
  "Dose-response per k; regress loss on summed similarity of relabelled items vs count",
  4, 0.6),
 ("M06", "mechanism", "Definitions boundary (examples-only, swapped definitions, loaded names, option count)", "option_descriptions",
  "Definitions fill empty anchors but do not overwrite loaded names; examples alone can teach mappings to cryptic ids",
  "Examples alone recover much of the cryptic-id rescue; swapped definitions are followed with neutral ids and resisted with loaded names; the rescue degrades from 10 to 25, 50, 77 options",
  "Examples-only does nothing: Jev cannot learn mappings for empty anchors",
  "Jev 1.13; Banking77 x 400 items (cryptic ids + examples, no definitions; swapped definitions; misleading names as in Sun et al.; ids + definitions at 10/25/50/77 options)",
  "about 10M tokens", 0.50, "no",
  "Sun 2609.26758; Wei 2303.03846; Walshe 2501.12332",
  "Paired arms on the same 400 items; option-count subsamples drawn once. Report gives $0.40-0.60; midpoint registered",
  4, 0.6),
 ("M07", "transfer", "Transfer pilot on Kev-0.8B (byte-identical arms)", "all",
  "The phrasing and definitions effects are properties of the typed-decision interface",
  "Same signs as Jev on definitions and phrasing; wrong-label slope near zero if the decision head was never trained on in-state examples",
  "Phrasing moves Kev: Jev's invariance is not a property of the interface",
  "Kev-0.8B (github.com/jaredpalmer/kev) on CPU; 3 datasets x 120 items; arms A0-A9 (bare, persona, politeness, cryptic, cryptic + definitions, 5 retrieved/class, 1 and 3 wrong labels, stated shares, post hoc shares)",
  "0.5-2 CPU-hours", 0.0, "no ($0, new CPU compute)",
  "Kev README; Sun 2609.26758",
  "Replay the Jev request JSON against a local Kev server; paired bootstrap",
  4, 0.6),
 ("M08", "transfer", "Non-LLM controls: Laya, GLiClass, DeBERTa-v3 NLI", "option_descriptions",
  "The definitions lever exists outside LLM-style models; wrapper text is inert there too",
  "Definitions rescue cryptic ids in every family; examples help GLiClass on intents; wrapper text is inert",
  "No rescue in encoders: the lever needs an LLM backbone",
  "Laya (421M), GLiClass-instruct, DeBERTa-v3-large zero-shot; CPU; 3 datasets x 120 items; definitions arms (GLiClass also examples arms)",
  "1-3 CPU-hours", 0.0, "no ($0, new CPU compute)",
  "Sun 2609.26758; Laurer 2312.17543",
  "Relative lever effects only (Laya is weak zero-shot)",
  3, 0.6),
 ("M09", "transfer", "Scale step: 4B decision head and 7B option scorer", "embedded_examples",
  "Overriding the prior with in-context labels grows with scale",
  "Wrong-label slope and topical retrieval gain rise from 0.5B to 1.5B to 7B",
  "No rise with scale: the small-model null is about scoring, not capacity",
  "Kev-4B or OpenJev-4B plus Qwen2.5-7B option scoring, next to the existing 0.5B and 1.5B runs; 2 datasets x 120-400 items",
  "about 1 T4 GPU-hour", 0.50, "no",
  "Wei 2303.03846; Pan 2305.09731",
  "Same byte-identical arms as M07 and Appendix H; paired size contrast. Report gives $0-1 (free Colab T4 or $0.50/h HF T4); $0.50 registered",
  4, 0.5),
 ("M10", "transfer", "Small-model diagnostics: Z-ICL copy test, truncated topical inputs, calibration", "embedded_examples",
  "Small models copy neighbours but do not learn mappings; the topical null is not a scoring artefact",
  "Copy rate well above chance even at 0.5B; topical inputs truncated to 15-20 tokens show a retrieval gain; contextual calibration or length-normalised scoring does not create a gain on full-length topical text",
  "A gain appears only after calibration: the null was a scoring artefact",
  "Qwen2.5-0.5B and 1.5B on CPU (existing venv_llm harness)",
  "2-5 CPU-hours", 0.0, "no ($0, new CPU compute)",
  "Lyu 2212.09865; Zhao 2102.09690; Holtzman 2104.08315",
  "Identical query planted with correct vs wrong label; truncation arm; content-free calibration",
  3, 0.6),
 ("M11", "defense", "Pool defences against the near-duplicate failure", "embedded_examples",
  "Near-duplicate damage concentrates in the top-weight retrieved item",
  "Leave-one-out label consistency among the top-k, or a 0.95 similarity cap / one example per near-duplicate cluster, recovers most of the 92 -> 74 loss at a small clean-data cost",
  "No recovery: damage is not concentrated in the top-weight item",
  "Jev 1.13; 2 datasets x 400 items x 4 arms",
  "about 2.9M tokens", 0.12, "no",
  "PoisonedRAG 2402.07867; Lyu 2212.09865",
  "Clean and poisoned pools; defences applied before the request is built",
  3, 0.6),
 ("M12", "mechanism", "Crossover sweep: prompt vs tempered pool vs SetFit by label budget", "embedded_examples",
  "The prompt is prior x evidence; local experts catch up as labels grow, later on intents",
  "Topical sets cross near 100 per class; intent sets cross later or never for the untempered product, and earlier for the tempered pool",
  "Crossover order reversed: the prior-shrinkage reading fails",
  "Jev cache plus new low-n pools at 5, 10, 20, 50, 100, 200 per class",
  "about 20M tokens", 0.85, "partly (budgets already cached are free)",
  "Le Scao & Rush 2103.08493; Bertsch 2405.00200; Pecher 2402.12819",
  "Same items across budgets; tempered pool fitted as in M01",
  3, 0.6),
]


def register_mech() -> None:
    old = load()
    for (id_, fam, title, pt, hyp, pred, fals, md, comp, cost, free, lit, des, gain, p) in MECH:
        assert id_ not in old or old[id_].get("source") == "mech_report", f"{id_} already used by another source"
        upsert(id_, source="mech_report", family=fam, title=title, injection_point=pt, hypothesis=hyp,
               motivation="reports/Why decision model levers work.md, ranked experiment " + str(int(id_[1:])) +
                          "; paper_v10 Section 6",
               literature=lit, design=des, cost_usd=cost, expected_gain=gain, p_success=p, status="backlog",
               result="", prediction=pred, falsifier=fals, models_data=md, compute=comp, free_cached=free)
    print(f"{len(MECH)} M-series rows upserted; {len(load())} experiments in {CSV}")


def show(n: int = 15) -> None:
    rows = [r for r in load().values() if r["status"] in ("queued", "backlog")]
    rows.sort(key=lambda r: -float(r["priority"]))
    for r in rows[:n]:
        print(f"{r['priority']:>7}  {r['id']:<4} {r['status']:<8} ${float(r['cost_usd']):<5.2f} {r['title']}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "show"
    if cmd == "init":
        init()
    elif cmd == "mech":
        register_mech()
    else:
        show(int(sys.argv[2]) if len(sys.argv) > 2 else 15)
