"""Score the exported Jev requests with Laya (convaiinnovations/laya, English base checkpoint) on CPU, in-process.

No downloaded code is executed (neither the `laya` pip package nor the rl_common.py / rl_agent_api.py shipped in the
HF repo). The functions below re-implement, line for line, rl_common.py @ HF revision 85cc74dd:
  render_options, build_sequence  "[CLS] choice question: <instructions> [SEP] ([MASK] option)* [SEP] state [SEP]",
                                  each option capped at 48 tokens; if fewer than 16 tokens of the 192-token option
                                  budget remain, every option is cut to max(4, (192 - 16) // K) tokens; the
                                  instructions get max(8, remaining budget) tokens; the state fills up to max_len=512
  DecisionModel                   ModernBERT-large encoder + type embedding + 2-layer TransformerEncoder head + scorer
                                  MLP at each option's [MASK] marker (act head kept only so the state dict loads strict)
and rl_agent_api.RLAgent.system_one (no autocast on CPU = fp32; temperature = temperature_by_options[bucket]).
The encoder is built with transformers' native ModernBertModel from encoder/config.json (trust_remote_code=False) and
the weights come from model.safetensors (load_state_dict strict=True).

--budget shipped   max_len 512, head_max_len 192 (primary; what laya-serve would do)
--budget extended  max_len 2048, head_max_len 1792, 256 tokens per option (EXPLORATORY; off the trained distribution)

Every record logs the truncation that happened, and the sha1 of the token sequence, so an arm whose treatment and
control collapse to the same tokens is detected (its effect is zero by construction, not by invariance).

    C:/Users/user/.jev-prompt-lab/venv_llm/Scripts/python.exe experiments/clones/score_laya.py --dataset b77_20
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as CM  # noqa: E402

HF = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))
REPO, REV = "convaiinnovations/laya", "85cc74ddae6109077ebe2853a9b3077fb6606a78"
BUDGETS = {"shipped": (512, 192, 48), "extended": (2048, 1792, 256)}


def render_options(crit: dict) -> list[str]:
    return [k if not v else "%s: %s" % (k, v) for k, v in crit.items()]


def build_sequence(tok, state, ins, crit, max_len, head_max_len, opt_cap):
    """rl_common.build_sequence for a choice question (option_order None, truncate_left False) + truncation log."""
    mask_tok = tok.mask_token
    opts = render_options(crit)
    ins = str(ins).replace(mask_tok, " ")
    head_full = tok("%s question: %s" % ("choice", ins), add_special_tokens=False)["input_ids"]
    opt_full = [[tok.mask_token_id] + tok(" " + o.replace(mask_tok, " "), add_special_tokens=False)["input_ids"] for o in opts]
    opt_ids = [o[: 1 + opt_cap] for o in opt_full]
    opt_budget = head_max_len - sum(len(o) for o in opt_ids)
    shrunk = False
    if opt_budget < 16:
        per = max(4, (head_max_len - 16) // max(1, len(opt_ids)))
        opt_ids = [o[:per] for o in opt_ids]
        opt_budget = head_max_len - sum(len(o) for o in opt_ids)
        shrunk = True
    head_ids = head_full[: max(8, opt_budget)]
    ids = [tok.cls_token_id] + head_ids + [tok.sep_token_id]
    markers = []
    for o in opt_ids:
        markers.append(len(ids))
        ids.extend(o)
    ids.append(tok.sep_token_id)
    room = max(0, max_len - len(ids) - 1)
    st_full = tok(str(state).replace(mask_tok, " "), add_special_tokens=False)["input_ids"]
    st = st_full[:room]
    ids = ids + st + [tok.sep_token_id]
    log = {"opt_tok_full": sum(len(o) for o in opt_full), "opt_tok_kept": sum(len(o) for o in opt_ids),
           "opts_cut": sum(len(a) != len(b) for a, b in zip(opt_full, opt_ids)), "shrunk": shrunk,
           "ins_tok_full": len(head_full), "ins_tok_kept": len(head_ids), "state_tok_full": len(st_full),
           "state_tok_kept": len(st), "seq_cut": len(ids) > max_len}
    return ids[:max_len], [m for m in markers if m < max_len], log


def build_model(torch, enc_dir: Path):
    import torch.nn as nn
    from transformers import AutoConfig, AutoModel

    class DecisionModel(nn.Module):
        def __init__(self, encoder, head_layers=2, n_act=2, dropout=0.1):
            super().__init__()
            self.encoder = encoder
            d = encoder.config.hidden_size
            layer = nn.TransformerEncoderLayer(d, max(1, d // 64), 4 * d, dropout, batch_first=True, norm_first=True)
            self.head = nn.TransformerEncoder(layer, head_layers, enable_nested_tensor=False) if head_layers > 0 else None
            self.type_emb = nn.Embedding(3, d)
            self.scorer = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
            self.act_head = nn.Sequential(nn.Linear(d + 4, 256), nn.GELU(), nn.Linear(256, n_act))
            self.register_buffer("temperature", torch.ones(3))

        def forward(self, input_ids, attention_mask, marker_pos, marker_mask, qtype):
            h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            h = h + self.type_emb(qtype)[:, None, :]
            pad = ~attention_mask.bool()
            for layer in self.head.layers:
                h = layer(h, src_key_padding_mask=pad)
            idx = marker_pos.clamp(min=0)[:, :, None].expand(-1, -1, h.size(-1))
            logits = self.scorer(torch.gather(h, 1, idx)).squeeze(-1).float()
            return logits.masked_fill(~marker_mask, -1e4)

    ecfg = AutoConfig.from_pretrained(enc_dir, trust_remote_code=False)
    enc = AutoModel.from_config(ecfg, attn_implementation="sdpa")
    return DecisionModel(enc, 2, 2)


def temp_bucket(k: int) -> str:
    return "choice:" + ("2" if k <= 2 else "3-5" if k <= 5 else "6-10" if k <= 10 else "11+")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--budget", choices=list(BUDGETS), default="shipped")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--items", type=int, default=CM.N_ITEMS)
    a = ap.parse_args()
    assert a.threads <= 4
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = str(a.threads)
    import torch
    from safetensors.torch import load_file
    from transformers import AutoTokenizer
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)

    run = HF / ("models--" + REPO.replace("/", "--")) / "snapshots" / REV
    cfg = json.loads((run / "rl_agent_config.json").read_text())
    max_len, head_max_len, opt_cap = BUDGETS[a.budget]
    assert a.budget != "shipped" or (cfg["max_len"], cfg["head_max_len"]) == (max_len, head_max_len)
    d = CM.load(a.dataset, a.items)
    need = CM.needed(d)
    CM.SCORES.mkdir(parents=True, exist_ok=True)
    name = "laya" if a.budget == "shipped" else "laya-ext"
    out = CM.SCORES / f"{name}__{a.dataset}.jsonl"
    done = CM.done_hashes(out)
    todo = [h for h in need if h not in done][: a.limit or None]
    print(f"{name} {a.dataset}: {len(need)} needed, {len(done)} done, {len(todo)} to score; threads {a.threads}", flush=True)
    if not todo:
        return
    t_load = time.time()
    tok = AutoTokenizer.from_pretrained(run / "tokenizer", trust_remote_code=False)
    model = build_model(torch, run / "encoder")
    sd = load_file(run / "model.safetensors")
    model.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
    model.eval()
    tb = cfg.get("temperature_by_options", {})
    info = {"repo": REPO, "rev": REV, "budget": a.budget, "max_len": max_len, "head_max_len": head_max_len, "opt_cap": opt_cap,
            "temperature_by_options": tb, "load_s": round(time.time() - t_load, 1), "threads": a.threads,
            "params": sum(p.numel() for p in model.parameters())}
    (CM.SCORES / f"{name}__load.json").write_text(json.dumps(info, indent=1))
    print("loaded", json.dumps(info), flush=True)
    t0, tot_cpu = time.time(), 0.0
    with out.open("a", encoding="utf-8") as f, torch.inference_mode():
        for k, h in enumerate(todo):
            rq = d["requests"][h]
            crit = {n: v for n, v in rq["criteria"]}
            c0, w0 = time.process_time(), time.perf_counter()
            ids, markers, log = build_sequence(tok, rq["state"], rq["instructions"], crit, max_len, head_max_len, opt_cap)
            K = len(crit)
            if len(markers) != K:
                rec = {"h": h, "error": f"options do not fit: {len(markers)}/{K} markers", **log}
            else:
                x = torch.tensor([ids]); att = torch.ones_like(x)
                z = model(x, att, torch.tensor([markers]), torch.ones((1, K), dtype=torch.bool), torch.tensor([0]))[0]
                cpu, wall = time.process_time() - c0, time.perf_counter() - w0
                tot_cpu += cpu
                rec = {"h": h, "names": list(crit), "z": [round(float(v), 5) for v in z], "T": float(tb.get(temp_bucket(K), cfg["temperature"][0])),
                       "ntok": len(ids), "tok_sha1": hashlib.sha1(json.dumps(ids).encode()).hexdigest()[:16],
                       "cpu_s": round(cpu, 3), "wall_s": round(wall, 3), **log}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
            if (k + 1) % 50 == 0 or k + 1 == len(todo):
                el = time.time() - t0
                print(f"  {k + 1}/{len(todo)} {el:.0f}s wall, {el / (k + 1):.2f}s/req, {tot_cpu / (k + 1):.2f} CPU-s/req, "
                      f"ETA {el / (k + 1) * (len(todo) - k - 1) / 60:.1f} min", flush=True)
    print(f"done {name} {a.dataset} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    main()
