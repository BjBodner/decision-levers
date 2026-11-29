"""Score exported Jev requests with an open-weight instruct LLM by option log-probabilities (CPU only).

For each request: render a chat prompt (text, question, option list with any descriptions/examples), run the prompt
once, then score every option as the assistant's full answer: log P(name tokens + <|im_end|> | prompt), summed over
tokens ("sum") and divided by the token count ("mean", length-normalised). A softmax over options gives the probability
vector. Results are appended to a JSONL checkpoint, one line per request, so a crash loses at most one request.

Run with the SEPARATE venv:
    C:/Users/user/.jev-prompt-lab/venv_llm/Scripts/python.exe experiments/llm_replication/llm_score.py \
        --model Qwen/Qwen2.5-0.5B-Instruct --dataset b77_20 --threads 8
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPORT = HERE / "export"
SCORES = HERE / "scores"
SYSTEM = "You are a helpful assistant."
TAIL = "Answer with the name of exactly one option from the list, written exactly as shown, and nothing else."


def fmt_desc(d) -> str:
    if d is None:
        return ""
    if isinstance(d, dict):
        return " ".join(f"{k}: {v}" for k, v in d.items())
    return str(d)


def render(rq: dict) -> str:
    lines = ["Text:", str(rq["state"]), "", f"Question: {rq['instructions']}", "", "Options:"]
    for name, desc in rq["criteria"]:
        s = fmt_desc(desc)
        lines.append(f"- {name}: {s}" if s else f"- {name}")
    lines += ["", TAIL]
    return "\n".join(lines)


def short(model: str) -> str:
    return model.split("/")[-1].replace("Qwen2.5-", "q").replace("-Instruct", "").lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--arms", default="", help="comma list of arm names (default: all arms in the export)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="score at most this many new requests (benchmarking)")
    ap.add_argument("--items", type=int, default=0, help="use only the first N items of each arm (0 = all)")
    ap.add_argument("--verify", type=int, default=0, help="re-score N stored requests and report the max difference")
    ap.add_argument("--no-reuse", action="store_true", help="disable prefix KV reuse")
    ap.add_argument("--anchors", type=int, default=2, help="number of recent prompt caches kept for prefix reuse")
    ap.add_argument("--dtype", default="float32", choices=["float32", "fp32up", "bfloat16", "int8dyn"],
                    help="fp32up = decoder Linear weights kept in their stored bf16 and upcast to fp32 at every call, all "
                         "other parameters and all activations in fp32: the same numbers as float32 (the checkpoint is "
                         "bf16) at about half the RAM; writes the float32 checkpoint file. int8dyn = torch dynamic int8 "
                         "quantization (rejected: argmax agreement with fp32 3/12).")
    a = ap.parse_args()

    import torch
    torch.set_num_threads(a.threads)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ex = json.loads((EXPORT / f"{a.dataset}.json").read_text(encoding="utf-8"))
    arms = [x for x in a.arms.split(",") if x] or list(ex["arms"])
    need: list[str] = []
    seen_need: set = set()
    n_items = max(len(ex["arms"][arm]["rows"]) for arm in arms)
    if a.items:
        n_items = min(n_items, a.items)
    for i in range(n_items):                     # item-major, so requests of one item are adjacent (prefix KV reuse)
        for arm in arms:
            rows = ex["arms"][arm]["rows"]
            if i >= len(rows):
                continue
            for h in (rows[i]["c"], rows[i]["t"]):
                if h not in seen_need:
                    seen_need.add(h)
                    need.append(h)
    SCORES.mkdir(parents=True, exist_ok=True)
    out = SCORES / f"{short(a.model)}{'' if a.dtype in ('float32', 'fp32up') else '-' + a.dtype}__{a.dataset}.jsonl"
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["h"])
            except Exception:
                pass
    todo = [h for h in need if h not in done]
    stored = {}
    if a.verify:                                 # re-score already-scored requests and compare (prefix-reuse check)
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            stored[r["h"]] = r
        todo = [h for h in need if h in stored][: a.verify]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{a.dataset} {a.model}: {len(need)} requests needed, {len(done)} done, {len(todo)} to score; threads {a.threads}", flush=True)
    if not todo:
        return

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(a.model, trust_remote_code=False, use_safetensors=True,
                                                 dtype=torch.bfloat16 if a.dtype in ("bfloat16", "fp32up") else torch.float32)
    if a.dtype == "fp32up":
        import torch.nn.functional as F
        for name, mod in model.named_modules():
            if isinstance(mod, torch.nn.Linear) and name.startswith("model.layers"):
                def fwd(x, mod=mod):
                    return F.linear(x, mod.weight.float(), None if mod.bias is None else mod.bias.float())
                mod.forward = fwd
            else:
                for _, p in mod.named_parameters(recurse=False):
                    p.data = p.data.float()
                for bn, buf in list(mod.named_buffers(recurse=False)):
                    if buf.is_floating_point():
                        setattr(mod, bn, buf.float())
    if a.dtype == "int8dyn":
        model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        import gc
        gc.collect()
    model.eval()
    end_id = tok.convert_tokens_to_ids("<|im_end|>")
    opt_cache: dict[str, list[int]] = {}

    def opt_ids(name: str) -> list[int]:
        if name not in opt_cache:
            opt_cache[name] = tok.encode(name, add_special_tokens=False) + [end_id]
        return opt_cache[name]

    import copy
    anchors: list = []                           # (ids, cache) of recent prompts; a new prompt reuses the longest common prefix
    MIN_REUSE = 16

    def prefill(ids):
        """KV cache + last-position logits for `ids`, reusing a cached prefix when one matches (exact same tokens, so
        the result equals a full forward pass up to float rounding)."""
        best, blen, alen = None, 0, 0
        if not a.no_reuse:
            for aid, acache in anchors:
                n = 0
                m = min(len(aid), len(ids) - 1)
                while n < m and aid[n] == ids[n]:
                    n += 1
                if n > blen:
                    best, blen, alen = acache, n, len(aid)
        if best is not None and blen >= MIN_REUSE:
            c = copy.deepcopy(best)
            c.crop(blen - alen)                  # transformers 5: a negative value removes that many trailing tokens
            o = model(input_ids=torch.tensor([ids[blen:]]), past_key_values=c, use_cache=True, logits_to_keep=1)
            new = len(ids) - blen
        else:
            o = model(input_ids=torch.tensor([ids]), use_cache=True, logits_to_keep=1)
            new = len(ids)
        if not a.no_reuse:
            anchors.append((ids, copy.deepcopy(o.past_key_values)))
            del anchors[:-a.anchors]
        return o, new

    t0 = time.time()
    ntok_total = 0
    ntok_new = 0
    maxdiff = 0.0
    f = open(os.devnull, "w", encoding="utf-8") if a.verify else out.open("a", encoding="utf-8")
    with f, torch.inference_mode():
        for k, h in enumerate(todo):
            rq = ex["requests"][h]
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": render(rq)}]
            ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=False)
            if isinstance(ids, dict) or hasattr(ids, "keys"):
                ids = ids["input_ids"]
            ids = list(ids)
            T = len(ids)
            names = [c[0] for c in rq["criteria"]]
            seqs = [opt_ids(n) for n in names]
            o, new = prefill(ids)                  # LM head on the last position only
            ntok_new += new
            first_lp = torch.log_softmax(o.logits[0, -1].float(), -1)
            cache = o.past_key_values
            K, L = len(seqs), max(len(s) for s in seqs)
            lp_sum = [float(first_lp[s[0]]) for s in seqs]
            if L > 1:
                cache.batch_repeat_interleave(K)
                inp = torch.full((K, L - 1), end_id, dtype=torch.long)
                att = torch.zeros((K, T + L - 1), dtype=torch.long)
                att[:, :T] = 1
                for j, s in enumerate(seqs):
                    inp[j, : len(s) - 1] = torch.tensor(s[:-1])
                    att[j, T: T + len(s) - 1] = 1
                pos = torch.arange(T, T + L - 1).unsqueeze(0).expand(K, -1)
                o2 = model(input_ids=inp, attention_mask=att, position_ids=pos, past_key_values=cache, use_cache=True)
                lps = torch.log_softmax(o2.logits.float(), -1)
                for j, s in enumerate(seqs):
                    for q in range(1, len(s)):
                        lp_sum[j] += float(lps[j, q - 1, s[q]])
            lp_mean = [v / len(s) for v, s in zip(lp_sum, seqs)]
            rec = {"h": h, "T": T, "names": names, "ntok": [len(s) for s in seqs],
                   "lp_sum": [round(v, 5) for v in lp_sum], "lp_mean": [round(v, 5) for v in lp_mean]}
            if a.verify:
                d = max(abs(x - y) for x, y in zip(rec["lp_sum"], stored[h]["lp_sum"]))
                maxdiff = max(maxdiff, d)
                print(f"  verify {h} T={T} new={new} maxdiff {d:.5f}", flush=True)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            ntok_total += T
            if (k + 1) % 25 == 0 or k + 1 == len(todo):
                el = time.time() - t0
                print(f"  {k + 1}/{len(todo)}  {el:.0f}s  {el / (k + 1):.2f}s/req  {ntok_total / el:.0f} prompt tok/s "
                      f"(computed {ntok_new / max(ntok_total, 1):.0%} of tokens)  "
                      f"ETA {el / (k + 1) * (len(todo) - k - 1) / 60:.1f} min", flush=True)
    if a.verify:
        print(f"VERIFY max |d lp_sum| = {maxdiff:.5f} over {len(todo)} requests", flush=True)
    print(f"done {a.dataset} {a.model} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    main()
