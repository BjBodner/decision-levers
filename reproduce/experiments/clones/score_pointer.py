"""Score the exported Jev requests with a pointer-head decision clone (Kev-0.8B or OpenJev-1.7B) on CPU.

No downloaded code is executed. The inference path below re-implements, line for line, the official serving path of
  Kev     github.com/jaredpalmer/kev @ 2074cc44 (kev/api.py to_record/option_text/render; kev/model.py user_tokens,
          encode (option_isolation=False), PointerHead, rows form for a hybrid backbone; kev/checkpoint.py loader:
          LoRA adapter on meta.base @ meta.base_revision, merge in fp32, head temperature from head.pt)
  OpenJev github.com/alanhuangyoo/OpenJev @ da6a68fb (wev/api.py and wev/model.py, adapted from Kev: same delimiters,
          same encode, PointerHead; the HF repo ships the merged backbone as a plain Qwen3Model + head.safetensors)
Weights load through transformers with trust_remote_code=False (Qwen3_5 / Qwen3 are native architectures), the LoRA
adapter from safetensors, and head.pt with torch.load(weights_only=True) (no pickle code can run).

One request = one choice question, so the packed block-causal form and the row form coincide: a single causal sequence
  <|fim_prefix|> state <|fim_middle|> instructions (<|box_start|> option <|box_end|>)* <|fim_suffix|>
with positions 0..L-1; logits = k(h[</opt>]) . q(h[<decide>]) / sqrt(256). Raw logits are stored; the shipped
temperature is applied at analysis time (it never changes the argmax).

Memory: weights are kept in their stored bf16 and upcast to fp32 inside every Linear/Embedding call ("fp32up", as in
experiments/llm_replication/llm_score.py); every activation and every other parameter is fp32. Because the bases are
stored in bf16 this gives the fp32 numbers at about half the RAM (checked with --verify-fp32).

    C:/Users/user/.jev-prompt-lab/venv_llm/Scripts/python.exe experiments/clones/score_pointer.py --model kev --dataset b77_20
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as CM  # noqa: E402

SPECIAL = ["<|fim_prefix|>", "<|fim_middle|>", "<|box_start|>", "<|box_end|>", "<|fim_suffix|>"]
_SPECIAL_RE = re.compile(r"<\|([A-Za-z0-9_]+)\|>")
HF = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))
MODELS = {
    "kev": {"repo": "jaredpalmer/kev-0.8b", "rev": "bf75a6a8848ea6960ff2ed108d9ed44c2941174f", "name": "kev-0.8b"},
    "openjev": {"repo": "alanhuangya/OpenJev-1.7B", "rev": "7418ae8b6e3b6a6507a8a58729ae491cd1c732d9", "name": "openjev-1.7b"},
}


def snap(repo: str, rev: str) -> Path:
    p = HF / ("models--" + repo.replace("/", "--")) / "snapshots" / rev
    if not p.exists():
        raise SystemExit(f"missing snapshot {p}: run experiments/clones/download.py first")
    return p


def option_text(name: str, desc) -> str:
    return name if desc is None or desc == "" else f"{name}: {CM.render(desc)}"


def user_tokens(tok, text: str) -> list[int]:
    return tok(_SPECIAL_RE.sub(r"<¦\1¦>", text), add_special_tokens=False).input_ids


def encode(tok, rq: dict, max_state: int):
    """kev.model.encode for one question (non-strict: a state over max_state is cut, never happens here)."""
    st = user_tokens(tok, CM.render(rq["state"]))
    s_id, q_id, o_id, c_id, d_id = (tok.convert_tokens_to_ids(t) for t in SPECIAL)
    ids = [s_id] + st[: max_state - 1]
    ids += [q_id] + user_tokens(tok, CM.render(rq["instructions"]))
    ends = []
    for name, desc in rq["criteria"]:
        ids += [o_id] + user_tokens(tok, option_text(name, desc)) + [c_id]
        ends.append(len(ids) - 1)
    ids.append(d_id)
    return ids, ends, len(st) + 1 > max_state


def fp32up(torch, model, lora: dict | None = None, scale: float = 1.0):
    """Keep Linear/Embedding weights in stored bf16, upcast per call; everything else to fp32. lora: {module name: (A, B)}
    fp32 tensors, applied unmerged: y = x W^T + b + scale * (x A^T) B^T (= the fp32 merge up to float reassociation)."""
    import torch.nn.functional as F
    used = set()
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            ab = (lora or {}).get(name)
            if ab is not None:
                used.add(name)

            def fwd(x, mod=mod, ab=ab):
                y = F.linear(x, mod.weight.float(), None if mod.bias is None else mod.bias.float())
                if ab is not None:
                    y = y + scale * F.linear(F.linear(x, ab[0]), ab[1])
                return y
            mod.forward = fwd
        elif isinstance(mod, torch.nn.Embedding):
            def efwd(ids, mod=mod):
                return F.embedding(ids, mod.weight, mod.padding_idx).float()
            mod.forward = efwd
        else:
            for _, p in mod.named_parameters(recurse=False):
                p.data = p.data.float()
            for bn, buf in list(mod.named_buffers(recurse=False)):
                if buf.is_floating_point():
                    setattr(mod, bn, buf.float())
    if lora is not None:
        missing = set(lora) - used
        assert not missing, f"adapter modules not found in the backbone: {sorted(missing)[:5]}"
    return len(used)


def load(key: str, torch, dtype_mode: str):
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
    from safetensors.torch import load_file
    spec = MODELS[key]
    run = snap(spec["repo"], spec["rev"])
    store = torch.bfloat16 if dtype_mode == "fp32up" else torch.float32
    info = {"repo": spec["repo"], "rev": spec["rev"]}
    if key == "kev":
        meta = torch.load(run / "head.pt", map_location="cpu", weights_only=True)
        assert not meta.get("option_isolation") and not meta.get("special_embeddings") and meta.get("weights") in (None, "lora")
        base = snap(meta["base"], meta["base_revision"])
        tok = AutoTokenizer.from_pretrained(base, trust_remote_code=False)
        lm = AutoModelForCausalLM.from_pretrained(base, dtype=store, attn_implementation="eager", trust_remote_code=False).model
        acfg = json.loads((run / "adapter_config.json").read_text())
        assert acfg["peft_type"] == "LORA" and not acfg.get("use_dora") and not acfg.get("use_rslora") and not acfg.get("trainable_token_indices")
        sd = load_file(run / "adapter_model.safetensors")
        lora = {}
        for k, v in sd.items():
            m = re.fullmatch(r"base_model\.model\.(.+)\.lora_([AB])\.weight", k)
            assert m, k
            lora.setdefault(m.group(1), [None, None])["AB".index(m.group(2))] = v.float()
        lora = {k: tuple(v) for k, v in lora.items()}
        scale = acfg["lora_alpha"] / acfg["r"]
        if dtype_mode == "fp32up":
            n = fp32up(torch, lm, lora, scale)
        else:                                               # exact official path: fp32 merge W += scale * B A
            n = 0
            for name, mod in lm.named_modules():
                if name in lora:
                    A, B = lora[name]
                    mod.weight.data += scale * (B @ A)
                    n += 1
            assert n == len(lora)
        head_sd, T, dp = meta["head"], float(meta["temperature"]), int(meta["head_dim"])
        info.update(base=meta["base"], base_revision=meta["base_revision"], lora_modules=n, lora_scale=scale)
        max_state = 65536                                   # kev.model.SERVE_MAX_STATE
    else:
        wj = json.loads((run / "wev.json").read_text())
        assert wj["head_type"] == "pointer" and not wj.get("keep_layers")
        tok = AutoTokenizer.from_pretrained(run, trust_remote_code=False)
        lm = AutoModel.from_pretrained(run, dtype=store, attn_implementation="eager", trust_remote_code=False)
        if dtype_mode == "fp32up":
            fp32up(torch, lm)
        head_sd = load_file(run / "head.safetensors")
        head_sd = {k.removeprefix("head."): v for k, v in head_sd.items()}
        T = float(wj.get("temperature", 1.0))
        dp = int(wj["head_dim"])
        info.update(base=wj["base"], wev=wj.get("name"))
        max_state = int(wj.get("max_state", 4096))
    head = torch.nn.ModuleDict({"q": torch.nn.Linear(lm.config.hidden_size, dp), "k": torch.nn.Linear(lm.config.hidden_size, dp)})
    head.load_state_dict({k: v.float() for k, v in head_sd.items()}, strict=True)
    lm.eval(); head.eval()
    info.update(temperature=T, head_dim=dp, hidden=lm.config.hidden_size,
                hybrid="linear_attention" in set(getattr(lm.config, "layer_types", None) or []))
    return tok, lm, head, T, dp, max_state, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--items", type=int, default=CM.N_ITEMS)
    ap.add_argument("--dtype", default="fp32up", choices=["fp32up", "float32"])
    ap.add_argument("--verify-fp32", type=int, default=0, help="re-score N stored requests with --dtype float32 semantics and report max |dp|")
    a = ap.parse_args()
    assert a.threads <= 4, "the pilot is capped at 4 threads"
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = str(a.threads)
    import torch
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)

    d = CM.load(a.dataset, a.items)
    need = CM.needed(d)
    CM.SCORES.mkdir(parents=True, exist_ok=True)
    name = MODELS[a.model]["name"]
    out = CM.SCORES / f"{name}__{a.dataset}.jsonl"
    done = CM.done_hashes(out)
    stored = {}
    if a.verify_fp32:
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line); stored[r["h"]] = r
        todo = [h for h in need if h in stored][: a.verify_fp32]
        a.dtype = "float32"
    else:
        todo = [h for h in need if h not in done]
        if a.limit:
            todo = todo[: a.limit]
    print(f"{name} {a.dataset}: {len(need)} needed, {len(done)} done, {len(todo)} to score; threads {a.threads}; {a.dtype}", flush=True)
    if not todo:
        return
    t_load = time.time()
    tok, lm, head, T, dp, max_state, info = load(a.model, torch, a.dtype)
    print(f"loaded in {time.time() - t_load:.0f}s: {json.dumps(info)}", flush=True)
    (CM.SCORES / f"{name}__load.json").write_text(json.dumps({**info, "load_s": round(time.time() - t_load, 1),
                                                              "dtype_mode": a.dtype, "threads": a.threads}, indent=1))
    t0, tot_cpu = time.time(), 0.0
    f = open(os.devnull, "w", encoding="utf-8") if a.verify_fp32 else out.open("a", encoding="utf-8")
    maxdiff = 0.0
    with f, torch.inference_mode():
        for k, h in enumerate(todo):
            rq = d["requests"][h]
            c0, w0 = time.process_time(), time.perf_counter()
            ids, ends, cut = encode(tok, rq, max_state)
            x = torch.tensor([ids])
            hs = lm(input_ids=x, position_ids=torch.arange(len(ids))[None], use_cache=False).last_hidden_state[0].float()
            hd, ho = hs[len(ids) - 1], hs[torch.tensor(ends)]
            z = (head["k"](ho) @ head["q"](hd)) / (dp ** 0.5)
            cpu, wall = time.process_time() - c0, time.perf_counter() - w0
            tot_cpu += cpu
            rec = {"h": h, "names": [c[0] for c in rq["criteria"]], "z": [round(float(v), 5) for v in z], "T": T,
                   "ntok": len(ids), "state_cut": cut, "cpu_s": round(cpu, 3), "wall_s": round(wall, 3)}
            if a.verify_fp32:
                p1 = torch.softmax(torch.tensor(rec["z"]) / T, -1); p0 = torch.softmax(torch.tensor(stored[h]["z"]) / T, -1)
                dd = float((p1 - p0).abs().max()); maxdiff = max(maxdiff, dd)
                print(f"  verify {h} ntok={len(ids)} max|dp|={dd:.5f} argmax_same={int(p1.argmax()) == int(p0.argmax())}", flush=True)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
            if (k + 1) % 25 == 0 or k + 1 == len(todo):
                el = time.time() - t0
                print(f"  {k + 1}/{len(todo)} {el:.0f}s wall, {el / (k + 1):.2f}s/req wall, {tot_cpu / (k + 1):.2f} CPU-s/req, "
                      f"ETA {el / (k + 1) * (len(todo) - k - 1) / 60:.1f} min", flush=True)
    if a.verify_fp32:
        print(f"VERIFY fp32 vs fp32up: max |dp| = {maxdiff:.5f} over {len(todo)} requests", flush=True)
    print(f"done {name} {a.dataset} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    main()
