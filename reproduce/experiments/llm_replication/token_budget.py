"""Prompt-token budget per dataset and arm (chat template of the scorer), to plan CPU time. venv_llm."""
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm_score import EXPORT, SYSTEM, render  # noqa: E402

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
for ds in sys.argv[1:]:
    ex = json.loads((EXPORT / f"{ds}.json").read_text(encoding="utf-8"))
    T = {}
    for h, rq in ex["requests"].items():
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": render(rq)}]
        T[h] = len(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=False))
    seen = set()
    print(f"== {ds}: {len(T)} requests, {sum(T.values())} prompt tokens, mean {sum(T.values()) / len(T):.0f}, max {max(T.values())}")
    for arm, v in ex["arms"].items():
        new = {h for r in v["rows"] for h in (r["c"], r["t"])} - seen
        seen |= new
        print(f"   {arm:<30} new reqs {len(new):>4}  new tokens {sum(T[h] for h in new):>8}  mean T(t) "
              f"{sum(T[r['t']] for r in v['rows']) / len(v['rows']):.0f}")
