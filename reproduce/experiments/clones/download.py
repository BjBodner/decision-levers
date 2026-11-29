"""Download the clone weights at pinned revisions (data files only: no .py, no custom code is ever fetched).

    C:/Users/user/.jev-prompt-lab/venv_llm/Scripts/python.exe -I experiments/clones/download.py kev laya [openjev]

HF_TOKEN is read from the project .env (never printed). All repos are Apache-2.0 (checked from the Hub card metadata
before downloading; see reports/audit_notes/round14/open_clones_pilot.md).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

PINS = {
    # repo, revision, allow_patterns
    "kev": [("jaredpalmer/kev-0.8b", "bf75a6a8848ea6960ff2ed108d9ed44c2941174f",
             ["adapter_config.json", "adapter_model.safetensors", "head.pt", "*.json", "README.md"]),
            ("Qwen/Qwen3.5-0.8B-Base", "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68",
             ["config.json", "*.safetensors", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json",
              "vocab.json", "merges.txt", "LICENSE"])],
    "laya": [("convaiinnovations/laya", "85cc74ddae6109077ebe2853a9b3077fb6606a78",
              ["model.safetensors", "rl_agent_config.json", "encoder/config.json", "tokenizer/*", "README.md"])],
    "openjev": [("alanhuangya/OpenJev-1.7B", "7418ae8b6e3b6a6507a8a58729ae491cd1c732d9",
                 ["config.json", "model.safetensors", "head.safetensors", "wev.json", "tokenizer.json",
                  "tokenizer_config.json", "vocab.json", "merges.txt", "added_tokens.json", "special_tokens_map.json",
                  "README.md"])],
}


def token():
    p = ROOT / ".env"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.startswith("HF_TOKEN=") and line.split("=", 1)[1].strip():
                return line.split("=", 1)[1].strip()
    return None


def main():
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from huggingface_hub import snapshot_download
    tok = token()
    for key in sys.argv[1:]:
        for repo, rev, pats in PINS[key]:
            p = snapshot_download(repo, revision=rev, allow_patterns=pats, token=tok)
            bad = [f.name for f in Path(p).rglob("*.py")]
            if bad:   # only ever read as text for the audit (fetched separately); never imported or executed
                print(f"  note: {repo} snapshot holds code files fetched earlier for reading only: {bad}", flush=True)
            print(key, repo, rev, "->", p, flush=True)


if __name__ == "__main__":
    main()
