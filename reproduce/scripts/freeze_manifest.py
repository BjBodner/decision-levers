"""Freeze manifest for the pre-registered confirmatory (Gate) run. No API call, no label access.

    python scripts/freeze_manifest.py                 # hash the frozen files, write registry/freeze/manifest_<UTC>.json
    python scripts/freeze_manifest.py --verify        # recompute and compare with the LATEST manifest (exit 1 on any change)
    python scripts/freeze_manifest.py --verify PATH   # ... with a given manifest

Frozen set (SHA-256 of the raw bytes):
  * reports/preregistration.md
  * every file under registry/ except registry/freeze/manifest_*.json (so registry/freeze/gate_items.json IS frozen)
  * the Gate code: src/jev_prompt_lab/datasets/gate.py, src/jev_prompt_lab/stages/gate.py, this script, tests/test_gate.py
  * every module the Gate requests and analysis are built from (request builders, transforms, runner, cache, backends,
    dataset builders)
A file that is added to registry/, removed, or changed makes --verify fail; stages/gate.py refuses --live / --analyze then.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FREEZE_DIR = ROOT / "registry" / "freeze"
SRC = "src/jev_prompt_lab"

CODE_FILES = [
    "reports/preregistration.md",
    f"{SRC}/datasets/gate.py", f"{SRC}/stages/gate.py", "scripts/freeze_manifest.py", "tests/test_gate.py",
    # request builders used by the Gate arms (byte-for-byte the dev builders)
    f"{SRC}/stages/prodtransfer.py", f"{SRC}/stages/r8_retrieval.py", f"{SRC}/stages/r8_mechanism.py",
    f"{SRC}/stages/round7.py", f"{SRC}/stages/newdata.py", f"{SRC}/stages/nullcal.py", f"{SRC}/stages/s0_smoke.py",
    f"{SRC}/stages/__init__.py",
    # engine, wire format, cache keys, budget, backends
    f"{SRC}/screen.py", f"{SRC}/runner.py", f"{SRC}/cache.py", f"{SRC}/budget.py", f"{SRC}/config.py", f"{SRC}/types.py",
    f"{SRC}/__init__.py", f"{SRC}/transforms/__init__.py", f"{SRC}/transforms/core.py",
    f"{SRC}/backends/__init__.py", f"{SRC}/backends/base.py", f"{SRC}/backends/typesafe.py", f"{SRC}/backends/mock.py",
    f"{SRC}/backends/laya.py", f"{SRC}/backends/openai_compat.py", f"{SRC}/backends/perplexity.py",
    # dataset builders (dev pools, option names, paraphrases, reserved holdouts)
    f"{SRC}/datasets/__init__.py", f"{SRC}/datasets/base.py", f"{SRC}/datasets/prod.py", f"{SRC}/datasets/prod_ext.py",
    f"{SRC}/datasets/public.py",
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def frozen_paths(root: Path = ROOT, code_files: list[str] | None = None) -> list[str]:
    """Relative POSIX paths of every frozen file that exists now (registry/ is walked)."""
    out = set(code_files if code_files is not None else CODE_FILES)
    reg = root / "registry"
    if reg.exists():
        for p in reg.rglob("*"):
            if not p.is_file():
                continue
            rel = p.relative_to(root).as_posix()
            if rel.startswith("registry/freeze/manifest_") and rel.endswith(".json"):
                continue
            out.add(rel)
    return sorted(out)


def compute(root: Path = ROOT, code_files: list[str] | None = None) -> dict[str, str | None]:
    """relpath -> sha256 (None when a listed code file is missing)."""
    return {rel: (sha256_file(root / rel) if (root / rel).is_file() else None) for rel in frozen_paths(root, code_files)}


def aggregate(files: dict[str, str | None]) -> str:
    return hashlib.sha256("\n".join(f"{k}\t{v}" for k, v in sorted(files.items())).encode("utf-8")).hexdigest()


def _env() -> dict:
    env = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("numpy", "scipy", "sklearn", "pandas", "datasets", "fastembed", "httpx"):
        try:
            m = __import__(mod)
            env[mod] = getattr(m, "__version__", "?")
        except Exception:  # noqa: BLE001
            env[mod] = None
    return env


def write(root: Path = ROOT, code_files: list[str] | None = None, out_dir: Path | None = None, note: str = "") -> Path:
    files = compute(root, code_files)
    missing = [k for k, v in files.items() if v is None]
    if missing:
        raise SystemExit(f"cannot freeze: missing files {missing}")
    ts = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    man = {"schema": 1, "created_utc": ts, "purpose": "pre-registered confirmatory (Gate) run; see reports/preregistration.md",
           "files": files, "n_files": len(files), "aggregate_sha256": aggregate(files), "env": _env(), "note": note,
           "rules": "--verify recomputes every hash; any added, removed or changed frozen file is a failure"}
    d = out_dir or (root / "registry" / "freeze")
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"manifest_{ts}.json"
    path.write_text(json.dumps(man, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return path


def latest(freeze_dir: Path = FREEZE_DIR) -> Path | None:
    ms = sorted(freeze_dir.glob("manifest_*.json")) if freeze_dir.exists() else []
    return ms[-1] if ms else None


def verify(path: Path | str | None = None, root: Path = ROOT) -> tuple[bool, list[str], dict]:
    """(ok, problems, manifest). Problems list every changed, missing or added frozen file."""
    p = Path(path) if path else latest(root / "registry" / "freeze")
    if p is None or not Path(p).exists():
        return False, ["no freeze manifest found (run scripts/freeze_manifest.py after the pre-registration is final)"], {}
    man = json.loads(Path(p).read_text(encoding="utf-8"))
    frozen = man.get("files", {})
    now = compute(root, [k for k in frozen if not k.startswith("registry/")])
    probs = []
    for k, v in sorted(frozen.items()):
        cur = now.get(k)
        if cur is None:
            probs.append(f"missing: {k}")
        elif cur != v:
            probs.append(f"changed: {k}")
    for k in sorted(set(now) - set(frozen)):
        probs.append(f"added: {k}")
    if aggregate(frozen) != man.get("aggregate_sha256"):
        probs.append("manifest aggregate hash does not match its own file list (manifest edited)")
    return not probs, probs, {**man, "_path": str(p)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--verify", nargs="?", const="", default=None, metavar="MANIFEST",
                    help="verify against MANIFEST (default: the latest registry/freeze/manifest_*.json)")
    ap.add_argument("--note", default="", help="free-text note stored in a new manifest")
    a = ap.parse_args(argv)
    if a.verify is not None:
        ok, probs, man = verify(a.verify or None)
        print(f"manifest {man.get('_path', '-')}: {'OK' if ok else 'FAILED'} ({man.get('n_files', 0)} files, "
              f"aggregate {man.get('aggregate_sha256', '-')})")
        for pr in probs:
            print("  " + pr)
        return 0 if ok else 1
    path = write(note=a.note)
    man = json.loads(path.read_text(encoding="utf-8"))
    print(f"wrote {path.relative_to(ROOT).as_posix()}  files={man['n_files']}  aggregate_sha256={man['aggregate_sha256']}")
    print(f"manifest file sha256={sha256_file(path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
