"""Freeze manifest for the Gate 2 confirmatory batch (reports/preregistration_gate2.md). No API call, no label access.

A thin wrapper around scripts/freeze_manifest.py (which stays unchanged and keeps guarding the first Gate). It hashes the
Gate's frozen set PLUS the Gate 2 files, and writes the manifest OUTSIDE registry/ so the Gate manifest still verifies.

    python scripts/freeze_manifest_gate2.py                 # write registry_post/freeze/manifest_gate2_<UTC>.json
    python scripts/freeze_manifest_gate2.py --verify        # recompute and compare with the LATEST Gate 2 manifest (exit 1 on change)
    python scripts/freeze_manifest_gate2.py --verify PATH   # ... with a given manifest

Frozen set: everything freeze_manifest.py freezes (its CODE_FILES and every file under registry/ except the Gate manifests)
and GATE2_FILES below. Any added (under registry/), removed or changed frozen file makes --verify fail; stages/gate2.py
refuses --live / --analyze then.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import freeze_manifest as FM  # noqa: E402

ROOT = FM.ROOT
SRC = FM.SRC
FREEZE_DIR = ROOT / "registry_post" / "freeze"
GATE2_FILES = [
    "reports/preregistration_gate2.md",
    f"{SRC}/datasets/gate2.py", f"{SRC}/stages/gate2.py",
    "scripts/freeze_manifest_gate2.py", "scripts/run_gate2.sh",
    "registry_post/gate2/gate2_items.json",              # the label-free fresh-item list
    "experiments/analysis_r9_baselines.py",              # lr_fit_predict (the tuned LR of G1, G4, G5), imported by stages/gate2.py
]
CODE_FILES = sorted(set(FM.CODE_FILES) | set(GATE2_FILES))


def latest(freeze_dir: Path = FREEZE_DIR) -> Path | None:
    ms = sorted(freeze_dir.glob("manifest_gate2_*.json")) if freeze_dir.exists() else []
    return ms[-1] if ms else None


def write(note: str = "") -> Path:
    files = FM.compute(ROOT, CODE_FILES)
    missing = [k for k, v in files.items() if v is None]
    if missing:
        raise SystemExit(f"cannot freeze: missing files {missing}")
    ts = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    man = {"schema": 1, "created_utc": ts, "purpose": "pre-registered confirmatory Gate 2 batch; see reports/preregistration_gate2.md",
           "files": files, "n_files": len(files), "aggregate_sha256": FM.aggregate(files), "env": FM._env(), "note": note,
           "rules": "--verify recomputes every hash; any added (registry/), removed or changed frozen file is a failure"}
    FREEZE_DIR.mkdir(parents=True, exist_ok=True)
    path = FREEZE_DIR / f"manifest_gate2_{ts}.json"
    path.write_text(json.dumps(man, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return path


def verify(path: Path | str | None = None) -> tuple[bool, list[str], dict]:
    p = Path(path) if path else latest()
    if p is None or not p.exists():
        return False, ["no Gate 2 freeze manifest found (run scripts/freeze_manifest_gate2.py when the pre-registration is final)"], {}
    return FM.verify(p, ROOT)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--verify", nargs="?", const="", default=None, metavar="MANIFEST",
                    help="verify against MANIFEST (default: the latest registry_post/freeze/manifest_gate2_*.json)")
    ap.add_argument("--note", default="", help="free-text note stored in a new manifest")
    a = ap.parse_args(argv)
    if a.verify is not None:
        ok, probs, man = verify(a.verify or None)
        print(f"Gate 2 manifest {man.get('_path', '-')}: {'OK' if ok else 'FAILED'} ({man.get('n_files', 0)} files, "
              f"aggregate {man.get('aggregate_sha256', '-')})")
        for pr in probs:
            print("  " + pr)
        return 0 if ok else 1
    path = write(note=a.note)
    man = json.loads(path.read_text(encoding="utf-8"))
    print(f"wrote {path.relative_to(ROOT).as_posix()}  files={man['n_files']}  aggregate_sha256={man['aggregate_sha256']}")
    print(f"manifest file sha256={FM.sha256_file(path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
