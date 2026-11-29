"""Freeze manifest for Run 3 (reports/preregistration_run3.md). No API call, no label access.

A thin wrapper around scripts/freeze_manifest.py and scripts/freeze_manifest_gate2.py (both unchanged, and still guarding
the first Gate and Gate 2). It hashes Gate 2's frozen set (which contains the first Gate's) PLUS the Run 3 files, and writes
the manifest OUTSIDE registry/, so the two earlier manifests still verify.

    python scripts/freeze_manifest_run3.py                 # write registry_post/freeze/manifest_run3_<UTC>.json, then fill
                                                           # the MANIFEST line of the pre-registration (see below)
    python scripts/freeze_manifest_run3.py --verify        # recompute and compare with the LATEST Run 3 manifest (exit 1 on change)
    python scripts/freeze_manifest_run3.py --verify PATH   # ... with a given manifest

Deposit hash. The pre-registration carries one line that starts with 'MANIFEST_SHA256:'. Its hash in the manifest is computed
on the CANONICAL text, in which that line reads exactly 'MANIFEST_SHA256: <filled at freeze>'. After writing the manifest
this script replaces the line by 'MANIFEST_SHA256: <aggregate sha256> (registry_post/freeze/manifest_run3_<UTC>.json)', so a
deposited copy names the manifest it belongs to and still verifies. Anyone can check a deposited copy: put the placeholder
back, hash it, and compare with the manifest's entry for reports/preregistration_run3.md.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import freeze_manifest as FM  # noqa: E402
import freeze_manifest_gate2 as FM2  # noqa: E402

ROOT = FM.ROOT
SRC = FM.SRC
FREEZE_DIR = ROOT / "registry_post" / "freeze"
PREREG = "reports/preregistration_run3.md"
PLACEHOLDER = "MANIFEST_SHA256: <filled at freeze>"
_LINE = re.compile(r"^MANIFEST_SHA256:.*$", re.M)
RUN3_FILES = [
    PREREG,
    f"{SRC}/datasets/run3.py", f"{SRC}/stages/run3.py",
    "scripts/freeze_manifest_run3.py", "scripts/run_run3.sh",
    "registry_post/run3/run3_items.json",                 # the label-free fresh-item list (and the MetaTool reserve)
    "registry_post/run3/run3_definitions.json",           # H3 blind definitions
    "registry_post/run3/run3_stimuli.json",               # H1 third paraphrases
    "registry_post/datasets/phrasing_levers_r10.json",    # H1 stimuli (round 10, verbatim)
    # builders imported by stages/run3.py that the earlier manifests do not freeze
    f"{SRC}/stages/r9_batch3.py", f"{SRC}/stages/abstain.py", f"{SRC}/stages/components.py",
    "experiments/analysis_r9_baselines.py",               # lr_fit_predict (the tuned LR), imported via stages/gate2._r9
]
CODE_FILES = sorted(set(FM2.CODE_FILES) | set(RUN3_FILES))


def canonical_sha256(path: Path) -> str:
    txt = path.read_text(encoding="utf-8")
    if not _LINE.search(txt):
        raise SystemExit(f"{PREREG} has no 'MANIFEST_SHA256:' line")
    return hashlib.sha256(_LINE.sub(PLACEHOLDER, txt, count=1).encode("utf-8")).hexdigest()


def compute() -> dict[str, str | None]:
    files = FM.compute(ROOT, CODE_FILES)
    if (ROOT / PREREG).is_file():
        files[PREREG] = canonical_sha256(ROOT / PREREG)
    return files


def latest(freeze_dir: Path = FREEZE_DIR) -> Path | None:
    ms = sorted(freeze_dir.glob("manifest_run3_*.json")) if freeze_dir.exists() else []
    return ms[-1] if ms else None


def write(note: str = "", fill: bool = True) -> Path:
    files = compute()
    missing = [k for k, v in files.items() if v is None]
    if missing:
        raise SystemExit(f"cannot freeze: missing files {missing}")
    ts = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    agg = FM.aggregate(files)
    man = {"schema": 1, "created_utc": ts, "purpose": "pre-registered confirmatory Run 3; see reports/preregistration_run3.md",
           "files": files, "n_files": len(files), "aggregate_sha256": agg, "env": FM._env(), "note": note,
           "prereg_hash_rule": f"{PREREG} is hashed with its MANIFEST_SHA256 line replaced by '{PLACEHOLDER}'",
           "rules": "--verify recomputes every hash; any added (registry/), removed or changed frozen file is a failure"}
    FREEZE_DIR.mkdir(parents=True, exist_ok=True)
    path = FREEZE_DIR / f"manifest_run3_{ts}.json"
    path.write_text(json.dumps(man, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    if fill:
        p = ROOT / PREREG
        txt = p.read_text(encoding="utf-8")
        p.write_text(_LINE.sub(f"MANIFEST_SHA256: {agg} ({path.relative_to(ROOT).as_posix()})", txt, count=1), encoding="utf-8")
    return path


def verify(path: Path | str | None = None) -> tuple[bool, list[str], dict]:
    p = Path(path) if path else latest()
    if p is None or not p.exists():
        return False, ["no Run 3 freeze manifest found (run scripts/freeze_manifest_run3.py when the pre-registration is final)"], {}
    man = json.loads(p.read_text(encoding="utf-8"))
    frozen = man.get("files", {})
    now = FM.compute(ROOT, [k for k in frozen if not k.startswith("registry/")])
    if PREREG in now and (ROOT / PREREG).is_file():
        now[PREREG] = canonical_sha256(ROOT / PREREG)
    probs = []
    for k, v in sorted(frozen.items()):
        cur = now.get(k)
        if cur is None:
            probs.append(f"missing: {k}")
        elif cur != v:
            probs.append(f"changed: {k}")
    for k in sorted(set(now) - set(frozen)):
        probs.append(f"added: {k}")
    if FM.aggregate(frozen) != man.get("aggregate_sha256"):
        probs.append("manifest aggregate hash does not match its own file list (manifest edited)")
    return not probs, probs, {**man, "_path": str(p)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--verify", nargs="?", const="", default=None, metavar="MANIFEST",
                    help="verify against MANIFEST (default: the latest registry_post/freeze/manifest_run3_*.json)")
    ap.add_argument("--note", default="", help="free-text note stored in a new manifest")
    ap.add_argument("--no-fill", action="store_true", help="do not write the aggregate hash into the pre-registration")
    a = ap.parse_args(argv)
    if a.verify is not None:
        ok, probs, man = verify(a.verify or None)
        print(f"Run 3 manifest {man.get('_path', '-')}: {'OK' if ok else 'FAILED'} ({man.get('n_files', 0)} files, "
              f"aggregate {man.get('aggregate_sha256', '-')})")
        for pr in probs:
            print("  " + pr)
        return 0 if ok else 1
    path = write(note=a.note, fill=not a.no_fill)
    man = json.loads(path.read_text(encoding="utf-8"))
    print(f"wrote {path.relative_to(ROOT).as_posix()}  files={man['n_files']}  aggregate_sha256={man['aggregate_sha256']}")
    print(f"manifest file sha256={FM.sha256_file(path)}")
    ok, probs, _ = verify(path)
    print("re-verified after filling the pre-registration: " + ("OK" if ok else "FAILED " + "; ".join(probs)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
