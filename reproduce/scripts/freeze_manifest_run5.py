"""Freeze manifest for Run 5 (reports/preregistration_run5.md). LOCAL, internal freeze only: no public deposit.

No API call. It hashes everything the Run 3 manifest freezes (which contains Gate 2's and the first Gate's sets) PLUS the
Run 5 files, and writes registry_post/freeze/manifest_run5_<UTC>.json, outside registry/, so every earlier manifest still
verifies. Nothing is uploaded, published or deposited.

    python scripts/freeze_manifest_run5.py                 # write the manifest and fill the MANIFEST line of the pre-registration
    python scripts/freeze_manifest_run5.py --verify        # recompute and compare with the LATEST Run 5 manifest (exit 1 on change)
    python scripts/freeze_manifest_run5.py --verify PATH

The pre-registration's 'MANIFEST_SHA256:' line is hashed in canonical form ('MANIFEST_SHA256: <filled at freeze>'), as for Run 3.
Run this only after `stages.run5_crossmodel --dry --write-requests` has written registry_post/run5/run5_requests.json for the
final model list.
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
import freeze_manifest_run3 as FM3  # noqa: E402

ROOT = FM.ROOT
SRC = FM.SRC
FREEZE_DIR = ROOT / "registry_post" / "freeze"
PREREG = "reports/preregistration_run5.md"
PLACEHOLDER = "MANIFEST_SHA256: <filled at freeze>"
_LINE = re.compile(r"^MANIFEST_SHA256:.*$", re.M)
RUN5_FILES = [
    PREREG,
    f"{SRC}/stages/run5_crossmodel.py", f"{SRC}/model_registry.py",
    f"{SRC}/backends/openai_decisions.py", f"{SRC}/backends/openai_logprob.py", f"{SRC}/backends/checks.py",
    f"{SRC}/backends/decision_vendors.py",
    "scripts/freeze_manifest_run5.py", "scripts/run_run5.sh", "scripts/launch_run5.py", "scripts/check_keys_run5.py",
    "registry_post/run5/run5_requests.json",      # per-model, per-cell digests of the exact requests (label-free hashes)
]
CODE_FILES = sorted(set(FM3.CODE_FILES) | set(RUN5_FILES))


def canonical_sha256(path: Path) -> str:
    txt = path.read_text(encoding="utf-8")
    if not _LINE.search(txt):
        raise SystemExit(f"{PREREG} has no 'MANIFEST_SHA256:' line")
    return hashlib.sha256(_LINE.sub(PLACEHOLDER, txt, count=1).encode("utf-8")).hexdigest()


def compute() -> dict[str, str | None]:
    files = FM.compute(ROOT, CODE_FILES)
    if (ROOT / PREREG).is_file():
        files[PREREG] = canonical_sha256(ROOT / PREREG)
    if (ROOT / FM3.PREREG).is_file():
        files[FM3.PREREG] = FM3.canonical_sha256(ROOT / FM3.PREREG)
    return files


def latest(freeze_dir: Path = FREEZE_DIR) -> Path | None:
    ms = sorted(freeze_dir.glob("manifest_run5_*.json")) if freeze_dir.exists() else []
    return ms[-1] if ms else None


def write(note: str = "", fill: bool = True) -> Path:
    files = compute()
    missing = [k for k, v in files.items() if v is None]
    if missing:
        raise SystemExit(f"cannot freeze: missing files {missing}")
    ts = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    agg = FM.aggregate(files)
    man = {"schema": 1, "created_utc": ts, "purpose": "Run 5 cross-model replication; LOCAL internal freeze (no public deposit)",
           "files": files, "n_files": len(files), "aggregate_sha256": agg, "env": FM._env(), "note": note,
           "prereg_hash_rule": f"{PREREG} is hashed with its MANIFEST_SHA256 line replaced by '{PLACEHOLDER}'",
           "rules": "--verify recomputes every hash; any removed or changed frozen file is a failure"}
    FREEZE_DIR.mkdir(parents=True, exist_ok=True)
    path = FREEZE_DIR / f"manifest_run5_{ts}.json"
    path.write_text(json.dumps(man, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    if fill:
        p = ROOT / PREREG
        txt = p.read_text(encoding="utf-8")
        p.write_text(_LINE.sub(f"MANIFEST_SHA256: {agg} ({path.relative_to(ROOT).as_posix()})", txt, count=1),
                     encoding="utf-8", newline="\n")
    return path


def verify(path: Path | str | None = None) -> tuple[bool, list[str], dict]:
    p = Path(path) if path else latest()
    if p is None or not p.exists():
        return False, ["no Run 5 freeze manifest found (the freeze is not done yet)"], {}
    man = json.loads(p.read_text(encoding="utf-8"))
    frozen = man.get("files", {})
    now = FM.compute(ROOT, [k for k in frozen if not k.startswith("registry/")])
    for pre, fn in ((PREREG, canonical_sha256), (FM3.PREREG, FM3.canonical_sha256)):
        if pre in now and (ROOT / pre).is_file():
            now[pre] = fn(ROOT / pre)
    probs = [f"missing: {k}" if now.get(k) is None else f"changed: {k}" for k, v in sorted(frozen.items()) if now.get(k) != v]
    if FM.aggregate(frozen) != man.get("aggregate_sha256"):
        probs.append("manifest aggregate hash does not match its own file list (manifest edited)")
    return not probs, probs, {**man, "_path": str(p)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--verify", nargs="?", const="", default=None, metavar="MANIFEST")
    ap.add_argument("--note", default="")
    ap.add_argument("--no-fill", action="store_true", help="do not write the aggregate hash into the pre-registration")
    a = ap.parse_args(argv)
    if a.verify is not None:
        ok, probs, man = verify(a.verify or None)
        print(f"Run 5 manifest {man.get('_path', '-')}: {'OK' if ok else 'FAILED'} ({man.get('n_files', 0)} files, "
              f"aggregate {man.get('aggregate_sha256', '-')})")
        for pr in probs:
            print("  " + pr)
        return 0 if ok else 1
    path = write(note=a.note, fill=not a.no_fill)
    man = json.loads(path.read_text(encoding="utf-8"))
    print(f"wrote {path.relative_to(ROOT).as_posix()}  files={man['n_files']}  aggregate_sha256={man['aggregate_sha256']} (LOCAL)")
    ok, probs, _ = verify(path)
    print("re-verified: " + ("OK" if ok else "FAILED " + "; ".join(probs)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
