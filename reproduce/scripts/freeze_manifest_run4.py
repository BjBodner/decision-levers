"""Freeze manifest for Run 4 (reports/preregistration_run4.md). No API call, no label access.

A thin wrapper around scripts/freeze_manifest.py and scripts/freeze_manifest_run3.py (both unchanged, and still guarding
the first Gate, Gate 2 and Run 3). It hashes Run 3's frozen set (which contains Gate 2's and the first Gate's) PLUS the
Run 4 files, and writes the manifest OUTSIDE registry/, so the earlier manifests still verify.

    python scripts/freeze_manifest_run4.py                 # write registry_post/freeze/manifest_run4_<UTC>.json, then fill
                                                           # the MANIFEST line of the pre-registration (see below)
    python scripts/freeze_manifest_run4.py --verify        # recompute and compare with the LATEST Run 4 manifest (exit 1 on change)
    python scripts/freeze_manifest_run4.py --verify PATH   # ... with a given manifest
    python scripts/freeze_manifest_run4.py --check-deposit FILE   # hash a deposited copy (e.g. the gist) by the recipe below

Deposit hash (the recipe printed in the pre-registration). The pre-registration carries one line that starts with
'MANIFEST_SHA256:'. Its hash in the manifest is computed on the CANONICAL text: (1) normalise line endings to LF,
(2) restore that line to exactly 'MANIFEST_SHA256: <filled at freeze>', (3) SHA-256 of the UTF-8 bytes. Step (1) makes a
copy that picked up CRLF line endings (a Windows checkout, a browser download) verify too. The file itself is written with
LF line endings only; this script refuses to freeze a pre-registration that contains a CR.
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
PREREG = "reports/preregistration_run4.md"
PLACEHOLDER = "MANIFEST_SHA256: <filled at freeze>"
_LINE = re.compile(r"^MANIFEST_SHA256:.*$", re.M)
RUN4_FILES = [
    PREREG,
    f"{SRC}/datasets/run4.py", f"{SRC}/stages/run4.py",
    "scripts/freeze_manifest_run4.py", "scripts/run_run4.sh",
    "registry_post/run4/run4_items.json",                 # the label-free fresh-item lists (and the time-split pool digest)
    "registry_post/run4/run4_design.json",                # the tempered-product exponents (null = not used) and design notes
]
CODE_FILES = sorted(set(FM3.CODE_FILES) | set(RUN4_FILES))


def canonical_text(txt: str) -> str:
    txt = txt.replace("\r\n", "\n").replace("\r", "\n")
    if not _LINE.search(txt):
        raise SystemExit(f"{PREREG} has no 'MANIFEST_SHA256:' line")
    return _LINE.sub(PLACEHOLDER, txt, count=1)


def canonical_sha256(path: Path) -> str:
    return hashlib.sha256(canonical_text(path.read_bytes().decode("utf-8")).encode("utf-8")).hexdigest()


def compute() -> dict[str, str | None]:
    files = FM.compute(ROOT, CODE_FILES)
    if (ROOT / PREREG).is_file():
        files[PREREG] = canonical_sha256(ROOT / PREREG)
    return files


def latest(freeze_dir: Path = FREEZE_DIR) -> Path | None:
    ms = sorted(freeze_dir.glob("manifest_run4_*.json")) if freeze_dir.exists() else []
    return ms[-1] if ms else None


def write(note: str = "", fill: bool = True) -> Path:
    raw = (ROOT / PREREG).read_bytes()
    if b"\r" in raw:
        raise SystemExit(f"cannot freeze: {PREREG} contains CR characters; write it with LF line endings only")
    files = compute()
    missing = [k for k, v in files.items() if v is None]
    if missing:
        raise SystemExit(f"cannot freeze: missing files {missing}")
    ts = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    agg = FM.aggregate(files)
    man = {"schema": 1, "created_utc": ts, "purpose": "pre-registered confirmatory Run 4; see reports/preregistration_run4.md",
           "files": files, "n_files": len(files), "aggregate_sha256": agg, "env": FM._env(), "note": note,
           "prereg_hash_rule": f"{PREREG} is hashed after normalising line endings to LF and replacing its MANIFEST_SHA256 line "
                               f"by '{PLACEHOLDER}' (UTF-8, SHA-256)",
           "rules": "--verify recomputes every hash; any added (registry/), removed or changed frozen file is a failure"}
    FREEZE_DIR.mkdir(parents=True, exist_ok=True)
    path = FREEZE_DIR / f"manifest_run4_{ts}.json"
    path.write_text(json.dumps(man, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    if fill:
        p = ROOT / PREREG
        txt = raw.decode("utf-8")
        new = _LINE.sub(f"MANIFEST_SHA256: {agg} (registry_post/freeze/manifest_run4_{ts}.json)", txt, count=1)
        p.write_bytes(new.encode("utf-8"))                  # bytes: no newline translation, the file stays LF
    return path


def verify(path: Path | str | None = None) -> tuple[bool, list[str], dict]:
    p = Path(path) if path else latest()
    if p is None or not p.exists():
        return False, ["no Run 4 freeze manifest found (run scripts/freeze_manifest_run4.py when the pre-registration is final)"], {}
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


def check_deposit(file: Path, manifest: Path | None = None) -> int:
    p = manifest or latest()
    man = json.loads(Path(p).read_text(encoding="utf-8"))
    h = canonical_sha256(Path(file))
    want = man["files"].get(PREREG)
    agg_ok = FM.aggregate(man["files"]) == man.get("aggregate_sha256")
    print(f"deposited copy {file}: canonical sha256 {h}; manifest entry {want}: {'MATCH' if h == want else 'MISMATCH'}; "
          f"manifest aggregate recomputed: {'OK' if agg_ok else 'MISMATCH'}")
    return 0 if (h == want and agg_ok) else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--verify", nargs="?", const="", default=None, metavar="MANIFEST",
                    help="verify against MANIFEST (default: the latest registry_post/freeze/manifest_run4_*.json)")
    ap.add_argument("--check-deposit", default=None, metavar="FILE", help="hash a deposited copy of the pre-registration")
    ap.add_argument("--note", default="", help="free-text note stored in a new manifest")
    ap.add_argument("--no-fill", action="store_true", help="do not write the aggregate hash into the pre-registration")
    a = ap.parse_args(argv)
    if a.check_deposit:
        return check_deposit(Path(a.check_deposit))
    if a.verify is not None:
        ok, probs, man = verify(a.verify or None)
        print(f"Run 4 manifest {man.get('_path', '-')}: {'OK' if ok else 'FAILED'} ({man.get('n_files', 0)} files, "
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
