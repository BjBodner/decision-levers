"""Freeze manifest for Run 8 (reports/preregistration_run8.md). LOCAL, internal freeze only: no public deposit.

No API call. It hashes everything the Run 6 manifest freezes (Run 4 -> Run 3 -> Gate 2 -> first Gate) and everything the Run 5
manifest freezes (model registry, vendor backends), PLUS the Run 8 files, and writes registry_post/freeze/manifest_run8_<UTC>.json
outside registry/, so every earlier manifest still verifies. Nothing is uploaded, published or deposited.

    python scripts/freeze_manifest_run8.py                 # write the manifest, then fill the MANIFEST line of the pre-registration
    python scripts/freeze_manifest_run8.py --verify        # recompute and compare with the LATEST Run 8 manifest (exit 1 on change)
    python scripts/freeze_manifest_run8.py --check-deposit FILE

Run this only after `python -m jev_prompt_lab.stages.run8 --dry --write-items` has written registry_post/run8/run8_items.json.
Hash recipe (as Runs 4 and 6): normalise line endings to LF, restore the 'MANIFEST_SHA256:' line to exactly
'MANIFEST_SHA256: <filled at freeze>', SHA-256 of the UTF-8 bytes. The pre-registration must contain no CR.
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
import freeze_manifest_run4 as FM4  # noqa: E402
import freeze_manifest_run5 as FM5  # noqa: E402
import freeze_manifest_run6 as FM6  # noqa: E402

ROOT = FM.ROOT
SRC = FM.SRC
FREEZE_DIR = ROOT / "registry_post" / "freeze"
PREREG = "reports/preregistration_run8.md"
PLACEHOLDER = "MANIFEST_SHA256: <filled at freeze>"
_LINE = re.compile(r"^MANIFEST_SHA256:.*$", re.M)
RUN8_FILES = [
    PREREG,
    f"{SRC}/stages/run8.py",
    "scripts/freeze_manifest_run8.py", "scripts/run_run8.sh", "scripts/launch_run8.py",
    "registry_post/run8/run8_items.json",      # fresh ids, per-item digests of every label-free request, plan, estimates
]
CODE_FILES = sorted(set(FM6.CODE_FILES) | set(FM5.CODE_FILES) | set(RUN8_FILES))


def canonical_text(txt: str) -> str:
    txt = txt.replace("\r\n", "\n").replace("\r", "\n")
    if not _LINE.search(txt):
        raise SystemExit(f"{PREREG} has no 'MANIFEST_SHA256:' line")
    return _LINE.sub(PLACEHOLDER, txt, count=1)


def canonical_sha256(path: Path) -> str:
    return hashlib.sha256(canonical_text(path.read_bytes().decode("utf-8")).encode("utf-8")).hexdigest()


CANONICAL = {PREREG: canonical_sha256, FM6.PREREG: FM6.canonical_sha256, FM5.PREREG: FM5.canonical_sha256,
             FM4.PREREG: FM4.canonical_sha256, FM3.PREREG: FM3.canonical_sha256}


def _canon(files: dict) -> dict:
    for p, fn in CANONICAL.items():
        if p in files and (ROOT / p).is_file():
            files[p] = fn(ROOT / p)
    return files


def compute() -> dict[str, str | None]:
    return _canon(FM.compute(ROOT, CODE_FILES))


def latest(freeze_dir: Path = FREEZE_DIR) -> Path | None:
    ms = sorted(freeze_dir.glob("manifest_run8_*.json")) if freeze_dir.exists() else []
    return ms[-1] if ms else None


def write(note: str = "", fill: bool = True) -> Path:
    raw = (ROOT / PREREG).read_bytes()
    if b"\r" in raw:
        raise SystemExit(f"cannot freeze: {PREREG} contains CR characters; write it with LF line endings only")
    files = compute()
    missing = [k for k, v in files.items() if v is None]
    if missing:
        raise SystemExit(f"cannot freeze: missing files {missing}")
    ok6, pr6, man6 = FM6.verify(None)
    ok5, pr5, man5 = FM5.verify(None)
    if not (ok6 and ok5):
        raise SystemExit("cannot freeze: the Run 6 or Run 5 manifest does not verify: " + "; ".join((pr6 + pr5)[:5]))
    ts = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    agg = FM.aggregate(files)
    man = {"schema": 1, "created_utc": ts, "purpose": "pre-registered Run 8 (review round 3 experiments); see "
                                                     "reports/preregistration_run8.md",
           "files": files, "n_files": len(files), "aggregate_sha256": agg, "env": FM._env(), "note": note,
           "chained_to": {"run6_manifest": Path(man6["_path"]).name, "run6_aggregate_sha256": man6.get("aggregate_sha256"),
                          "run5_manifest": Path(man5["_path"]).name, "run5_aggregate_sha256": man5.get("aggregate_sha256")},
           "deposit": "internal freeze only; no public deposit",
           "prereg_hash_rule": f"{PREREG} is hashed after normalising line endings to LF and replacing its MANIFEST_SHA256 line "
                               f"by '{PLACEHOLDER}' (UTF-8, SHA-256)",
           "rules": "--verify recomputes every hash; any added (registry/), removed or changed frozen file is a failure"}
    FREEZE_DIR.mkdir(parents=True, exist_ok=True)
    path = FREEZE_DIR / f"manifest_run8_{ts}.json"
    path.write_text(json.dumps(man, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    if fill:
        txt = raw.decode("utf-8")
        new = _LINE.sub(f"MANIFEST_SHA256: {agg} (registry_post/freeze/manifest_run8_{ts}.json)", txt, count=1)
        (ROOT / PREREG).write_bytes(new.encode("utf-8"))
    return path


def verify(path: Path | str | None = None) -> tuple[bool, list[str], dict]:
    p = Path(path) if path else latest()
    if p is None or not p.exists():
        return False, ["no Run 8 freeze manifest found (run scripts/freeze_manifest_run8.py when the pre-registration is final)"], {}
    man = json.loads(p.read_text(encoding="utf-8"))
    frozen = man.get("files", {})
    now = _canon(FM.compute(ROOT, [k for k in frozen if not k.startswith("registry/")]))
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


def verify_chain() -> tuple[bool, list[str]]:
    """Run 8 + Run 6 (-> Run 4 -> Run 3 -> Gate 2) + Run 5 + the first Gate's frozen files."""
    probs = []
    for nm, mod in (("Run 8", sys.modules[__name__]), ("Run 6", FM6), ("Run 5", FM5), ("Run 4", FM4), ("Run 3", FM3)):
        ok, pr, _m = mod.verify(None)
        if not ok:
            probs.append(f"{nm}: " + "; ".join(pr[:5]))
    import freeze_manifest_gate2 as FM2
    ok2, pr2, _ = FM2.verify(None)
    if not ok2:
        probs.append("Gate 2: " + "; ".join(pr2[:5]))
    ok1, pr1, _ = FM.verify(None)
    bad1 = [p for p in pr1 if not p.startswith("added: ")]
    if bad1:
        probs.append("first Gate: " + "; ".join(bad1[:5]))
    return not probs, probs


def check_deposit(file: Path, manifest: Path | None = None) -> int:
    p = manifest or latest()
    man = json.loads(Path(p).read_text(encoding="utf-8"))
    h = canonical_sha256(Path(file))
    want = man["files"].get(PREREG)
    agg_ok = FM.aggregate(man["files"]) == man.get("aggregate_sha256")
    print(f"copy {file}: canonical sha256 {h}; manifest entry {want}: {'MATCH' if h == want else 'MISMATCH'}; "
          f"manifest aggregate recomputed: {'OK' if agg_ok else 'MISMATCH'}")
    return 0 if (h == want and agg_ok) else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--verify", nargs="?", const="", default=None, metavar="MANIFEST")
    ap.add_argument("--verify-chain", action="store_true", help="verify Run 8 and every manifest it chains to")
    ap.add_argument("--check-deposit", default=None, metavar="FILE")
    ap.add_argument("--note", default="")
    ap.add_argument("--no-fill", action="store_true")
    a = ap.parse_args(argv)
    if a.check_deposit:
        return check_deposit(Path(a.check_deposit))
    if a.verify_chain:
        ok, probs = verify_chain()
        print("Run 8 chain: " + ("OK" if ok else "FAILED"))
        for pr in probs:
            print("  " + pr)
        return 0 if ok else 1
    if a.verify is not None:
        ok, probs, man = verify(a.verify or None)
        print(f"Run 8 manifest {man.get('_path', '-')}: {'OK' if ok else 'FAILED'} ({man.get('n_files', 0)} files, "
              f"aggregate {man.get('aggregate_sha256', '-')})")
        for pr in probs:
            print("  " + pr)
        return 0 if ok else 1
    path = write(note=a.note, fill=not a.no_fill)
    man = json.loads(path.read_text(encoding="utf-8"))
    print(f"wrote {path.relative_to(ROOT).as_posix()}  files={man['n_files']}  aggregate_sha256={man['aggregate_sha256']}")
    ok, probs, _ = verify(path)
    print("re-verified after filling the pre-registration: " + ("OK" if ok else "FAILED " + "; ".join(probs)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
