"""SQLite response cache + spend ledger. An identical request is never paid twice."""
from __future__ import annotations

import hashlib
import json
import time
import sqlite3
from pathlib import Path

from .types import Record, Request


def cache_key(model_id: str, req: Request, rep: int = 0) -> str:
    """Hash of (model ID, request body incl. image bytes, repeat index).

    sort_keys stays False on purpose: criteria key ORDER is the option order, and
    two permutations of the same request must NOT collide.
    `rep` makes the A/A arm a deliberate repeat; the wire request is identical.
    """
    blob = json.dumps({"m": model_id, "w": req.wire(model_id), "rep": rep}, sort_keys=False, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


SCHEMA = """
CREATE TABLE IF NOT EXISTS responses(
  key TEXT PRIMARY KEY, alias TEXT, model_req TEXT, model_ret TEXT,
  stage TEXT, tag TEXT, record TEXT, ts REAL);
CREATE TABLE IF NOT EXISTS spend(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, alias TEXT, stage TEXT,
  input_tokens INTEGER, output_tokens INTEGER, usd REAL);
CREATE TABLE IF NOT EXISTS obs(
  stage TEXT, alias TEXT, key TEXT, tag TEXT, UNIQUE(stage, alias, key, tag));
CREATE INDEX IF NOT EXISTS idx_obs_stage ON obs(stage);
"""


class Cache:
    def __init__(self, path: Path | str):
        self.path = str(path)
        self.db = sqlite3.connect(self.path, timeout=60)   # several processes may write concurrently (WAL)
        # WAL + relaxed fsync + batched commits: per-row commits made 50k-row runs take minutes.
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(SCHEMA)
        self._dirty = 0
        self._spend: float | None = None
        self._spend_ts = 0.0
        self._last_commit = time.time()

    def _retry(self, fn, *a):
        """Several processes share this file: retry on 'database is locked' instead of crashing a long run."""
        for attempt in range(60):
            try:
                return fn(*a)
            except sqlite3.OperationalError as e:
                if "locked" not in str(e) and "busy" not in str(e):
                    raise
                time.sleep(0.25 + 0.05 * attempt)
        raise sqlite3.OperationalError("database is locked (gave up after retries)")

    def _exec(self, sql: str, args: tuple = ()):
        return self._retry(self.db.execute, sql, args)

    def _touch(self) -> None:
        self._dirty += 1
        if self._dirty >= 20 or time.time() - self._last_commit > 1.0:
            self.flush()

    def flush(self) -> None:
        self._retry(self.db.commit)
        self._dirty = 0
        self._last_commit = time.time()

    def get(self, key: str) -> Record | None:
        row = self.db.execute("SELECT record FROM responses WHERE key=?", (key,)).fetchone()
        return Record.from_json(row[0]) if row else None

    def put(self, key: str, alias: str, model_req: str, stage: str, tag: dict, rec: Record) -> None:
        self._exec(
            "INSERT OR REPLACE INTO responses VALUES(?,?,?,?,?,?,?,?)",
            (key, alias, model_req, rec.model_returned, stage, json.dumps(tag), rec.to_json(), rec.ts),
        )
        self._touch()

    def add_spend(self, ts: float, alias: str, stage: str, tin: int, tout: int, usd: float) -> None:
        base = self.total_spend()           # read BEFORE inserting, or the first row is counted twice
        self._exec("INSERT INTO spend(ts,alias,stage,input_tokens,output_tokens,usd) VALUES(?,?,?,?,?,?)",
                        (ts, alias, stage, tin, tout, usd))
        self._spend = base + usd
        self._touch()

    def total_spend(self) -> float:
        # Running total (summing the ledger on every send is O(n)), re-read from disk every 5 s so that
        # PARALLEL PROCESSES sharing this DB see each other's spend and the ceiling stays honest.
        if self._spend is None or time.time() - self._spend_ts > 5:
            self._spend = self.db.execute("SELECT COALESCE(SUM(usd),0) FROM spend").fetchone()[0]
            self._spend_ts = time.time()
        return self._spend

    def spend_by(self, col: str = "stage") -> list[tuple]:
        assert col in ("stage", "alias")
        return self.db.execute(f"SELECT {col}, SUM(input_tokens), SUM(usd) FROM spend GROUP BY {col}").fetchall()

    def observe(self, stage: str, alias: str, key: str, tag: dict) -> None:
        """Log that (stage, tag) used response `key`. Identical requests share one paid response but
        every item keeps its own observation row, so analysis never loses items."""
        self._exec("INSERT OR IGNORE INTO obs VALUES(?,?,?,?)",
                        (stage, alias, key, json.dumps(tag, sort_keys=True)))
        self._touch()

    def rows(self, stage: str | None = None):
        q = ("SELECT o.alias, r.model_req, r.model_ret, o.stage, o.tag, r.record "
             "FROM obs o JOIN responses r ON r.key = o.key")
        args: tuple = ()
        if stage:
            q += " WHERE o.stage=?"
            args = (stage,)
        for alias, mreq, mret, st, tag, rec in self.db.execute(q, args):
            yield alias, mreq, mret, st, json.loads(tag), Record.from_json(rec)

    def close(self) -> None:
        self.flush()
        self.db.close()
