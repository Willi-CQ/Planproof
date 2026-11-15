"""Cross-process reservations: failed calls remain charged at their upper bound."""

import sqlite3
import time
import math
from pathlib import Path
from uuid import uuid4


class BudgetExceeded(ValueError):
    pass


class SpendLedger:
    def __init__(self, path, ceiling=50.0, qualification_reserve=10.0):
        if not all(math.isfinite(v) for v in (ceiling,qualification_reserve)) or not 0<ceiling<=50 or not 0<=qualification_reserve<=ceiling:
            raise ValueError('Budget must be finite and at most the authorized EUR50')
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.ceiling, self.reserve = ceiling, qualification_reserve
        with self.connect() as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS charges (id TEXT PRIMARY KEY, phase TEXT, provider TEXT, amount REAL, state TEXT, created REAL)")
            conn.execute("CREATE TABLE IF NOT EXISTS stopped (reason TEXT NOT NULL)")

    def connect(self):
        return sqlite3.connect(self.path, timeout=30)

    def admit(self, upper_bound, provider, phase="development"):
        if not math.isfinite(upper_bound) or upper_bound <= 0 or not provider or phase not in ("development", "qualification"):
            raise ValueError("A known positive call price/upper bound and phase are required")
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if conn.execute("SELECT 1 FROM stopped").fetchone():
                raise BudgetExceeded("Admissions stopped: reconcile exceeded price bound")
            used = conn.execute("SELECT COALESCE(SUM(amount),0) FROM charges").fetchone()[0]
            limit = self.ceiling if phase == "qualification" else self.ceiling - self.reserve
            if used + upper_bound > limit + 1e-9:
                raise BudgetExceeded("Additional-spend ceiling reached")
            token = uuid4().hex
            conn.execute("INSERT INTO charges VALUES (?,?,?,?,?,?)", (token, phase, provider, upper_bound, "reserved", time.time()))
        return token

    def settle(self, token, actual):
        if not math.isfinite(actual) or actual < 0:
            raise ValueError("Invalid actual cost")
        over = False
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT amount,state FROM charges WHERE id=?", (token,)).fetchone()
            if row is None or row[1] != "reserved":
                raise ValueError("Unknown or already settled reservation")
            if actual > row[0] + 1e-9:
                conn.execute("INSERT INTO stopped VALUES (?)", ("Price bound exceeded",))
                over = True
            conn.execute("UPDATE charges SET amount=?,state='settled' WHERE id=?", (actual, token))
        if over:
            raise BudgetExceeded("Actual charge exceeded reserved bound; admissions stopped")

    def summary(self):
        with self.connect() as conn:
            rows = conn.execute("SELECT phase,provider,state,SUM(amount) FROM charges GROUP BY phase,provider,state").fetchall()
        return {"ceiling_eur": self.ceiling, "reserved_for_qualification_eur": self.reserve,
                "committed_upper_bound_eur": sum(r[3] for r in rows),
                "rows": [{"phase": r[0], "provider": r[1], "state": r[2], "eur": r[3]} for r in rows]}
