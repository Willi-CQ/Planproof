"""Transactional SQLite scene revisions and bounded single-flight ingestion."""

from __future__ import annotations

import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scene_contracts import DrawingScene


class RevisionConflict(ValueError):
    pass


class SceneStore:
    def __init__(self, root, workers=1, capacity=4):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.database = self.root / "scenes.sqlite3"
        self.lock = threading.RLock()
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="scene-ingest")
        self.capacity = capacity
        self.jobs = {}
        with self.connect() as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS scenes (key TEXT NOT NULL, revision INTEGER NOT NULL, body TEXT NOT NULL, PRIMARY KEY(key,revision))")
            conn.execute('CREATE TABLE IF NOT EXISTS query_plans (key TEXT PRIMARY KEY, body TEXT NOT NULL)')

    def load_plan(self,key):
        from scene_query import QueryPlan
        with self.connect() as conn:
            row=conn.execute('SELECT body FROM query_plans WHERE key=?',(key,)).fetchone()
        return QueryPlan.model_validate_json(row[0]) if row else None

    def save_plan(self,key,plan):
        from scene_query import QueryPlan
        plan=QueryPlan.model_validate(plan.model_dump())
        with self.connect() as conn:
            conn.execute('INSERT OR IGNORE INTO query_plans VALUES (?,?)',(key,plan.model_dump_json()))

    def connect(self):
        conn = sqlite3.connect(self.database, timeout=30)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def load(self, key, revision=None):
        with self.connect() as conn:
            row = conn.execute("SELECT body FROM scenes WHERE key=? AND (? IS NULL OR revision=?) ORDER BY revision DESC LIMIT 1", (key, revision, revision)).fetchone()
        if row is None:
            return None
        scene = DrawingScene.model_validate_json(row[0])
        if scene.key != key:
            raise ValueError("Corrupt scene identity")
        return scene

    def save(self, scene, expected_revision=0):
        scene = DrawingScene.model_validate(scene.model_dump())
        body = json.dumps(scene.model_dump(), sort_keys=True, allow_nan=False)
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            latest = conn.execute("SELECT MAX(revision) FROM scenes WHERE key=?", (scene.key,)).fetchone()[0] or 0
            if latest != expected_revision or scene.revision != latest + 1:
                raise RevisionConflict("Scene changed; recompute against the current revision")
            conn.execute("INSERT INTO scenes VALUES (?,?,?)", (scene.key, scene.revision, body))
        return scene

    def get_or_build(self, key, build, timeout=120):
        cached = self.load(key)
        if cached:
            return cached, True
        with self.lock:
            future = self.jobs.get(key)
            if future is None:
                self.jobs = {k: f for k, f in self.jobs.items() if not f.done()}
                if len(self.jobs) >= self.capacity:
                    raise OverflowError("Scene ingestion queue is full")

                def run():
                    found = self.load(key)
                    if found:
                        return found
                    scene = build()
                    if scene.key != key:
                        raise ValueError("Builder returned another source/recipe")
                    try:
                        return self.save(scene)
                    except RevisionConflict:
                        return self.load(key)

                future = self.jobs[key] = self.pool.submit(run)
        try:
            return future.result(timeout=timeout), False
        finally:
            if future.done():
                with self.lock:
                    if self.jobs.get(key) is future:
                        self.jobs.pop(key, None)

    def close(self):
        self.pool.shutdown(wait=True)
