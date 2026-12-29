"""재생 세션과 단계별 값을 SQLite에 저장한다. 서버를 다시 켜도 이어서 판단하고, 나중에 배치와 비교할 수 있다.

실수는 JSON으로 저장한다. Python의 JSON은 float를 다시 읽었을 때 같은 값이 되도록 적는다.
"""
import json
import sqlite3
from contextlib import closing
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY, bearing TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS measurements (
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL, status TEXT NOT NULL, decision TEXT, trace TEXT NOT NULL,
    PRIMARY KEY (session_id, idx));
"""


class Store:
    def __init__(self, path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with closing(self._open()) as db, db:
            db.executescript(SCHEMA)

    def _open(self):
        db = sqlite3.connect(self.path)
        db.execute('PRAGMA foreign_keys = ON')
        return db

    def create(self, session_id, bearing):
        with closing(self._open()) as db, db:
            db.execute('INSERT INTO sessions (id, bearing) VALUES (?, ?)', (session_id, bearing))

    def bearing(self, session_id):
        with closing(self._open()) as db:
            row = db.execute('SELECT bearing FROM sessions WHERE id = ?', (session_id,)).fetchone()
        return row and row[0]

    def append(self, session_id, records):
        with closing(self._open()) as db, db:
            db.executemany('INSERT INTO measurements VALUES (?, ?, ?, ?, ?)',
                           [(session_id, r['index'], r['status'], r['decision'], json.dumps(r['trace'])) for r in records])

    def records(self, session_id):
        with closing(self._open()) as db:
            rows = db.execute('SELECT idx, status, decision, trace FROM measurements WHERE session_id = ? ORDER BY idx',
                              (session_id,)).fetchall()
        return [{'index': i, 'status': s, 'decision': d, 'trace': json.loads(t)} for i, s, d, t in rows]

    def delete(self, session_id):
        with closing(self._open()) as db, db:
            return db.execute('DELETE FROM sessions WHERE id = ?', (session_id,)).rowcount > 0
