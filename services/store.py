"""Single-process SQLite store. Only hashed session credentials reach disk."""

import hashlib
import secrets
import sqlite3
import time
import uuid
from pathlib import Path

from fastapi import HTTPException


def digest(token):
    return hashlib.sha256((token or "").encode()).hexdigest()


def new_id():
    return uuid.uuid4().hex


class Store:
    def __init__(self, path, clock=time.time):
        self.now = clock
        Path(path).parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.db = sqlite3.connect(path, timeout=1, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
        PRAGMA foreign_keys=ON;
        PRAGMA secure_delete=ON;
        CREATE TABLE IF NOT EXISTS users(
          id TEXT PRIMARY KEY, username TEXT UNIQUE, name TEXT NOT NULL,
          password TEXT, role TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS sessions(
          hash TEXT PRIMARY KEY, owner TEXT REFERENCES users ON DELETE CASCADE, expires REAL);
        CREATE TABLE IF NOT EXISTS conversations(
          id TEXT PRIMARY KEY, owner TEXT REFERENCES users ON DELETE CASCADE, created INTEGER);
        CREATE INDEX IF NOT EXISTS by_owner ON conversations(owner);
        CREATE TABLE IF NOT EXISTS turns(
          id TEXT PRIMARY KEY, conversation TEXT REFERENCES conversations ON DELETE CASCADE,
          started INTEGER, answered INTEGER, kind TEXT, question TEXT, reply TEXT, status TEXT);
        CREATE INDEX IF NOT EXISTS by_conversation ON turns(conversation, started);
        """)
        self.prune()
        with self.db:
            self.db.execute("UPDATE turns SET status='interrupted' WHERE status='pending'")

    def prune(self):
        with self.db:
            self.db.execute("DELETE FROM sessions WHERE expires<=?", (self.now(),))
            self.db.execute(
                "DELETE FROM users WHERE role='guest' AND id NOT IN (SELECT owner FROM sessions)"
            )

    def revoke(self, token):
        with self.db:
            self.db.execute("DELETE FROM sessions WHERE hash=?", (digest(token),))
        self.prune()

    def issue(self, owner, ttl):
        key = secrets.token_urlsafe(32)
        expires = self.now() + ttl
        with self.db:
            self.db.execute("INSERT INTO sessions VALUES(?,?,?)", (digest(key), owner, expires))
        return key, expires

    def identify(self, token):
        row = self.db.execute(
            """SELECT id,username,name,role,expires FROM users
            JOIN sessions ON id=owner WHERE hash=? AND expires>?""",
            (digest(token), self.now()),
        ).fetchone()
        if not row:
            raise HTTPException(401, "Phiên đã hết hạn. Hãy đăng nhập lại.")
        return dict(row, remaining_seconds=max(0, row["expires"] - self.now()))

    def account(self, username):
        return self.db.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()

    def create(self, username=None, password=None, name="Khách"):
        uid = new_id()
        try:
            with self.db:
                self.db.execute(
                    "INSERT INTO users VALUES(?,?,?,?,?)",
                    (uid, username, name, password, "user" if username else "guest"),
                )
        except sqlite3.IntegrityError:
            raise HTTPException(409, "Tên đăng nhập đã được sử dụng.") from None
        return uid

    def owns(self, uid, sid):
        return bool(
            isinstance(sid, str)
            and self.db.execute(
                "SELECT 1 FROM conversations WHERE owner=? AND id=?", (uid, sid)
            ).fetchone()
        )

    def new_chat(self, user):
        sid = new_id()
        count = self.db.execute(
            "SELECT count(*) FROM conversations WHERE owner=?", (user["id"],)
        ).fetchone()[0]
        if count >= (10 if user["role"] == "guest" else 500):
            raise HTTPException(409, "Đã đủ số cuộc trò chuyện. Hãy xóa một phiên cũ.")
        with self.db:
            self.db.execute(
                "INSERT INTO conversations VALUES(?,?,?)", (sid, user["id"], int(self.now() * 1000))
            )
        return sid

    def history(self, uid, sid=None):
        if sid and not self.owns(uid, sid):
            raise HTTPException(404, "Không tìm thấy cuộc trò chuyện.")
        chats = {}
        rows = self.db.execute(
            """SELECT c.id sid,c.created,t.* FROM conversations c
             LEFT JOIN turns t ON c.id=t.conversation
             WHERE c.owner=? AND (? IS NULL OR c.id=?)
             ORDER BY c.created DESC,t.started,t.rowid""",
            (uid, sid, sid),
        )
        for r in rows:
            chat = chats.setdefault(
                r["sid"], dict(version=2, owner=uid, session_id=r["sid"], created=r["created"], turns=[])
            )
            if not r["id"]:
                continue
            msgs = []
            for role, field, stamp in [
                ("user", "question", "started"),
                ("assistant", "reply", "answered"),
            ]:
                if r[field]:
                    msgs.append(
                        dict(id=r["id"] + ":" + role, role=role, text=r[field], timestamp=r[stamp])
                    )
            chat["turns"].append(
                dict(turn_id=r["id"], kind=r["kind"], status=r["status"], messages=msgs)
            )
        return chats[sid] if sid else list(chats.values())

    def delete(self, uid, sid=None):
        with self.db:
            result = self.db.execute(
                "DELETE FROM conversations WHERE owner=? AND (? IS NULL OR id=?)", (uid, sid, sid)
            )
        if sid and not result.rowcount:
            raise HTTPException(404, "Không tìm thấy cuộc trò chuyện.")

    def begin(self, sid, tid, kind, question):
        with self.db:
            self.db.execute(
                """INSERT INTO turns VALUES(?,?,?,NULL,?,?,'','pending')""",
                (tid, sid, int(self.now() * 1000), kind, question),
            )

    def finish(self, tid, reply, status):
        with self.db:
            self.db.execute(
                "UPDATE turns SET reply=?,answered=COALESCE(answered,?),status=? WHERE id=?",
                (reply, int(self.now() * 1000), status, tid),
            )

    def answer(self, uid, sid, tid):
        if self.owns(uid, sid):
            row = self.db.execute(
                "SELECT reply FROM turns WHERE conversation=? AND id=?", (sid, tid)
            ).fetchone()
            if row:
                return row[0]
