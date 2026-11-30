"""Local identity database. No plaintext bearer credentials are stored."""
import os
import sqlite3

USER = 0
DEVELOPER = 1
ADMIN = 2
from pathlib import Path
from contextlib import contextmanager

@contextmanager
def connection(root):
    path = Path(root) / "users.db"
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    os.close(fd)
    os.chmod(path, 0o600)
    db = sqlite3.connect(path, timeout=30)
    try:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("BEGIN IMMEDIATE")
        db.execute("""CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            display_name TEXT NOT NULL,
            access_level INTEGER NOT NULL DEFAULT 0 CHECK (access_level IN (0, 1, 2)),
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )""")
        columns = {row[1] for row in db.execute("PRAGMA table_info(users)")}
        if "access_level" not in columns:
            db.execute("ALTER TABLE users ADD COLUMN access_level INTEGER NOT NULL DEFAULT 0 CHECK (access_level IN (0, 1, 2))")
            if "role" in columns:
                db.execute("UPDATE users SET access_level = CASE role WHEN 'admin' THEN 2 WHEN 'developer' THEN 1 ELSE 0 END")
        db.execute("INSERT OR IGNORE INTO users (id, display_name, access_level) VALUES (1, 'Developer', 1)")
        db.execute("""CREATE TABLE IF NOT EXISTS credentials (
            token_hash TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES users(id),
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )""")
        db.execute("""CREATE TABLE IF NOT EXISTS revoked_sessions (
            session_hash TEXT PRIMARY KEY,
            expires_at INTEGER NOT NULL
        )""")
        db.execute("CREATE TABLE IF NOT EXISTS sessions (session_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id), expires_at INTEGER NOT NULL)")
        yield db
        db.commit()
    finally:
        db.close()

def initialize(root):
    import secrets
    with connection(root) as db:
        db.execute("INSERT OR IGNORE INTO users (id, display_name, access_level) VALUES (2, 'User', 0)")
        for user_id in (1, 2):
            if db.execute("SELECT 1 FROM credentials WHERE user_id=?", (user_id,)).fetchone():
                continue
            path = Path(root) / f"user-{user_id}.token"
            try:
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            except FileExistsError:
                if path.is_symlink() or path.stat().st_mode & 0o077:
                    raise PermissionError("Unsafe bootstrap credential file")
                token = path.read_text().strip()
            else:
                token = secrets.token_hex(32)
                with os.fdopen(fd, "w") as stream:
                    stream.write(token + "\n")
            if len(token) != 64 or any(c not in "0123456789abcdefABCDEF" for c in token):
                raise ValueError("Invalid bootstrap credential")
            db.execute("INSERT INTO credentials(token_hash,user_id) VALUES (?,?)", (digest(token),user_id))

def digest(token):
    import hashlib
    return hashlib.sha256(token if isinstance(token, bytes) else token.encode()).hexdigest()

def bind_developer(root, token):
    with connection(root) as db:
        db.execute("INSERT OR IGNORE INTO credentials(token_hash,user_id) VALUES (?,1)", (digest(token),))

def authenticate(root, token):
    with connection(root) as db:
        row = db.execute("SELECT u.id,u.display_name,u.access_level FROM users u JOIN credentials c ON c.user_id=u.id WHERE c.token_hash=?", (digest(token),)).fetchone()
        return dict(zip(("id","display_name","access_level"),row)) if row else None

def create_session(root, user_id, expires):
    import secrets
    token = secrets.token_hex(32)
    with connection(root) as db:
        db.execute("INSERT INTO sessions VALUES (?,?,?)", (digest(token),user_id,expires))
    return token

def read_session(root, token):
    import time
    with connection(root) as db:
        row = db.execute("SELECT u.id,u.display_name,u.access_level FROM users u JOIN sessions s ON s.user_id=u.id WHERE s.session_hash=? AND s.expires_at>?", (digest(token),int(time.time()))).fetchone()
        return dict(zip(("id","display_name","access_level"),row)) if row else None

def revoke_session(root, token):
    with connection(root) as db:
        db.execute("DELETE FROM sessions WHERE session_hash=?", (digest(token),))
