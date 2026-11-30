"""Single authoritative SQLite settings store, with automatic default initialization."""
import json
import os
import sqlite3
from pathlib import Path
from contextlib import contextmanager

DEFAULTS = {"render_devices": "auto", "ui": {"open_browser_on_start": True}}

@contextmanager
def connection(root):
    path = Path(root) / "settings.db"
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    os.close(fd)
    os.chmod(path, 0o600)
    db = sqlite3.connect(path, timeout=30)
    try:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY)")
        yield db
        db.commit()
    finally:
        db.close()

def initialize(db, root, defaults):
    if db.execute("SELECT 1 FROM metadata WHERE key='initialized'").fetchone():
        return
    config = defaults if defaults is not None else DEFAULTS
    if not isinstance(config, dict):
        raise ValueError("Settings must be a mapping")
    db.executemany("INSERT INTO settings VALUES (?, ?)", [(k, json.dumps(v)) for k,v in config.items()])
    db.execute("INSERT INTO metadata VALUES ('initialized')")

def load(root, defaults=None):
    with connection(root) as db:
        initialize(db, root, defaults)
        return {k: json.loads(v) for k,v in db.execute("SELECT key,value FROM settings")}

def save(root, config):
    with connection(root) as db:
        initialize(db, root, None)
        db.execute("DELETE FROM settings")
        db.executemany("INSERT INTO settings VALUES (?, ?)", [(k,json.dumps(v)) for k,v in config.items()])

def get_catalog(root, key):
    with connection(root) as db:
        db.execute("CREATE TABLE IF NOT EXISTS catalogs (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        row = db.execute("SELECT value FROM catalogs WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

def set_catalog(root, key, value):
    with connection(root) as db:
        db.execute("CREATE TABLE IF NOT EXISTS catalogs (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        db.execute("INSERT INTO catalogs VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, json.dumps(value)))
