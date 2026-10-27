import hashlib
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock

from dotenv import load_dotenv

from app.models import timestamp

load_dotenv()
mutation_lock = RLock()
SCHEMA_VERSION = 2


def now():
    return datetime.now(timezone.utc).isoformat()


def get_connection():
    path = Path(os.getenv("LEDGER_DB_PATH", "ledger.db")).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 30000")
    return connection


@contextmanager
def transaction():
    with mutation_lock:
        database = get_connection()
        try:
            database.execute("BEGIN IMMEDIATE")
            yield database
            database.commit()
        except Exception:
            database.rollback()
            raise
        finally:
            database.close()


SCHEMA = """
CREATE TABLE IF NOT EXISTS turns (
 id INTEGER PRIMARY KEY, user_id TEXT NOT NULL, session_id TEXT NOT NULL,
 client_turn_id TEXT, status TEXT NOT NULL DEFAULT 'pending'
 CHECK(status IN ('pending','processing','done','failed')), error TEXT, created_at TEXT NOT NULL,
 UNIQUE(user_id, client_turn_id));
CREATE TABLE IF NOT EXISTS messages (
 id INTEGER PRIMARY KEY, turn_id INTEGER NOT NULL REFERENCES turns(id) ON DELETE CASCADE,
 user_id TEXT NOT NULL, session_id TEXT NOT NULL, role TEXT NOT NULL CHECK(role IN ('user','assistant')),
 content TEXT NOT NULL, created_at TEXT NOT NULL, source_at TEXT, UNIQUE(turn_id, role));
CREATE TABLE IF NOT EXISTS chunks (
 id INTEGER PRIMARY KEY, message_id INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
 user_id TEXT NOT NULL, text TEXT NOT NULL, embedding BLOB NOT NULL, created_at TEXT NOT NULL,
 start_offset INTEGER NOT NULL, end_offset INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS memories (
 id INTEGER PRIMARY KEY, user_id TEXT NOT NULL, fact TEXT NOT NULL, embedding BLOB NOT NULL,
 kind TEXT NOT NULL CHECK(kind IN ('static','dynamic')), subject TEXT NOT NULL, attribute TEXT NOT NULL,
 recorded_at TEXT NOT NULL, valid_from TEXT, valid_to TEXT, event_at TEXT, expires_at TEXT,
 root_id INTEGER REFERENCES memories(id), previous_id INTEGER REFERENCES memories(id),
 is_latest INTEGER NOT NULL DEFAULT 1 CHECK(is_latest IN (0,1)),
 is_current INTEGER NOT NULL DEFAULT 1 CHECK(is_current IN (0,1)),
 truth_state TEXT NOT NULL DEFAULT 'supported' CHECK(truth_state IN ('supported','disputed','retracted')),
 confidence REAL CHECK(confidence BETWEEN 0 AND 1), is_inference INTEGER NOT NULL DEFAULT 0,
 deleted_at TEXT, merged_into_id INTEGER REFERENCES memories(id), expired_at TEXT,
 revision INTEGER NOT NULL DEFAULT 1,
 CHECK(valid_from IS NULL OR valid_to IS NULL OR valid_from < valid_to));
CREATE TABLE IF NOT EXISTS memory_links (
 from_memory_id INTEGER NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
 to_memory_id INTEGER NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
 relation TEXT NOT NULL CHECK(relation IN ('UPDATES','CORRECTS','EXTENDS','DERIVES','CONTRADICTS')),
 created_at TEXT NOT NULL, resolved_at TEXT,
 PRIMARY KEY(from_memory_id,to_memory_id,relation), CHECK(from_memory_id != to_memory_id));
CREATE TABLE IF NOT EXISTS memory_sources (
 id INTEGER PRIMARY KEY, memory_id INTEGER NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
 message_id INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
 chunk_id INTEGER REFERENCES chunks(id) ON DELETE SET NULL, evidence TEXT NOT NULL,
 recorded_at TEXT NOT NULL, source_at TEXT, UNIQUE(memory_id,message_id,evidence));
CREATE TABLE IF NOT EXISTS memory_revisions (
 memory_id INTEGER NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
 user_id TEXT NOT NULL, revision INTEGER NOT NULL, changed_at TEXT NOT NULL, payload TEXT NOT NULL,
 PRIMARY KEY(memory_id,revision));
CREATE TABLE IF NOT EXISTS profile_sections (
 user_id TEXT NOT NULL, kind TEXT NOT NULL CHECK(kind IN ('static','dynamic')),
 attribute TEXT NOT NULL, text TEXT NOT NULL DEFAULT '', memory_ids TEXT NOT NULL DEFAULT '[]',
 dirty INTEGER NOT NULL DEFAULT 1, updated_at TEXT, next_change_at TEXT, error TEXT,
 PRIMARY KEY(user_id,kind,attribute));
CREATE TABLE IF NOT EXISTS refresh_cursors (user_id TEXT PRIMARY KEY, memory_id INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS turns_user ON turns(user_id);
CREATE INDEX IF NOT EXISTS messages_user_session ON messages(user_id,session_id,id);
CREATE INDEX IF NOT EXISTS chunks_user ON chunks(user_id);
CREATE INDEX IF NOT EXISTS chunks_message ON chunks(message_id);
CREATE INDEX IF NOT EXISTS memories_entity ON memories(user_id,subject,attribute);
CREATE INDEX IF NOT EXISTS memories_time ON memories(user_id,valid_from,valid_to);
CREATE INDEX IF NOT EXISTS memories_event ON memories(user_id,event_at);
CREATE INDEX IF NOT EXISTS memories_recorded ON memories(user_id,recorded_at);
CREATE INDEX IF NOT EXISTS memories_expiry ON memories(user_id,expires_at);
CREATE INDEX IF NOT EXISTS memories_root ON memories(user_id,root_id,previous_id);
CREATE INDEX IF NOT EXISTS links_to ON memory_links(to_memory_id);
CREATE INDEX IF NOT EXISTS sources_message ON memory_sources(message_id);
CREATE INDEX IF NOT EXISTS revisions_time ON memory_revisions(user_id,changed_at);
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(fact,subject,attribute,content='memories',content_rowid='id');
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text,content='chunks',content_rowid='id');
CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
 INSERT INTO memories_fts(rowid,fact,subject,attribute) VALUES(new.id,new.fact,new.subject,new.attribute); END;
CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
 INSERT INTO memories_fts(memories_fts,rowid,fact,subject,attribute) VALUES('delete',old.id,old.fact,old.subject,old.attribute); END;
CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE OF fact,subject,attribute ON memories BEGIN
 INSERT INTO memories_fts(memories_fts,rowid,fact,subject,attribute) VALUES('delete',old.id,old.fact,old.subject,old.attribute);
 INSERT INTO memories_fts(rowid,fact,subject,attribute) VALUES(new.id,new.fact,new.subject,new.attribute); END;
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
 INSERT INTO chunks_fts(rowid,text) VALUES(new.id,new.text); END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
 INSERT INTO chunks_fts(chunks_fts,rowid,text) VALUES('delete',old.id,old.text); END;
"""


def create_schema(database):
    statement = ""
    for line in SCHEMA.splitlines(True):
        statement += line
        if sqlite3.complete_statement(statement):
            database.execute(statement)
            statement = ""
    for operation in ("INSERT", "UPDATE"):
        for table, condition in {
            "messages": "(SELECT user_id FROM turns WHERE id=NEW.turn_id) IS NOT NEW.user_id",
            "chunks": "(SELECT user_id FROM messages WHERE id=NEW.message_id) IS NOT NEW.user_id",
            "memory_links": "(SELECT user_id FROM memories WHERE id=NEW.from_memory_id) IS NOT (SELECT user_id FROM memories WHERE id=NEW.to_memory_id)",
            "memory_sources": """(SELECT user_id FROM memories WHERE id=NEW.memory_id) IS NOT
                (SELECT user_id FROM messages WHERE id=NEW.message_id) OR
                (SELECT role FROM messages WHERE id=NEW.message_id) IS NOT 'user' OR
                (NEW.chunk_id IS NOT NULL AND (SELECT message_id FROM chunks WHERE id=NEW.chunk_id) IS NOT NEW.message_id)""",
            "memory_revisions": "(SELECT user_id FROM memories WHERE id=NEW.memory_id) IS NOT NEW.user_id",
            "memories": """(NEW.root_id IS NOT NULL AND (SELECT user_id FROM memories WHERE id=NEW.root_id) IS NOT NEW.user_id)
                OR (NEW.previous_id IS NOT NULL AND (SELECT user_id FROM memories WHERE id=NEW.previous_id) IS NOT NEW.user_id)
                OR (NEW.merged_into_id IS NOT NULL AND (SELECT user_id FROM memories WHERE id=NEW.merged_into_id) IS NOT NEW.user_id)""",
        }.items():
            database.execute(f"""CREATE TRIGGER IF NOT EXISTS scope_{table}_{operation}
                BEFORE {operation} ON {table} WHEN {condition}
                BEGIN SELECT RAISE(ABORT, 'Cross-user or invalid source reference'); END""")
    database.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")


def init_db():
    with transaction() as database:
        version = database.execute("PRAGMA user_version").fetchone()[0]
        if version > SCHEMA_VERSION:
            raise RuntimeError("Database was created by a newer Ledger version")
        create_schema(database)


def memory_state(database, user_id):
    return tuple(
        tuple(tuple(row) for row in database.execute(sql, (user_id,)))
        for sql in (
            "SELECT id,revision FROM memories WHERE user_id=? ORDER BY id",
            """SELECT l.* FROM memory_links l JOIN memories m ON m.id=l.from_memory_id
           WHERE m.user_id=? ORDER BY 1,2,3""",
            """SELECT s.* FROM memory_sources s JOIN memories m ON m.id=s.memory_id
           WHERE m.user_id=? ORDER BY s.id""",
        )
    )


def state_token(database, user_id):
    return hashlib.sha256(repr(memory_state(database, user_id)).encode()).hexdigest()


def check_memory_state(database, user_id, expected):
    if memory_state(database, user_id) != expected:
        raise ValueError("User memories changed during processing; retry the operation")


def record_revision(database, memory_id, changed_at=None):
    row = dict(database.execute("SELECT * FROM memories WHERE id=?", (memory_id,)).fetchone())
    row.pop("embedding")
    database.execute(
        "INSERT INTO memory_revisions VALUES(?,?,?,?,?)",
        (memory_id, row["user_id"], row["revision"], changed_at or now(), json.dumps(row)),
    )


def mark_dirty(database, user_id, kind, attribute):
    database.execute(
        """INSERT INTO profile_sections(user_id,kind,attribute) VALUES(?,?,?)
        ON CONFLICT(user_id,kind,attribute) DO UPDATE SET dirty=1,error=NULL""",
        (user_id, kind, attribute),
    )


def change_memory(database, memory_id, user_id, changed_at=None, **values):
    allowed = {
        "truth_state",
        "is_current",
        "is_latest",
        "valid_from",
        "valid_to",
        "previous_id",
        "root_id",
        "deleted_at",
        "merged_into_id",
        "expired_at",
    }
    if not values or not values.keys() <= allowed:
        raise ValueError("Invalid memory mutation")
    row = database.execute(
        "SELECT * FROM memories WHERE id=? AND user_id=?", (memory_id, user_id)
    ).fetchone()
    if row is None:
        raise ValueError("Memory target does not belong to user")
    database.execute(
        "UPDATE memories SET "
        + ",".join(f"{key}=?" for key in values)
        + ",revision=revision+1 WHERE id=? AND user_id=?",
        (*values.values(), memory_id, user_id),
    )
    record_revision(database, memory_id, changed_at)
    mark_dirty(database, user_id, row["kind"], row["attribute"])


def turn_result(database, turn_id, user_id):
    turn = database.execute(
        "SELECT id,status,error FROM turns WHERE id=? AND user_id=?", (turn_id, user_id)
    ).fetchone()
    if turn is None:
        raise LookupError("Turn not found")
    ids = {
        row["role"]: row["id"]
        for row in database.execute(
            "SELECT id,role FROM messages WHERE turn_id=? AND user_id=?", (turn_id, user_id)
        )
    }
    return {
        "turn_id": turn["id"],
        "user_message_id": ids["user"],
        "assistant_message_id": ids["assistant"],
        "status": turn["status"],
        "error": turn["error"],
    }


def failed_turn_ids(database, user_id, known_at=None):
    return [
        row["id"]
        for row in database.execute(
            """SELECT id FROM turns WHERE user_id=? AND status='failed'
               AND (? IS NULL OR created_at<=?) ORDER BY id DESC LIMIT 10""",
            (user_id, known_at, known_at),
        )
    ]


def save_turn(request):
    with transaction() as database:
        at = now()
        cursor = database.execute(
            """INSERT INTO turns(user_id,session_id,client_turn_id,created_at)
            VALUES(?,?,?,?) ON CONFLICT(user_id,client_turn_id) DO NOTHING""",
            (request.user_id, request.session_id, request.client_turn_id, at),
        )
        turn_id = (
            cursor.lastrowid
            if cursor.rowcount
            else database.execute(
                "SELECT id FROM turns WHERE user_id=? AND client_turn_id=?",
                (request.user_id, request.client_turn_id),
            ).fetchone()[0]
        )
        if cursor.rowcount:
            for role, content in [
                ("user", request.user_message),
                ("assistant", request.assistant_message),
            ]:
                database.execute(
                    """INSERT INTO messages(turn_id,user_id,session_id,role,content,created_at,source_at)
                    VALUES(?,?,?,?,?,?,?)""",
                    (
                        turn_id,
                        request.user_id,
                        request.session_id,
                        role,
                        content,
                        at,
                        timestamp(request.source_at),
                    ),
                )
        return turn_result(database, turn_id, request.user_id)



