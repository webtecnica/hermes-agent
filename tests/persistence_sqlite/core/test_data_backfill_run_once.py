"""Data backfills run at most once per store even when ``schema_version`` cannot advance (#162255).

On a runtime whose SQLite lacks FTS5 the migration chain deliberately never stamps
``schema_version`` (claiming current would lie). The version-gated DATA backfills therefore re-ran on
every writable open:

* v16's second UPDATE is a one-time heuristic for legacy rows. A re-open matched ordinary chats the
  current code wrote after the first pass, tagged them ``_delegate_from='__orphaned__'``, and that
  marker hides a row from every session picker while nothing ever removes it.
* v18 re-read ``sessions.json`` and v20 re-seeded ``session_model_usage``. ``INSERT OR IGNORE``
  compares the whole primary key, billing route included, so a re-seed after the session switched
  provider added a second whole-session usage row.

Each backfill now records its own ``state_meta`` progress marker in the same transaction, and v16's
orphan arm is bounded to the ``sessions`` rowids that existed when it first ran.
"""

from __future__ import annotations

import json
import sqlite3

import pytest

from persistence.sqlite import _schema
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._schema_ddl import SCHEMA_VERSION
from persistence.sqlite.conversation._store.messages import append_message
from persistence.sqlite.conversation._store.sessions import create_session, list_sessions_rich

_TOOL_CALL = [{"id": "call-1", "type": "function", "function": {"name": "ls", "arguments": "{}"}}]


@pytest.fixture
def without_fts5(monkeypatch):
    """Be a runtime without FTS5 (#13029) without needing such a SQLite build."""
    monkeypatch.setattr(_schema, "_sqlite_supports_fts5", lambda holder, cursor: False)


def _downgrade(db: StoreHolder, version: int) -> None:
    db._conn.execute("UPDATE schema_version SET version = ?", (version,))
    db._conn.commit()


def _version(path) -> int:
    with sqlite3.connect(path) as raw:
        return raw.execute("SELECT version FROM schema_version").fetchone()[0]


def _model_config(path, session_id: str):
    with sqlite3.connect(path) as raw:
        return raw.execute("SELECT model_config FROM sessions WHERE id = ?", (session_id,)).fetchone()[0]


def _write_cli_chat_with_tool_call(db: StoreHolder, session_id: str) -> None:
    """The shape an ordinary CLI turn leaves: untitled, few messages, one ``role='tool'`` row."""
    create_session(db, session_id, source="cli")
    append_message(db, session_id, "user", "list the repo")
    append_message(db, session_id, "assistant", None, tool_calls=_TOOL_CALL)
    append_message(db, session_id, "tool", "README.md", tool_name="ls", tool_call_id="call-1")


def _state(path) -> tuple:
    """Everything the data backfills may touch, for a whole-store idempotency comparison."""
    with sqlite3.connect(path) as raw:
        sessions = raw.execute(
            "SELECT id, model_config, title, message_count FROM sessions ORDER BY id").fetchall()
        usage = raw.execute(
            "SELECT session_id, model, billing_provider, billing_mode, task, input_tokens "
            "FROM session_model_usage ORDER BY session_id, model, billing_provider, billing_mode, task"
        ).fetchall()
    return sessions, usage


def test_a_chat_written_after_the_first_pass_stays_visible_across_reopens(tmp_path, without_fts5):
    path = tmp_path / "state.db"
    db = StoreHolder(db_path=path)
    _downgrade(db, 15)
    db.close()

    first = StoreHolder(db_path=path)
    try:
        _write_cli_chat_with_tool_call(first, "fresh-cli-chat")
        assert _model_config(path, "fresh-cli-chat") is None
    finally:
        first.close()

    reopened = StoreHolder(db_path=path)
    try:
        assert _model_config(path, "fresh-cli-chat") is None, "the re-open re-ran the v16 orphan heuristic"
        assert "fresh-cli-chat" in [s["id"] for s in list_sessions_rich(reopened)], "the chat left the picker"
        assert _version(path) == 15, "a no-FTS5 runtime must not claim the current version"
    finally:
        reopened.close()


def test_the_v20_usage_seed_does_not_duplicate_a_row_after_a_billing_route_switch(tmp_path, without_fts5):
    path = tmp_path / "state.db"
    db = StoreHolder(db_path=path)
    create_session(db, "billed", source="cli")
    db._conn.execute(
        "UPDATE sessions SET input_tokens = 1200, billing_provider = 'provider-a', "
        "billing_mode = 'per_token' WHERE id = 'billed'")
    db._conn.commit()
    _downgrade(db, 15)
    db.close()

    StoreHolder(db_path=path).close()  # first pass: seeds the provider-a row
    with sqlite3.connect(path) as raw:  # the session switches billing route, as the runtime records it
        raw.execute("UPDATE sessions SET billing_provider = 'provider-b', billing_mode = 'subscription' "
                    "WHERE id = 'billed'")
    StoreHolder(db_path=path).close()  # used to seed provider-b as a second whole-session row
    StoreHolder(db_path=path).close()

    with sqlite3.connect(path) as raw:
        rows = raw.execute(
            "SELECT billing_provider, billing_mode FROM session_model_usage WHERE session_id = 'billed'"
        ).fetchall()
    assert rows == [("provider-a", "per_token")], "the v20 seed ran again after the route switch"


def test_reopening_a_fts5_less_store_n_times_leaves_it_unchanged(tmp_path, without_fts5):
    path = tmp_path / "state.db"
    db = StoreHolder(db_path=path)
    _write_cli_chat_with_tool_call(db, "legacy-orphan")
    create_session(db, "billed", source="cli")
    db._conn.execute("UPDATE sessions SET input_tokens = 900, billing_provider = 'provider-a' "
                     "WHERE id = 'billed'")
    db._conn.commit()
    _downgrade(db, 15)
    db.close()

    StoreHolder(db_path=path).close()  # the first pass
    live = StoreHolder(db_path=path)  # ordinary use between opens, the part a re-open must not touch
    try:
        _write_cli_chat_with_tool_call(live, "written-after-the-first-pass")
        live._conn.execute("UPDATE sessions SET billing_provider = 'provider-b' WHERE id = 'billed'")
        live._conn.commit()
    finally:
        live.close()
    baseline = _state(path)
    for _ in range(3):
        StoreHolder(db_path=path).close()
    assert _state(path) == baseline, "a re-open changed the store"


def test_an_interrupted_first_pass_resumes_from_the_recorded_boundary(tmp_path, without_fts5):
    """The boundary is recorded before the UPDATE, so a lost done marker cannot widen it."""
    path = tmp_path / "state.db"
    db = StoreHolder(db_path=path)
    _write_cli_chat_with_tool_call(db, "legacy-orphan")
    _downgrade(db, 15)
    db.close()

    StoreHolder(db_path=path).close()  # the first pass records boundary + done
    live = StoreHolder(db_path=path)  # ordinary use, then the store dies before the done marker lands
    try:
        _write_cli_chat_with_tool_call(live, "written-after-the-first-pass")
    finally:
        live.close()
    with sqlite3.connect(path) as raw:
        raw.execute("DELETE FROM state_meta WHERE key = ?", ("delegate_orphan_backfill",))

    StoreHolder(db_path=path).close()  # re-runs the v16 block from the stored boundary

    assert _model_config(path, "written-after-the-first-pass") is None, "the resumed pass widened the boundary"


def test_a_legacy_orphan_row_is_still_tagged_on_the_first_pass(tmp_path, without_fts5):
    path = tmp_path / "state.db"
    db = StoreHolder(db_path=path)
    _write_cli_chat_with_tool_call(db, "legacy-orphan")
    assert _model_config(path, "legacy-orphan") is None
    _downgrade(db, 15)
    db.close()

    StoreHolder(db_path=path).close()

    assert json.loads(_model_config(path, "legacy-orphan"))["_delegate_from"] == "__orphaned__"
    reopened = StoreHolder(db_path=path)
    try:
        assert "legacy-orphan" not in [s["id"] for s in list_sessions_rich(reopened)]
    finally:
        reopened.close()
    assert _version(path) == 15


def test_the_current_schema_is_still_reached_where_fts5_exists(tmp_path):
    """Guard: the markers must not hold back the version stamp on an FTS5 runtime."""
    path = tmp_path / "state.db"
    db = StoreHolder(db_path=path)
    _downgrade(db, 15)
    db.close()
    StoreHolder(db_path=path).close()
    assert _version(path) == SCHEMA_VERSION
