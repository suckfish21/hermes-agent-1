"""Tests for the ``objective_id`` cross-reference column.

WAGS post-build review finding F1 on t_7bf90a0a: the OKR layer needs a
durable task \u2194 objective link so progress on a kanban task rolls up into
the right row of ``objectives.yaml``. This module covers the schema /
migration / read-side contract.

Acceptance criteria (from the F1 card body):

- Schema migration is additive (BC-9 compliant \u2014 no breaking change to
  existing rows).
- New column indexed for ``WHERE objective_id = ?`` queries.
- ``kanban_show(task_id)`` returns ``objective_id`` in result.
- Tests cover: existing rows unchanged, new rows can set objective_id,
  query by objective_id.
- No change to existing task API contracts.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


# ---------------------------------------------------------------------------
# Schema / migration
# ---------------------------------------------------------------------------

def test_objective_id_column_present_in_fresh_db(kanban_home):
    """Fresh-DB init must include ``objective_id`` so the column exists
    for new tasks without needing a migration pass."""
    with kb.connect() as conn:
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(tasks)")}
    assert "objective_id" in cols, (
        "objective_id column must be in SCHEMA_SQL for fresh DBs"
    )


def test_idx_tasks_objective_id_index_exists(kanban_home):
    """The reverse-lookup index must exist for ``WHERE objective_id = ?``
    to stay cheap on large boards."""
    with kb.connect() as conn:
        names = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type='index' AND tbl_name='tasks'"
            )
        }
    assert "idx_tasks_objective_id" in names


def test_objective_id_index_is_used_by_query_planner(kanban_home):
    """EXPLAIN QUERY PLAN must report the index when filtering by
    ``objective_id`` so we know the migration actually helps performance
    and isn't accidentally a no-op table scan."""
    with kb.connect() as conn:
        plan = conn.execute(
            "EXPLAIN QUERY PLAN "
            "SELECT id FROM tasks WHERE objective_id = ?",
            ("OBJ-001",),
        ).fetchall()
    # EXPLAIN QUERY PLAN rows have shape (id, parent, notused, detail).
    # The detail column carries the index / scan description; using
    # ``row[-1]`` keeps the assertion stable across sqlite versions.
    plan_text = " ".join(row[-1] for row in plan)
    assert "idx_tasks_objective_id" in plan_text, (
        f"planner didn't pick idx_tasks_objective_id; plan was {plan!r}"
    )


def test_migration_is_idempotent(kanban_home):
    """Re-running ``init_db`` on a DB that already has the column must
    not error and must not drop data. The ``_add_column_if_missing`` /
    ``IF NOT EXISTS`` pattern handles this for both the column and the
    index."""
    with kb.connect() as conn:
        kb.create_task(conn, title="survives", assignee="alice")
    # Second init is what the kernel does on every dispatch tick \u2014 must
    # be safe.
    kb.init_db()
    with kb.connect() as conn:
        tasks = kb.list_tasks(conn)
    assert len(tasks) == 1
    assert tasks[0].title == "survives"


def test_migration_backfills_legacy_db(tmp_path, monkeypatch):
    """Simulate a legacy DB created BEFORE this feature shipped (no
    ``objective_id`` column, no index). ``init_db`` must add both
    idempotently and leave existing rows intact with NULL objective_id."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    # Build a "pre-F1" DB by initializing, then surgically dropping the
    # objective_id column and its index. Mirrors what a real legacy
    # database would look like before the migration ran.
    kb.init_db()
    db_path = home / "kanban.db"
    conn = sqlite3.connect(str(db_path))
    try:
        # Drop the index (added in the same migration block as the
        # column). If the migration ran, dropping + re-adding on next
        # init is the round-trip we're testing.
        conn.execute("DROP INDEX IF EXISTS idx_tasks_objective_id")
        # SQLite supports ``ALTER TABLE DROP COLUMN`` from 3.35+, which
        # is universally available now; if it fails on an older SQLite
        # the test is skipped.
        try:
            conn.execute("ALTER TABLE tasks DROP COLUMN objective_id")
        except sqlite3.OperationalError as exc:
            pytest.skip(f"SQLite too old to drop column: {exc}")
        # Seed a legacy row BEFORE the migration runs again.
        conn.execute(
            "INSERT INTO tasks (id, title, body, status, priority, "
            "created_by, created_at, workspace_kind) "
            "VALUES (?, ?, ?, 'ready', 0, 'legacy', 1700000000, 'scratch')",
            ("legacy-1", "pre-F1 task", None),
        )
        conn.commit()
    finally:
        conn.close()

    # Now run the migration as a downstream dispatcher tick would.
    kb.init_db()

    # Verify the column was added back AND the legacy row survived
    # with objective_id = NULL.
    with kb.connect() as conn:
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(tasks)")}
        assert "objective_id" in cols
        indexes = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type='index' AND tbl_name='tasks'"
            )
        }
        assert "idx_tasks_objective_id" in indexes
        legacy = kb.get_task(conn, "legacy-1")
    assert legacy is not None
    assert legacy.title == "pre-F1 task"
    assert legacy.objective_id is None, (
        "legacy row must remain NULL after the migration backfills the column"
    )


# ---------------------------------------------------------------------------
# Task dataclass / create_task / list_tasks
# ---------------------------------------------------------------------------

def test_create_task_with_objective_id(kanban_home):
    with kb.connect() as conn:
        tid = kb.create_task(
            conn, title="ship OBJ-001", assignee="alice", objective_id="OBJ-001"
        )
        t = kb.get_task(conn, tid)
    assert t is not None
    assert t.objective_id == "OBJ-001"


def test_create_task_objective_id_defaults_to_none(kanban_home):
    """BC-9: tasks created without objective_id stay unlinked (NULL)."""
    with kb.connect() as conn:
        tid = kb.create_task(conn, title="routine", assignee="alice")
        t = kb.get_task(conn, tid)
    assert t is not None
    assert t.objective_id is None


def test_create_task_objective_id_whitespace_normalised_to_none(kanban_home):
    """Blank / whitespace-only values normalise to None so callers can
    pass an unset env var (``HERMES_OKR=``) without ending up with the
    literal string ``\"\"`` stored."""
    with kb.connect() as conn:
        tid_blank = kb.create_task(
            conn, title="blank", assignee="alice", objective_id=""
        )
        tid_ws = kb.create_task(
            conn, title="whitespace", assignee="alice", objective_id="   "
        )
        tid_tab = kb.create_task(
            conn, title="tab", assignee="alice", objective_id="\t\n"
        )
        t_blank = kb.get_task(conn, tid_blank)
        t_ws = kb.get_task(conn, tid_ws)
        t_tab = kb.get_task(conn, tid_tab)
    assert t_blank.objective_id is None
    assert t_ws.objective_id is None
    assert t_tab.objective_id is None


def test_create_task_objective_id_strips_surrounding_whitespace(kanban_home):
    """Realistic edge case: copy-pasted ``\"  OBJ-001  \"`` from a doc
    should land as ``OBJ-001`` not the whitespace-padded form."""
    with kb.connect() as conn:
        tid = kb.create_task(
            conn,
            title="trim me",
            assignee="alice",
            objective_id="  OBJ-001\n",
        )
        t = kb.get_task(conn, tid)
    assert t.objective_id == "OBJ-001"


def test_list_tasks_filters_by_objective_id(kanban_home):
    """The reverse-lookup query operators want: ``WHERE objective_id = ?``."""
    with kb.connect() as conn:
        kb.create_task(conn, title="a", assignee="alice", objective_id="OBJ-001")
        kb.create_task(conn, title="b", assignee="alice", objective_id="OBJ-001")
        kb.create_task(conn, title="c", assignee="alice", objective_id="OBJ-002")
        kb.create_task(conn, title="d", assignee="alice")  # unlinked
        obj1 = kb.list_tasks(conn, objective_id="OBJ-001")
        obj2 = kb.list_tasks(conn, objective_id="OBJ-002")
        unlinked = kb.list_tasks(conn, objective_id=None)
    assert sorted(t.title for t in obj1) == ["a", "b"]
    assert [t.title for t in obj2] == ["c"]
    assert len(unlinked) == 4


def test_list_tasks_blank_objective_id_filter_is_no_op(kanban_home):
    """Mirrors the create-side normalisation: a blank filter doesn't
    silently exclude everything (which would be the footgun if a caller
    passed ``HERMES_OBJECTIVE_ID=``)."""
    with kb.connect() as conn:
        kb.create_task(conn, title="a", assignee="alice", objective_id="OBJ-001")
        kb.create_task(conn, title="b", assignee="alice")  # unlinked
        all_tasks = kb.list_tasks(conn, objective_id="")
        all_tasks_ws = kb.list_tasks(conn, objective_id="   ")
    assert len(all_tasks) == 2
    assert len(all_tasks_ws) == 2


def test_task_objective_id_survives_round_trip(kanban_home):
    """End-to-end: write \u2192 read \u2192 write \u2192 read returns the same value
    on a row that has been touched (status change etc.)."""
    with kb.connect() as conn:
        tid = kb.create_task(
            conn, title="persist", assignee="alice", objective_id="OBJ-007"
        )
        kb.complete_task(conn, tid, summary="done")
        t = kb.get_task(conn, tid)
    assert t.objective_id == "OBJ-007"
    assert t.status == "done"


# ---------------------------------------------------------------------------
# build_worker_context surface
# ---------------------------------------------------------------------------

def test_build_worker_context_surfaces_objective_id(kanban_home):
    """Worker prompt must include the Objective header so a worker
    knows which OKR the task rolls up into."""
    with kb.connect() as conn:
        tid = kb.create_task(
            conn,
            title="okr-linked",
            assignee="alice",
            objective_id="OBJ-042",
            body="Do the thing",
        )
        ctx = kb.build_worker_context(conn, tid)
    assert "Objective: OBJ-042" in ctx


def test_build_worker_context_omits_objective_header_when_unlinked(kanban_home):
    """Routine unlinked tasks shouldn't see an Objective header at all \u2014
    keeps the prompt header block tidy."""
    with kb.connect() as conn:
        tid = kb.create_task(
            conn,
            title="routine",
            assignee="alice",
            body="Just maintenance",
        )
        ctx = kb.build_worker_context(conn, tid)
    assert "Objective:" not in ctx


# ---------------------------------------------------------------------------
# API-contract preservation (BC-9)
# ---------------------------------------------------------------------------

def test_existing_callers_without_objective_id_still_work(kanban_home):
    """The acceptance criterion 'no change to existing task API contracts':
    every existing create_task positional/kwarg usage must still pass
    and produce the same task shape (modulo the new optional field)."""
    with kb.connect() as conn:
        # All-existing call shape (no objective_id kwarg at all).
        tid = kb.create_task(
            conn,
            title="legacy-shape",
            assignee="alice",
            tenant="biz-a",
            priority=5,
            session_id="acp-1",
        )
        t = kb.get_task(conn, tid)
    assert t.objective_id is None
    assert t.tenant == "biz-a"
    assert t.priority == 5
    assert t.session_id == "acp-1"


def test_get_task_returns_objective_id_on_existing_row(kanban_home):
    """``kanban_show`` (which reads via ``get_task``) must surface the
    new field. Tested at the DB layer because the MCP / CLI layer is
    a thin wrapper around this."""
    with kb.connect() as conn:
        tid = kb.create_task(
            conn, title="t", assignee="alice", objective_id="OBJ-9"
        )
        t = kb.get_task(conn, tid)
    assert t.objective_id == "OBJ-9"


def test_created_event_records_objective_id_in_audit_payload(kanban_home):
    """The ``created`` task_event payload should record objective_id so
    downstream audit/replay can see the link was set at create time
    rather than later mutated."""
    with kb.connect() as conn:
        tid = kb.create_task(
            conn, title="audited", assignee="alice", objective_id="OBJ-AUDIT"
        )
        events = kb.list_events(conn, tid)
    created = [e for e in events if e.kind == "created"]
    assert created, "expected a 'created' event"
    assert created[0].payload.get("objective_id") == "OBJ-AUDIT"


def test_created_event_objective_id_none_for_unlinked(kanban_home):
    """Counterpart: unlinked tasks must record ``None`` (not the literal
    string ``\"None\"`` and not the field's absence) so consumers can
    rely on the key being present."""
    with kb.connect() as conn:
        tid = kb.create_task(conn, title="unlinked", assignee="alice")
        events = kb.list_events(conn, tid)
    created = [e for e in events if e.kind == "created"]
    assert created
    assert "objective_id" in created[0].payload
    assert created[0].payload["objective_id"] is None


# ---------------------------------------------------------------------------
# Combined / interaction tests
# ---------------------------------------------------------------------------

def test_objective_id_composes_with_other_filters(kanban_home):
    """The new filter must compose with existing list filters without
    one clobbering the other."""
    with kb.connect() as conn:
        kb.create_task(
            conn, title="match",
            assignee="alice", objective_id="OBJ-001", tenant="biz-a",
        )
        kb.create_task(
            conn, title="wrong-tenant",
            assignee="alice", objective_id="OBJ-001", tenant="biz-b",
        )
        kb.create_task(
            conn, title="wrong-obj",
            assignee="alice", objective_id="OBJ-002", tenant="biz-a",
        )
        kb.create_task(
            conn, title="unlinked",
            assignee="alice", tenant="biz-a",
        )
        matched = kb.list_tasks(
            conn, objective_id="OBJ-001", tenant="biz-a"
        )
    assert [t.title for t in matched] == ["match"]
