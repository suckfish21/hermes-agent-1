"""OKR (Objectives & Key Results) title resolver for the kanban worker-context.

The kanban DB stores a task's ``objective_id`` (e.g. ``OBJ-001``) but not the
matching OKR title — that lives in ``ventures/<slug>/objectives.yaml`` on the
totum-src side, or in a bare ``objectives.yaml`` next to a project. This module
resolves ``OBJ-NNN`` → title at read time so ``build_worker_context`` can
surface both id and title to a spawned worker.

Design notes
------------
* **No HTTP, no I/O fan-out.** The resolver walks the local filesystem from a
  given anchor (typically ``task.workspace_path``) upward, looking for an
  ``objectives.yaml`` file. This is the same pattern git uses to find ``.git``
  — cheap, deterministic, and works without network access. The hard latency
  budget for ``build_worker_context`` is ~50ms, which a single file read +
  YAML parse fits comfortably inside.
* **Soft-failure contract.** Every failure mode (file missing, malformed YAML,
  ``OBJ-NNN`` not in the file, anchor path unresolved) returns ``None`` — the
  caller then falls back to printing the id alone with a ``(title
  unresolved)`` marker. We never raise: this is a read-time enrichment, not
  a gate, and a missing OKR file should never block a worker from running.
* **Per-file cache keyed by (path, mtime).** Re-resolving the same
  ``OBJ-NNN`` in the same worker spawn is one cache hit, not one filesystem
  walk. The mtime check invalidates the cache when the operator edits
  ``objectives.yaml`` in the same process. We don't try to watch the file
  via inotify — that would outlive the worker's lifetime and complicate
  cleanup.
* **No totum-src coupling.** The totum-side resolver at
  ``core/objective_resolver.py`` is tied to ``core.venture_context``; this
  loader deliberately does NOT import it. hermes-agent runs in a generic
  environment where totum-src may not be present (CI, Docker images, remote
  backends) — the loader has to work in all of them.

Schema (mirrors totum-src/core/objective_resolver.py; we only consume the
``id`` and ``title`` fields so the two layers can drift on key_results
without breaking this resolver)::

    # objectives.yaml
    objectives:
      - id: OBJ-001
        title: Reach $25k MRR with floorless inventory optimization
        deadline: 2026-09-30
        status: active
        key_results: [...]
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import yaml

# Filename we look for at each level of the walk. Picked to match the
# totum-src convention; also accepted next to a project root.
_OBJECTIVES_FILENAME = "objectives.yaml"

# Hard cap on how many parent directories we walk. Stops a corrupted
# ``workspace_path`` (e.g. a file path, or ``/``) from turning into an
# unbounded filesystem scan. 8 levels is plenty — a kanban workspace
# lives ~3 levels below $HOME; cap gives headroom for nested projects
# and a totum-src-style ``ventures/<slug>/`` layout.
_MAX_WALK_DEPTH = 8

# Module-level cache: {(path, mtime): {obj_id: title}}. Module-level (not
# function-level) so it survives across calls within one worker spawn.
# A single kanban board might run dozens of workers in one Python process
# (the dispatcher), so caching is meaningful even though it's process-local.
_CACHE: dict[tuple[str, float], dict[str, str]] = {}


def _read_objectives_file(path: Path) -> Optional[dict[str, str]]:
    """Parse one ``objectives.yaml`` into ``{id: title}``.

    Returns ``None`` on any parse / structural failure. We never raise —
    this is a best-effort enrichment; the caller falls back to the id-only
    output. An empty / absent ``objectives:`` list is valid (returns
    ``{}``), since it distinguishes "yaml is fine, just no objectives
    tracked" from "yaml is broken".
    """
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return None

    cache_key = (str(path), mtime)
    if cache_key in _CACHE:
        return _CACHE[cache_key]

    try:
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except (OSError, yaml.YAMLError):
        # Malformed YAML or unreadable file — treat as "no objectives" so
        # the resolver still functions for other files in the walk.
        _CACHE[cache_key] = {}
        return {}

    if not isinstance(data, dict):
        _CACHE[cache_key] = {}
        return {}

    raw_list = data.get("objectives")
    if not isinstance(raw_list, list):
        _CACHE[cache_key] = {}
        return {}

    out: dict[str, str] = {}
    for entry in raw_list:
        if not isinstance(entry, dict):
            continue
        obj_id = entry.get("id")
        title = entry.get("title")
        if isinstance(obj_id, str) and isinstance(title, str):
            stripped_title = title.strip()
            if obj_id and stripped_title:
                # Last-write-wins on duplicate ids; the totum resolver
                # rejects duplicates as malformed, but we don't have that
                # guarantee in hermes-agent's broader install base.
                out[obj_id] = stripped_title
    _CACHE[cache_key] = out
    return out


def _walk_for_objectives(anchor: Path) -> list[dict[str, str]]:
    """Walk upward from ``anchor`` collecting any ``objectives.yaml`` we find.

    Returns a list of {id: title} dicts — one per file found — in walk order
    (deepest first). Callers can therefore prefer more-specific files (closer
    to the workspace) over more-generic ones (closer to ``$HOME``). On any
    filesystem error (anchor doesn't exist, permission denied mid-walk) we
    return whatever we've collected so far — soft-failure.
    """
    found: list[dict[str, str]] = []
    try:
        # Resolve the anchor to an absolute, filesystem-existing starting
        # point. If the anchor is a file (not a directory) we start from
        # its parent so a stray workspace_path doesn't anchor us at a
        # leaf. Nonexistent anchors still get walked: a workspace that
        # hasn't been created yet is a valid state.
        start = anchor.resolve() if anchor.exists() else anchor.absolute()
    except OSError:
        return found

    current = start if start.is_dir() else start.parent
    for _ in range(_MAX_WALK_DEPTH):
        if current == current.parent:
            # Hit the filesystem root; stop walking so we don't loop.
            break
        candidate = current / _OBJECTIVES_FILENAME
        parsed = _read_objectives_file(candidate)
        if parsed is not None:
            found.append(parsed)
            # Don't break — a venture might have a more-specific nested
            # objectives.yaml AND a parent-level one. Walk the full
            # budget; later entries override earlier ones in the merge.
        parent = current.parent
        if parent == current:
            break
        current = parent
    return found


def resolve_objective_title(
    objective_id: Optional[str],
    *,
    anchor: Optional[os.PathLike] = None,
    cwd: Optional[os.PathLike] = None,
) -> Optional[str]:
    """Resolve ``objective_id`` (e.g. ``OBJ-001``) to its title, or ``None``.

    Parameters
    ----------
    objective_id:
        The id to look up. ``None`` or empty → ``None`` (no work to do).
    anchor:
        A path the walk starts from — typically ``task.workspace_path``.
        ``None`` falls back to ``cwd`` then to the process's working
        directory. An anchor that doesn't exist on disk is acceptable
        (we just walk up from the unresolved path).
    cwd:
        Explicit override for the process cwd. Useful for tests; not
        normally needed at runtime.

    Returns
    -------
    The title string from the first matching ``objectives.yaml`` we find
    (deepest first), or ``None`` if no file in the walk contains the id,
    no file exists, the file is malformed, or ``objective_id`` is empty.

    Performance
    -----------
    Designed to fit the ~50ms latency budget for ``build_worker_context``.
    The walk is bounded at ``_MAX_WALK_DEPTH`` levels and each file read
    is a single small YAML document. The first call on a hot path
    (worker spawn) pays the full cost; subsequent calls in the same
    process hit the module-level cache.
    """
    if not objective_id:
        return None

    # Pick the walk anchor in priority order: explicit anchor > cwd >
    # process cwd. ``Path()`` operations on nonexistent paths are
    # safe — they just won't ``.exists()``, which our walk tolerates.
    if anchor is not None:
        start = Path(anchor)
    elif cwd is not None:
        start = Path(cwd)
    else:
        start = Path(os.getcwd())

    for table in _walk_for_objectives(start):
        title = table.get(objective_id)
        if title:
            return title
    return None


def clear_cache() -> None:
    """Drop the module-level resolution cache.

    Public for tests; the dispatcher should never need to call this
    because workers run in fresh subprocesses. Exposed anyway in case a
    long-lived process (e.g. the dashboard server) wants to force a
    re-read after editing ``objectives.yaml`` in place.
    """
    _CACHE.clear()
