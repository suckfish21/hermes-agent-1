#!/usr/bin/env bash
# dispatcher_watchdog.sh — phantom-row detector for the kanban DB
#
# Watchdog that counts rows in the kanban tasks table where
# `body IS NULL OR body = ''` OR `created_by IS NULL OR created_by = ''`
# (the 2026-06-23 flood signature) and emits a signal when the count
# grows faster than the configured threshold within the configured
# rolling window.
#
# Designed to be cron-driven (every minute) and self-contained: pure
# bash + sqlite3, no Python dependency. Emits a single-line JSON
# signal to stdout that the auto_remediation handler surface can
# parse + route.
#
# Usage:
#   bash scripts/dispatcher_watchdog.sh               # one tick, default db
#   bash scripts/dispatcher_watchdog.sh --dry-run     # print count, no signal
#   HERMES_HOME=/path bash scripts/dispatcher_watchdog.sh
#   bash scripts/dispatcher_watchdog.sh --threshold 5 --window 5
#
# Exit codes:
#   0  — OK (no signal needed OR signal emitted successfully)
#   1  — tool error (sqlite3 missing, DB unreadable, …)
#   2  — threshold exceeded (signal emitted; cron-style exit)
#
# State file:
#   $HERMES_HOME/.dispatcher_watchdog.state
#   One JSON object per line, append-only. Each line is a timestamped
#   count snapshot. The script reads the last `window` snapshots to
#   compute the delta.

set -uo pipefail

# ── Args ────────────────────────────────────────────────────────────────────
DRY_RUN=0
THRESHOLD=5
WINDOW_MINUTES=5
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --threshold) THRESHOLD="$2"; shift 2 ;;
    --window) WINDOW_MINUTES="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,30p' "$0"
      exit 0
      ;;
    *) echo "dispatcher_watchdog: unknown arg: $1" >&2; exit 1 ;;
  esac
done

# ── Resolve HERMES_HOME / DB path ──────────────────────────────────────────
HERMES_HOME="${HERMES_HOME:-$HOME/.hermes}"
DB="$HERMES_HOME/kanban.db"
STATE="$HERMES_HOME/.dispatcher_watchdog.state"

# ── Sanity ─────────────────────────────────────────────────────────────────
if ! command -v sqlite3 >/dev/null 2>&1; then
  echo "dispatcher_watchdog: sqlite3 not found in PATH" >&2
  exit 1
fi

if [[ ! -f "$DB" ]]; then
  # No DB yet — nothing to watch. Exit clean.
  exit 0
fi

# ── Count phantom rows ─────────────────────────────────────────────────────
# The kanban flood signature: any row with body empty OR created_by empty.
# Mirrors the drain query from
# ~/.hermes/profiles/totum-operator/incidents/2026-06-23-task-flood.md
# but excludes done/archived so drained rows don't trip the alarm.
COUNT=$(sqlite3 "$DB" <<'SQL'
SELECT COUNT(*) FROM tasks
WHERE (body IS NULL OR TRIM(body) = ''
       OR created_by IS NULL OR TRIM(created_by) = '')
  AND status NOT IN ('done', 'archived');
SQL
)

# sqlite3 prints "0" or empty on failure; default to 0 for arithmetic.
COUNT="${COUNT:-0}"
NOW=$(date +%s)

# ── Append to state file (rotation: keep last WINDOW_MINUTES*2 lines) ───────
echo "{\"ts\":$NOW,\"count\":$COUNT}" >> "$STATE"

# Keep at most 2*WINDOW_MINUTES lines so the rolling window survives a
# missed tick. The cron frequency (1/min) means the rolling window is
# WINDOW_MINUTES ticks; we keep 2x to be safe across clock skew.
KEEP_LINES=$(( WINDOW_MINUTES * 2 + 10 ))
LINES=$(wc -l < "$STATE" 2>/dev/null || echo 0)
if (( LINES > KEEP_LINES )); then
  tail -n "$KEEP_LINES" "$STATE" > "$STATE.tmp" && mv "$STATE.tmp" "$STATE"
fi

# ── Compute delta over the rolling window ──────────────────────────────────
# Read snapshots within the last WINDOW_MINUTES minutes.
WINDOW_SECONDS=$(( WINDOW_MINUTES * 60 ))
MIN_TS=$(( NOW - WINDOW_SECONDS ))

OLDEST_IN_WINDOW_COUNT=$(awk -v min_ts="$MIN_TS" '
  BEGIN { first = 0; oldest = 0 }
  {
    # Crude JSON parse — our state lines only carry ts and count.
    # Split on commas and quote-prefix to extract digits.
    ts = 0; cnt = 0
    n = split($0, parts, ",")
    for (i = 1; i <= n; i++) {
      if (parts[i] ~ /"ts":/) {
        # Keep only digits; drop everything else.
        gsub(/[^0-9]+/, "", parts[i])
        ts = parts[i] + 0
      }
      if (parts[i] ~ /"count":/) {
        gsub(/[^0-9]+/, "", parts[i])
        cnt = parts[i] + 0
      }
    }
    if (ts >= min_ts) {
      if (first == 0) { oldest = cnt; first = 1 }
      else if (cnt < oldest) { oldest = cnt }
    }
  }
  END { print oldest }
' "$STATE")

# Delta = current count - oldest snapshot in window
DELTA=$(( COUNT - OLDEST_IN_WINDOW_COUNT ))
if (( DELTA < 0 )); then DELTA=0; fi

# ── Decide whether to emit a signal ────────────────────────────────────────
NOW_ISO=$(date -u +"%Y-%m-%dT%H:%M:%SZ")
SIGNAL_EMITTED=0

if (( COUNT > 0 && DELTA > THRESHOLD )); then
  if (( DRY_RUN )); then
    echo "[dry-run] would emit: count=$COUNT delta=$DELTA threshold=$THRESHOLD"
  else
    # Emit a single-line JSON signal on stdout that downstream handlers
    # (e.g. auto_remediation) can pick up. The shape matches the kanban
    # event log so the same router can dispatch it.
    printf '{"signal":"kanban.phantom_flood","ts":"%s","count":%d,"delta":%d,"threshold":%d,"window_minutes":%d,"db":"%s"}\n' \
      "$NOW_ISO" "$COUNT" "$DELTA" "$THRESHOLD" "$WINDOW_MINUTES" "$DB"
    SIGNAL_EMITTED=1
  fi
fi

# ── Always emit a status line on stderr for cron log visibility ────────────
echo "[$(date -u +%H:%M:%SZ)] count=$COUNT delta=$DELTA threshold=$THRESHOLD signal=$SIGNAL_EMITTED" >&2

if (( SIGNAL_EMITTED )); then exit 2; fi
exit 0
