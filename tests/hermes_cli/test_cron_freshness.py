"""Tests for the cron last_status freshness overlay.

The freshness check promotes ``last_status`` from ``ok`` to ``overdue`` at
read time when a recurring job has missed at least one scheduled fire time
without having run since. This is the single source of truth for "ok !=
running" (Wags finding F-2026-06-23-006): the disk record still says ``ok``
(history is preserved), but every reader sees a synthetic ``overdue`` so
the digest stops lying.

These tests pin the contract:
  1. Synthetic interval: last_run_at = now − 3 × interval → overdue
  2. Synthetic interval: last_run_at = now − 1 × interval → ok
  3. Synthetic cron daily, last run 33h ago → overdue (today's 09:00
     fire missed — independent of total age)
  4. Re-running the check produces the same status (idempotent)
  5. Existing crons continue to report ok when actually running
  6. Paused / disabled / never-run / one-shot jobs are not flagged
  7. The disk record is NOT mutated by the read-time overlay
  8. mark_job_run resets overdue back to ok (successful run clears it)
"""

from argparse import Namespace
from datetime import datetime, timedelta

import pytest

from cron import jobs as cron_jobs
from cron.jobs import (
    _apply_freshness_overlay,
    _cron_schedule_period_minutes,
    _most_recent_missed_fire,
    _normalize_job_record,
    create_job,
    list_jobs,
    load_jobs,
    mark_job_run,
    save_jobs,
)
from hermes_cli.cron import cron_command
from hermes_time import now as real_now


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture()
def tmp_cron_dir(tmp_path, monkeypatch):
    """Mirror the fixture from test_cron.py so the disk-backed API works."""
    monkeypatch.setattr("cron.jobs.CRON_DIR", tmp_path / "cron")
    monkeypatch.setattr("cron.jobs.JOBS_FILE", tmp_path / "cron" / "jobs.json")
    monkeypatch.setattr("cron.jobs.OUTPUT_DIR", tmp_path / "cron" / "output")
    return tmp_path


@pytest.fixture()
def frozen_clock(monkeypatch):
    """Pin _hermes_now() to a deterministic instant so age math is exact."""
    fixed = real_now().replace(microsecond=0)
    monkeypatch.setattr("cron.jobs._hermes_now", lambda: fixed)
    return fixed


# =============================================================================
# Unit tests for the helpers (no disk)
# =============================================================================


class TestSchedulePeriodMinutes:
    """The period extractor is the foundation: if it returns the wrong
    number of minutes, every downstream freshness decision is wrong."""

    def test_interval_schedule_returns_minutes(self):
        assert _cron_schedule_period_minutes({"kind": "interval", "minutes": 30}) == 30.0

    def test_interval_with_zero_minutes_returns_none(self):
        # A 0-minute interval is malformed; treat as no signal so we don't
        # accidentally flag every job as overdue.
        assert _cron_schedule_period_minutes({"kind": "interval", "minutes": 0}) is None

    def test_one_shot_returns_none(self):
        # ``once`` jobs don't have a recurring expectation — flagging them
        # overdue would be a false positive.
        assert _cron_schedule_period_minutes(
            {"kind": "once", "run_at": "2026-06-23T15:00:00"}
        ) is None

    def test_cron_daily_returns_1440(self, frozen_clock):
        # 0 9 * * *  =  every day at 09:00  =  1440 minutes
        assert _cron_schedule_period_minutes(
            {"kind": "cron", "expr": "0 9 * * *"}
        ) == 1440.0

    def test_cron_weekly_returns_10080(self, frozen_clock):
        # 0 9 * * 1  =  every Monday at 09:00  =  10080 minutes (7 days)
        assert _cron_schedule_period_minutes(
            {"kind": "cron", "expr": "0 9 * * 1"}
        ) == 10080.0

    def test_non_dict_returns_none(self):
        assert _cron_schedule_period_minutes("every 30m") is None
        assert _cron_schedule_period_minutes(None) is None


class TestMostRecentMissedFire:
    """The freshness check is anchored on "expected fire time has passed and
    we haven't caught up" rather than on raw age. These tests pin the
    semantics of that anchor."""

    def test_interval_within_one_period_returns_none(self, frozen_clock):
        # Ran at 09:00, now is 09:14 (14m later). Next fire at 09:30 is
        # still in the future — nothing missed.
        last = frozen_clock - timedelta(minutes=14)
        sched = {"kind": "interval", "minutes": 30}
        assert _most_recent_missed_fire(sched, last.isoformat()) is None

    def test_interval_one_period_late_returns_missed_time(self, frozen_clock):
        # Last ran 31m ago. Next fire is at last + 30m = 1m ago.
        # Past the grace window — that's the missed fire.
        last = frozen_clock - timedelta(minutes=31)
        sched = {"kind": "interval", "minutes": 30}
        missed = _most_recent_missed_fire(sched, last.isoformat())
        # The missed fire should be last + period = 1m before now.
        expected_missed = last + timedelta(minutes=30)
        assert abs((missed - expected_missed).total_seconds()) < 1

    def test_interval_three_periods_late_returns_missed_time(self, frozen_clock):
        # Ran at 09:00, now is 10:05. Missed fire times: 09:30, 10:00.
        # Most recent missed = 10:00.
        last = frozen_clock - timedelta(minutes=65)
        sched = {"kind": "interval", "minutes": 30}
        missed = _most_recent_missed_fire(sched, last.isoformat())
        assert missed is not None
        expected_missed = frozen_clock - timedelta(minutes=5)
        assert abs((missed - expected_missed).total_seconds()) < 1

    def test_cron_daily_missed_yesterday_fire(self, frozen_clock):
        # Frozen at 2026-06-23 15:00. Daily at 09:00. Last ran
        # 2026-06-22 09:00. Today's 09:00 is 6h past — that's the
        # most recent missed fire.
        last = frozen_clock.replace(
            year=2026, month=6, day=22, hour=9, minute=0, second=0, microsecond=0
        )
        sched = {"kind": "cron", "expr": "0 9 * * *"}
        missed = _most_recent_missed_fire(sched, last.isoformat())
        assert missed is not None
        expected_missed = frozen_clock.replace(
            year=2026, month=6, day=23, hour=9, minute=0, second=0, microsecond=0
        )
        assert abs((missed - expected_missed).total_seconds()) < 1

    def test_cron_weekly_missed_run(self, frozen_clock):
        # Frozen at 2026-06-23 (Tuesday). Weekly on Monday. Last ran
        # 2026-06-15 (Monday a week before). This week's Monday
        # (2026-06-22) is the missed fire.
        last = frozen_clock.replace(
            year=2026, month=6, day=15, hour=9, minute=0, second=0, microsecond=0
        )
        sched = {"kind": "cron", "expr": "0 9 * * 1"}
        missed = _most_recent_missed_fire(sched, last.isoformat())
        assert missed is not None
        expected_missed = frozen_clock.replace(
            year=2026, month=6, day=22, hour=9, minute=0, second=0, microsecond=0
        )
        assert abs((missed - expected_missed).total_seconds()) < 1

    def test_cron_caught_up_returns_none(self, frozen_clock):
        # Last ran at exactly the most recent fire time. No missed fire.
        last = frozen_clock.replace(hour=9, minute=0, second=0, microsecond=0)
        sched = {"kind": "cron", "expr": "0 9 * * *"}
        assert _most_recent_missed_fire(sched, last.isoformat()) is None


class TestFreshnessOverlay:
    """Direct unit tests on the overlay function."""

    def _ok_job(self, **overrides):
        job = {
            "id": "test",
            "name": "test",
            "schedule": {"kind": "interval", "minutes": 30},
            "state": "scheduled",
            "enabled": True,
            "last_status": "ok",
            "last_run_at": (real_now() - timedelta(minutes=10)).isoformat(),
            "last_error": None,
        }
        job.update(overrides)
        return job

    def test_within_threshold_keeps_ok(self, frozen_clock):
        # 1 × period → ok (boundary case from task acceptance)
        job = self._ok_job(
            last_run_at=(frozen_clock - timedelta(minutes=30)).isoformat()
        )
        _apply_freshness_overlay(job)
        assert job["last_status"] == "ok"

    def test_three_times_interval_flips_to_overdue(self, frozen_clock):
        # Acceptance criterion: 3 × interval → overdue
        job = self._ok_job(
            last_run_at=(frozen_clock - timedelta(minutes=3 * 30)).isoformat()
        )
        _apply_freshness_overlay(job)
        assert job["last_status"] == "overdue"
        assert "missed fire" in job["last_error"]
        assert "interval=30m" in job["last_error"]

    def test_one_period_late_flips_to_overdue(self, frozen_clock):
        # Even a single missed fire is enough — the Wags finding was
        # specifically about jobs that miss *one* fire (33h ago for a
        # daily cron = today's 09:00 missed).
        # Last ran 31m ago = 1m past expected fire (past grace).
        job = self._ok_job(
            last_run_at=(frozen_clock - timedelta(minutes=31)).isoformat()
        )
        _apply_freshness_overlay(job)
        assert job["last_status"] == "overdue"

    def test_idempotent_when_already_overdue(self, frozen_clock):
        # Re-running on an already-overdue job is a no-op for the status
        # field (the error string is regenerated with the latest age but
        # doesn't change the verdict).
        job = self._ok_job(
            last_run_at=(frozen_clock - timedelta(hours=5)).isoformat()
        )
        _apply_freshness_overlay(job)
        first_status = job["last_status"]
        _apply_freshness_overlay(job)
        assert job["last_status"] == first_status == "overdue"

    def test_paused_job_is_not_flagged(self, frozen_clock):
        # A paused job that hasn't run in 3 × interval is intentionally
        # silent — flagging it would be noise.
        job = self._ok_job(
            state="paused",
            last_run_at=(frozen_clock - timedelta(hours=5)).isoformat(),
        )
        _apply_freshness_overlay(job)
        assert job["last_status"] == "ok"

    def test_disabled_job_is_not_flagged(self, frozen_clock):
        job = self._ok_job(
            enabled=False,
            last_run_at=(frozen_clock - timedelta(hours=5)).isoformat(),
        )
        _apply_freshness_overlay(job)
        assert job["last_status"] == "ok"

    def test_never_run_job_is_not_flagged(self, frozen_clock):
        # No ``last_run_at`` means we've never measured its cadence; the
        # overlay must not invent a value.
        job = self._ok_job(last_run_at=None)
        _apply_freshness_overlay(job)
        assert job["last_status"] == "ok"

    def test_one_shot_schedule_is_not_flagged(self, frozen_clock):
        # ``once`` jobs run a single time — flagging them overdue would
        # mean every completed one-shot is "overdue", which is nonsense.
        job = self._ok_job(
            schedule={"kind": "once", "run_at": "2026-06-23T15:00:00"},
            last_run_at=(frozen_clock - timedelta(days=30)).isoformat(),
        )
        _apply_freshness_overlay(job)
        assert job["last_status"] == "ok"

    def test_already_error_is_not_overwritten(self, frozen_clock):
        # ``last_status == "error"`` is a hard signal from the last run;
        # we don't second-guess it with a softer overdue verdict.
        job = self._ok_job(
            last_status="error",
            last_error="agent crashed",
            last_run_at=(frozen_clock - timedelta(hours=5)).isoformat(),
        )
        _apply_freshness_overlay(job)
        assert job["last_status"] == "error"
        assert job["last_error"] == "agent crashed"

    def test_does_not_mutate_disk_state(self, tmp_cron_dir, frozen_clock):
        """The overlay is purely a presentation-layer concern. The on-disk
        ``last_status`` must still read ``ok`` after we've flagged the
        normalized view as ``overdue`` — that way the next successful run
        cleanly resets the state without us having to also patch a stale
        ``overdue`` value back to ``ok``."""
        job = create_job(prompt="disk-state-check", schedule="every 30m")
        # Pretend the job ran successfully a long time ago.
        jobs = load_jobs()
        jobs[0]["last_run_at"] = (frozen_clock - timedelta(hours=5)).isoformat()
        jobs[0]["last_status"] = "ok"
        jobs[0]["last_error"] = None
        save_jobs(jobs)

        # Reader sees overdue.
        normalized = list_jobs()[0]
        assert normalized["last_status"] == "overdue"

        # But the disk record is untouched.
        raw = load_jobs()[0]
        assert raw["last_status"] == "ok"
        assert raw["last_error"] is None

    def test_normalize_invokes_overlay(self, tmp_cron_dir, frozen_clock):
        """`_normalize_job_record` is the gateway every reader goes through;
        confirm it actually applies the overlay so the test isolates the
        wiring (not just the helper)."""
        job = create_job(prompt="via-normalize", schedule="every 30m")
        jobs = load_jobs()
        jobs[0]["last_run_at"] = (frozen_clock - timedelta(hours=5)).isoformat()
        jobs[0]["last_status"] = "ok"
        save_jobs(jobs)

        normalized = _normalize_job_record(load_jobs()[0])
        assert normalized["last_status"] == "overdue"

    def test_mark_job_run_resets_overdue_to_ok(self, tmp_cron_dir, frozen_clock):
        """A successful run after a long gap must clear the overdue verdict
        back to ok, since the disk record gets a fresh ``last_status = ok``."""
        job = create_job(prompt="recovery", schedule="every 30m")
        jobs = load_jobs()
        jobs[0]["last_run_at"] = (frozen_clock - timedelta(hours=5)).isoformat()
        jobs[0]["last_status"] = "ok"
        save_jobs(jobs)

        # Reader sees overdue.
        assert list_jobs()[0]["last_status"] == "overdue"

        # Job runs successfully.
        mark_job_run(job["id"], success=True)

        # Freshly-stored record: last_run_at is "now" (the frozen clock),
        # so the next fire is still in the future and the overlay keeps
        # it as ok.
        normalized = list_jobs()[0]
        assert normalized["last_status"] == "ok"
        assert normalized["last_error"] is None


# =============================================================================
# End-to-end: cron list CLI rendering
# =============================================================================


class TestCronListOverdueRendering:
    """The CLI must surface overdue jobs in yellow (warning) rather than
    silently leaving them as green ok — the whole point of this fix."""

    def test_list_marks_overdue_job_yellow(self, tmp_cron_dir, frozen_clock, capsys):
        job = create_job(prompt="stale-job", schedule="every 30m")
        jobs = load_jobs()
        jobs[0]["last_run_at"] = (frozen_clock - timedelta(hours=5)).isoformat()
        jobs[0]["last_status"] = "ok"
        save_jobs(jobs)

        cron_command(Namespace(cron_command="list"))

        out = capsys.readouterr().out
        assert "overdue:" in out
        assert "missed fire" in out

    def test_list_keeps_healthy_job_green(self, tmp_cron_dir, frozen_clock, capsys):
        # A job that ran within its interval should still render as ``ok``
        # in green — the freshness check must not regress healthy jobs.
        job = create_job(prompt="healthy-job", schedule="every 30m")
        jobs = load_jobs()
        jobs[0]["last_run_at"] = (frozen_clock - timedelta(minutes=5)).isoformat()
        jobs[0]["last_status"] = "ok"
        save_jobs(jobs)

        cron_command(Namespace(cron_command="list"))

        out = capsys.readouterr().out
        # When status is ok, the renderer uses the bare "ok" string,
        # not "ok: <error>". Verify it appears without the error suffix.
        assert "ok" in out
        # And the overdue path is NOT taken.
        assert "overdue:" not in out

    def test_list_one_shot_job_never_flagged_overdue(
        self, tmp_cron_dir, frozen_clock, capsys
    ):
        # ``once`` jobs are not recurring — they must remain quiet even
        # long after they ran.
        from cron.jobs import parse_schedule

        sched = parse_schedule("2026-06-23T15:00:00")
        create_job(prompt="one-shot-job", schedule="2026-06-23T15:00:00")
        jobs = load_jobs()
        jobs[0]["schedule"] = sched  # force the "once" parse path
        jobs[0]["last_run_at"] = (frozen_clock - timedelta(days=30)).isoformat()
        jobs[0]["last_status"] = "ok"
        save_jobs(jobs)

        cron_command(Namespace(cron_command="list"))

        out = capsys.readouterr().out
        assert "overdue:" not in out