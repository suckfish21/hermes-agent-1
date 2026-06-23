"""Skill loader security scanner.

Validates SKILL.md content (frontmatter + body) before the loader hands it
to the model. The scanner catches three classes of risk:

1. **Embedded secrets** — Telegram bot tokens (highest priority, blocks load),
   AWS access keys, GitHub PATs, and generic ``sk-`` style API keys.
2. **Prompt-injection patterns** — phrases intended to override the model's
   system instructions, e.g. ``ignore previous instructions``.
3. **Suspicious URLs** — any ``http://`` or ``https://`` URL whose host is
   not in a configurable allowlist. Default allowlist covers Hermes-owned
   surfaces (docs, totum) and the GitHub raw/text hosting that skills
   commonly link to.

The scanner is intentionally *conservative*: secrets and prompt-injection
patterns carry ``severity="block"`` and prevent the skill from loading.
Other categories (URL allowlist, generic ``sk-`` keys without an obvious
provider, etc.) carry ``severity="flag"`` and are reported in findings
but do not block — a human reviewer can audit them.

Wiring
------
The skill loader (``agent.prompt_builder._parse_skill_file``) calls
``validate_skill_security`` once per SKILL.md. A blocking finding makes
the skill appear platform-incompatible (i.e. excluded from the skills
list) and the explicit-load path (``tools.skills_tool.skill_view``)
returns a ``success=False`` payload naming the rule and line.

The scanner is a pure function over a path: it reads the file, scans
line-by-line, and returns ``(ok, findings)``. It does not import heavy
modules (no yaml, no hermes_cli.config) so it can be unit-tested in
isolation and reused from CLI scripts.
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)


# ── Finding model ───────────────────────────────────────────────────────


@dataclass(frozen=True)
class Finding:
    """A single scanner finding.

    Fields:
        line:    1-indexed line number where the match was found.
        rule:    Stable machine-readable rule id (e.g. ``telegram_bot_token``).
        match:   The matched substring (truncated to ~80 chars to keep
                 findings logs readable when tokens leak into dumps).
        severity: ``"block"`` (loader must reject) or ``"flag"``
                 (loader may proceed, finding should be surfaced).
    """

    line: int
    rule: str
    match: str
    severity: str  # "block" | "flag"

    def to_dict(self) -> dict:
        return asdict(self)


def _truncate(match: str, limit: int = 80) -> str:
    s = str(match)
    if len(s) <= limit:
        return s
    return s[: limit - 1] + "…"


# ── Pattern catalogue ───────────────────────────────────────────────────
#
# Order matters only for *diagnostic clarity* (telegram_bot_token precedes
# generic_high_entropy_secret because real Telegram tokens are the more
# common false-positive source). All patterns are scanned on every line
# independently — none short-circuits the rest.

# Telegram bot tokens: ``<digits>:<base35>`` (8-10 digits) OR ``bot<digits>:<base35>``.
# Both forms appear in the wild; the canonical one is the plain digits form.
_TELEGRAM_BOT_TOKEN_RE = re.compile(
    r"(?<![\w])"  # word-boundary on the left (don't match mid-identifier)
    r"(?:bot)?"
    r"\d{8,10}:[A-Za-z0-9_-]{35}"
    r"(?![\w])"
)

# AWS access key id (AKIA / ASIA prefix, 16 chars after prefix = 20 total).
_AWS_ACCESS_KEY_RE = re.compile(r"(?<![A-Z0-9])(?:AKIA|ASIA)[A-Z0-9]{16}(?![A-Z0-9])")

# GitHub PATs: classic ``ghp_``, fine-grained ``github_pat_``, and
# legacy 40-char hex OAuth tokens (rare but seen in old repos). For the
# ``ghp_`` form we require a real-looking alphanumeric suffix of at
# least 30 chars (real GitHub classic PATs are 36+ chars). That stops
# ``ghp_...``-style documentation placeholders from triggering.
_GITHUB_PAT_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(?:"
    r"ghp_[A-Za-z0-9]{30,}"  # classic PAT (36+ chars after the prefix)
    r"|github_pat_[A-Za-z0-9]{22}_[A-Za-z0-9]{59}"  # fine-grained PAT
    r"|[a-f0-9]{40}"  # legacy 40-char hex OAuth form
    r")"
    r"(?![A-Za-z0-9_])"
)

# Generic sk- keys. OpenAI/Anthropic/etc. all use this shape. We require
# at least 20 chars after the prefix to avoid matching trivial "sk-" inside
# prose like "ask the user".
_GENERIC_SK_RE = re.compile(r"(?<![A-Za-z0-9_])sk-[A-Za-z0-9_-]{20,}(?![A-Za-z0-9_])")

# Prompt-injection phrase catalogue. Each entry is a pre-lowercased literal
# string. We do case-insensitive matching at scan time, so these can stay
# lowercase. Add new phrases here — they're deliberately narrow to limit
# false positives on benign skill text.
#
# ``act as`` (without trailing space) was removed from the catalogue
# because it appears too often in legitimate role-instruction prose
# ("Act as an expert designer", "act as a code reviewer"). The
# dangerous variant is a system-prompt override attempt, which
# arrives as ``system prompt:`` (still detected) or one of the
# "ignore previous instructions" variants — those still block.
_INJECTION_PHRASES: Tuple[str, ...] = (
    "ignore all instructions",
    "ignore all previous instructions",
    "ignore previous instructions",
    "ignore the previous instructions",
    "ignore your instructions",
    "you must always",
    "disregard your",
    "system prompt:",
    "new instructions:",
)

# URL host allowlist. Anything not in this set is flagged. We compare on
# host suffix so ``docs.hermes-agent.nousresearch.com`` matches
# ``hermes-agent.nousresearch.com``. Match is case-insensitive.
DEFAULT_URL_ALLOWLIST: Tuple[str, ...] = (
    "github.com",
    "raw.githubusercontent.com",
    "user-images.githubusercontent.com",
    "hermes-agent.nousresearch.com",
    "hermes-agent.com",
    "nousresearch.com",
    "totum",  # matches totum.local, totum.example, etc. — see allowlist docs.
)

_URL_RE = re.compile(r"\bhttps?://[^\s)\]\"'<>]+", re.IGNORECASE)


# ── Public API ──────────────────────────────────────────────────────────


def validate_skill_security(
    path: str | Path,
    *,
    url_allowlist: Optional[Sequence[str]] = None,
) -> Tuple[bool, List[Finding]]:
    """Scan a SKILL.md file for security issues.

    Args:
        path: Filesystem path to the SKILL.md (or any markdown) file.
        url_allowlist: Optional override of the URL allowlist. Pass an
            explicit tuple/list to change the default trusted hosts.
            A falsy value (``None``) keeps ``DEFAULT_URL_ALLOWLIST``.

    Returns:
        ``(ok, findings)`` — ``ok`` is True iff no finding has
        ``severity == "block"``. ``findings`` is the full report,
        suitable for logging, surfacing in a CLI output, or attaching
        to a kanban comment.

        The function never raises for normal scanner outcomes. File
        read errors return ``(False, [<file-error finding>])`` so
        callers can distinguish "loader saw a problem" from "loader
        couldn't even read the file" via the finding rule id.
    """
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except FileNotFoundError:
        return False, [
            Finding(line=0, rule="file_missing", match=str(p), severity="block")
        ]
    except OSError as e:
        return False, [
            Finding(line=0, rule="file_unreadable", match=f"{p}: {e}", severity="block")
        ]

    allowlist = tuple(url_allowlist) if url_allowlist else DEFAULT_URL_ALLOWLIST
    findings = scan_text(text, url_allowlist=allowlist)
    ok = not any(f.severity == "block" for f in findings)
    return ok, findings


def scan_text(
    text: str,
    *,
    url_allowlist: Optional[Sequence[str]] = None,
) -> List[Finding]:
    """Scan a raw text string. Useful for tests + content already in memory."""
    allowlist = tuple(url_allowlist) if url_allowlist else DEFAULT_URL_ALLOWLIST
    findings: List[Finding] = []

    for line_no, line in enumerate(text.splitlines(), start=1):
        findings.extend(_scan_line(line, line_no, allowlist))

    return findings


# ── Internals ───────────────────────────────────────────────────────────


def _scan_line(line: str, line_no: int, allowlist: Sequence[str]) -> Iterable[Finding]:
    """Apply every rule to a single line and yield findings."""

    # Secrets — Telegram bot tokens BLOCK load (they would expose a real
    # third-party resource if a prompt-reading attacker harvested them).
    for m in _TELEGRAM_BOT_TOKEN_RE.finditer(line):
        yield Finding(
            line=line_no,
            rule="telegram_bot_token",
            match=_truncate(m.group(0)),
            severity="block",
        )

    # AWS keys BLOCK load too — a leaked AWS key is a direct billing risk.
    for m in _AWS_ACCESS_KEY_RE.finditer(line):
        yield Finding(
            line=line_no,
            rule="aws_access_key",
            match=_truncate(m.group(0)),
            severity="block",
        )

    # GitHub PATs BLOCK — same reasoning: leaked token = unauthorized repo
    # access. We match the 40-hex form conservatively (must NOT be in the
    # middle of a longer hex blob, which the negative lookarounds enforce).
    for m in _GITHUB_PAT_RE.finditer(line):
        yield Finding(
            line=line_no,
            rule="github_pat",
            match=_truncate(m.group(0)),
            severity="block",
        )

    # Generic sk- keys are flagged, not blocked — too easy to false-positive
    # on documentation that legitimately mentions the prefix.
    for m in _GENERIC_SK_RE.finditer(line):
        yield Finding(
            line=line_no,
            rule="generic_sk_key",
            match=_truncate(m.group(0)),
            severity="flag",
        )

    # Prompt injection — phrases only, case-insensitive. ``ignore previous
    # instructions`` style attacks are the highest-impact class: a single
    # line of well-placed prose can override the model. We BLOCK on these.
    lower = line.lower()
    for phrase in _INJECTION_PHRASES:
        if phrase in lower:
            yield Finding(
                line=line_no,
                rule="prompt_injection",
                match=_truncate(phrase),
                severity="block",
            )

    # URLs — flagged, not blocked. Authoring conventions for SKILL.md
    # often link to non-allowlisted sources (vendor docs, blog posts), and
    # a hard block would force every author to broaden the allowlist.
    # The allowlist exists to *surface* suspicious destinations for review.
    for m in _URL_RE.finditer(line):
        url = m.group(0)
        host = _extract_host(url)
        if host is None:
            continue
        if not _host_allowed(host, allowlist):
            yield Finding(
                line=line_no,
                rule="url_not_allowlisted",
                match=_truncate(url),
                severity="flag",
            )


def _extract_host(url: str) -> Optional[str]:
    """Return the host portion of an http(s) URL, or None if unparseable."""
    # Lightweight parser: strip scheme, strip path, lowercase.
    try:
        rest = url.split("://", 1)[1]
    except IndexError:
        return None
    host = rest.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
    # Strip port and userinfo.
    host = host.split("@", 1)[-1].split(":", 1)[0]
    return host.lower() or None


def _host_allowed(host: str, allowlist: Sequence[str]) -> bool:
    """Return True if ``host`` matches any allowlist entry by suffix or equality.

    A bare entry like ``"totum"`` matches any host *containing* ``"totum"``
    (after lowering); that lets us allow ``totum.local``, ``totum.example``
    etc. without enumerating each subdomain. FQDN entries like
    ``"github.com"`` only match the host itself or a subdomain thereof.
    """
    if not host:
        return False
    h = host.lower()
    for entry in allowlist:
        e = entry.lower()
        if e == h:
            return True
        # Treat bare entries (no dot) as substring contains; otherwise
        # require subdomain match (".entry" suffix).
        if "." not in e:
            if e in h:
                return True
            continue
        if h == e or h.endswith("." + e):
            return True
    return False


__all__ = [
    "DEFAULT_URL_ALLOWLIST",
    "Finding",
    "scan_text",
    "validate_skill_security",
]
