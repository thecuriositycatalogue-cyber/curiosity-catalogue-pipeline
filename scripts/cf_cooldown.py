#!/usr/bin/env python3
"""24-hour Cloudflare Workers AI cooldown helper for cloud_render.yml.

Reads and updates a UTC ISO-8601 timestamp file (default: .cache/last_cf_generation.txt)
persisted via actions/cache so scheduled/manual runs skip calling Cloudflare Workers AI
when less than 24 hours have passed since the last successful frame generation.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import math
from pathlib import Path
import sys
from typing import Any

DEFAULT_CACHE_FILE = Path(".cache/last_cf_generation.txt")
DEFAULT_COOLDOWN_HOURS = 24.0


def parse_utc_timestamp(raw: str) -> datetime | None:
    """Parse an ISO-8601 UTC timestamp string, returning None if blank or invalid."""
    text = raw.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def format_utc_timestamp(dt: datetime) -> str:
    """Format a datetime as ISO-8601 UTC with trailing 'Z'."""
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def check_cooldown(
    cache_file: Path,
    *,
    cooldown_hours: float = DEFAULT_COOLDOWN_HOURS,
    force: bool = False,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Evaluate whether Cloudflare Workers AI may run based on the cached timestamp."""
    current = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    if force:
        return {
            "proceed": True,
            "reason": "force_run",
            "remaining_hours": 0,
            "remaining_minutes": 0,
            "total_remaining_minutes": 0,
            "last_timestamp": None,
        }

    if not cache_file.exists():
        return {
            "proceed": True,
            "reason": "no_cache_file",
            "remaining_hours": 0,
            "remaining_minutes": 0,
            "total_remaining_minutes": 0,
            "last_timestamp": None,
        }

    raw = cache_file.read_text(encoding="utf-8")
    last_dt = parse_utc_timestamp(raw)
    if last_dt is None:
        return {
            "proceed": True,
            "reason": "invalid_timestamp",
            "remaining_hours": 0,
            "remaining_minutes": 0,
            "total_remaining_minutes": 0,
            "last_timestamp": None,
        }

    elapsed = current - last_dt
    if elapsed.total_seconds() < 0:
        return {
            "proceed": True,
            "reason": "future_timestamp",
            "remaining_hours": 0,
            "remaining_minutes": 0,
            "total_remaining_minutes": 0,
            "last_timestamp": format_utc_timestamp(last_dt),
        }

    cooldown = timedelta(hours=cooldown_hours)
    if elapsed < cooldown:
        remaining = cooldown - elapsed
        total_minutes = max(1, int(math.ceil(remaining.total_seconds() / 60.0)))
        rem_hours, rem_minutes = divmod(total_minutes, 60)
        return {
            "proceed": False,
            "reason": "cooldown_active",
            "remaining_hours": rem_hours,
            "remaining_minutes": rem_minutes,
            "total_remaining_minutes": total_minutes,
            "last_timestamp": format_utc_timestamp(last_dt),
            "elapsed_hours": round(elapsed.total_seconds() / 3600.0, 2),
        }

    return {
        "proceed": True,
        "reason": "cooldown_elapsed",
        "remaining_hours": 0,
        "remaining_minutes": 0,
        "total_remaining_minutes": 0,
        "last_timestamp": format_utc_timestamp(last_dt),
        "elapsed_hours": round(elapsed.total_seconds() / 3600.0, 2),
    }


def record_timestamp(cache_file: Path, *, now: datetime | None = None) -> str:
    """Persist the current UTC timestamp to cache_file and return the written string."""
    ts = format_utc_timestamp(now or datetime.now(timezone.utc))
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(ts + "\n", encoding="utf-8")
    return ts


def _write_github_output(output_path: str | None, values: dict[str, str]) -> None:
    if not output_path:
        return
    with open(output_path, "a", encoding="utf-8") as fh:
        for key, val in values.items():
            fh.write(f"{key}={val}\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Check or record the 24h Cloudflare Workers AI cooldown timestamp.")
    sub = parser.add_subparsers(dest="command", required=True)

    check_p = sub.add_parser("check", help="Check whether 24h cooldown has elapsed.")
    check_p.add_argument("--cache-file", type=Path, default=DEFAULT_CACHE_FILE)
    check_p.add_argument("--cooldown-hours", type=float, default=DEFAULT_COOLDOWN_HOURS)
    check_p.add_argument("--force", action="store_true", help="Bypass cooldown check.")
    check_p.add_argument("--github-output", default="", help="Path to $GITHUB_OUTPUT.")

    rec_p = sub.add_parser("record", help="Record current UTC timestamp after frame generation succeeds.")
    rec_p.add_argument("--cache-file", type=Path, default=DEFAULT_CACHE_FILE)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "check":
        result = check_cooldown(
            args.cache_file,
            cooldown_hours=args.cooldown_hours,
            force=args.force,
        )
        proceed_str = "true" if result["proceed"] else "false"
        _write_github_output(
            args.github_output or None,
            {
                "proceed": proceed_str,
                "remaining_minutes": str(result["total_remaining_minutes"]),
            },
        )
        if not result["proceed"]:
            print(
                f"Cloudflare Workers AI cooldown active: {result['remaining_hours']}h "
                f"{result['remaining_minutes']}m remaining until 24h window resets "
                f"(last successful generation: {result['last_timestamp']}). "
                "Exiting cleanly without calling Cloudflare.",
                flush=True,
            )
            return 0
        print(
            f"Cloudflare cooldown check passed (reason={result['reason']}, "
            f"last_timestamp={result['last_timestamp']}).",
            flush=True,
        )
        return 0

    if args.command == "record":
        ts = record_timestamp(args.cache_file)
        print(f"Recorded successful Cloudflare generation timestamp: {ts} -> {args.cache_file}", flush=True)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
