#!/usr/bin/env python3
"""Headless yt-dlp viral outlier & search-velocity scanner for Zenn long-form topics."""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BASE_DIR = Path.home() / "youtube-channel"
DEFAULT_SEED_FILE = BASE_DIR / "reference/seed_channels.json"
DEFAULT_OUT_JSON = BASE_DIR / "ideas/latest_outliers.json"
DEFAULT_OUT_MD = BASE_DIR / "ideas/latest_outliers.md"


def find_yt_dlp() -> str:
    """Locate yt-dlp inside the active Python venv or PATH."""
    sibling = Path(sys.executable).with_name("yt-dlp")
    if sibling.exists():
        return str(sibling)
    found = shutil.which("yt-dlp")
    if found:
        return found
    raise FileNotFoundError("yt-dlp not found. Install it in ~/youtube-channel/.venv.")


def run_yt_dlp_flat(yt_dlp_bin: str, target: str, limit: int) -> dict[str, Any] | None:
    """Run yt-dlp --flat-playlist --dump-single-json without any browser."""
    cmd = [
        yt_dlp_bin,
        "--flat-playlist",
        "--dump-single-json",
        "--no-warnings",
        "--ignore-errors",
        "--extractor-args",
        "youtubetab:approximate_date",
        "--playlist-end",
        str(limit),
        target,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if not res.stdout.strip():
        return None
    try:
        return json.loads(res.stdout)
    except json.JSONDecodeError:
        return None


def resolve_channel_videos_url(yt_dlp_bin: str, name: str, search_fallback: str) -> str | None:
    """Discover a channel's /videos URL via yt-dlp search when its configured handle fails."""
    data = run_yt_dlp_flat(yt_dlp_bin, f"ytsearch8:{search_fallback}", 8)
    if not data:
        return None
    target_low = name.lower().replace(" ", "")
    best_url: str | None = None
    for entry in data.get("entries") or []:
        if not isinstance(entry, dict):
            continue
        ch_url = entry.get("channel_url") or entry.get("uploader_url")
        ch_name = str(entry.get("channel") or entry.get("uploader") or "").lower().replace(" ", "")
        if not ch_url:
            continue
        if target_low in ch_name or ch_name in target_low:
            best_url = ch_url.rstrip("/") + "/videos"
            break
        if best_url is None:
            best_url = ch_url.rstrip("/") + "/videos"
    return best_url


def compute_age_days(entry: dict[str, Any], now_ts: float) -> tuple[int, bool]:
    """Compute video age in days from timestamp or upload_date; returns (days, is_estimated)."""
    ts = entry.get("timestamp") or entry.get("release_timestamp")
    if isinstance(ts, (int, float)) and ts > 0:
        return max(1, int((now_ts - float(ts)) / 86400.0)), False
    up = str(entry.get("upload_date") or "").strip()
    if len(up) == 8 and up.isdigit():
        try:
            dt = datetime.strptime(up, "%Y%m%d").replace(tzinfo=timezone.utc)
            return max(1, int((now_ts - dt.timestamp()) / 86400.0)), False
        except ValueError:
            pass
    return 365, True


def normalize_video_url(entry: dict[str, Any]) -> str:
    """Return a clean canonical YouTube watch URL."""
    url = str(entry.get("url") or entry.get("webpage_url") or "")
    if url.startswith("http"):
        return url
    vid = entry.get("id")
    return f"https://www.youtube.com/watch?v={vid}" if vid else ""


def scan_seed_channels(
    yt_dlp_bin: str,
    channels: list[dict[str, Any]],
    limit: int,
    min_duration_sec: int,
    threshold: float,
    now_ts: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Scan seed channels for long-form videos and flag >= threshold outliers."""
    channel_summaries: list[dict[str, Any]] = []
    outliers: list[dict[str, Any]] = []

    for ch in channels:
        name = ch.get("name", "Unknown")
        url = ch.get("url", "")
        data = run_yt_dlp_flat(yt_dlp_bin, url, limit) if url else None
        entries = (data or {}).get("entries") or []

        if len(entries) < 4 and ch.get("search_fallback"):
            resolved = resolve_channel_videos_url(yt_dlp_bin, name, str(ch["search_fallback"]))
            if resolved and resolved != url:
                url = resolved
                data = run_yt_dlp_flat(yt_dlp_bin, url, limit)
                entries = (data or {}).get("entries") or []

        longform: list[dict[str, Any]] = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            dur = entry.get("duration")
            views = entry.get("view_count")
            if not isinstance(dur, (int, float)) or dur <= min_duration_sec:
                continue
            if not isinstance(views, (int, float)) or views <= 0:
                continue
            age_days, age_est = compute_age_days(entry, now_ts)
            longform.append({
                "channel": name,
                "title": entry.get("title", ""),
                "url": normalize_video_url(entry),
                "duration_sec": int(dur),
                "views": int(views),
                "age_days": age_days,
                "date_estimated": age_est,
                "views_per_day": round(int(views) / max(1, age_days), 1),
            })

        if len(longform) < 4:
            channel_summaries.append({
                "channel": name,
                "url": url,
                "longform_count": len(longform),
                "median_views": None,
                "outlier_count": 0,
                "status": "insufficient_longform_videos",
            })
            continue

        median_views = int(statistics.median(item["views"] for item in longform))
        ch_outlier_count = 0
        for item in longform:
            mult = round(item["views"] / max(1, median_views), 2)
            item["channel_median_views"] = median_views
            item["outlier_multiplier"] = mult
            if mult >= threshold:
                ch_outlier_count += 1
                outliers.append(item)

        channel_summaries.append({
            "channel": name,
            "url": url,
            "longform_count": len(longform),
            "median_views": median_views,
            "outlier_count": ch_outlier_count,
            "status": "ok",
        })

    outliers.sort(key=lambda x: (x["outlier_multiplier"], x["views_per_day"]), reverse=True)
    return channel_summaries, outliers


def scan_search_queries(
    yt_dlp_bin: str,
    queries: list[str],
    limit: int,
    min_duration_sec: int,
    now_ts: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Scan search queries and rank long-form hits by views-per-day velocity."""
    query_rankings: list[dict[str, Any]] = []
    all_hits: list[dict[str, Any]] = []
    seen_urls: set[str] = set()

    for query in queries:
        data = run_yt_dlp_flat(yt_dlp_bin, f"ytsearch{limit}:{query}", limit)
        hits: list[dict[str, Any]] = []
        for entry in (data or {}).get("entries") or []:
            if not isinstance(entry, dict):
                continue
            dur = entry.get("duration")
            views = entry.get("view_count")
            if not isinstance(dur, (int, float)) or dur <= min_duration_sec:
                continue
            if not isinstance(views, (int, float)) or views <= 0:
                continue
            url = normalize_video_url(entry)
            age_days, age_est = compute_age_days(entry, now_ts)
            vpd = round(int(views) / max(1, age_days), 1)
            hit = {
                "query": query,
                "channel": entry.get("channel") or entry.get("uploader") or "Unknown",
                "title": entry.get("title", ""),
                "url": url,
                "duration_sec": int(dur),
                "views": int(views),
                "age_days": age_days,
                "date_estimated": age_est,
                "views_per_day": vpd,
            }
            hits.append(hit)
            if url not in seen_urls:
                seen_urls.add(url)
                all_hits.append(hit)

        hits.sort(key=lambda x: x["views_per_day"], reverse=True)
        top_vpd = hits[0]["views_per_day"] if hits else 0.0
        avg_vpd = round(statistics.mean(h["views_per_day"] for h in hits), 1) if hits else 0.0
        query_rankings.append({
            "query": query,
            "longform_hits": len(hits),
            "avg_views_per_day": avg_vpd,
            "top_views_per_day": top_vpd,
        })

    query_rankings.sort(key=lambda x: x["avg_views_per_day"], reverse=True)
    all_hits.sort(key=lambda x: x["views_per_day"], reverse=True)
    return query_rankings, all_hits


def render_markdown(report: dict[str, Any]) -> str:
    """Format outlier scan results as readable Markdown."""
    lines = [
        "# Zenn Viral Outlier & Search Velocity Report",
        "",
        f"- **Generated (UTC):** {report['generated_at']}",
        f"- **Min Duration:** > {report['min_duration_sec']}s (3+ min long-form)",
        f"- **Outlier Threshold:** >= {report['outlier_multiplier_threshold']}x channel median",
        "",
        "## Seed Channel Outliers (>= 2.5x Median)",
        "",
        "| Multiplier | Channel | Title | Views | Channel Median | Views/Day | Duration | URL |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for item in report["channel_outliers"][:25]:
        mins = f"{item['duration_sec'] // 60}:{item['duration_sec'] % 60:02d}"
        title = item["title"].replace("|", "/")
        lines.append(
            f"| **{item['outlier_multiplier']:.2f}x** | {item['channel']} | {title} | "
            f"{item['views']:,} | {item['channel_median_views']:,} | {item['views_per_day']:,.1f} | {mins} | {item['url']} |"
        )
    if not report["channel_outliers"]:
        lines.append("| - | - | No >= 2.5x outliers found in this scan window | - | - | - | - | - |")

    lines.extend([
        "",
        "## Seed Channel Medians",
        "",
        "| Channel | Long-Form Videos | Median Views | Outliers (>=2.5x) | Status |",
        "| --- | ---: | ---: | ---: | --- |",
    ])
    for ch in report["channel_summaries"]:
        med = f"{ch['median_views']:,}" if ch["median_views"] is not None else "N/A"
        lines.append(f"| {ch['channel']} | {ch['longform_count']} | {med} | {ch['outlier_count']} | {ch['status']} |")

    lines.extend([
        "",
        "## Search Queries Ranked by Views/Day Velocity",
        "",
        "| Query | Long-Form Hits | Avg Views/Day | Top Views/Day |",
        "| --- | ---: | ---: | ---: |",
    ])
    for qr in report["query_rankings"]:
        lines.append(
            f"| {qr['query']} | {qr['longform_hits']} | {qr['avg_views_per_day']:,.1f} | {qr['top_views_per_day']:,.1f} |"
        )

    lines.extend([
        "",
        "## Top Search-Query Videos by Views/Day",
        "",
        "| Views/Day | Query | Channel | Title | Views | Age (d) | URL |",
        "| ---: | --- | --- | --- | ---: | ---: | --- |",
    ])
    for hit in report["top_search_hits"][:20]:
        title = hit["title"].replace("|", "/")
        est = "~" if hit["date_estimated"] else ""
        lines.append(
            f"| **{hit['views_per_day']:,.1f}** | {hit['query']} | {hit['channel']} | "
            f"{title} | {hit['views']:,} | {est}{hit['age_days']} | {hit['url']} |"
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Scan seed channels and search queries for viral YouTube outliers.")
    parser.add_argument("--seed-file", type=Path, default=DEFAULT_SEED_FILE)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    parser.add_argument("--limit", type=int, default=40, help="Max videos per seed channel / search query (default: 40)")
    parser.add_argument("--min-duration", type=int, default=None, help="Minimum video duration in seconds (default: from seed file or 180)")
    parser.add_argument("--threshold", type=float, default=None, help="Outlier multiplier threshold (default: from seed file or 2.5)")
    args = parser.parse_args()

    seed = json.loads(args.seed_file.read_text(encoding="utf-8"))
    min_dur = args.min_duration if args.min_duration is not None else int(seed.get("min_duration_sec", 180))
    threshold = args.threshold if args.threshold is not None else float(seed.get("outlier_multiplier_threshold", 2.5))

    yt_dlp_bin = find_yt_dlp()
    now_ts = datetime.now(timezone.utc).timestamp()

    ch_summaries, ch_outliers = scan_seed_channels(
        yt_dlp_bin,
        seed.get("seed_channels", []),
        limit=args.limit,
        min_duration_sec=min_dur,
        threshold=threshold,
        now_ts=now_ts,
    )
    query_rankings, search_hits = scan_search_queries(
        yt_dlp_bin,
        seed.get("search_queries", []),
        limit=args.limit,
        min_duration_sec=min_dur,
        now_ts=now_ts,
    )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "limit_per_source": args.limit,
        "min_duration_sec": min_dur,
        "outlier_multiplier_threshold": threshold,
        "channel_summaries": ch_summaries,
        "channel_outliers": ch_outliers,
        "query_rankings": query_rankings,
        "top_search_hits": search_hits,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_text = render_markdown(report)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md_text, encoding="utf-8")

    print(md_text)


if __name__ == "__main__":
    main()
