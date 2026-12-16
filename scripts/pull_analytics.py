#!/usr/bin/env python3
"""Pull YouTube Analytics v2 performance, retention, and US watch-time share for The Curiosity Catalogue."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from upload_youtube import (  # noqa: E402
    DEFAULT_CLIENT_SECRETS,
    DEFAULT_TOKEN_FILE,
    get_credentials,
)

BASE_DIR = Path.home() / "youtube-channel"
DEFAULT_OUT_MD = BASE_DIR / "ideas/latest_analytics.md"
DEFAULT_OUT_JSON = BASE_DIR / "ideas/latest_analytics.json"
CORE_METRICS = "views,estimatedMinutesWatched,averageViewDuration,averageViewPercentage,subscribersGained"


def fmt_mmss(seconds: float | int | None) -> str:
    """Format duration in seconds as M:SS."""
    if not seconds:
        return "0:00"
    total = max(0, int(round(float(seconds))))
    return f"{total // 60}:{total % 60:02d}"


def parse_analytics_rows(resp: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert YouTube Analytics API columnHeaders + rows response into a list of dicts."""
    headers = [col.get("name", f"col_{i}") for i, col in enumerate(resp.get("columnHeaders") or [])]
    rows: list[dict[str, Any]] = []
    for raw_row in resp.get("rows") or []:
        rows.append({headers[i]: raw_row[i] for i in range(min(len(headers), len(raw_row)))})
    return rows


def fetch_channel_videos(youtube: Any, limit: int = 50) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Fetch connected channel metadata and recent uploaded videos mapped by video ID."""
    ch_resp = youtube.channels().list(part="snippet,contentDetails,statistics", mine=True).execute()
    items = ch_resp.get("items") or []
    if not items:
        raise RuntimeError("Authenticated account has no YouTube channel associated with it.")
    ch = items[0]
    channel_info = {
        "channel_id": ch.get("id", ""),
        "channel_title": ch.get("snippet", {}).get("title", ""),
        "subscriber_count": int(ch.get("statistics", {}).get("subscriberCount") or 0),
        "total_views": int(ch.get("statistics", {}).get("viewCount") or 0),
        "video_count": int(ch.get("statistics", {}).get("videoCount") or 0),
    }

    uploads_id = ch.get("contentDetails", {}).get("relatedPlaylists", {}).get("uploads")
    videos_map: dict[str, dict[str, Any]] = {}
    if not uploads_id:
        return channel_info, videos_map

    video_ids: list[str] = []
    page_token: str | None = None
    while len(video_ids) < limit:
        pl_resp = youtube.playlistItems().list(
            part="contentDetails",
            playlistId=uploads_id,
            maxResults=min(50, limit - len(video_ids)),
            pageToken=page_token,
        ).execute()
        for item in pl_resp.get("items") or []:
            vid = item.get("contentDetails", {}).get("videoId")
            if vid:
                video_ids.append(vid)
        page_token = pl_resp.get("nextPageToken")
        if not page_token:
            break

    for start in range(0, len(video_ids), 50):
        batch = video_ids[start : start + 50]
        v_resp = youtube.videos().list(part="snippet,status,statistics", id=",".join(batch)).execute()
        for v in v_resp.get("items") or []:
            vid = v.get("id", "")
            sn = v.get("snippet") or {}
            st = v.get("status") or {}
            stats = v.get("statistics") or {}
            videos_map[vid] = {
                "video_id": vid,
                "title": sn.get("title", vid),
                "published_at": sn.get("publishedAt", ""),
                "privacy": st.get("privacyStatus", ""),
                "publish_at": st.get("publishAt", ""),
                "default_language": sn.get("defaultLanguage", ""),
                "lifetime_views": int(stats.get("viewCount") or 0),
            }

    return channel_info, videos_map


def query_analytics(
    yt_analytics: Any,
    start_date: str,
    end_date: str,
    *,
    dimensions: str | None = None,
    filters: str | None = None,
    sort: str | None = None,
    max_results: int | None = None,
) -> list[dict[str, Any]]:
    """Run a YouTube Analytics v2 reports.query call and return normalized row dicts."""
    params: dict[str, Any] = {
        "ids": "channel==MINE",
        "startDate": start_date,
        "endDate": end_date,
        "metrics": CORE_METRICS,
    }
    if dimensions:
        params["dimensions"] = dimensions
    if filters:
        params["filters"] = filters
    if sort:
        params["sort"] = sort
    if max_results is not None:
        params["maxResults"] = max_results

    resp = yt_analytics.reports().query(**params).execute()
    return parse_analytics_rows(resp)


def safe_pct(part: float, whole: float) -> float:
    return round((part / whole) * 100.0, 2) if whole > 0 else 0.0


def build_report(
    channel_info: dict[str, Any],
    videos_map: dict[str, dict[str, Any]],
    start_date: str,
    end_date: str,
    days: int,
    overall_rows: list[dict[str, Any]],
    country_rows: list[dict[str, Any]],
    video_rows: list[dict[str, Any]],
    video_us_rows: list[dict[str, Any]],
    focus_video: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], str]:
    """Assemble structured analytics JSON payload and markdown report."""
    overall = overall_rows[0] if overall_rows else {
        "views": 0,
        "estimatedMinutesWatched": 0,
        "averageViewDuration": 0,
        "averageViewPercentage": 0.0,
        "subscribersGained": 0,
    }

    total_watch_min = float(overall.get("estimatedMinutesWatched") or 0.0)
    total_views = int(overall.get("views") or 0)

    countries: list[dict[str, Any]] = []
    us_summary = {
        "country": "US",
        "views": 0,
        "estimatedMinutesWatched": 0.0,
        "watch_time_share_pct": 0.0,
        "views_share_pct": 0.0,
        "averageViewDuration": 0.0,
        "averageViewPercentage": 0.0,
        "subscribersGained": 0,
    }
    denom_min = total_watch_min if total_watch_min > 0 else sum(float(r.get("estimatedMinutesWatched") or 0.0) for r in country_rows)
    denom_views = total_views if total_views > 0 else sum(int(r.get("views") or 0) for r in country_rows)

    for row in country_rows:
        code = str(row.get("country", ""))
        c_min = float(row.get("estimatedMinutesWatched") or 0.0)
        c_views = int(row.get("views") or 0)
        entry = {
            "country": code,
            "views": c_views,
            "estimatedMinutesWatched": round(c_min, 1),
            "watch_time_share_pct": safe_pct(c_min, denom_min),
            "views_share_pct": safe_pct(c_views, denom_views),
            "averageViewDuration": round(float(row.get("averageViewDuration") or 0.0), 1),
            "averageViewPercentage": round(float(row.get("averageViewPercentage") or 0.0), 2),
            "subscribersGained": int(row.get("subscribersGained") or 0),
        }
        countries.append(entry)
        if code == "US":
            us_summary = entry

    us_by_vid = {str(r.get("video", "")): r for r in video_us_rows}
    per_video: list[dict[str, Any]] = []
    for row in video_rows:
        vid = str(row.get("video", ""))
        meta = videos_map.get(vid, {})
        v_min = float(row.get("estimatedMinutesWatched") or 0.0)
        v_views = int(row.get("views") or 0)
        us_r = us_by_vid.get(vid, {})
        us_min = float(us_r.get("estimatedMinutesWatched") or 0.0)
        us_views = int(us_r.get("views") or 0)
        per_video.append({
            "video_id": vid,
            "title": meta.get("title", vid),
            "privacy": meta.get("privacy", ""),
            "views": v_views,
            "estimatedMinutesWatched": round(v_min, 1),
            "averageViewDuration": round(float(row.get("averageViewDuration") or 0.0), 1),
            "averageViewPercentage": round(float(row.get("averageViewPercentage") or 0.0), 2),
            "subscribersGained": int(row.get("subscribersGained") or 0),
            "us_views": us_views,
            "us_minutes_watched": round(us_min, 1),
            "us_watch_time_share_pct": safe_pct(us_min, v_min),
            "us_avg_view_percentage": round(float(us_r.get("averageViewPercentage") or 0.0), 2),
        })

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "window_days": days,
        "start_date": start_date,
        "end_date": end_date,
        "channel": channel_info,
        "overall": {
            "views": total_views,
            "estimatedMinutesWatched": round(total_watch_min, 1),
            "averageViewDuration": round(float(overall.get("averageViewDuration") or 0.0), 1),
            "averageViewPercentage": round(float(overall.get("averageViewPercentage") or 0.0), 2),
            "subscribersGained": int(overall.get("subscribersGained") or 0),
        },
        "us_audience": us_summary,
        "countries": countries,
        "videos": per_video,
        "focus_video": focus_video,
    }

    lines = [
        f"# YouTube Analytics Report — {channel_info['channel_title']}",
        "",
        f"- **Generated (UTC):** {payload['generated_at_utc']}",
        f"- **Window:** Last {days} days (`{start_date}` to `{end_date}`)",
        f"- **Channel ID:** `{channel_info['channel_id']}` | **Subscribers:** {channel_info['subscriber_count']:,}",
        "",
        "## 1. Overall Channel Performance & US Watch-Time Share",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| **Views ({days}d)** | {total_views:,} |",
        f"| **Estimated Watch Time (min)** | {total_watch_min:,.1f} |",
        f"| **Average View Duration (AVD)** | {fmt_mmss(overall.get('averageViewDuration'))} ({float(overall.get('averageViewDuration') or 0):.1f}s) |",
        f"| **Average Retention (%)** | {float(overall.get('averageViewPercentage') or 0):.2f}% |",
        f"| **Subscribers Gained ({days}d)** | {int(overall.get('subscribersGained') or 0):+,} |",
        f"| **United States (`US`) Watch-Time Share** | **{us_summary['watch_time_share_pct']:.2f}%** ({us_summary['estimatedMinutesWatched']:,.1f} min) |",
        f"| **United States (`US`) Retention (%)** | {us_summary['averageViewPercentage']:.2f}% ({fmt_mmss(us_summary['averageViewDuration'])} AVD) |",
        "",
        "## 2. Geographic Watch-Time Breakdown (Top Countries)",
        "",
        "| Country | Watch Time (min) | Watch-Time Share | Views | AVD | Retention % | Subs Gained |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    if countries:
        for c in countries[:15]:
            lines.append(
                f"| `{c['country']}` | {c['estimatedMinutesWatched']:,.1f} | {c['watch_time_share_pct']:.2f}% | "
                f"{c['views']:,} | {fmt_mmss(c['averageViewDuration'])} | {c['averageViewPercentage']:.2f}% | {c['subscribersGained']:+,} |"
            )
    else:
        lines.append("| - | 0.0 | 0.00% | 0 | 0:00 | 0.00% | 0 |")

    lines.extend([
        "",
        f"## 3. Per-Video Performance & US Retention (Last {days} Days)",
        "",
        "| Video | Views | Watch Time (min) | AVD | Retention % | US Watch-Time Share | US Retention % | Subs |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    if per_video:
        for v in per_video:
            title_clean = str(v["title"]).replace("|", "/")
            lines.append(
                f"| [{title_clean}](https://www.youtube.com/watch?v={v['video_id']}) | {v['views']:,} | "
                f"{v['estimatedMinutesWatched']:,.1f} | {fmt_mmss(v['averageViewDuration'])} | {v['averageViewPercentage']:.2f}% | "
                f"**{v['us_watch_time_share_pct']:.2f}%** | {v['us_avg_view_percentage']:.2f}% | {v['subscribersGained']:+,} |"
            )
    else:
        lines.append("| No video traffic recorded in this window yet | 0 | 0.0 | 0:00 | 0.00% | 0.00% | 0.00% | 0 |")

    if focus_video:
        fv_overall = focus_video.get("overall") or {}
        fv_countries = focus_video.get("countries") or []
        fv_us = next((c for c in fv_countries if c.get("country") == "US"), None)
        fv_total_min = float(fv_overall.get("estimatedMinutesWatched") or 0.0)
        fv_us_share = safe_pct(float(fv_us.get("estimatedMinutesWatched") or 0.0), fv_total_min) if fv_us else 0.0
        lines.extend([
            "",
            f"## 4. Focused Video Breakdown (`{focus_video['video_id']}`)",
            f"- **Title:** {focus_video.get('title', focus_video['video_id'])}",
            f"- **Views:** {int(fv_overall.get('views') or 0):,} | **Watch Time:** {fv_total_min:,.1f} min | "
            f"**AVD:** {fmt_mmss(fv_overall.get('averageViewDuration'))} | **Retention:** {float(fv_overall.get('averageViewPercentage') or 0):.2f}%",
            f"- **US Watch-Time Share:** {fv_us_share:.2f}%",
        ])

    lines.extend([
        "",
        "## 5. Virality Architect Feedback Notes",
        "- Prioritize hooks, titles, and act pacing patterns from videos holding `>= 45%–50%+` retention and the highest **US watch-time share (%)**.",
        "- If **US watch-time share** is below target or US retention trails overall retention, tighten `0:00–0:30` US cultural hooks and pattern interrupts in `yt-virality-architect`.",
        "",
    ])

    return payload, "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pull YouTube Analytics v2 metrics and US watch-time share.")
    parser.add_argument("--days", type=int, default=28, help="Trailing day window to query (default: 28)")
    parser.add_argument("--video-id", help="Optional specific YouTube video ID to inspect in detail")
    parser.add_argument("--max-videos", type=int, default=50, help="Max videos to fetch from channel & analytics")
    parser.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--client-secrets", type=Path, default=DEFAULT_CLIENT_SECRETS)
    parser.add_argument("--token", "--token-file", dest="token", type=Path, default=DEFAULT_TOKEN_FILE)
    parser.add_argument("--auth-mode", choices=["auto", "local", "console"], default="auto")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    creds = get_credentials(args.client_secrets, args.token, auth_mode=args.auth_mode)
    required_scope = "https://www.googleapis.com/auth/yt-analytics.readonly"
    if creds.scopes and required_scope not in creds.scopes:
        raise PermissionError(
            f"Cached token at {args.token} lacks '{required_scope}'. "
            "Delete token.json and re-run upload_youtube.py --auth-only."
        )

    youtube = build("youtube", "v3", credentials=creds)
    yt_analytics = build("youtubeAnalytics", "v2", credentials=creds)

    end_dt = datetime.now(timezone.utc).date()
    start_dt = end_dt - timedelta(days=max(1, args.days))
    start_str = start_dt.isoformat()
    end_str = end_dt.isoformat()

    channel_info, videos_map = fetch_channel_videos(youtube, limit=args.max_videos)

    try:
        overall_rows = query_analytics(yt_analytics, start_str, end_str)
        country_rows = query_analytics(
            yt_analytics,
            start_str,
            end_str,
            dimensions="country",
            sort="-estimatedMinutesWatched",
            max_results=50,
        )
        video_rows = query_analytics(
            yt_analytics,
            start_str,
            end_str,
            dimensions="video",
            sort="-estimatedMinutesWatched",
            max_results=args.max_videos,
        )
        video_us_rows = query_analytics(
            yt_analytics,
            start_str,
            end_str,
            dimensions="video",
            filters="country==US",
            sort="-estimatedMinutesWatched",
            max_results=args.max_videos,
        )
        focus_video = None
        if args.video_id:
            fv_overall = query_analytics(yt_analytics, start_str, end_str, filters=f"video=={args.video_id}")
            fv_countries = query_analytics(
                yt_analytics,
                start_str,
                end_str,
                dimensions="country",
                filters=f"video=={args.video_id}",
                sort="-estimatedMinutesWatched",
                max_results=25,
            )
            focus_video = {
                "video_id": args.video_id,
                "title": videos_map.get(args.video_id, {}).get("title", args.video_id),
                "overall": fv_overall[0] if fv_overall else {},
                "countries": fv_countries,
            }
    except HttpError as err:
        if err.resp.status in (401, 403):
            raise PermissionError(
                "YouTube Analytics API rejected credentials (401/403). Ensure yt-analytics.readonly is enabled "
                "and re-authenticate with upload_youtube.py --auth-only."
            ) from err
        raise

    payload, md_text = build_report(
        channel_info=channel_info,
        videos_map=videos_map,
        start_date=start_str,
        end_date=end_str,
        days=args.days,
        overall_rows=overall_rows,
        country_rows=country_rows,
        video_rows=video_rows,
        video_us_rows=video_us_rows,
        focus_video=focus_video,
    )

    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md_text, encoding="utf-8")
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"Channel: {channel_info['channel_title']} ({channel_info['channel_id']})")
    print(f"Window:  {start_str} -> {end_str} ({args.days}d)")
    print(f"Overall: {payload['overall']['views']:,} views | {payload['overall']['estimatedMinutesWatched']:,.1f} min | "
          f"AVD {fmt_mmss(payload['overall']['averageViewDuration'])} | Retention {payload['overall']['averageViewPercentage']:.2f}%")
    print(f"US Share: {payload['us_audience']['watch_time_share_pct']:.2f}% of watch time | "
          f"US Retention {payload['us_audience']['averageViewPercentage']:.2f}%")
    print(f"Report saved to: {args.out_md}")


if __name__ == "__main__":
    main()
