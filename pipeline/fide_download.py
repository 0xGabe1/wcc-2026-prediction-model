"""
Download FIDE monthly rating lists (standard, rapid, blitz) as zipped TXT files.

FIDE serves every past list at a fixed URL, e.g.
  https://ratings.fide.com/download/standard_jan15frl.zip

Usage:
  uv run python -m pipeline.fide_download --start 2015-01 --end 2026-11
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

BASE_URL = "https://ratings.fide.com/download"
LISTS = ("standard", "rapid", "blitz")
MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
DEFAULT_OUT = Path("data/raw/fide_lists")


def month_range(start: date, end: date) -> list[date]:
    """First-of-month dates from start to end inclusive."""
    months, y, m = [], start.year, start.month
    while (y, m) <= (end.year, end.month):
        months.append(date(y, m, 1))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return months


def file_name(list_type: str, month: date) -> str:
    """e.g. ('standard', 2015-01-01) -> 'standard_jan15frl.zip'."""
    return f"{list_type}_{MONTHS[month.month - 1]}{month.year % 100:02d}frl.zip"


def download(url: str, dest: Path, retries: int = 3) -> bool:
    """Fetch url to dest atomically. Returns False if the file doesn't exist (404)."""
    tmp = dest.with_suffix(".part")
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as f:
                while chunk := resp.read(1 << 20):
                    f.write(chunk)
            tmp.rename(dest)
            return True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False
            err: Exception = e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            err = e
        print(f"  retry {attempt}/{retries} {url}: {err}", file=sys.stderr)
        time.sleep(5 * attempt)
    tmp.unlink(missing_ok=True)
    raise RuntimeError(f"failed after {retries} attempts: {url}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--start", default="2015-01", help="first month, YYYY-MM")
    ap.add_argument("--end", default="2026-11", help="last month, YYYY-MM")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--delay", type=float, default=1.0, help="seconds between requests")
    a = ap.parse_args()

    start = date.fromisoformat(a.start + "-01")
    end = date.fromisoformat(a.end + "-01")
    missing: list[str] = []
    fetched = skipped = 0
    for month in month_range(start, end):
        for list_type in LISTS:
            name = file_name(list_type, month)
            dest = a.out / list_type / name
            if dest.exists():
                skipped += 1
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            if download(f"{BASE_URL}/{name}", dest):
                fetched += 1
                print(f"  {name}  {dest.stat().st_size / 1e6:6.1f} MB", file=sys.stderr)
            else:
                missing.append(name)
                print(f"  {name}  MISSING", file=sys.stderr)
            time.sleep(a.delay)

    print(
        f"Done: {fetched} downloaded, {skipped} already present, {len(missing)} missing",
        file=sys.stderr,
    )
    for name in missing:
        print(f"  missing: {name}", file=sys.stderr)


if __name__ == "__main__":
    main()
