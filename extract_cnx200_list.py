#!/usr/bin/env python3
"""
Build monthly snapshots of NIFTY 200 (CNX 200) constituents for the last 10 years
by fetching archived copies of the official 'Index Constituent' CSV via Wayback.

Outputs:
  ./output/nifty200/YYYY-MM.csv         # per-month constituent list (Symbol, Company)
  ./output/nifty200/nifty200_monthly.parquet
  ./output/nifty200/monthly_changes.csv # adds/removals vs previous month

Deps: pip install pandas requests python-dateutil tqdm pyarrow
"""

import os
import io
import sys
import json
import time
import gzip
import math
import typing as t
import requests
import pandas as pd
from datetime import datetime, date
from dateutil.relativedelta import relativedelta
from tqdm import tqdm

# Wayback endpoints
WAYBACK_AVAILABLE = "https://archive.org/wayback/available"
CDX_ENDPOINT = "https://web.archive.org/cdx/search/cdx"

# Two official CSV URLs that (today) host the current constituents.
# We'll fetch their *archived* versions for history.
CANDIDATE_CSV_URLS = [
    # Old NSE path (often archived by Wayback)
    "https://www.nseindia.com/content/indices/ind_nifty200list.csv",
    # Nifty Indices path
    "https://www.niftyindices.com/IndexConstituent/ind_nifty200list.csv",
]

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; Nifty200HistoryBot/1.0; +https://archive.org)",
    "Accept": "*/*",
}

def month_ends(start: date, end: date) -> t.List[date]:
    """Generate month-end dates inclusive between start and end."""
    # snap start to month end
    d = (start.replace(day=1) + relativedelta(months=1)) - relativedelta(days=1)
    out = []
    while d <= end:
        out.append(d)
        d = (d.replace(day=1) + relativedelta(months=2)) - relativedelta(days=1)
    return out

def wayback_available(url: str, when: date) -> t.Optional[str]:
    """
    Use the Wayback 'available' API to get the closest snapshot timestamp
    (YYYYMMDDhhmmss) for url as of 'when' (month-end). Returns timestamp or None.
    """
    # Ask for the closest capture on/before 'when' by setting timestamp=YYYYMMDD
    ts = when.strftime("%Y%m%d")
    params = {"url": url, "timestamp": ts, "closest": "before"}
    try:
        r = requests.get(WAYBACK_AVAILABLE, params=params, headers=HEADERS, timeout=20)
        r.raise_for_status()
        data = r.json()
        snap = data.get("archived_snapshots", {}).get("closest")
        if snap and snap.get("available") and snap.get("status") == "200":
            return snap.get("timestamp")
    except Exception:
        return None
    return None

def cdx_lookup(url: str, from_year: int, to_year: int, when_ts: str) -> t.Optional[str]:
    """
    Fallback: query CDX for a 200 snapshot in [from_year, to_year] and pick the one
    with timestamp <= when_ts that is closest to 'when_ts'.
    """
    params = {
        "url": url,
        "from": str(from_year),
        "to": str(to_year),
        "output": "json",
        "filter": "statuscode:200",
        "collapse": "digest",  # collapse identical content
        "limit": "10000",
    }
    try:
        r = requests.get(CDX_ENDPOINT, params=params, headers=HEADERS, timeout=30)
        r.raise_for_status()
        rows = r.json()
        if not rows or len(rows) <= 1:
            return None
        # rows[0] is header; others are records
        hdr = rows[0]
        col_idx = {name: i for i, name in enumerate(hdr)}
        best = None
        target = int(when_ts)
        for rec in rows[1:]:
            ts = int(rec[col_idx["timestamp"]])
            # choose the capture at/before target that is closest
            if ts <= target:
                if best is None or (target - ts) < (target - best):
                    best = ts
        return str(best) if best else None
    except Exception:
        return None

def fetch_archived_csv(original_url: str, timestamp: str) -> t.Optional[bytes]:
    """Download the archived CSV bytes from Wayback for the given URL@timestamp."""
    archived = f"https://web.archive.org/web/{timestamp}id_/{original_url}"
    try:
        r = requests.get(archived, headers=HEADERS, timeout=40)
        if r.status_code == 404:
            # Try without id_ (sometimes needed)
            archived = f"https://web.archive.org/web/{timestamp}/{original_url}"
            r = requests.get(archived, headers=HEADERS, timeout=40)
        r.raise_for_status()
        return r.content
    except Exception:
        return None

def parse_constituents(csv_bytes: bytes) -> pd.DataFrame:
    """Parse the NSE/Nifty-Indices constituent CSV -> DataFrame(Symbol, Company)."""
    # Handle potential gzip via Wayback
    b = csv_bytes
    if csv_bytes[:2] == b"\x1f\x8b":
        b = gzip.decompress(csv_bytes)
    df = pd.read_csv(io.BytesIO(b))
    # Normalize likely column variants
    cols = {c.lower().strip(): c for c in df.columns}
    sym_col = cols.get("symbol") or cols.get("symbol name") or cols.get("ticker") or "Symbol"
    name_col = (cols.get("company name") or cols.get("companyname")
                or cols.get("company") or cols.get("name") or "Company Name")
    # Keep only needed columns, drop nulls, upper-case symbols
    keep = df[[sym_col, name_col]].copy()
    keep.columns = ["Symbol", "Company"]
    keep["Symbol"] = keep["Symbol"].astype(str).str.strip().str.upper()
    keep["Company"] = keep["Company"].astype(str).str.strip()
    keep = keep.dropna().drop_duplicates().reset_index(drop=True)
    return keep

def main():
    out_dir = os.path.join("output", "nifty200")
    os.makedirs(out_dir, exist_ok=True)

    today = date.today()
    end = date(today.year, today.month, 1) - relativedelta(days=1)  # last month-end
    start = end - relativedelta(years=10) + relativedelta(days=1)  # inclusive window start
    months = month_ends(start, end)

    records = []
    last_good_df = None

    for m in tqdm(months, desc="Fetching monthly snapshots"):
        got = None
        used_url = None
        used_ts = None

        # Try each candidate URL
        for url in CANDIDATE_CSV_URLS:
            ts = wayback_available(url, m)
            if ts is None:
                # fallback to CDX window (±2y around m)
                ts = cdx_lookup(url, m.year - 2, m.year, m.strftime("%Y%m%d235959"))
            if ts:
                data = fetch_archived_csv(url, ts)
                if data:
                    try:
                        df = parse_constituents(data)
                        got = df
                        used_url = url
                        used_ts = ts
                        break
                    except Exception:
                        pass

        # If no snapshot found this month, carry forward last known set (but mark as carried)
        if got is None and last_good_df is not None:
            got = last_good_df.copy()
            carried = True
        else:
            carried = False

        if got is None:
            # Nothing at all (rare) — make empty frame
            got = pd.DataFrame(columns=["Symbol", "Company"])

        got = got.assign(AsOf=m.strftime("%Y-%m-%d"),
                         SourceURL=used_url if used_url else "",
                         WaybackTS=used_ts if used_ts else "",
                         CarriedForward=carried)

        # Save per-month CSV
        out_path = os.path.join(out_dir, f"{m.strftime('%Y-%m')}.csv")
        got[["Symbol", "Company"]].to_csv(out_path, index=False)

        # Append to master list
        records.append(got)
        if not carried and not got.empty:
            last_good_df = got[["Symbol", "Company"]].copy()

        # Be nice to Wayback
        time.sleep(0.5)

    all_df = pd.concat(records, ignore_index=True)
    all_df.to_parquet(os.path.join(out_dir, "nifty200_monthly.parquet"), index=False)

    # Build month-over-month adds/removals
    changes = []
    prev = None
    for m in months:
        this_df = all_df[all_df["AsOf"] == m.strftime("%Y-%m-%d")]
        this_syms = set(this_df["Symbol"])
        if prev is None:
            changes.append({"AsOf": m.strftime("%Y-%m-%d"),
                            "Added": len(this_syms),
                            "Removed": 0})
        else:
            added = this_syms - prev
            removed = prev - this_syms
            changes.append({"AsOf": m.strftime("%Y-%m-%d"),
                            "Added": len(added),
                            "Removed": len(removed),
                            "AddedSymbols": ",".join(sorted(added)),
                            "RemovedSymbols": ",".join(sorted(removed))})
        prev = this_syms

    pd.DataFrame(changes).to_csv(os.path.join(out_dir, "monthly_changes.csv"), index=False)
    print(f"Done. Wrote {len(months)} monthly files to {out_dir}")

if __name__ == "__main__":
    main()

