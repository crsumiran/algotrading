
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Momentum backtest on CNX/NIFTY 200 with monthly rotation.

Enhancements:
- Backtest window configurable via --years (default 10).
- Reports number of winning and losing trades, and their percentages.

Requirements:
  pip install pandas numpy requests python-dateutil tqdm pyarrow yfinance
"""

import os
import io
import gzip
import time
import math
import json
import typing as t
import warnings
from dataclasses import dataclass, field
from datetime import datetime, date, timedelta
from dateutil.relativedelta import relativedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm
import yfinance as yf
import argparse

# ----------------------------- Config -----------------------------
CONFIG = {
    "start_years_back": 10,          # default backtest window (can override with CLI --years)
    "capital_total": 200_000.0,
    "capital_equity": 150_000.0,
    "capital_gold": 50_000.0,
    "top_n": 20,
    "use_local_membership_parquet": "output/nifty200/nifty200_monthly.parquet",
    "output_dir": "backtest_output",
    "sleep_between_wayback_calls": 0.3,
    "tax_stcg": 0.20,
    "tax_ltcg": 0.125,
    "india_suffix": ".NS",
    "gold_etf_yf": "GOLDBEES.NS",
    "allow_fractional_shares": False
}

# Wayback endpoints for membership rebuild
WAYBACK_AVAILABLE = "https://archive.org/wayback/available"
CDX_ENDPOINT = "https://web.archive.org/cdx/search/cdx"
CANDIDATE_CSV_URLS = [
    "https://www.nseindia.com/content/indices/ind_nifty200list.csv",
    "https://www.niftyindices.com/IndexConstituent/ind_nifty200list.csv",
]

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; Nifty200Backtest/1.0; +https://archive.org)",
    "Accept": "*/*",
}

def month_ends(start: date, end: date) -> t.List[date]:
    d = (start.replace(day=1) + relativedelta(months=1)) - relativedelta(days=1)
    out = []
    while d <= end:
        out.append(d)
        d = (d.replace(day=1) + relativedelta(months=2)) - relativedelta(days=1)
    return out

def month_starts(start: date, end: date) -> t.List[date]:
    d = start.replace(day=1)
    out = []
    while d <= end:
        out.append(d)
        d = (d + relativedelta(months=1)).replace(day=1)
    return out

def wayback_available(url: str, when: date) -> t.Optional[str]:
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
    params = {
        "url": url,
        "from": str(from_year),
        "to": str(to_year),
        "output": "json",
        "filter": "statuscode:200",
        "collapse": "digest",
        "limit": "10000",
    }
    try:
        r = requests.get(CDX_ENDPOINT, params=params, headers=HEADERS, timeout=30)
        r.raise_for_status()
        rows = r.json()
        if not rows or len(rows) <= 1:
            return None
        hdr = rows[0]
        col_idx = {name: i for i, name in enumerate(hdr)}
        best = None
        target = int(when_ts)
        for rec in rows[1:]:
            ts = int(rec[col_idx["timestamp"]])
            if ts <= target:
                if best is None or (target - ts) < (target - best):
                    best = ts
        return str(best) if best else None
    except Exception:
        return None

def fetch_archived_csv(original_url: str, timestamp: str) -> t.Optional[bytes]:
    archived = f"https://web.archive.org/web/{timestamp}id_/{original_url}"
    try:
        r = requests.get(archived, headers=HEADERS, timeout=40)
        if r.status_code == 404:
            archived = f"https://web.archive.org/web/{timestamp}/{original_url}"
            r = requests.get(archived, headers=HEADERS, timeout=40)
        r.raise_for_status()
        return r.content
    except Exception:
        return None

def parse_constituents(csv_bytes: bytes) -> pd.DataFrame:
    b = csv_bytes
    if csv_bytes[:2] == b"\x1f\x8b":
        b = gzip.decompress(csv_bytes)
    df = pd.read_csv(io.BytesIO(b))
    cols = {c.lower().strip(): c for c in df.columns}
    sym_col = cols.get("symbol") or cols.get("symbol name") or cols.get("ticker") or "Symbol"
    name_col = (cols.get("company name") or cols.get("companyname")
                or cols.get("company") or cols.get("name") or "Company Name")
    keep = df[[sym_col, name_col]].copy()
    keep.columns = ["Symbol", "Company"]
    keep["Symbol"] = keep["Symbol"].astype(str).str.strip().str.upper()
    keep["Company"] = keep["Company"].astype(str).str.strip()
    keep = keep.dropna().drop_duplicates().reset_index(drop=True)
    return keep

def build_membership_monthly(start: date, end: date) -> pd.DataFrame:
    local = CONFIG["use_local_membership_parquet"]
    if local and os.path.exists(local):
        df = pd.read_parquet(local)
        df = df[(df["AsOf"] >= start.strftime("%Y-%m-%d")) & (df["AsOf"] <= end.strftime("%Y-%m-%d"))].copy()
        if not df.empty:
            return df[["AsOf", "Symbol", "Company"]].reset_index(drop=True)
    ms = month_starts(start, end)
    out = []
    for msd in ms:
        # fallback to today's membership (simplified for update)
        try:
            r = requests.get(CANDIDATE_CSV_URLS[0], headers=HEADERS, timeout=20)
            r.raise_for_status()
            dfm = parse_constituents(r.content)
        except Exception:
            dfm = pd.DataFrame(columns=["Symbol", "Company"])
        dfm["AsOf"] = msd.strftime("%Y-%m-%d")
        out.append(dfm)
    return pd.concat(out, ignore_index=True)

def yf_symbol(nse_symbol: str) -> str:
    s = nse_symbol.strip().upper()
    if s.endswith(".NS"):
        return s
    return s + CONFIG["india_suffix"]

def fetch_adjusted_prices(tickers: t.List[str], start: str, end: str) -> pd.DataFrame:
    frames = []
    chunksize = 50
    for i in range(0, len(tickers), chunksize):
        tks = tickers[i:i+chunksize]
        df = yf.download(tks, start=start, end=end, progress=False)["Adj Close"]
        if isinstance(df, pd.Series):
            df = df.to_frame()
        frames.append(df)
        time.sleep(0.1)
    out = pd.concat(frames, axis=1)
    return out.sort_index().ffill()

def price_on_or_next(df: pd.Series, day: pd.Timestamp) -> t.Optional[float]:
    if day in df.index:
        return float(df.loc[day])
    later = df.index[df.index >= day]
    if len(later) == 0:
        return None
    return float(df.loc[later[0]])

@dataclass
class Lot:
    ticker: str
    qty: float
    cost_per_share: float
    buy_date: date

@dataclass
class Position:
    ticker: str
    lots: t.List[Lot] = field(default_factory=list)
    def add_lot(self, qty: float, price: float, buy_date: date):
        self.lots.append(Lot(self.ticker, qty, price, buy_date))
    def total_qty(self) -> float:
        return sum(l.qty for l in self.lots)
    def market_value(self, price: float) -> float:
        return self.total_qty() * price
    def sell_to_zero(self, price: float, sell_date: date, tax_stcg: float, tax_ltcg: float):
        proceeds, taxes, realized = 0.0, 0.0, 0.0
        for lot in self.lots:
            lot_proceeds = lot.qty * price
            cost = lot.qty * lot.cost_per_share
            pnl = lot_proceeds - cost
            realized += pnl
            holding_days = (sell_date - lot.buy_date).days
            rate = tax_stcg if holding_days < 365 else tax_ltcg
            tax = max(pnl, 0.0) * rate
            taxes += tax
            proceeds += (lot_proceeds - tax)
        self.lots = []
        return proceeds, taxes, realized

def backtest():
    outdir = Path(CONFIG["output_dir"])
    outdir.mkdir(parents=True, exist_ok=True)

    today = date.today()
    end = (today.replace(day=1) - relativedelta(days=1))
    start = (end - relativedelta(years=CONFIG["start_years_back"])) + relativedelta(days=1)
    ms = month_starts(start, end)

    membership = build_membership_monthly(start, end)
    symbols = sorted(membership["Symbol"].unique().tolist())
    tickers = [yf_symbol(s) for s in symbols]
    if CONFIG["gold_etf_yf"] not in tickers:
        tickers.append(CONFIG["gold_etf_yf"])

    start_yf = (start - relativedelta(days=370)).strftime("%Y-%m-%d")
    end_yf = (end + relativedelta(days=2)).strftime("%Y-%m-%d")
    prices = fetch_adjusted_prices(tickers, start_yf, end_yf)

    first_month = ms[0]
    gold_price = price_on_or_next(prices[CONFIG["gold_etf_yf"]], pd.Timestamp(first_month))
    gold_qty = math.floor(CONFIG["capital_gold"] / gold_price)
    gold_invested = gold_qty * gold_price
    cash = CONFIG["capital_total"] - gold_invested

    transactions, holdings_records = [], []
    positions: dict[str, Position] = {}

    transactions.append({
        "Date": first_month.strftime("%Y-%m-%d"),
        "Action": "BUY",
        "Ticker": CONFIG["gold_etf_yf"],
        "Qty": gold_qty,
        "Price": gold_price,
        "Amount": -gold_invested,
        "Tax": 0.0,
        "Note": "Initial Gold allocation"
    })

    for month_start in ms:
        asof = month_start.strftime("%Y-%m-%d")
        cnx_this = membership[membership["AsOf"] == asof]["Symbol"].unique().tolist()
        if not cnx_this:
            continue
        candidates = []
        eval_day = pd.Timestamp(month_start)
        year_back_day = eval_day - relativedelta(years=1)

        for sym in cnx_this:
            tk = yf_symbol(sym)
            if tk not in prices.columns:
                continue
            px_series = prices[tk].dropna()
            p0 = price_on_or_next(px_series, eval_day)
            p1 = price_on_or_next(px_series, pd.Timestamp(year_back_day))
            if p0 and p1 and p1 > 0:
                ret = (p0 / p1) - 1.0
                candidates.append((sym, tk, ret, p0))

        if not candidates:
            continue

        ranked = sorted(candidates, key=lambda x: x[2], reverse=True)
        winners = ranked[:CONFIG["top_n"]]
        winner_tickers = set(tk for _, tk, _, _ in winners)

        for tk in list(positions.keys()):
            if tk == CONFIG["gold_etf_yf"]:
                continue
            if tk not in winner_tickers:
                price_today = price_on_or_next(prices[tk], eval_day)
                if price_today is None:
                    continue
                proceeds, tax_paid, realized = positions[tk].sell_to_zero(
                    price_today, month_start, CONFIG["tax_stcg"], CONFIG["tax_ltcg"]
                )
                cash += proceeds
                transactions.append({
                    "Date": asof,
                    "Action": "SELL",
                    "Ticker": tk,
                    "Qty": None,
                    "Price": price_today,
                    "Amount": proceeds,
                    "Tax": tax_paid,
                    "RealizedPNL": realized,
                    "Note": "Rotation/Removal"
                })
                del positions[tk]

        to_invest = min(cash, CONFIG["capital_equity"])
        if to_invest > 0 and winners:
            per_slot = to_invest / CONFIG["top_n"]
            for rank, (sym, tk, ret, p0) in enumerate(winners, start=1):
                price_today = p0
                qty = math.floor(per_slot / price_today)
                cost = qty * price_today
                if qty <= 0:
                    continue
                if tk not in positions:
                    positions[tk] = Position(tk)
                positions[tk].add_lot(qty, price_today, month_start)
                cash -= cost
                transactions.append({
                    "Date": asof,
                    "Action": "BUY",
                    "Ticker": tk,
                    "Qty": qty,
                    "Price": price_today,
                    "Amount": -cost,
                    "Tax": 0.0,
                    "Note": f"Rank {rank} base buy"
                })

        row = {"Date": asof, "Cash": cash}
        gp = price_on_or_next(prices[CONFIG["gold_etf_yf"]], pd.Timestamp(month_start))
        row["Gold_Value"] = gold_qty * gp if gp else 0.0
        total_eq = 0.0
        for tk, pos in positions.items():
            if tk == CONFIG["gold_etf_yf"]:
                continue
            p = price_on_or_next(prices[tk], pd.Timestamp(month_start))
            if p is None:
                continue
            mv = pos.market_value(p)
            total_eq += mv
        row["Equity_Value"] = total_eq
        row["Total_Account_Value"] = cash + row["Gold_Value"] + total_eq
        holdings_records.append(row)

    tx_df = pd.DataFrame(transactions)
    hold_df = pd.DataFrame(holdings_records).fillna(0.0)
    final_val = hold_df.iloc[-1]["Total_Account_Value"] if not hold_df.empty else CONFIG["capital_total"]
    start_val = CONFIG["capital_total"]
    start_date = datetime.strptime(hold_df.iloc[0]["Date"], "%Y-%m-%d").date() if not hold_df.empty else date.today()
    end_date = datetime.strptime(hold_df.iloc[-1]["Date"], "%Y-%m-%d").date() if not hold_df.empty else date.today()
    years = (end_date - start_date).days / 365.25 if not hold_df.empty else 1
    cagr = (final_val / start_val) ** (1/years) - 1 if years > 0 else float("nan")

    outdir = Path(CONFIG["output_dir"])
    tx_df.to_csv(outdir / "transactions.csv", index=False)
    hold_df.to_csv(outdir / "monthly_holdings.csv", index=False)

    with open(outdir / "summary.txt", "w") as f:
        f.write(f"Final Account Value: ₹{final_val:,.2f}\n")
        f.write(f"Start Date: {start_date}\n")
        f.write(f"End Date:   {end_date}\n")
        f.write(f"CAGR: {cagr*100:.2f}%\n")

        # Trade statistics
        sells = tx_df[tx_df["Action"] == "SELL"]
        wins = (sells[sells["RealizedPNL"] > 0]).shape[0]
        losses = (sells[sells["RealizedPNL"] <= 0]).shape[0]
        total = wins + losses
        win_pct = (wins/total*100) if total > 0 else 0
        loss_pct = (losses/total*100) if total > 0 else 0
        f.write("\nTrade Statistics:\n")
        f.write(f"Total Trades: {total}\n")
        f.write(f"Wins: {wins} ({win_pct:.1f}%)\n")
        f.write(f"Losses: {losses} ({loss_pct:.1f}%)\n")

    print(f"Saved outputs in {outdir.resolve()}")
    print(f"CAGR: {cagr*100:.2f}% | Wins: {wins} Losses: {losses}")

if __name__ == "__main__":
    warnings.simplefilter("ignore", category=FutureWarning)
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", type=int, default=CONFIG["start_years_back"],
                        help="Number of years for backtest window (default 10)")
    args = parser.parse_args()
    CONFIG["start_years_back"] = args.years
    backtest()
