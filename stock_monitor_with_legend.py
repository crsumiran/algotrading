#!/usr/bin/env python3
import argparse
import os
import time
from datetime import datetime
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd
import yfinance as yf
import mplfinance as mpf

# ------------------------------
# Utility & Data Fetch
# ------------------------------

SUPPORTED_INTERVALS = {
    '5m':'5m','15m':'15m','20m':'15m','30m':'30m','45m':'15m',
    '1h':'60m','2h':'60m','4h':'60m','1d':'1d','1wk':'1wk'
}
AGG_MAP = { '20m': '5m', '45m': '15m', '2h': '60m', '4h': '60m' }


def fetch_ohlcv(ticker: str, interval: str, period: str) -> pd.DataFrame:
    base_interval = AGG_MAP.get(interval, interval)
    df = yf.Ticker(ticker).history(interval=base_interval, period=period, auto_adjust=False)
    if df.empty:
        return df
    df = df.rename(columns={c: c.capitalize() for c in df.columns})
    if interval in AGG_MAP:
        rule = {
            '20m': '20min',
            '45m': '45min',
            '2h':  '120min',
            '4h':  '240min'
        }[interval]
        o = df['Open'].resample(rule).first()
        h = df['High'].resample(rule).max()
        l = df['Low'].resample(rule).min()
        c = df['Close'].resample(rule).last()
        v = df['Volume'].resample(rule).sum()
        df = pd.concat([o,h,l,c,v], axis=1).dropna()
    return df


# ------------------------------
# Indicators
# ------------------------------

def add_ema(df: pd.DataFrame, periods=(5,10,15,21,50,200)) -> pd.DataFrame:
    for p in periods:
        df[f'EMA{p}'] = df['Close'].ewm(span=p, adjust=False).mean()
    return df


# ------------------------------
# Pattern Detection
# ------------------------------

def _rolling_extrema(series: pd.Series, win: int = 5):
    rmax = series.rolling(window=win, center=True).max()
    rmin = series.rolling(window=win, center=True).min()
    is_max = (series == rmax)
    is_min = (series == rmin)
    return is_max.fillna(False).to_numpy(), is_min.fillna(False).to_numpy()


def detect_head_shoulders(df: pd.DataFrame, lookback: int = 200, win: int = 5):
    s = df['Close'].tail(lookback).reset_index(drop=True)
    is_max, _ = _rolling_extrema(s, win)
    peaks = np.where(is_max)[0]
    hits = []
    for i in range(2, len(peaks)):
        l, m, r = peaks[i-2], peaks[i-1], peaks[i]
        if s[m] > s[l] * 1.02 and s[m] > s[r] * 1.02 and abs(s[l]-s[r]) / s[m] < 0.05:
            left_trough = s[l:m].min()
            right_trough = s[m:r].min()
            neckline = max(left_trough, right_trough)
            post = s[r:r+5]
            if len(post) and (post <= neckline * 1.01).any():
                hits.append(r)
    return hits


def detect_double_bottom(df: pd.DataFrame, lookback: int = 200, win: int = 5):
    s = df['Close'].tail(lookback).reset_index(drop=True)
    _, is_min = _rolling_extrema(s, win)
    troughs = np.where(is_min)[0]
    hits = []
    for i in range(1, len(troughs)):
        t1, t2 = troughs[i-1], troughs[i]
        if t2 - t1 < win*2: 
            continue
        if abs(s[t1] - s[t2]) / s[t1] < 0.03:
            mid_peak = s[t1:t2].max()
            post = s[t2:t2+5]
            if len(post) and (post >= mid_peak * 1.005).any():
                hits.append(t2)
    return hits


def detect_cup_handle(df: pd.DataFrame, lookback: int = 250, win: int = 7):
    s = df['Close'].tail(lookback).reset_index(drop=True)
    n = len(s)
    hits = []
    for i in range(win*6, n - win*2):
        left = s[i - win*6:i]
        if left.empty:
            continue
        prior_high = left.max()
        cup = s[i - win*4:i + win*2]
        if cup.min() < prior_high * 0.85 and s[i] < prior_high * 0.98:
            h_start = i
            h_end = min(n, i + win*2)
            handle = s[h_start:h_end]
            if len(handle) > 3 and handle.max() <= prior_high * 1.02 and handle.min() >= prior_high * 0.90:
                post = s[h_end:h_end+win]
                if len(post) and (post >= prior_high * 1.005).any():
                    hits.append(h_end)
    return hits


def detect_symmetric_triangle(df: pd.DataFrame, lookback: int = 200, win: int = 5):
    from math import isfinite
    s = df['Close'].tail(lookback).reset_index(drop=True)
    is_max, is_min = _rolling_extrema(s, win)
    x = np.arange(len(s))
    highs_x = x[is_max]
    highs_y = s[is_max]
    lows_x  = x[is_min]
    lows_y  = s[is_min]
    hits = []
    if len(highs_x) >= 2 and len(lows_x) >= 2:
        uh = np.polyfit(highs_x, highs_y, 1)
        lh = np.polyfit(lows_x, lows_y, 1)
        if uh[0] < 0 and lh[0] > 0:
            gap_start = (np.polyval(uh, highs_x.min()) - np.polyval(lh, lows_x.min()))
            gap_end   = (np.polyval(uh, highs_x.max()) - np.polyval(lh, lows_x.max()))
            if isfinite(gap_start) and isfinite(gap_end) and gap_end < gap_start * 0.7:
                recent = s[-5:]
                upper_recent = np.polyval(uh, x[-5:])
                lower_recent = np.polyval(lh, x[-5:])
                if (recent > upper_recent).any() or (recent < lower_recent).any():
                    hits.append(len(s)-1)
    return hits


# ------------------------------
# Plotting with Legend
# ------------------------------

def plot_candles(df: pd.DataFrame, ticker: str, interval: str, outdir: str,
                  ema_periods=(5,10,15,21,50,200), annotations: Dict[str, List[int]] = None) -> str:
    os.makedirs(outdir, exist_ok=True)
    apds = []
    legends = []
    for p in ema_periods:
        apds.append(mpf.make_addplot(df[f'EMA{p}'], width=1))
        legends.append(f'EMA{p}')

    if annotations:
        for name, idxs in annotations.items():
            for idx in idxs:
                if idx < len(df):
                    ts = df.index[idx]
                    price = df['Close'].iloc[idx]
                    apds.append(mpf.make_addplot(pd.Series([price], index=[ts]), scatter=True, markersize=50))
                    legends.append(name.upper())

    title = f"{ticker} — {interval} — {df.index.min().date()} → {df.index.max().date()}"
    fname = f"{ticker.replace('.', '_')}_{interval}_{df.index.max().strftime('%Y%m%d_%H%M')}.png"
    fpath = os.path.join(outdir, fname)

    fig, axes = mpf.plot(
        df,
        type='candle',
        style='yahoo',
        addplot=apds,
        volume=True,
        title=title,
        returnfig=True
    )
    axes[0].legend(legends, loc='upper left')
    fig.savefig(fpath, dpi=120, bbox_inches='tight')
    return fpath


# ------------------------------
# Orchestration
# ------------------------------

PATTERN_FUNCS = {
    'hs': detect_head_shoulders,
    'cup': detect_cup_handle,
    'triangle': detect_symmetric_triangle,
    'w': detect_double_bottom,
}


def run_once(tickers, interval, period, outdir, patterns):
    for t in tickers:
        try:
            df = fetch_ohlcv(t, interval, period)
            if df.empty:
                print(f"[WARN] No data for {t} @ {interval}/{period}")
                continue
            df = add_ema(df)
            anns = {}
            for p in patterns:
                func = PATTERN_FUNCS.get(p)
                if func:
                    hits = func(df)
                    anns[p] = hits
                    if hits:
                        print(f"[PATTERN] {t}: {p} hits at indices {hits} (recent window)")
            saved = plot_candles(df, t, interval, outdir, annotations=anns)
            print(f"[PLOT] Saved: {saved}")
        except Exception as e:
            print(f"[ERROR] {t}: {e}")


def parse_patterns(p: str):
    if p.lower() == 'all':
        return list(PATTERN_FUNCS.keys())
    parts = [x.strip().lower() for x in p.split(',') if x.strip()]
    return [x for x in parts if x in PATTERN_FUNCS]


def main():
    parser = argparse.ArgumentParser(description="Raspberry Pi friendly stock monitor")
    parser.add_argument('--tickers', required=True, help='Comma-separated (e.g., AAPL,RELIANCE.NS,TCS.NS)')
    parser.add_argument('--interval', default='1d', choices=list(SUPPORTED_INTERVALS.keys()), help='Bar timeframe')
    parser.add_argument('--period', default='1y', help='yfinance period, e.g., 5d, 60d, 1y, 2y, max')
    parser.add_argument('--outdir', default='charts', help='Where to save PNGs')
    parser.add_argument('--patterns', default='none', help='Comma list from {hs,cup,triangle,w} or "all" or "none"')
    parser.add_argument('--watch', type=int, default=0, help='Seconds between refresh; 0 for single run')
    args = parser.parse_args()

    tickers = [x.strip() for x in args.tickers.split(',') if x.strip()]
    patterns = [] if args.patterns.lower() == 'none' else parse_patterns(args.patterns)

    if args.watch > 0:
        print(f"[MONITOR] {tickers} @ {args.interval}/{args.period}; refresh {args.watch}s; patterns={patterns or 'none'}")
        while True:
            print(f"\n[RUN] {datetime.now().isoformat(timespec='seconds')}")
            run_once(tickers, args.interval, args.period, args.outdir, patterns)
            time.sleep(args.watch)
    else:
        run_once(tickers, args.interval, args.period, args.outdir, patterns)


if __name__ == '__main__':
    main()
