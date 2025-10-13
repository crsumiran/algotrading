#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ETH/USDT + USD/INR → ETH/INR Data Downloader
--------------------------------------------
Downloads 15-minute ETH/USDT data from Binance (2 years),
fetches daily USD/INR rates from Yahoo Finance,
and computes converted ETH-INR prices.

Outputs:
  - eth_usd_15m.csv
  - usdinr_1d.csv
  - eth_inr_15m.csv

Dependencies:
  pip install ccxt yfinance pandas numpy matplotlib
"""

import ccxt
import pandas as pd
import yfinance as yf
import time
from datetime import datetime, timedelta, timezone

# ---------------- CONFIG ---------------- #
DAYS_BACK = 730         # 2 years
TIMEFRAME = '15m'
SYMBOL = 'ETH/USDT'
EXCHANGE = 'binance'
# ----------------------------------------- #

def fetch_eth_usd_15m_ccxt(days_back=730, timeframe='15m', symbol='ETH/USDT'):
    """
    Fetch ETH/USDT 15-minute OHLCV data from Binance (auto-paginated, 2 years safe).
    """
    import ccxt
    import time
    from datetime import datetime, timedelta

    ex = ccxt.binance({'enableRateLimit': True})
    limit = 1000
    end_time = datetime.utcnow()
    start_time = end_time - timedelta(days=days_back)
    since = ex.parse8601(start_time.isoformat())

    all_ohlcv = []
    print(f"📡 Fetching {symbol} {timeframe} data from {start_time.date()} to {end_time.date()} ...")

    while True:
        ohlcv = ex.fetch_ohlcv(symbol, timeframe=timeframe, since=since, limit=limit)
        if not ohlcv:
            break
        all_ohlcv.extend(ohlcv)
        since = ohlcv[-1][0] + 1  # move cursor
        # Stop when latest candle >= now
        if ohlcv[-1][0] >= ex.milliseconds():
            break
        # Avoid rate-limit bans
        time.sleep(ex.rateLimit / 1000.0)
        if len(all_ohlcv) % 10000 == 0:
            print(f"  → fetched {len(all_ohlcv)} candles so far...")

    if not all_ohlcv:
        print("⚠️ No data fetched from Binance (network or symbol issue).")
        return pd.DataFrame(columns=['datetime','open','high','low','close','volume'])

    df = pd.DataFrame(all_ohlcv, columns=['timestamp','open','high','low','close','volume'])
    df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
    df = df[['datetime','open','high','low','close','volume']]
    df = df.astype({'open':float,'high':float,'low':float,'close':float,'volume':float})
    df.to_csv("eth_usd_15m.csv", index=False)
    print(f"✅ Saved ETH/USDT 15m data -> eth_usd_15m.csv ({len(df)} rows)")
    return df


#def fetch_eth_usd_15m_ccxt(days_back=DAYS_BACK, timeframe=TIMEFRAME, symbol=SYMBOL):
#    """
#    Fetch ETH/USDT 15-minute OHLCV data from Binance.
#    """
#    ex = ccxt.binance({'enableRateLimit': True})
#    limit = 1000
#    since = ex.parse8601((datetime.utcnow() - timedelta(days=days_back)).isoformat())
#
#    all_ohlcv = []
#    print(f"📡 Fetching {symbol} {timeframe} data for {days_back} days...")
#    while True:
#        ohlcv = ex.fetch_ohlcv(symbol, timeframe=timeframe, since=since, limit=limit)
#        if not ohlcv:
#            break
#        all_ohlcv.extend(ohlcv)
#        since = ohlcv[-1][0] + 1
#        if len(all_ohlcv) >= 100000:  # safety cap
#            break
#        time.sleep(ex.rateLimit / 1000.0)
#
#    df = pd.DataFrame(ohlcv, columns=['timestamp','open','high','low','close','volume'])
#    df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
#    df = df[['datetime','open','high','low','close','volume']]
#    df = df.astype({'open':float,'high':float,'low':float,'close':float,'volume':float})
#    df.to_csv("eth_usd_15m.csv", index=False)
#    print(f"✅ Saved ETH/USDT 15m data -> eth_usd_15m.csv ({len(df)} rows)")
#    return df


def fetch_usdinr_daily(start: pd.Timestamp, end: pd.Timestamp):
    """
    Fetch USD/INR daily exchange rate using Yahoo Finance.
    """
    print(f"📡 Fetching USD/INR daily rates via Yahoo Finance ({start.date()} → {end.date()})...")
    pair = "USDINR=X"
    df = yf.download(pair, start=start.date(), end=(end + timedelta(days=1)).date(), interval="1d", progress=False)
    df = df.rename(columns={'Close':'USDINR_Close'})[['USDINR_Close']]
    df.index = pd.to_datetime(df.index).tz_localize('UTC')
    df.to_csv("usdinr_1d.csv")
    print(f"✅ Saved USD/INR daily rates -> usdinr_1d.csv ({len(df)} rows)")
    return df


def forward_fill_usdinr_to_15m(usdinr_df: pd.DataFrame, target_index: pd.DatetimeIndex):
    """
    Expand daily USD/INR rates to 15-minute frequency (forward fill).
    """
    usdinr_15m = usdinr_df.reindex(usdinr_df.index.union(target_index)).sort_index().ffill()
    return usdinr_15m.reindex(target_index)['USDINR_Close']


def compute_eth_inr(eth_df: pd.DataFrame, usdinr_15m: pd.Series):
    """
    Compute ETH-INR = ETH-USD * USD-INR (aligned to 15m).
    """
    eth_df['USDINR'] = usdinr_15m.values
    eth_df['ETH_INR'] = eth_df['close'] * eth_df['USDINR']
    eth_df.to_csv("eth_inr_15m.csv")
    print(f"✅ Saved converted ETH-INR 15m prices -> eth_inr_15m.csv ({len(eth_df)} rows)")
    return eth_df


def main():
    df_eth = fetch_eth_usd_15m_ccxt()
    start, end = df_eth['datetime'].min(), df_eth['datetime'].max()
    df_usdinr = fetch_usdinr_daily(start, end)
    df_usdinr = df_usdinr.tz_convert('UTC')
    df_eth = df_eth.set_index('datetime')
    usdinr_15m = forward_fill_usdinr_to_15m(df_usdinr, df_eth.index)
    compute_eth_inr(df_eth, usdinr_15m)
    print("🎯 Done! You now have eth_usd_15m.csv, usdinr_1d.csv, and eth_inr_15m.csv")

if __name__ == "__main__":
    main()

