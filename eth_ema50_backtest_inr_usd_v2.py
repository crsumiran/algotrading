#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ETH EMA-50 Backtest (Buy in INR, $200 position size; measure P&L with 30% gains tax, no loss adjustment)
Enhanced Version:
- Dumps raw ETH-USD 15m and USDINR-1d data.
- Fixes pandas Series ambiguity bug.
- Adds colored buy/sell markers (black up, red down).
"""

import sys
import math
import time
from datetime import datetime, timedelta, timezone
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

try:
    import ccxt
except Exception:
    ccxt = None

try:
    import yfinance as yf
except Exception:
    yf = None


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def utc_ms(dt: datetime) -> int:
    return int(dt.replace(tzinfo=timezone.utc).timestamp() * 1000)


def fetch_eth_usd_15m_ccxt(since_dt: datetime, until_dt: datetime) -> pd.DataFrame:
    if ccxt is None:
        raise RuntimeError("ccxt is not installed. Please `pip install ccxt`.")
    ex = ccxt.binance({'enableRateLimit': True})
    symbol = 'ETH/USDT'
    timeframe = '15m'
    since = utc_ms(since_dt)
    until_ms = utc_ms(until_dt)

    all_ohlcv = []
    limit = 1000
    while True:
        ohlcv = ex.fetch_ohlcv(symbol, timeframe=timeframe, since=since, limit=limit)
        if not ohlcv:
            break
        all_ohlcv.extend(ohlcv)
        since = ohlcv[-1][0] + 1
        if ohlcv[-1][0] >= until_ms:
            break
        time.sleep(ex.rateLimit / 1000.0)

    df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
    df = df.set_index('datetime').tz_convert('Asia/Kolkata')
    df = df.drop(columns=['timestamp'])
    return df


def fetch_usdinr_daily(start: datetime, end: datetime) -> pd.DataFrame:
    if yf is None:
        raise RuntimeError("yfinance is not installed. Please `pip install yfinance`.")
    pair = 'USDINR=X'
    df = yf.download(pair, start=start.date(), end=(end + timedelta(days=1)).date(), interval='1d', progress=False)
    df = df.rename(columns={'Close': 'USDINR_Close'})
    df = df[['USDINR_Close']]
    df.index = pd.to_datetime(df.index).tz_localize('UTC').tz_convert('Asia/Kolkata')
    return df


def forward_fill_to_15m(daily_df: pd.DataFrame, target_index: pd.DatetimeIndex) -> pd.Series:
    tmp = daily_df.reindex(daily_df.index.union(target_index)).sort_index()
    tmp = tmp.ffill()
    return tmp.reindex(target_index)['USDINR_Close']


def backtest(df15: pd.DataFrame, usdinr_15: pd.Series, ema_span: int = 50,
             hold_above_minutes: int = 60, entry_delay_minutes: int = 15,
             hold_below_minutes: int = 30, position_usd: float = 200.0):
    df = df15.copy()
    df['EMA'] = ema(df['close'], ema_span)

    bars_per_hour = 60 // 15
    bars_hold_above = hold_above_minutes // 15
    bars_entry_delay = entry_delay_minutes // 15
    bars_hold_below = hold_below_minutes // 15

    df['above_ema'] = df['close'] > df['EMA']
    df['within_2pct'] = df['close'] >= (0.98 * df['EMA'])
    df['cross_up'] = (df['close'] > df['EMA']) & (df['close'].shift(1) <= df['EMA'].shift(1))
    df['cross_down'] = (df['close'] < df['EMA']) & (df['close'].shift(1) >= df['EMA'].shift(1))

    df['above_or_within'] = (df['close'] >= df['EMA']) | df['within_2pct']
    df['stay_ok_1h'] = df['above_or_within'].rolling(window=bars_hold_above, min_periods=bars_hold_above)\
        .apply(lambda x: 1.0 if np.all(x) else 0.0, raw=True).astype(bool)
    df['stay_below_30m'] = (~df['above_ema']).rolling(window=bars_hold_below, min_periods=bars_hold_below)\
        .apply(lambda x: 1.0 if np.all(x) else 0.0, raw=True).astype(bool)

    in_position = False
    trades = []

    idx = df.index

    for i in range(1, len(df)):
        now = idx[i]

        if not in_position:
            if df['stay_ok_1h'].iloc[i]:
                enter_i = i + bars_entry_delay
                if enter_i < len(df):
                    if df['close'].iloc[enter_i] > df['EMA'].iloc[enter_i]:
                        exec_i = min(enter_i + 1, len(df) - 1)
                        entry_time = idx[exec_i]
                        entry_price_usd = float(df['close'].iloc[exec_i])
                        usdinr_at_entry = float(usdinr_15.iloc[exec_i])
                        qty_eth = position_usd / entry_price_usd

                        in_position = True

                        trades.append({
                            'entry_time': entry_time,
                            'entry_close_usd': entry_price_usd,
                            'entry_usdinr': usdinr_at_entry,
                            'qty_eth': qty_eth,
                            'position_usd': position_usd,
                            'entry_idx': int(exec_i)
                        })

        else:
            if df['stay_below_30m'].iloc[i]:
                exit_i = min(i + 1, len(df) - 1)
                exit_time = idx[exit_i]
                exit_price_usd = float(df['close'].iloc[exit_i])
                usdinr_at_exit = float(usdinr_15.iloc[exit_i])

                qty_eth = trades[-1]['qty_eth']
                position_usd = trades[-1]['position_usd']
                cost_inr = position_usd * trades[-1]['entry_usdinr']
                gross_inr = qty_eth * exit_price_usd * usdinr_at_exit
                profit_inr = float(gross_inr - cost_inr)

                tax_inr = profit_inr * 0.3 if profit_inr > 0 else 0
                net_profit_inr = profit_inr - tax_inr

                trades[-1].update({
                    'exit_time': exit_time,
                    'exit_close_usd': exit_price_usd,
                    'exit_usdinr': usdinr_at_exit,
                    'profit_inr_before_tax': profit_inr,
                    'tax_inr': tax_inr,
                    'net_profit_inr': net_profit_inr
                })

                in_position = False

    return df, pd.DataFrame(trades)


def performance_summary(trades_df: pd.DataFrame) -> dict:
    if trades_df.empty:
        return {'num_trades': 0}
    wins = trades_df['net_profit_inr'] > 0
    return {
        'num_trades': len(trades_df),
        'win_rate': wins.mean() * 100,
        'total_tax_inr': trades_df['tax_inr'].sum(),
        'net_profit_inr': trades_df['net_profit_inr'].sum()
    }


def plot_equity_curve(trades_df: pd.DataFrame, outpath: str):
    if trades_df.empty:
        return
    eq = trades_df['net_profit_inr'].cumsum()
    plt.figure(figsize=(10,5))
    plt.plot(eq, label="Cumulative Net P&L (INR)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()


def plot_price_ema(df: pd.DataFrame, trades_df: pd.DataFrame, outpath: str, sample_days: int = 30):
    if df.empty:
        return
    end = df.index.max()
    start = end - pd.Timedelta(days=sample_days)
    sub = df.loc[start:end]

    plt.figure(figsize=(12,6))
    plt.plot(sub.index, sub['close'], label='ETH/USDT Close', color='blue')
    plt.plot(sub.index, sub['EMA'], label='EMA-50', color='orange')

    if not trades_df.empty:
        entries = trades_df['entry_time']
        exits = trades_df['exit_time']
        e_mask = (entries >= start) & (entries <= end)
        x_mask = (exits >= start) & (exits <= end)

        plt.scatter(trades_df.loc[e_mask, 'entry_time'],
                    sub.reindex(trades_df.loc[e_mask, 'entry_time'])['close'],
                    marker='^', color='black', label='Buy', s=70, zorder=5)
        plt.scatter(trades_df.loc[x_mask, 'exit_time'],
                    sub.reindex(trades_df.loc[x_mask, 'exit_time'])['close'],
                    marker='v', color='red', label='Sell', s=70, zorder=5)

    plt.legend()
    plt.title("ETH/USDT Close vs EMA-50 (last {} days)".format(sample_days))
    plt.xlabel("Time (IST)")
    plt.ylabel("Price (USDT)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()


def main():
    now_ist = datetime.now(timezone(timedelta(hours=5, minutes=30)))
    start_ist = now_ist - timedelta(days=365*2 + 7)
    end_ist = now_ist

    print(f"Fetching ETH/USDT 15m from Binance via ccxt between {start_ist} and {end_ist} (IST)...")
    df15 = fetch_eth_usd_15m_ccxt(start_ist.astimezone(timezone.utc), end_ist.astimezone(timezone.utc))
    df15 = df15[df15.index >= (end_ist - timedelta(days=730))].sort_index()
    df15.to_csv("eth_usd_15m.csv")
    print("✅ Saved raw ETH/USDT 15m data -> eth_usd_15m.csv")

    print("Fetching USD/INR daily via yfinance...")
    usdinr_daily = fetch_usdinr_daily(df15.index.min().to_pydatetime(), df15.index.max().to_pydatetime())
    usdinr_daily.to_csv("usdinr_1d.csv")
    print("✅ Saved USD/INR 1D data -> usdinr_1d.csv")

    usdinr_15 = forward_fill_to_15m(usdinr_daily, df15.index)

    print("Running backtest...")
    df_bt, trades = backtest(df15, usdinr_15)

    trades.to_csv("eth_ema50_trades.csv", index=False)
    print("✅ Saved trades -> eth_ema50_trades.csv")

    summary = performance_summary(trades)
    with open("eth_ema50_summary.txt", "w") as f:
        for k, v in summary.items():
            f.write(f"{k}: {v}\n")
    print("✅ Summary -> eth_ema50_summary.txt")
    print(summary)

    plot_equity_curve(trades, "equity_curve_inr.png")
    plot_price_ema(df_bt, trades, "price_ema_last30d.png")
    print("✅ Plots saved: equity_curve_inr.png, price_ema_last30d.png")


if __name__ == "__main__":
    main()
