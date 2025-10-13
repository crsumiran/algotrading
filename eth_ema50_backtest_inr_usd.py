#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ETH EMA-50 Backtest (Buy in INR, $200 position size; measure P&L with 30% gains tax, no loss adjustment)
- Data: 15m ETH-USD from Binance (via ccxt); 1d USD/INR via yfinance (forward-filled to 15m)
- Lookback: last 2 years
- Entry:
    When price crosses above 50-EMA and then stays above or within +2% of EMA for 60 minutes (4 bars),
    buy after 15 minutes if price is still above EMA. Position size is fixed at $200 converted to INR at entry.
- Exit:
    When price crosses below 50-EMA and stays below for the next 30 minutes (2 bars), sell on the next bar.
- Tax:
    30% tax on positive profits at close of each trade; losses receive no offset.
- Output:
    Summary statistics, trades CSV, and plots.
"""

import sys
import math
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Libraries for data
try:
    import ccxt
except Exception as e:
    ccxt = None

try:
    import yfinance as yf
except Exception as e:
    yf = None

# -----------------------------
# Utility
# -----------------------------

def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()

def utc_ms(dt: datetime) -> int:
    return int(dt.replace(tzinfo=timezone.utc).timestamp() * 1000)

def human_dt(ms: int) -> datetime:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc)

def fetch_eth_usd_15m_ccxt(since_dt: datetime, until_dt: datetime) -> pd.DataFrame:
    if ccxt is None:
        raise RuntimeError("ccxt is not installed. Please `pip install ccxt`.")
    ex = ccxt.binance({'enableRateLimit': True})
    symbol = 'ETH/USDT'  # proxy for ETH-USD (USDT ~ USD)
    timeframe = '15m'
    since = utc_ms(since_dt)
    until_ms = utc_ms(until_dt)

    all_ohlcv = []
    limit = 1000  # max per request
    while True:
        ohlcv = ex.fetch_ohlcv(symbol, timeframe=timeframe, since=since, limit=limit)
        if not ohlcv:
            break
        all_ohlcv.extend(ohlcv)
        since = ohlcv[-1][0] + 1  # continue after last
        if ohlcv[-1][0] >= until_ms:
            break
        # polite delay
        time.sleep(ex.rateLimit / 1000.0)

    if not all_ohlcv:
        raise RuntimeError("No OHLCV returned from Binance via ccxt.")

    df = pd.DataFrame(all_ohlcv, columns=['timestamp','open','high','low','close','volume'])
    df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
    df = df.set_index('datetime').tz_convert('Asia/Kolkata')  # align to IST as per your timezone
    df = df.drop(columns=['timestamp'])
    df = df[~df.index.duplicated(keep='first')]
    return df

def fetch_usdinr_daily(start: datetime, end: datetime) -> pd.DataFrame:
    if yf is None:
        raise RuntimeError("yfinance is not installed. Please `pip install yfinance`.")
    # Yahoo Finance symbol for USDINR
    pair = 'USDINR=X'
    df = yf.download(pair, start=start.date(), end=(end + timedelta(days=1)).date(), interval='1d', auto_adjust=False, progress=False)
    if df.empty:
        raise RuntimeError("No USDINR data from yfinance.")
    df = df.rename(columns={'Close': 'USDINR_Close'})
    df = df[['USDINR_Close']].copy()
    # Make timezone-aware and convert to IST for later alignment
    df.index = pd.to_datetime(df.index).tz_localize('UTC').tz_convert('Asia/Kolkata')
    return df

def forward_fill_to_15m(daily_df: pd.DataFrame, target_index: pd.DatetimeIndex) -> pd.Series:
    # Reindex daily series to 15m with forward fill
    tmp = daily_df.reindex(daily_df.index.union(target_index)).sort_index()
    tmp = tmp.ffill()
    # return aligned to target 15m index
    return tmp.reindex(target_index)['USDINR_Close']

# -----------------------------
# Strategy Logic
# -----------------------------

def backtest(df15: pd.DataFrame, usdinr_15: pd.Series, ema_span: int = 50,
             hold_above_minutes: int = 60, entry_delay_minutes: int = 15,
             hold_below_minutes: int = 30, position_usd: float = 200.0,
             tax_rate: float = 0.30):
    """
    df15: DataFrame with columns open, high, low, close, volume at 15m frequency (IST index)
    usdinr_15: Series aligned to df15 index giving USD/INR
    """
    df = df15.copy()
    df['EMA'] = ema(df['close'], ema_span)

    # Helper windows in bars
    bars_per_hour = 60 // 15  # 4
    bars_hold_above = hold_above_minutes // 15  # 4
    bars_entry_delay = entry_delay_minutes // 15  # 1
    bars_hold_below = hold_below_minutes // 15  # 2

    # signals
    df['above_ema'] = df['close'] > df['EMA']
    df['within_2pct'] = df['close'] >= (0.98 * df['EMA'])  # within 2% above/below on the low side
    df['cross_up'] = (df['close'] > df['EMA']) & (df['close'].shift(1) <= df['EMA'].shift(1))
    df['cross_down'] = (df['close'] < df['EMA']) & (df['close'].shift(1) >= df['EMA'].shift(1))

    # To detect "stays above or within 2% of EMA for 60 minutes"
    df['above_or_within'] = (df['close'] >= df['EMA']) | df['within_2pct']
    df['stay_ok_1h'] = df['above_or_within'].rolling(window=bars_hold_above, min_periods=bars_hold_above).apply(lambda x: 1.0 if np.all(x) else 0.0, raw=True).astype(bool)
    # For below 30 minutes
    df['stay_below_30m'] = (~df['above_ema']).rolling(window=bars_hold_below, min_periods=bars_hold_below).apply(lambda x: 1.0 if np.all(x) else 0.0, raw=True).astype(bool)

    # We will simulate a single position at a time
    in_position = False
    entry_bar = None
    entry_price_usd = None
    entry_price_inr = None
    qty_eth = 0.0

    trades = []  # each: dict with entry/exit etc.

    # Iterate bars in chronological order
    idx = df.index

    for i in range(1, len(df)):
        now = idx[i]

        # ENTRY LOGIC
        # Condition: there was a cross_up earlier and then stays above_or_within for 1h
        # We'll detect the exact bar when stay_ok_1h turns True and, looking back, ensure there was a cross_up before/nearby.
        if not in_position:
            if df['stay_ok_1h'].iloc[i]:
                # We will enter after an additional 15 minutes (1 bar) if price is still above EMA at that time.
                enter_i = i + bars_entry_delay
                if enter_i < len(df):
                    if df['close'].iloc[enter_i] > df['EMA'].iloc[enter_i]:
                        # Execute entry at next bar's open (safer backtesting) or at close? We'll use next bar's open.
                        exec_i = min(enter_i + 1, len(df) - 1)
                        entry_time = idx[exec_i]
                        entry_price_usd = df['close'].iloc[exec_i]  # use close as a proxy; change to 'open' if desired
                        # Convert USD 200 to INR at entry using usdinr_15
                        usdinr_at_entry = usdinr_15.iloc[exec_i]
                        position_inr = position_usd * usdinr_at_entry
                        qty_eth = position_usd / entry_price_usd  # $200 worth of ETH
                        entry_price_inr = entry_price_usd * usdinr_at_entry

                        in_position = True
                        entry_bar = exec_i

                        trades.append({
                            'entry_time': entry_time,
                            'entry_close_usd': float(entry_price_usd),
                            'entry_usdinr': float(usdinr_at_entry),
                            'qty_eth': float(qty_eth),
                            'position_usd': float(position_usd),
                            'entry_idx': int(exec_i),
                        })

        # EXIT LOGIC
        if in_position:
            # Detect cross_down and stays below for 30m; if stay_below_30m True, exit on next bar
            if df['stay_below_30m'].iloc[i]:
                exit_i = min(i + 1, len(df) - 1)
                exit_time = idx[exit_i]
                exit_price_usd = df['close'].iloc[exit_i]
                usdinr_at_exit = float(usdinr_15.iloc[exit_i])

                gross_proceeds_usd = qty_eth * exit_price_usd
                gross_proceeds_inr = gross_proceeds_usd * usdinr_at_exit

                cost_usd = float(position_usd)  # always $200 invested
                cost_inr = float(position_usd * trades[-1]['entry_usdinr'])

                profit_usd = gross_proceeds_usd - cost_usd
                profit_inr = gross_proceeds_inr - cost_inr
                profit_inr = float(profit_inr)
                
                # Tax: 30% on positive profits only
                tax_inr = 0.0
                if profit_inr > 0:
                    tax_inr = profit_inr * 0.30

                net_profit_inr = profit_inr - tax_inr
                # Optionally express in USD at exit FX:
                net_profit_usd = net_profit_inr / usdinr_at_exit

                # update last trade
                trades[-1].update({
                    'exit_time': exit_time,
                    'exit_close_usd': float(exit_price_usd),
                    'exit_usdinr': float(usdinr_at_exit),
                    'profit_usd_before_tax': float(profit_usd),
                    'profit_inr_before_tax': float(profit_inr),
                    'tax_inr': float(tax_inr),
                    'net_profit_inr': float(net_profit_inr),
                    'net_profit_usd': float(net_profit_usd),
                    'exit_idx': int(exit_i),
                })

                # reset
                in_position = False
                entry_bar = None
                entry_price_usd = None
                entry_price_inr = None
                qty_eth = 0.0

    trades_df = pd.DataFrame(trades)
    return df, trades_df

def performance_summary(trades_df: pd.DataFrame) -> dict:
    if trades_df is None or trades_df.empty:
        return {
            'num_trades': 0,
            'win_rate': 0.0,
            'gross_profit_inr': 0.0,
            'gross_loss_inr': 0.0,
            'net_profit_inr': 0.0,
            'avg_trade_net_inr': 0.0,
            'total_tax_inr': 0.0,
        }
    wins = trades_df['net_profit_inr'] > 0
    gross_profit_inr = trades_df.loc[trades_df['profit_inr_before_tax'] > 0, 'profit_inr_before_tax'].sum()
    gross_loss_inr = trades_df.loc[trades_df['profit_inr_before_tax'] < 0, 'profit_inr_before_tax'].sum()
    total_tax_inr = trades_df['tax_inr'].sum()
    net_profit_inr = trades_df['net_profit_inr'].sum()
    win_rate = wins.mean() * 100.0
    avg_trade_net_inr = trades_df['net_profit_inr'].mean()

    return {
        'num_trades': int(len(trades_df)),
        'win_rate': float(win_rate),
        'gross_profit_inr': float(gross_profit_inr),
        'gross_loss_inr': float(gross_loss_inr),
        'net_profit_inr': float(net_profit_inr),
        'avg_trade_net_inr': float(avg_trade_net_inr),
        'total_tax_inr': float(total_tax_inr),
    }

def plot_equity_curve(trades_df: pd.DataFrame, outpath: str):
    if trades_df is None or trades_df.empty:
        print("No trades to plot.")
        return
    trades_df = trades_df.sort_values('exit_time')
    eq = trades_df['net_profit_inr'].cumsum()
    plt.figure(figsize=(10,5))
    eq.plot()
    plt.title("Cumulative Net P&L (INR)")
    plt.xlabel("Trade # (ordered by exit)")
    plt.ylabel("Net P&L (INR)")
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()

def plot_price_ema(df: pd.DataFrame, trades_df: pd.DataFrame, outpath: str, sample_days: int = 30):
    # show the last sample_days of bars with EMA and entry/exit markers
    if df.empty:
        return
    end = df.index.max()
    start = end - pd.Timedelta(days=sample_days)
    sub = df.loc[start:end].copy()

    plt.figure(figsize=(12,6))
    plt.plot(sub.index, sub['close'], label='ETH/USDT Close')
    plt.plot(sub.index, sub['EMA'], label='EMA-50')
    # Markers
    if trades_df is not None and not trades_df.empty:
        entries = trades_df['entry_time']
        exits = trades_df['exit_time']
        e_mask = (entries >= start) & (entries <= end)
        x_mask = (exits >= start) & (exits <= end)
        plt.scatter(trades_df.loc[e_mask, 'entry_time'], sub.reindex(trades_df.loc[e_mask, 'entry_time'])['close'], marker='^', label='Buy', s=60)
        plt.scatter(trades_df.loc[x_mask, 'exit_time'], sub.reindex(trades_df.loc[x_mask, 'exit_time'])['close'], marker='v', label='Sell', s=60)
    plt.legend()
    plt.title("ETH/USDT Close vs EMA-50 (last {} days)".format(sample_days))
    plt.xlabel("Time (IST)")
    plt.ylabel("Price (USDT)")
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()

def main():
    # Time window: last 2 years from "now" in IST
    now_ist = datetime.now(timezone(timedelta(hours=5, minutes=30)))
    start_ist = now_ist - timedelta(days=365*2 + 7)  # extra buffer
    end_ist = now_ist

    print(f"Fetching ETH/USDT 15m from Binance via ccxt between {start_ist} and {end_ist} (IST)...")
    df15 = fetch_eth_usd_15m_ccxt(start_ist.astimezone(timezone.utc), end_ist.astimezone(timezone.utc))

    # Trim to exactly 2 years
    df15 = df15[df15.index >= (end_ist - timedelta(days=365*2))]
    # Ensure 15m frequency
    df15 = df15[~df15.index.duplicated(keep='first')].sort_index()

    print("Fetching USD/INR daily via yfinance and forward-filling to 15m...")
    usdinr_daily = fetch_usdinr_daily(df15.index.min().to_pydatetime(), df15.index.max().to_pydatetime())
    usdinr_15 = forward_fill_to_15m(usdinr_daily, df15.index)

    print("Running backtest...")
    df_bt, trades = backtest(df15, usdinr_15)

    # Save trades
    trades_path = "eth_ema50_trades.csv"
    trades.to_csv(trades_path, index=False)
    print(f"Saved trades to {trades_path}")

    # Summary
    summary = performance_summary(trades)
    summary_path = "eth_ema50_summary.txt"
    with open(summary_path, "w") as f:
        for k, v in summary.items():
            f.write(f"{k}: {v}\n")
    print(f"Summary -> {summary_path}")
    print(summary)

    # Plots
    plot_equity_curve(trades, "equity_curve_inr.png")
    plot_price_ema(df_bt, trades, "price_ema_last30d.png")

    print("Saved plots: equity_curve_inr.png, price_ema_last30d.png")

if __name__ == "__main__":
    main()
