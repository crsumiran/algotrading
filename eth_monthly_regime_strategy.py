#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ETH Monthly Regime Strategy (User-Start, Fees, Tax)
--------------------------------------------------
Data: ETH/USDT (USD) at 15-minute or higher frequency in a CSV named 'eth_usd_15m.csv'
Columns required: datetime, open, high, low, close, volume

Strategy (daily evaluation with monthly entries):
- On the first trading day of each month (>= user-chosen start date):
    Enter (invest $200) if BOTH are true:
      1) In the PREVIOUS 2 months, price "hit a bottom below EMA50"
         (we interpret this as: there exists a local minimum whose close < EMA50 in the last 60 calendar days)
      2) Before the first of the month, price crossed ABOVE EMA50 and on the first trading day, close > EMA50.
- Exit condition (checked daily while in position):
      If today's close < EMA50 AND today's close is below the rolling 2-month high (i.e., drawdown from 60-day high).

Costs & Taxes:
- Apply 1.2% fees at buy AND 1.2% fees at sell.
- Tax 30% on positive profits only (no loss offset).

Outputs:
- eth_monthly_regime_trades.csv     (trade ledger)
- eth_monthly_regime_summary.csv    (performance summary)
- eth_monthly_regime_equity.png     (equity curve, USD net)
- eth_monthly_regime_price.png      (price with EMA50 and buy/sell markers)

Usage:
    python eth_monthly_regime_strategy.py --start 2023-10-01 --csv eth_usd_15m.csv
"""

import argparse
import pandas as pd
import numpy as np
import ccxt
import time
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

BUY_FEE_RATE  = 0.012  # 1.2%
SELL_FEE_RATE = 0.012  # 1.2%
TAX_RATE      = 0.30   # 30% on gains only
POSITION_USD  = 200.0

def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()

def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, parse_dates=['datetime'])
    df = df.sort_values('datetime').set_index('datetime')
    req = ['open','high','low','close','volume']
    missing = [c for c in req if c not in df.columns]
    if missing:
        raise ValueError(f"Input CSV missing columns: {missing}")
    return df

def resample_daily(df15: pd.DataFrame) -> pd.DataFrame:
    daily = pd.DataFrame()
    daily['open']   = df15['open'].resample('1D').first()
    daily['high']   = df15['high'].resample('1D').max()
    daily['low']    = df15['low'].resample('1D').min()
    daily['close']  = df15['close'].resample('1D').last()
    daily['volume'] = df15['volume'].resample('1D').sum()
    daily = daily.dropna(subset=['close']).copy()
    return daily

def local_minima_mask(series: pd.Series, window: int = 5) -> pd.Series:
    if window % 2 == 0:
        window += 1
    roll_min = series.rolling(window=window, center=True, min_periods=window).min()
    return (series == roll_min)

def monthly_first_trading_days(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    df = pd.DataFrame(index=index)
    df['ym'] = df.index.to_period('M')
    firsts = df.groupby('ym').apply(lambda x: x.index.min())
    firsts = pd.DatetimeIndex(firsts.values)
    return firsts

def run_strategy(daily: pd.DataFrame, start_date: pd.Timestamp, verbose=True) -> pd.DataFrame:
    d = daily.copy()
    d['EMA50'] = ema(d['close'], 50)
    lookback_days = 60

    # Precompute signals
    d['is_local_min'] = local_minima_mask(d['close'], window=5).fillna(False)
    d['below_ema50']  = d['close'] < d['EMA50']
    d['cross_up']   = (d['close'] > d['EMA50']) & (d['close'].shift(1) <= d['EMA50'].shift(1))
    d['cross_down'] = (d['close'] < d['EMA50']) & (d['close'].shift(1) >= d['EMA50'].shift(1))
    d['roll60_high'] = d['close'].rolling(window=lookback_days, min_periods=1).max()

    # Find monthly first trading days
    first_days = monthly_first_trading_days(d.index)
    first_days = first_days[first_days >= pd.Timestamp(start_date).normalize()]
    first_days = first_days[first_days.isin(d.index)]

    if verbose:
        print(f"\n🗓 Checking from {start_date.date()} onward — {len(first_days)} monthly entry points found.")
        print("-" * 70)

    in_pos = False
    qty = 0.0
    trades = []
    trade_id = 0

    for day in d.index:
        if (not in_pos) and (day in first_days):
            start_lookback = day - pd.Timedelta(days=lookback_days)
            hist = d.loc[(d.index >= start_lookback) & (d.index < day)]

            cond1 = ((hist['is_local_min']) & (hist['below_ema50'])).any() if not hist.empty else False
            cond2 = (hist['cross_up'].any()) and (d.at[day, 'close'] > d.at[day, 'EMA50'])

            if verbose:
                print(f"\n📆 {day.date()} — Monthly check")
                print(f"   ↳ Bottom below EMA50 in last 60d: {cond1}")
                print(f"   ↳ Crossed up before this date: {hist['cross_up'].any()}")
                print(f"   ↳ Price > EMA50 today: {d.at[day, 'close'] > d.at[day, 'EMA50']}")

            if cond1 and cond2:
                entry_price = float(d.at[day, 'close'])
                fee_buy = BUY_FEE_RATE * POSITION_USD
                qty = (POSITION_USD - fee_buy) / entry_price
                trades.append({
                    'trade_id': trade_id,
                    'entry_date': day,
                    'entry_price': entry_price,
                    'buy_fee_usd': fee_buy,
                    'qty': qty,
                    'position_gross_usd': POSITION_USD
                })
                in_pos = True
                if verbose:
                    print(f"   ✅ BUY triggered at {entry_price:.2f} USD (qty={qty:.5f}, fee={fee_buy:.2f})")
                continue
            else:
                if verbose:
                    print("   ❌ Entry skipped (conditions not met)")

        if in_pos:
            if (d.at[day, 'close'] < d.at[day, 'EMA50']) and (d.at[day, 'close'] < d.at[day, 'roll60_high']):
                exit_price = float(d.at[day, 'close'])
                gross_proceeds = qty * exit_price
                fee_sell = SELL_FEE_RATE * gross_proceeds
                net_proceeds = gross_proceeds - fee_sell
                cost = POSITION_USD
                profit = net_proceeds - cost
                tax = TAX_RATE * profit if profit > 0 else 0.0
                net_profit = profit - tax
                trades[-1].update({
                    'exit_date': day,
                    'exit_price': exit_price,
                    'sell_fee_usd': fee_sell,
                    'gross_proceeds_usd': gross_proceeds,
                    'net_proceeds_usd': net_proceeds,
                    'profit_before_tax_usd': profit,
                    'tax_usd': tax,
                    'net_profit_usd': net_profit
                })
                in_pos = False
                if verbose:
                    print(f"   💰 SELL triggered at {exit_price:.2f} USD | Net P&L={net_profit:.2f}")
                trade_id += 1

    trades_df = pd.DataFrame(trades)
    if verbose:
        print(f"\n✅ Strategy completed — {len(trades_df)} trades executed ({sum(~trades_df['exit_date'].isna())} closed).")
        print("-" * 70)
    if not trades_df.empty and 'net_profit_usd' in trades_df.columns:
        trades_df['cum_net_usd'] = trades_df['net_profit_usd'].fillna(0).cumsum()
    return trades_df


#def run_strategy(daily: pd.DataFrame, start_date: pd.Timestamp) -> pd.DataFrame:
#    d = daily.copy()
#    d['EMA50'] = ema(d['close'], 50)
#    lookback_days = 60
#    d['is_local_min'] = local_minima_mask(d['close'], window=5).fillna(False)
#    d['below_ema50']  = d['close'] < d['EMA50']
#    d['cross_up']   = (d['close'] > d['EMA50']) & (d['close'].shift(1) <= d['EMA50'].shift(1))
#    d['cross_down'] = (d['close'] < d['EMA50']) & (d['close'].shift(1) >= d['EMA50'].shift(1))
#    d['roll60_high'] = d['close'].rolling(window=lookback_days, min_periods=1).max()
#
#    first_days = monthly_first_trading_days(d.index)
#    first_days = first_days[first_days >= pd.Timestamp(start_date).normalize()]
#    first_days = first_days[first_days.isin(d.index)]
#
#    in_pos = False
#    qty = 0.0
#    trades = []
#
#    for day in d.index:
#        if (not in_pos) and (day in first_days):
#            start_lookback = day - pd.Timedelta(days=lookback_days)
#            hist = d.loc[(d.index >= start_lookback) & (d.index < day)]
#            cond1 = ((hist['is_local_min']) & (hist['below_ema50'])).any() if not hist.empty else False
#            cond2 = (hist['cross_up'].any()) and (d.at[day, 'close'] > d.at[day, 'EMA50'])
#            if cond1 and cond2:
#                entry_price = float(d.at[day, 'close'])
#                gross_usd = POSITION_USD
#                fee_buy = BUY_FEE_RATE * gross_usd
#                net_invested = gross_usd - fee_buy
#                qty = net_invested / entry_price
#                trades.append({
#                    'entry_date': day,
#                    'entry_price': entry_price,
#                    'buy_fee_usd': fee_buy,
#                    'qty': qty,
#                    'position_gross_usd': POSITION_USD
#                })
#                in_pos = True
#                continue
#
#        if in_pos:
#            if (d.at[day, 'close'] < d.at[day, 'EMA50']) and (d.at[day, 'close'] < d.at[day, 'roll60_high']):
#                exit_price = float(d.at[day, 'close'])
#                gross_proceeds = qty * exit_price
#                fee_sell = SELL_FEE_RATE * gross_proceeds
#                net_proceeds = gross_proceeds - fee_sell
#                cost = POSITION_USD
#                profit = net_proceeds - cost
#                tax = TAX_RATE * profit if profit > 0 else 0.0
#                net_profit = profit - tax
#                trades[-1].update({
#                    'exit_date': day,
#                    'exit_price': exit_price,
#                    'sell_fee_usd': fee_sell,
#                    'gross_proceeds_usd': gross_proceeds,
#                    'net_proceeds_usd': net_proceeds,
#                    'profit_before_tax_usd': profit,
#                    'tax_usd': tax,
#                    'net_profit_usd': net_profit
#                })
#                in_pos = False
#                qty = 0.0
#
#    trades_df = pd.DataFrame(trades)
#    if not trades_df.empty and 'net_profit_usd' in trades_df.columns:
#        trades_df['cum_net_usd'] = trades_df['net_profit_usd'].fillna(0).cumsum()
#    return trades_df

def plot_equity(trades_df: pd.DataFrame, outpath: str):
    if trades_df.empty or 'cum_net_usd' not in trades_df.columns:
        print("No trades to plot equity.")
        return
    plt.figure(figsize=(10,5))
    plt.plot(trades_df['cum_net_usd'])
    plt.title('Cumulative Net P&L (USD)')
    plt.xlabel('Trade # (ordered by exit)')
    plt.ylabel('Net P&L (USD)')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()

def plot_price(daily: pd.DataFrame, trades_df: pd.DataFrame, outpath: str, days: int = 180):
    sub = daily.iloc[-days:].copy()
    sub['EMA50'] = ema(sub['close'], 50)
    plt.figure(figsize=(12,6))
    plt.plot(sub.index, sub['close'], label='ETH/USDT', color='blue')
    plt.plot(sub.index, sub['EMA50'], label='EMA50', color='orange')
    if not trades_df.empty:
        if 'entry_date' in trades_df.columns:
            es = trades_df['entry_date'].dropna()
            plt.scatter(es, sub.reindex(es)['close'], marker='^', color='black', s=70, label='Buy')
        if 'exit_date' in trades_df.columns:
            xs = trades_df['exit_date'].dropna()
            plt.scatter(xs, sub.reindex(xs)['close'], marker='v', color='red', s=70, label='Sell')
    plt.legend()
    plt.title(f'Price & EMA50 with Trades (last {days} days)')
    plt.xlabel('Date')
    plt.ylabel('USD')
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()

def summarize(trades_df: pd.DataFrame) -> pd.DataFrame:
    if trades_df.empty:
        return pd.DataFrame([{
            'num_trades': 0, 'win_rate_%': 0.0,
            'net_profit_usd': 0.0, 'avg_trade_net_usd': 0.0,
            'total_fees_usd': 0.0, 'total_tax_usd': 0.0
        }])
    closed = trades_df.dropna(subset=['exit_date']) if 'exit_date' in trades_df.columns else trades_df.iloc[0:0]
    if closed.empty:
        return pd.DataFrame([{
            'num_trades': len(trades_df), 'win_rate_%': 0.0,
            'net_profit_usd': 0.0, 'avg_trade_net_usd': 0.0,
            'total_fees_usd': trades_df['buy_fee_usd'].sum(), 'total_tax_usd': 0.0
        }])
    wins = (closed['net_profit_usd'] > 0).mean() * 100.0
    return pd.DataFrame([{
        'num_trades': len(closed),
        'win_rate_%': wins,
        'net_profit_usd': closed['net_profit_usd'].sum(),
        'avg_trade_net_usd': closed['net_profit_usd'].mean(),
        'total_fees_usd': closed['buy_fee_usd'].fillna(0).sum() + closed['sell_fee_usd'].fillna(0).sum(),
        'total_tax_usd': closed['tax_usd'].fillna(0).sum()
    }])

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--start', type=str, required=True, help='Start date (YYYY-MM-DD) for monthly checks')
    parser.add_argument('--csv', type=str, default='eth_inr_15m.csv', help='Path to ETH 15m CSV')
    args = parser.parse_args()

    start_date = pd.to_datetime(args.start).normalize()
    print("csv to read ", args.csv)
    df15 = load_data(args.csv)
    daily = resample_daily(df15)
    trades = run_strategy(daily, start_date=start_date)

    trades.to_csv('eth_monthly_regime_trades.csv', index=False)
    summary = summarize(trades)
    summary.to_csv('eth_monthly_regime_summary.csv', index=False)

    plot_equity(trades, 'eth_monthly_regime_equity.png')
    plot_price(daily, trades, 'eth_monthly_regime_price.png', days=180)

    print('✅ Done. Generated:')
    print('- eth_monthly_regime_trades.csv')
    print('- eth_monthly_regime_summary.csv')
    print('- eth_monthly_regime_equity.png')
    print('- eth_monthly_regime_price.png')

if __name__ == '__main__':
    main()
