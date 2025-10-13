#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ETH Momentum Regime Strategy (Multi-Timeframe + Filtered for Consolidation)
--------------------------------------------------------------------------
Evaluates at configurable intervals (daily, 4h, 2h, or weekly).
Buys/Holds when trailing 30-day return >= +buy_threshold.
Sells when trailing 30-day return <= -sell_threshold.

Filters:
  • EMA trend filter (trade only when EMA50 > EMA200)
  • RSI regime filter (buy only if RSI > 55, sell if RSI < 45)
  • ADX filter (only trade when ADX > 20)

Adds performance metrics (Sharpe, Max Drawdown) and plots indicators.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import argparse

BUY_FEE_RATE = 0.012
SELL_FEE_RATE = 0.012
TAX_RATE = 0.30
POSITION_USD = 200.0

# ----------------------------------
# Data Handling
# ----------------------------------

def load_data(csv_path):
    df = pd.read_csv(csv_path, parse_dates=["datetime"])
    df = df.set_index("datetime").sort_index()
    target_col = "ETH_INR" if "ETH_INR" in df.columns else "close"
    return pd.DataFrame({"close": df[target_col]})

def resample_data(df, eval_interval):
    if eval_interval == "daily":
        return df.resample("1D").last().dropna()
    elif eval_interval == "4h":
        return df.resample("4H").last().dropna()
    elif eval_interval == "2h":
        return df.resample("2H").last().dropna()
    elif eval_interval == "weekly":
        return df.resample("1W").last().dropna()
    else:
        raise ValueError(f"Unsupported eval_interval '{eval_interval}'. Use daily, 4h, 2h, or weekly.")

# ----------------------------------
# Indicator Computation
# ----------------------------------

def compute_indicators(df):
    df["EMA50"] = df["close"].ewm(span=50, adjust=False).mean()
    df["EMA200"] = df["close"].ewm(span=200, adjust=False).mean()

    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(14, min_periods=14).mean()
    avg_loss = loss.rolling(14, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))

    high = df["close"].rolling(2).max()
    low = df["close"].rolling(2).min()
    plus_dm = high.diff()
    minus_dm = -low.diff()
    tr = (high - low).abs()
    atr = tr.rolling(14, min_periods=14).mean()
    plus_di = 100 * (plus_dm.ewm(span=14, adjust=False).mean() / atr)
    minus_di = 100 * (minus_dm.ewm(span=14, adjust=False).mean() / atr)
    dx = (abs(plus_di - minus_di) / (plus_di + minus_di)) * 100
    df["ADX"] = dx.ewm(span=14, adjust=False).mean()
    return df

# ----------------------------------
# Core Strategy Logic
# ----------------------------------

def run_strategy(df, buy_threshold=0.03, sell_threshold=0.03, lookback_days=30, eval_interval="weekly", verbose=True):
    df["lookback_return"] = df["close"].pct_change(lookback_days)
    if eval_interval == "weekly":
        df["weekday"] = df.index.weekday
        df["is_eval_point"] = df["weekday"] == 6
    else:
        df["is_eval_point"] = True

    in_pos = False
    qty = 0.0
    trades = []

    for day in df.index:
        if not df.at[day, "is_eval_point"]:
            continue
        ret = df.at[day, "lookback_return"]
        if np.isnan(ret):
            continue

        if verbose:
            print(f"{day} | {eval_interval.upper()} | 30D Return = {ret*100:.2f}% | ", end="")

        ema50, ema200 = df.at[day, "EMA50"], df.at[day, "EMA200"]
        rsi, adx = df.at[day, "RSI"], df.at[day, "ADX"]

        if not in_pos and ret >= buy_threshold:
            if ema50 < ema200 or rsi < 55 or adx < 20:
                if verbose: print("🚫 Skip buy (no trend strength)")
                continue
            entry_price = float(df.at[day, "close"])
            fee_buy = BUY_FEE_RATE * POSITION_USD
            qty = (POSITION_USD - fee_buy) / entry_price
            trades.append({
                "entry_date": day,
                "entry_price": entry_price,
                "buy_fee_usd": fee_buy,
                "qty": qty,
                "position_usd": POSITION_USD
            })
            in_pos = True
            if verbose: print(f"✅ BUY at {entry_price:.2f}")

        elif in_pos and ret <= -sell_threshold:
            if rsi > 45 or adx < 20:
                if verbose: print("🚫 Skip sell (still trend/consolidation)")
                continue
            exit_price = float(df.at[day, "close"])
            gross = qty * exit_price
            fee_sell = SELL_FEE_RATE * gross
            net_after_fee = gross - fee_sell
            profit = net_after_fee - POSITION_USD
            tax = TAX_RATE * profit if profit > 0 else 0.0
            net_profit = profit - tax
            trades[-1].update({
                "exit_date": day,
                "exit_price": exit_price,
                "sell_fee_usd": fee_sell,
                "profit_usd_before_tax": profit,
                "tax_usd": tax,
                "net_profit_usd": net_profit
            })
            in_pos = False
            qty = 0.0
            if verbose: print(f"💰 SELL at {exit_price:.2f} | Net Profit = {net_profit:.2f}")
        else:
            if verbose: print("Hold" if in_pos else "No Action")

    trades_df = pd.DataFrame(trades)
    if not trades_df.empty and "net_profit_usd" in trades_df.columns:
        trades_df["cum_net_usd"] = trades_df["net_profit_usd"].fillna(0).cumsum()
    elif trades_df.empty:
        print("⚠️ No trades executed.")
    return trades_df

# ----------------------------------
# Plot and Analysis
# ----------------------------------

def plot_results(df, trades_df, eval_interval):
    import matplotlib.dates as mdates
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 9), sharex=True,
                                        gridspec_kw={'height_ratios': [3, 1, 1]})

    ax1.plot(df.index, df["close"], label="ETH Price", color="blue")
    ax1.plot(df.index, df["EMA50"], label="EMA 50", color="orange")
    ax1.plot(df.index, df["EMA200"], label="EMA 200", color="green")
    if not trades_df.empty:
        buys = trades_df["entry_date"]
        sells = trades_df["exit_date"].dropna() if "exit_date" in trades_df else []
        ax1.scatter(buys, df.reindex(buys)["close"], color="black", marker="^", s=70, label="Buy")
        ax1.scatter(sells, df.reindex(sells)["close"], color="red", marker="v", s=70, label="Sell")
    ax1.set_title(f"ETH Momentum ({eval_interval.upper()}) Regime with EMA+RSI+ADX Filters")
    ax1.set_ylabel("Price")
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.plot(df.index, df["RSI"], color="purple", label="RSI (14)")
    ax2.fill_between(df.index, 40, 60, color="gray", alpha=0.1)
    ax2.axhline(70, color="red", linestyle="--", linewidth=0.8)
    ax2.axhline(30, color="green", linestyle="--", linewidth=0.8)
    ax2.axhline(50, color="gray", linestyle="--", linewidth=0.5)
    ax2.set_ylabel("RSI")
    ax2.legend()
    ax2.grid(alpha=0.3)

    ax3.plot(df.index, df["ADX"], color="brown", label="ADX (14)")
    ax3.axhline(20, color="gray", linestyle="--", linewidth=0.8)
    ax3.set_ylabel("ADX")
    ax3.legend()
    ax3.grid(alpha=0.3)
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    plt.tight_layout()
    plt.savefig(f"eth_momentum_filtered_{eval_interval}_indicators.png", dpi=150)
    plt.close()

# ----------------------------------
# Metrics
# ----------------------------------

def compute_metrics(trades_df):
    if trades_df.empty:
        return {"Sharpe":0, "Max_Drawdown_%":0}
    eq = trades_df["cum_net_usd"]
    daily_returns = eq.diff().dropna()
    sharpe = (daily_returns.mean() / daily_returns.std()) * np.sqrt(252) if daily_returns.std()!=0 else 0
    rolling_max = eq.cummax()
    drawdown = (eq - rolling_max) / rolling_max
    max_dd = drawdown.min() * 100
    return {"Sharpe": round(sharpe, 2), "Max_Drawdown_%": round(max_dd, 2)}

# ----------------------------------
# Main
# ----------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ETH Momentum Regime Strategy (Filtered Multi-Timeframe)")
    parser.add_argument("--csv", type=str, default="eth_inr_15m.csv", help="Path to CSV file")
    parser.add_argument("--buy_threshold", type=float, default=0.03, help="Return threshold for BUY (default 0.03)")
    parser.add_argument("--sell_threshold", type=float, default=0.03, help="Return threshold for SELL (default 0.03)")
    parser.add_argument("--eval_interval", type=str, default="weekly", choices=["daily","4h","2h","weekly"], help="Evaluation frequency")
    args = parser.parse_args()

    df_raw = load_data(args.csv)
    df = resample_data(df_raw, args.eval_interval)
    df = compute_indicators(df)

    print(f"Data range: {df.index.min().date()} → {df.index.max().date()} ({len(df)} samples)")
    trades = run_strategy(df, args.buy_threshold, args.sell_threshold, lookback_days=30, eval_interval=args.eval_interval, verbose=True)

    metrics = compute_metrics(trades)
    summary = pd.DataFrame([{**metrics, "num_trades": len(trades)}])
    summary.to_csv(f"eth_momentum_filtered_{args.eval_interval}_summary.csv", index=False)
    trades.to_csv(f"eth_momentum_filtered_{args.eval_interval}_trades.csv", index=False)
    plot_results(df, trades, args.eval_interval)

    print("\n✅ Done. Results saved:")
    print(f"- eth_momentum_filtered_{args.eval_interval}_summary.csv")
    print(f"- eth_momentum_filtered_{args.eval_interval}_trades.csv")
    print(f"- eth_momentum_filtered_{args.eval_interval}_indicators.png")
    print(f"Metrics: {metrics}")
