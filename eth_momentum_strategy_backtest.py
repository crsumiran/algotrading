#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ETH Momentum Strategy Backtest
--------------------------------
Runs two tested momentum strategies on 15-minute ETH/USD data:
  1. EMA20/EMA50 cross with EMA200 trend filter
  2. Price > EMA50 by 0.5% with EMA50 exit

Outputs:
  - CSVs for trades & performance summary
  - PNGs for equity curve and price with buy/sell markers
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import timedelta

def ema(series, span): 
    return series.ewm(span=span, adjust=False).mean()

def stayed_true(mask, i, k):
    if k <= 0: return True
    if i - k + 1 < 0: return False
    return mask[i-k+1:i+1].all()

def run_backtest(df, entry, exit, filter_rule=None, position_usd=200.0, tax_rate=0.30):
    close = df["close"].values
    index = df.index
    n = len(df)
    masks = {}

    # --- Entry Conditions ---
    if entry["type"] == "ema_cross":
        f, s = entry["fast"], entry["slow"]
        farr, sarr = df[f"EMA_{f}"].values, df[f"EMA_{s}"].values
        masks["entry_ok"] = (farr > sarr) & (np.r_[False, (farr[:-1] <= sarr[:-1])])

    elif entry["type"] == "price_above_ema":
        e, alpha = entry["ema"], entry.get("alpha", 0.0)
        ema_arr = df[f"EMA_{e}"].values
        masks["entry_ok"] = close > (1.0 + alpha) * ema_arr

    # --- Exit Conditions ---
    if exit["type"] == "ema_cross_down":
        f, s = exit["fast"], exit["slow"]
        farr, sarr = df[f"EMA_{f}"].values, df[f"EMA_{s}"].values
        masks["exit_ok"] = (farr < sarr) & (np.r_[False, (farr[:-1] >= sarr[:-1])])

    elif exit["type"] == "cross_below_ema":
        e = exit["ema"]
        ema_arr_x = df[f"EMA_{e}"].values
        masks["exit_ok"] = close < ema_arr_x

    # --- Trend Filter ---
    if filter_rule and filter_rule.get("type") == "above_trend_ema":
        e = filter_rule["ema"]
        masks["trend_ok"] = close > df[f"EMA_{e}"].values
    else:
        masks["trend_ok"] = np.ones(n, dtype=bool)

    # --- Simulation Loop ---
    in_pos = False
    qty = 0.0
    trades = []
    confirm_in, confirm_out = entry.get("confirm_bars", 0), exit.get("confirm_bars", 0)

    i = 1
    while i < n:
        if not in_pos:
            if masks["trend_ok"][i] and stayed_true(masks["entry_ok"], i, confirm_in):
                j = min(i + 1, n - 1)
                entry_price = float(close[j])
                qty = position_usd / entry_price
                trades.append({"entry_time": index[j], "entry_price": entry_price, "qty": qty})
                in_pos = True
                i = j + 1
                continue
        else:
            if stayed_true(masks["exit_ok"], i, confirm_out):
                j = min(i + 1, n - 1)
                exit_price = float(close[j])
                profit = qty * exit_price - position_usd
                tax = tax_rate * profit if profit > 0 else 0.0
                net = profit - tax
                trades[-1].update({
                    "exit_time": index[j],
                    "exit_price": exit_price,
                    "profit_usd_before_tax": profit,
                    "tax_usd": tax,
                    "net_profit_usd": net
                })
                in_pos = False
                qty = 0.0
                i = j + 1
                continue
        i += 1

    trades_df = pd.DataFrame(trades)
    if trades_df.empty:
        return trades_df, {"net_profit_usd": 0, "num_trades": 0, "win_rate": 0}

    trades_df["cum_net"] = trades_df["net_profit_usd"].cumsum()
    wins = (trades_df["net_profit_usd"] > 0).mean() * 100
    perf = {
        "num_trades": len(trades_df),
        "win_rate": wins,
        "net_profit_usd": trades_df["net_profit_usd"].sum(),
        "avg_trade_net_usd": trades_df["net_profit_usd"].mean(),
        "total_tax_usd": trades_df["tax_usd"].sum(),
    }
    return trades_df, perf

def plot_equity_curve(trades_df, outpath, title="Equity Curve"):
    if trades_df is None or trades_df.empty:
        print(f"⚠️ No trades found for {title}, skipping equity plot.")
        return
    if "cum_net" not in trades_df.columns:
        trades_df["cum_net"] = trades_df["net_profit_usd"].cumsum()

    eq = trades_df["cum_net"]
    plt.figure(figsize=(10,5))
    plt.plot(eq, color="blue")
    plt.title(title)
    plt.xlabel("Trade #")
    plt.ylabel("Cumulative Net P&L (USD)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()


#def plot_equity_curve(trades_df, outpath, title="Equity Curve"):
#    eq = trades_df["cum_net"]
#    plt.figure(figsize=(10,5))
#    plt.plot(eq, color="blue")
#    plt.title(title)
#    plt.xlabel("Trade #")
#    plt.ylabel("Cumulative Net P&L (USD)")
#    plt.grid(alpha=0.3)
#    plt.tight_layout()
#    plt.savefig(outpath, dpi=150)
#    plt.close()

def plot_price_markers(df, trades_df, outpath, used_emas, days=45):
    sub = df.loc[df.index >= df.index.max() - pd.Timedelta(days=days)]
    plt.figure(figsize=(12,6))
    plt.plot(sub.index, sub["close"], label="ETH/USDT", color="blue")
    for p in used_emas:
        plt.plot(sub.index, sub[f"EMA_{p}"], label=f"EMA {p}", alpha=0.7)
    e_mask = (trades_df["entry_time"] >= sub.index.min()) & (trades_df["entry_time"] <= sub.index.max())
    x_mask = (trades_df["exit_time"] >= sub.index.min()) & (trades_df["exit_time"] <= sub.index.max())
    plt.scatter(trades_df.loc[e_mask, "entry_time"],
                sub.reindex(trades_df.loc[e_mask, "entry_time"])["close"],
                color="black", marker="^", label="Buy", s=70)
    plt.scatter(trades_df.loc[x_mask, "exit_time"],
                sub.reindex(trades_df.loc[x_mask, "exit_time"])["close"],
                color="red", marker="v", label="Sell", s=70)
    plt.legend()
    plt.title("Price with Buy/Sell Markers (last 45 days)")
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()

if __name__ == "__main__":
    eth = pd.read_csv("eth_usd_15m.csv", parse_dates=["datetime"]).set_index("datetime")
    eth = eth.sort_index()
    for p in [20, 50, 100, 200]:
        eth[f"EMA_{p}"] = ema(eth["close"], p)

    # Strategy 1: Dual EMA Cross + Trend Filter
    s1_entry = {"type": "ema_cross", "fast": 20, "slow": 50, "confirm_bars": 2}
    s1_exit = {"type": "ema_cross_down", "fast": 20, "slow": 50, "confirm_bars": 1}
    s1_filter = {"type": "above_trend_ema", "ema": 200}

    trades1, perf1 = run_backtest(eth, s1_entry, s1_exit, s1_filter)
    trades1.to_csv("eth_strategy1_dual_ema_trades.csv", index=False)
    if not trades1.empty:
        plot_equity_curve(trades1, "eth_strategy1_dual_ema_equity.png", "Strategy 1: EMA20/EMA50 (Trend Filter)")
        plot_price_markers(eth, trades1, "eth_strategy1_dual_ema_price.png", [20, 50, 200])

    # Strategy 2: Price > EMA50 + 0.5% buffer
    s2_entry = {"type": "price_above_ema", "ema": 50, "confirm_bars": 2, "alpha": 0.005}
    s2_exit = {"type": "cross_below_ema", "ema": 50, "confirm_bars": 1}

    trades2, perf2 = run_backtest(eth, s2_entry, s2_exit, None)
    trades2.to_csv("eth_strategy2_price_ema_trades.csv", index=False)
    if not trades1.empty:
        plot_equity_curve(trades2, "eth_strategy2_price_ema_equity.png", "Strategy 2: Price > EMA50 + 0.5% Buffer")
        plot_price_markers(eth, trades2, "eth_strategy2_price_ema_price.png", [50])

    summary = pd.DataFrame([{"Strategy": "Dual EMA (20/50 w/200 filter)", **perf1},
                            {"Strategy": "Price > EMA50 + 0.5%", **perf2}])
    summary.to_csv("eth_momentum_strategy_summary.csv", index=False)

    print("✅ Results dumped:")
    print("- eth_strategy1_dual_ema_trades.csv")
    print("- eth_strategy1_dual_ema_equity.png")
    print("- eth_strategy1_dual_ema_price.png")
    print("- eth_strategy2_price_ema_trades.csv")
    print("- eth_strategy2_price_ema_equity.png")
    print("- eth_strategy2_price_ema_price.png")
    print("- eth_momentum_strategy_summary.csv")
