#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ETH Weekly 30-Day Momentum Regime Strategy
------------------------------------------
Buys/Holds when 30-day return ≥ +buy_threshold.
Sells when 30-day return ≤ -sell_threshold.
Checks weekly on Sundays.
Applies 1.2% buy/sell fees and 30% tax on gains.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import argparse

BUY_FEE_RATE  = 0.012
SELL_FEE_RATE = 0.012
TAX_RATE      = 0.30
POSITION_USD  = 20000.0


def load_and_resample(csv_path):
    df = pd.read_csv(csv_path, parse_dates=["datetime"])
    df = df.set_index("datetime").sort_index()
    target_col = "ETH_INR" if "ETH_INR" in df.columns else "close"
    daily = df[target_col].resample("1D").last().dropna()
    return pd.DataFrame({"close": daily})


def run_strategy(df, buy_threshold=0.03, sell_threshold=0.03, lookback_days=30, verbose=True):
    df["30d_return"] = df["close"].pct_change(lookback_days)
    df["weekday"] = df.index.weekday
    df["is_sunday"] = df["weekday"] == 6

    in_pos = False
    qty = 0.0
    trades = []

    for day in df.index:
        if not df.at[day, "is_sunday"]:
            continue
        if np.isnan(df.at[day, "30d_return"]):
            continue

        ret = df.at[day, "30d_return"]

        if verbose:
            print(f"{day.date()} | 30D Return = {ret*100:.2f}% | ", end="")

        if not in_pos and ret >= buy_threshold:
            # BUY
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
            if verbose: print(f"✅ BUY at {entry_price:.2f} (Return={ret*100:.2f}%)")

        elif in_pos and ret <= -sell_threshold:
            # SELL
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
            if verbose:
                print("Hold" if in_pos else "No Action")

    trades_df = pd.DataFrame(trades)
    if not trades_df.empty and "net_profit_usd" in trades_df.columns:
        trades_df["cum_net_usd"] = trades_df["net_profit_usd"].fillna(0).cumsum()
    elif trades_df.empty:
        print("⚠️ No trades executed.")
    return trades_df


def plot_results(df, trades_df):
    plt.figure(figsize=(12,5))
    plt.plot(df.index, df["close"], label="ETH Price (INR)", color="blue")
    plt.title("ETH-INR Price with Weekly Momentum Regime Strategy")
    plt.xlabel("Date"); plt.ylabel("Price (INR)")
    if not trades_df.empty:
        buys = trades_df["entry_date"]
        sells = trades_df["exit_date"].dropna() if "exit_date" in trades_df else []
        plt.scatter(buys, df.reindex(buys)["close"], color="black", marker="^", s=70, label="Buy")
        plt.scatter(sells, df.reindex(sells)["close"], color="red", marker="v", s=70, label="Sell")
    plt.legend()
    plt.tight_layout()
    plt.savefig("eth_weekly_momentum_regime_price.png", dpi=150)
    plt.close()

    if not trades_df.empty:
        eq = trades_df["cum_net_usd"]
        plt.figure(figsize=(10,4))
        plt.plot(eq, label="Cumulative Net P&L (USD)", color="green")
        plt.title("Cumulative Net Profit (USD)")
        plt.xlabel("Trade #")
        plt.ylabel("Net P&L (USD)")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig("eth_weekly_momentum_regime_equity.png", dpi=150)
        plt.close()


def summarize(trades_df):
    if trades_df.empty:
        return pd.DataFrame([{"num_trades":0,"win_rate_%":0,"net_profit_usd":0}])
    closed = trades_df.dropna(subset=["exit_date"])
    wins = (closed["net_profit_usd"] > 0).mean() * 100 if not closed.empty else 0
    return pd.DataFrame([{
        "num_trades": len(closed),
        "win_rate_%": wins,
        "net_profit_usd": closed["net_profit_usd"].sum(),
        "avg_trade_net_usd": closed["net_profit_usd"].mean() if not closed.empty else 0,
        "total_tax_usd": closed["tax_usd"].sum()
    }])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ETH Weekly 30-Day Momentum Regime Strategy")
    parser.add_argument("--csv", type=str, default="eth_inr_15m.csv", help="Path to ETH-INR or ETH-USD CSV file")
    parser.add_argument("--buy_threshold", type=float, default=0.03, help="30-day return threshold for BUY (e.g., 0.03 for +3%)")
    parser.add_argument("--sell_threshold", type=float, default=0.03, help="30-day return threshold for SELL (e.g., 0.03 for -3%)")
    args = parser.parse_args()

    df = load_and_resample(args.csv)
    print(f"Data range: {df.index.min().date()} → {df.index.max().date()}, {len(df)} daily points")

    trades = run_strategy(df, args.buy_threshold, args.sell_threshold, lookback_days=30, verbose=True)
    summary = summarize(trades)
    summary.to_csv("eth_weekly_momentum_regime_summary.csv", index=False)
    trades.to_csv("eth_weekly_momentum_regime_trades.csv", index=False)
    plot_results(df, trades)

    print("\n✅ Done. Results:")
    print(summary)
    print("Saved:")
    print(" - eth_weekly_momentum_regime_trades.csv")
    print(" - eth_weekly_momentum_regime_summary.csv")
    print(" - eth_weekly_momentum_regime_price.png")
    print(" - eth_weekly_momentum_regime_equity.png")

