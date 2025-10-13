#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ETH Momentum Regime Strategy (Multi-Timeframe)
----------------------------------------------
Buys/Holds when trailing 30-day return >= +buy_threshold.
Sells when trailing 30-day return <= -sell_threshold.
Can evaluate at user-selected intervals: daily, 4h, 2h, or weekly.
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


def run_strategy(df, buy_threshold=0.03, sell_threshold=0.03, lookback_days=30, eval_interval="weekly", verbose=True):
    df["lookback_return"] = df["close"].pct_change(lookback_days)
    if eval_interval == "weekly":
        df["weekday"] = df.index.weekday
        df["is_eval_point"] = df["weekday"] == 6
    else:
        # Every bar is an evaluation point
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
            print(f"{day} | {eval_interval.upper()} | 30-Day Return = {ret*100:.2f}% | ", end="")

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


def plot_results(df, trades_df, eval_interval):
    plt.figure(figsize=(12,5))
    plt.plot(df.index, df["close"], label="ETH Price", color="blue")
    plt.title(f"ETH Price with {eval_interval.upper()} Momentum Regime Strategy")
    plt.xlabel("Date"); plt.ylabel("Price")
    if not trades_df.empty:
        buys = trades_df["entry_date"]
        sells = trades_df["exit_date"].dropna() if "exit_date" in trades_df else []
        plt.scatter(buys, df.reindex(buys)["close"], color="black", marker="^", s=70, label="Buy")
        plt.scatter(sells, df.reindex(sells)["close"], color="red", marker="v", s=70, label="Sell")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"eth_momentum_{eval_interval}_price.png", dpi=150)
    plt.close()

    if not trades_df.empty:
        eq = trades_df["cum_net_usd"]
        plt.figure(figsize=(10,4))
        plt.plot(eq, color="green")
        plt.title("Cumulative Net P&L (USD)")
        plt.xlabel("Trade #"); plt.ylabel("Net P&L (USD)")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"eth_momentum_{eval_interval}_equity.png", dpi=150)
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
    parser = argparse.ArgumentParser(description="ETH Multi-Timeframe Momentum Regime Strategy")
    parser.add_argument("--csv", type=str, default="eth_inr_15m.csv", help="Path to CSV file")
    parser.add_argument("--buy_threshold", type=float, default=0.03, help="Return threshold for BUY (e.g., 0.03 for +3%)")
    parser.add_argument("--sell_threshold", type=float, default=0.03, help="Return threshold for SELL (e.g., 0.03 for -3%)")
    parser.add_argument("--eval_interval", type=str, default="weekly",
                        choices=["daily","4h","2h","weekly"], help="Evaluation frequency (daily, 4h, 2h, weekly)")
    args = parser.parse_args()

    df_raw = load_data(args.csv)
    df = resample_data(df_raw, args.eval_interval)
    print(f"Data range: {df.index.min().date()} → {df.index.max().date()} ({len(df)} samples)")
    trades = run_strategy(df, args.buy_threshold, args.sell_threshold,
                          lookback_days=30, eval_interval=args.eval_interval, verbose=True)
    summary = summarize(trades)
    summary.to_csv(f"eth_momentum_{args.eval_interval}_summary.csv", index=False)
    trades.to_csv(f"eth_momentum_{args.eval_interval}_trades.csv", index=False)
    plot_results(df, trades, args.eval_interval)

    print("\n✅ Done. Results:")
    print(summary)
    print(f"Saved results for {args.eval_interval} interval.")

