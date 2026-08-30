import copy
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf


BASE_DIR = Path(__file__).resolve().parent
TICKER_FILE = BASE_DIR / "tickers.txt"
BENCHMARKS = ("SPY", "QQQ", "RSP")


@dataclass(frozen=True)
class BacktestConfig:
    # Two years; yfinance's end date is exclusive.
    start_date: str = "2024-08-29"
    end_date: str = "2026-08-29"
    warmup_start: str = "2023-08-01"
    initial_capital: float = 5000.0
    max_stocks: int = 10
    st_tax_rate: float = 0.34
    lt_tax_rate: float = 0.125
    lt_days: int = 730
    fractional_shares: bool = True
    minimum_order_notional: float = 10.0
    commission_bps: float = 1.0
    minimum_commission: float = 0.01
    slippage_bps: float = 5.0
    rebalance: bool = True
    rebalance_band: float = 0.10
    stale_sessions: int = 5
    stale_exit_haircut: float = 0.10
    universe_label: str = "STATIC_CURRENT_SP500_NASDAQ100"


@dataclass
class Lot:
    shares: float
    cost_per_share: float
    entry_date: pd.Timestamp


class TaxManager:
    """Monthly tax settlement with positive-valued loss carry-forwards."""

    def __init__(self, config):
        self.config = config
        self.st_loss_carryforward = 0.0
        self.lt_loss_carryforward = 0.0
        self.total_tax_paid = 0.0

    @staticmethod
    def _bucket_tax(month_gain, loss_carryforward, rate):
        net = month_gain - loss_carryforward
        if net > 0:
            return net * rate, 0.0
        return 0.0, -net

    def assess(self, realized_rows):
        st_gain = sum(r["pnl"] for r in realized_rows if r["tax_type"] == "ST")
        lt_gain = sum(r["pnl"] for r in realized_rows if r["tax_type"] == "LT")
        st_tax, self.st_loss_carryforward = self._bucket_tax(
            st_gain, self.st_loss_carryforward, self.config.st_tax_rate
        )
        lt_tax, self.lt_loss_carryforward = self._bucket_tax(
            lt_gain, self.lt_loss_carryforward, self.config.lt_tax_rate
        )
        return st_tax + lt_tax

    def pay(self, amount):
        self.total_tax_paid += amount


class Portfolio:
    """Cash portfolio with FIFO tax lots and no implicit borrowing."""

    def __init__(self, capital, config):
        self.cash = float(capital)
        self.config = config
        self.lots = {}
        self.next_order_id = 1

    def tickers(self):
        return list(self.lots)

    def position_count(self):
        return len(self.lots)

    def shares(self, ticker):
        return sum(lot.shares for lot in self.lots.get(ticker, []))

    def market_value(self, ticker, price):
        return self.shares(ticker) * price

    def nav(self, prices):
        return self.cash + sum(
            self.market_value(ticker, prices[ticker])
            for ticker in self.lots
            if ticker in prices and np.isfinite(prices[ticker])
        )

    def _fee(self, notional):
        if notional <= 0:
            return 0.0
        return max(self.config.minimum_commission, notional * self.config.commission_bps / 10000)

    def buy(self, ticker, raw_price, target_notional, date, signal_date, action="BUY", reason="BREAKOUT"):
        if not np.isfinite(raw_price) or raw_price <= 0:
            return []
        if ticker not in self.lots and self.position_count() >= self.config.max_stocks:
            return []

        fill = raw_price * (1 + self.config.slippage_bps / 10000)
        gross = min(target_notional, max(0.0, self.cash - self.config.minimum_commission))
        if gross < self.config.minimum_order_notional:
            return []
        shares = gross / fill
        if not self.config.fractional_shares:
            shares = math.floor(shares)
        if shares <= 0:
            return []

        notional = shares * fill
        fee = self._fee(notional)
        if notional + fee > self.cash:
            shares = max(0.0, (self.cash - fee) / fill)
            if not self.config.fractional_shares:
                shares = math.floor(shares)
            notional = shares * fill
            fee = self._fee(notional)
        if shares <= 0 or notional < self.config.minimum_order_notional:
            return []

        self.cash -= notional + fee
        if self.cash < -1e-8:
            raise RuntimeError("Buy created negative cash")
        self.cash = max(0.0, self.cash)
        basis = (notional + fee) / shares
        self.lots.setdefault(ticker, []).append(Lot(shares, basis, pd.Timestamp(date)))
        order_id = self.next_order_id
        self.next_order_id += 1
        return [{
            "order_id": order_id,
            "date": pd.Timestamp(date).strftime("%Y-%m-%d"),
            "signal_date": pd.Timestamp(signal_date).strftime("%Y-%m-%d"),
            "ticker": ticker,
            "action": action,
            "reason": reason,
            "shares": shares,
            "raw_price": raw_price,
            "fill_price": fill,
            "notional": notional,
            "fee": fee,
            "lot_entry_date": pd.Timestamp(date).strftime("%Y-%m-%d"),
            "lot_entry_price": basis,
            "pnl": 0.0,
            "days_held": 0,
            "tax_type": "",
        }]

    def sell(self, ticker, raw_price, date, signal_date, shares=None, action="SELL", reason="BREAKDOWN"):
        if ticker not in self.lots or not np.isfinite(raw_price) or raw_price <= 0:
            return []
        available = self.shares(ticker)
        requested = available if shares is None else min(float(shares), available)
        if requested <= 1e-10:
            return []

        fill = raw_price * (1 - self.config.slippage_bps / 10000)
        notional = requested * fill
        fee = self._fee(notional)
        self.cash += notional - fee
        order_id = self.next_order_id
        self.next_order_id += 1

        remaining = requested
        rows = []
        kept = []
        for lot in self.lots[ticker]:
            sold = min(lot.shares, remaining)
            if sold > 1e-10:
                allocated_fee = fee * sold / requested
                proceeds = sold * fill - allocated_fee
                pnl = proceeds - sold * lot.cost_per_share
                days = (pd.Timestamp(date) - lot.entry_date).days
                rows.append({
                    "order_id": order_id,
                    "date": pd.Timestamp(date).strftime("%Y-%m-%d"),
                    "signal_date": pd.Timestamp(signal_date).strftime("%Y-%m-%d"),
                    "ticker": ticker,
                    "action": action,
                    "reason": reason,
                    "shares": sold,
                    "raw_price": raw_price,
                    "fill_price": fill,
                    "notional": sold * fill,
                    "fee": allocated_fee,
                    "lot_entry_date": lot.entry_date.strftime("%Y-%m-%d"),
                    "lot_entry_price": lot.cost_per_share,
                    "pnl": pnl,
                    "days_held": days,
                    "tax_type": "LT" if days >= self.config.lt_days else "ST",
                })
                lot.shares -= sold
                remaining -= sold
            if lot.shares > 1e-10:
                kept.append(lot)
        if kept:
            self.lots[ticker] = kept
        else:
            del self.lots[ticker]
        return rows


class DarvasBox:
    """Daily Darvas box using High/Low formation and Close confirmation.

    active_stop is independent from box construction, so protection remains
    active while a new box is being formed and can only ratchet upward.
    """

    def __init__(self):
        self.state = "SEARCH_TOP"
        self.top_candidate = None
        self.top_quiet = 0
        self.bottom_candidate = None
        self.bottom_quiet = 0
        self.box_top = None
        self.box_bottom = None
        self.active_stop = None

    def _start_top_search(self, high):
        self.state = "SEARCH_TOP"
        self.top_candidate = high
        self.top_quiet = 0
        self.bottom_candidate = None
        self.bottom_quiet = 0

    def reset_after_exit(self, high):
        self.box_top = None
        self.box_bottom = None
        self.active_stop = None
        self._start_top_search(high)

    def reject_entry(self):
        self.active_stop = None
        self.state = "BOXED"

    def update(self, high, low, close, holding=False):
        if not all(np.isfinite(x) for x in (high, low, close)):
            return None

        if holding and self.active_stop is not None and close < self.active_stop:
            stop = self.active_stop
            self.reset_after_exit(high)
            return {"side": "EXIT", "stop": stop}

        if self.state == "SEARCH_TOP":
            if self.top_candidate is None or high > self.top_candidate:
                self.top_candidate = high
                self.top_quiet = 0
            else:
                # Equal highs count as a session without a new extreme.
                self.top_quiet += 1
            if self.top_quiet >= 3:
                self.box_top = self.top_candidate
                self.state = "SEARCH_BOTTOM"
                self.bottom_candidate = low
                self.bottom_quiet = 0

        elif self.state == "SEARCH_BOTTOM":
            if self.bottom_candidate is None or low < self.bottom_candidate:
                self.bottom_candidate = low
                self.bottom_quiet = 0
            else:
                self.bottom_quiet += 1
            if self.bottom_quiet >= 3:
                self.box_bottom = self.bottom_candidate
                self.state = "BOXED"
                if holding:
                    self.active_stop = max(self.active_stop or -np.inf, self.box_bottom)

        elif self.state == "BOXED" and close > self.box_top:
            signal = None
            if not holding:
                self.active_stop = self.box_bottom
                signal = {
                    "side": "ENTRY",
                    "box_top": self.box_top,
                    "box_bottom": self.box_bottom,
                    "breakout_pct": close / self.box_top - 1,
                }
            self._start_top_search(high)
            return signal
        return None


class LegacyDarvasBox:
    """Original close-only state machine retained for comparison."""

    def __init__(self):
        self.top = None
        self.bottom = None
        self.state = "SEARCHING_TOP"
        self.top_candidate = None
        self.bottom_candidate = None
        self.days_since_top_high = 0
        self.days_since_bottom_low = 0

    def update(self, price):
        if self.state == "SEARCHING_TOP":
            if self.top_candidate is None or price > self.top_candidate:
                self.top_candidate = price
                self.days_since_top_high = 0
            elif price != self.top_candidate:
                self.days_since_top_high += 1
            if self.days_since_top_high >= 3:
                self.top = self.top_candidate
                self.state = "SEARCHING_BOTTOM"
                self.bottom_candidate = None
                self.days_since_bottom_low = 0
        elif self.state == "SEARCHING_BOTTOM":
            if self.bottom_candidate is None or price < self.bottom_candidate:
                self.bottom_candidate = price
                self.days_since_bottom_low = 0
            else:
                self.days_since_bottom_low += 1
            if self.days_since_bottom_low >= 3:
                self.bottom = self.bottom_candidate
                self.state = "BOXED"
        elif self.state == "BOXED":
            if price > self.top:
                self.state = "SEARCHING_TOP"
                self.top_candidate = price
                self.days_since_top_high = 0
                return "BREAKOUT"
            if price < self.bottom:
                self.__init__()
                return "BREAKDOWN"
        return None


class LegacyTaxManager:
    """Original sign-bug tax calculation, retained only for legacy comparison."""

    def __init__(self, config):
        self.config = config
        self.st_loss_carryforward = 0.0
        self.lt_loss_carryforward = 0.0
        self.total_tax_paid = 0.0

    def assess(self, rows):
        st_gain = sum(r["pnl"] for r in rows if r["tax_type"] == "ST")
        lt_gain = sum(r["pnl"] for r in rows if r["tax_type"] == "LT")
        net_st = st_gain + self.st_loss_carryforward
        if net_st < 0:
            self.st_loss_carryforward = -net_st
            st_tax = 0.0
        else:
            self.st_loss_carryforward = 0.0
            st_tax = net_st * self.config.st_tax_rate
        net_lt = lt_gain + self.lt_loss_carryforward
        if net_lt < 0:
            self.lt_loss_carryforward = -net_lt
            lt_tax = 0.0
        else:
            self.lt_loss_carryforward = 0.0
            lt_tax = net_lt * self.config.lt_tax_rate
        tax = st_tax + lt_tax
        self.total_tax_paid += tax
        return tax


def load_tickers(path=TICKER_FILE):
    with Path(path).open() as handle:
        return sorted({line.strip() for line in handle if line.strip()})


def cache_key(config, symbols):
    payload = json.dumps({
        "symbols": sorted(symbols),
        "warmup_start": config.warmup_start,
        "end_date": config.end_date,
        "auto_adjust": True,
        "fields": ["Open", "High", "Low", "Close", "Volume"],
    }, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def load_market_data(config, tickers):
    symbols = sorted(set(tickers).union(BENCHMARKS))
    key = cache_key(config, symbols)
    cache_path = BASE_DIR / f"ohlcv_cache_{key}.pkl"
    metadata_path = BASE_DIR / f"ohlcv_cache_{key}.json"
    if cache_path.exists() and metadata_path.exists():
        print(f"Loading cached OHLCV: {cache_path.name}")
        return pd.read_pickle(cache_path), metadata_path

    print(f"Downloading OHLCV for {len(symbols)} symbols...")
    raw = yf.download(
        symbols,
        start=config.warmup_start,
        end=config.end_date,
        auto_adjust=True,
        progress=False,
        threads=True,
    )
    if raw.empty:
        raise RuntimeError("No market data downloaded")
    required = {"Open", "High", "Low", "Close", "Volume"}
    if not isinstance(raw.columns, pd.MultiIndex) or not required.issubset(set(raw.columns.get_level_values(0))):
        raise RuntimeError("Unexpected yfinance OHLCV schema")
    raw.to_pickle(cache_path)
    metadata = {
        "cache_key": key,
        "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "symbols": symbols,
        "warmup_start": config.warmup_start,
        "end_date_exclusive": config.end_date,
        "auto_adjust": True,
        "universe": config.universe_label,
        "warning": "Current constituents are used for all dates; historical membership is unavailable.",
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    return raw, metadata_path


def field_frame(raw, field):
    frame = raw[field].copy()
    frame.columns = frame.columns.astype(str)
    return frame.sort_index()


def rank_candidates(candidates):
    """Deterministic and independent of source ticker order."""
    return sorted(
        candidates,
        key=lambda c: (-c["score"], -c["breakout_pct"], c["ticker"]),
    )


def candidate_score(close, previous_close, breakout_pct, volume, average_volume):
    relative_strength = close / previous_close - 1 if previous_close > 0 else 0.0
    if not np.isfinite(relative_strength):
        relative_strength = 0.0
    volume_ratio = volume / average_volume if np.isfinite(volume) and average_volume > 0 else 1.0
    return breakout_pct + 0.25 * relative_strength + 0.01 * min(volume_ratio, 10.0)


def build_rebalance_orders(portfolio, prices, date, config):
    if not config.rebalance or portfolio.position_count() == 0:
        return []
    valid = {t: prices[t] for t in portfolio.tickers() if t in prices and np.isfinite(prices[t])}
    if not valid:
        return []
    target = portfolio.nav(valid) / len(valid)
    if target <= 0:
        return []
    orders = []
    for ticker in sorted(valid):
        current = portfolio.market_value(ticker, valid[ticker])
        difference = target - current
        if abs(difference) < config.minimum_order_notional:
            continue
        if abs(difference) / target < config.rebalance_band:
            continue
        orders.append({
            "ticker": ticker,
            "side": "BUY" if difference > 0 else "SELL",
            "shares": abs(difference) / valid[ticker],
            "signal_date": pd.Timestamp(date),
        })
    return orders


def holding_rows(mode, date, portfolio, prices, snapshot_type="MONTH_END"):
    nav = portfolio.nav(prices)
    rows = []
    for ticker in sorted(portfolio.tickers()):
        lots = portfolio.lots[ticker]
        shares = sum(l.shares for l in lots)
        basis = sum(l.shares * l.cost_per_share for l in lots) / shares
        market_value = shares * prices[ticker]
        rows.append({
            "mode": mode,
            "as_of": pd.Timestamp(date).strftime("%Y-%m-%d"),
            "snapshot_type": snapshot_type,
            "ticker": ticker,
            "shares": shares,
            "lot_count": len(lots),
            "earliest_entry_date": min(l.entry_date for l in lots).strftime("%Y-%m-%d"),
            "weighted_cost": basis,
            "current_price": prices[ticker],
            "market_value": market_value,
            "weight": market_value / nav if nav else 0.0,
            "cash": portfolio.cash,
            "portfolio_value": nav,
        })
    return rows


def snapshot_row(mode, date, portfolio, prices, tax_paid, snapshot_type="MONTH_END"):
    securities = sum(
        portfolio.market_value(t, prices[t])
        for t in portfolio.tickers()
        if t in prices and np.isfinite(prices[t])
    )
    return {
        "mode": mode,
        "as_of": pd.Timestamp(date).strftime("%Y-%m-%d"),
        "snapshot_type": snapshot_type,
        "cash": portfolio.cash,
        "securities_value": securities,
        "portfolio_value": portfolio.cash + securities,
        "position_count": portfolio.position_count(),
        "tax_paid": tax_paid,
    }


def raise_cash_for_tax(portfolio, amount, open_prices, fallback_prices, date, trades, realized):
    while portfolio.cash + 1e-8 < amount and portfolio.position_count() > 0:
        candidates = []
        for ticker in portfolio.tickers():
            price = open_prices.get(ticker)
            if price is None or not np.isfinite(price):
                price = fallback_prices.get(ticker)
            if price is not None and np.isfinite(price):
                candidates.append((portfolio.market_value(ticker, price), ticker, price))
        if not candidates:
            break
        _, ticker, price = max(candidates)
        deficit = amount - portfolio.cash
        fill = price * (1 - portfolio.config.slippage_bps / 10000)
        requested = min(portfolio.shares(ticker), (deficit + portfolio.config.minimum_commission) / fill)
        rows = portfolio.sell(
            ticker, price, date, date, shares=requested,
            action="TAX_SELL", reason="TAX_PAYMENT",
        )
        if not rows:
            break
        trades.extend(rows)
        realized.extend(rows)
    if portfolio.cash + 1e-8 < amount:
        raise RuntimeError("Unable to raise enough cash for tax payment")


def execute_rebalance_orders(portfolio, orders, open_prices, date, trades, realized):
    for order in [o for o in orders if o["side"] == "SELL"]:
        price = open_prices.get(order["ticker"])
        if price is None or not np.isfinite(price):
            continue
        estimated = order["shares"] * price
        if estimated < portfolio.config.minimum_order_notional:
            continue
        rows = portfolio.sell(
            order["ticker"], price, date, order["signal_date"], shares=order["shares"],
            action="REBAL_SELL", reason="MONTHLY_BAND_REBALANCE",
        )
        trades.extend(rows)
        realized.extend(rows)
    for order in [o for o in orders if o["side"] == "BUY"]:
        price = open_prices.get(order["ticker"])
        if price is None or not np.isfinite(price):
            continue
        rows = portfolio.buy(
            order["ticker"], price, order["shares"] * price, date, order["signal_date"],
            action="REBAL_BUY", reason="MONTHLY_BAND_REBALANCE",
        )
        trades.extend(rows)


def calculate_metrics(nav_series, initial_capital, liquidation_value, trades, total_tax):
    nav = pd.Series(nav_series, dtype=float).sort_index()
    daily_returns = nav.pct_change().dropna()
    years = max((nav.index[-1] - nav.index[0]).days / 365.25, 1 / 365.25)
    peak = nav.cummax()
    max_drawdown = (nav / peak - 1).min()
    volatility = daily_returns.std(ddof=0) * np.sqrt(252) if len(daily_returns) else 0.0
    sharpe = daily_returns.mean() / daily_returns.std(ddof=0) * np.sqrt(252) \
        if len(daily_returns) and daily_returns.std(ddof=0) > 0 else 0.0
    total_notional = sum(row["notional"] for row in trades)
    fees = sum(row["fee"] for row in trades)
    return {
        "terminal_nav": nav.iloc[-1],
        "liquidation_value": liquidation_value,
        "liquidation_return_pct": (liquidation_value / initial_capital - 1) * 100,
        "cagr_pct": ((nav.iloc[-1] / initial_capital) ** (1 / years) - 1) * 100,
        "max_drawdown_pct": max_drawdown * 100,
        "annual_volatility_pct": volatility * 100,
        "sharpe_zero_rf": sharpe,
        "turnover_x": total_notional / nav.mean(),
        "trade_orders": len({row["order_id"] for row in trades}),
        "trade_rows": len(trades),
        "fees": fees,
        "taxes": total_tax,
    }


def run_corrected(raw, tickers, config):
    mode = "corrected"
    frames = {name: field_frame(raw, name) for name in ("Open", "High", "Low", "Close", "Volume")}
    available = sorted(set(tickers).intersection(frames["Close"].columns))
    dates = frames["Close"].index
    start = pd.Timestamp(config.start_date)
    end = pd.Timestamp(config.end_date)

    portfolio = Portfolio(config.initial_capital, config)
    taxes = TaxManager(config)
    boxes = {ticker: DarvasBox() for ticker in available}
    trades = []
    holdings = []
    snapshots = []
    nav_series = {}
    month_realized = []
    pending_entries = []
    pending_exits = []
    pending_rebalance = []
    previous_trade_month = None
    last_prices = {}
    missing_sessions = {ticker: 0 for ticker in available}
    last_tax_paid = 0.0

    for i, date in enumerate(dates):
        in_period = start <= date < end
        if date >= end:
            break
        open_row = frames["Open"].loc[date]
        high_row = frames["High"].loc[date]
        low_row = frames["Low"].loc[date]
        close_row = frames["Close"].loc[date]
        volume_row = frames["Volume"].loc[date]
        open_prices = {t: float(open_row[t]) for t in available if np.isfinite(open_row[t])}

        if in_period:
            month = (date.year, date.month)
            if previous_trade_month is not None and month != previous_trade_month:
                due = taxes.assess(month_realized)
                month_realized = []
                raise_cash_for_tax(portfolio, due, open_prices, last_prices, date, trades, month_realized)
                portfolio.cash -= due
                if portfolio.cash < -1e-8:
                    raise RuntimeError("Tax settlement created negative cash")
                portfolio.cash = max(0.0, portfolio.cash)
                taxes.pay(due)
                last_tax_paid = due
            else:
                last_tax_paid = 0.0
            previous_trade_month = month

            # Orders generated from the previous close execute at today's open.
            for order in pending_exits:
                ticker = order["ticker"]
                price = open_prices.get(ticker)
                if price is None or ticker not in portfolio.lots:
                    continue
                rows = portfolio.sell(
                    ticker, price, date, order["signal_date"],
                    action="SELL", reason="DARVAS_STOP",
                )
                trades.extend(rows)
                month_realized.extend(rows)
            pending_exits = []

            execute_rebalance_orders(
                portfolio, pending_rebalance, open_prices, date, trades, month_realized
            )
            pending_rebalance = []

            current_prices = dict(last_prices)
            current_prices.update(open_prices)
            for order in rank_candidates(pending_entries):
                ticker = order["ticker"]
                if ticker in portfolio.lots:
                    continue
                if portfolio.position_count() >= config.max_stocks:
                    boxes[ticker].reject_entry()
                    continue
                price = open_prices.get(ticker)
                if price is None:
                    boxes[ticker].reject_entry()
                    continue
                nav = portfolio.nav(current_prices)
                rows = portfolio.buy(
                    ticker, price, nav / config.max_stocks, date, order["signal_date"],
                    action="BUY", reason="DARVAS_BREAKOUT",
                )
                if rows:
                    trades.extend(rows)
                else:
                    boxes[ticker].reject_entry()
            pending_entries = []

        # Update last-known prices and conservatively close stale holdings.
        for ticker in available:
            close = close_row[ticker]
            if np.isfinite(close):
                last_prices[ticker] = float(close)
                missing_sessions[ticker] = 0
            elif in_period and ticker in portfolio.lots:
                missing_sessions[ticker] += 1
                if missing_sessions[ticker] >= config.stale_sessions and ticker in last_prices:
                    stale_price = last_prices[ticker] * (1 - config.stale_exit_haircut)
                    rows = portfolio.sell(
                        ticker, stale_price, date, date,
                        action="STALE_EXIT", reason="MISSING_DATA_HAIRCUT",
                    )
                    trades.extend(rows)
                    month_realized.extend(rows)
                    boxes[ticker].reset_after_exit(stale_price)

        candidates = []
        exits = []
        for ticker in available:
            high, low, close = high_row[ticker], low_row[ticker], close_row[ticker]
            holding = ticker in portfolio.lots
            signal = boxes[ticker].update(high, low, close, holding=holding)
            if signal is None:
                continue
            if not in_period:
                if signal["side"] == "ENTRY":
                    boxes[ticker].reject_entry()
                continue
            if signal["side"] == "EXIT":
                exits.append({"ticker": ticker, "signal_date": date})
                continue

            previous_close = close
            if i >= 63:
                prior = frames["Close"].iloc[i - 63][ticker]
                if np.isfinite(prior):
                    previous_close = prior
            volume_window = frames["Volume"].iloc[max(0, i - 19):i + 1][ticker].dropna()
            average_volume = volume_window.mean() if len(volume_window) else 0.0
            score = candidate_score(
                close, previous_close, signal["breakout_pct"], volume_row[ticker], average_volume
            )
            candidates.append({
                "ticker": ticker,
                "signal_date": date,
                "score": score,
                "breakout_pct": signal["breakout_pct"],
            })
        if in_period:
            pending_exits = sorted(exits, key=lambda x: x["ticker"])
            pending_entries = rank_candidates(candidates)

            period_dates = dates[(dates >= start) & (dates < end)]
            period_pos = period_dates.get_indexer([date])[0]
            is_last = period_pos == len(period_dates) - 1
            next_month = None if is_last else (period_dates[period_pos + 1].year, period_dates[period_pos + 1].month)
            is_month_end = is_last or next_month != (date.year, date.month)
            if is_month_end:
                valid_prices = {t: last_prices[t] for t in portfolio.tickers() if t in last_prices}
                holdings.extend(holding_rows(mode, date, portfolio, valid_prices))
                snapshots.append(snapshot_row(
                    mode, date, portfolio, valid_prices, last_tax_paid,
                    snapshot_type="TERMINAL_MARK" if is_last else "MONTH_END",
                ))
                pending_rebalance = build_rebalance_orders(portfolio, valid_prices, date, config)

            nav_series[date] = portfolio.nav(last_prices)

    if not nav_series:
        raise RuntimeError("No corrected backtest dates")

    final_date = max(nav_series)
    terminal_prices = {t: last_prices[t] for t in portfolio.tickers() if t in last_prices}
    liquidation_portfolio = copy.deepcopy(portfolio)
    liquidation_taxes = copy.deepcopy(taxes)
    liquidation_realized = list(month_realized)
    liquidation_trades = []
    for ticker in sorted(liquidation_portfolio.tickers()):
        rows = liquidation_portfolio.sell(
            ticker, terminal_prices[ticker], final_date, final_date,
            action="LIQUIDATE", reason="HYPOTHETICAL_TERMINAL_LIQUIDATION",
        )
        liquidation_trades.extend(rows)
        liquidation_realized.extend(rows)
    final_tax = liquidation_taxes.assess(liquidation_realized)
    liquidation_portfolio.cash -= final_tax
    liquidation_taxes.pay(final_tax)
    snapshots.append({
        "mode": mode,
        "as_of": final_date.strftime("%Y-%m-%d"),
        "snapshot_type": "HYPOTHETICAL_LIQUIDATION",
        "cash": liquidation_portfolio.cash,
        "securities_value": 0.0,
        "portfolio_value": liquidation_portfolio.cash,
        "position_count": 0,
        "tax_paid": final_tax,
    })

    all_trades = trades + liquidation_trades
    metrics = calculate_metrics(
        nav_series, config.initial_capital, liquidation_portfolio.cash,
        all_trades, liquidation_taxes.total_tax_paid,
    )
    metrics["mode"] = mode
    metrics["universe"] = config.universe_label
    return metrics, all_trades, holdings, snapshots, pd.Series(nav_series, name=mode)


def legacy_holding_rows(date, holdings, cash, prices):
    nav = cash + sum(h["shares"] * prices[t] for t, h in holdings.items())
    rows = []
    for ticker in sorted(holdings):
        h = holdings[ticker]
        value = h["shares"] * prices[ticker]
        rows.append({
            "mode": "legacy",
            "as_of": date.strftime("%Y-%m-%d"),
            "snapshot_type": "MONTH_END",
            "ticker": ticker,
            "shares": h["shares"],
            "lot_count": 1,
            "earliest_entry_date": h["entry_date"].strftime("%Y-%m-%d"),
            "weighted_cost": h["entry_price"],
            "current_price": prices[ticker],
            "market_value": value,
            "weight": value / nav if nav else 0.0,
            "cash": cash,
            "portfolio_value": nav,
        })
    return rows, nav


def run_legacy(raw, tickers, config):
    """Run the old algorithm over the same two-year period and price snapshot."""
    close = field_frame(raw, "Close").ffill()
    available = sorted(set(tickers).intersection(close.columns))
    close = close.loc[(close.index >= config.start_date) & (close.index < config.end_date), available]
    boxes = {t: LegacyDarvasBox() for t in available}
    holdings = {}
    cash = config.initial_capital
    tax_manager = LegacyTaxManager(config)
    month_realized = []
    previous_month = None
    trade_rows = []
    holding_log = []
    snapshots = []
    nav_series = {}
    order_id = 1

    for i, (date, row) in enumerate(close.iterrows()):
        month = (date.year, date.month)
        tax = 0.0
        if previous_month is not None and month != previous_month:
            tax = tax_manager.assess(month_realized)
            cash -= tax  # Original implementation allowed negative cash.
            month_realized = []
        previous_month = month

        for ticker in available:
            price = row[ticker]
            if not np.isfinite(price):
                continue
            signal = boxes[ticker].update(price)
            if signal == "BREAKDOWN" and ticker in holdings:
                h = holdings.pop(ticker)
                proceeds = h["shares"] * price
                cash += proceeds
                days = (date - h["entry_date"]).days
                pnl = proceeds - h["shares"] * h["entry_price"]
                tax_type = "LT" if days >= config.lt_days else "ST"
                record = {
                    "order_id": order_id, "date": date.strftime("%Y-%m-%d"),
                    "signal_date": date.strftime("%Y-%m-%d"), "ticker": ticker,
                    "action": "SELL", "reason": "LEGACY_SAME_CLOSE_BREAKDOWN",
                    "shares": h["shares"], "raw_price": price, "fill_price": price,
                    "notional": proceeds, "fee": 0.0,
                    "lot_entry_date": h["entry_date"].strftime("%Y-%m-%d"),
                    "lot_entry_price": h["entry_price"], "pnl": pnl,
                    "days_held": days, "tax_type": tax_type,
                }
                order_id += 1
                trade_rows.append(record)
                month_realized.append(record)
            if signal == "BREAKOUT" and ticker not in holdings and len(holdings) < config.max_stocks:
                allocation = cash / (config.max_stocks - len(holdings))
                if allocation >= price:
                    shares = int(allocation // price)
                    cost = shares * price
                    cash -= cost
                    holdings[ticker] = {"shares": shares, "entry_price": price, "entry_date": date}
                    trade_rows.append({
                        "order_id": order_id, "date": date.strftime("%Y-%m-%d"),
                        "signal_date": date.strftime("%Y-%m-%d"), "ticker": ticker,
                        "action": "BUY", "reason": "LEGACY_SAME_CLOSE_BREAKOUT",
                        "shares": shares, "raw_price": price, "fill_price": price,
                        "notional": cost, "fee": 0.0,
                        "lot_entry_date": date.strftime("%Y-%m-%d"),
                        "lot_entry_price": price, "pnl": 0.0,
                        "days_held": 0, "tax_type": "",
                    })
                    order_id += 1

        prices = {t: row[t] for t in holdings if np.isfinite(row[t])}
        nav = cash + sum(holdings[t]["shares"] * prices[t] for t in holdings)
        nav_series[date] = nav
        is_last = i == len(close) - 1
        if is_last or close.index[i + 1].month != date.month:
            rows, _ = legacy_holding_rows(date, holdings, cash, prices)
            holding_log.extend(rows)
            snapshots.append({
                "mode": "legacy", "as_of": date.strftime("%Y-%m-%d"),
                "snapshot_type": "TERMINAL_MARK" if is_last else "MONTH_END",
                "cash": cash, "securities_value": nav - cash, "portfolio_value": nav,
                "position_count": len(holdings), "tax_paid": tax,
            })

    final_date = close.index[-1]
    final_prices = close.iloc[-1]
    for ticker in sorted(list(holdings)):
        h = holdings.pop(ticker)
        price = final_prices[ticker]
        proceeds = h["shares"] * price
        cash += proceeds
        days = (final_date - h["entry_date"]).days
        pnl = proceeds - h["shares"] * h["entry_price"]
        record = {
            "order_id": order_id, "date": final_date.strftime("%Y-%m-%d"),
            "signal_date": final_date.strftime("%Y-%m-%d"), "ticker": ticker,
            "action": "LIQUIDATE", "reason": "LEGACY_TERMINAL_LIQUIDATION",
            "shares": h["shares"], "raw_price": price, "fill_price": price,
            "notional": proceeds, "fee": 0.0,
            "lot_entry_date": h["entry_date"].strftime("%Y-%m-%d"),
            "lot_entry_price": h["entry_price"], "pnl": pnl,
            "days_held": days, "tax_type": "LT" if days >= config.lt_days else "ST",
        }
        order_id += 1
        trade_rows.append(record)
        month_realized.append(record)
    final_tax = tax_manager.assess(month_realized)
    cash -= final_tax
    snapshots.append({
        "mode": "legacy", "as_of": final_date.strftime("%Y-%m-%d"),
        "snapshot_type": "HYPOTHETICAL_LIQUIDATION", "cash": cash,
        "securities_value": 0.0, "portfolio_value": cash,
        "position_count": 0, "tax_paid": final_tax,
    })
    metrics = calculate_metrics(
        nav_series, config.initial_capital, cash, trade_rows, tax_manager.total_tax_paid
    )
    metrics["mode"] = "legacy"
    metrics["universe"] = config.universe_label
    return metrics, trade_rows, holding_log, snapshots, pd.Series(nav_series, name="legacy")


def benchmark_metrics(raw, config):
    close = field_frame(raw, "Close")
    rows = []
    for ticker in BENCHMARKS:
        series = close[ticker].dropna()
        series = series[(series.index >= config.start_date) & (series.index < config.end_date)]
        growth = config.initial_capital * series / series.iloc[0]
        metric = calculate_metrics(growth.to_dict(), config.initial_capital, growth.iloc[-1], [], 0.0)
        metric.update({"mode": ticker, "universe": "BENCHMARK"})
        rows.append(metric)
    return rows


def write_outputs(mode, trades, holdings, snapshots, nav):
    pd.DataFrame(trades).to_csv(BASE_DIR / f"{mode}_trades_2y.csv", index=False)
    pd.DataFrame(holdings).to_csv(BASE_DIR / f"{mode}_holdings_2y.csv", index=False)
    pd.DataFrame(snapshots).to_csv(BASE_DIR / f"{mode}_snapshots_2y.csv", index=False)
    nav.rename("portfolio_value").rename_axis("date").to_csv(BASE_DIR / f"{mode}_daily_nav_2y.csv")


def write_difference_outputs(legacy, corrected, initial_capital):
    legacy_snapshots = pd.DataFrame(legacy[3])
    corrected_snapshots = pd.DataFrame(corrected[3])
    keep = ["MONTH_END", "TERMINAL_MARK"]
    legacy_monthly = legacy_snapshots[legacy_snapshots["snapshot_type"].isin(keep)][
        ["as_of", "portfolio_value", "cash", "position_count"]
    ].rename(columns={
        "portfolio_value": "legacy_value", "cash": "legacy_cash",
        "position_count": "legacy_positions",
    })
    corrected_monthly = corrected_snapshots[corrected_snapshots["snapshot_type"].isin(keep)][
        ["as_of", "portfolio_value", "cash", "position_count"]
    ].rename(columns={
        "portfolio_value": "corrected_value", "cash": "corrected_cash",
        "position_count": "corrected_positions",
    })
    monthly = legacy_monthly.merge(corrected_monthly, on="as_of", how="outer").sort_values("as_of")
    monthly["value_difference"] = monthly["corrected_value"] - monthly["legacy_value"]
    monthly["legacy_return_pct"] = (monthly["legacy_value"] / initial_capital - 1) * 100
    monthly["corrected_return_pct"] = (monthly["corrected_value"] / initial_capital - 1) * 100
    monthly.to_csv(BASE_DIR / "monthly_difference_2y.csv", index=False)

    legacy_holdings = pd.DataFrame(legacy[2])[
        ["as_of", "ticker", "shares", "market_value", "weight"]
    ].rename(columns={
        "shares": "legacy_shares", "market_value": "legacy_market_value",
        "weight": "legacy_weight",
    })
    corrected_holdings = pd.DataFrame(corrected[2])[
        ["as_of", "ticker", "shares", "market_value", "weight"]
    ].rename(columns={
        "shares": "corrected_shares", "market_value": "corrected_market_value",
        "weight": "corrected_weight",
    })
    differences = legacy_holdings.merge(
        corrected_holdings, on=["as_of", "ticker"], how="outer"
    ).fillna(0).sort_values(["as_of", "ticker"])
    differences["market_value_difference"] = (
        differences["corrected_market_value"] - differences["legacy_market_value"]
    )
    differences["weight_difference"] = differences["corrected_weight"] - differences["legacy_weight"]
    differences.to_csv(BASE_DIR / "holdings_difference_2y.csv", index=False)

    trade_frames = []
    for mode, result in (("legacy", legacy), ("corrected", corrected)):
        frame = pd.DataFrame(result[1])
        summary = frame.groupby("action", as_index=False).agg(
            trade_rows=("ticker", "size"),
            order_count=("order_id", "nunique"),
            notional=("notional", "sum"),
            fees=("fee", "sum"),
            realized_pnl=("pnl", "sum"),
        )
        summary.insert(0, "mode", mode)
        trade_frames.append(summary)
    pd.concat(trade_frames, ignore_index=True).to_csv(BASE_DIR / "trade_summary_2y.csv", index=False)


def main():
    config = BacktestConfig()
    tickers = load_tickers()
    raw, data_metadata = load_market_data(config, tickers)

    legacy = run_legacy(raw, tickers, config)
    corrected = run_corrected(raw, tickers, config)
    write_outputs("legacy", legacy[1], legacy[2], legacy[3], legacy[4])
    write_outputs("corrected", corrected[1], corrected[2], corrected[3], corrected[4])
    write_difference_outputs(legacy, corrected, config.initial_capital)

    comparison = pd.DataFrame([legacy[0], corrected[0], *benchmark_metrics(raw, config)])
    columns = [
        "mode", "universe", "terminal_nav", "liquidation_value",
        "liquidation_return_pct", "cagr_pct", "max_drawdown_pct",
        "annual_volatility_pct", "sharpe_zero_rf", "turnover_x",
        "trade_orders", "trade_rows", "fees", "taxes",
    ]
    comparison = comparison[columns]
    comparison.to_csv(BASE_DIR / "comparison_2y.csv", index=False)

    metadata = {
        "config": asdict(config),
        "data_metadata": str(data_metadata),
        "universe_size": len(tickers),
        "limitations": [
            "Static current constituents create survivorship bias.",
            "Adjusted OHLC approximates total-return prices; dividend withholding is not modeled separately.",
            "USD capital is assumed already funded; FX conversion and remittance costs are excluded.",
            "Corrected terminal liquidation is hypothetical and reported separately from marked NAV.",
        ],
    }
    (BASE_DIR / "backtest_metadata_2y.json").write_text(json.dumps(metadata, indent=2) + "\n")

    print("\nTwo-year comparison")
    print(comparison.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
    print("\nWARNING: static current constituents are used; results retain survivorship bias.")


if __name__ == "__main__":
    main()
