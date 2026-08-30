import unittest

import pandas as pd

from darvas_backtest import (
    BacktestConfig,
    DarvasBox,
    Lot,
    Portfolio,
    TaxManager,
    build_rebalance_orders,
    execute_rebalance_orders,
    holding_rows,
    raise_cash_for_tax,
    rank_candidates,
)


def test_config(**overrides):
    defaults = {
        "initial_capital": 1000.0,
        "commission_bps": 0.0,
        "minimum_commission": 0.0,
        "slippage_bps": 0.0,
        "minimum_order_notional": 0.0,
        "rebalance_band": 0.0,
    }
    defaults.update(overrides)
    return BacktestConfig(**defaults)


class TaxTests(unittest.TestCase):
    def test_loss_carryforward_reduces_future_gain(self):
        manager = TaxManager(test_config())
        self.assertEqual(manager.assess([{"tax_type": "ST", "pnl": -100.0}]), 0.0)
        self.assertEqual(manager.st_loss_carryforward, 100.0)
        self.assertEqual(manager.assess([{"tax_type": "ST", "pnl": 60.0}]), 0.0)
        self.assertEqual(manager.st_loss_carryforward, 40.0)
        self.assertAlmostEqual(
            manager.assess([{"tax_type": "ST", "pnl": 100.0}]),
            60.0 * 0.34,
        )


class PortfolioTests(unittest.TestCase):
    def test_fractional_buy_does_not_require_full_share_price(self):
        portfolio = Portfolio(50.0, test_config(initial_capital=50.0))
        rows = portfolio.buy("A", 100.0, 50.0, pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-01"))
        self.assertTrue(rows)
        self.assertAlmostEqual(portfolio.shares("A"), 0.5)
        self.assertGreaterEqual(portfolio.cash, 0.0)

    def test_fifo_sale_splits_long_and_short_term_lots(self):
        portfolio = Portfolio(1000.0, test_config())
        portfolio.lots["A"] = [
            Lot(1.0, 100.0, pd.Timestamp("2023-01-01")),
            Lot(1.0, 110.0, pd.Timestamp("2025-12-01")),
        ]
        rows = portfolio.sell(
            "A", 120.0, pd.Timestamp("2026-01-10"), pd.Timestamp("2026-01-09")
        )
        self.assertEqual([row["tax_type"] for row in rows], ["LT", "ST"])
        self.assertNotIn("A", portfolio.lots)

    def test_tax_payment_sale_prevents_negative_cash(self):
        portfolio = Portfolio(0.0, test_config())
        portfolio.lots["A"] = [Lot(10.0, 50.0, pd.Timestamp("2024-01-01"))]
        trades, realized = [], []
        raise_cash_for_tax(
            portfolio, 100.0, {"A": 100.0}, {"A": 100.0},
            pd.Timestamp("2025-01-02"), trades, realized,
        )
        portfolio.cash -= 100.0
        self.assertGreaterEqual(portfolio.cash, -1e-8)
        self.assertTrue(trades)


class DarvasTests(unittest.TestCase):
    def test_stop_survives_new_box_search(self):
        box = DarvasBox()
        box.update(10.0, 9.0, 9.5)
        box.update(9.9, 8.9, 9.4)
        box.update(9.8, 8.8, 9.3)
        box.update(9.7, 8.0, 9.2)  # top confirmed; bottom starts at 8
        box.update(9.6, 8.1, 9.1)
        box.update(9.5, 8.2, 9.0)
        box.update(9.4, 8.3, 9.0)  # bottom confirmed
        signal = box.update(10.2, 9.0, 10.1, holding=False)
        self.assertEqual(signal["side"], "ENTRY")
        self.assertEqual(box.active_stop, 8.0)
        exit_signal = box.update(10.1, 7.5, 7.9, holding=True)
        self.assertEqual(exit_signal["side"], "EXIT")

    def test_equal_high_counts_toward_confirmation(self):
        box = DarvasBox()
        box.update(10.0, 9.0, 9.5)
        box.update(10.0, 9.0, 9.5)
        box.update(10.0, 9.0, 9.5)
        box.update(10.0, 9.0, 9.5)
        self.assertEqual(box.state, "SEARCH_BOTTOM")


class RebalanceAndReportingTests(unittest.TestCase):
    def test_ranking_is_independent_of_input_order(self):
        candidates = [
            {"ticker": "B", "score": 0.2, "breakout_pct": 0.1},
            {"ticker": "A", "score": 0.3, "breakout_pct": 0.1},
            {"ticker": "C", "score": 0.2, "breakout_pct": 0.2},
        ]
        forward = [x["ticker"] for x in rank_candidates(candidates)]
        reverse = [x["ticker"] for x in rank_candidates(list(reversed(candidates)))]
        self.assertEqual(forward, reverse)
        self.assertEqual(forward, ["A", "C", "B"])

    def test_rebalance_conserves_nav_without_costs(self):
        config = test_config(rebalance=True)
        portfolio = Portfolio(1000.0, config)
        date = pd.Timestamp("2024-01-02")
        portfolio.buy("A", 100.0, 300.0, date, date)
        portfolio.buy("B", 100.0, 700.0, date, date)
        before = portfolio.nav({"A": 100.0, "B": 100.0})
        orders = build_rebalance_orders(portfolio, {"A": 100.0, "B": 100.0}, date, config)
        trades, realized = [], []
        execute_rebalance_orders(
            portfolio, orders, {"A": 100.0, "B": 100.0},
            pd.Timestamp("2024-01-03"), trades, realized,
        )
        after = portfolio.nav({"A": 100.0, "B": 100.0})
        self.assertAlmostEqual(before, after)
        self.assertAlmostEqual(portfolio.market_value("A", 100.0), 500.0)
        self.assertAlmostEqual(portfolio.market_value("B", 100.0), 500.0)

    def test_holding_rows_repeat_full_nav(self):
        portfolio = Portfolio(1000.0, test_config())
        date = pd.Timestamp("2024-01-02")
        portfolio.buy("A", 100.0, 300.0, date, date)
        portfolio.buy("B", 100.0, 400.0, date, date)
        rows = holding_rows("test", date, portfolio, {"A": 100.0, "B": 100.0})
        self.assertEqual(len({row["portfolio_value"] for row in rows}), 1)
        self.assertAlmostEqual(rows[0]["portfolio_value"], 1000.0)


if __name__ == "__main__":
    unittest.main()
