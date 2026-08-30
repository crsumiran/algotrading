# Darvas Box Backtest (US markets, Indian tax model)

Darvas-box breakout strategy backtested on the S&P 500 + Nasdaq 100 universe
(current constituents) with an Indian capital-gains tax model:

- STCG 34% for holdings < 730 days, LTCG 12.5% for holdings >= 730 days.
- Monthly tax settlement with ST and LT loss carry-forward (ST offsets ST, LT offsets LT).
- FIFO tax lots, so a single sale can realize both ST and LT pieces.
- Monthly tax payments funded by selling positions when cash is short (no negative cash).
- Signals from daily OHLC bars; orders execute at the next trading day's open
  with slippage and commission. Exits run before entries; simultaneous breakout
  entries are ranked deterministically (breakout %, 63-day relative strength, volume).
- Persistent, ratcheting Darvas stop that survives new box formation.
- Optional monthly band rebalancing (10% relative band, $10 minimum notional).
- Benchmarks: SPY, QQQ, RSP.

## Files

| File | Purpose |
|---|---|
| `darvas_backtest.py` | Engine: corrected and legacy runners, taxes, lots, reporting |
| `get_tickers.py` | Scrapes S&P 500 (Wikipedia) and Nasdaq-100 (official API) symbols |
| `test_darvas_backtest.py` | Regression tests (tax, lots, stops, ranking, rebalance) |
| `tickers.txt` | 518-symbol union of current constituents |
| `universe_current.csv` | Per-ticker membership flags with sources |
| `comparison_2y.csv` | Legacy vs corrected vs benchmark metrics (2 years) |
| `monthly_difference_2y.csv` | Month-end value difference, old vs new engine |
| `holdings_difference_2y.csv` | Per-ticker holdings difference, old vs new engine |
| `trade_summary_2y.csv` | Trade counts/notional/PnL by action and mode |
| `legacy_*_2y.csv`, `corrected_*_2y.csv` | Trades, holdings, snapshots, daily NAV per mode |
| `backtest_metadata_2y.json` | Config, universe size, known limitations |
| `ohlcv_cache_*.json` | Metadata for the OHLCV download (price pickle is not committed) |

## Run

```bash
pip install -r requirements.txt
python get_tickers.py        # refresh universe (tickers.txt + universe_current.csv)
python darvas_backtest.py    # downloads/caches OHLCV, runs both engines, writes *_2y.csv
python -m unittest test_darvas_backtest.py
```

Outputs (`*_2y.csv`, `backtest_metadata_2y.json`) are written next to the scripts.
The OHLCV pickle cache (`ohlcv_cache_<hash>.pkl`) is regenerated locally and ignored.

## Two-year results (2024-08-29 to 2026-08-28, $5,000 start)

| Mode | Liquidation value | Return | CAGR | Max DD | Sharpe | Taxes |
|---|---:|---:|---:|---:|---:|---:|
| legacy  | $5,773.58  | 15.47%  | 8.60%  | -22.52% | 0.54 | $1,302.42 |
| corrected | $12,129.08 | 142.58% | 55.94% | -39.23% | 1.32 | $3,743.92 |
| SPY     | $7,068.64  | 41.37%  | 18.97% | -18.76% |  |  |
| QQQ     | $7,740.97  | 54.82%  | 24.52% | -22.77% |  |  |
| RSP     | $6,555.79  | 31.12%  | 14.56%  | -17.81% |  |  |

Corrected engine: next-open execution, FIFO lots, tax-aware cash control, ranked
entries, warm-up, fees/slippage, and monthly band rebalancing. Legacy reproduces
the original close-only engine (including its known tax sign bug) for comparison.

## Limitations

- **Survivorship bias**: current constituents are applied to all historical dates;
  point-in-time index membership was not available from the scraped sources.
- Adjusted OHLC approximates total-return prices; dividend withholding tax is
  not modeled separately.
- USD capital is assumed already funded; FX conversion, TCS, and remittance
  costs are excluded.
- Terminal liquidation is hypothetical and reported separately from marked NAV.
