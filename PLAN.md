# PLAN.md

## Purpose

`smc_analytics` analyzes crypto market structure using Smart Money Concepts and turns raw OHLCV candles into operator-friendly tables and annotated charts.

The project currently supports:

- live Binance Futures data
- locally stored MySQL 5-minute data with upward resampling

## Current Architecture

Main files:

- `smc_liquidity.py`
  Shared SMC engine for:
  - swing highs and swing lows
  - buy-side and sell-side liquidity
  - liquidity sweep detection
  - bullish and bearish Fair Value Gaps
  - FVG fill detection
  - BOS, CHoCH, and MSS structure events
  - volume confirmation metrics for structure breaks
  - dealing range and premium/discount state
  - immediate liquidity target probability scoring
- `smc_liquidity_monitor.py`
  Live data entry point using Binance Futures klines
- `smc_liquidity_monitor_db.py`
  Database-backed entry point using `klines_5m` as the source and pandas resampling for higher intervals
- `README.md`
  Usage and operator notes

## Current Behavior Goals

1. Keep one shared SMC analysis path for both monitor scripts.
2. Preserve clean tabular outputs for liquidity, FVGs, structure, dealing range, and target probability.
3. Keep terminal summaries focused on the most relevant recent unswept or unfilled levels.
4. Save annotated charts that match the summary tables.
5. Support higher-interval analysis from MySQL by resampling 5-minute source candles safely.

## Data Contract

The core module currently exposes stable output schemas for:

- `LIQUIDITY_COLUMNS`
- `FVG_COLUMNS`
- `MARKET_STRUCTURE_COLUMNS`
- `DEALING_RANGE_COLUMNS`
- `LIQUIDITY_PROBABILITY_COLUMNS`

Important note:

- monitor scripts depend on these column names for filtering, sorting, display summaries, and chart annotations

## Current Decisions

- SMC detection lives in `smc_liquidity.py` instead of being duplicated across monitors
- the live Binance monitor and the DB monitor intentionally use different runtime defaults
- timestamps are shown in fixed `UTC-5` rather than in exchange-native UTC
- the DB path assumes the source table stores `5m` candles and builds larger intervals through resampling

## Known Risks

1. `smc_liquidity_monitor_db.py` imports `config.py`, which may be missing on clean checkouts.
2. The README says the chart image example is BTC-focused, while the current live defaults are `ONDOUSDT` and `4h`.
3. Resampling correctness depends on source candle completeness and timestamp consistency in `klines_5m`.
4. The probability model is heuristic and can be misread as predictive unless documentation stays explicit.
5. There are no automated tests yet for the output schemas or signal-detection edge cases.

## Recommended Next Improvements

1. Add a small fixture-based test set for swing, liquidity, FVG, and structure detection.
2. Move shared CLI constants into a central config area if both monitor scripts continue evolving in parallel.
3. Add clearer error handling around Binance HTTP failures and missing MySQL configuration.
4. Consider making the display timezone configurable instead of fixed `UTC-5`.
5. Reconcile README examples and defaults so documentation matches current operator behavior.

## Resume Checklist

When returning to this project in a future session:

1. Read `AGENTS.md`
2. Read `SESSIONS.log`
3. Read this file
4. If needed, inspect:
   - `smc_liquidity.py`
   - `smc_liquidity_monitor.py`
   - `smc_liquidity_monitor_db.py`
