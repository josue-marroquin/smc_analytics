# AGENTS.md

## Project Overview

`smc_analytics` is a small Python toolkit for Smart Money Concepts analysis on cryptocurrency OHLCV data.

It currently supports two operator paths:

- `smc_liquidity_monitor.py`: pulls recent Binance Futures klines over HTTP
- `smc_liquidity_monitor_db.py`: reads locally stored 5-minute klines from MySQL and resamples them upward when needed

Both paths rely on `smc_liquidity.py` for the actual SMC analysis.

## First Read Order

Read files in this order to rebuild context quickly:

1. `AGENTS.md`
2. `SESSIONS.log`
3. `PLAN.md`
4. `README.md`
5. `smc_liquidity.py`
6. `smc_liquidity_monitor.py`
7. `smc_liquidity_monitor_db.py`

## Main Files

- `smc_liquidity.py`
  Core analysis logic for swing detection, liquidity levels, Fair Value Gaps, market structure events, dealing range context, and immediate liquidity target probability
- `smc_liquidity_monitor.py`
  Binance Futures CLI workflow that fetches live klines, prints summaries, and saves annotated charts
- `smc_liquidity_monitor_db.py`
  MySQL-backed CLI workflow that reads 5-minute candles from `klines_5m`, optionally resamples them, and produces the same analysis outputs
- `README.md`
  User-facing setup and usage notes
- `smc_liquidity_chart_*.png`
  Example generated chart outputs

## Current Runtime Defaults

Live Binance monitor defaults:

- `symbol=ONDOUSDT`
- `interval=4h`
- recent candles fetched from Binance Futures HTTP API

MySQL monitor defaults:

- `symbol=BTCUSDT`
- `interval=5m`
- source table `klines_5m`
- `STRUCTURE_REQUIRE_VOLUME_CONFIRMATION = True`

Shared behavior:

- analysis is table-driven using pandas DataFrames
- timestamps are normalized to a fixed `UTC-5` display timezone
- output includes terminal summaries plus a PNG chart

## Analysis Outputs

The core module builds and returns DataFrames for:

- liquidity levels
- Fair Value Gaps
- market structure events
- dealing range and premium/discount context
- immediate buy-side vs sell-side liquidity probability

Selection helpers then reduce those tables into a shorter operational summary for the CLI reports and chart overlays.

## Important Constraints

- Keep `smc_liquidity.py` as the shared source of truth for SMC logic used by both monitor scripts
- Preserve DataFrame column contracts unless all dependent selectors, printers, and chart code are updated together
- Be careful with timezone handling because both monitor scripts present converted display times
- Do not assume the DB workflow can use the same defaults as the live Binance workflow
- `config.py` is intentionally local and may not exist in the repo; avoid hardcoding credentials into tracked files

## Practical Working Pattern

When changing analysis logic:

1. Check whether the change belongs in `smc_liquidity.py` rather than only in a monitor script
2. Verify the same output still works for both the Binance and DB workflows
3. Keep summary table columns aligned with the printer and chart layers
4. Run `python3 -m py_compile` on modified Python files

When changing DB behavior:

1. Confirm whether the source is always `5m`
2. Keep interval resampling compatible with downstream analysis
3. Watch for schema assumptions around `open_time`, `close_time`, `trades`, and `time`

## Session Recovery Rule

If context is incomplete or chat history is missing:

- trust `SESSIONS.log` for the most recent project decisions
- trust `PLAN.md` for the current architecture and risks
- treat the code as the source of truth if docs and implementation drift apart

## Documentation Maintenance

When a meaningful project decision is made:

- update `SESSIONS.log`
- update `PLAN.md` if architecture, defaults, or constraints changed
- update `README.md` if user-visible behavior or usage changed
