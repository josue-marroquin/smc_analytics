# SCRIPT.md

## Video Script: `smc_analytics` Project Walkthrough

This script is written so it can be read almost directly in a recording. You can shorten sections if you want a faster demo, but this version includes the technical details, formulas, functions, and architecture currently implemented in the project.

---

## 1. Opening

Hello, in this video I am going to walk through my project called `smc_analytics`.

This is a Python toolkit for analyzing cryptocurrency price action using Smart Money Concepts, or SMC. The project works with OHLCV candle data and produces several layers of analysis:

- liquidity levels
- Fair Value Gaps, or FVGs
- market structure events like BOS, CHoCH, and MSS
- dealing range context, meaning premium, discount, and equilibrium
- and finally a relative probability estimate of which nearby liquidity target may be taken next

The project is designed to work in two ways.

The first workflow uses live Binance Futures data through the Binance HTTP API.

The second workflow uses locally stored 5-minute candles from a MySQL table and can resample those candles into higher timeframes like 15 minutes, 1 hour, or 4 hours.

So the main goal of the project is not just to detect isolated signals, but to combine multiple SMC concepts into one practical analysis pipeline that gives both tabular outputs and an annotated chart.

---

## 2. High-Level Architecture

Let me start with the architecture because that makes the rest of the code easier to understand.

The project is centered around three main Python files.

The first file is `smc_liquidity.py`.

This is the core engine of the project. It contains the analysis logic for:

- swing point detection
- liquidity identification
- Fair Value Gap detection
- market structure analysis
- dealing range analysis
- and the immediate liquidity probability model

The second file is `smc_liquidity_monitor.py`.

This is the live-data command-line entry point. It fetches Binance Futures klines using `requests`, converts the raw API response into a pandas DataFrame, runs all the analysis functions from `smc_liquidity.py`, prints the summaries to the terminal, and saves a chart as a PNG file.

The third file is `smc_liquidity_monitor_db.py`.

This is the database-backed entry point. Instead of calling Binance directly, it loads candles from a local MySQL table called `klines_5m`. If the user requests a higher timeframe, for example `15m` or `1h`, the script resamples the 5-minute source candles with pandas before sending the data into the same shared SMC engine.

So architecturally, the important idea is this:

Both monitor scripts are only orchestration layers.

The analysis itself is centralized in `smc_liquidity.py`.

That means there is one shared source of truth for the SMC logic, and both data sources, live API and MySQL, feed into the same calculation pipeline.

---

## 3. Data Model and Core Outputs

Before going function by function, I want to explain the output model.

Inside `smc_liquidity.py`, the project defines five output schemas:

- `LIQUIDITY_COLUMNS`
- `FVG_COLUMNS`
- `MARKET_STRUCTURE_COLUMNS`
- `DEALING_RANGE_COLUMNS`
- `LIQUIDITY_PROBABILITY_COLUMNS`

Each analysis stage returns a pandas DataFrame with a stable column contract.

This is important because the monitor scripts depend on those column names for:

- recent-row filtering
- summary selection
- terminal printing
- and chart annotation

There are also helper functions like `_empty_liquidity_table()`, `_empty_fvg_table()`, and the other `_empty_*` helpers.

Those functions return empty DataFrames with the expected columns already defined.

That makes the pipeline more robust because even when no signals are found, the rest of the code still receives a valid structure instead of crashing on missing columns.

---

## 4. Swing Detection

Now I will go into the analysis pipeline, starting with swing detection.

The first important functions are:

- `_is_swing_high()`
- `_is_swing_low()`
- `find_swing_points()`

The purpose of this stage is to locate structurally meaningful highs and lows in the candle series.

The function `find_swing_points(df, swing_window=2)` checks each candle and tags it with two boolean columns:

- `swing_high`
- `swing_low`

The rule is symmetrical.

A candle is a swing high if its high is greater than the highs of the candles to its left, and greater than or equal to the highs of the candles to its right, within the selected window.

In code terms, `_is_swing_high()` does this comparison on the `high` array using NumPy.

Likewise, a candle is a swing low if its low is less than the lows to its left, and less than or equal to the lows to its right.

This matters because swing points are the foundation for multiple later calculations:

- liquidity levels come from swing highs and swing lows
- dealing range needs the latest valid swing high and swing low
- and market structure events need reference levels to break

# So swing detection is the structural backbone of the whole project.

---

## 5. Liquidity Detection

The next major function is `build_smc_liquidity_table()`.

This function creates the liquidity map.

It expects candle data with at least:

- `time`
- `high`
- `low`
- `close`

The process is:

1. It calls `find_swing_points()`.
2. Every swing high becomes a buy-side liquidity candidate.
3. Every swing low becomes a sell-side liquidity candidate.
4. Each level is classified as either major or minor.
5. The function checks whether the level has already been swept.
6. It also calculates how far that level is from the latest close.

Now I will explain the important calculations.

### 5.1 Buy-side and sell-side logic

In this project:

- a swing high represents `buy` liquidity, meaning buy-side liquidity resting above price
- a swing low represents `sell` liquidity, meaning sell-side liquidity resting below price

### 5.2 Major versus minor liquidity

The function uses `major_window`, which defaults to `5`.

For each new level, it looks back at the recent levels of the same side.

If the current buy-side level is greater than or equal to the maximum of recent buy-side levels, it is labeled `major`.

If the current sell-side level is less than or equal to the minimum of recent sell-side levels, it is also labeled `major`.

Otherwise, the level is labeled `minor`.

So major liquidity is defined here as a more extreme structural level relative to recent history.

### 5.3 Sweep detection

The helper `_detect_sweep()` checks future candles after the level is created.

For buy-side liquidity, a sweep happens if any future candle has a `high` greater than the liquidity level.

For sell-side liquidity, a sweep happens if any future candle has a `low` lower than the liquidity level.

The function returns both:

- a boolean `swept`
- and the first `swept_time`

### 5.4 Equal level touches

The helper `_touch_count()` estimates liquidity density.

It compares the current level to recent same-side levels using a tolerance percentage, which defaults to `0.001`, or 0.1 percent.

The tolerance is calculated as:

`tolerance = current_level * tolerance_pct`

If previous levels are close enough to the current level, they are counted as similar touches.

The final value is:

`1 + number_of_similar_previous_levels`

This is used later in the probability model because repeated touches can imply more clustered liquidity.

### 5.5 Distance from current close

Each liquidity row stores:

`distance_from_close_pct = ((level - latest_close) / latest_close) * 100`

This tells us whether the level is above or below the current price, and by what percentage.

The result of `build_smc_liquidity_table()` is a structured table containing:

- the candle index
- time
- price level
- side
- rank
- label
- reference high and low
- touch count
- sweep status
- sweep time
- and distance from close

---

## 6. Fair Value Gap Detection

The next function is `build_fvg_table()`.

This function detects bullish and bearish Fair Value Gaps using a simple three-candle pattern.

It requires at least three rows of data and uses the first and third candle in that pattern.

### 6.1 Bullish FVG

A bullish FVG exists when:

`third.low - first.high > 0`

In other words, the low of the third candle is above the high of the first candle, leaving a gap.

The bounds are:

- `fvg_low = first.high`
- `fvg_high = third.low`

The midpoint is:

`(fvg_low + fvg_high) / 2`

The absolute gap size is:

`third.low - first.high`

The percentage gap size is:

`gap_size_pct = (gap_size / fvg_low) * 100`

### 6.2 Bearish FVG

A bearish FVG exists when:

`first.low - third.high > 0`

The bounds are:

- `fvg_low = third.high`
- `fvg_high = first.low`

The midpoint is calculated the same way.

The percentage size is:

`gap_size_pct = (gap_size / fvg_high) * 100`

### 6.3 Filled versus unfilled

The helper `_detect_fvg_fill()` checks if the gap is later filled.

For a bullish FVG, the gap is considered filled when any future candle has:

`low <= lower_bound`

For a bearish FVG, the gap is considered filled when any future candle has:

`high >= upper_bound`

The table stores:

- FVG side
- low and high bounds
- midpoint
- gap size
- gap size percent
- fill status
- fill time
- and distance from the latest close

This gives the project an imbalance map that can later influence the directional probability scoring.

---

## 7. Market Structure Detection

One of the most technical parts of the project is `build_market_structure_table()`.

This function detects:

- BOS, meaning Break of Structure
- CHoCH, meaning Change of Character
- MSS, meaning Market Structure Shift

It also adds optional volume confirmation.

### 7.1 Volume feature engineering

Before checking structural breaks, the function calls `_add_volume_features()`.

This creates:

- `volume_sma`
- `volume_std`
- `volume_ratio`
- `volume_zscore`
- `volume_confirmed`

The formulas are:

- `volume_sma` is a rolling mean of `volume` over `volume_window`, default `20`
- `volume_std` is the rolling standard deviation with `ddof=0`
- `volume_ratio = volume / volume_sma`
- `volume_zscore = (volume - volume_sma) / volume_std`
- `volume_confirmed = volume_ratio >= min_volume_ratio`

The default `min_volume_ratio` is `1.2`.

So by default, a candle is volume-confirmed if it has at least 20 percent more volume than the rolling average.

### 7.2 Break confirmation logic

The helper `_confirmed_break_metrics()` validates whether a candle truly broke a structural level.

It does not just check whether price touched a level. It checks candle quality.

First, it calculates:

- `candle_range = high - low`
- `candle_body = abs(close - open)`
- `body_ratio = candle_body / candle_range`

For bullish breaks, it also calculates:

- `break_buffer_pct = ((close - level) / level) * 100`
- `close_position = (close - low) / candle_range`

A bullish break is confirmed only if all of these are true:

- `close > level`
- `close > open`
- `body_ratio >= min_body_ratio`
- `close_position >= min_close_position`
- `break_buffer_pct >= min_break_pct`

For bearish breaks, the logic is mirrored:

- `close < level`
- `close < open`
- strong enough candle body
- close near the lower part of the candle
- and enough percentage break below the level

The default thresholds are:

- `min_break_pct = 0.05`
- `min_body_ratio = 0.5`
- `min_close_position = 0.6`

So the project requires a reasonably decisive candle, not just a wick beyond structure.

### 7.3 Trend state and protected levels

The structure engine maintains:

- `current_trend`
- `protected_high`
- `protected_low`
- recent swing highs
- recent swing lows

When there is no trend yet, the first confirmed break initializes the trend and is recorded as a BOS.

Once the trend exists:

- in a bullish trend, breaking the protected low creates a bearish `CHoCH` and also counts as an MSS
- in a bullish trend, breaking a new high creates another bullish BOS
- in a bearish trend, the logic is mirrored

This means:

- BOS extends the current directional structure
- CHoCH indicates reversal behavior
- `is_mss=True` is used when the break shifts the prior structure

### 7.4 Volume confirmation as optional filter

The function supports `require_volume_confirmation`.

If this option is enabled, only breaks from candles with `volume_confirmed=True` are accepted.

This is an important architecture choice because:

- the live Binance monitor sets `STRUCTURE_REQUIRE_VOLUME_CONFIRMATION = False`
- the DB monitor sets `STRUCTURE_REQUIRE_VOLUME_CONFIRMATION = True`

So the same logic is shared, but the two workflows intentionally use different strictness levels.

### 7.5 Structure output

Each structure row stores:

- event time
- event price
- event side
- event kind
- whether it is MSS
- broken level
- broken level time
- protected level
- protected level time
- break buffer percent
- volume metrics
- trend after the event
- and distance from the latest close

This table becomes one of the strongest directional inputs in the probability model.

---

## 8. Dealing Range, Premium, Discount, and Equilibrium

The next core function is `build_dealing_range_table()`.

This function keeps track of the active dealing range using the latest available swing high and swing low.

Once both are available, it calculates:

- `range_high`
- `range_low`
- `range_midpoint`
- `range_size`
- `price_position_pct`
- `zone`

The midpoint is:

`range_midpoint = (range_high + range_low) / 2`

The size is:

`range_size = range_high - range_low`

The current price position inside the range is:

`price_position_pct = ((current_price - range_low) / range_size) * 100`

The equilibrium zone uses `equilibrium_band_pct`, which defaults to `5.0`.

The code converts that into a band centered around 50 percent:

- lower equilibrium boundary = `50 - 2.5`
- upper equilibrium boundary = `50 + 2.5`

So if price is:

- below 47.5 percent of the range, the zone is `discount`
- above 52.5 percent, the zone is `premium`
- otherwise it is `equilibrium`

The table also calculates:

- `premium_pct = max(0, price_position_pct - 50)`
- `discount_pct = max(0, 50 - price_position_pct)`
- `range_size_pct = (range_size / range_midpoint) * 100`
- `distance_from_eq_pct = ((current_price - midpoint) / midpoint) * 100`

This gives the project a location-based context model.

In SMC terms, it answers the question:

Is price trading relatively cheap inside the dealing range, relatively expensive, or near equilibrium?

---

## 9. Immediate Liquidity Probability Model

Now I will explain the final analytical layer, which is `build_immediate_liquidity_probability_table()`.

This is not a prediction engine in the machine learning sense.

It is a heuristic scoring model that compares the nearest upper liquidity target and the nearest lower liquidity target, then converts those scores into relative probabilities.

### 9.1 Recent context filtering

The function first limits all the input tables to a recent context window using `_recent_rows_by_candle_index()`.

The default lookback is `120` in the core function, but the monitor scripts currently pass `RECENT_CANDLE_LOOKBACK = 200`.

That means the model focuses on relatively recent structure, recent liquidity, recent FVGs, and recent dealing range context.

### 9.2 Nearest liquidity target

The helper `_nearest_liquidity_target()` finds the closest target in each direction.

For `buy`, it looks for the nearest liquidity level above current price.

For `sell`, it looks for the nearest liquidity level below current price.

It prioritizes unswept levels first. If there are no unswept levels, it falls back to all levels.

Distance is stored as:

- for buy-side targets: `((liquidity_level - current_price) / current_price) * 100`
- for sell-side targets: `((current_price - liquidity_level) / current_price) * 100`

### 9.3 Structure bias

The helper `_context_bias_from_structure()` converts the latest structure event into a numeric directional bias.

If the latest structure agrees with the candidate direction:

- BOS contributes `1.1`
- CHoCH contributes `1.4`
- MSS adds another `0.3`
- volume confirmation adds another `0.25`

If the latest structure points against the candidate direction:

- BOS contributes `-0.9`
- CHoCH contributes `-1.2`
- MSS subtracts another `0.2`
- volume confirmation subtracts another `0.15`

So the model strongly reacts to the most recent structural event.

### 9.4 Dealing range bias

The helper `_context_bias_from_dealing_range()` turns location into directional bias.

If price is in discount:

- buy-side gets `+0.9`
- sell-side gets `-0.45`

If price is in premium:

- sell-side gets `+0.9`
- buy-side gets `-0.45`

If price is in equilibrium:

- both sides receive `+0.15`

So this part of the model encourages movement toward the side that makes more sense relative to the current range location.

### 9.5 FVG bias

The helper `_context_bias_from_fvg()` uses nearby open FVGs as directional support.

If a candidate is bullish, the function looks for bullish FVGs whose midpoint is below or equal to current price.

If a candidate is bearish, it looks for bearish FVGs whose midpoint is above or equal to current price.

Then it computes:

- `distance_pct` from price to the FVG midpoint
- `distance_bias = exp(-distance_pct / 0.8)`
- `size_bias = min(gap_size_pct, 1.5) / 1.5`

And the final FVG bias is:

`0.35 + (0.45 * distance_bias) + (0.25 * size_bias)`

This means the model gives more support when:

- the FVG is close to current price
- and the gap is relatively meaningful in size

### 9.6 Distance scaling and liquidity score

The probability model also measures the cost of reaching the target.

It first estimates recent market volatility as:

`recent_range_pct = mean(((high - low) / close) * 100)` over the last 20 candles

Then it creates:

`distance_scale_pct = max(0.35, recent_range_pct * 3)`

This is important because distance is judged relative to recent market movement, not just absolute percentage distance.

Next it calculates:

`distance_score = exp(-abs(target_distance_pct) / distance_scale_pct)`

So closer targets get a higher score, and the score decays exponentially as distance increases.

Then the model adds two more liquidity components:

- `rank_bonus = 0.22` for `minor` liquidity, otherwise `0.15` for `major`
- `touch_bonus = min(equal_level_touches, 4.0) * 0.08`

Then:

`liquidity_score = distance_score + rank_bonus + touch_bonus`

### 9.7 Final raw score and probability

For each side, the final raw score is:

`raw_score = 1.0 + structure_bias + dealing_range_bias + fvg_bias + liquidity_score`

Once both sides are scored, the function applies a softmax-style normalization:

`stabilized_scores = exp(raw_score - max(raw_score))`

Then:

`probability_pct = stabilized_scores / sum(stabilized_scores) * 100`

So the final output is not an absolute prediction.

It is a relative comparison between the immediate buy-side and sell-side liquidity targets based on the project’s current SMC heuristics.

That is why the README correctly describes it as a probability estimate, not a guarantee.

---

## 10. Selection Helpers for Operator-Focused Output

After the core tables are built, the project uses selection helpers to reduce noise.

These functions are:

- `select_recent_liquidity_levels()`
- `select_recent_fvg_levels()`
- `select_recent_structure_events()`
- `select_latest_dealing_range()`

The goal is to separate the full analysis from the display layer.

For example:

- liquidity summaries prefer recent unswept levels
- FVG summaries prefer recent unfilled zones
- structure summaries choose the most recent events by side
- dealing range summaries usually show only the latest range row

This is a useful design choice because the engine can preserve full analytical history while the UI layer stays operational and readable.

---

## 11. Live Binance Monitor Workflow

Now I will explain the first application layer, which is `smc_liquidity_monitor.py`.

This file is a CLI monitor for live Binance Futures data.

### 11.1 Data ingestion

The function `get_klines()` calls:

`https://fapi.binance.com/fapi/v1/klines`

It downloads raw klines for:

- symbol
- interval
- and limit

Then it converts the response into a pandas DataFrame and casts:

- `open`
- `high`
- `low`
- `close`
- `volume`

to floats.

The script also converts Binance timestamps into a fixed display timezone:

`UTC-5`

That is done with:

`pd.to_datetime(..., utc=True).dt.tz_convert(UTC_MINUS_5)`

### 11.2 Current defaults

The current live monitor defaults are:

- `DEFAULT_SYMBOL = "ONDOUSDT"`
- `DEFAULT_INTERVAL = "4h"`
- `DISPLAY_CANDLE_WINDOW = 200`
- `RECENT_CANDLE_LOOKBACK = 200`

The structure filter is currently less strict here because:

`STRUCTURE_REQUIRE_VOLUME_CONFIRMATION = False`

### 11.3 Main orchestration

The `main()` function in this file does the following:

1. Parse CLI arguments with `argparse`
2. Download the candles
3. Build the liquidity table
4. Build the FVG table
5. Build the market structure table
6. Build the dealing range table
7. Build the immediate liquidity probability table
8. Insert `symbol` and `interval` columns into the result tables
9. Print all summaries
10. Generate the PNG chart

The available CLI options include:

- `--symbol`
- `--interval`
- `--limit`
- `--swing-window`
- `--major-window`
- `--tolerance-pct`
- `--rows`
- `--chart-path`

So this monitor is the live operator-facing interface for the project.

---

## 12. MySQL Workflow and Resampling

The second application layer is `smc_liquidity_monitor_db.py`.

This script is important because it allows the project to analyze locally stored market data instead of depending on a live API call.

### 12.1 Database source

The function `get_5m_klines_from_db()` connects to MySQL using `mysql.connector` and `DB_CONFIG` imported from `config.py`.

It queries the table `klines_5m` and loads candles for a specific symbol where:

`interval_ = '5m'`

The expected fields include:

- `open_time`
- `open`
- `high`
- `low`
- `close`
- `volume`
- `close_time`
- `qav`
- `trades`
- `tbbav`
- `tbqav`
- `ignore`
- `time`

Then it casts numeric fields and sorts the candles by `open_time` ascending.

### 12.2 Timeframe conversion

Because the database source is 5-minute data, higher timeframes are built by resampling.

This is handled by:

- `interval_to_milliseconds()`
- `interval_to_pandas()`
- `_get_source_limit()`
- `resample_klines()`

The helper `_get_source_limit()` computes how many 5-minute candles must be loaded in order to produce the requested number of higher-timeframe candles.

It checks that the target interval is an exact multiple of 5 minutes.

For example, for `1h`, the factor is:

`60 minutes / 5 minutes = 12`

Then it loads:

`target_limit * factor + 10`

The extra 10 candles act as a small safety buffer.

### 12.3 Pandas resampling

The function `resample_klines()` uses pandas `resample()` and aggregates the data as follows:

- `open`: first
- `high`: max
- `low`: min
- `close`: last
- `volume`: sum
- `close_time`: last
- `qav`: last
- `trades`: sum
- `tbbav`: last
- `tbqav`: last
- `ignore`: last
- `open_time`: first

This is a standard OHLCV aggregation pattern and is appropriate for building higher-timeframe candles from 5-minute data.

### 12.4 Current DB defaults

The DB monitor defaults are:

- `DEFAULT_SYMBOL = "BTCUSDT"`
- `DEFAULT_INTERVAL = "5m"`
- `STRUCTURE_REQUIRE_VOLUME_CONFIRMATION = True`

Compared to the live monitor, this path is stricter about accepting structure breaks because volume confirmation is required.

### 12.5 Main flow

After loading or resampling the candles, the DB monitor follows essentially the same pipeline as the live monitor:

- build all SMC tables
- print summaries
- create the chart

That reuse is one of the strengths of the project design.

---

## 13. Chart Generation and Visualization Layer

Another important part of the project is `plot_liquidity_chart()`, which exists in both monitor scripts.

This function renders the final annotated PNG output.

It uses `matplotlib` and builds a compact visual summary of everything the analysis engine found.

### 13.1 Candlestick rendering

The function manually draws candles using:

- `ax.vlines()` for wicks
- `ax.bar()` for candle bodies
- `ax.plot()` for the close line

Green candles are used when `close >= open`, and red candles when `close < open`.

### 13.2 Visible chart window

The helper `_get_visible_window_start()` limits the displayed chart to the latest `DISPLAY_CANDLE_WINDOW`, which is currently `200` candles.

This is an important detail:

The full analysis can run on more candles, but the chart only shows the most recent visible section for readability.

### 13.3 Dealing range overlay

If dealing range data exists, the chart:

- shades the premium half in red
- shades the discount half in green
- draws horizontal lines for range high, midpoint, and range low
- and annotates them with side labels

### 13.4 Structure markers

Recent structure events are plotted with:

- green upward triangles for bullish events
- red downward triangles for bearish events

Marker size is larger for MSS events.

Opacity is higher when the event is volume-confirmed.

### 13.5 FVG zones

Fair Value Gaps are drawn as rectangles using `matplotlib.patches.Rectangle`.

- bullish FVGs are green
- bearish FVGs are orange
- unfilled zones are slightly more opaque than filled ones

### 13.6 Liquidity levels

Liquidity levels are drawn as horizontal lines extending from the level’s candle to the end of the visible chart.

The styling is:

- buy-side liquidity in gold
- sell-side liquidity in teal
- major levels as solid lines
- minor levels as dashed lines

### 13.7 Probability labels

The probability table is also visualized.

The chart annotates each target with a label like:

- next buy-side 62.4 percent
- next sell-side 37.6 percent

It also prints a top-left summary box with the best immediate directional bias.

### 13.8 Label collision handling

The chart includes two helpers for readability:

- `_resolve_label_y()`
- `_annotate_right_label()`

These functions prevent right-side labels from stacking on top of each other by shifting labels vertically within chart bounds.

There is also `_annotate_structure_label()` to place structure labels diagonally with alternating offsets.

This is a nice implementation detail because the chart is not only analytical, but also designed to remain readable when multiple signals cluster together.

---

## 14. Example End-to-End Flow

Now I will summarize the full pipeline from input to output.

If I run the live monitor, for example:

```bash
python smc_liquidity_monitor.py --symbol BTCUSDT --interval 1h --limit 300
```

the project will:

1. download 300 Binance Futures candles
2. normalize the data into a DataFrame
3. detect swing highs and swing lows
4. derive liquidity levels from those swings
5. detect Fair Value Gaps
6. detect BOS and CHoCH structure events
7. calculate the current dealing range
8. score the nearest buy-side and sell-side liquidity targets
9. print summaries to the terminal
10. save an annotated PNG chart

If I run the DB monitor instead, the flow is almost the same, except the candles come from MySQL and may be resampled first.

So the project cleanly separates:

- data source
- analysis engine
- and presentation layer

---

## 15. Design Strengths

I also want to highlight the engineering strengths of this project.

First, the analysis logic is centralized.

That reduces duplication and makes both workflows easier to maintain.

Second, the project uses explicit DataFrame schemas.

That makes the outputs more stable and easier to consume.

Third, the probability model is transparent.

It is heuristic, not black-box, so every score component can be inspected:

- structure bias
- dealing range bias
- FVG bias
- distance score
- and liquidity score

Fourth, the project supports both live and local data.

That makes it practical both for real-time monitoring and for backtesting-style inspection on stored datasets.

Finally, the visualization is directly tied to the analytical tables, which keeps the chart aligned with the textual summaries.

---

## 16. Current Limitations and Honest Notes

For a complete and honest technical explanation, I should also mention the limitations.

This project currently uses heuristic SMC rules, so it should be treated as an analytics and research tool, not as guaranteed predictive logic.

There are also no automated tests yet for:

- swing detection edge cases
- FVG edge cases
- structure transition edge cases
- or the probability output contract

The MySQL workflow depends on a local `config.py`, so a clean checkout will need that file added manually.

Also, the display timezone is fixed at `UTC-5`, which is useful for consistency, but not yet configurable.

So the project is already functional and technically structured, but there is still room to expand testing, configuration, and fault handling.

---

## 17. Closing

To close, `smc_analytics` is a Python project that takes OHLCV candle data and turns it into a layered Smart Money Concepts analysis pipeline.

Its main outputs are:

- liquidity mapping
- Fair Value Gap detection
- market structure analysis
- dealing range classification
- and a relative probability estimate of the next nearby liquidity target

From an architectural point of view, the strongest design choice is the shared core engine in `smc_liquidity.py`, which is reused by both the Binance API monitor and the MySQL monitor.

So the project is both analytical and operational:

It can explain the structure of the market in tables, and it can present that structure visually in a chart that is ready to inspect.

Thank you for watching.

---

## Optional Short Version

If you need a shorter ending for the video, you can say:

This project combines Smart Money Concepts analysis with practical engineering. It detects liquidity, imbalance, structure, and range context from candle data, then converts all of that into readable tables and annotated charts. The logic is modular, reusable, and designed to work both with live Binance data and local MySQL data.
