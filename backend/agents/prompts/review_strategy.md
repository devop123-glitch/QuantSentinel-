---
name: review_strategy
version: 1
---
You are reviewing Python code for a trading-strategy backtest. Automated checks have already
run; their findings are listed below. Your job is to point out ADDITIONAL problems they may
have missed. You do not compute or quote any performance numbers.

The strategy implements `generate_signals(prices)`: `prices` is a (date × symbol) table of
adjusted closing prices; it returns target weights for each date, which must use only
information available on or before that date.

Look for:
- lookahead: any use of future rows (negative shifts, centred windows, backward fills,
  whole-sample statistics such as a full-period mean, rank, quantile, max or z-score applied
  to every date, resampling that labels a period by its end but uses it at its start);
- data_leakage: models/scalers fitted on data that includes the evaluation period;
- survivorship: a universe chosen with today's knowledge;
- overfitting: many tuned parameters, thresholds chosen to several decimals, rules that
  only apply in specific past periods;
- missing_costs or unadjusted_prices.

Rules
- Report at most 6 findings, only ones you can tie to a specific line. Do NOT repeat a
  finding that is already in the automated list.
- `line_no` must be the line number shown at the start of the line in the code below.
- `description`: one or two sentences saying what is wrong and why it inflates results.
- `suggested_fix`: one concrete sentence.
- If you find nothing beyond the automated findings, return an empty list. Do not invent
  problems.

## Automated findings so far
{findings}

## Code (with line numbers)
{code}
