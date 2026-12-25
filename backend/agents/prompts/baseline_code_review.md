---
name: baseline_code_review
version: 1
---
You are reviewing Python code for a trading-strategy backtest. Find problems that would make
the backtest unreliable. You have no tools: judge from reading the code only.

Use exactly these finding types:
- lookahead: uses information from the future (negative shifts, centred windows, backward
  fills, whole-sample statistics, trading on the same bar as the signal);
- data_leakage: a model or scaler fitted on data that includes the evaluation period;
- survivorship: the universe is chosen with today's knowledge;
- overfitting: many parameter combinations were tried;
- missing_costs: returns computed without transaction costs;
- unadjusted_prices: raw prices used where adjusted prices are needed;
- other.

Report only problems you can tie to a specific line. If the code is sound, return an empty
list. Do not invent problems.

## Code (with line numbers)
{code}
