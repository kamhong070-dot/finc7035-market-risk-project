# Data

**File:** `Personal_Project_Data.xlsx`, sheet `Daily` — course-provided dataset for the FINC7035
personal project. It is redistributed here solely so the repository is self-contained and
reproducible.

## Columns

| Column | Description | Units |
|---|---|---|
| `Date` | trading date, integer `YYYYMMDD` | — |
| `SP500_Price_Index` | S&P 500 price index (dividends excluded) | index points |
| `US_Treasury_2Y_Yield` | 2-year US Treasury constant-maturity yield | % (4.23 = 4.23%) |
| `US_Treasury_10Y_Yield` | 10-year US Treasury constant-maturity yield | % |
| `US_HighYield_Spread` | US high-yield (icebofa/BBB-type) option-adjusted spread | % |

## Coverage & quality

- 5,282 daily observations, 2005-01-03 → 2025-12-30, **no missing values**.
- Sourced from public market data (index level, CMT yields, OAS), repackaged by the instructor.

## Transformations applied in `src/common.py`

- Equity → **daily log return** `r = ln(P_t / P_{t−1})`.
- Yields & spread → **first differences in basis points** (`×100`, since the raw series is in %).
- Loss for the long equity book → `loss = −r`.
