# Market-Risk Toolkit — EWMA Volatility, Stock–Bond Correlation, VaR & Expected Shortfall

**FINC7035 Financial Risk Management · Personal Project · AY 2026/27, Semester 1**
**Author:** anonymous (student ID withheld)

A fully reproducible market-risk analysis of a long S&P 500 equity book, viewed through the lens of an
asset-management firm. Using 21 years of daily data (2005-01-03 → 2025-12-30, 5,282 observations), the
project quantifies three risks with the core toolkit of the course:

| Lens | Method | Key result (2018–2025) |
|---|---|---|
| **Task 1 — Volatility** | EWMA variance, λ = 0.94 (half-life ≈ 11 days) | peak **84.8%** annualised (Mar 2020) vs **5.9%** calm floor; latest 10.8% |
| **Task 2 — Diversification** | 252-day rolling corr(S&P return, −Δ10Y yield) | mean **−0.15** (−0.27 full sample); **positive on every day of 2023–24** (peak +0.31) |
| **Task 3 — Tail risk** | 1-day 99% Historical-Simulation VaR & ES, 500-day window | mean VaR **3.58%**, mean ES **4.78%**; on a $1bn book ≈ **$35.8m / $47.8m** per day |
| **Task 3 — Back-test** | Kupiec POF + Christoffersen independence | 29 exceptions vs 20.1 expected; count borderline (p = 0.061) but **timing clusters** (p = 0.001) |

An extended back-test section compares three VaR engines — historical simulation, EWMA-normal and
volatility-scaled HS (filtered HS) — and shows that volatility scaling restores the correct exception
count (20, Kupiec p = 0.98).

## Figures

| | |
|---|---|
| ![EWMA volatility](figures/task1_ewma_vol.png) | ![Rolling correlation](figures/task2_roll_corr.png) |
| ![VaR / ES back-test](figures/task3_loss_var_es.png) | ![Model comparison](figures/backtest_comparison.png) |

1. **EWMA annualised volatility** — volatility clustering; the 2020 spike is ~15× the calm-period floor.
2. **Rolling stock–bond correlation** — the diversification hedge broke after the 2022 inflation shock and stayed broken through 2024.
3. **Realised loss vs VaR/ES** — grey losses, red VaR, orange ES, black markers are the 29 exceptions.
4. **Cumulative exceptions by engine** — HS (red) steps in crisis clusters, EWMA-normal (grey) over-reacts, volatility-scaled HS (blue) tracks the 1% expectation.

## Repository layout

```
├── data/
│   ├── Personal_Project_Data.xlsx     # course-provided daily dataset (sheet "Daily")
│   └── README.md                      # data dictionary & provenance
├── src/
│   ├── common.py                      # paths, settings, shared loaders & plotting style
│   ├── analysis.py                    # Tasks 1–3: EWMA vol, rolling corr, HS VaR/ES + figures
│   └── backtests.py                   # Kupiec / Christoffersen tests, 3-engine comparison
├── notebooks/
│   └── personal_project_calculations.ipynb   # every memo number, re-derived
├── figures/                           # all charts used in the report
├── outputs/
│   ├── project_summary.json           # headline metrics
│   ├── project_output_series.csv      # full daily output series
│   ├── model_comparison.csv           # back-test table (3 engines × 3 tests)
│   └── backtest_detail.json           # exceptions by year, VaR ranges
├── report/
│   ├── personal_project_memo.pdf    # submitted risk memo (5 pages)
│   └── personal_project_memo.docx   # editable source
└── docs/methodology.md                # the maths: EWMA, HS VaR/ES, Kupiec, Christoffersen, FHS
```

## Quick start

```bash
git clone https://github.com/kamhong070-dot/finc7035-market-risk-project.git
cd finc7035-market-risk-project

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/analysis.py      # Tasks 1–3  → figures/ + outputs/
python src/backtests.py     # back-tests → outputs/model_comparison.csv + comparison figure
```

Or run everything with `make all`. The full walk-through — every table number re-derived with
assertions against the submitted memo — is in
[`notebooks/personal_project_calculations.ipynb`](notebooks/personal_project_calculations.ipynb).

## Method in one paragraph

Equity prices are converted to **log returns**; yields and the high-yield spread are converted to
**first differences in basis points** (never percentage returns). Volatility is estimated with the
RiskMetrics **EWMA** recursion σ²ₜ = λσ²ₜ₋₁ + (1−λ)u²ₜ₋₁, λ = 0.94, annualised by √252.
Diversification is tracked by the **252-day rolling correlation** between the S&P 500 log return and
the negative change in the 10-year Treasury yield. Tail risk uses **historical simulation**: the 99%
1-day VaR is the 5th largest loss of the previous 500 days, ES averages those 5 worst losses, and a
day counts as an exception when the realised loss strictly exceeds VaR. The model is scored with the
**Kupiec** proportion-of-failures and **Christoffersen** independence likelihood-ratio tests, and
benchmarked against an **EWMA-normal** and a **volatility-scaled (filtered) HS** engine.
Full derivations: [docs/methodology.md](docs/methodology.md).

## Reproducibility

- All scripts resolve paths relative to the repository root — run them from anywhere.
- No randomness anywhere in the pipeline; re-running reproduces every figure and number exactly.
- `outputs/project_summary.json` is the single source of truth for the headline metrics quoted in the memo.
- Python ≥ 3.10; dependencies in `requirements.txt` (numpy, pandas, matplotlib, openpyxl only — no heavy stack).

## Academic-integrity note

This repository documents coursework submitted for FINC7035. The course explicitly encourages the use
of AI tools for coding and drafting; code, figures and analysis were produced with AI assistance under
the author's direction and were verified against the raw data (see the calculation notebook's
assertion checks). If you are a student in the same course, do not copy this work — use it to check
your own reasoning.

## License

Code is released under the [MIT License](LICENSE). The dataset is course-provided material and is
redistributed here solely for reproducibility of this assignment.
