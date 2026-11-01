#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared configuration, data loading and styling for the FINC7035 risk project.

All paths are resolved relative to the repository root, so every script can be
run from any working directory:

    python src/analysis.py
    python src/backtests.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# ---------------------------------------------------------------------------
# PATHS
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "Personal_Project_Data.xlsx"
FIG_DIR = ROOT / "figures"
OUT_DIR = ROOT / "outputs"

# ---------------------------------------------------------------------------
# MODEL / PORTFOLIO SETTINGS
# ---------------------------------------------------------------------------
LAMBDA = 0.94            # RiskMetrics EWMA decay
ROLL_CORR_WIN = 252      # Task 2 rolling window (one trading year)
HS_WIN = 500             # Task 3 historical-simulation window
CONF = 0.99              # 1-day 99% VaR
DISPLAY_START = "2018-01-01"   # reporting window for Tasks 1 & 3
TRADING_DAYS = 252
BOOK_VALUE = 1_000_000_000     # illustrative $1bn equity book for $ scaling

# ---------------------------------------------------------------------------
# COLOURS (consistent across every figure)
# ---------------------------------------------------------------------------
C_VOL = "#1f77b4"
C_CORR = "#2ca02c"
C_LOSS = "#9a9a9a"
C_VAR = "#d62728"
C_ES = "#ff7f0e"
C_EXC = "#111111"


def load_data(path: Path | str = DATA_FILE) -> pd.DataFrame:
    """Load the daily dataset and build the return / loss series.

    Returns
    -------
    DataFrame with columns:
        r_SP          S&P 500 daily log return
        dy_2Y_bp      2-year Treasury yield change (bp)
        dy_10Y_bp     10-year Treasury yield change (bp)
        dspread_bp    US high-yield spread change (bp)
        neg_dy10Y     -dy_10Y_bp  (Treasury total-return proxy)
        loss          -r_SP       (loss on a long equity book)
    """
    raw = pd.read_excel(path, sheet_name="Daily")
    df = raw.copy()
    df["Date"] = pd.to_datetime(df["Date"].astype(str), format="%Y%m%d")
    df = df.sort_values("Date").reset_index(drop=True)

    df["r_SP"] = np.log(df["SP500_Price_Index"] / df["SP500_Price_Index"].shift(1))
    df["dy_2Y_bp"] = df["US_Treasury_2Y_Yield"].diff() * 100.0
    df["dy_10Y_bp"] = df["US_Treasury_10Y_Yield"].diff() * 100.0
    df["dspread_bp"] = df["US_HighYield_Spread"].diff() * 100.0

    df["neg_dy10Y"] = -df["dy_10Y_bp"]
    df["loss"] = -df["r_SP"]
    return df


def ewma_variance(returns: np.ndarray, lam: float = LAMBDA) -> np.ndarray:
    """EWMA variance  sigma2[t] = lam * sigma2[t-1] + (1-lam) * r[t-1]^2.

    Initialised with the unconditional sample variance of the return series.
    """
    r = np.asarray(returns, dtype=float)
    var = np.full(len(r), np.nan)
    var[0] = np.nanvar(r, ddof=1)
    for t in range(1, len(r)):
        prev = var[t - 1] if not np.isnan(var[t - 1]) else var[0]
        var[t] = prev if np.isnan(r[t - 1]) else lam * prev + (1 - lam) * r[t - 1] ** 2
    return var


def apply_style() -> None:
    """Global matplotlib style used by every figure in the repository."""
    plt.rcParams.update({
        "figure.dpi": 130,
        "savefig.dpi": 200,
        "font.size": 10,
        "savefig.bbox": "tight",
    })


def year_axis(ax) -> None:
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
