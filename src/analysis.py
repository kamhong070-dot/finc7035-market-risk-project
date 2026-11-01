#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FINC7035 Personal Project — Tasks 1-3.

  Task 1  EWMA volatility of the S&P 500 log return (lambda = 0.94)
  Task 2  252-day rolling correlation between the S&P 500 log return and
          -Delta(10Y Treasury yield)
  Task 3  1-day 99% historical-simulation VaR / Expected Shortfall, with
          exception markers over the 2018-2025 back-test window

Perspective: asset management firm, long equity book benchmarked to the S&P 500.
The loss series is therefore loss_t = -ln(P_t / P_{t-1}).

Writes
    figures/task1_ewma_vol.png
    figures/task2_roll_corr.png
    figures/task3_loss_var_es.png
    outputs/project_summary.json
    outputs/project_output_series.csv
"""

import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (FIG_DIR, OUT_DIR, DATA_FILE, LAMBDA, ROLL_CORR_WIN, HS_WIN,
                    DISPLAY_START, TRADING_DAYS, BOOK_VALUE,
                    C_VOL, C_CORR, C_LOSS, C_VAR, C_ES,
                    load_data, ewma_variance, apply_style, year_axis)


def main() -> dict:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    apply_style()

    df = load_data(DATA_FILE)

    # ------------------------------------------------------------------ Task 1
    df["ewma_var"] = ewma_variance(df["r_SP"].values, LAMBDA)
    df["ewma_vol_daily"] = np.sqrt(df["ewma_var"])
    df["ewma_vol_ann"] = df["ewma_vol_daily"] * np.sqrt(TRADING_DAYS)
    half_life = np.log(0.5) / np.log(LAMBDA)

    # ------------------------------------------------------------------ Task 2
    df["roll_corr"] = (df["r_SP"]
                       .rolling(ROLL_CORR_WIN)
                       .corr(df["neg_dy10Y"]))

    # ------------------------------------------------------------------ Task 3
    loss = df["loss"].values
    n = len(loss)
    var99 = np.full(n, np.nan)
    es99 = np.full(n, np.nan)
    for t in range(HS_WIN, n):
        window = np.sort(loss[t - HS_WIN:t])   # previous 500 losses, excludes day t
        var99[t] = window[-5]                  # 5th largest  -> 99% quantile
        es99[t] = window[-5:].mean()           # mean of the 5 worst losses
    df["VaR99"] = var99
    df["ES99"] = es99
    df["exception"] = (df["loss"] > df["VaR99"]).astype(float)  # strict breach

    # ------------------------------------------------------- display window
    disp = df[df["Date"] >= DISPLAY_START]
    bt = disp[disp["VaR99"].notna()]
    n_bt = len(bt)
    n_exc = int(bt["exception"].sum())

    summary = {
        "perspective": "Asset Management — long S&P 500 equity book",
        "data_range": [str(df["Date"].min().date()), str(df["Date"].max().date())],
        "n_obs": int(len(df)),
        "lambda": LAMBDA,
        "ewma_half_life_days": round(half_life, 2),
        "task1_ewma_ann_vol_2018_2025": {
            "min": round(float(disp["ewma_vol_ann"].min()), 4),
            "max": round(float(disp["ewma_vol_ann"].max()), 4),
            "mean": round(float(disp["ewma_vol_ann"].mean()), 4),
            "latest": round(float(disp["ewma_vol_ann"].dropna().iloc[-1]), 4),
            "max_date": str(disp.loc[disp["ewma_vol_ann"].idxmax(), "Date"].date()),
            "min_date": str(disp.loc[disp["ewma_vol_ann"].idxmin(), "Date"].date()),
        },
        "task2_roll_corr": {
            "mean_2018_2025": round(float(bt["roll_corr"].mean()), 4),
            "mean_full_sample": round(float(df["roll_corr"].mean()), 4),
            "min": round(float(bt["roll_corr"].min()), 4),
            "min_date": str(bt.loc[bt["roll_corr"].idxmin(), "Date"].date()),
            "max": round(float(bt["roll_corr"].max()), 4),
            "max_date": str(bt.loc[bt["roll_corr"].idxmax(), "Date"].date()),
        },
        "task3_VaR_ES_2018_2025": {
            "mean_VaR99": round(float(bt["VaR99"].mean()), 6),
            "latest_VaR99": round(float(bt["VaR99"].iloc[-1]), 6),
            "max_VaR99": round(float(bt["VaR99"].max()), 6),
            "max_VaR99_date": str(bt.loc[bt["VaR99"].idxmax(), "Date"].date()),
            "mean_ES99": round(float(bt["ES99"].mean()), 6),
            "latest_ES99": round(float(bt["ES99"].iloc[-1]), 6),
            "backtest_days": int(n_bt),
            "exceptions": n_exc,
            "breach_rate_pct": round(100 * n_exc / n_bt, 3),
            "expected_exceptions_1pct": round(0.01 * n_bt, 1),
            "mean_VaR_usd_on_1bn": round(float(bt["VaR99"].mean()) * BOOK_VALUE),
            "mean_ES_usd_on_1bn": round(float(bt["ES99"].mean()) * BOOK_VALUE),
            "max_VaR_usd_on_1bn": round(float(bt["VaR99"].max()) * BOOK_VALUE),
        },
    }

    # -------------------------------------------------------------- Figure 1
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(disp["Date"], disp["ewma_vol_ann"] * 100, color=C_VOL, lw=1.3)
    ax.set_title("Task 1 — EWMA annualised volatility of the S&P 500 log return, 2018–2025 "
                 f"(λ = {LAMBDA})")
    ax.set_ylabel("Annualised volatility (%)")
    ax.grid(alpha=0.3)
    year_axis(ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "task1_ewma_vol.png")
    plt.close(fig)

    # -------------------------------------------------------------- Figure 2
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(df["Date"], df["roll_corr"], color=C_CORR, lw=1.0)
    ax.axhline(0, color="grey", lw=0.7, ls="--")
    ax.set_title(f"Task 2 — {ROLL_CORR_WIN}-day rolling correlation: "
                 "S&P 500 log return vs −Δ(10Y Treasury yield)")
    ax.set_ylabel("Correlation")
    ax.set_ylim(-1, 1)
    ax.grid(alpha=0.3)
    year_axis(ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "task2_roll_corr.png")
    plt.close(fig)

    # -------------------------------------------------------------- Figure 3
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.plot(bt["Date"], bt["loss"], color=C_LOSS, lw=0.45, alpha=0.8,
            label="Realised daily loss")
    ax.plot(bt["Date"], bt["VaR99"], color=C_VAR, lw=1.2, label="99% VaR (rolling)")
    ax.plot(bt["Date"], bt["ES99"], color=C_ES, lw=1.1, label="99% ES (rolling)")
    exc = bt[bt["exception"] == 1]
    ax.scatter(exc["Date"], exc["loss"], color="black", s=13, zorder=5,
               label=f"Exceptions ({n_exc})")
    ax.set_title("Task 3 — Realised daily loss vs 1-day 99% HS VaR and ES "
                 f"(500-day window), 2018–2025")
    ax.set_ylabel("Loss (daily log return)")
    ax.legend(loc="lower left", ncol=2, fontsize=8, framealpha=0.9)
    ax.grid(alpha=0.3)
    year_axis(ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "task3_loss_var_es.png")
    plt.close(fig)

    # --------------------------------------------------------------- outputs
    df.to_csv(OUT_DIR / "project_output_series.csv", index=False)
    with open(OUT_DIR / "project_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)

    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
