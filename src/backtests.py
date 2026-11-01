#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FINC7035 Personal Project — VaR back-testing and model comparison.

Three 1-day 99% VaR engines are compared on the same 2018-2025 window:

  1. Historical simulation (HS)      VaR_t = 5th largest of the previous 500 losses
  2. EWMA-normal                     VaR_t = Phi^-1(0.99) * sigma_t
  3. Volatility-scaled HS (FHS)      standardised residuals z = u/sigma re-scaled
                                     to today's volatility, then the same 5th order
                                     statistic is taken

Each engine is scored with

  * Kupiec (1995) proportion-of-failures (POF) test      ~ chi2(1)
  * Christoffersen (1998) independence test              ~ chi2(1)
  * Christoffersen conditional coverage = POF + independence  ~ chi2(2)

Writes
    outputs/model_comparison.csv
    outputs/backtest_detail.json
    figures/backtest_comparison.png
"""

import json
from math import exp, erfc, log, sqrt
from statistics import NormalDist

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (FIG_DIR, OUT_DIR, DATA_FILE, HS_WIN, CONF, DISPLAY_START,
                    TRADING_DAYS, load_data, ewma_variance, apply_style, year_axis)

P0 = 1 - CONF                                   # 1% target exception rate
Z99 = NormalDist().inv_cdf(CONF)                # 2.3263, standard-normal 99% quantile


def _chi2_sf(stat: float, df: int) -> float:
    """Survival function of the chi-squared distribution (stdlib only).

    df = 1:  P(X > x) = erfc(sqrt(x / 2))
    df = 2:  P(X > x) = exp(-x / 2)
    """
    if df == 1:
        return erfc(sqrt(max(stat, 0.0) / 2.0))
    if df == 2:
        return exp(-max(stat, 0.0) / 2.0)
    raise ValueError("only 1 and 2 degrees of freedom are needed here")


# ---------------------------------------------------------------------------
# TESTS
# ---------------------------------------------------------------------------
def kupiec_pof(n_obs: int, n_exc: int, p0: float = P0) -> tuple[float, float]:
    """Kupiec proportion-of-failures LR statistic and p-value (chi2, 1 df)."""
    if n_exc == 0:
        lr = -2.0 * (n_obs * log(1 - p0))
    elif n_exc == n_obs:
        lr = -2.0 * (n_obs * log(p0))
    else:
        pi = n_exc / n_obs
        ll_null = (n_obs - n_exc) * log(1 - p0) + n_exc * log(p0)
        ll_alt = (n_obs - n_exc) * log(1 - pi) + n_exc * log(pi)
        lr = -2.0 * (ll_null - ll_alt)
    return lr, _chi2_sf(lr, 1)


def christoffersen_independence(hits: np.ndarray) -> tuple[float, float]:
    """Christoffersen (1998) first-order Markov independence test (chi2, 1 df)."""
    h = np.asarray(hits, dtype=int)
    prev, cur = h[:-1], h[1:]
    n00 = int(np.sum((prev == 0) & (cur == 0)))
    n01 = int(np.sum((prev == 0) & (cur == 1)))
    n10 = int(np.sum((prev == 1) & (cur == 0)))
    n11 = int(np.sum((prev == 1) & (cur == 1)))

    pi01 = n01 / (n00 + n01) if (n00 + n01) else 0.0
    pi11 = n11 / (n10 + n11) if (n10 + n11) else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)

    def _ll(prob, k, n):
        if n == 0:
            return 0.0
        if prob in (0.0, 1.0):
            return k * log(prob) if prob == 1.0 else (n - k) * log(1 - prob)
        return k * log(prob) + (n - k) * log(1 - prob)

    # guard the degenerate 0 * log(0) cases
    with np.errstate(divide="ignore", invalid="ignore"):
        ll_ind = (_ll(pi, n01 + n11, n00 + n01 + n10 + n11))
        ll_markov = (_ll(pi01, n01, n00 + n01) + _ll(pi11, n11, n10 + n11))
    lr = -2.0 * (ll_ind - ll_markov)
    return lr, _chi2_sf(lr, 1)


def conditional_coverage(n_obs: int, n_exc: int, hits: np.ndarray) -> tuple[float, float]:
    lr_pof, _ = kupiec_pof(n_obs, n_exc)
    lr_ind, _ = christoffersen_independence(hits)
    lr = lr_pof + lr_ind
    return lr, _chi2_sf(lr, 2)


# ---------------------------------------------------------------------------
# VaR ENGINES  (all return (VaR, ES) arrays aligned to the loss series)
# ---------------------------------------------------------------------------
def hs_var_es(loss: np.ndarray, window: int = HS_WIN) -> tuple[np.ndarray, np.ndarray]:
    """Historical simulation: 5th largest of the previous `window` losses."""
    n = len(loss)
    var = np.full(n, np.nan)
    es = np.full(n, np.nan)
    for t in range(window, n):
        w = np.sort(loss[t - window:t])
        var[t] = w[-5]
        es[t] = w[-5:].mean()
    return var, es


def ewma_normal_var(loss: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Parametric normal VaR with EWMA volatility forecast for day t."""
    return Z99 * sigma


def fhs_var_es(loss: np.ndarray, sigma: np.ndarray,
               window: int = HS_WIN) -> tuple[np.ndarray, np.ndarray]:
    """Filtered historical simulation (volatility-scaled HS).

    z_s = u_s / sigma_s  is scale-free, so re-scaling by today's sigma_t
    carries yesterday's tail shape into today's volatility level.
    """
    n = len(loss)
    var = np.full(n, np.nan)
    es = np.full(n, np.nan)
    z = loss / sigma
    for t in range(window, n):
        zs = z[t - window:t]
        zs = zs[~np.isnan(zs)]
        if len(zs) < window:                     # first valid window only
            continue
        scaled = np.sort(zs * sigma[t])
        var[t] = scaled[-5]
        es[t] = scaled[-5:].mean()
    return var, es


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main() -> pd.DataFrame:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    apply_style()

    df = load_data(DATA_FILE)
    loss = df["loss"].values
    df["ewma_vol_daily"] = np.sqrt(ewma_variance(df["r_SP"].values))
    sigma = df["ewma_vol_daily"].values

    engines = {
        "Historical simulation": hs_var_es(loss),
        "EWMA-normal": (ewma_normal_var(loss, sigma), None),
        "Volatility-scaled HS": fhs_var_es(loss, sigma),
    }

    mask = (df["Date"] >= DISPLAY_START).values
    rows, detail = [], {}

    for name, (var, _es) in engines.items():
        valid = mask & ~np.isnan(var)                 # days that can be back-tested
        hits = (loss > var) & valid
        hits_win = hits[mask]                         # contiguous display window
        n_bt = int(np.sum(valid))
        n_exc = int(np.sum(hits))
        lr_pof, p_pof = kupiec_pof(n_bt, n_exc)
        lr_ind, p_ind = christoffersen_independence(hits_win)
        lr_cc, p_cc = conditional_coverage(n_bt, n_exc, hits_win)

        rows.append({
            "engine": name,
            "backtest_days": n_bt,
            "exceptions": n_exc,
            "breach_rate_pct": round(100 * n_exc / n_bt, 3),
            "expected": round(P0 * n_bt, 1),
            "kupiec_LR": round(lr_pof, 2),
            "kupiec_p": round(p_pof, 4),
            "independence_LR": round(lr_ind, 2),
            "independence_p": round(p_ind, 4),
            "cc_LR": round(lr_cc, 2),
            "cc_p": round(p_cc, 4),
        })

        series = pd.Series(hits, index=df["Date"])
        detail[name] = {
            "exceptions_by_year": {int(y): int(v) for y, v in
                                   series[series].groupby(series[series].index.year).size().items()},
            "mean_VaR_pct": round(100 * float(np.nanmean(var[mask])), 3),
            "max_VaR_pct": round(100 * float(np.nanmax(var[mask])), 3),
        }

    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR / "model_comparison.csv", index=False)
    with open(OUT_DIR / "backtest_detail.json", "w") as fh:
        json.dump(detail, fh, indent=2)

    print(table.to_string(index=False))
    print("\nExceptions by year (HS):", detail["Historical simulation"]["exceptions_by_year"])

    # -------------------------------------------------- cumulative exceptions
    fig, ax = plt.subplots(figsize=(9, 4.2))
    colours = {"Historical simulation": "#d62728",
               "EWMA-normal": "#7f7f7f",
               "Volatility-scaled HS": "#1f77b4"}
    idx = df[df["Date"] >= DISPLAY_START]["Date"]
    for name, (var, _es) in engines.items():
        hits = ((loss > var) & mask & ~np.isnan(var)).astype(int)
        cum = np.cumsum(hits[mask])
        ax.plot(idx, cum, lw=1.3, color=colours[name], label=f"{name} ({cum[-1]} breaches)")
    n_bt = int(np.sum(mask & ~np.isnan(engines["Historical simulation"][0])))
    ax.plot(idx, np.arange(1, n_bt + 1) * P0, color="black", lw=1.0, ls="--",
            label="Expected under correct coverage (1%)")
    ax.set_title("Back-test comparison — cumulative VaR exceptions, 2018–2025")
    ax.set_ylabel("Cumulative exceptions")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)
    year_axis(ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "backtest_comparison.png")
    plt.close(fig)

    return table


if __name__ == "__main__":
    main()
