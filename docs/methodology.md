# Methodology — the maths behind every number

All notation: `u_t` is the daily return/loss of the primary risk factor, `σ_t` the daily volatility
forecast for day `t`, and the primary factor is the S&P 500 log return of a long equity book, so
`loss_t = −ln(P_t/P_{t−1})`.

## 0. Transformations

| Input series | Transformation | Why |
|---|---|---|
| S&P 500 price index | log return `r_t = ln(P_t/P_{t−1})` | additive over time → √time scaling is legitimate |
| 2Y / 10Y Treasury yields | first difference in **basis points** `Δy = (y_t − y_{t−1})×100` | a yield is already a rate; a "% return on a yield" is meaningless |
| High-yield spread | first difference in basis points | same |

## 1. EWMA volatility (λ = 0.94)

$$\sigma_t^2 = \lambda\,\sigma_{t-1}^2 + (1-\lambda)\,u_{t-1}^2,\qquad \lambda = 0.94$$

- Initialised with the unconditional sample variance; annualised by ×√252.
- Half-life of a shock: ln 0.5 / ln 0.94 ≈ **11.2 days** — the model forgets half of a shock in
  about two trading weeks.
- Expanding the recursion shows the forecast is an exponentially weighted average of past squared
  returns: recent days dominate, which produces **volatility clustering**.

## 2. 252-day rolling stock–bond correlation

$$\rho_t = \mathrm{Corr}_{252}\big(r^{SP},\; -\Delta y^{10Y}\big)$$

Correlating with **−Δy** puts the sign in return terms: ρ < 0 means when equities fall, Treasury
*prices* rise — bonds hedge equities. The 252-day (one trading year) window balances responsiveness
against noise. Tail dependence (Lesson 7) matters: this is a *linear, full-sample-window* measure and
says nothing about how the correlation behaves in the worst days — which is exactly when a hedge is
needed.

## 3. Historical-simulation 99% VaR and ES (500-day window)

For day *t*, sort the previous 500 losses (excluding day *t*) ascending:

- **VaR₉₉** = 5th largest loss — the empirical 99% quantile of the 1-day loss distribution.
- **ES₉₉** = mean of the 5 largest losses — the expected loss *given* the tail is breached.
  ES is a coherent risk measure (sub-additive) and always ≥ VaR.
- **Exception**: realised loss strictly exceeds VaR₉₉. With N = 2,010 back-test days the expected
  count at 1% coverage is ≈ 20.1.

On a $1bn book the daily figures scale directly: mean VaR ≈ $35.8m, mean ES ≈ $47.8m,
peak VaR ≈ $53.2m (12 June 2020).

## 4. Back-tests

**Kupiec (1995) proportion-of-failures.** Null: the true exception probability equals p = 1%.

$$LR_{POF} = -2\ln\!\left[\frac{(1-p)^{N-K} p^{K}}{(1-\hat\pi)^{N-K} \hat\pi^{K}}\right],\qquad \hat\pi = K/N \sim \chi^2_1$$

**Christoffersen (1998) independence.** Null: yesterday's breach does not change today's breach
probability. With transition counts `n_ij` from the {0,1} hit sequence:

$$LR_{IND} = -2\ln\!\left[\frac{(1-\pi_2)^{n_{00}+n_{10}}\pi_2^{n_{01}+n_{11}}}{(1-\pi_{01})^{n_{00}}\pi_{01}^{n_{01}}(1-\pi_{11})^{n_{10}}\pi_{11}^{n_{11}}}\right] \sim \chi^2_1$$

**Conditional coverage** = LR_POF + LR_IND ~ χ²₂. p-values use the closed forms
P(χ²₁ > x) = erfc(√(x/2)) and P(χ²₂ > x) = e^{−x/2} (implemented in `src/backtests.py`, stdlib only).

## 5. Alternative engines

| Engine | Forecast | Result (2,010 days) |
|---|---|---|
| Historical simulation | 5th largest of last 500 losses | 29 exceptions · Kupiec p = 0.061 · independence p = 0.001 |
| EWMA-normal | Φ⁻¹(0.99)·σ_t | 51 exceptions · Kupiec p < 0.001 (over-reacts) · independence p = 0.186 |
| Volatility-scaled HS (FHS) | 5th largest of z·σ_t, z = u_s/σ_s | 20 exceptions · Kupiec p = 0.98 · independence p = 0.015 |

Filtered HS rescales standardised residuals `z_s = u_s/σ_s` to today's volatility: it carries the
empirical tail *shape* into the current volatility *level*, which is why it fixes both the count and
most of the clustering.
