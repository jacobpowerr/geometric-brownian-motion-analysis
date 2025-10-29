import numpy as np
import pandas as pd
import yfinance as yf
import viz_gbm as viz

# ---------- 0) Data ----------
def load_prices(tickers, period="3y", interval="1d"):
    px = yf.download(tickers, period=period, interval=interval)["Close"].ffill()
    # ensure DataFrame even for single ticker
    if isinstance(px, pd.Series):
        px = px.to_frame()
        px.columns = [tickers] if isinstance(tickers, str) else tickers
    return px

# ---------- 1) Calibration ----------
def calibrate(px, start, end):
    cal = px.loc[start:end]
    logret = np.log(cal / cal.shift(1)).dropna()
    N = len(logret)
    mu_implied = np.log(cal.iloc[-1] / cal.iloc[0]) / N      # Series (one μ per ticker)
    sigma_daily = logret.std()                                # Series (one σ per ticker)
    return cal, logret, mu_implied, sigma_daily

# ---------- 2) Single-asset GBM ----------
def simulate_gbm_single(S0, mu, sigma, T=126, n_paths=5000, seed=0):
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((T, n_paths))
    drift = (mu - 0.5 * sigma**2)
    diff  = sigma
    paths = np.empty((T+1, n_paths))
    paths[0] = S0
    for t in range(T):
        paths[t+1] = paths[t] * np.exp(drift + diff * Z[t])
    return paths  # (T+1, n_paths)

# ---------- 3) Multi-asset GBM with correlations ----------
def simulate_gbm_multi(S0_vec, mu_vec, Sigma_d, T=126, n_paths=5000, seed=0):
    """
    S0_vec: (n_assets,) prices at t0
    mu_vec: (n_assets,) daily μ
    Sigma_d: (n_assets, n_assets) daily covariance of log-returns
    """
    n_assets = len(S0_vec)
    rng = np.random.default_rng(seed)
    # Cholesky of daily covariance (dt=1 day)
    eps = 1e-12
    L = np.linalg.cholesky(Sigma_d + eps * np.eye(n_assets))
    # precompute drift vector (μ - 0.5 * diag(Σ))
    drift = mu_vec - 0.5 * np.diag(Sigma_d)

    paths = np.empty((T+1, n_assets, n_paths))
    paths[0] = S0_vec[:, None]
    for t in range(T):
        Z = rng.standard_normal((n_assets, n_paths))      # independent normals
        shocks = L @ Z                                    # correlated shocks
        # log step = drift + shocks  (dt=1 → no extra scaling)
        paths[t+1] = paths[t] * np.exp(drift[:, None] + shocks)
    return paths  # (T+1, n_assets, n_paths)

# ---------- 4) Evaluation helpers ----------
def actual_window(px, start, T):
    """Return actual future prices of length T starting from 'start' (exclusive)."""
    fut = px.loc[start:].iloc[:T]
    return fut

def summarize_single(paths, actual, S0):
    q05 = np.percentile(paths, 5, axis=1)
    q50 = np.percentile(paths, 50, axis=1)
    q95 = np.percentile(paths, 95, axis=1)
    inside = (q05[-1] <= actual[-1] <= q95[-1])
    sim_lr = np.diff(np.log(paths), axis=0)
    sim_sigma = sim_lr.std()
    return {
        "sim_median_T_over_S0": float(q50[-1]/S0),
        "sim_5pct_over_S0": float(q05[-1]/S0),
        "sim_95pct_over_S0": float(q95[-1]/S0),
        "actual_T_over_S0": float(actual[-1]/S0),
        "actual_in_band": bool(inside),
        "sigma_simulated": float(sim_sigma),
    }

# ---------- 5) Driver: run all tickers without copy-paste ----------
def run_all(tickers, cal_start="2022-06-01", cal_end="2022-12-01",
            eval_start="2022-12-02", T=126, n_paths=5000, seed=42):
    px = load_prices(tickers)
    cal, logret, mu_imp, sigma_d = calibrate(px, cal_start, cal_end)
    fut = actual_window(px, eval_start, T)
    Sigma_d = logret.cov().values

    # single-asset (independent) summaries
    rows = []
    for i, tk in enumerate(cal.columns):
        S0 = float(cal[tk].iloc[-1])
        mu = float(mu_imp[tk])
        sig = float(sigma_d[tk])
        paths = simulate_gbm_single(S0, mu, sig, T=T, n_paths=n_paths, seed=seed+i)
        actual = fut[tk].to_numpy()
        row = {
            "ticker": tk,
            "mu_implied": mu,
            "sigma_calib": sig,
            **summarize_single(paths, actual, S0)
        }
        rows.append(row)
    indep_summary = pd.DataFrame(rows).set_index("ticker")

    # multi-asset correlated portfolio (equal-weight) summary
    S0_vec = cal.iloc[-1].to_numpy()
    mu_vec = mu_imp.values
    paths_multi = simulate_gbm_multi(S0_vec, mu_vec, Sigma_d, T=T, n_paths=n_paths, seed=seed+999)
    # normalize by S0 for portfolio
    w = np.ones(len(tickers))/len(tickers)
    normed = paths_multi / S0_vec[None, :, None]
    port_paths = (normed * w[None, :, None]).sum(axis=1)  # (T+1, n_paths)
    actual_port = (fut / cal.iloc[-1]).mul(w, axis=1).sum(axis=1).to_numpy()

    q = np.percentile(port_paths, [5,50,95], axis=1)
    port_summary = {
        "sim_port_median": float(q[1, -1]),
        "sim_port_5pct": float(q[0, -1]),
        "sim_port_95pct": float(q[2, -1]),
        "actual_port_T": float(actual_port[-1]),
        "actual_in_band": bool(q[0, -1] <= actual_port[-1] <= q[2, -1]),
    }

    return indep_summary, port_summary, port_paths, actual_port

tickers = ["AAPL", "AMZN", "TSLA", "JPM", "XOM"]
indep_summary, port_summary, port_paths, actual_port = run_all(tickers)
print(indep_summary.round(4))
print(port_summary)

viz.plot_portfolio_bands(port_paths, actual_port)