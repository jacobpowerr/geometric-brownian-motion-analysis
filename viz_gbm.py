# viz_gbm.py
import numpy as np
import matplotlib.pyplot as plt

# ---------- Helpers ----------
def percentiles_over_time(paths, pcts=(5, 50, 95), axis=1):
    return np.percentile(paths, pcts, axis=axis)

def to_log_returns(price_paths, axis=0):
    return np.diff(np.log(price_paths), axis=axis)

# ---------- 1) Single-Asset Simulation Bands ----------
def plot_single_asset_bands(paths, actual_prices, S0=None, title="Single Asset: Sim Bands vs Actual"):
    """
    paths: (T+1, n_paths) simulated prices
    actual_prices: (T,) actual future prices (same horizon as paths[1:])
    S0: starting price; if given, also plots normalized actual for clarity
    """
    q = percentiles_over_time(paths, pcts=(5, 50, 95), axis=1)
    T = paths.shape[0] - 1

    plt.figure(figsize=(8,5))
    # median
    plt.plot(q[1], label="Median simulated")
    # band
    t = np.arange(T+1)
    plt.fill_between(t, q[0], q[2], alpha=0.3, label="5–95% band")
    # actual
    if S0 is not None:
        # plot on the same price scale as sims
        actual_on_sim_scale = np.concatenate([[S0], actual_prices])
        plt.plot(actual_on_sim_scale, label="Actual")
    else:
        # still plot, but prepend first value for length match
        actual_on_sim_scale = np.concatenate([[actual_prices[0]], actual_prices])
        plt.plot(actual_on_sim_scale, label="Actual")

    plt.title(title)
    plt.xlabel("Days")
    plt.ylabel("Price")
    plt.legend()
    plt.grid(True)
    plt.show()

# ---------- 2) Portfolio Simulation Bands ----------
def plot_portfolio_bands(port_paths, actual_port, title="Portfolio: Sim Bands vs Actual"):
    """
    port_paths: (T+1, n_paths) normalized portfolio (e.g., value / start)
    actual_port: (T+1,) normalized portfolio (value / start), same length
    """
    q = percentiles_over_time(port_paths, pcts=(5, 50, 95), axis=1)
    t = np.arange(port_paths.shape[0])

    plt.figure(figsize=(8,5))
    plt.plot(q[1], label="Median simulated portfolio")
    plt.fill_between(t, q[0], q[2], alpha=0.3, label="5–95% range")
    plt.plot(actual_port, label="Actual portfolio")
    plt.title(title)
    plt.xlabel("Days")
    plt.ylabel("Value (relative to start)")
    plt.legend()
    plt.grid(True)
    plt.show()

# ---------- 3) Histogram of Final Outcomes ----------
def plot_final_outcome_hist(paths, actual_final_over_S0, S0=None, bins=50, title="Distribution of Final Outcomes"):
    """
    paths: (T+1, n_paths)
    actual_final_over_S0: float, actual_T / S0 (normalize outside or pass S0 to normalize here)
    """
    final_over_S0 = paths[-1] / paths[0]  # normalize by start inside
    plt.figure(figsize=(8,5))
    plt.hist(final_over_S0, bins=bins, edgecolor="black")
    plt.axvline(actual_final_over_S0, linestyle="--", label="Actual final / S0")
    plt.title(title)
    plt.xlabel("Final / Start")
    plt.ylabel("Frequency")
    plt.legend()
    plt.grid(True)
    plt.show()

# ---------- 4) Drift vs Volatility Scatter ----------
def plot_drift_vol_scatter(mu_series, sigma_series, realized_diff_series=None, title="Drift vs Volatility"):
    """
    mu_series: array-like of per-asset μ (same units as you simulate, e.g., daily)
    sigma_series: array-like of per-asset σ (daily)
    realized_diff_series: optional array-like, e.g., (actual_T/S0 - median_sim_T/S0) to annotate insights
    """
    mu = np.asarray(mu_series)
    sig = np.asarray(sigma_series)

    plt.figure(figsize=(6,5))
    plt.scatter(mu, sig)
    for i, (x, y) in enumerate(zip(mu, sig)):
        plt.annotate(str(i), (x, y))

    plt.title(title)
    plt.xlabel("μ (drift)")
    plt.ylabel("σ (volatility)")
    plt.grid(True)
    plt.show()

    if realized_diff_series is not None:
        realized_diff = np.asarray(realized_diff_series)
        plt.figure(figsize=(6,5))
        plt.scatter(sig, realized_diff)
        for i, (x, y) in enumerate(zip(sig, realized_diff)):
            plt.annotate(str(i), (x, y))
        plt.title("Volatility vs (Actual − Median Sim) final ratio")
        plt.xlabel("σ (volatility)")
        plt.ylabel("Actual_T/S0 − MedianSim_T/S0")
        plt.grid(True)
        plt.show()

# ---------- 5) QQ-Plot (Sim vs Actual Log-Returns) ----------
def plot_qq_sim_vs_actual(sim_log_returns, actual_log_returns, title="QQ Plot: Simulated vs Actual Log-Returns"):
    """
    sim_log_returns: 1D array of simulated log-returns (flatten across paths & time if needed)
    actual_log_returns: 1D array of actual log-returns
    """
    sim_sorted = np.sort(sim_log_returns)
    act_sorted = np.sort(actual_log_returns)
    n = min(len(sim_sorted), len(act_sorted))
    sim_q = sim_sorted[:n]
    act_q = act_sorted[:n]

    plt.figure(figsize=(6,6))
    plt.scatter(sim_q, act_q, s=10)
    # 45-degree reference
    lo = min(sim_q.min(), act_q.min())
    hi = max(sim_q.max(), act_q.max())
    plt.plot([lo, hi], [lo, hi])
    plt.title(title)
    plt.xlabel("Simulated quantiles")
    plt.ylabel("Actual quantiles")
    plt.grid(True)
    plt.show()

# ---------- 6) Rolling Volatility (Actual) vs Constant Model σ ----------
def plot_rolling_vol(actual_prices, window=30, model_sigma=None, title="Rolling Volatility vs Model σ"):
    """
    actual_prices: 1D array of actual prices
    window: rolling window (in steps matching your data frequency)
    model_sigma: constant σ from GBM (same units as the returns volatility you compute here)
    """
    lr = np.diff(np.log(actual_prices))
    if len(lr) < window:
        raise ValueError("Not enough data for the rolling window.")
    rolling = np.array([lr[i-window+1:i+1].std(ddof=0) for i in range(window-1, len(lr))])

    t = np.arange(window-1, len(lr))
    plt.figure(figsize=(8,4))
    plt.plot(t, rolling, label=f"Rolling σ ({window})")
    if model_sigma is not None:
        plt.axhline(model_sigma, linestyle="--", label="Model σ")
    plt.title(title)
    plt.xlabel("Time index (days)")
    plt.ylabel("σ (std of log-returns)")
    plt.legend()
    plt.grid(True)
    plt.show()

# ---------- 7) Cumulative Error (Median Sim vs Actual) ----------
def plot_cumulative_error(paths, actual_prices, title="Cumulative Error: Median Sim vs Actual"):
    """
    paths: (T+1, n_paths)
    actual_prices: (T,) actual future prices
    """
    q = percentiles_over_time(paths, pcts=(50,), axis=1)[0]
    # Align lengths: q has T+1, actual has T (future), prepend S0 to actual
    actual_aligned = np.concatenate([[q[0]], actual_prices])
    error = np.abs(q - actual_aligned)

    plt.figure(figsize=(8,4))
    plt.plot(error, label="|MedianSim - Actual|")
    plt.title(title)
    plt.xlabel("Days")
    plt.ylabel("Absolute error (price units)")
    plt.legend()
    plt.grid(True)
    plt.show()
