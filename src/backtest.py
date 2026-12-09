from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def run_backtest(
    pred_path: str = "data/oos_predictions.parquet",
    top_k: int = 3,
    tcost_bps: float = 5.0,
) -> None:
    df = pd.read_parquet(pred_path)

    # 1. Daily Spearman Rank Information Coefficient (IC)
    def daily_rank_ic(group: pd.DataFrame) -> float:
        return group["alpha_pred"].corr(group["target_1d"], method="spearman")

    ic_series = df.groupby(level="Date").apply(daily_rank_ic).dropna()
    mean_ic = ic_series.mean()
    icir = mean_ic / ic_series.std() if ic_series.std() > 0 else 0.0

    # 2. Cross-sectional Long Top-K / Short Bottom-K dollar-neutral weights
    pred_wide = df["alpha_pred"].unstack("Ticker")
    ret_wide = df["target_1d"].unstack("Ticker")

    ranks = pred_wide.rank(axis=1, ascending=False)
    n_assets = pred_wide.shape[1]

    long_weights = (ranks <= top_k).astype(float) / top_k
    short_weights = (ranks > (n_assets - top_k)).astype(float) / top_k
    weights = long_weights - short_weights  # Gross exposure = 2.0, Net = 0.0

    # Turnover & transaction cost drag (bps applied to daily weight changes)
    turnover = weights.diff().abs().sum(axis=1).fillna(0.0)
    cost = turnover * (tcost_bps / 10_000.0)

    port_ret = (weights * ret_wide).sum(axis=1) - cost
    bench_ret = ret_wide.mean(axis=1)  # Equal-weight universe benchmark

    # 3. Annualized Performance Metrics (252 trading days)
    ann_ret = port_ret.mean() * 252
    ann_vol = port_ret.std() * np.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0

    cum_port = (1 + port_ret).cumprod()
    max_dd = (cum_port / cum_port.cummax() - 1).min()

    print("=== Out-of-Sample Backtest (2024–2026) ===")
    print(f"Mean Daily Rank IC : {mean_ic:.4f}")
    print(f"ICIR               : {icir:.4f}")
    print(f"Annualized Return  : {ann_ret:.2%}")
    print(f"Annualized Vol     : {ann_vol:.2%}")
    print(f"Net Sharpe Ratio   : {sharpe:.2f}")
    print(f"Max Drawdown       : {max_dd:.2%}")
    print(f"Avg Daily Turnover : {turnover.mean():.2f}x")

    # 4. Save 2-panel tearsheet chart for GitHub README
    Path("assets").mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})

    axes[0].plot(cum_port.index, cum_port.values, label=f"PyTorch Long-Short Top/Bottom {top_k} (Net {tcost_bps:.0f} bps)", linewidth=2)
    axes[0].plot((1 + bench_ret).cumprod().index, (1 + bench_ret).cumprod().values, label="Equal-Weight Universe", linestyle="--", alpha=0.75)
    axes[0].set_ylabel("Cumulative Growth ($1)")
    axes[0].set_title(f"Out-of-Sample Cross-Sectional Alpha (Sharpe: {sharpe:.2f} | Mean Rank IC: {mean_ic:.4f})")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    rolling_ic = ic_series.rolling(63).mean()
    axes[1].plot(rolling_ic.index, rolling_ic.values, color="tab:orange", label="63-Day Rolling Rank IC")
    axes[1].axhline(0.0, color="black", linewidth=0.8, linestyle=":")
    axes[1].set_ylabel("Rolling IC")
    axes[1].set_xlabel("Date")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("assets/oos_tearsheet.png", dpi=150)
    print("Saved tearsheet chart to assets/oos_tearsheet.png")


if __name__ == "__main__":
    run_backtest()