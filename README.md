# Cross-Sectional Equity Alpha Pipeline (PyTorch)

End-to-end quantitative equity research pipeline implementing leak-free cross-sectional feature engineering, a regularized PyTorch MLP (`LayerNorm` + `SiLU` + `HuberLoss`), and a dollar-neutral long-short backtester with turnover and transaction-cost modeling.

## Pipeline Architecture
1. `src/data_pipeline.py` — Downloads adjusted OHLCV data via `yfinance` and stores columnar Parquet files.
2. `src/features.py` — Computes backward-looking momentum, volatility, mean-reversion, and relative-volume signals normalized daily via cross-sectional rank (`[-0.5, 0.5]`).
3. `src/model.py` — Trains `CrossSectionalAlphaNet` on a strict chronological split (Train: 2018–2022, Val: 2023, Out-of-Sample Test: 2024–2026).
4. `src/backtest.py` — Evaluates out-of-sample Spearman Rank IC, ICIR, Net Sharpe Ratio (5 bps cost), Max Drawdown, and generates `assets/oos_tearsheet.png`.

## V1 Baseline Results (2024–2026 OOS)
![OOS Tearsheet](assets/oos_tearsheet.png)