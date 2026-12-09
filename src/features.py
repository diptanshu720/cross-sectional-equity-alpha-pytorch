import pandas as pd


def build_features(parquet_path: str = "data/raw_ohlcv.parquet") -> pd.DataFrame:
    df = pd.read_parquet(parquet_path)

    close = df["Close"]
    volume = df["Volume"]

    # 1. Backward-looking momentum & volatility signals (strictly past data)
    ret_1d = close.pct_change(1)
    ret_5d = close.pct_change(5)
    ret_21d = close.pct_change(21)
    vol_21d = ret_1d.rolling(21).std()

    # Mean-reversion: distance from 20-day moving average
    ma_20 = close.rolling(20).mean()
    dist_ma20 = (close - ma_20) / ma_20

    # Relative volume surge
    vol_ratio = volume / volume.rolling(20).mean()

    # 2. Forward target: NEXT-day return (shifted -1 so row t predicts t -> t+1)
    target_1d = close.pct_change(1).shift(-1)

    features = {
        "ret_1d": ret_1d,
        "ret_5d": ret_5d,
        "ret_21d": ret_21d,
        "vol_21d": vol_21d,
        "dist_ma20": dist_ma20,
        "vol_ratio": vol_ratio,
        "target_1d": target_1d,
    }

    # Stack into a long panel: MultiIndex (Date, Ticker)
    panel = pd.concat(features, axis=1).stack(future_stack=True)
    panel.index.names = ["Date", "Ticker"]

    # 3. Cross-sectional rank normalization per day in [-0.5, 0.5]
    feature_cols = ["ret_1d", "ret_5d", "ret_21d", "vol_21d", "dist_ma20", "vol_ratio"]
    for col in feature_cols:
        panel[col] = panel.groupby(level="Date")[col].rank(pct=True) - 0.5

    # Cross-sectional excess return target (stock return minus universe mean that day)
    panel["target_cs"] = panel["target_1d"] - panel.groupby(level="Date")["target_1d"].transform("mean")

    panel = panel.dropna()
    panel.to_parquet("data/features_panel.parquet")
    print(f"Saved clean feature panel: {panel.shape} rows/cols")
    return panel


if __name__ == "__main__":
    build_features()