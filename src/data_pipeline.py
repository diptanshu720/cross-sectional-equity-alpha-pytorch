from pathlib import Path
import yfinance as yf

TICKERS = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN",
    "META", "TSLA", "JPM", "V", "UNH",
]

def download_ohlcv(
    tickers: list[str],
    start: str = "2018-01-01",
    end: str = "2026-12-01",
) -> None:
    Path("data").mkdir(exist_ok=True)
    df = yf.download(tickers, start=start, end=end, auto_adjust=True)
    df.to_parquet("data/raw_ohlcv.parquet")
    print(f"Saved {df.shape} rows/cols to data/raw_ohlcv.parquet")

if __name__ == "__main__":
    download_ohlcv(TICKERS) 