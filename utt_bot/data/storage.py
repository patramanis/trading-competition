from __future__ import annotations

from pathlib import Path

import pandas as pd
from loguru import logger

from config.settings import ALL_TICKERS


def _empty_price_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume", "Returns"])


def _resolve_base_path(base_path: str | Path) -> Path:
    return Path(base_path).expanduser()


def save_historical(
    data: dict[str, pd.DataFrame],
    base_path: str | Path = "data/historical/",
) -> None:
    output_dir = _resolve_base_path(base_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    for ticker, frame in data.items():
        file_path = output_dir / f"{ticker}_daily.parquet"
        frame.to_parquet(file_path)
        logger.info("Saved {} rows to {}", len(frame), file_path)


def load_historical(
    ticker: str,
    base_path: str | Path = "data/historical/",
) -> pd.DataFrame:
    file_path = _resolve_base_path(base_path) / f"{ticker}_daily.parquet"
    if not file_path.exists():
        raise FileNotFoundError(f"Historical parquet file not found: {file_path}")

    return pd.read_parquet(file_path)


def load_all_historical(
    base_path: str | Path = "data/historical/",
) -> dict[str, pd.DataFrame]:
    output_dir = _resolve_base_path(base_path)
    historical_data: dict[str, pd.DataFrame] = {}

    for ticker in ALL_TICKERS:
        file_path = output_dir / f"{ticker}_daily.parquet"
        if file_path.exists():
            historical_data[ticker] = pd.read_parquet(file_path)
            continue

        logger.warning("Missing historical parquet for {} at {}", ticker, file_path)
        historical_data[ticker] = _empty_price_frame()

    return historical_data