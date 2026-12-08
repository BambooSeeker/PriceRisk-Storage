"""Shared local-market delivery-day sample construction."""

from __future__ import annotations

import numpy as np
import pandas as pd


MARKET_TIMEZONES = {"FR": "Europe/Paris", "ES": "Europe/Madrid"}
MAX_HORIZON = 25


def delivery_timestamps(delivery_date: str | pd.Timestamp, market: str) -> pd.DatetimeIndex:
    timezone = MARKET_TIMEZONES[market]
    date = pd.Timestamp(delivery_date).date()
    start = pd.Timestamp(date, tz=timezone)
    end = pd.Timestamp(date + pd.Timedelta(days=1), tz=timezone)
    return pd.date_range(start, end, freq="h", inclusive="left").tz_convert("UTC")


def make_market_day_samples(
    frame: pd.DataFrame,
    market: str,
    covariates: list[str],
    start_date: str = "2018-01-01",
    end_date: str = "2023-12-31",
    lookback: int = 168,
) -> list[tuple[pd.Timestamp, np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DatetimeIndex]]:
    indexed = frame.copy()
    indexed["timestamp_utc"] = pd.to_datetime(indexed["timestamp_utc"], utc=True)
    indexed = indexed.sort_values("timestamp_utc").set_index("timestamp_utc")
    target_column = f"price_da_{market}"
    samples = []
    for day in pd.date_range(start_date, end_date, freq="D"):
        target_index = delivery_timestamps(day, market)
        history_index = pd.date_range(
            target_index[0] - pd.Timedelta(hours=lookback),
            periods=lookback,
            freq="h",
            tz="UTC",
        )
        if not target_index.isin(indexed.index).all() or not history_index.isin(indexed.index).all():
            continue
        historical_price = indexed[target_column].reindex(history_index).to_numpy(float)
        historical_covariates = indexed[covariates].reindex(history_index).to_numpy(float)
        future_covariates = indexed[covariates].reindex(target_index).to_numpy(float)
        target = indexed[target_column].reindex(target_index).to_numpy(float)
        values = np.r_[
            historical_price, historical_covariates.ravel(),
            future_covariates.ravel(), target,
        ]
        if np.isfinite(values).all():
            samples.append((
                day, historical_price, historical_covariates,
                future_covariates, target, target_index,
            ))
    return samples


def pad_delivery_values(values: np.ndarray, fill: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values)
    if values.shape[0] > MAX_HORIZON:
        raise ValueError("delivery horizon exceeds 25 periods")
    output = np.full((MAX_HORIZON, *values.shape[1:]), fill, dtype=values.dtype)
    output[: values.shape[0]] = values
    mask = np.zeros(MAX_HORIZON, dtype=bool)
    mask[: values.shape[0]] = True
    return output, mask
