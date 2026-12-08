"""Build the essential FR/ES forecast-to-decision panel without imputation.

The panel is a prospective study view, not a claim of a complete Schreyer
replication. Only ENTSO-E day-ahead forecasts, scheduled exchanges, prices and
known calendar fields are included as essential inputs. All source timestamps
are preserved and a per-market complete-case mask is emitted.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed" / "rep_04"
OUT = PROC / "core_forecast_decision_panel.parquet"
AUDIT = ROOT / "results" / "rep_04" / "core_forecast_decision_panel_audit.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load(name: str) -> pd.DataFrame:
    frame = pd.read_parquet(PROC / name)
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise TypeError(f"{name} must have a DatetimeIndex")
    frame.index = pd.to_datetime(frame.index, utc=True)
    return frame


def build() -> tuple[pd.DataFrame, dict[str, object]]:
    market = load("entsoe_market_features.parquet")
    forecasts = load("entsoe_day_ahead_forecasts.parquet")
    exchange = load("entsoe_scheduled_net_exports.parquet")
    calendar = load("author_calendar_hourly.parquet")

    essential = [
        "price_da_FR", "price_da_ES", "load_da_FR", "load_da_ES",
        "solar_da_FR", "solar_da_ES", "wind_da_FR", "wind_da_ES",
        "net_export_FR", "net_export_ES", "isworkingday_FR",
        "isworkingday_ES", "hour_sin", "hour_cos", "day_of_year_sin",
        "day_of_year_cos", "year",
    ]
    optional_spatial = ["rl_BE", "rl_PT", "rl_DE_LU", "rl_IT_NORD"]
    frame = pd.concat(
        [market[["price_da_FR", "price_da_ES"]],
         forecasts[essential[2:8] + optional_spatial],
         exchange[["net_export_FR", "net_export_ES"]],
         calendar],
        axis=1,
        join="inner",
    ).sort_index()

    for zone in ("FR", "ES"):
        frame[f"residual_load_forecast_{zone}"] = (
            frame[f"load_da_{zone}"]
            - frame[f"solar_da_{zone}"]
            - frame[f"wind_da_{zone}"]
        )
        required = [
            f"price_da_{zone}", f"load_da_{zone}", f"solar_da_{zone}",
            f"wind_da_{zone}", f"net_export_{zone}", "isworkingday_" + zone,
            "hour_sin", "hour_cos", "day_of_year_sin", "day_of_year_cos",
            "year",
        ]
        frame[f"core_complete_{zone}"] = frame[required].notna().all(axis=1)

    frame.insert(0, "timestamp_utc", frame.index)
    frame.insert(1, "market_scope", "FR_ES")
    audit = {
        "experiment_id": "REP-04",
        "view": "core_forecast_decision_panel",
        "semantics": "prospective day-ahead core; no imputation or realized-value substitution",
        "start_utc": frame.index.min().isoformat(),
        "end_utc": frame.index.max().isoformat(),
        "rows": int(len(frame)),
        "columns": list(frame.columns),
        "essential_fields": essential,
        "optional_spatial_fields": optional_spatial,
        "coverage": {
            zone: {
                "complete_rows": int(frame[f"core_complete_{zone}"].sum()),
                "incomplete_rows": int((~frame[f"core_complete_{zone}"]).sum()),
                "missing_by_field": {
                    col: int(frame[col].isna().sum())
                    for col in [
                        f"price_da_{zone}", f"load_da_{zone}",
                        f"solar_da_{zone}", f"wind_da_{zone}",
                        f"net_export_{zone}", f"residual_load_forecast_{zone}",
                    ]
                },
            }
            for zone in ("FR", "ES")
        },
        "source_assets": {
            name: {"path": str(PROC / name), "sha256": sha256(PROC / name)}
            for name in [
                "entsoe_market_features.parquet",
                "entsoe_day_ahead_forecasts.parquet",
                "entsoe_scheduled_net_exports.parquet",
                "author_calendar_hourly.parquet",
            ]
        },
        "status": "core_view_materialized; exact_rep04_still_partial",
    }
    return frame, audit


def main() -> None:
    frame, audit = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(OUT, index=False)
    audit["output_path"] = str(OUT)
    audit["output_sha256"] = sha256(OUT)
    AUDIT.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
