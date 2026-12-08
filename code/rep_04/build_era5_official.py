"""Build REP-04 hourly weather features from validated official CDS ERA5 files."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "era5_rep04"
PROCESSED = ROOT / "data" / "processed" / "rep_04"
AUDIT = ROOT / "results" / "rep_04" / "era5_official_feature_audit.json"
REGIONS = ("FR", "ES")
QUARTERS = ("Q1", "Q2", "Q3", "Q4")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def spatial_mean(dataset: xr.Dataset, variable: str) -> pd.Series:
    latitude = "latitude" if "latitude" in dataset.coords else "lat"
    longitude = "longitude" if "longitude" in dataset.coords else "lon"
    time_name = "valid_time" if "valid_time" in dataset.coords else "time"
    values = dataset[variable].mean(dim=(latitude, longitude), skipna=False)
    index = pd.DatetimeIndex(dataset[time_name].values, tz="UTC", name="timestamp")
    return pd.Series(values.values, index=index, name=variable)


def build(start_year: int, end_year: int) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    region_frames: dict[str, list[pd.DataFrame]] = {region: [] for region in REGIONS}
    sources: list[dict[str, object]] = []
    for region in REGIONS:
        for year in range(start_year, end_year + 1):
            for quarter in QUARTERS:
                instant_path = RAW / region / f"era5_{region}_{year}_{quarter}_instant.nc"
                radiation_path = RAW / region / f"era5_{region}_{year}_{quarter}_radiation.nc"
                if not instant_path.exists() or not radiation_path.exists():
                    raise FileNotFoundError(f"missing ERA5 pair: {region} {year} {quarter}")
                with xr.open_dataset(instant_path) as instant, xr.open_dataset(radiation_path) as radiation:
                    t2m = spatial_mean(instant, "t2m")
                    u100 = spatial_mean(instant, "u100")
                    v100 = spatial_mean(instant, "v100")
                    ssrd = spatial_mean(radiation, "ssrd")
                frame = pd.concat([t2m, u100, v100, ssrd], axis=1)
                frame.columns = [
                    f"air_temp_era5_{region}",
                    f"wind_u_100m_{region}",
                    f"wind_v_100m_{region}",
                    f"ssrd_{region}",
                ]
                frame[f"air_temp_era5_{region}"] -= 273.15
                frame[f"wind_speed_100m_{region}"] = np.hypot(
                    frame[f"wind_u_100m_{region}"], frame[f"wind_v_100m_{region}"]
                )
                region_frames[region].append(frame)
                for path in (instant_path, radiation_path):
                    sources.append(
                        {
                            "path": str(path.relative_to(ROOT)),
                            "bytes": path.stat().st_size,
                            "sha256": sha256(path),
                        }
                    )

    combined_regions = [pd.concat(region_frames[region]).sort_index() for region in REGIONS]
    output = pd.concat(combined_regions, axis=1).sort_index()
    expected = pd.date_range(
        f"{start_year}-01-01", f"{end_year + 1}-01-01", freq="h", inclusive="left", tz="UTC"
    )
    expected.name = "timestamp"
    if not output.index.equals(expected):
        missing = expected.difference(output.index)
        extra = output.index.difference(expected)
        raise RuntimeError(f"non-continuous UTC index: missing={len(missing)}, extra={len(extra)}")
    if output.index.has_duplicates:
        raise RuntimeError("duplicate timestamps in final ERA5 feature table")
    return output, sources


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-year", type=int, default=2018)
    parser.add_argument("--end-year", type=int, default=2023)
    args = parser.parse_args()
    output, sources = build(args.start_year, args.end_year)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    target = PROCESSED / "era5_author_box_hourly.parquet"
    output.to_parquet(target)
    audit = {
        "experiment_id": "REP-04",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source": "Copernicus CDS reanalysis-era5-single-levels",
        "paper_transformation": {
            "temperature": "unweighted rectangular grid-cell mean of t2m; Kelvin converted to degC",
            "wind": "unweighted rectangular grid-cell means of u100 and v100; hypot(mean_u100, mean_v100)",
            "ssrd": "unweighted rectangular grid-cell mean; retained in source J/m2",
        },
        "output": {
            "path": str(target.relative_to(ROOT)),
            "bytes": target.stat().st_size,
            "sha256": sha256(target),
            "rows": len(output),
            "columns": list(output.columns),
            "first_utc": output.index[0].isoformat(),
            "last_utc": output.index[-1].isoformat(),
            "duplicate_timestamps": int(output.index.duplicated().sum()),
            "missing_by_column": {
                column: int(count) for column, count in output.isna().sum().items()
            },
        },
        "raw_files": sources,
    }
    AUDIT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit["output"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
