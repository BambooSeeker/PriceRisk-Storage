"""Build REP-04 scheduled net exports from author-matched ENTSO-E products."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "rep_04" / "entsoe" / "scheduled_exchanges"
OUTPUT = ROOT / "data" / "processed" / "rep_04" / "entsoe_scheduled_net_exports.parquet"
COMPONENT_OUTPUT = ROOT / "data" / "interim" / "rep_04" / "entsoe_scheduled_exchange_components.parquet"
AUDIT = ROOT / "results" / "rep_04" / "entsoe_scheduled_net_exports_audit.json"
START = pd.Timestamp("2018-01-01T00:00:00Z")
END_EXCLUSIVE = pd.Timestamp("2024-01-01T00:00:00Z")
INDEX = pd.date_range(START, END_EXCLUSIVE, freq="h", inclusive="left")
GERMAN_SPLIT = pd.Timestamp("2018-09-30T21:00:00Z")
NEIGHBOURS = {
    "FR": ("BE", "CH", "DE_STITCHED", "ES", "GB", "IT_NORD"),
    "ES": ("FR", "PT"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_direction(market: str, neighbour: str, direction: str) -> tuple[pd.Series, list[Path], int]:
    paths = sorted((RAW / market / neighbour / direction).glob("*.parquet"))
    if not paths:
        return pd.Series(index=INDEX, dtype=float), [], 0
    frames = []
    ignored_intrahour = 0
    for path in paths:
        frame = pd.read_parquet(path)
        if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
            raise ValueError(f"{path}: expected timezone-aware DatetimeIndex")
        if frame.shape[1] != 1:
            raise ValueError(f"{path}: expected one exchange value column")
        frame = frame.copy()
        frame.index = frame.index.tz_convert("UTC")
        ignored_intrahour += int(((frame.index.minute != 0) | (frame.index.second != 0)).sum())
        frames.append(pd.to_numeric(frame.iloc[:, 0], errors="coerce"))
    series = pd.concat(frames).sort_index()
    duplicate = series.index.duplicated(keep=False)
    if duplicate.any():
        conflicts = series[duplicate].groupby(level=0).nunique(dropna=False)
        if conflicts.gt(1).any():
            raise ValueError(f"{market}/{neighbour}/{direction}: conflicting duplicate timestamps")
        series = series[~series.index.duplicated(keep="first")]
    # The author joins the native series to an hourly UTC index. Exact hourly
    # timestamps are retained; extra 15/30-minute points are not averaged.
    return series.reindex(INDEX), paths, ignored_intrahour


def read_component(market: str, neighbour: str, direction: str) -> tuple[pd.Series, dict[str, object]]:
    if neighbour != "DE_STITCHED":
        values, paths, ignored = read_direction(market, neighbour, direction)
        return values, {
            "source_neighbours": [neighbour],
            "source_files": [{"path": str(p.relative_to(ROOT)), "sha256": sha256(p)} for p in paths],
            "ignored_intrahour_points": ignored,
        }
    old, old_paths, old_ignored = read_direction(market, "DE_AT_LU", direction)
    new, new_paths, new_ignored = read_direction(market, "DE_LU", direction)
    stitched = old.where(old.index < GERMAN_SPLIT).combine_first(new.where(new.index >= GERMAN_SPLIT))
    paths = old_paths + new_paths
    return stitched, {
        "source_neighbours": ["DE_AT_LU", "DE_LU"],
        "source_files": [{"path": str(p.relative_to(ROOT)), "sha256": sha256(p)} for p in paths],
        "ignored_intrahour_points": old_ignored + new_ignored,
        "split_utc": GERMAN_SPLIT.isoformat(),
    }


def missing_ranges(mask: pd.Series) -> list[dict[str, object]]:
    missing = mask.index[mask]
    if len(missing) == 0:
        return []
    groups = missing.to_series().diff().ne(pd.Timedelta(hours=1)).cumsum()
    return [{"start": p.iloc[0].isoformat(), "end": p.iloc[-1].isoformat(), "hours": int(len(p))} for _, p in missing.to_series().groupby(groups)]


def main() -> int:
    components = pd.DataFrame(index=INDEX)
    source_records: list[dict[str, object]] = []
    outputs = pd.DataFrame(index=INDEX)
    outputs.index.name = "timestamp"
    coverage: dict[str, object] = {}
    for market, neighbours in NEIGHBOURS.items():
        net_columns = []
        for neighbour in neighbours:
            export, export_meta = read_component(market, neighbour, "export")
            imported, import_meta = read_component(market, neighbour, "import")
            column = f"{market}->{neighbour}"
            components[column] = export - imported
            net_columns.append(column)
            source_records.append({"market": market, "neighbour": neighbour, "direction": "export", **export_meta})
            source_records.append({"market": market, "neighbour": neighbour, "direction": "import", **import_meta})
        complete = components[net_columns].notna().all(axis=1)
        # A market total is observed only when every border component is
        # observed.  pandas' default skipna=True would silently turn a partial
        # border total into a seemingly complete feature.
        author_sum = components[net_columns].sum(axis=1, min_count=len(net_columns))
        feature = f"net_export_{market}"
        outputs[feature] = author_sum
        coverage[feature] = {
            "observed_author_sum_hours": int(author_sum.notna().sum()),
            "complete_component_hours": int(complete.sum()),
            "incomplete_component_hours": int((~complete).sum()),
            "incomplete_component_ranges": missing_ranges(~complete),
            "components": net_columns,
        }

    COMPONENT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT.parent.mkdir(parents=True, exist_ok=True)
    components.index.name = "timestamp"
    components.to_parquet(COMPONENT_OUTPUT)
    outputs.to_parquet(OUTPUT)
    report = {
        "experiment_id": "REP-04",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "paper_evidence": "SCM/notebooks/01_get_data.ipynb cell 19",
        "query_semantics": "query_scheduled_exchanges(dayahead=False); physical flow is excluded",
        "transformation": "native timestamps converted to UTC and left-joined to hourly index; net border = export - import; aggregate is retained only when every author border component is observed",
        "warning": "incomplete-component hours are NA in the processed feature and must not be described as fully observed",
        "rows": int(len(outputs)),
        "columns": list(outputs.columns),
        "coverage": coverage,
        "sources": source_records,
        "component_output": str(COMPONENT_OUTPUT.relative_to(ROOT)),
        "component_output_sha256": sha256(COMPONENT_OUTPUT),
        "output": str(OUTPUT.relative_to(ROOT)),
        "output_sha256": sha256(OUTPUT),
    }
    AUDIT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": report["output"], "rows": report["rows"], "coverage": coverage, "output_sha256": report["output_sha256"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
