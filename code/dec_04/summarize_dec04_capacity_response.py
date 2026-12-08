"""Summarise the full-year DEC-04 capacity response with block-bootstrap CIs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments/DEC-04-spqc-price-maker-bidding/results"
OUT = RESULTS / "capacity_response_20260918"
CAPACITY_DIRS = {
    120: RESULTS / "full_year_2023_correction_20260918",
    1000: RESULTS / "full_year_1000mw_2023_correction_20260918",
    1500: RESULTS / "full_year_1500mw_2023_correction_20260918",
    2000: RESULTS / "full_year_2000mw_2023_correction_20260918",
    4000: RESULTS / "full_year_4000mw_2023_correction_20260918",
}
SEED = 20260918


def moving_block_means(values: np.ndarray, draws: int = 5000, block: int = 7) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    n = len(values)
    blocks = int(np.ceil(n / block))
    samples = np.empty(draws)
    for draw in range(draws):
        starts = rng.integers(0, n, size=blocks)
        indices = np.concatenate([(start + np.arange(block)) % n for start in starts])[:n]
        samples[draw] = values[indices].mean()
    return samples


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for capacity, directory in CAPACITY_DIRS.items():
        for market in ("FR", "ES"):
            daily = pd.read_csv(directory / f"{market}_daily_metrics.csv")
            pivot = daily.pivot(index="delivery_date", columns="policy", values="profit_eur")
            delta = (pivot.nonlinear_epqc - pivot.price_taker).to_numpy(float)
            linear_delta = (pivot.nonlinear_epqc - pivot.linear_pqc).to_numpy(float)
            boot = moving_block_means(delta)
            rows.append({
                "market": market,
                "power_mw": capacity,
                "days": len(pivot),
                "epqc_profit_eur_day": pivot.nonlinear_epqc.mean(),
                "price_taker_profit_eur_day": pivot.price_taker.mean(),
                "profit_gain_eur_day": delta.mean(),
                "profit_gain_pct": 100.0 * delta.mean() / pivot.price_taker.mean(),
                "profit_gain_ci_low_eur_day": np.quantile(boot, 0.025),
                "profit_gain_ci_high_eur_day": np.quantile(boot, 0.975),
                "epqc_p5_eur_day": pivot.nonlinear_epqc.quantile(0.05),
                "price_taker_p5_eur_day": pivot.price_taker.quantile(0.05),
                "positive_gain_day_share": np.mean(delta > 0.0),
                "nonlinear_minus_linear_eur_day": linear_delta.mean(),
            })
    summary = pd.DataFrame(rows).sort_values(["market", "power_mw"])
    summary.to_csv(OUT / "capacity_response_summary.csv", index=False)
    payload = {
        "experiment": "DEC-04 capacity response",
        "bootstrap": {"method": "circular moving block", "block_days": 7,
                      "draws": 5000, "seed": SEED},
        "rows": summary.to_dict(orient="records"),
    }
    (OUT / "capacity_response_summary.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
