"""Run Schreyer-structured linear SCM, GBT and Shapley Flow on verified data."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import Parallel, delayed
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed/rep_04"
OUT = ROOT / "experiments/MECH-03-graph-shap-attribution/results/schreyer_subgraph_20260918"
AUTHOR_GRAPH = (
    ROOT / "external/schreyer-v0.1.0/"
    "ulrich-oberhofer-Understanding-the-European-energy-crisis-through-structural-causal-models-04bb8bb/"
    "SCM/notebooks/scripts/causal_graphs.py"
)
SEED = 20260918


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def indexed_parquet(name: str) -> pd.DataFrame:
    frame = pd.read_parquet(DATA / name)
    if "timestamp_utc" in frame:
        frame = frame.set_index(pd.to_datetime(frame.pop("timestamp_utc"), utc=True))
    else:
        frame.index = pd.to_datetime(frame.index, utc=True)
    frame.index.name = "timestamp_utc"
    return frame


def build_panel() -> pd.DataFrame:
    files = [
        "author_calendar_hourly.parquet",
        "entsoe_day_ahead_forecasts.parquet",
        "entsoe_market_features.parquet",
        "entsoe_hydro_storage_hourly.parquet",
        "entsoe_scheduled_net_exports.parquet",
        "era5_author_box_hourly.parquet",
        "hubeau_river_hourly.parquet",
        "mibgas_features.parquet",
        "rte_nuclear_availability_fr.parquet",
        "world_bank_carbon_price.parquet",
    ]
    frames = [indexed_parquet(name) for name in files]
    panel = pd.concat(frames, axis=1)
    panel = panel.loc[:, ~panel.columns.duplicated()].copy()
    panel["nuclear_avail_rte_FR"] = panel["nuclear_avail"]
    return panel


def author_edges() -> dict[str, list[tuple[str, str]]]:
    spec = importlib.util.spec_from_file_location("schreyer_graphs", AUTHOR_GRAPH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return {"FR": list(module.GRAPH_FR3["edges"]), "ES": list(module.GRAPH_ES3["edges"])}


def verified_subgraph(
    panel: pd.DataFrame, market: str, edges: list[tuple[str, str]]
) -> tuple[pd.DataFrame, list[tuple[str, str]], list[str]]:
    target = f"price_da_{market}"
    available = set(panel.columns)
    retained = [(a, b) for a, b in edges if a in available and b in available]
    graph = nx.DiGraph(retained)
    ancestors = nx.ancestors(graph, target) | {target}
    retained = [(a, b) for a, b in retained if a in ancestors and b in ancestors]
    required = sorted(set(sum(([a, b] for a, b in retained), [])))
    source_nodes = sorted(set(sum(([a, b] for a, b in edges), [])))
    omitted = sorted(set(source_nodes) - set(required))
    frame = panel[required].replace([np.inf, -np.inf], np.nan).dropna()
    return frame, retained, omitted


def split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Match the author's ex-post mechanism evaluation: complete delivery days
    # are assigned as 80/20 blocks, preventing observations from one day from
    # appearing in both mechanism-training and evaluation samples.
    days = pd.Index(frame.index.normalize().unique())
    train_days, test_days = train_test_split(days, test_size=0.2, random_state=21)
    train_mask = frame.index.normalize().isin(train_days)
    test_mask = frame.index.normalize().isin(test_days)
    return frame.loc[train_mask], frame.loc[test_mask]


def fit_node_models(
    frame: pd.DataFrame, edges: list[tuple[str, str]], market: str
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, xgb.XGBRegressor]]:
    train, test = split(frame)
    means, scales = train.mean(), train.std().replace(0.0, 1.0)
    train_z, test_z = (train - means) / scales, (test - means) / scales
    linear_rows, gbt_rows, models = [], [], {}
    graph = nx.DiGraph(edges)
    for node in nx.topological_sort(graph):
        parents = sorted(graph.predecessors(node))
        if not parents:
            continue
        linear = LinearRegression().fit(train_z[parents], train_z[node])
        linear_pred = linear.predict(test_z[parents])
        for parent, coefficient in zip(parents, linear.coef_):
            linear_rows.append({
                "market": market, "parent": parent, "node": node,
                "standardized_coefficient": float(coefficient),
            })
        model = xgb.XGBRegressor(
            objective="reg:squarederror", n_estimators=500, max_depth=5,
            learning_rate=0.04, subsample=0.8, colsample_bytree=0.9,
            reg_lambda=1.0, n_jobs=8, random_state=SEED,
        )
        model.fit(train[parents], train[node])
        prediction = model.predict(test[parents])
        models[node] = model
        gbt_rows.append({
            "market": market, "node": node, "parents": "|".join(parents),
            "train_rows": len(train), "test_rows": len(test),
            "linear_r2": float(r2_score(test_z[node], linear_pred)),
            "gbt_r2": float(r2_score(test[node], prediction)),
            "gbt_mae": float(mean_absolute_error(test[node], prediction)),
        })
    return pd.DataFrame(linear_rows), pd.DataFrame(gbt_rows), models


def explain_background(graph, background: pd.DataFrame, foreground: pd.DataFrame, runs: int):
    from shapflow.flow import GraphExplainer, node_dict2str_dict

    credit = GraphExplainer(
        graph, background, nruns=runs, silent=True
    ).shap_values(foreground)
    return node_dict2str_dict(credit.edge_credit)


def run_shapley_flow(
    frame: pd.DataFrame,
    edges: list[tuple[str, str]],
    market: str,
    target_model: xgb.XGBRegressor,
    backgrounds: int,
    foregrounds: int,
    runs: int,
) -> pd.DataFrame:
    from shapflow.flow import (
        CausalLinks,
        build_feature_graph,
        create_xgboost_f,
    )

    outcome = f"price_da_{market}"
    target = f"{market}_price"
    target_parents = sorted(a for a, b in edges if b == outcome)
    feature_edges = [(a, b) for a, b in edges if b != outcome]
    feature_nodes = sorted(set(sum(([a, b] for a, b in feature_edges), [])) | set(target_parents))
    train, test = split(frame)
    train_x, test_x = train[feature_nodes], test[feature_nodes]

    links = CausalLinks()
    for parent, node in feature_edges:
        links.add_causes_effects(parent, node)
    links.add_causes_effects(
        target_parents, target,
        create_xgboost_f(target_parents, target_model.get_booster()),
    )
    graph = build_feature_graph(
        train_x, causal_links=links, categorical_feature_names=[],
        target_name=target, method="xgboost",
    )
    bg = train_x.sample(n=min(backgrounds, len(train_x)), random_state=SEED)
    fg = test_x.sample(n=min(foregrounds, len(test_x)), random_state=SEED)
    edge_samples: dict[tuple[str, str], list[float]] = {}
    credits = Parallel(n_jobs=min(len(bg), 8), backend="loky")(
        delayed(explain_background)(graph, background.to_frame().T, fg, runs)
        for _, background in bg.iterrows()
    )
    for named in credits:
        for parent, children in named.items():
            for child, values in children.items():
                array = np.asarray(values, float).reshape(-1)
                edge_samples.setdefault((parent, child), []).extend(array.tolist())
    rows = []
    for (parent, child), values in edge_samples.items():
        array = np.asarray(values, float)
        rows.append({
            "market": market, "parent": parent, "node": child,
            "mean_flow": float(array.mean()),
            "mean_absolute_flow": float(np.abs(array).mean()),
            "flow_p05": float(np.quantile(array, 0.05)),
            "flow_p95": float(np.quantile(array, 0.95)),
            "samples": len(array),
        })
    return pd.DataFrame(rows).sort_values("mean_absolute_flow", ascending=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--markets", nargs="+", default=["FR", "ES"])
    parser.add_argument("--with-shapley-flow", action="store_true")
    parser.add_argument("--backgrounds", type=int, default=8)
    parser.add_argument("--foregrounds", type=int, default=8)
    parser.add_argument("--runs", type=int, default=32)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    panel = build_panel()
    graphs = author_edges()
    manifests = {}
    for market in args.markets:
        frame, edges, omitted = verified_subgraph(panel, market, graphs[market])
        if not nx.is_directed_acyclic_graph(nx.DiGraph(edges)):
            raise RuntimeError(f"{market}: retained graph is not acyclic")
        frame.to_parquet(OUT / f"{market}_mechanism_panel.parquet")
        linear, gbt, models = fit_node_models(frame, edges, market)
        linear.to_csv(OUT / f"{market}_linear_scm_edges.csv", index=False)
        gbt.to_csv(OUT / f"{market}_node_mechanism_metrics.csv", index=False)
        target_node = f"price_da_{market}"
        models[target_node].save_model(OUT / f"{market}_price_gbt.json")
        flow_rows = 0
        if args.with_shapley_flow:
            flow = run_shapley_flow(
                frame, edges, market, models[target_node],
                args.backgrounds, args.foregrounds, args.runs,
            )
            flow.to_csv(OUT / f"{market}_shapley_flow_edges.csv", index=False)
            flow_rows = len(flow)
        graph_payload = {"market": market, "nodes": sorted(nx.DiGraph(edges).nodes),
                         "edges": edges, "omitted_author_nodes": omitted}
        graph_path = OUT / f"{market}_graph.json"
        graph_path.write_text(json.dumps(graph_payload, indent=2) + "\n", encoding="utf-8")
        target_metrics = gbt.loc[gbt.node.eq(target_node)].iloc[0].to_dict()
        manifests[market] = {
            "complete_rows": len(frame), "start": frame.index.min().isoformat(),
            "end": frame.index.max().isoformat(), "nodes": len(graph_payload["nodes"]),
            "edges": len(edges), "omitted_author_nodes": omitted,
            "graph_sha256": sha256(graph_path), "target_metrics": target_metrics,
            "shapley_flow_edges": flow_rows,
        }
    manifest = {
        "experiment": "MECH-03 Schreyer verified subgraph",
        "author_graph_source": str(AUTHOR_GRAPH.relative_to(ROOT)),
        "author_graph_sha256": sha256(AUTHOR_GRAPH), "seed": SEED,
        "shapley_flow": args.with_shapley_flow,
        "flow_settings": {"backgrounds": args.backgrounds,
                          "foregrounds": args.foregrounds, "runs": args.runs},
        "markets": manifests,
    }
    (OUT / "MECH-03_schreyer_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, default=str))


if __name__ == "__main__":
    main()
