"""Build the files the public demo serves (demo_bundle/, not in git).

Everything comes from real runs on real TLC data; nothing is invented for the page:

- the served model + its 10th/90th percentile models (copied from artifacts/)
- zones.json      NYC taxi zones with enough January 2025 pickups to be worth offering
- routes.json     median recorded distance per pickup -> dropoff pair (January 2025), so a
                  visitor only picks two zones; pairs with too few trips are left out
- model_card.json what the model is, how it was trained and how accurate it was
- drift.json      PSI per feature, Nov 2024 / Dec 2024 / Feb 2025 against January 2025
- monitoring.json February 2025 replayed day by day: MAE per day and the alert line

    uv run python -m src.prepare_model          # (TRAIN_RANGES=1) model + range models first
    uv run python -m src.demo_bundle            # then this; downloads Nov, Dec and Feb once
"""

from __future__ import annotations

import base64
import json
import shutil
from datetime import date
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

from src import data, drift, features, model_io, monitor, web_model

BUNDLE_DIR = data.PROJECT_ROOT / "demo_bundle"
ZONES_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"
MIN_ZONE_PICKUPS = 200  # zones with fewer January pickups are not offered in the picker
MIN_ROUTE_TRIPS = 10  # a route's distance is the median of at least this many real trips
DRIFT_MONTHS = [(2024, 11), (2024, 12), (2025, 2)]


def zone_lookup() -> pd.DataFrame:
    path = data.DATA_DIR / "taxi_zone_lookup.csv"
    if not path.exists():
        data.DATA_DIR.mkdir(exist_ok=True)
        urlretrieve(ZONES_URL, path)
    return pd.read_csv(path)


def zones(trips: pd.DataFrame, lookup: pd.DataFrame, min_pickups: int = MIN_ZONE_PICKUPS) -> list[dict]:
    counts = trips["PULocationID"].value_counts()
    keep = lookup[lookup["LocationID"].isin(counts[counts >= min_pickups].index)]
    keep = keep[~keep["Borough"].isin(["Unknown", "N/A"]) & keep["Zone"].notna()]
    return [
        {"id": int(r.LocationID), "zone": str(r.Zone), "borough": str(r.Borough),
         "pickups": int(counts[r.LocationID])}
        for r in keep.sort_values(["Borough", "Zone"]).itertuples()
    ]


def routes(trips: pd.DataFrame, zone_ids: set[int], min_trips: int = MIN_ROUTE_TRIPS) -> dict[str, list]:
    """{"PU-DO": [miles, trips]} for every pair of offered zones.

    A route with at least min_trips January trips gets its median distance and trip count. Every
    other pair gets the shortest chain of such routes (either direction) and trips = 0, which the
    page shows as an estimated distance. Checked on 20% of recorded routes held out: median error
    0.43 miles (11%), 90% of them within 28%.
    """
    t = trips[trips["PULocationID"].isin(zone_ids) & trips["DOLocationID"].isin(zone_ids)]
    g = t.groupby(["PULocationID", "DOLocationID"])["trip_distance"].agg(["median", "size"])
    g = g[g["size"] >= min_trips]
    out = {f"{pu}-{do}": [round(float(m), 2), int(n)] for (pu, do), (m, n) in g.iterrows()}
    ids = sorted(zone_ids)
    dist = shortest_paths(ids, [(pu, do, float(m)) for (pu, do), (m, _) in g.iterrows()])
    for i, pu in enumerate(ids):
        for j, do in enumerate(ids):
            if i != j and f"{pu}-{do}" not in out and np.isfinite(dist[i, j]):
                out[f"{pu}-{do}"] = [round(float(dist[i, j]), 2), 0]
    return out


def shortest_paths(ids: list[int], edges: list[tuple[int, int, float]]) -> np.ndarray:
    """All-pairs shortest distance over recorded routes, treated as two-way (Floyd-Warshall)."""
    ix = {z: i for i, z in enumerate(ids)}
    d = np.full((len(ids), len(ids)), np.inf)
    np.fill_diagonal(d, 0)
    for pu, do, miles in edges:
        if pu != do and miles > 0:
            i, j = ix[pu], ix[do]
            d[i, j] = d[j, i] = min(d[i, j], miles)
    for k in range(len(ids)):
        d = np.minimum(d, d[:, k:k + 1] + d[k:k + 1, :])
    return d


def model_card(meta: dict, n_clean: int, feb_mae: float, ranges: bool) -> dict:
    return {
        "name": "NYC Yellow Taxi trip duration",
        "model": "scikit-learn HistGradientBoostingRegressor",
        "ranges": "10th / 90th percentile models (quantile loss)" if ranges else None,
        "features": features.FEATURES,
        "trained_on": "January 2025 NYC TLC Yellow Taxi trips (80% split)",
        "train_rows": meta.get("train_rows"),
        "clean_trips_january": n_clean,
        "validation": {"month": "2025-01 (20% held out)", "mae_minutes": round(meta["mae"], 3),
                       "rmse_minutes": round(meta["rmse"], 3)},
        "out_of_time": {"month": "2025-02", "mae_minutes": round(feb_mae, 3)},
        "built": date.today().isoformat(),
    }


def build(out: Path = BUNDLE_DIR) -> Path:
    model_path = Path(model_io.DEFAULT_MODEL_PATH)
    model, meta = model_io.load(model_path), model_io.load_metadata(model_path)
    if "mae" not in meta:
        raise SystemExit("artifacts/model.json has no validation MAE: run src.prepare_model first")
    out.mkdir(parents=True, exist_ok=True)

    shutil.copy2(model_path, out / "model.skops")
    shutil.copy2(model_path.with_suffix(".json"), out / "model.json")
    ranges = all(model_io.quantile_path(n, model_path).exists() for n in ("low", "high"))
    for name in ("low", "high") if ranges else ():
        shutil.copy2(model_io.quantile_path(name, model_path), model_io.quantile_path(name, out / "model.skops"))
    write_web_model(model_path, out, ranges)

    jan = data.clean(data.load(data.download(2025, 1)), year=2025, month=1)
    zone_list = zones(jan, zone_lookup())
    route_map = routes(jan, {z["id"] for z in zone_list})
    (out / "zones.json").write_text(json.dumps(zone_list), encoding="utf-8")
    (out / "routes.json").write_text(json.dumps(route_map, separators=(",", ":")), encoding="utf-8")
    print(f"{len(zone_list)} zones, {len(route_map)} routes")

    ref = drift.frame(2025, 1)
    months = [{"month": f"{y}-{m:02d}", **drift.report(ref, drift.frame(y, m))} for y, m in DRIFT_MONTHS]
    (out / "drift.json").write_text(json.dumps({
        "reference": "2025-01", "watch": drift.WATCH, "retrain": drift.RETRAIN, "months": months}, indent=1),
        encoding="utf-8")
    print("drift:", [(m["month"], m["max_psi"], m["status"]) for m in months])

    feb = data.clean(data.load(data.download(2025, 2)), year=2025, month=2)
    pred = model.predict(features.build_features(feb))
    feb_mae = float(np.mean(np.abs(pred - feb[data.TARGET].to_numpy())))
    daily = monitor.daily_report(feb["tpep_pickup_datetime"], feb[data.TARGET], pred, float(meta["mae"]))
    (out / "monitoring.json").write_text(json.dumps({
        "reference_mae": round(float(meta["mae"]), 3),
        "threshold": round(float(meta["mae"]) * monitor.ALERT_FACTOR, 3),
        "alert_factor": monitor.ALERT_FACTOR,
        "month_mae": round(feb_mae, 3),
        "days": [{"day": str(d), "trips": int(r.trips), "mae": float(r.mae), "bias": float(r.bias),
                  "alert": bool(r.alert)} for d, r in daily.iterrows()],
    }, indent=1), encoding="utf-8")

    card = model_card(meta, len(jan), feb_mae, ranges)
    (out / "model_card.json").write_text(json.dumps(card, indent=1), encoding="utf-8")
    print(f"February MAE {feb_mae:.3f} (January validation {meta['mae']:.3f}); wrote {out}")
    return out


def write_web_model(model_path: Path, out: Path, ranges: bool) -> None:
    """models.b64 + models.json: the same trees for the in-browser demo (src/web_model.py).
    Base64 text, not a .bin: Hugging Face moves binary files to its CDN behind a redirect, which the
    page's same-origin policy would block; text files are served from the Space itself."""
    models = {"mid": model_io.load(model_path)}
    if ranges:
        models |= {name: model_io.load(model_io.quantile_path(name, model_path)) for name in ("low", "high")}
    blob, manifest = web_model.export(models)
    (out / "models.b64").write_text(base64.b64encode(blob).decode("ascii"), encoding="ascii")
    (out / "models.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"web model: {len(blob) / 1e6:.1f} MB, {list(models)}")


if __name__ == "__main__":
    build()
