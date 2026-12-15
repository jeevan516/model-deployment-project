import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import demo
from app.main import app
from src import demo_bundle

ROOT = Path(__file__).resolve().parents[1]
client = TestClient(app)


@pytest.fixture
def bundle(tmp_path, monkeypatch, tiny_model_path):
    files = {
        "zones.json": [{"id": 132, "zone": "JFK Airport", "borough": "Queens", "pickups": 9000},
                       {"id": 230, "zone": "Times Sq/Theatre District", "borough": "Manhattan", "pickups": 8000}],
        "routes.json": {"132-230": [17.4, 812]},
        "model_card.json": {"model": "scikit-learn HistGradientBoostingRegressor", "train_rows": 2671267,
                            "validation": {"mae_minutes": 2.48}, "out_of_time": {"mae_minutes": 2.6}},
        "drift.json": {"reference": "2025-01", "watch": 0.1, "retrain": 0.25,
                       "months": [{"month": "2025-02", "psi": {"trip_distance": 0.01}, "max_psi": 0.01,
                                   "status": "stable"}]},
        "monitoring.json": {"reference_mae": 2.48, "threshold": 2.976, "month_mae": 2.6,
                            "days": [{"day": "2025-02-01", "trips": 10, "mae": 2.4, "bias": -0.1, "alert": False}]},
    }
    for name, body in files.items():
        (tmp_path / name).write_text(json.dumps(body))
    monkeypatch.setenv("DEMO_BUNDLE", str(tmp_path))
    demo.clear_cache()
    yield tmp_path
    demo.clear_cache()


def test_page_is_served_with_a_strict_policy(bundle):
    r = client.get("/")
    assert r.status_code == 200 and "Taxi" in r.text
    csp = r.headers["content-security-policy"]
    assert "default-src 'self'" in csp and "script-src 'self'" in csp
    for asset in ("app.js", "style.css", "favicon.svg"):
        assert client.get(f"/{asset}").status_code == 200


def test_existing_api_still_wins_over_the_page(bundle):
    assert client.get("/health").json()["status"] == "ok"


def test_route_prediction_uses_the_recorded_distance(bundle):
    r = client.post("/api/predict/route", json={"pickup": 132, "dropoff": 230,
                                                "pickup_datetime": "2025-01-10T17:00:00"})
    assert r.status_code == 200
    body = r.json()
    assert body["miles"] == 17.4 and body["trips_on_route"] == 812
    assert 1 < body["duration_minutes"] < 100


def test_unknown_route_is_a_clear_404(bundle):
    r = client.post("/api/predict/route", json={"pickup": 230, "dropoff": 132,
                                                "pickup_datetime": "2025-01-10T17:00:00"})
    assert r.status_code == 404 and "No distance is known" in r.json()["detail"]
    assert client.get("/api/distance", params={"pickup": 132, "dropoff": 230}).json()["miles"] == 17.4


def test_bad_input_is_rejected(bundle):
    assert client.post("/api/predict/route", json={"pickup": 999, "dropoff": 230,
                                                   "pickup_datetime": "2025-01-10T17:00:00"}).status_code == 422


def test_health_data_and_zones(bundle):
    assert client.get("/api/ready").json()["ready"] is True
    assert [z["id"] for z in client.get("/api/zones").json()] == [132, 230]
    m = client.get("/api/monitoring").json()
    assert m["drift"]["months"][0]["status"] == "stable" and m["daily"]["threshold"] == 2.976
    assert client.get("/api/model").json()["train_rows"] == 2671267


def test_missing_bundle_is_a_503(tmp_path, monkeypatch):
    monkeypatch.setenv("DEMO_BUNDLE", str(tmp_path / "nothing"))
    demo.clear_cache()
    assert client.get("/api/zones").status_code == 503
    demo.clear_cache()


def test_rate_limiter_per_client_and_in_total():
    lim = demo._Limiter(per_client=2, total=3)
    assert lim.allow("a", 0) and lim.allow("a", 1) and not lim.allow("a", 2)
    assert lim.allow("b", 2) and not lim.allow("c", 3)  # total of 3 reached
    assert lim.allow("a", 62)  # the window moved on


def test_route_and_zone_tables():
    trips = pd.DataFrame({"PULocationID": [1, 1, 1, 2, 2, 3], "DOLocationID": [2, 2, 2, 1, 3, 1],
                          "trip_distance": [1.0, 2.0, 3.0, 5.0, 4.0, 9.0]})
    lookup = pd.DataFrame({"LocationID": [1, 2, 3], "Borough": ["Manhattan", "Queens", "Unknown"],
                           "Zone": ["A", "B", "C"]})
    zs = demo_bundle.zones(trips, lookup, min_pickups=2)
    assert [z["id"] for z in zs] == [1, 2]  # zone 3: too few pickups and an unknown borough
    # 2 -> 1 has only one trip, so it gets the recorded 1 -> 2 distance as an estimate (0 trips)
    assert demo_bundle.routes(trips, {1, 2}, min_trips=3) == {"1-2": [2.0, 3], "2-1": [2.0, 0]}


def test_unrecorded_pairs_get_the_shortest_chain_of_recorded_routes():
    trips = pd.DataFrame({"PULocationID": [1] * 3 + [2] * 3 + [1] * 3, "DOLocationID": [2] * 3 + [3] * 3 + [1] * 3,
                          "trip_distance": [2.0] * 3 + [3.0] * 3 + [0.5] * 3})
    r = demo_bundle.routes(trips, {1, 2, 3}, min_trips=3)
    assert r["1-2"] == [2.0, 3] and r["2-3"] == [3.0, 3] and r["1-1"] == [0.5, 3]
    assert r["1-3"] == [5.0, 0] and r["3-1"] == [5.0, 0] and r["3-2"] == [3.0, 0]
    assert "2-2" not in r  # never a 0-mile estimate for a same-zone trip


def test_serving_does_not_import_mlflow():
    code = "import sys, app.main; print('mlflow' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_page_data_files_are_served_from_the_bundle(bundle):
    assert client.get("/data/routes.json").json() == {"132-230": [17.4, 812]}
    assert client.get("/model.js").status_code == 200


def test_only_listed_data_files_are_served(bundle):
    (bundle / "model.skops").write_bytes(b"x")
    assert client.get("/data/model.skops").status_code == 404
    assert client.get("/data/..%2F.env").status_code == 404
