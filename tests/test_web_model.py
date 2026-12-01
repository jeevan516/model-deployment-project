"""The browser demo must give the same minutes as the Python model (src/web_model.py, app/static/model.js)."""

import json
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

from src import model_io, web_model
from src.features import FEATURES

from tests.test_demo import ROOT


def _data(n, seed):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "PULocationID": rng.integers(1, 266, n), "DOLocationID": rng.integers(1, 266, n),
        "trip_distance": np.round(rng.uniform(0.2, 20, n), 2), "pickup_hour": rng.integers(0, 24, n),
        "pickup_weekday": rng.integers(0, 7, n),
    })[FEATURES]
    y = 3 + 3 * X["trip_distance"] + 2 * (X["pickup_hour"].between(15, 19)) + rng.normal(0, 1, n)
    return X, y


@pytest.fixture(scope="module")
def models():
    X, y = _data(3000, 0)
    fit = lambda **kw: HistGradientBoostingRegressor(max_iter=40, random_state=0, **kw).fit(X, y)  # noqa: E731
    return {"mid": fit(), "low": fit(loss="quantile", quantile=0.1), "high": fit(loss="quantile", quantile=0.9)}


def test_exported_trees_match_sklearn(models):
    blob, manifest = web_model.export(models)
    X, _ = _data(2000, 1)
    for name, est in models.items():
        np.testing.assert_allclose(web_model.predict(blob, manifest, name, X.to_numpy()), est.predict(X),
                                   rtol=0, atol=1e-9)


def test_blocks_are_aligned_for_float64_views(models):
    _, manifest = web_model.export(models)
    assert all(m["offset"] % 8 == 0 for m in manifest["models"].values())
    assert manifest["features"] == FEATURES


def test_other_model_types_are_refused():
    X, y = _data(200, 0)
    with pytest.raises(AttributeError):
        web_model.export({"mid": RandomForestRegressor(n_estimators=2).fit(X, y)})


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_browser_code_matches_sklearn(models, tmp_path):
    blob, manifest = web_model.export(models)
    (tmp_path / "models.bin").write_bytes(blob)
    (tmp_path / "models.json").write_text(json.dumps(manifest))
    X, _ = _data(500, 2)
    (tmp_path / "rows.json").write_text(json.dumps(X.to_numpy().tolist()))
    script = f"""
import {{ readFileSync }} from "node:fs";
import {{ loadModels, estimate }} from "{(ROOT / 'app' / 'static' / 'model.js').as_uri()}";
const buf = readFileSync({json.dumps(str(tmp_path / 'models.bin'))});
const bundle = loadModels(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength),
                          JSON.parse(readFileSync({json.dumps(str(tmp_path / 'models.json'))}, "utf8")));
const rows = JSON.parse(readFileSync({json.dumps(str(tmp_path / 'rows.json'))}, "utf8"));
console.log(JSON.stringify(rows.map((x) => estimate(bundle, x))));
"""
    out = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, check=True)
    got = json.loads(out.stdout)
    mid = models["mid"].predict(X)
    np.testing.assert_allclose([g["mid"] for g in got], mid, rtol=0, atol=1e-9)
    np.testing.assert_allclose([g["low"] for g in got], np.minimum(models["low"].predict(X), mid), rtol=0, atol=1e-9)
    np.testing.assert_allclose([g["high"] for g in got], np.maximum(models["high"].predict(X), mid), rtol=0, atol=1e-9)


@pytest.mark.skipif(not (ROOT / "artifacts" / "model.skops").exists(), reason="no trained model in artifacts/")
def test_real_model_round_trips():
    est = model_io.load(ROOT / "artifacts" / "model.skops")
    blob, manifest = web_model.export({"mid": est})
    X, _ = _data(1000, 3)
    np.testing.assert_allclose(web_model.predict(blob, manifest, "mid", X.to_numpy()), est.predict(X),
                               rtol=0, atol=1e-9)


def test_bundle_writes_base64_text_that_decodes_to_the_same_trees(models, tmp_path):
    import base64

    from src import demo_bundle

    path = model_io.save(models["mid"], tmp_path / "model.skops")
    demo_bundle.write_web_model(path, tmp_path, ranges=False)
    blob = base64.b64decode((tmp_path / "models.b64").read_text(encoding="ascii"))
    manifest = json.loads((tmp_path / "models.json").read_text())
    X, _ = _data(300, 4)
    np.testing.assert_allclose(web_model.predict(blob, manifest, "mid", X.to_numpy()), models["mid"].predict(X),
                               rtol=0, atol=1e-9)
