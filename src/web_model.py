"""Export the HistGradientBoosting models as flat tree tables the browser can walk (app/static/model.js).

The free Hugging Face tier only hosts static pages, so the demo predicts in the visitor's browser:
no server, no ONNX runtime, just the trees. Layout of models.bin, one block per model, each
block starting on an 8-byte boundary (offsets in models.json). The page receives it base64
encoded as models.b64 (src/demo_bundle.py):

    value  float64[nodes]   split threshold for an inner node, prediction for a leaf
    start  uint32[trees+1]  first node of each tree
    feat   uint8[nodes]     feature index, LEAF for a leaf
    left   uint8[nodes]     child indexes, local to the tree (trees have at most 255 nodes)
    right  uint8[nodes]

A row goes left when x <= threshold, like sklearn. Leaves are summed in tree order onto the
baseline in float64, the same arithmetic as sklearn, so the browser gets the same number.
"""

from __future__ import annotations

import numpy as np

from src.features import FEATURES

LEAF = 255


def _block(est) -> tuple[bytes, dict]:
    if getattr(est, "is_categorical_", None) is not None and np.any(est.is_categorical_):
        raise ValueError("categorical splits are not supported by the web export")
    if est.n_trees_per_iteration_ != 1:
        raise ValueError("only single-output regressors are supported")
    trees = [it[0].nodes for it in est._predictors]
    if max(len(t) for t in trees) > LEAF:
        raise ValueError("a tree has more than 255 nodes; widen the child index type")
    nodes = np.concatenate(trees)
    leaf = nodes["is_leaf"].astype(bool)
    value = np.where(leaf, nodes["value"], nodes["num_threshold"]).astype("<f8")
    start = np.cumsum([0] + [len(t) for t in trees]).astype("<u4")
    feat = np.where(leaf, LEAF, nodes["feature_idx"]).astype("u1")
    left = np.where(leaf, 0, nodes["left"]).astype("u1")
    right = np.where(leaf, 0, nodes["right"]).astype("u1")
    meta = {"baseline": float(np.ravel(est._baseline_prediction)[0]), "trees": len(trees), "nodes": len(nodes)}
    return b"".join(a.tobytes() for a in (value, start, feat, left, right)), meta


def export(models: dict) -> tuple[bytes, dict]:
    """models: name -> fitted HistGradientBoostingRegressor. Returns (models.bin, manifest)."""
    blob, manifest = b"", {"features": FEATURES, "leaf": LEAF, "models": {}}
    for name, est in models.items():
        data, meta = _block(est)
        manifest["models"][name] = {**meta, "offset": len(blob)}
        blob += data + b"\0" * (-len(data) % 8)
    return blob, manifest


def predict(blob: bytes, manifest: dict, name: str, X: np.ndarray) -> np.ndarray:
    """Reference walk over the exported tables (what model.js does), used by the tests."""
    m = manifest["models"][name]
    n, t, off = m["nodes"], m["trees"], m["offset"]
    value = np.frombuffer(blob, "<f8", n, off)
    start = np.frombuffer(blob, "<u4", t + 1, off + 8 * n)
    feat, left, right = (np.frombuffer(blob, "u1", n, off + 8 * n + 4 * (t + 1) + k * n) for k in range(3))
    X = np.asarray(X, dtype="float64")
    out = np.full(len(X), m["baseline"])
    for i in range(t):
        s = int(start[i])
        node = np.zeros(len(X), dtype=np.int64)
        active = feat[s + node] != LEAF
        while active.any():
            g = s + node[active]
            go_left = X[active, feat[g]] <= value[g]
            node[active] = np.where(go_left, left[g], right[g])
            active = feat[s + node] != LEAF
        out += value[s + node]
    return out
