// Walks the exported HistGradientBoosting trees (src/web_model.py) in the browser.
// Same comparisons and the same float64 sums as sklearn, so the numbers match the Python model.

export function loadModels(buffer, manifest) {
  const models = {};
  for (const [name, m] of Object.entries(manifest.models)) {
    const n = m.nodes, t = m.trees;
    let at = m.offset;
    const value = new Float64Array(buffer, at, n); at += 8 * n;
    const start = new Uint32Array(buffer, at, t + 1); at += 4 * (t + 1);
    const feat = new Uint8Array(buffer, at, n); at += n;
    const left = new Uint8Array(buffer, at, n); at += n;
    const right = new Uint8Array(buffer, at, n);
    models[name] = { baseline: m.baseline, trees: t, value, start, feat, left, right };
  }
  return { features: manifest.features, leaf: manifest.leaf, models };
}

// x: feature values in manifest.features order
export function predictOne(bundle, name, x) {
  const { baseline, trees, value, start, feat, left, right } = bundle.models[name];
  const LEAF = bundle.leaf;
  let sum = baseline;
  for (let i = 0; i < trees; i++) {
    const s = start[i];
    let node = 0;
    while (feat[s + node] !== LEAF) {
      const g = s + node;
      node = x[feat[g]] <= value[g] ? left[g] : right[g];
    }
    sum += value[s + node];
  }
  return sum;
}

// Mirrors app/main.py _predict: the range always contains the point estimate.
export function estimate(bundle, x) {
  const mid = predictOne(bundle, "mid", x);
  if (!bundle.models.low || !bundle.models.high) return { mid, low: null, high: null };
  return {
    mid,
    low: Math.min(predictOne(bundle, "low", x), mid),
    high: Math.max(predictOne(bundle, "high", x), mid),
  };
}
