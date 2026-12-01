// Taxi Trip Time demo. Fully static: zones, routes and model-health data are JSON files in data/,
// and the model runs in the browser (model.js walks the exported trees). No server, no third parties.
import { loadModels, estimate } from "./model.js";

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const fmt = (n, d = 2) => Number(n).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
const int = (n) => Number(n).toLocaleString("en-US");
const DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];
const hourLabel = (h) => (h === 0 ? "12 am" : h < 12 ? `${h} am` : h === 12 ? "12 pm" : `${h - 12} pm`);
const round2 = (n) => Math.round(n * 100) / 100;
let zoneById = new Map();
let routes = null;
let models = null;

async function get(file, as = "json") {
  const r = await fetch(`data/${file}`);
  if (!r.ok) throw new Error(`HTTP ${r.status} for ${file}`);
  return as === "json" ? r.json() : r.text();
}

// models.b64 is base64 text so the host serves it from this origin (hosts move binary files to a CDN)
function fromBase64(text) {
  const raw = atob(text.trim());
  const bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  return bytes.buffer;
}

/* ---------- tabs ---------- */
const tabs = [...document.querySelectorAll(".tab")];
function show(name, focus = false) {
  if (!tabs.some((t) => t.dataset.tab === name)) name = "predict";
  for (const t of tabs) {
    const on = t.dataset.tab === name;
    t.setAttribute("aria-selected", String(on));
    t.tabIndex = on ? 0 : -1;
    $(t.dataset.tab).hidden = !on;
    if (on && focus) t.focus();
  }
  if (name === "health") loadHealth();
  if (location.hash.slice(1) !== name) history.replaceState(null, "", `#${name}`);
  // the hash matches the panel id, so the browser would scroll it under the sticky header
  window.scrollTo(0, 0);
}
tabs.forEach((t, i) => {
  t.addEventListener("click", () => show(t.dataset.tab));
  t.addEventListener("keydown", (e) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (step) show(tabs[(i + step + tabs.length) % tabs.length].dataset.tab, true);
  });
});
window.addEventListener("hashchange", () => show(location.hash.slice(1)));

/* ---------- status ---------- */
function setStatus(kind, text) {
  const el = $("api-status");
  el.className = `status ${kind}`;
  el.lastElementChild.textContent = text;
}
async function loadModel() {
  setStatus("wait", "loading the model…");
  try {
    const [manifest, b64, routeMap] = await Promise.all([get("models.json"), get("models.b64", "text"), get("routes.json")]);
    models = loadModels(fromBase64(b64), manifest);
    routes = routeMap;
    setStatus("ok", "model ready · runs in your browser");
    return true;
  } catch {
    setStatus("down", "model unavailable");
    return false;
  }
}

/* ---------- predict ---------- */
function fillZones(zones) {
  zoneById = new Map(zones.map((z) => [z.id, z]));
  const byBorough = {};
  for (const z of zones) (byBorough[z.borough] ||= []).push(z);
  const html = ['<option value="">Choose a zone</option>'];
  for (const [borough, list] of Object.entries(byBorough)) {
    html.push(`<optgroup label="${esc(borough)}">`);
    for (const z of list) html.push(`<option value="${z.id}">${esc(z.zone)}</option>`);
    html.push("</optgroup>");
  }
  $("pickup").innerHTML = $("dropoff").innerHTML = html.join("");
}

function showError(text) {
  $("placeholder").hidden = true;
  $("answer").hidden = true;
  $("error").hidden = false;
  $("error").textContent = text;
}

function predict() {
  const pickup = Number($("pickup").value), dropoff = Number($("dropoff").value);
  if (!pickup || !dropoff) return showError("Choose a pickup and a dropoff zone.");
  if (!models) return showError("The model is still loading. Please try again in a moment.");
  const day = Number($("day").value), hour = Number($("hour").value);  // day: Monday = 0, like pandas
  const found = routes[`${pickup}-${dropoff}`];
  if (!found) return showError("No distance is known for this pair of zones. Try another route, for example one of the examples.");
  const [miles, trips] = found;
  // feature order: src/features.py FEATURES
  const p = estimate(models, [pickup, dropoff, miles, hour, day]);
  const a = zoneById.get(pickup), b = zoneById.get(dropoff);
  $("route-name").textContent = `${a.zone} → ${b.zone} · ${DAYS[day]} ${hourLabel(hour)}`;
  $("minutes").textContent = Math.round(round2(p.mid));
  $("range").textContent = p.low != null
    ? `Usually ${Math.round(round2(p.low))}–${Math.round(round2(p.high))} minutes (8 in 10 trips)`
    : "";
  // trips = 0: too few direct trips, so src/demo_bundle.py chained recorded routes to estimate the distance
  $("miles").textContent = trips ? `${fmt(miles, 1)} miles` : `about ${fmt(miles, 1)} miles (estimated)`;
  $("trips").textContent = trips ? `${int(trips)} January trips on this route`
    : "Few direct trips; distance from connecting routes";
  $("placeholder").hidden = true;
  $("error").hidden = true;
  $("answer").hidden = false;
}

$("hour").innerHTML = Array.from({ length: 24 }, (_, h) => `<option value="${h}"${h === 17 ? " selected" : ""}>${hourLabel(h)}</option>`).join("");
$("trip").addEventListener("submit", (e) => { e.preventDefault(); predict(); });
document.querySelectorAll("[data-ex]").forEach((b) => b.addEventListener("click", () => {
  const [pu, dof, day, hour] = b.dataset.ex.split(",").map(Number);
  if (!zoneById.has(pu) || !zoneById.has(dof)) return showError("That example zone is not available right now.");
  $("pickup").value = pu; $("dropoff").value = dof; $("day").value = day; $("hour").value = hour;
  predict();
}));

/* ---------- charts (inline SVG) ---------- */
const tip = $("tip");
function showTip(html, x, y) {
  tip.innerHTML = html;
  tip.hidden = false;
  const r = tip.getBoundingClientRect();
  tip.style.left = `${Math.min(window.innerWidth - r.width - 8, Math.max(8, x + 14))}px`;
  tip.style.top = `${Math.max(8, y - r.height - 12)}px`;
}
const hideTip = () => { tip.hidden = true; };
const ICON = {
  good: '<svg viewBox="0 0 16 16" aria-hidden="true"><path fill="currentColor" d="M6.4 11.2 3.2 8l1-1 2.2 2.2 5.4-5.4 1 1z"/></svg>',
  warning: '<svg viewBox="0 0 16 16" aria-hidden="true"><path fill="currentColor" d="M8 1.5 15 14H1zm-.7 4.5v4h1.4V6zm0 5v1.4h1.4V11z"/></svg>',
  critical: '<svg viewBox="0 0 16 16" aria-hidden="true"><path fill="currentColor" d="M8 1a7 7 0 1 1 0 14A7 7 0 0 1 8 1zm-.7 3.5v5h1.4v-5zm0 6v1.4h1.4v-1.4z"/></svg>',
};
const badge = (kind, text) => `<span class="badge ${kind}">${ICON[kind]}${esc(text)}</span>`;
const FEATURE = {
  trip_distance: "Trip distance", duration: "Trip duration (target)", PULocationID: "Pickup zone",
  DOLocationID: "Dropoff zone", pickup_hour: "Pickup hour", pickup_weekday: "Weekday",
};
const STATUS = { stable: ["good", "Stable"], watch: ["warning", "Watch"], retrain: ["critical", "Retrain"] };
const MONTH = (m) => new Date(`${m}-01T00:00:00`).toLocaleString("en-US", { month: "short", year: "numeric" });

function driftChart(el, month, watch, retrain) {
  const rows = Object.entries(month.psi).map(([k, v]) => ({ name: FEATURE[k] || k, v })).sort((a, b) => b.v - a.v);
  const W = Math.max(320, el.clientWidth), rowH = 34, top = 22, left = Math.min(170, W * 0.38), right = 48;
  const H = top + rows.length * rowH + 24;
  const max = Math.max(retrain * 1.25, ...rows.map((r) => r.v)) * 1.08;
  const x = (v) => left + (v / max) * (W - left - right);
  const ticks = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1, 1.5, 2].filter((t) => t <= max);
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Drift per feature for ${esc(MONTH(month.month))} against January 2025">`;
  for (const t of ticks) s += `<line class="grid" x1="${x(t)}" x2="${x(t)}" y1="${top - 6}" y2="${H - 22}"/><text x="${x(t)}" y="${H - 6}" text-anchor="middle">${t}</text>`;
  s += `<line class="base" x1="${left}" x2="${left}" y1="${top - 6}" y2="${H - 22}"/>`;
  rows.forEach((r, i) => {
    const y = top + i * rowH, w = Math.max(6, x(r.v) - left);
    s += `<text x="${left - 10}" y="${y + 17}" text-anchor="end">${esc(r.name)}</text>`;
    s += `<path class="bar" d="M${left},${y + 6} h${w - 4} a4,4 0 0 1 4,4 v${rowH - 20} a4,4 0 0 1 -4,4 h-${w - 4} z"/>`;
    if (i === 0) s += `<text class="value-label" x="${left + w + 6}" y="${y + 17}">${fmt(r.v, 3)}</text>`;
    s += `<rect class="hit" x="0" y="${y}" width="${W}" height="${rowH}" data-i="${i}"/>`;
  });
  for (const [v, cls, label] of [[watch, "warning", "watch"], [retrain, "critical", "retrain"]]) {
    s += `<line class="ref ${cls}" x1="${x(v)}" x2="${x(v)}" y1="${top - 10}" y2="${H - 22}"/><text class="reflabel" x="${x(v)}" y="${top - 12}" text-anchor="middle">${label} ${v}</text>`;
  }
  el.innerHTML = `${s}</svg>`;
  el.querySelectorAll(".hit").forEach((h) => {
    const r = rows[Number(h.dataset.i)];
    const st = r.v > retrain ? "retrain" : r.v > watch ? "watch" : "stable";
    h.addEventListener("pointermove", (e) => showTip(`<b>${esc(r.name)}</b>PSI ${fmt(r.v, 3)} · ${STATUS[st][1]}`, e.clientX, e.clientY));
    h.addEventListener("pointerleave", hideTip);
  });
}

function dailyChart(el, daily) {
  const d = daily.days;
  const W = Math.max(320, el.clientWidth), H = 260, left = 44, right = 16, top = 24, bottom = 30;
  const vals = d.map((p) => p.mae);
  const lo = Math.floor(Math.min(...vals, daily.reference_mae) * 2) / 2 - 0.5, hi = Math.ceil(Math.max(...vals, daily.threshold) * 2) / 2 + 0.25;
  const x = (i) => left + (i / (d.length - 1)) * (W - left - right);
  const y = (v) => top + (1 - (v - lo) / (hi - lo)) * (H - top - bottom);
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Daily mean absolute error in February 2025 with the alert line">`;
  for (let t = Math.ceil(lo * 2) / 2; t <= hi; t += 0.5) s += `<line class="grid" x1="${left}" x2="${W - right}" y1="${y(t)}" y2="${y(t)}"/><text x="${left - 8}" y="${y(t) + 4}" text-anchor="end">${fmt(t, 1)}</text>`;
  s += `<line class="base" x1="${left}" x2="${W - right}" y1="${H - bottom}" y2="${H - bottom}"/>`;
  d.forEach((p, i) => { if (i % 7 === 0 || i === d.length - 1) s += `<text x="${x(i)}" y="${H - 10}" text-anchor="middle">${Number(p.day.slice(8))} Feb</text>`; });
  s += `<line class="ref critical" x1="${left}" x2="${W - right}" y1="${y(daily.threshold)}" y2="${y(daily.threshold)}"/>`;
  s += `<text class="reflabel" x="${W - right}" y="${y(daily.threshold) - 6}" text-anchor="end">alert line ${fmt(daily.threshold)} min</text>`;
  s += `<path class="line" d="${d.map((p, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(p.mae).toFixed(1)}`).join("")}"/>`;
  d.forEach((p, i) => { if (p.alert) s += `<circle class="dot alert" cx="${x(i)}" cy="${y(p.mae)}" r="5"/>`; });
  s += `<line class="hover-line" id="hl" x1="0" x2="0" y1="${top}" y2="${H - bottom}" visibility="hidden"/><circle class="dot" id="hd" r="5" visibility="hidden"/>`;
  s += `<rect class="hit" x="${left}" y="${top}" width="${W - left - right}" height="${H - top - bottom}"/>`;
  el.innerHTML = `${s}</svg>`;
  const svg = el.querySelector("svg"), hl = el.querySelector("#hl"), hd = el.querySelector("#hd");
  const hit = el.querySelector(".hit");
  hit.addEventListener("pointermove", (e) => {
    const box = svg.getBoundingClientRect();
    const px = ((e.clientX - box.left) / box.width) * W;
    const i = Math.max(0, Math.min(d.length - 1, Math.round(((px - left) / (W - left - right)) * (d.length - 1))));
    const p = d[i];
    hl.setAttribute("x1", x(i)); hl.setAttribute("x2", x(i)); hl.setAttribute("visibility", "visible");
    hd.setAttribute("cx", x(i)); hd.setAttribute("cy", y(p.mae)); hd.setAttribute("visibility", "visible");
    hd.setAttribute("class", `dot${p.alert ? " alert" : ""}`);
    const date = new Date(`${p.day}T00:00:00`).toLocaleDateString("en-US", { weekday: "short", day: "numeric", month: "short" });
    showTip(`<b>${esc(date)}</b>Error ${fmt(p.mae)} min · ${int(p.trips)} trips${p.alert ? "<br>Above the alert line" : ""}`, e.clientX, e.clientY);
  });
  hit.addEventListener("pointerleave", () => { hideTip(); hl.setAttribute("visibility", "hidden"); hd.setAttribute("visibility", "hidden"); });
}

/* ---------- model health ---------- */
let health = null, healthLoading = false, driftMonth = null;

function renderDrift() {
  const d = health.monitoring.drift;
  const m = d.months.find((x) => x.month === driftMonth) || d.months[d.months.length - 1];
  const [kind, label] = STATUS[m.status];
  $("drift-verdict").innerHTML = `${badge(kind, label)} <span>${esc(MONTH(m.month))}: largest drift ${fmt(m.max_psi, 3)}</span>`;
  driftChart($("drift-chart"), m, d.watch, d.retrain);
  $("drift-table").innerHTML = `<table><thead><tr><th>Feature</th>${d.months.map((x) => `<th class="num">${esc(MONTH(x.month))}</th>`).join("")}</tr></thead><tbody>${
    Object.keys(d.months[0].psi).map((k) => `<tr><td>${esc(FEATURE[k] || k)}</td>${d.months.map((x) => `<td class="num">${fmt(x.psi[k], 3)}</td>`).join("")}</tr>`).join("")
  }</tbody></table>`;
}

function renderHealth() {
  const card = health.model, daily = health.monitoring.daily, d = health.monitoring.drift;
  const alerts = daily.days.filter((p) => p.alert);
  $("tiles").innerHTML = [
    ["Error on held-out January", `${fmt(card.validation.mae_minutes)} min`, "mean absolute error, 20% of January"],
    ["Error on unseen February", `${fmt(card.out_of_time.mae_minutes)} min`, `${int(daily.days.reduce((a, p) => a + p.trips, 0))} real trips`],
    ["February days over the alert line", `${alerts.length} of ${daily.days.length}`, `alert line ${fmt(daily.threshold)} min (+20%)`],
    ["Trained on", `${(card.train_rows / 1e6).toFixed(2)}M trips`, card.model.replace("scikit-learn ", "")],
  ].map(([l, v, n]) => `<div class="tile"><p class="label">${esc(l)}</p><p class="value">${esc(v)}</p><p class="note">${esc(n)}</p></div>`).join("");

  $("months").innerHTML = d.months.map((m) => `<button type="button" data-m="${esc(m.month)}" aria-pressed="${m.month === driftMonth}">${esc(MONTH(m.month))}</button>`).join("");
  $("months").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
    driftMonth = b.dataset.m;
    $("months").querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    renderDrift();
  }));
  renderDrift();

  $("daily-verdict").innerHTML = alerts.length
    ? `${badge("critical", `${alerts.length} alert day${alerts.length > 1 ? "s" : ""}`)} <span>February error ${fmt(daily.month_mae)} min vs ${fmt(daily.reference_mae)} min in January</span>`
    : `${badge("good", "No alerts")} <span>February error ${fmt(daily.month_mae)} min vs ${fmt(daily.reference_mae)} min in January</span>`;
  dailyChart($("daily-chart"), daily);
  $("daily-table").innerHTML = `<table><thead><tr><th>Day</th><th class="num">Trips</th><th class="num">Error (min)</th><th class="num">Bias (min)</th><th>Alert</th></tr></thead><tbody>${
    daily.days.map((p) => `<tr><td>${esc(p.day)}</td><td class="num">${int(p.trips)}</td><td class="num">${fmt(p.mae)}</td><td class="num">${fmt(p.bias)}</td><td>${p.alert ? "yes" : ""}</td></tr>`).join("")
  }</tbody></table>`;
}

async function loadHealth() {
  if (health) return renderHealth();
  if (healthLoading) return;
  healthLoading = true;
  try {
    const [model, drift, daily] = await Promise.all([get("model_card.json"), get("drift.json"), get("monitoring.json")]);
    const monitoring = { drift, daily };
    health = { model, monitoring };
    driftMonth = monitoring.drift.months[monitoring.drift.months.length - 1].month;
    renderHealth();
  } catch {
    $("tiles").innerHTML = '<p class="error">Could not load the model health data. Please reload in a moment.</p>';
  } finally {
    healthLoading = false;
  }
}
let resizeTimer;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => { if (health && !$("health").hidden) renderHealth(); }, 150);
});

/* ---------- start ---------- */
show(location.hash.slice(1) || "predict");
window.addEventListener("load", () => window.scrollTo(0, 0));
(async () => {
  try {
    fillZones(await get("zones.json"));
  } catch {
    $("pickup").innerHTML = $("dropoff").innerHTML = '<option value="">Zones unavailable</option>';
  }
  if (await loadModel()) $("go").disabled = false;
})();
