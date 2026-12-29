"""OE-90 Self-Contained Offline Dynamic Hedging Explorer Generator.

Consumes ``oe90_experiment`` output directory (``--data-dir``) and writes:
  * ``<out>/oe90_hedging_explorer.html`` — ONE 100% self-contained offline HTML5 file
    with ZERO external network references (zero remote scheme URLs),
    pure vanilla JS, inline ``<svg>`` charts, Okabe-Ito colorblind-safe palette,
    keyboard-accessible controls, and prominent SYNTHETIC OFFLINE DATA provenance banner.
  * ``<out>/oe90_explorer_data.json`` — deterministic canonical JSON payload embedded
    in the explorer.

Handles missing or empty ``--data-dir`` gracefully by emitting a clean diagnostic
empty-state HTML page rather than crashing.

Pure Python stdlib (zero SciPy / zero web frameworks / zero CDNs).
"""

from __future__ import annotations

import argparse
import html
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

EXPLORER_SCHEMA_VERSION = "oe90.explorer.v1"

EXPECTED_ARTIFACTS: Tuple[str, ...] = (
    "manifest.json",
    "dev_pilot_summary.json",
    "val_results_summary.json",
    "val_metrics.csv",
    "rolling_oe80_study.json",
    "recalibration_vs_approx.json",
    "counterexample_and_worst_paths.json",
    "explorer_paths.json",
)


def _escape_json_for_script_tag(obj: Any) -> str:
    """Serialize canonical JSON safely for embedding inside ``<script type='application/json'>``."""
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return raw.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def _load_json_if_exists(path: Path) -> Optional[Any]:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _compute_relative_artifact_prefix(data_dir: Path, out_dir: Path) -> str:
    try:
        rel = os.path.relpath(data_dir.resolve(), out_dir.resolve()).replace("\\", "/")
    except ValueError:
        rel = "../oe90_experiment"
    return rel.rstrip("/")


def _build_explorer_payload(data_dir: Path, out_dir: Path) -> Dict[str, Any]:
    manifest = _load_json_if_exists(data_dir / "manifest.json")
    dev_pilot = _load_json_if_exists(data_dir / "dev_pilot_summary.json")
    val_summary = _load_json_if_exists(data_dir / "val_results_summary.json")
    rolling = _load_json_if_exists(data_dir / "rolling_oe80_study.json")
    recal = _load_json_if_exists(data_dir / "recalibration_vs_approx.json")
    counterex = _load_json_if_exists(data_dir / "counterexample_and_worst_paths.json")
    exp_paths = _load_json_if_exists(data_dir / "explorer_paths.json")

    missing_files = [fn for fn in EXPECTED_ARTIFACTS if not (data_dir / fn).is_file()]
    has_data = bool(manifest and val_summary and exp_paths)
    rel_prefix = _compute_relative_artifact_prefix(data_dir, out_dir)

    return {
        "schema_version": EXPLORER_SCHEMA_VERSION,
        "data_provenance": "synthetic_offline_only",
        "has_data": has_data,
        "missing_files": missing_files,
        "artifact_rel_prefix": rel_prefix,
        "artifact_links": [
            {"name": fn, "href": f"{rel_prefix}/{fn}", "present": (data_dir / fn).is_file()}
            for fn in EXPECTED_ARTIFACTS
        ],
        "manifest": manifest,
        "dev_pilot": dev_pilot,
        "val_summary": val_summary,
        "rolling_oe80": rolling,
        "recalibration_vs_approx": recal,
        "counterexamples": counterex,
        "explorer_paths": exp_paths,
    }


_CSS_STYLES = """
:root {
  --bg: #f8fafc;
  --surface: #ffffff;
  --border: #cbd5e1;
  --text: #0f172a;
  --muted: #475569;
  --oi-blue: #0072B2;
  --oi-orange: #E69F00;
  --oi-green: #009E73;
  --oi-vermilion: #D55E00;
  --oi-purple: #CC79A7;
  --oi-sky: #56B4E9;
  --oi-black: #000000;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  background: var(--bg);
  color: var(--text);
  line-height: 1.45;
  font-size: 14px;
}
header.banner {
  background: #0f172a;
  color: #f8fafc;
  padding: 14px 22px;
  border-bottom: 4px solid var(--oi-orange);
}
header.banner h1 {
  margin: 0 0 6px 0;
  font-size: 19px;
  font-weight: 700;
}
.prov-pill {
  display: inline-block;
  background: var(--oi-orange);
  color: #000000;
  font-weight: 700;
  font-size: 11px;
  letter-spacing: 0.04em;
  padding: 2px 8px;
  border-radius: 3px;
  margin-right: 8px;
}
.meta-sub {
  font-size: 12px;
  color: #cbd5e1;
}
main {
  max-width: 1380px;
  margin: 0 auto;
  padding: 16px 20px 44px 20px;
}
.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 14px 16px;
  margin-bottom: 16px;
}
.card h2 {
  margin: 0 0 10px 0;
  font-size: 16px;
  border-bottom: 1px solid #e2e8f0;
  padding-bottom: 6px;
}
.card h3 {
  margin: 10px 0 6px 0;
  font-size: 14px;
  color: #1e293b;
}
.controls {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  align-items: flex-end;
  margin-bottom: 12px;
}
.control-group {
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.control-group label {
  font-size: 12px;
  font-weight: 600;
  color: var(--muted);
}
select, button {
  font-size: 13px;
  padding: 6px 10px;
  border: 1px solid var(--border);
  border-radius: 4px;
  background: #ffffff;
  color: var(--text);
}
select:focus, button:focus, a:focus {
  outline: 2px solid var(--oi-blue);
  outline-offset: 2px;
}
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
  gap: 10px;
  margin-bottom: 12px;
}
.kpi {
  background: #f1f5f9;
  border: 1px solid #e2e8f0;
  border-radius: 5px;
  padding: 9px 12px;
}
.kpi .label {
  font-size: 11px;
  color: var(--muted);
  text-transform: uppercase;
  letter-spacing: 0.03em;
}
.kpi .val {
  font-size: 17px;
  font-weight: 700;
  margin-top: 2px;
}
.badge {
  display: inline-block;
  padding: 2px 8px;
  border-radius: 3px;
  font-size: 11px;
  font-weight: 700;
}
.badge-win { background: #dcfce7; color: #166534; border: 1px solid #86efac; }
.badge-bsm { background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }
.badge-inc { background: #fef3c7; color: #92400e; border: 1px solid #fcd34d; }
.badge-disq { background: #f3e8ff; color: #6b21a8; border: 1px solid #d8b4fe; }
.grid-2 {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(540px, 1fr));
  gap: 14px;
}
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 12.5px;
  margin-top: 6px;
}
th, td {
  border: 1px solid #e2e8f0;
  padding: 5px 8px;
  text-align: right;
}
th {
  background: #f1f5f9;
  font-weight: 700;
  text-align: left;
}
td:first-child { text-align: left; font-weight: 600; }
.svg-wrap {
  width: 100%;
  overflow-x: auto;
}
svg {
  display: block;
  max-width: 100%;
  height: auto;
  background: #ffffff;
  border: 1px solid #e2e8f0;
  border-radius: 4px;
}
.legend {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  font-size: 12px;
  margin: 6px 0;
}
.legend-item {
  display: inline-flex;
  align-items: center;
  gap: 5px;
}
.swatch {
  width: 12px;
  height: 12px;
  border-radius: 2px;
  display: inline-block;
}
.artifact-links {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 6px;
}
.artifact-links a {
  display: inline-block;
  padding: 4px 9px;
  background: #eff6ff;
  border: 1px solid #93c5fd;
  border-radius: 4px;
  color: #1d4ed8;
  text-decoration: none;
  font-size: 12px;
  font-weight: 600;
}
.artifact-links a:hover { background: #dbeafe; }
.empty-box {
  background: #fff7ed;
  border: 2px solid var(--oi-vermilion);
  border-radius: 6px;
  padding: 18px 20px;
}
.note-box {
  background: #f8fafc;
  border-left: 4px solid var(--oi-blue);
  padding: 8px 12px;
  font-size: 12.5px;
  margin: 8px 0;
}
"""


_JS_APP = r"""
(function() {
  "use strict";
  const rawEl = document.getElementById("oe90-explorer-data");
  if (!rawEl) return;
  const DATA = JSON.parse(rawEl.textContent || "{}");

  const PALETTE = {
    "SURFACE_SSVI_TOTAL_DELTA": "#0072B2",
    "BSM_OBSERVED_IV": "#D55E00",
    "SURFACE_SSVI_STICKY_MONEYNESS": "#CC79A7",
    "DEV_MINVAR_SURFACE": "#009E73",
    "ORACLE_REFERENCE": "#000000",
    "UNHEDGED": "#E69F00",
    "FIXED_INITIAL_BSM": "#56B4E9",
    "BSM_ENTRY_IV": "#64748b",
    "CNCS_KNOT_DIAGNOSTIC": "#b45309"
  };

  function fmt(v, d) {
    if (v === null || v === undefined || Number.isNaN(v)) return "n/a";
    return Number(v).toFixed(d === undefined ? 2 : d);
  }

  function esc(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function decisionBadge(state) {
    if (state === "surface_wins_after_costs") return '<span class="badge badge-win">surface_wins_after_costs</span>';
    if (state === "bsm_wins_after_costs") return '<span class="badge badge-bsm">bsm_wins_after_costs</span>';
    if (state === "disqualified_coverage_or_tail_guard") return '<span class="badge badge-disq">disqualified_coverage_or_tail_guard</span>';
    return '<span class="badge badge-inc">' + esc(state || "no_winner_inconclusive") + '</span>';
  }

  function renderArtifactLinks() {
    const el = document.getElementById("artifact-links");
    if (!el) return;
    const links = (DATA.artifact_links || []).map(function(it) {
      if (!it.present) return '<span class="badge badge-inc">missing: ' + esc(it.name) + '</span>';
      return '<a href="' + esc(it.href) + '">' + esc(it.name) + '</a>';
    });
    el.innerHTML = links.join("");
  }

  if (!DATA.has_data) {
    renderArtifactLinks();
    return;
  }

  const selRegime = document.getElementById("sel-regime");
  const selContract = document.getElementById("sel-contract");
  const selCost = document.getElementById("sel-cost");
  const selPath = document.getElementById("sel-path");

  function populateSelects() {
    const regimes = Object.keys(DATA.val_summary.regimes || {});
    selRegime.innerHTML = regimes.map(function(r) {
      return '<option value="' + esc(r) + '"' + (r === "R3_HESTON_SV" ? " selected" : "") + '>' + esc(r) + '</option>';
    }).join("");

    const firstReg = regimes.indexOf("R3_HESTON_SV") >= 0 ? "R3_HESTON_SV" : regimes[0];
    const contracts = Object.keys((DATA.val_summary.regimes[firstReg] || {}));
    selContract.innerHTML = contracts.map(function(c) {
      return '<option value="' + esc(c) + '"' + (c === "atm_call_63d" ? " selected" : "") + '>' + esc(c) + '</option>';
    }).join("");

    const costs = Object.keys(((DATA.val_summary.regimes[firstReg] || {})[contracts[0]] || {}).cost_grid || {});
    selCost.innerHTML = costs.map(function(k) {
      return '<option value="' + esc(k) + '"' + (k === "5bps_fee0" ? " selected" : "") + '>' + esc(k) + '</option>';
    }).join("");

    const paths = (DATA.explorer_paths && DATA.explorer_paths.paths) || [];
    selPath.innerHTML = paths.map(function(p, idx) {
      return '<option value="' + idx + '">' + esc(p.label) + '</option>';
    }).join("");
  }

  function renderHeadlineKPIs() {
    const h = DATA.val_summary.headline_primary_result || {};
    const m = DATA.manifest || {};
    const rt = m.runtime_metrics || {};
    const pf = m.protocol_freeze || {};
    const dec = h.decision || {};
    const pt = h.paired_test || {};
    const be = h.breakeven_half_spread || {};
    const htmlStr = [
      '<div class="kpi"><div class="label">Primary Decision (R3, 5 bps)</div><div class="val">' + decisionBadge(dec.decision_state) + '</div></div>',
      '<div class="kpi"><div class="label">Paired Rel RMSE Reduction</div><div class="val">' + fmt((pt.paired_rel_rmse_reduction || 0) * 100, 2) + '%</div></div>',
      '<div class="kpi"><div class="label">Holm-Bonferroni p_adj</div><div class="val">' + fmt(pt.p_value_holm, 4) + '</div></div>',
      '<div class="kpi"><div class="label">N_VAL (Frozen from DEV)</div><div class="val">' + esc(pf.n_val_frozen) + ' paths/regime</div></div>',
      '<div class="kpi"><div class="label">Break-Even Half-Spread</div><div class="val">' + (be.has_crossing ? fmt(be.breakeven_half_spread_bps, 2) + ' bps' : 'No crossing [0..25]') + '</div></div>',
      '<div class="kpi"><div class="label">Real OE-80 Fits / Cache Hits</div><div class="val">' + esc((rt.n_full_ssvi_fits || 0) + (rt.n_full_cncs_fits || 0)) + ' / ' + esc(rt.n_cache_hits || 0) + '</div></div>'
    ].join("");
    document.getElementById("headline-kpis").innerHTML = htmlStr;
  }

  function renderMetricsTableAndForest() {
    const reg = selRegime.value;
    const ctr = selContract.value;
    const ck = selCost.value;
    const cObj = (DATA.val_summary.regimes[reg] || {})[ctr];
    if (!cObj) return;
    const block = cObj.cost_grid[ck];
    if (!block) return;

    document.getElementById("horizon-note").textContent =
      (cObj.horizon_note || "") + " | Break-even note: " + ((cObj.breakeven_half_spread || {}).note || "");

    const rows = Object.keys(block.policies).map(function(pid) {
      const m = block.policies[pid];
      return '<tr>'
        + '<td><span class="swatch" style="background:' + (PALETTE[pid] || "#475569") + ';margin-right:6px"></span>' + esc(pid) + '</td>'
        + '<td>' + fmt(m.mean_error_usd, 2) + '</td>'
        + '<td><strong>' + fmt(m.rmse_usd, 2) + '</strong></td>'
        + '<td>' + fmt(m.rmse_pct_v0, 2) + '%</td>'
        + '<td>' + fmt(m.rmse_bps_notional, 1) + '</td>'
        + '<td>' + fmt(m.cvar95_shortfall_usd, 2) + '</td>'
        + '<td>' + fmt(m.mean_total_cost_usd, 2) + '</td>'
        + '<td>' + fmt(m.mean_turnover_shares, 1) + '</td>'
        + '<td>' + fmt(m.mean_coverage_rate * 100, 1) + '%</td>'
        + '<td>' + fmt(m.mean_n_planned_inaction, 1) + ' / ' + fmt(m.mean_n_unavailable_signal, 1) + '</td>'
        + '</tr>';
    }).join("");
    document.getElementById("metrics-tbody").innerHTML = rows;

    // Paired Bootstrap Forest Chart SVG
    const tests = block.paired_vs_bsm || {};
    const decs = block.decisions || {};
    const keys = Object.keys(tests);
    const W = 620, rowH = 44, topPad = 32, botPad = 32, leftPad = 215, rightPad = 150;
    const H = topPad + keys.length * rowH + botPad;
    let minX = -0.15, maxX = 0.25;
    keys.forEach(function(k) {
      const ci = tests[k].paired_rel_rmse_reduction_ci95 || [0, 0];
      minX = Math.min(minX, ci[0] - 0.03);
      maxX = Math.max(maxX, ci[1] + 0.03);
    });
    function sx(v) { return leftPad + ((v - minX) / Math.max(maxX - minX, 1e-6)) * (W - leftPad - rightPad); }

    let svg = '<svg viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="Paired Bootstrap CI Forest Plot">';
    svg += '<line x1="' + sx(0) + '" y1="' + (topPad - 8) + '" x2="' + sx(0) + '" y2="' + (H - botPad) + '" stroke="#475569" stroke-width="1.2"/>';
    svg += '<line x1="' + sx(0.05) + '" y1="' + (topPad - 8) + '" x2="' + sx(0.05) + '" y2="' + (H - botPad) + '" stroke="#009E73" stroke-dasharray="4,3" stroke-width="1.3"/>';
    svg += '<text x="' + sx(0) + '" y="18" text-anchor="middle" font-size="10" fill="#475569">0%</text>';
    svg += '<text x="' + sx(0.05) + '" y="18" text-anchor="middle" font-size="10" fill="#009E73">+5% materiality</text>';

    keys.forEach(function(k, idx) {
      const t = tests[k];
      const d = decs[k] || {};
      const y = topPad + idx * rowH + 20;
      const pt = t.paired_rel_rmse_reduction || 0;
      const ci = t.paired_rel_rmse_reduction_ci95 || [pt, pt];
      const col = PALETTE[k] || "#0072B2";
      svg += '<text x="8" y="' + (y + 4) + '" font-size="11" font-weight="600" fill="#0f172a">' + esc(k) + '</text>';
      svg += '<line x1="' + sx(ci[0]) + '" y1="' + y + '" x2="' + sx(ci[1]) + '" y2="' + y + '" stroke="' + col + '" stroke-width="3"/>';
      svg += '<circle cx="' + sx(pt) + '" cy="' + y + '" r="5" fill="' + col + '"/>';
      svg += '<text x="' + (W - rightPad + 8) + '" y="' + (y + 4) + '" font-size="10.5" fill="#1e293b">'
        + fmt(pt * 100, 1) + '% (p=' + fmt(t.p_value_holm, 3) + ')</text>';
    });
    svg += '<text x="' + ((leftPad + W - rightPad) / 2) + '" y="' + (H - 8) + '" text-anchor="middle" font-size="11" fill="#475569">Paired Relative RMSE Reduction vs BSM_OBSERVED_IV (95% Bootstrap CI)</text>';
    svg += '</svg>';
    document.getElementById("forest-svg").innerHTML = svg;

    // Decision table
    const decHtml = keys.map(function(k) {
      const d = decs[k] || {};
      return '<tr><td>' + esc(k) + '</td><td>' + decisionBadge(d.decision_state) + '</td>'
        + '<td>' + fmt((d.rel_rmse_reduction || 0) * 100, 2) + '%</td>'
        + '<td>' + fmt(d.p_value_holm, 4) + '</td>'
        + '<td>' + fmt(d.cvar95_ratio_vs_bsm, 3) + ' (' + (d.tail_guard_ok ? 'PASS' : 'FAIL') + ')</td>'
        + '<td>' + fmt((d.coverage_rate || 0) * 100, 1) + '% (' + (d.coverage_guard_ok ? 'PASS' : 'FAIL') + ')</td></tr>';
    }).join("");
    document.getElementById("decisions-tbody").innerHTML = decHtml;
  }

  function renderParetoChart() {
    const r3Atm = (DATA.val_summary.regimes.R3_HESTON_SV || {}).atm_call_63d;
    if (!r3Atm || !r3Atm.matched_counterfactuals) return;
    const ck = selCost.value.endsWith("fee0") ? selCost.value : "5bps_fee0";
    const cf = r3Atm.matched_counterfactuals[ck] || r3Atm.matched_counterfactuals["5bps_fee0"];
    if (!cf) return;

    const vars = cf.variants || {};
    const pts = Object.keys(vars).map(function(vid) {
      return {
        id: vid,
        cost: vars[vid].mean_total_cost_usd,
        rmse: vars[vid].rmse_usd,
        cvar: vars[vid].cvar95_shortfall_usd,
        trades: vars[vid].mean_n_trades,
        inact: vars[vid].mean_n_planned_inaction,
        isSsvi: vid.indexOf("ssvi_") === 0
      };
    });

    const W = 620, H = 290, padL = 62, padR = 24, padT = 26, padB = 44;
    const maxC = Math.max.apply(null, pts.map(function(p) { return p.cost; }).concat([1.0])) * 1.15;
    const minR = Math.min.apply(null, pts.map(function(p) { return p.rmse; })) * 0.92;
    const maxR = Math.max.apply(null, pts.map(function(p) { return p.rmse; })) * 1.06;
    function sx(c) { return padL + (c / Math.max(maxC, 1e-6)) * (W - padL - padR); }
    function sy(r) { return H - padB - ((r - minR) / Math.max(maxR - minR, 1e-6)) * (H - padT - padB); }

    let svg = '<svg viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="Cost vs Risk Pareto Frontier">';
    svg += '<line x1="' + padL + '" y1="' + (H - padB) + '" x2="' + (W - padR) + '" y2="' + (H - padB) + '" stroke="#475569"/>';
    svg += '<line x1="' + padL + '" y1="' + padT + '" x2="' + padL + '" y2="' + (H - padB) + '" stroke="#475569"/>';
    pts.forEach(function(p) {
      const col = p.isSsvi ? "#0072B2" : "#D55E00";
      const x = sx(p.cost), y = sy(p.rmse);
      svg += '<circle cx="' + x + '" cy="' + y + '" r="5.5" fill="' + col + '" stroke="#ffffff" stroke-width="1"/>';
      svg += '<text x="' + (x + 7) + '" y="' + (y + 3) + '" font-size="10" fill="#0f172a">' + esc(p.id) + '</text>';
    });
    svg += '<text x="' + ((padL + W - padR) / 2) + '" y="' + (H - 10) + '" text-anchor="middle" font-size="11" fill="#475569">Mean Total Hedge Cost (USD) [' + esc(ck) + ']</text>';
    svg += '<text x="16" y="' + ((padT + H - padB) / 2) + '" text-anchor="middle" font-size="11" fill="#475569" transform="rotate(-90 16 ' + ((padT + H - padB) / 2) + ')">RMSE(E) USD</text>';
    svg += '</svg>';
    document.getElementById("pareto-svg").innerHTML = svg;

    document.getElementById("pareto-tbody").innerHTML = pts.map(function(p) {
      return '<tr><td>' + esc(p.id) + '</td><td>' + fmt(p.rmse, 2) + '</td><td>' + fmt(p.cvar, 2)
        + '</td><td>' + fmt(p.cost, 2) + '</td><td>' + fmt(p.trades, 1) + '</td><td>' + fmt(p.inact, 1) + '</td></tr>';
    }).join("");
  }

  function renderLineSVG(seriesList, title, yLabel, outageSteps) {
    const W = 620, H = 230, padL = 58, padR = 18, padT = 24, padB = 34;
    let maxN = 1, minY = Infinity, maxY = -Infinity;
    seriesList.forEach(function(s) {
      maxN = Math.max(maxN, s.values.length);
      s.values.forEach(function(v) {
        if (v !== null && v !== undefined && Number.isFinite(v)) {
          minY = Math.min(minY, v);
          maxY = Math.max(maxY, v);
        }
      });
    });
    if (!Number.isFinite(minY)) { minY = 0; maxY = 1; }
    if (Math.abs(maxY - minY) < 1e-9) { minY -= 1; maxY += 1; }
    const padY = (maxY - minY) * 0.08;
    minY -= padY; maxY += padY;
    function sx(i) { return padL + (i / Math.max(maxN - 1, 1)) * (W - padL - padR); }
    function sy(v) { return H - padB - ((v - minY) / Math.max(maxY - minY, 1e-9)) * (H - padT - padB); }

    let svg = '<svg viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="' + esc(title) + '">';
    // Shade outage steps if any
    (outageSteps || []).forEach(function(k) {
      const x0 = sx(Math.max(0, k - 0.4)), x1 = sx(Math.min(maxN - 1, k + 0.4));
      svg += '<rect x="' + x0 + '" y="' + padT + '" width="' + Math.max(3, x1 - x0) + '" height="' + (H - padT - padB) + '" fill="#fee2e2" opacity="0.8"/>';
    });
    svg += '<line x1="' + padL + '" y1="' + (H - padB) + '" x2="' + (W - padR) + '" y2="' + (H - padB) + '" stroke="#475569"/>';
    svg += '<line x1="' + padL + '" y1="' + padT + '" x2="' + padL + '" y2="' + (H - padB) + '" stroke="#475569"/>';
    svg += '<text x="' + padL + '" y="15" font-size="11.5" font-weight="700" fill="#0f172a">' + esc(title) + '</text>';
    svg += '<text x="' + (padL - 5) + '" y="' + (padT + 8) + '" text-anchor="end" font-size="9.5" fill="#475569">' + fmt(maxY, 1) + '</text>';
    svg += '<text x="' + (padL - 5) + '" y="' + (H - padB) + '" text-anchor="end" font-size="9.5" fill="#475569">' + fmt(minY, 1) + '</text>';

    seriesList.forEach(function(s) {
      const pts = s.values.map(function(v, i) { return sx(i).toFixed(1) + ',' + sy(v).toFixed(1); }).join(" ");
      svg += '<polyline fill="none" stroke="' + s.color + '" stroke-width="' + (s.width || 2) + '"'
        + (s.dash ? ' stroke-dasharray="' + s.dash + '"' : '') + ' points="' + pts + '"/>';
    });
    svg += '<text x="' + ((padL + W - padR) / 2) + '" y="' + (H - 8) + '" text-anchor="middle" font-size="10.5" fill="#475569">Trading Step k (' + esc(yLabel) + ')</text>';
    svg += '</svg>';
    return svg;
  }

  function renderMatchedPathInspector() {
    const paths = (DATA.explorer_paths && DATA.explorer_paths.paths) || [];
    const idx = parseInt(selPath.value || "0", 10);
    const entry = paths[idx];
    if (!entry) return;

    const pols = Object.keys(entry.policies || {});
    const refEvs = entry.policies[pols[0]].export.events || [];
    const spots = refEvs.map(function(e) { return e.spot; });
    const ssviEvs = (entry.policies.SURFACE_SSVI_TOTAL_DELTA || entry.policies[pols[0]]).export.events || [];
    const outageSteps = [];
    ssviEvs.forEach(function(e) {
      if (e.decision_status === "unavailable_signal") outageSteps.push(e.step_idx);
    });

    document.getElementById("path-spot-svg").innerHTML = renderLineSVG(
      [{ name: "Spot", values: spots, color: "#000000", width: 2.2 }],
      "Realized Spot Trajectory (Red Shading = unavailable_signal Outage)",
      "Spot USD",
      outageSteps
    );

    const shareSeries = [];
    const costSeries = [];
    const cashSeries = [];
    ["SURFACE_SSVI_TOTAL_DELTA", "BSM_OBSERVED_IV", "SURFACE_SSVI_STICKY_MONEYNESS", "ORACLE_REFERENCE"].forEach(function(pid) {
      if (!entry.policies[pid]) return;
      const evs = entry.policies[pid].export.events || [];
      shareSeries.push({ name: pid, values: evs.map(function(e) { return e.shares_post_trade; }), color: PALETTE[pid] || "#0072B2" });
      let cum = 0;
      costSeries.push({
        name: pid,
        values: evs.map(function(e) { cum += e.hedge_cost_usd; return cum; }),
        color: PALETTE[pid] || "#0072B2"
      });
      cashSeries.push({ name: pid, values: evs.map(function(e) { return e.cash_post_trade; }), color: PALETTE[pid] || "#0072B2" });
    });

    document.getElementById("path-shares-svg").innerHTML = renderLineSVG(
      shareSeries, "Filled Hedge Shares (h_k) Across Matched Policies", "Shares", outageSteps
    );
    document.getElementById("path-cost-svg").innerHTML = renderLineSVG(
      costSeries, "Cumulative Hedge Transaction Costs (USD)", "Cum Cost USD", outageSteps
    );
    document.getElementById("path-cash-svg").innerHTML = renderLineSVG(
      cashSeries, "Cash Account Balance (B_k, USD)", "Cash USD", outageSteps
    );

    // Final reconciliation table across all policies on this matched path
    const recRows = pols.map(function(pid) {
      const pack = entry.policies[pid];
      const ex = pack.export;
      const rec = pack.reconciliation || {};
      return '<tr>'
        + '<td><span class="swatch" style="background:' + (PALETTE[pid] || "#475569") + ';margin-right:6px"></span>' + esc(pid) + '</td>'
        + '<td>' + fmt(ex.common_v0_usd, 2) + '</td>'
        + '<td>' + fmt(ex.final_cash_usd, 2) + '</td>'
        + '<td>' + fmt(ex.terminal_payoff_usd, 2) + '</td>'
        + '<td><strong>' + fmt(ex.discounted_error_usd, 2) + '</strong></td>'
        + '<td>' + fmt(ex.total_hedge_cost_usd, 2) + '</td>'
        + '<td>' + fmt(ex.n_trades, 0) + '</td>'
        + '<td>' + fmt(ex.n_planned_inaction, 0) + ' / ' + fmt(ex.n_unavailable_signal, 0) + '</td>'
        + '<td>' + (rec.ok ? '<span class="badge badge-win">OK (' + Number(rec.max_abs_diff || 0).toExponential(1) + ')</span>' : '<span class="badge badge-bsm">FAIL</span>') + '</td>'
        + '</tr>';
    }).join("");
    document.getElementById("path-rec-tbody").innerHTML = recRows;
  }

  function renderRollingAndCounterexamples() {
    // Rolling real OE-80 table
    const roll = DATA.rolling_oe80 || {};
    const rRegs = roll.regimes || {};
    const rollRows = Object.keys(rRegs).map(function(reg) {
      const rObj = rRegs[reg];
      const ps = rObj.policies || {};
      const bsm = ps.BSM_OBSERVED_IV || {};
      const ssvi = ps.SURFACE_SSVI_TOTAL_DELTA || {};
      const cncs = ps.CNCS_KNOT_DIAGNOSTIC || {};
      return '<tr><td>' + esc(reg) + ' (' + esc(rObj.chain_refit_cadence) + ', N=' + esc(rObj.n_roll_paths) + ')</td>'
        + '<td>' + fmt(bsm.rmse_usd, 2) + '</td>'
        + '<td>' + fmt(ssvi.rmse_usd, 2) + ' (' + fmt((ssvi.mean_coverage_rate || 0) * 100, 1) + '%)</td>'
        + '<td>' + fmt(cncs.rmse_usd, 2) + ' (turn=' + fmt(cncs.mean_turnover_shares, 0) + ')</td>'
        + '<td>' + fmt(ssvi.mean_gap_risk_exposure, 2) + '</td>'
        + '<td>' + esc(rObj.bundles_audited_no_leak) + '</td></tr>';
    }).join("");
    document.getElementById("rolling-tbody").innerHTML = rollRows;

    // Recalibration vs Approx table
    const rec = DATA.recalibration_vs_approx || {};
    const meths = rec.methods || {};
    const recRows = Object.keys(meths).map(function(mk) {
      const m = meths[mk];
      const cs = m.cache_stats || {};
      return '<tr><td>' + esc(mk) + '</td><td>' + fmt(m.rmse_usd, 2) + '</td>'
        + '<td>' + fmt(m.rmse_diff_vs_daily_usd, 2) + '</td>'
        + '<td>' + fmt(m.max_abs_delta_diff_vs_daily, 4) + '</td>'
        + '<td>' + esc(cs.n_full_ssvi_fits !== undefined ? cs.n_full_ssvi_fits : "0") + '</td>'
        + '<td>' + fmt(m.wall_seconds, 2) + 's</td></tr>';
    }).join("");
    document.getElementById("recal-tbody").innerHTML = recRows;

    // Counterexample & worst path
    const ce = DATA.counterexamples || {};
    const w = ce.worst_ssvi_shortfall_path || {};
    const bph = ce.better_price_fit_hurts_hedging_counterexample || {};
    document.getElementById("counterexample-box").innerHTML =
      '<h3>1. Worst SURFACE_SSVI_TOTAL_DELTA Shortfall Path (R3, 5 bps)</h3>'
      + '<p>Path <strong>#' + esc(w.path_id) + '</strong>: SSVI E = <strong>' + fmt(w.ssvi_discounted_error_usd, 2)
      + ' USD</strong> (cost ' + fmt(w.ssvi_total_cost_usd, 2) + ' USD), BSM E = <strong>'
      + fmt(w.bsm_discounted_error_usd, 2) + ' USD</strong>. Independent reconciliation: '
      + ((w.ssvi_reconciled && w.ssvi_reconciled.ok) ? '<span class="badge badge-win">PASS</span>' : '<span class="badge badge-bsm">FAIL</span>') + '</p>'
      + '<h3>2. Counterexample: Better Option-Price Fit Hurts Realized After-Cost Hedging</h3>'
      + '<p>' + esc(bph.explanation || "") + '</p>'
      + '<p>Path <strong>#' + esc(bph.path_id) + '</strong>: Cross-strike wing pricing RMSE improves from <strong>'
      + fmt(bph.wing_price_rmse_bsm_usd, 4) + ' USD</strong> (flat BSM) to <strong>'
      + fmt(bph.wing_price_rmse_smile_usd, 4) + ' USD</strong> (surface smile), yet realized after-cost hedging error worsens: '
      + 'SSVI E = <strong>' + fmt(bph.ssvi_discounted_error_usd, 2) + ' USD</strong> vs BSM E = <strong>'
      + fmt(bph.bsm_discounted_error_usd, 2) + ' USD</strong> (|E| degradation = +'
      + fmt(bph.abs_error_degradation_usd, 2) + ' USD; turnover ' + fmt(bph.ssvi_turnover_shares, 1)
      + ' vs ' + fmt(bph.bsm_turnover_shares, 1) + ' sh). Independent reconciliation: '
      + ((bph.ssvi_reconciled && bph.ssvi_reconciled.ok) ? '<span class="badge badge-win">PASS</span>' : '<span class="badge badge-bsm">FAIL</span>') + '</p>';

    // R5 fallback diagnostic
    const r5Diag = (((DATA.val_summary.regimes || {}).R5_SPARSE_NOISY_OUTAGE || {}).atm_call_63d || {}).r5_fallback_diagnostic;
    if (r5Diag) {
      document.getElementById("r5-fallback-box").innerHTML =
        '<strong>R5 Outage &amp; Fallback Cost Audit (5 bps, hold_last — zero silent BSM fallback):</strong> '
        + 'Paths with outage = <strong>' + esc(r5Diag.n_paths_with_outage) + '/' + esc(r5Diag.n_paths) + '</strong> | '
        + 'Full-path hold_last RMSE = <strong>' + fmt(r5Diag.rmse_full_hold_last_usd, 2) + ' USD</strong> vs '
        + 'Matched uninterrupted RMSE = <strong>' + fmt(r5Diag.rmse_matched_uninterrupted_usd, 2) + ' USD</strong> '
        + '(<strong>fallback_cost = ' + fmt(r5Diag.fallback_cost_rmse_delta_usd, 2) + ' USD</strong>).';
    }
  }

  renderArtifactLinks();
  populateSelects();
  renderHeadlineKPIs();
  renderMetricsTableAndForest();
  renderParetoChart();
  renderMatchedPathInspector();
  renderRollingAndCounterexamples();

  selRegime.addEventListener("change", renderMetricsTableAndForest);
  selContract.addEventListener("change", renderMetricsTableAndForest);
  selCost.addEventListener("change", function() {
    renderMetricsTableAndForest();
    renderParetoChart();
  });
  selPath.addEventListener("change", renderMatchedPathInspector);
})();
"""


def _render_html(payload: Mapping[str, Any]) -> str:
    has_data = bool(payload.get("has_data"))
    manifest = payload.get("manifest") or {}
    cfg_name = str(manifest.get("config_name", "unavailable"))
    embedded_json = _escape_json_for_script_tag(payload)

    if not has_data:
        missing = ", ".join(payload.get("missing_files") or [])
        body_main = f"""
  <section class="empty-box" role="alert">
    <h2>OE-90 Experiment Data Missing or Incomplete</h2>
    <p>No complete <code>oe90_experiment</code> output bundle was found in the supplied data directory.</p>
    <p><strong>Missing artifacts:</strong> <code>{html.escape(missing or 'all artifacts')}</code></p>
    <p>Generate outputs first via:</p>
    <pre>python -B -m qtlab_research.oe90_experiment --config smoke --out outputs/oe90_experiment
python -B -m qtlab_research.oe90_explorer --data-dir outputs/oe90_experiment --out outputs/oe90_explorer</pre>
    <div id="artifact-links" class="artifact-links"></div>
  </section>"""
    else:
        body_main = """
  <section class="card">
    <h2>Executive Summary &amp; Artifact Provenance</h2>
    <div id="headline-kpis" class="kpi-grid"></div>
    <div class="note-box">
      <strong>Direct Artifact Links (Relative Sibling Paths):</strong>
      <div id="artifact-links" class="artifact-links"></div>
    </div>
  </section>

  <section class="card">
    <h2>1. Regime &times; Contract &times; Friction Evaluation &amp; Paired Bootstrap Forest</h2>
    <div class="controls">
      <div class="control-group">
        <label for="sel-regime">Regime</label>
        <select id="sel-regime" aria-label="Select regime"></select>
      </div>
      <div class="control-group">
        <label for="sel-contract">Contract / Portfolio</label>
        <select id="sel-contract" aria-label="Select contract or portfolio"></select>
      </div>
      <div class="control-group">
        <label for="sel-cost">Transaction-Cost Level</label>
        <select id="sel-cost" aria-label="Select transaction cost level"></select>
      </div>
    </div>
    <div id="horizon-note" class="note-box"></div>
    <div class="svg-wrap">
      <table>
        <thead>
          <tr>
            <th>Policy</th><th>Mean E ($)</th><th>RMSE ($)</th><th>RMSE (%V0)</th><th>RMSE (bps)</th>
            <th>CVaR95 ($)</th><th>Mean Cost ($)</th><th>Turnover (sh)</th><th>Coverage</th><th>Inact / Unavail</th>
          </tr>
        </thead>
        <tbody id="metrics-tbody"></tbody>
      </table>
    </div>
    <div class="grid-2" style="margin-top:12px;">
      <div>
        <h3>Paired Bootstrap 95% CI Forest (Holm&ndash;Bonferroni)</h3>
        <div id="forest-svg" class="svg-wrap"></div>
      </div>
      <div>
        <h3>Frozen Decision States &amp; Guards (&ge;5% Materiality, &le;10% CVaR95, &ge;85% Coverage)</h3>
        <table>
          <thead><tr><th>Challenger</th><th>Decision State</th><th>Rel RMSE</th><th>p_holm</th><th>CVaR95 Ratio</th><th>Coverage</th></tr></thead>
          <tbody id="decisions-tbody"></tbody>
        </table>
      </div>
    </div>
  </section>

  <section class="card">
    <h2>2. Matched Path Inspector (Spot, Filled Shares, Cumulative Costs, Cash &amp; Reconciliation)</h2>
    <div class="controls">
      <div class="control-group">
        <label for="sel-path">Representative Matched Path</label>
        <select id="sel-path" aria-label="Select representative matched path"></select>
      </div>
    </div>
    <div class="legend">
      <span class="legend-item"><span class="swatch" style="background:#0072B2"></span>SURFACE_SSVI_TOTAL_DELTA</span>
      <span class="legend-item"><span class="swatch" style="background:#D55E00"></span>BSM_OBSERVED_IV</span>
      <span class="legend-item"><span class="swatch" style="background:#CC79A7"></span>SURFACE_SSVI_STICKY_MONEYNESS</span>
      <span class="legend-item"><span class="swatch" style="background:#000000"></span>ORACLE_REFERENCE</span>
      <span class="legend-item"><span class="swatch" style="background:#fee2e2;border:1px solid #f87171"></span>Outage (unavailable_signal)</span>
    </div>
    <div class="grid-2">
      <div id="path-spot-svg" class="svg-wrap"></div>
      <div id="path-shares-svg" class="svg-wrap"></div>
      <div id="path-cost-svg" class="svg-wrap"></div>
      <div id="path-cash-svg" class="svg-wrap"></div>
    </div>
    <h3>Terminal Settlement &amp; Independent Ledger Reconciliation</h3>
    <div class="svg-wrap">
      <table>
        <thead>
          <tr>
            <th>Policy</th><th>Common V0 ($)</th><th>Final Cash ($)</th><th>Payoff ($)</th>
            <th>Discounted E ($)</th><th>Hedge Cost ($)</th><th>Trades</th><th>Inact / Unavail</th><th>Validator Audit</th>
          </tr>
        </thead>
        <tbody id="path-rec-tbody"></tbody>
      </table>
    </div>
  </section>

  <section class="card">
    <h2>3. Cost vs. Risk Pareto Frontier (Matched Schedules &amp; DEV-Selected No-Trade Bands on R3)</h2>
    <div class="grid-2">
      <div id="pareto-svg" class="svg-wrap"></div>
      <div class="svg-wrap">
        <table>
          <thead><tr><th>Variant</th><th>RMSE ($)</th><th>CVaR95 ($)</th><th>Cost ($)</th><th>Trades</th><th>Planned Inaction</th></tr></thead>
          <tbody id="pareto-tbody"></tbody>
        </table>
      </div>
    </div>
  </section>

  <section class="card">
    <h2>4. Rolling Real OE-80 Calibration Study, Recalibration Cadence Audit &amp; R5 Outage Breakdown</h2>
    <div id="r5-fallback-box" class="note-box"></div>
    <div class="grid-2">
      <div class="svg-wrap">
        <h3>Rolling Real OE-80 Subset (Withheld Strike &amp; Interior Maturity)</h3>
        <table>
          <thead><tr><th>Regime</th><th>BSM RMSE ($)</th><th>SSVI_MV RMSE (Cov)</th><th>CNCS Diag (Turnover)</th><th>Gap Risk</th><th>No-Leak Bundles</th></tr></thead>
          <tbody id="rolling-tbody"></tbody>
        </table>
      </div>
      <div class="svg-wrap">
        <h3>Full Daily vs. Periodic 5-Day OE-80 Refit vs. Fast Wing Proxy (R3 Panel)</h3>
        <table>
          <thead><tr><th>Method</th><th>RMSE ($)</th><th>Diff vs Daily ($)</th><th>Max |&Delta;h|</th><th>SSVI Fits</th><th>Wall Time</th></tr></thead>
          <tbody id="recal-tbody"></tbody>
        </table>
      </div>
    </div>
  </section>

  <section class="card">
    <h2>5. Worst-Path &amp; Counterexample Reconciliation</h2>
    <div id="counterexample-box"></div>
  </section>"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>OE-90 Dynamic Hedging Explorer (Synthetic Offline Data)</title>
<style>{_CSS_STYLES}</style>
</head>
<body>
<header class="banner">
  <h1><span class="prov-pill">SYNTHETIC OFFLINE DATA</span>OE-90 Dynamic Hedging Study Explorer</h1>
  <div class="meta-sub">Preset: {html.escape(cfg_name)} &middot; Pure Offline HTML5 (Zero External URLs) &middot; Okabe&ndash;Ito Palette &middot; Pre-Registered DEV/VAL Split</div>
</header>
<main>{body_main}
</main>
<script id="oe90-explorer-data" type="application/json">{embedded_json}</script>
<script>{_JS_APP}</script>
</body>
</html>
"""


def generate_explorer(data_dir: Path | str, out_dir: Path | str) -> Dict[str, Any]:
    """Generate ``oe90_hedging_explorer.html`` and ``oe90_explorer_data.json`` offline."""
    d_path = Path(data_dir)
    o_path = Path(out_dir)
    o_path.mkdir(parents=True, exist_ok=True)

    payload = _build_explorer_payload(d_path, o_path)
    data_json_path = o_path / "oe90_explorer_data.json"
    html_path = o_path / "oe90_hedging_explorer.html"

    data_json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    html_content = _render_html(payload)
    html_path.write_text(html_content, encoding="utf-8", newline="\n")

    return {
        "schema_version": EXPLORER_SCHEMA_VERSION,
        "has_data": bool(payload["has_data"]),
        "html_path": str(html_path),
        "json_path": str(data_json_path),
        "html_bytes": len(html_content.encode("utf-8")),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m qtlab_research.oe90_explorer",
        description="Build 100% self-contained offline HTML5 OE-90 dynamic hedging explorer.",
    )
    parser.add_argument("--data-dir", type=str, required=True, help="Directory with oe90_experiment outputs.")
    parser.add_argument("--out", type=str, required=True, help="Output directory for HTML + JSON.")
    args = parser.parse_args(argv)
    res = generate_explorer(args.data_dir, args.out)
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
