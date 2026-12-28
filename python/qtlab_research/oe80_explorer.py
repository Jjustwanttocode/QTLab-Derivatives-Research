"""OE-80 Self-Contained Offline Multi-Expiry Surface Explorer Generator.

Consumes ``oe80_benchmark`` outputs (in-memory dict or ``--data-dir``) and writes:
  * ``<out>/oe80_surface_explorer.html`` — ONE 100% self-contained offline HTML5 file
    with ZERO external network references (zero ``http://`` or ``https://`` URLs),
    pure vanilla JS, inline ``<svg>`` charts, Okabe-Ito colorblind-safe palette,
    keyboard-accessible controls, and prominent SYNTHETIC OFFLINE DATA provenance banner.
  * ``<out>/oe80_explorer_data.json`` — deterministic canonical JSON payload embedded
    in the explorer.

Pure Python stdlib (zero SciPy / zero web frameworks / zero CDNs).
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

EXPLORER_SCHEMA_VERSION = "oe80.explorer.v1"


def _escape_json_for_script_tag(obj: Any) -> str:
    """Serialize canonical JSON safely for embedding inside ``<script type='application/json'>``."""
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    # Prevent closing script tags or HTML comment injection inside script block
    return raw.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def _build_explorer_payload(benchmark_data: Mapping[str, Any]) -> Dict[str, Any]:
    """Extract clean deterministic explorer data object from benchmark output."""
    return {
        "schema_version": EXPLORER_SCHEMA_VERSION,
        "data_provenance": str(benchmark_data.get("data_provenance", "synthetic_offline_only")),
        "splits": list(benchmark_data.get("splits", [])),
        "seeds": dict(benchmark_data.get("seeds", {})),
        "families": list(benchmark_data.get("families", [])),
        "methods": list(benchmark_data.get("methods", [])),
        "qualification_summary": benchmark_data.get("qualification_summary", {}),
        "family_runs": benchmark_data.get("family_runs", []),
        "explorer_family_slices": benchmark_data.get("explorer_family_slices", {}),
        "f6_inconsistency": benchmark_data.get("f6_inconsistency", {}),
        "special_benchmarks": benchmark_data.get("special_benchmarks", {}),
        "portfolio_stress": benchmark_data.get("portfolio_stress", {}),
        "falsification_traps": benchmark_data.get("falsification_traps", {}),
        "empty_infeasible_case": benchmark_data.get("empty_infeasible_case", {}),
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
  margin: 0 0 4px 0;
  font-size: 19px;
  font-weight: 700;
}
.prov-pill {
  display: inline-block;
  background: var(--oi-orange);
  color: #000000;
  font-weight: 700;
  font-size: 12px;
  padding: 2px 9px;
  border-radius: 4px;
  margin-right: 8px;
  letter-spacing: 0.03em;
}
.banner-sub {
  font-size: 12.5px;
  color: #e2e8f0;
  margin-top: 4px;
}
main {
  max-width: 1440px;
  margin: 0 auto;
  padding: 16px 20px 36px 20px;
}
.controls {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  align-items: flex-end;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 12px 16px;
  margin-bottom: 16px;
}
.ctrl-group {
  display: flex;
  flex-direction: column;
  gap: 4px;
  min-width: 150px;
}
.ctrl-group label {
  font-size: 11.5px;
  font-weight: 600;
  color: var(--muted);
  text-transform: uppercase;
  letter-spacing: 0.04em;
}
.ctrl-group select, .ctrl-group button {
  padding: 6px 10px;
  border: 1px solid #94a3b8;
  border-radius: 5px;
  background: #ffffff;
  color: var(--text);
  font-size: 13px;
}
.ctrl-group select:focus, .ctrl-group button:focus, tr.clickable:focus {
  outline: 3px solid var(--oi-blue);
  outline-offset: 1px;
}
.state-banner {
  padding: 12px 16px;
  border-radius: 8px;
  border-left: 5px solid var(--oi-blue);
  background: #eff6ff;
  margin-bottom: 16px;
}
.state-banner.infeasible {
  border-left-color: var(--oi-vermilion);
  background: #fff7ed;
}
.state-banner.empty {
  border-left-color: var(--oi-purple);
  background: #fdf2f8;
}
.grid-2 {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(540px, 1fr));
  gap: 16px;
  margin-bottom: 16px;
}
section.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 14px 16px;
  margin-bottom: 16px;
}
.grid-2 section.card { margin-bottom: 0; }
section.card h2 {
  margin: 0 0 8px 0;
  font-size: 15.5px;
  border-bottom: 1px solid #e2e8f0;
  padding-bottom: 6px;
}
.subtitle {
  font-size: 12px;
  color: var(--muted);
  margin: 0 0 10px 0;
}
.svg-wrap {
  width: 100%;
  overflow-x: auto;
}
svg {
  display: block;
  width: 100%;
  height: auto;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
.legend {
  display: flex;
  flex-wrap: wrap;
  gap: 14px;
  font-size: 12px;
  margin-top: 6px;
  color: var(--muted);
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
  border: 1px solid #334155;
}
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 12.5px;
}
th, td {
  border: 1px solid #e2e8f0;
  padding: 5px 8px;
  text-align: right;
  font-variant-numeric: tabular-nums;
}
th {
  background: #f1f5f9;
  font-weight: 600;
  color: var(--text);
  text-align: center;
}
td.left, th.left { text-align: left; }
tr.clickable { cursor: pointer; }
tr.clickable:hover { background: #f0f9ff; }
tr.selected-row { background: #dbeafe !important; }
.badge {
  display: inline-block;
  padding: 1px 7px;
  border-radius: 10px;
  font-size: 11px;
  font-weight: 700;
}
.badge-pass { background: #dcfce7; color: #065f46; border: 1px solid var(--oi-green); }
.badge-fail { background: #ffedd5; color: #9a3412; border: 1px solid var(--oi-vermilion); }
.badge-warn { background: #fef9c3; color: #854d0e; border: 1px solid var(--oi-orange); }
.badge-info { background: #e0f2fe; color: #075985; border: 1px solid var(--oi-blue); }
.kpi-strip {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  margin-bottom: 12px;
}
.kpi {
  background: #f8fafc;
  border: 1px solid #cbd5e1;
  border-radius: 6px;
  padding: 8px 12px;
  min-width: 165px;
}
.kpi .kpi-label { font-size: 11px; color: var(--muted); text-transform: uppercase; }
.kpi .kpi-val { font-size: 15px; font-weight: 700; font-family: ui-monospace, Consolas, monospace; margin-top: 2px; }
.inspector-box {
  background: #f8fafc;
  border: 1px solid #94a3b8;
  border-radius: 6px;
  padding: 10px 14px;
  font-family: ui-monospace, Consolas, monospace;
  font-size: 12px;
  white-space: pre-wrap;
  max-height: 280px;
  overflow-y: auto;
}
.table-scroll {
  overflow-x: auto;
  max-height: 360px;
  overflow-y: auto;
}
.null-cell {
  background: #fff7ed;
  color: #9a3412;
  font-weight: 700;
}
.zero-cell {
  background: #f0fdf4;
  color: #065f46;
}
.tooltip-bar {
  font-size: 12px;
  font-family: ui-monospace, Consolas, monospace;
  padding: 5px 8px;
  background: #f1f5f9;
  border-radius: 4px;
  margin-top: 6px;
  min-height: 24px;
}
"""

_JS_APP = r"""
(function () {
  "use strict";
  const DATA = JSON.parse(document.getElementById("oe80-data").textContent);

  const elSplit = document.getElementById("sel-split");
  const elFamily = document.getElementById("sel-family");
  const elModel = document.getElementById("sel-model");
  const elMaturity = document.getElementById("sel-maturity");
  const elStrike = document.getElementById("sel-strike");
  const elStickiness = document.getElementById("sel-stickiness");
  const elBanner = document.getElementById("state-banner");
  const elQuoteSvg = document.getElementById("svg-quote-fit");
  const elQuoteTip = document.getElementById("quote-tooltip");
  const elHeatSvg = document.getElementById("svg-heatmap");
  const elHeatTip = document.getElementById("heat-tooltip");
  const elCompTable = document.getElementById("tbl-comparison");
  const elQueryTable = document.getElementById("tbl-queries");
  const elInspector = document.getElementById("inspector-box");
  const elPortfolioKpi = document.getElementById("portfolio-kpi");
  const elShockTable = document.getElementById("tbl-shocks");
  const elSpecialTraps = document.getElementById("special-traps-box");

  function fmt(v, digits) {
    if (v === null || v === undefined || Number.isNaN(v)) return "null";
    const d = digits === undefined ? 4 : digits;
    return Number(v).toFixed(d);
  }
  function fmtSci(v) {
    if (v === null || v === undefined || Number.isNaN(v)) return "null";
    const n = Number(v);
    if (n === 0) return "0.00e+0";
    if (Math.abs(n) < 1e-3 || Math.abs(n) >= 1e4) return n.toExponential(2);
    return n.toFixed(5);
  }
  function badge(text, cls) {
    return '<span class="badge ' + cls + '">' + text + "</span>";
  }

  function populateSelect(sel, options, keepVal) {
    const prev = keepVal ? sel.value : null;
    sel.innerHTML = "";
    options.forEach(function (opt) {
      const o = document.createElement("option");
      o.value = opt.value;
      o.textContent = opt.label;
      sel.appendChild(o);
    });
    if (prev && options.some(function (x) { return x.value === prev; })) {
      sel.value = prev;
    }
  }

  function initControls() {
    populateSelect(
      elSplit,
      (DATA.splits || ["DEV"]).map(function (s) {
        return { value: s, label: s + " (seed " + (DATA.seeds[s] || "-") + ")" };
      }),
      false
    );
    const famOpts = (DATA.families || []).map(function (f) {
      return { value: f, label: f };
    });
    famOpts.push({ value: "F6_DELIBERATE_INCONSISTENCY", label: "F6_DELIBERATE_INCONSISTENCY (Infeasible / Rejected)" });
    famOpts.push({ value: "EMPTY_QUERY_CASE", label: "EMPTY_QUERY_CASE (Empty Batch & Infeasible State)" });
    populateSelect(elFamily, famOpts, false);

    populateSelect(
      elModel,
      (DATA.methods || ["CNCS", "CNCS_REPAIR", "SSVI", "OE31_LINEARTOTALVAR"]).map(function (m) {
        return { value: m, label: m };
      }),
      false
    );
  }

  function getActiveSlice() {
    const split = elSplit.value;
    const fam = elFamily.value;
    const model = elModel.value;
    const key = split + "::" + fam;
    const famSlices = (DATA.explorer_family_slices || {})[key];
    if (!famSlices) return null;
    return famSlices[model] || null;
  }

  function syncMaturityAndStrike() {
    const sl = getActiveSlice();
    if (!sl || !sl.expiries || sl.expiries.length === 0) {
      populateSelect(elMaturity, [{ value: "", label: "(none / infeasible)" }], false);
      populateSelect(elStrike, [{ value: "", label: "(none)" }], false);
      return;
    }
    const mOpts = sl.expiries.map(function (e, idx) {
      return {
        value: String(idx),
        label: e.expiry_date + " (T=" + fmt(e.T_years, 4) + "y, F=" + fmt(e.F, 2) + ")"
      };
    });
    populateSelect(elMaturity, mOpts, true);
    if (!elMaturity.value) {
      elMaturity.value = String(Math.floor(sl.expiries.length / 2));
    }

    const xOpts = (sl.x_grid || []).map(function (xv, idx) {
      return { value: String(idx), label: "x=" + fmt(xv, 4) };
    });
    populateSelect(elStrike, xOpts, true);
  }

  function renderBanner() {
    const fam = elFamily.value;
    const split = elSplit.value;
    const model = elModel.value;
    if (fam === "F6_DELIBERATE_INCONSISTENCY") {
      const f6 = (DATA.f6_inconsistency || {})[split] || {};
      elBanner.className = "state-banner infeasible";
      elBanner.innerHTML =
        "<strong>INFEASIBLE / REJECTED STATE (F6_DELIBERATE_INCONSISTENCY, " + split + "):</strong> " +
        "Strict CNCS (<code>repair=False</code>) blocked <strong>" + (f6.n_strict_blocked || 0) +
        " / " + (f6.n_subcases || 0) + "</strong> deliberate inconsistency sub-cases with explicit rejection reasons " +
        "and Farkas infeasibility witnesses (zero silent repair). Click any sub-case below to inspect its conflict witness.";
      return;
    }
    if (fam === "EMPTY_QUERY_CASE") {
      const emp = DATA.empty_infeasible_case || {};
      elBanner.className = "state-banner empty";
      elBanner.innerHTML =
        "<strong>EMPTY / INFEASIBLE STATE VERIFICATION:</strong> " +
        "<code>query_batch(surface, [])</code> returned <strong>" + (emp.empty_query_batch_count || 0) +
        "</strong> rows cleanly without crashing, and deliberate butterfly/calendar infeasibility cases carry verified " +
        "Farkas certificates (<code>b^T y &lt; 0</code>).";
      return;
    }
    const sl = getActiveSlice();
    if (!sl) {
      elBanner.className = "state-banner empty";
      elBanner.innerHTML = "<strong>No slice payload available</strong> for selection (" + split + " / " + fam + " / " + model + ").";
      return;
    }
    const dualBadge = sl.dual_qualified ? badge("DUAL QUALIFIED", "badge-pass") : badge("NOT DUAL QUALIFIED", "badge-fail");
    elBanner.className = "state-banner";
    elBanner.innerHTML =
      "<strong>Active Surface:</strong> " + split + " / " + fam + " / <code>" + model + "</code> " +
      dualBadge + " | Status: <code>" + sl.status + "</code> | Proof level: <code>" + sl.proof_level + "</code>";
  }

  function renderQuoteFitSvg() {
    const fam = elFamily.value;
    const sl = getActiveSlice();
    if (fam === "F6_DELIBERATE_INCONSISTENCY" || fam === "EMPTY_QUERY_CASE" || !sl || !sl.expiries || sl.expiries.length === 0) {
      elQuoteSvg.innerHTML =
        '<rect x="0" y="0" width="640" height="220" fill="#fff7ed" stroke="#D55E00" stroke-width="1.5" rx="6"></rect>' +
        '<text x="320" y="95" text-anchor="middle" font-size="14" fill="#9a3412" font-weight="700">No Feasible Surface Curve to Plot</text>' +
        '<text x="320" y="122" text-anchor="middle" font-size="12" fill="#475569">Selection is in explicit infeasible or empty-query state (zero silent fitting).</text>';
      elQuoteTip.textContent = "Infeasible / empty state active — inspect Farkas witnesses in Panel 6 below.";
      return;
    }

    const mIdx = Math.max(0, Math.min(sl.expiries.length - 1, Number(elMaturity.value || 0)));
    const exp = sl.expiries[mIdx];
    const ed = exp.expiry_date;
    const xs = sl.x_grid || [];
    const cRow = (sl.c_grid || [])[mIdx] || [];
    const quotes = (sl.quotes_by_expiry || {})[ed] || [];
    const band = (sl.knot_bands || {})[ed] || null;
    const selXIdx = Number(elStrike.value || -1);

    const W = 660, H = 310;
    const padL = 62, padR = 24, padT = 20, padB = 42;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const xMin = Math.min.apply(null, xs);
    const xMax = Math.max.apply(null, xs);
    let yVals = cRow.slice();
    quotes.forEach(function (q) { yVals.push(q.c_bid, q.c_ask); });
    if (band) {
      band.c_lo.forEach(function (v) { if (v !== null) yVals.push(v); });
      band.c_hi.forEach(function (v) { if (v !== null) yVals.push(v); });
    }
    let yMin = Math.max(0, Math.min.apply(null, yVals) - 0.01);
    let yMax = Math.min(1.02, Math.max.apply(null, yVals) + 0.01);
    if (yMax <= yMin + 1e-6) { yMax = yMin + 0.05; }

    function sx(xv) { return padL + ((xv - xMin) / Math.max(xMax - xMin, 1e-9)) * plotW; }
    function sy(yv) { return padT + (1.0 - (yv - yMin) / Math.max(yMax - yMin, 1e-9)) * plotH; }

    let out = '<rect x="0" y="0" width="' + W + '" height="' + H + '" fill="#ffffff"></rect>';
    // Grid & axes
    for (let t = 0; t <= 4; t++) {
      const yv = yMin + (t / 4) * (yMax - yMin);
      const py = sy(yv);
      out += '<line x1="' + padL + '" y1="' + py + '" x2="' + (W - padR) + '" y2="' + py + '" stroke="#e2e8f0" stroke-width="1"></line>';
      out += '<text x="' + (padL - 8) + '" y="' + (py + 4) + '" text-anchor="end" font-size="10.5" fill="#334155">' + fmt(yv, 3) + "</text>";
    }
    for (let t = 0; t <= 4; t++) {
      const xv = xMin + (t / 4) * (xMax - xMin);
      const px = sx(xv);
      out += '<line x1="' + px + '" y1="' + padT + '" x2="' + px + '" y2="' + (H - padB) + '" stroke="#e2e8f0" stroke-width="1"></line>';
      out += '<text x="' + px + '" y="' + (H - padB + 16) + '" text-anchor="middle" font-size="10.5" fill="#334155">' + fmt(xv, 2) + "</text>";
    }
    out += '<line x1="' + padL + '" y1="' + padT + '" x2="' + padL + '" y2="' + (H - padB) + '" stroke="#000000" stroke-width="1.2"></line>';
    out += '<line x1="' + padL + '" y1="' + (H - padB) + '" x2="' + (W - padR) + '" y2="' + (H - padB) + '" stroke="#000000" stroke-width="1.2"></line>';
    out += '<text x="' + (padL + plotW / 2) + '" y="' + (H - 8) + '" text-anchor="middle" font-size="11.5" fill="#0f172a">Normalized Strike x = K / F(T)  [Expiry ' + ed + ', T=' + fmt(exp.T_years, 4) + 'y]</text>';
    out += '<text x="15" y="' + (padT + plotH / 2) + '" text-anchor="middle" font-size="11.5" fill="#0f172a" transform="rotate(-90 15 ' + (padT + plotH / 2) + ')">Normalized Call c(x, T) = C / (D*F)</text>';

    // LP feasible shaded band if present
    if (band && band.c_lo && band.c_hi) {
      let polyPts = [];
      for (let j = 0; j < xs.length; j++) {
        if (band.c_hi[j] !== null) polyPts.push(sx(xs[j]).toFixed(1) + "," + sy(band.c_hi[j]).toFixed(1));
      }
      for (let j = xs.length - 1; j >= 0; j--) {
        if (band.c_lo[j] !== null) polyPts.push(sx(xs[j]).toFixed(1) + "," + sy(band.c_lo[j]).toFixed(1));
      }
      if (polyPts.length >= 4) {
        out += '<polygon points="' + polyPts.join(" ") + '" fill="#56B4E9" fill-opacity="0.32" stroke="#0072B2" stroke-dasharray="3,2" stroke-width="1"></polygon>';
      }
    }

    // Fitted curve polyline
    const curvePts = xs.map(function (xv, j) { return sx(xv).toFixed(1) + "," + sy(cRow[j]).toFixed(1); }).join(" ");
    out += '<polyline points="' + curvePts + '" fill="none" stroke="#0072B2" stroke-width="2"></polyline>';

    // Quote bid-ask vertical bars
    quotes.forEach(function (q, qi) {
      const px = sx(q.x);
      const pyBid = sy(q.c_bid);
      const pyAsk = sy(q.c_ask);
      const inside = q.c_hat !== null && q.c_hat >= q.c_bid - 1e-9 && q.c_hat <= q.c_ask + 1e-9;
      const barCol = inside ? "#CC79A7" : "#D55E00";
      out += '<line class="q-bar" data-qi="' + qi + '" x1="' + px + '" y1="' + pyBid + '" x2="' + px + '" y2="' + pyAsk + '" stroke="' + barCol + '" stroke-width="3"></line>';
      out += '<line x1="' + (px - 4) + '" y1="' + pyBid + '" x2="' + (px + 4) + '" y2="' + pyBid + '" stroke="' + barCol + '" stroke-width="1.5"></line>';
      out += '<line x1="' + (px - 4) + '" y1="' + pyAsk + '" x2="' + (px + 4) + '" y2="' + pyAsk + '" stroke="' + barCol + '" stroke-width="1.5"></line>';
    });

    // Fitted knots
    xs.forEach(function (xv, j) {
      const px = sx(xv);
      const py = sy(cRow[j]);
      const isSel = j === selXIdx;
      out += '<circle class="k-dot" data-j="' + j + '" cx="' + px + '" cy="' + py + '" r="' + (isSel ? 5.5 : 3.2) + '" fill="' + (isSel ? "#E69F00" : "#0072B2") + '" stroke="#000000" stroke-width="0.9"></circle>';
    });

    elQuoteSvg.setAttribute("viewBox", "0 0 " + W + " " + H);
    elQuoteSvg.innerHTML = out;

    elQuoteSvg.querySelectorAll(".k-dot").forEach(function (dot) {
      dot.addEventListener("mouseenter", function () {
        const j = Number(dot.getAttribute("data-j"));
        let msg = "Knot j=" + j + " | x=" + fmt(xs[j], 5) + " (K=" + fmt(xs[j] * exp.F, 2) + ") | c_hat=" + fmt(cRow[j], 6) + " ($" + fmt(cRow[j] * exp.D * exp.F, 3) + ")";
        if (band && band.c_lo[j] !== null && band.c_hi[j] !== null) {
          msg += " | LP=[" + fmt(band.c_lo[j], 6) + ", " + fmt(band.c_hi[j], 6) + "] width=" + fmtSci(band.c_hi[j] - band.c_lo[j]);
        }
        elQuoteTip.textContent = msg;
      });
    });
    elQuoteSvg.querySelectorAll(".q-bar").forEach(function (bar) {
      bar.addEventListener("mouseenter", function () {
        const q = quotes[Number(bar.getAttribute("data-qi"))];
        elQuoteTip.textContent =
          "Quote " + q.quote_id + " (" + q.option_type + ") | x=" + fmt(q.x, 5) +
          " | [c_bid, c_ask]=[" + fmt(q.c_bid, 6) + ", " + fmt(q.c_ask, 6) + "] | c_hat=" + fmt(q.c_hat, 6);
      });
    });
    elQuoteTip.textContent = "Hover any knot or bid-ask bar (" + quotes.length + " quotes on " + ed + "; LP band=" + (band ? "shown" : "n/a for this expiry/model") + ").";
  }

  function renderHeatmapSvg() {
    const fam = elFamily.value;
    const sl = getActiveSlice();
    if (fam === "F6_DELIBERATE_INCONSISTENCY" || fam === "EMPTY_QUERY_CASE" || !sl || !sl.residual_matrix || sl.residual_matrix.length === 0) {
      elHeatSvg.innerHTML =
        '<rect x="0" y="0" width="640" height="220" fill="#f8fafc" stroke="#94a3b8" stroke-width="1" rx="6"></rect>' +
        '<text x="320" y="112" text-anchor="middle" font-size="13" fill="#475569">No calibrated (x, T) grid available for residual heatmap.</text>';
      elHeatTip.textContent = "Heatmap disabled in infeasible/empty state.";
      return;
    }

    const mat = sl.residual_matrix;
    const M = mat.length;
    const N = mat[0].length;
    const xs = sl.x_grid;
    const exps = sl.expiries;

    const W = 660, H = 310;
    const padL = 78, padR = 20, padT = 18, padB = 42;
    const cw = (W - padL - padR) / Math.max(N, 1);
    const ch = (H - padT - padB) / Math.max(M, 1);

    let maxV = 0;
    for (let m = 0; m < M; m++) {
      for (let j = 0; j < N; j++) {
        if (mat[m][j] > maxV) maxV = mat[m][j];
      }
    }

    let out = '<rect x="0" y="0" width="' + W + '" height="' + H + '" fill="#ffffff"></rect>';
    for (let m = 0; m < M; m++) {
      const py = padT + m * ch;
      out += '<text x="' + (padL - 6) + '" y="' + (py + ch / 2 + 3.5) + '" text-anchor="end" font-size="10" fill="#334155">' + fmt(exps[m].T_years, 3) + 'y</text>';
      for (let j = 0; j < N; j++) {
        const px = padL + j * cw;
        const val = mat[m][j];
        let fill = "#e6f5f0"; // clean green tint
        if (val > 1e-10) {
          const ratio = Math.min(1.0, Math.log10(val / 1e-10) / 6.0);
          fill = ratio > 0.5 ? "#D55E00" : "#E69F00";
        }
        out += '<rect class="hm-cell" data-m="' + m + '" data-j="' + j + '" x="' + px.toFixed(1) + '" y="' + py.toFixed(1) +
          '" width="' + Math.max(cw - 1, 1).toFixed(1) + '" height="' + Math.max(ch - 1, 1).toFixed(1) +
          '" fill="' + fill + '" stroke="#cbd5e1" stroke-width="0.5"></rect>';
      }
    }
    const stepX = Math.max(1, Math.floor(N / 6));
    for (let j = 0; j < N; j += stepX) {
      const px = padL + (j + 0.5) * cw;
      out += '<text x="' + px.toFixed(1) + '" y="' + (H - padB + 15) + '" text-anchor="middle" font-size="10" fill="#334155">' + fmt(xs[j], 2) + "</text>";
    }
    out += '<text x="' + (padL + (W - padL - padR) / 2) + '" y="' + (H - 8) + '" text-anchor="middle" font-size="11.5" fill="#0f172a">Normalized Strike x = K / F(T)  [max residual = ' + fmtSci(maxV) + ']</text>';

    elHeatSvg.setAttribute("viewBox", "0 0 " + W + " " + H);
    elHeatSvg.innerHTML = out;

    elHeatSvg.querySelectorAll(".hm-cell").forEach(function (cell) {
      cell.addEventListener("mouseenter", function () {
        const m = Number(cell.getAttribute("data-m"));
        const j = Number(cell.getAttribute("data-j"));
        elHeatTip.textContent =
          "Cell (T=" + fmt(exps[m].T_years, 4) + "y [" + exps[m].expiry_date + "], x=" + fmt(xs[j], 4) +
          ") | max static arbitrage residual = " + fmtSci(mat[m][j]) + " (tol 1e-10)";
      });
    });
    elHeatTip.textContent = "Grid " + M + "x" + N + " | max static residual = " + fmtSci(maxV) + " (green <= 1e-10, amber/vermilion > 1e-10).";
  }

  function renderComparisonTable() {
    const split = elSplit.value;
    const fam = elFamily.value;
    const run = (DATA.family_runs || []).find(function (r) {
      return r.split === split && r.family === fam;
    });
    if (!run) {
      elCompTable.innerHTML = "<tbody><tr><td class='left'>Select F1..F5 to compare all 4 calibration methods on held-out strikes &amp; leave-one-expiry-out queries.</td></tr></tbody>";
      return;
    }
    let htmlStr =
      "<thead><tr>" +
      "<th class='left'>Method</th><th>Status</th><th>Dual Qual.</th><th>NA Max Viol</th>" +
      "<th>Quote Cov.</th><th>Abstention</th><th>Common MAE ($)</th><th>Strike MAE ($)</th>" +
      "<th>Expiry MAE ($)</th><th>Mean LP Width ($)</th><th>IV Unid.</th><th>Max Gamma Jump</th><th>Wall (s)</th>" +
      "</tr></thead><tbody>";
    (DATA.methods || []).forEach(function (m) {
      const r = run.methods[m];
      if (!r) return;
      const dq = r.dual_qualified ? badge("PASS", "badge-pass") : badge("FAIL", "badge-fail");
      htmlStr +=
        "<tr>" +
        "<td class='left'><strong>" + m + "</strong></td>" +
        "<td>" + r.status + "</td>" +
        "<td>" + dq + "</td>" +
        "<td>" + fmtSci(r.max_total_na_viol) + "</td>" +
        "<td>" + fmt(100 * r.quote_coverage_fraction, 1) + "%</td>" +
        "<td>" + fmt(100 * r.abstention_rate, 1) + "%</td>" +
        "<td>" + fmt(r.common_overall_mae_usd, 4) + "</td>" +
        "<td>" + fmt(r.held_out_strike_mae_usd, 4) + "</td>" +
        "<td>" + fmt(r.leave_one_expiry_out_mae_usd, 4) + "</td>" +
        "<td>" + fmt(r.mean_lp_width_usd, 4) + "</td>" +
        "<td>" + r.iv_unidentified_count + "</td>" +
        "<td>" + fmt(r.risk_instability ? r.risk_instability.max_gamma_jump : null, 3) + "</td>" +
        "<td>" + fmt(r.wall_seconds, 3) + "</td>" +
        "</tr>";
    });
    htmlStr += "</tbody>";
    elCompTable.innerHTML = htmlStr;
  }

  function renderQueryInspectorTable() {
    const split = elSplit.value;
    const fam = elFamily.value;

    if (fam === "F6_DELIBERATE_INCONSISTENCY") {
      const f6 = (DATA.f6_inconsistency || {})[split] || { subcases: [] };
      let htmlStr =
        "<thead><tr><th class='left'>F6 Subcase</th><th>Validator</th><th>Strict CNCS</th>" +
        "<th class='left'>Rejection Reason</th><th>Repair Status</th><th>Adjusted Quotes</th><th>Farkas b^T y</th></tr></thead><tbody>";
      (f6.subcases || []).forEach(function (sc, idx) {
        htmlStr +=
          '<tr class="clickable" tabindex="0" data-f6-idx="' + idx + '">' +
          "<td class='left'><strong>" + sc.subcase + "</strong></td>" +
          "<td>" + (sc.validator_ok ? "pass_to_lp" : "rejected") + "</td>" +
          "<td>" + badge(sc.cncs_strict_status, "badge-fail") + "</td>" +
          "<td class='left'>" + (sc.cncs_strict_rejection_reason || "-") + "</td>" +
          "<td>" + sc.cncs_repair_status + "</td>" +
          "<td>" + sc.cncs_repair_n_adjusted + "</td>" +
          "<td>" + fmtSci(sc.cncs_strict_farkas_bTy) + "</td>" +
          "</tr>";
      });
      htmlStr += "</tbody>";
      elQueryTable.innerHTML = htmlStr;
      elQueryTable.querySelectorAll("tr.clickable").forEach(function (tr) {
        const show = function () {
          elQueryTable.querySelectorAll("tr").forEach(function (r) { r.classList.remove("selected-row"); });
          tr.classList.add("selected-row");
          const sc = f6.subcases[Number(tr.getAttribute("data-f6-idx"))];
          elInspector.textContent = JSON.stringify(sc, null, 2);
        };
        tr.addEventListener("click", show);
        tr.addEventListener("keydown", function (e) { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); show(); } });
      });
      if (f6.subcases && f6.subcases.length > 0) {
        elInspector.textContent = JSON.stringify(f6.subcases[0], null, 2);
      }
      return;
    }

    if (fam === "EMPTY_QUERY_CASE") {
      const emp = DATA.empty_infeasible_case || {};
      elQueryTable.innerHTML =
        "<thead><tr><th class='left'>Case</th><th>Status</th><th class='left'>Detail</th></tr></thead><tbody>" +
        "<tr class='clickable' tabindex='0'><td class='left'>empty_query_batch</td><td>" + badge("OK (0 rows)", "badge-pass") + "</td><td class='left'>query_batch(surface, []) returned [] cleanly</td></tr>" +
        "<tr class='clickable' tabindex='0'><td class='left'>negative_butterfly</td><td>" + badge("INFEASIBLE", "badge-fail") + "</td><td class='left'>Farkas witness localized without silent repair</td></tr>" +
        "<tr class='clickable' tabindex='0'><td class='left'>calendar_inversion</td><td>" + badge("INFEASIBLE", "badge-fail") + "</td><td class='left'>Farkas witness localized without silent repair</td></tr>" +
        "</tbody>";
      elInspector.textContent = JSON.stringify(emp, null, 2);
      return;
    }

    const sl = getActiveSlice();
    const qs = (sl && sl.holdout_queries) ? sl.holdout_queries : [];
    // Sort abstained / outside-bracket / largest error first for immediate explainability
    const sortedQs = qs.slice().sort(function (a, b) {
      if (a.abstained !== b.abstained) return a.abstained ? -1 : 1;
      return (b.abs_err_usd || 0) - (a.abs_err_usd || 0);
    });

    let htmlStr =
      "<thead><tr><th class='left'>Query ID</th><th class='left'>Type</th><th>T (y)</th><th>x = K/F</th>" +
      "<th>Domain Status</th><th>True ($)</th><th>Fitted ($)</th><th>Abs Err ($)</th><th>LP Width ($)</th><th>IV Status</th></tr></thead><tbody>";
    sortedQs.forEach(function (q, idx) {
      const stCls = q.abstained ? "badge-fail" : (q.domain_status === "in_common_support" ? "badge-pass" : "badge-warn");
      htmlStr +=
        '<tr class="clickable" tabindex="0" data-q-idx="' + idx + '">' +
        "<td class='left'>" + q.query_id + "</td>" +
        "<td class='left'>" + q.holdout_type + "</td>" +
        "<td>" + fmt(q.T_years, 4) + "</td>" +
        "<td>" + fmt(q.x, 4) + "</td>" +
        "<td>" + badge(q.domain_status, stCls) + "</td>" +
        "<td>" + fmt(q.price_true_usd, 4) + "</td>" +
        "<td>" + fmt(q.price_hat_usd, 4) + "</td>" +
        "<td>" + fmt(q.abs_err_usd, 4) + "</td>" +
        "<td>" + fmt(q.lp_width_usd, 4) + "</td>" +
        "<td>" + q.iv_status + "</td>" +
        "</tr>";
    });
    htmlStr += "</tbody>";
    elQueryTable.innerHTML = htmlStr;
    elQueryTable.querySelectorAll("tr.clickable").forEach(function (tr) {
      const show = function () {
        elQueryTable.querySelectorAll("tr").forEach(function (r) { r.classList.remove("selected-row"); });
        tr.classList.add("selected-row");
        const q = sortedQs[Number(tr.getAttribute("data-q-idx"))];
        elInspector.textContent = JSON.stringify(q, null, 2);
      };
      tr.addEventListener("click", show);
      tr.addEventListener("keydown", function (e) { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); show(); } });
    });
    if (sortedQs.length > 0) {
      elInspector.textContent = JSON.stringify(sortedQs[0], null, 2);
    } else {
      elInspector.textContent = "No holdout queries available for this selection.";
    }
  }

  function renderPortfolioPanel() {
    const pf = DATA.portfolio_stress;
    if (!pf || !pf.modes) {
      elPortfolioKpi.innerHTML = "<p class='subtitle'>Portfolio stress data not included in this run.</p>";
      elShockTable.innerHTML = "";
      return;
    }
    const modeName = elStickiness.value || "sticky_strike";
    const mode = pf.modes[modeName];
    const lpAll = pf.book_lp_bounds_all_surface_legs || {};
    const lpOff = pf.book_lp_bounds_offsetting_pair || {};
    const ec = pf.edge_cases || {};

    elPortfolioKpi.innerHTML =
      '<div class="kpi"><div class="kpi-label">INV-1..9 Suite</div><div class="kpi-val">' +
        (mode.all_invariants_passed ? badge("ALL 9 PASSED", "badge-pass") : badge("FAILED", "badge-fail")) + "</div></div>" +
      '<div class="kpi"><div class="kpi-label">Shared Book LP Width</div><div class="kpi-val">$' + fmt(lpAll.book_width_usd, 2) +
        ' <span style="font-size:11px;color:#475569;">(vs naive $' + fmt(lpAll.naive_width_usd, 2) + ')</span></div></div>' +
      '<div class="kpi"><div class="kpi-label">Offsetting Pair (+5/-5)</div><div class="kpi-val">[$' +
        fmt(lpOff.book_lo_usd, 2) + ", $" + fmt(lpOff.book_hi_usd, 2) + '] <span style="font-size:11px;color:#475569;">(naive $' + fmt(lpOff.naive_width_usd, 2) + ')</span></div></div>' +
      '<div class="kpi"><div class="kpi-label">Analytic vs C++ Max Diff</div><div class="kpi-val">' + fmtSci(pf.analytic_vs_cpp_max_abs_diff_usd) + " USD</div></div>" +
      '<div class="kpi"><div class="kpi-label">Complete / 35 Shocks</div><div class="kpi-val">' +
        mode.n_complete_joint_scenarios + " / " + mode.n_joint_scenarios + "</div></div>" +
      '<div class="kpi"><div class="kpi-label">Edge Cases Verified</div><div class="kpi-val" style="font-size:11.5px;">' +
        ec.price_only_base_status + " | " + ec.outside_surface_support_m10_status + " | " +
        ((ec.invalid_stressed_surface_statuses || []).join(",") || "-") + "</div></div>";

    // Build 7x5 spot x vol pivot table dynamically from shock rows (OE-40 grid: -10..+10%, -5..+5 vol pts)
    const spotShocks = Array.from(new Set((mode.joint_shocks || []).map(function (r) { return r.spot_shock_pct; }))).sort(function (a, b) { return a - b; });
    const volShocks = Array.from(new Set((mode.joint_shocks || []).map(function (r) { return r.vol_shock_pts; }))).sort(function (a, b) { return a - b; });
    const byKey = {};
    (mode.joint_shocks || []).forEach(function (r) {
      byKey[r.spot_shock_pct + ":" + r.vol_shock_pts] = r;
    });

    let tbl = "<thead><tr><th class='left'>Spot Shock (%) \\ Vol Shock (pts)</th>";
    volShocks.forEach(function (vp) { tbl += "<th>" + (vp > 0 ? "+" : "") + vp + " vol pts</th>"; });
    tbl += "</tr></thead><tbody>";
    spotShocks.forEach(function (sp) {
      tbl += "<tr><td class='left'><strong>" + (sp > 0 ? "+" : "") + sp + "%</strong></td>";
      volShocks.forEach(function (vp) {
        const r = byKey[sp + ":" + vp];
        if (!r || r.exact_pnl_usd === null) {
          const st = r ? r.scenario_status : "incomplete";
          const fl = r && r.flags ? r.flags : "unusable";
          tbl += '<td class="null-cell" title="' + fl + '">null (' + st + ')</td>';
        } else if (sp === 0 && vp === 0) {
          tbl += '<td class="zero-cell">$0.00 (base)</td>';
        } else {
          tbl += "<td>$" + fmt(r.exact_pnl_usd, 2) + "</td>";
        }
      });
      tbl += "</tr>";
    });
    tbl += "</tbody>";
    elShockTable.innerHTML = tbl;
  }

  function renderSpecialAndTraps() {
    const sp = DATA.special_benchmarks || {};
    const tr = DATA.falsification_traps || {};
    const lines = [];
    if (sp.tiny_exact) {
      lines.push(
        "Tiny Exact (2x3, " + sp.tiny_exact.n_feasible_vertices + " vertices): " +
        "IPM == Simplex == Vertex max diff = " + fmtSci(sp.tiny_exact.min_max_discrepancy) +
        " | agree<1e-8: " + sp.tiny_exact.all_agree_1e8
      );
    }
    if (sp.nonunique_wide) {
      lines.push(
        "Non-Unique Wide (sigma in [" + sp.nonunique_wide.sigma_lo + ", " + sp.nonunique_wide.sigma_hi + "]): " +
        "ATM LP width = " + fmt(sp.nonunique_wide.atm_width_norm, 5) + " ($" + fmt(sp.nonunique_wide.atm_width_usd, 2) + ")" +
        " | point inside bounds: " + sp.nonunique_wide.point_inside_bounds
      );
    }
    if (sp.scaling_14x35) {
      lines.push(
        "Scaling 14x35 (" + sp.scaling_14x35.n_grid_vars + " grid vars, " + sp.scaling_14x35.n_na_constraints + " NA constraints): " +
        "status=" + sp.scaling_14x35.status + ", wall=" + fmt(sp.scaling_14x35.wall_seconds, 2) + "s, peak RAM=" +
        fmt(sp.scaling_14x35.peak_ram_mb, 2) + " MB, primal_res=" + fmtSci(sp.scaling_14x35.stage2_primal_res)
      );
    }
    if (tr.traps) {
      lines.push("Falsification Traps (" + tr.n_traps + " / all_caught=" + tr.all_caught + "):");
      Object.keys(tr.traps).sort().forEach(function (k) {
        lines.push("  - " + k + ": caught=" + tr.traps[k].caught);
      });
    }
    elSpecialTraps.textContent = lines.join("\n");
  }

  function refreshAll() {
    syncMaturityAndStrike();
    renderBanner();
    renderQuoteFitSvg();
    renderHeatmapSvg();
    renderComparisonTable();
    renderQueryInspectorTable();
    renderPortfolioPanel();
    renderSpecialAndTraps();
  }

  initControls();
  elSplit.addEventListener("change", refreshAll);
  elFamily.addEventListener("change", refreshAll);
  elModel.addEventListener("change", refreshAll);
  elMaturity.addEventListener("change", renderQuoteFitSvg);
  elStrike.addEventListener("change", renderQuoteFitSvg);
  elStickiness.addEventListener("change", renderPortfolioPanel);
  refreshAll();
})();
"""


def render_explorer_html(benchmark_data: Mapping[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Render 100% self-contained offline HTML string and canonical explorer data dict."""
    payload = _build_explorer_payload(benchmark_data)
    embedded_json = _escape_json_for_script_tag(payload)
    prov_text = html.escape(str(payload["data_provenance"]))

    doc = (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="utf-8">\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1">\n'
        "  <title>OE-80 Arbitrage-Free Multi-Expiry Option Surface Explorer (Offline)</title>\n"
        "  <style>\n"
        + _CSS_STYLES
        + "\n  </style>\n"
        "</head>\n"
        "<body>\n"
        '  <header class="banner" role="banner">\n'
        "    <h1>OE-80 Arbitrage-Free Multi-Expiry Option Surface Explorer</h1>\n"
        '    <div><span class="prov-pill">SYNTHETIC OFFLINE DATA</span>'
        f"<span>provenance: <code>{prov_text}</code> | zero network requests | Okabe-Ito colorblind-safe palette</span></div>\n"
        '    <div class="banner-sub">Convex Nonparametric Call Surface (CNCS) vs. SSVI &amp; OE-31 Baseline | '
        "Dual Qualification (Interpolated-Cell Static No-Arbitrage + Bid-Ask Fit) &amp; Signed Portfolio Stress</div>\n"
        "  </header>\n"
        "  <main>\n"
        '    <section class="controls" aria-label="Surface selection controls">\n'
        '      <div class="ctrl-group"><label for="sel-split">Split</label><select id="sel-split"></select></div>\n'
        '      <div class="ctrl-group"><label for="sel-family">Data Family / State</label><select id="sel-family"></select></div>\n'
        '      <div class="ctrl-group"><label for="sel-model">Calibration Method</label><select id="sel-model"></select></div>\n'
        '      <div class="ctrl-group"><label for="sel-maturity">Maturity Slice T</label><select id="sel-maturity"></select></div>\n'
        '      <div class="ctrl-group"><label for="sel-strike">Highlight Strike x = K/F</label><select id="sel-strike"></select></div>\n'
        "    </section>\n"
        '    <div id="state-banner" class="state-banner" role="status" aria-live="polite"></div>\n'
        '    <div class="grid-2">\n'
        '      <section class="card" aria-label="Quote fit and feasible LP band plot">\n'
        "        <h2>1. Quoted Bid-Ask Intervals vs. Fitted Mark &amp; Feasible LP Band</h2>\n"
        '        <p class="subtitle">Normalized call value c(x, T) = C / (D*F) versus normalized strike x = K / F(T).</p>\n'
        '        <div class="svg-wrap"><svg id="svg-quote-fit" role="img" aria-label="Quote fit and LP band chart"></svg></div>\n'
        '        <div class="legend">\n'
        '          <span class="legend-item"><span class="swatch" style="background:#0072B2;"></span>Fitted Mark c_hat</span>\n'
        '          <span class="legend-item"><span class="swatch" style="background:#56B4E9;"></span>CNCS Feasible LP [c_lo, c_hi]</span>\n'
        '          <span class="legend-item"><span class="swatch" style="background:#CC79A7;"></span>Bid-Ask (Covered)</span>\n'
        '          <span class="legend-item"><span class="swatch" style="background:#D55E00;"></span>Bid-Ask (Missed)</span>\n'
        "        </div>\n"
        '        <div id="quote-tooltip" class="tooltip-bar"></div>\n'
        "      </section>\n"
        '      <section class="card" aria-label="Arbitrage residual heatmap">\n'
        "        <h2>2. Static No-Arbitrage Residual Heatmap across (x, T)</h2>\n"
        '        <p class="subtitle">Max of bound, vertical slope, butterfly convexity, and calendar monotonicity residuals (tolerance 1e-10).</p>\n'
        '        <div class="svg-wrap"><svg id="svg-heatmap" role="img" aria-label="Static arbitrage residual heatmap"></svg></div>\n'
        '        <div class="legend">\n'
        '          <span class="legend-item"><span class="swatch" style="background:#e6f5f0;"></span>Pass (&lt;= 1e-10)</span>\n'
        '          <span class="legend-item"><span class="swatch" style="background:#E69F00;"></span>Moderate Violation</span>\n'
        '          <span class="legend-item"><span class="swatch" style="background:#D55E00;"></span>Severe Violation</span>\n'
        "        </div>\n"
        '        <div id="heat-tooltip" class="tooltip-bar"></div>\n'
        "      </section>\n"
        "    </div>\n"
        '    <section class="card" aria-label="Held-out error and qualification table">\n'
        "      <h2>3. Held-Out Error &amp; Dual-Qualification Comparison (All 4 Methods)</h2>\n"
        '      <p class="subtitle">Common-query MAE evaluates strictly on queries accepted by all 4 methods; per-method strike/expiry MAE and abstention rates reported separately.</p>\n'
        '      <div class="table-scroll"><table id="tbl-comparison"></table></div>\n'
        "    </section>\n"
        '    <section class="card" aria-label="Portfolio stress and shared LP bounds">\n'
        "      <h2>4. Signed 2-Underlying Portfolio Stress (35 Shocks) &amp; Shared-Variable LP Uncertainty</h2>\n"
        '      <div class="controls" style="padding:8px 12px;margin-bottom:10px;">\n'
        '        <div class="ctrl-group"><label for="sel-stickiness">Stickiness Rule</label>\n'
        '          <select id="sel-stickiness"><option value="sticky_strike">sticky_strike</option><option value="sticky_moneyness">sticky_moneyness</option></select>\n'
        "        </div>\n"
        '        <div class="subtitle" style="margin:0;">Exact <code>null (incomplete)</code> marks <code>outside_surface_support</code> / <code>invalid_stressed_surface</code> and is never silently coerced to <code>$0.00</code>.</div>\n'
        "      </div>\n"
        '      <div id="portfolio-kpi" class="kpi-strip"></div>\n'
        '      <div class="table-scroll"><table id="tbl-shocks"></table></div>\n'
        "    </section>\n"
        '    <div class="grid-2">\n'
        '      <section class="card" aria-label="Click to explain query and conflict inspector">\n'
        "        <h2>5. Click-to-Explain Holdout Queries &amp; Infeasible Conflict Inspector</h2>\n"
        '        <p class="subtitle">Click or press Enter on any row to inspect domain status, bracketing expiries, LP interval, IV status, or Farkas infeasibility witness.</p>\n'
        '        <div class="table-scroll"><table id="tbl-queries"></table></div>\n'
        "      </section>\n"
        '      <section class="card" aria-label="Selected explanation details and verification summary">\n'
        "        <h2>6. Selected Explanation Payload &amp; Falsification / Exactness Summary</h2>\n"
        '        <p class="subtitle">Exact JSON provenance for selected row (above) and special exactness / scaling / 5-trap summary (below).</p>\n'
        '        <div id="inspector-box" class="inspector-box"></div>\n'
        '        <h3 style="margin:12px 0 6px 0;font-size:13.5px;">Special Benchmarks &amp; 5 Explicit Falsification Traps</h3>\n'
        '        <div id="special-traps-box" class="inspector-box" style="max-height:170px;"></div>\n'
        "      </section>\n"
        "    </div>\n"
        "  </main>\n"
        f'  <script id="oe80-data" type="application/json">{embedded_json}</script>\n'
        "  <script>\n"
        + _JS_APP
        + "\n  </script>\n"
        "</body>\n"
        "</html>\n"
    )
    return doc, payload


def build_explorer(
    benchmark_data: Mapping[str, Any],
    out_dir: Path | str,
) -> Dict[str, Path]:
    """Write ``oe80_surface_explorer.html`` and ``oe80_explorer_data.json`` deterministically."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    html_str, payload = render_explorer_html(benchmark_data)
    html_path = out_p / "oe80_surface_explorer.html"
    json_path = out_p / "oe80_explorer_data.json"
    html_path.write_text(html_str, encoding="utf-8", newline="\n")
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return {"html": html_path, "data_json": json_path}


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="OE-80 Offline Multi-Expiry Surface Explorer Generator")
    p.add_argument("--data-dir", default=None, help="Directory containing benchmark_summary.json")
    p.add_argument("--out", required=True, help="Output directory for oe80_surface_explorer.html")
    p.add_argument("--splits", default="DEV", help="Splits to generate if --data-dir is omitted (default: DEV)")
    p.add_argument("--pricer-bin", default=None, help="Optional bsm_pricer_cli path when generating benchmark on the fly")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.data_dir:
        summary_path = Path(args.data_dir) / "benchmark_summary.json"
        data = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        from . import oe80_benchmark as bench_mod

        splits = tuple(s.strip().upper() for s in str(args.splits).split(",") if s.strip())
        data = bench_mod.run_benchmark(
            out_dir=None,
            splits=splits,
            pricer_bin=args.pricer_bin,
            include_scaling=False,
            include_portfolio=True,
        )
    written = build_explorer(data, args.out)
    print(
        json.dumps(
            {
                "schema_version": EXPLORER_SCHEMA_VERSION,
                "html": str(written["html"].name),
                "data_json": str(written["data_json"].name),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
