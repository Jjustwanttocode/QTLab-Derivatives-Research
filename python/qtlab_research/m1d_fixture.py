"""Committed SYNTHETIC offline inputs for the M1D pipeline (never real market data).

* ``original_9`` + ``SPY``: exactly the deterministic M1C fixture (``m1c_fixture``): NVDA split, MSFT regime flip, PG missing
  weeks, MRK adjusted roots / duplicate key, JNJ without quote sizes, ABBV with no data at all.
* ``additional_6`` (AMD TSLA COIN PLTR MSTR MARA, group ``Extension``): the compact spec
  ``fixtures/m1d_offline_fixture.json`` expanded with the M1C generators, covering every volatility bucket, a 9-for-1
  *stock dividend* (MSTR, = x10 split), two forward splits under different keys (MARA, cumulative x6) and sparse option weeks.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from . import m1b_data as md
from . import m1b_fixture as m1bfx
from . import m1c_data as cd
from . import m1c_fixture as m1cfx
from . import m1d_data as dd
from .m1c_data import M1CInputs, TickerInputs

FIXTURE_PATH = md.FIXTURE_DIR / "m1d_offline_fixture.json"
WARNING = m1cfx.WARNING


def load_spec(path: Path | str = FIXTURE_PATH) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def effective_splits(ts: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Spec ``splits`` plus every ``stock_dividends`` entry converted to ``new_rate = 1 + rate`` (old_rate 1)."""
    out = [dict(s) for s in ts.get("splits", [])]
    out += [{"ex_date": s["ex_date"], "old_rate": 1, "new_rate": 1.0 + float(s["rate"]), "kind": "stock_dividends"}
            for s in ts.get("stock_dividends", [])]
    return out


def load_offline_inputs(tickers: Optional[Sequence[str]] = None, spec_path: Path | str = FIXTURE_PATH) -> M1CInputs:
    """Deterministic synthetic :class:`M1CInputs` for ``tickers`` (default: the 15 equities + SPY)."""
    spec = load_spec(spec_path)
    tickers = list(tickers) if tickers else list(dd.ALL_TICKERS)
    legacy = [t for t in tickers if t not in dd.ADDITIONAL_6]
    base_tickers = m1cfx.load_offline_inputs(legacy).tickers if legacy else {}
    out: Dict[str, TickerInputs] = {}
    for t in tickers:
        if t not in dd.ADDITIONAL_6:
            out[t] = base_tickers[t]
            continue
        ts = spec["tickers"].get(t)
        if ts is None or ts.get("absent"):
            out[t] = TickerInputs(t, dd.EXTENSION_GROUP, notes=["options_cache_missing", "bars_adj_raw_missing",
                                                                 "bars_adj_all_missing", "corporate_actions_missing"])
            continue
        eff = dict(ts, splits=effective_splits(ts))
        bars = m1cfx.synth_bars(eff, spec["bars"])
        out[t] = TickerInputs(t, dd.EXTENSION_GROUP, m1cfx.synth_chain(t, eff, spec["options"], bars["raw"]), bars["raw"],
                              bars["adj"], m1cfx.synth_dividends(eff), m1cfx.synth_splits(eff), [], [])
    prov = {"warning": WARNING, "fixture": FIXTURE_PATH.name, "label": spec["label"],
            "original_9_and_spy": "m1c_offline_fixture (synthetic)"}
    return M1CInputs(out, m1bfx.synthetic_treasury(), prov)


# --------------------------------------------------------------------------------------
# Write a synthetic *cache directory* (exercises the real cache loaders in tests)
# --------------------------------------------------------------------------------------
def write_cache(data_dir: Path | str, inputs: M1CInputs, spec_path: Path | str = FIXTURE_PATH,
                duplicate_listing: bool = True) -> Path:
    """Materialise ``inputs`` in the documented M1D cache layout (synthetic; for loader tests).

    original_9 + SPY go to ``m1c/`` (via the M1C writer); additional_6 to ``m1d/`` with their corporate actions in
    ``m1d/corporate_actions_m1d_2021_2026.json`` using the listing key recorded in the spec (``stock_dividends`` for MSTR,
    ``forward_splits`` / ``stock_splits`` for MARA).  ``duplicate_listing`` repeats MARA's first split under ``splits`` to
    exercise de-duplication.
    """
    data_dir = Path(data_dir)
    spec = load_spec(spec_path)
    legacy = M1CInputs({t: ti for t, ti in inputs.tickers.items() if t not in dd.ADDITIONAL_6}, inputs.treasury, {})
    m1cfx.write_cache(data_dir, legacy)
    m1d = data_dir / dd.M1D_SUBDIR
    (m1d / dd.OPTIONS_SUBDIR).mkdir(parents=True, exist_ok=True)
    corp: Dict[str, List[Dict[str, Any]]] = {"cash_dividends": []}
    for t in dd.ADDITIONAL_6:
        ti = inputs.tickers.get(t)
        if ti is None or ti.options is None or ti.raw_bars is None or ti.adj_bars is None:
            continue
        m1cfx._options_csv(ti.options).to_csv(m1d / dd.OPTIONS_SUBDIR / f"{t}_options_2024_2025.csv", index=False)
        (m1d / f"{t}_1Day_sip_adj-raw_2023-11-01_2026-01-05.json").write_text(json.dumps(m1cfx.bars_to_json(ti.raw_bars, "raw")))
        (m1d / f"{t}_1Day_sip_adj-all_2021-09-01_2026-01-05.json").write_text(json.dumps(m1cfx.bars_to_json(ti.adj_bars, "all")))
        corp["cash_dividends"] += [{"symbol": t, "ex_date": r.ex_date.isoformat(), "rate": r.amount}
                                   for r in ti.dividends.itertuples(index=False)]
        ts = spec["tickers"].get(t, {})
        for s in effective_splits(ts):
            kind = s.get("kind", "forward_splits")
            if kind == "stock_dividends":
                item = {"symbol": t, "ex_date": s["ex_date"], "rate": float(s["new_rate"]) - 1.0}
            else:
                item = {"symbol": t, "ex_date": s["ex_date"], "old_rate": s["old_rate"], "new_rate": s["new_rate"]}
            corp.setdefault(kind, []).append(item)
            if duplicate_listing and kind == "forward_splits":
                corp.setdefault("splits", []).append(dict(item))
    (m1d / dd.M1D_CORP_ACTIONS_NAME).write_text(json.dumps({"corporate_actions": corp}))
    return data_dir
