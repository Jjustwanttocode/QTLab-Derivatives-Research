"""Committed SYNTHETIC offline inputs for the M2B EWMA volatility study (never real market data).

* Track 1A ``SPY`` bars: reuses ``alpaca_client.load_offline_fixture()`` (``2021-09-01..2026-02-27``, 1,127 NYSE
  sessions, 0 gaps, ``source="offline_fixture"``) — the exact same synthetic series used by Track 2 ``SPY`` so
  in-process Track 1A and M1B regressions exercise identical underlying bars.
* Track 1B & Track 2 equities + ``SPY`` option archive: reuses ``m1d_fixture.load_offline_inputs()`` and applies
  deterministic volatility spike-and-cooldown overlays declared in ``fixtures/m2b_offline_fixture.json`` (``AMD``,
  ``TSLA``) so both ``cooldown`` and ``rising_or_flat`` regimes are well populated across all four ``vol_120d`` buckets.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from . import m1b_data as md
from . import m1c_fixture as m1cfx
from . import m1d_data as dd
from . import m1d_fixture as m1dfx
from .alpaca_client import MarketData, load_offline_fixture as load_spy_track1_fixture
from .m1c_data import M1CInputs, TickerInputs

FIXTURE_PATH = md.FIXTURE_DIR / "m2b_offline_fixture.json"
WARNING = m1cfx.WARNING


def load_spec(path: Path | str = FIXTURE_PATH) -> Dict[str, object]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_offline_inputs(
    tickers: Optional[Sequence[str]] = None,
    spec_path: Path | str = FIXTURE_PATH,
) -> Tuple[M1CInputs, Optional[MarketData]]:
    """Return ``(m1c_style_inputs, spy_track1_market_data)`` for ``tickers`` (default: all 16)."""
    spec = load_spec(spec_path)
    req = list(tickers) if tickers else list(dd.ALL_TICKERS)
    inputs = m1dfx.load_offline_inputs(req)
    overrides: Dict[str, Dict[str, object]] = spec.get("override_tickers", {})  # type: ignore[assignment]
    bars_cfg: Dict[str, object] = spec["bars"]  # type: ignore[assignment]
    opt_cfg: Dict[str, object] = spec["options"]  # type: ignore[assignment]
    for t in req:
        if t not in overrides:
            continue
        ts = dict(overrides[t])
        eff = dict(ts, splits=m1dfx.effective_splits(ts))
        bars = m1cfx.synth_bars(eff, bars_cfg)
        chain = m1cfx.synth_chain(t, eff, opt_cfg, bars["raw"])
        inputs.tickers[t] = TickerInputs(
            ticker=t,
            sector=dd.GROUP_OF[t],
            options=chain,
            raw_bars=bars["raw"],
            adj_bars=bars["adj"],
            dividends=m1cfx.synth_dividends(eff),
            splits=m1cfx.synth_splits(eff),
            files=[],
            notes=["m2b_synthetic_spike_overlay"],
        )
    spy_t1: Optional[MarketData] = load_spy_track1_fixture() if dd.REFERENCE in req else None
    inputs.provenance.update(
        {
            "warning": WARNING,
            "m2b_fixture": Path(spec_path).name,
            "m2b_label": spec["label"],
            "m2b_override_tickers": sorted(t for t in req if t in overrides),
            "track1_spy_fixture": "spy_offline_fixture.csv (synthetic)" if spy_t1 is not None else None,
        }
    )
    return inputs, spy_t1
