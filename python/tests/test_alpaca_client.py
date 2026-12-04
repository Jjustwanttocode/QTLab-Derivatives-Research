"""Alpaca client (mocked HTTP), calendar diagnostics, env handling, offline fixture provenance."""

from __future__ import annotations

import datetime as dt
import json
from zoneinfo import ZoneInfo

import pytest

from qtlab_research import alpaca_client as ac
from qtlab_research.nyse_calendar import expected_sessions, nyse_holidays

SECRET = "SUPERSECRET-VALUE-123"
KEY = "KEYVALUE-ABC"


class FakeResponse:
    def __init__(self, status, payload=None, text=""):
        self.status_code = status
        self._payload = payload or {}
        self.text = text or json.dumps(self._payload)

    def json(self):
        return self._payload


class FakeSession:
    """Scripted ``requests``-like session; records every call."""

    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    def get(self, url, headers=None, params=None, timeout=None):
        self.calls.append({"url": url, "headers": headers, "params": dict(params)})
        return self.handler(params)


def et_midnight_utc(d):
    """Alpaca-style daily bar stamp: midnight US/Eastern expressed in UTC (04:00Z summer, 05:00Z winter)."""
    ts = dt.datetime(d.year, d.month, d.day, tzinfo=ZoneInfo("America/New_York")).astimezone(dt.timezone.utc)
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def bar(ts):
    return {"t": ts, "o": 1.0, "h": 2.0, "l": 0.5, "c": 1.5, "v": 100}


# ------------------------------------------------------------------ calendar
def test_nyse_calendar_known_closures_and_sessions():
    hol22 = nyse_holidays(2022)
    assert dt.date(2022, 4, 15) in hol22  # Good Friday
    assert dt.date(2022, 6, 20) in hol22  # Juneteenth observed (Sunday 19th)
    assert dt.date(2022, 12, 26) in hol22  # Christmas observed
    assert dt.date(2021, 12, 31) not in nyse_holidays(2021)  # Sat New Year's not observed Friday
    assert dt.date(2025, 1, 9) in nyse_holidays(2025)  # Carter mourning day
    assert dt.date(2025, 4, 18) in nyse_holidays(2025)
    assert dt.date(2024, 11, 28) in nyse_holidays(2024)
    sessions = expected_sessions(dt.date(2021, 9, 1), dt.date(2026, 2, 28))
    assert sessions[0] == dt.date(2021, 9, 1) and sessions[-1] == dt.date(2026, 2, 27)
    assert dt.date(2025, 12, 31) in sessions and dt.date(2022, 1, 31) in sessions
    assert len(sessions) == 1127


# ------------------------------------------------------------------ bars -> frame
def test_utc_timestamp_maps_to_us_eastern_session_date():
    df = ac.bars_to_frame([
        bar("2022-01-04T05:00:00Z"),  # 00:00 EST -> 2022-01-04
        bar("2022-07-05T04:00:00Z"),  # 00:00 EDT -> 2022-07-05
        bar("2022-07-06T03:00:00Z"),  # 23:00 EDT previous evening -> 2022-07-05 (UTC date would be wrong)
    ])
    assert list(df["session_date"]) == [dt.date(2022, 1, 4), dt.date(2022, 7, 5), dt.date(2022, 7, 5)]

def test_diagnose_flags_duplicates_non_positive_and_missing():
    raw = [bar("2022-01-03T05:00:00Z"), bar("2022-01-04T05:00:00Z"), bar("2022-01-04T05:00:00Z"),
           bar("2022-01-06T05:00:00Z")]
    raw[3]["c"] = -1.0
    d = ac.diagnose_bars(ac.bars_to_frame(raw))
    assert d["n_duplicate_session_dates"] == 1 and d["duplicate_session_dates"] == ["2022-01-04"]
    assert d["n_non_positive_or_nan_close"] == 1
    assert d["missing_expected_sessions"] == ["2022-01-05"]
    assert d["session_count"] == 3 and d["min_date"] == "2022-01-03" and d["max_date"] == "2022-01-06"


# ------------------------------------------------------------------ env handling
def test_parse_env_file_and_credentials_not_leaked(tmp_path, capsys, monkeypatch):
    env = tmp_path / "my.env"
    env.write_text(f"# c\nALPACA_API_KEY={KEY}\nexport ALPACA_API_SECRET=\"{SECRET}\"\nALPACA_BASE_URL=https://x\n")
    for n in ("ALPACA_API_KEY", "ALPACA_API_SECRET", "QTLAB_ENV_FILE"):
        monkeypatch.delenv(n, raising=False)
    assert ac.parse_env_file(env)["ALPACA_API_SECRET"] == SECRET
    assert ac.load_credentials(env) == (KEY, SECRET)
    out = capsys.readouterr()
    assert SECRET not in out.out + out.err and KEY not in out.out + out.err
    import os
    assert "ALPACA_API_SECRET" not in os.environ  # nothing leaked into the process environment


def test_env_file_resolution_order(tmp_path, monkeypatch):
    explicit, via_env = tmp_path / "a.env", tmp_path / "b.env"
    monkeypatch.setenv("QTLAB_ENV_FILE", str(via_env))
    assert ac.resolve_env_file(explicit) == explicit
    assert ac.resolve_env_file() == via_env
    monkeypatch.delenv("QTLAB_ENV_FILE")
    monkeypatch.chdir(tmp_path)
    assert ac.resolve_env_file() is None
    (tmp_path / ".env").write_text("X=1\n")
    assert ac.resolve_env_file().name == ".env"


def test_missing_credentials_raises(tmp_path, monkeypatch):
    for n in ("ALPACA_API_KEY", "ALPACA_API_SECRET", "ALPACA_API_KEY_ID", "ALPACA_SECRET_KEY",
              "APCA_API_KEY_ID", "APCA_API_SECRET_KEY", "QTLAB_ENV_FILE", "ALPACA_API_SECRET_KEY"):
        monkeypatch.delenv(n, raising=False)
    empty = tmp_path / "e.env"
    empty.write_text("ALPACA_BASE_URL=x\n")
    with pytest.raises(ac.AlpacaAuthError):
        ac.load_credentials(empty)
    with pytest.raises(ac.AlpacaAuthError):
        ac.load_credentials(tmp_path / "nope.env")


# ------------------------------------------------------------------ fetch / pagination / fallback
def test_pagination_follows_next_page_token_and_sends_spec_params():
    def handler(params):
        if "page_token" not in params:
            return FakeResponse(200, {"bars": [bar("2022-01-03T05:00:00Z")], "next_page_token": "TOK"})
        assert params["page_token"] == "TOK"
        return FakeResponse(200, {"bars": [bar("2022-01-04T05:00:00Z")], "next_page_token": None})

    sess = FakeSession(handler)
    bars = ac.fetch_bars_for_feed("sip", KEY, SECRET, session=sess)
    assert len(bars) == 2 and len(sess.calls) == 2
    p = sess.calls[0]["params"]
    assert (p["timeframe"], p["adjustment"], p["feed"], p["start"], p["end"]) == (
        "1Day", "all", "sip", "2021-09-01", "2026-02-28")
    assert sess.calls[0]["url"].endswith("/v2/stocks/SPY/bars")
    assert sess.calls[0]["headers"]["APCA-API-KEY-ID"] == KEY


def test_sip_403_falls_back_to_iex_and_records_provenance(tmp_path, monkeypatch):
    sessions = expected_sessions(dt.date(2021, 9, 1), dt.date(2026, 2, 28))
    raw = [bar(et_midnight_utc(d)) for d in sessions]
    env = tmp_path / ".env"
    env.write_text(f"ALPACA_API_KEY={KEY}\nALPACA_API_SECRET={SECRET}\n")

    def handler(params):
        if params["feed"] == "sip":
            return FakeResponse(403, text='{"message":"subscription does not permit querying recent SIP data"}')
        return FakeResponse(200, {"bars": raw, "next_page_token": None})

    logs = []
    sess = FakeSession(handler)
    md = ac.load_live_spy(env_file=env, data_dir=tmp_path / "raw", session=sess, log=logs.append)
    assert [c["params"]["feed"] for c in sess.calls] == ["sip", "iex"]
    p = md.provenance
    assert p["source"] == "alpaca_live" and p["feed"] == "iex" and p["adjustment"] == "all"
    assert p["session_count"] == len(sessions) and p["n_missing_expected_sessions"] == 0
    assert p["min_date"] == "2021-09-01" and p["max_date"] == "2026-02-27"
    assert any("falling back" in m for m in logs) and len(p["feed_fallback_log"]) == 1
    assert "fetched_at_utc" in p and "timestamp_convention" in p
    cached = list((tmp_path / "raw").glob("*.json"))
    assert len(cached) == 1 and "iex" in cached[0].name
    blob = cached[0].read_text() + json.dumps(p) + "".join(logs)
    assert SECRET not in blob and KEY not in blob  # credentials never cached or logged
    # cache reload path
    md2 = ac.load_live_spy(env_file=None, data_dir=tmp_path / "raw", use_cache=True, log=lambda m: None)
    assert md2.provenance["source"] == "alpaca_live_cache" and md2.provenance["feed"] == "iex"
    assert len(md2.bars) == len(sessions)


def test_401_is_not_swallowed_as_fallback(tmp_path):
    env = tmp_path / ".env"
    env.write_text(f"ALPACA_API_KEY={KEY}\nALPACA_API_SECRET={SECRET}\n")
    sess = FakeSession(lambda params: FakeResponse(401, text="forbidden-ish"))
    with pytest.raises(ac.AlpacaAuthError) as ei:
        ac.load_live_spy(env_file=env, data_dir=tmp_path / "raw", session=sess, log=lambda m: None)
    assert len(sess.calls) == 1 and SECRET not in str(ei.value)


# ------------------------------------------------------------------ offline fixture
def test_offline_fixture_is_deterministic_and_labelled():
    a, b = ac.load_offline_fixture(), ac.load_offline_fixture()
    assert a.bars["close"].tolist() == b.bars["close"].tolist()
    p = a.provenance
    assert p["source"] == "offline_fixture" and p["feed"] == "offline_fixture" and "SYNTHETIC" in p["warning"]
    assert p["session_count"] == 1127 and p["min_date"] == "2021-09-01" and p["max_date"] == "2026-02-27"
    assert p["strictly_ascending_dates"] and p["n_missing_expected_sessions"] == 0
