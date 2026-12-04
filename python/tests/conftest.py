"""Shared pytest fixtures."""

from __future__ import annotations

import os

import pytest

from helpers import STUB
from qtlab_research.alpaca_client import load_offline_fixture
from qtlab_research.pricer_bridge import find_pricer_binary


@pytest.fixture(scope="session")
def fixture_market():
    return load_offline_fixture()


@pytest.fixture(scope="session")
def fixture_series(fixture_market):
    df = fixture_market.bars
    return list(df["session_date"]), [float(c) for c in df["close"]]


@pytest.fixture()
def stub_pricer() -> str:
    return str(STUB)


@pytest.fixture(scope="session")
def real_pricer():
    """Path to the compiled C++ ``bsm_pricer_cli`` or skip/fail (``QTLAB_REQUIRE_REAL_PRICER=1`` => fail)."""
    try:
        path = find_pricer_binary(required=False)
    except Exception:  # noqa: BLE001 - e.g. QTLAB_PRICER_BIN set but missing
        path = None
    if path is None:
        msg = ("real bsm_pricer_cli not found (build with cmake or set QTLAB_PRICER_BIN); "
               "QTLAB_REQUIRE_REAL_PRICER=1 makes this a hard failure (set in CI)")
        if os.environ.get("QTLAB_REQUIRE_REAL_PRICER") == "1":
            pytest.fail(msg)
        pytest.skip(msg)
    return str(path)
