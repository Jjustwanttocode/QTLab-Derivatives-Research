"""OE-51 Python tests: CLI determinism (1 vs 8 threads SHA-256), American non-claim guard, validation, study helpers."""

from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path

import pytest

from qtlab_research import oe51_mc_study as o51


def _mc_cli() -> Path:
    try:
        return o51.find_mc_cli()
    except FileNotFoundError:
        if os.environ.get("QTLAB_REQUIRE_REAL_PRICER") == "1":
            pytest.fail("oe51_mc_cli executable not built while QTLAB_REQUIRE_REAL_PRICER=1")
        pytest.skip("oe51_mc_cli executable not built")


def test_cli_t1_sha256_replay_and_thread_invariance():
    cli = _mc_cli()
    res = o51.verify_t1_sha256(cli)
    assert res["all_bitwise_identical"] is True
    assert len(res["checks"]) == 2


def test_cli_t9_validation_and_t10_no_american_guard():
    cli = _mc_cli()
    # T10: American exercise explicitly rejected with "no American simulation"
    rc, obj, _ = o51.run_mc_single(cli, ["--contract", "european", "--exercise", "american", "--type", "put",
                                         "--paths", "1024", "--units", "32"])
    assert rc == 2 and obj["ok"] is False and "no American simulation" in obj["error"]
    # Batch mode also rejects American exercise per-line
    res = o51.run_mc_batch([{
        "id": "amer_reject", "contract": "european", "exercise": "american", "type": "put",
        "strike": 100.0, "estimator": "plain", "paths": 1024, "units": 32, "seed": 1, "threads": 1, "repeats": 1,
    }], cli, raise_on_error=False)
    assert res[0]["ok"] is False and "no American simulation" in res[0]["error"]

    # T9: bad sigma, expiry, n_steps, divisibility, B < 2
    bad_arg_sets = [
        ["--vol", "-0.1", "--paths", "1024", "--units", "32"],
        ["--expiry", "-1.0", "--paths", "1024", "--units", "32"],
        ["--contract", "asian", "--steps", "0", "--paths", "1024", "--units", "32"],
        ["--paths", "1000", "--units", "32"],
        ["--estimator", "antithetic", "--paths", "96", "--units", "32"],
        ["--paths", "1024", "--units", "1"],
    ]
    for extra in bad_arg_sets:
        rc, obj, _ = o51.run_mc_single(cli, extra)
        assert rc == 2 and obj["ok"] is False and "INVALID_ARGUMENT" in obj["error"]


def test_cli_european_cv_and_asian_cv_accuracy():
    cli = _mc_cli()
    out = o51.run_mc_batch([
        {"id": "e1", "contract": "european", "type": "call", "strike": 90.0, "estimator": "cv",
         "paths": 1 << 16, "units": 32, "seed": 20260301, "threads": 4, "repeats": 1},
        {"id": "a1", "contract": "asian", "type": "call", "strike": 100.0, "n_steps": 12, "estimator": "cv",
         "paths": 1 << 15, "units": 32, "seed": 20260301, "threads": 4, "repeats": 1},
        {"id": "a2", "contract": "asian", "type": "call", "strike": 100.0, "n_steps": 12, "estimator": "plain",
         "paths": 1 << 15, "units": 32, "seed": 20260301, "threads": 4, "repeats": 1},
    ], cli)
    e1, a1, a2 = out
    assert abs(e1["estimate"] - e1["closed_form"]) <= 4.0 * e1["se"]
    assert e1["pilot_paths"] == 16384 and e1["t_crit"] == pytest.approx(2.0395)
    # Asian geometric CV VRF >> 10
    vrf = a2["var_per_work"] / a1["var_per_work"]
    assert vrf >= 10.0


def test_cli_strict_parsing_and_batch_recovery():
    cli = _mc_cli()
    bad_single_shot = [
        ["--unknown-flag", "1", "--paths", "1024", "--units", "32"],
        ["--paths", "-1024", "--units", "32"],
        ["--seed", "-1", "--paths", "1024", "--units", "32"],
        ["--paths", "99999999999999999999999999", "--units", "32"],
        ["--paths", "1024x", "--units", "32"],
        ["--spot", "100.5abc", "--paths", "1024", "--units", "32"],
        ["--units", "32z", "--paths", "1024"],
        ["--paths", "1024", "--paths", "1024", "--units", "32"],
        ["--paths"],
        ["--batch-stdin", "--paths", "100"],
        ["--batch-stdin", "--include-timing"],
    ]
    for args in bad_single_shot:
        rc, obj, _ = o51.run_mc_single(cli, args)
        assert rc == 2, f"expected rc=2 for {args}, got {rc}: {obj}"
        assert obj["ok"] is False and "INVALID_ARGUMENT" in obj["error"], f"unexpected response for {args}: {obj}"

    # Batch stdin: bad lines fail with ok=False + INVALID_ARGUMENT, while subsequent valid lines succeed on same pipe
    batch_lines = "\n".join([
        "neg_paths european european call 100 100 1 0.05 0.02 0.2 12 plain -1024 32 1 1 1",
        "neg_seed european european call 100 100 1 0.05 0.02 0.2 12 plain 1024 32 -1 1 1",
        "ovf_paths european european call 100 100 1 0.05 0.02 0.2 12 plain 99999999999999999999999999 32 1 1 1",
        "junk_paths european european call 100 100 1 0.05 0.02 0.2 12 plain 1024x 32 1 1 1",
        "junk_spot european european call 100.5abc 100 1 0.05 0.02 0.2 12 plain 1024 32 1 1 1",
        "extra_tok european european call 100 100 1 0.05 0.02 0.2 12 plain 1024 32 1 1 1 EXTRA",
        "good_after european european call 100 100 1 0.05 0.02 0.2 12 cv 1024 32 20260301 1 1",
    ]) + "\n"
    proc = subprocess.run([str(cli), "--batch-stdin"], input=batch_lines.encode("utf-8"),
                          capture_output=True, timeout=120, check=False)
    assert proc.returncode == 0
    rows = [json.loads(ln) for ln in proc.stdout.decode("utf-8").splitlines() if ln.strip()]
    assert len(rows) == 7
    for bad in rows[:-1]:
        assert bad["ok"] is False and "INVALID_ARGUMENT" in bad["error"], bad
    good = rows[-1]
    assert good["id"] == "good_after" and good["ok"] is True


def test_ols_log_slope_exact():
    ms = [1 << p for p in range(10, 16)]
    ses = [3.0 / math.sqrt(m) for m in ms]
    assert o51.ols_log_slope(ms, ses) == pytest.approx(-0.5, abs=1e-12)
