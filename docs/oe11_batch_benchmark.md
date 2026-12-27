# OE-11 - Batch pricing reliability and throughput benchmark

Task `OE-11-BLD` (workstream `options-pricing`), branch `oe11-batch`, starting from `3096a4e`
(`shared/OE-00-local-integration` + `OE-00-BLD` docs). Original benchmark date: `2026-12-27`. Local only: not pushed, no PR.

> **RC1 provenance note (2026-12-28):** Release candidate branch `shared/RC1-001-m2a-oe11-oe10` replays `OE-11` (`e70e68f` + `OE-11-CORR-R1` `ea65f1e`) and `OE-10` (`3f8b467` + `cbea38a`) directly onto `M2A` (`c08d53c`). `M2B` and `OE-20..OE-60` are **not** included in RC1 and remain subsequent releases (see [docs/release_replay_plan.md](release_replay_plan.md)). The `2026-12-27` benchmark measurements, payload hash, and binary SHA-256 below are preserved as recorded; exact-head review of RC1 is tracked under `REV-RC1-*`.

## 1. Defects reproduced and fixed

| # | Baseline defect (M2A `c08d53c`) | Fix | Evidence |
| :-- | :-- | :-- | :-- |
| 1 | `LineReader::next` used `std::fread(buf, 1, 65536, stdin)`, which blocks until 65,536 bytes or EOF. On an **open pipe** a flushed, `\n`-terminated request got no reply until the client closed stdin. Whole-batch callers (close pipe, then read) hid the bug. | `cpp/src/bsm_cli.cpp` now reads with a raw `_read` (Windows) / `read` (POSIX, `EINTR`-safe) that returns as soon as any bytes are available. Framing (65,536-byte limit, CRLF, overflow recovery, final unterminated line, `_O_BINARY`) is unchanged. | `python/tests/test_oe11_persistent_batch.py`: the 9 open-pipe tests **fail on the M2A binary** and pass on the fixed binary (see 4). |
| 2 | `parse_batch_output` accepted a deliberately swapped American reply (`6.091294`) to a European request (`5.573526`). | European price replies must carry no `mode`/`exercise` other than `price`/`european`, no American/IV-only keys (`early_exercise_premium`, `crr_*`, `bsm_european_price`, `intrinsic*`, `steps_effective`, `iv`, `reason_code`, brackets, ...) and no `inputs.steps`. Legacy M1-shaped replies without `mode`/`exercise` are still accepted. | tests `test_swapped_american_reply...`, `test_valid_legacy_european_responses...` |
| 3 | `american_price_request(..., steps=500.9)` silently became `500`; booleans became `0/1`. | `steps` must be a true integer (`numbers.Integral`, not `bool`) in `american_price_request`, `iv_request`, `request_kind` (hand-built requests) and in echoed `inputs.steps` / `steps_effective`. Raises `ValueError` before anything is sent. | tests `test_non_integer_steps...`, `test_response_steps_must_be_true_integers` |
| 4 | No consistency checks between American premium fields, IV brackets or ordering beyond `eep >= 0`. | Reject `|(price - bsm_european_price) - early_exercise_premium| > tol`, `price < bsm`, `price < intrinsic`, `intrinsic != max(payoff, 0)` of the echoed inputs, `sigma_lo > sigma_hi`, `lower_bound > upper_bound`, an `OK` IV outside `[sigma_lo, sigma_hi]` (or without a bracket). Per-line `id`/`line` ordering is enforced by the shared `parse_batch_line`. `tol = 1e-10 * max(1, |price|, |bsm|, |eep|, |intrinsic|)` (`premium_tolerance`): the CLI computes the premium as `price - bsm` in double precision and prints shortest round-trip doubles, so the identity holds to a few ulp; `1e-10` leaves five orders of magnitude of headroom; zero-tolerance lower bounds (`price < bsm`, `price < intrinsic`) were tightened in `OE-11-CORR-R1` (`ea65f1e`). | tests `test_inconsistent_american_premium...`, `test_incoherent_iv_brackets...`, `test_out_of_order_ids...`; all pre-existing tests pass (266 on the original M2A+M2B rehearsal baseline; RC1 omits M2B and is verified independently on the RC1 head) |
| 5 | The offline fixture (`m2a_fixture.implied_vol`) emitted `steps_effective: 0` for pre-bracket American IV rejections; the real CLI emits `null`. | `steps_effective` stays `None` until the lattice has been evaluated at `sigma_lo`, then equals the effective step count (matches `implied_vol.cpp` lines 84/166). | tests `test_fixture_pre_bracket...`, `test_real_cli_and_fixture_agree...` |

New opt-in class `PersistentPricerBridge` (`python/qtlab_research/pricer_bridge.py`): one long-lived
`--batch-stdin` process over open pipes, send + flush + read one reply per request, sequential ids (`line == id + 1`),
every reply validated, clean `close()` (idempotent), explicit `PricerError` on crash / broken pipe / EOF / timeout
(the process is killed on timeout; the bridge then refuses further requests until `start()`), `price()` with the
exact signature of `PricerBridge.price` (drop-in opt-in replay adapter for serial study code such as M2B's
`MemoizingPricerBridge`), and `price_many()`. `m2b_ewma_study.py` and every historical path are untouched.

## 2. Benchmark method

Identical synthetic input for all variants: `500` European price requests (deterministic LCG, seed `12345`;
spot `50-200`, strike `0.7-1.3 x spot`, expiry `0.02-2.0`, rate `-0.5%-5.5%`, dividend `0-4%`, vol `5%-95%`, calls and
puts mixed), payload SHA-256 `e442c593bef282d83e8c816a68efb52e21758ef50c6f987e3ec438423507400a`.

| Variant | What is timed |
| :-- | :-- |
| (a) legacy `PricerBridge` | one `bsm_pricer_cli` process per call (`500` processes) |
| (b) bounded `BatchPricerBridge` | `5` chunks of `100` requests (`5` processes); plus (b') the whole batch in one process |
| (c) `PersistentPricerBridge` | one process, open pipes, one round trip per request |

Each variant: 1 cold run (first run of the variant in the benchmark process; includes the process-creation / file
cache warm-up of the binary and, for the first variant, the interpreter import costs already paid) followed by
**5 warm repeats**; median, p95 (linear interpolation over the 5 repeats, i.e. close to the maximum), throughput
`= 500 / median`. Failures = prices that differ bitwise from the reference (`BatchPricerBridge` whole batch) plus count
mismatches: **0 for every variant and repeat**. Memory = `PeakWorkingSetSize` of the child process (queried via
`GetProcessMemoryInfo` on the process handle) and of the Python parent.

Environment: Windows 11 `10.0.26300`, Intel Core i7-13700KF (16 cores / 24 threads), 31.8 GB RAM, CPython `3.12.10`,
MSVC (Visual Studio 18 Community) + CMake + Ninja, Release (`/W4 /fp:precise`, default Release `/O2`), machine otherwise
idle apart from the swarm. Binary: `build/oe11-verify/bsm_pricer_cli.exe`, SHA-256
`0d5a8ad0dc4eb4840a5064e23d61712335918936fb8da6b7b358225652b67193` (binary hash is build-machine specific).

## 3. Results (500 requests per run)

| Variant | Cold (s) | Median (s) | p95 (s) | Throughput (req/s) | ms / request | Failures |
| :-- | --: | --: | --: | --: | --: | --: |
| (a) legacy, process per call | 8.396 | 7.603 | 8.037 | 65.8 | 15.21 | 0 |
| (b) `BatchPricerBridge`, 5 chunks of 100 | 0.130 | 0.129 | 0.131 | 3,876 | 0.258 | 0 |
| (b') `BatchPricerBridge`, whole batch | 0.073 | 0.072 | 0.072 | 6,951 | 0.144 | 0 |
| (c) `PersistentPricerBridge`, open pipe | 0.123 | 0.120 | 0.122 | 4,172 | 0.240 | 0 |

Peak working set: legacy child `5.35 MB` (max of 20 spawns), batch child `5.45 MB`, persistent child `4.99 MB`,
Python parent `29.8 MB` (whole benchmark process).

Reading: the persistent open pipe is about **63x** faster than process-per-call and within **~1.7x** of a single
whole-batch run (the price of one flush/read round trip per request: about `0.1 ms`); it matches bounded batches
without having to know the request set in advance. The persistent path is therefore recommended for serial,
data-dependent consumers (e.g. an opt-in M2B replay adapter); whole-batch remains best when all requests are known up
front. These are single-machine, single-session wall-clock numbers (5 warm repeats, no confidence intervals): treat
ratios, not absolute values, as the finding. American/IV requests were not part of the timing (the legacy bridge only
supports European prices); their correctness over the open pipe is covered by the equivalence tests (batch vs
persistent responses are exactly equal for mixed European / American / IV requests).

## 4. Verification summary

- Release build (MSVC `/W4`, CMake + Ninja): 0 warnings reported, `ctest` 4/4 passed at `OE-11-BLD` (`test_bsm`, `test_american`, `test_iv`, `test_cli_m2a`); on RC1 (`M2A + OE-11 + OE-10`), `ctest` runs 5/5 suites with `test_oe10_diagnostics` added.
- `pytest python/tests -q -ra` with `QTLAB_REQUIRE_REAL_PRICER=1`: **310 passed** at the original `OE-11-BLD` rehearsal commit (266 pre-existing M2A+M2B tests + 44 new in `test_oe11_persistent_batch.py`). The `OE-11-CORR-R1` follow-up (`ea65f1e`, replayed in RC1) tightened zero-tolerance American lower bounds (`price < bsm`, `price < intrinsic`), validated `exercise` on `iv` requests in `request_kind`, and added regression tests to `test_oe11_persistent_batch.py`. RC1 omits `M2B` (a subsequent release) and is independently verified on its exact RC1 head under `REV-RC1-*`.
- The 9 open-pipe framing tests (section 1 of the test file: open-pipe reply, interactive client, partial line, malformed line, CRLF, exact 65,536-byte limit, exact limit with CRLF, oversized record, final unterminated line), run against the **unfixed M2A binary** (`..\repo\build\Release\bsm_pricer_cli.exe`, read-only use), fail
  (`queue.Empty`: no reply before EOF); against the fixed binary all pass.
- `.agents/skills/qtlab-engine/scripts/check_baseline.py --repo . --binary build/oe11-verify/bsm_pricer_cli.exe`:
  `open_pipe.response_before_eof_in_2s == true`, `bridge.accepts_deliberately_swapped_style == false`,
  `bridge.steps_500_9_becomes == "rejected"`.

## 5. Reproduction (benchmark script)

Run from the repository root with `PYTHONPATH=python`:
`python -B oe11_bench.py --binary build/oe11-verify/bsm_pricer_cli.exe --n 500 --chunk 100 --repeats 5 --out result.json`.

```python
"""OE-11 benchmark: legacy PricerBridge vs BatchPricerBridge vs PersistentPricerBridge on identical inputs.

Usage: python -B oe11_bench.py --binary <bsm_pricer_cli.exe> [--n 500] [--repeats 5] [--out result.json]
Synthetic inputs only (deterministic LCG). Windows peak memory via GetProcessMemoryInfo(PeakWorkingSetSize).
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time

from qtlab_research import pricer_bridge as pb


class PMC(ctypes.Structure):
    _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t)]


def peak_ws(handle: int) -> int:
    pmc = PMC()
    pmc.cb = ctypes.sizeof(PMC)
    psapi = ctypes.WinDLL("psapi")
    psapi.GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(PMC), wt.DWORD]
    ok = psapi.GetProcessMemoryInfo(wt.HANDLE(handle), ctypes.byref(pmc), pmc.cb)
    return int(pmc.PeakWorkingSetSize) if ok else -1


def own_peak() -> int:
    return peak_ws(ctypes.windll.kernel32.GetCurrentProcess())


def ram_gb() -> float:
    class MS(ctypes.Structure):
        _fields_ = [("dwLength", wt.DWORD), ("dwMemoryLoad", wt.DWORD), ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong), ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
    ms = MS()
    ms.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
    return round(ms.ullTotalPhys / 2**30, 1)


def make_inputs(n: int):
    state, out = 12345, []
    def u():
        nonlocal state
        state = (state * 6364136223846793005 + 1442695040888963407) % (1 << 64)
        return (state >> 11) / float(1 << 53)
    for _ in range(n):
        typ = "call" if u() < 0.5 else "put"
        spot = round(50 + 150 * u(), 4)
        strike = round(spot * (0.7 + 0.6 * u()), 4)
        out.append((typ, spot, strike, round(0.02 + 1.98 * u(), 6), round(0.06 * u() - 0.005, 6),
                    round(0.04 * u(), 6), round(0.05 + 0.9 * u(), 6)))
    return out


def pct(xs, p):
    xs = sorted(xs)
    k = (len(xs) - 1) * p
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def timed(fn):
    t0 = time.perf_counter()
    res = fn()
    return time.perf_counter() - t0, res


def child_peak_legacy(binary, key):
    args = ["--type", key[0], "--spot", repr(key[1]), "--strike", repr(key[2]), "--expiry", repr(key[3]),
            "--rate", repr(key[4]), "--dividend", repr(key[5]), "--vol", repr(key[6])]
    p = subprocess.Popen([binary, *args], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    p.communicate()
    return peak_ws(int(p._handle))


def child_peak_batch(binary, reqs, persistent):
    p = subprocess.Popen([binary, "--batch-stdin"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL)
    if persistent:
        for i, r in enumerate(reqs):
            p.stdin.write((json.dumps({"id": str(i), **r}, separators=(",", ":")) + "\n").encode())
            p.stdin.flush()
            p.stdout.readline()
        peak = peak_ws(int(p._handle))
        p.stdin.close(); p.wait()
    else:
        payload = pb.BatchPricerBridge.encode(reqs).encode()
        p.stdin.write(payload); p.stdin.close()
        p.stdout.read(); p.wait()
        peak = peak_ws(int(p._handle))
    return peak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    binary = os.path.abspath(a.binary)
    keys = make_inputs(a.n)
    reqs = [pb.european_price_request(*k) for k in keys]
    payload = pb.BatchPricerBridge.encode(reqs)
    meta = {
        "binary": binary, "binary_sha256": hashlib.sha256(open(binary, "rb").read()).hexdigest(),
        "input_payload_sha256": hashlib.sha256(payload.encode()).hexdigest(), "n_requests": a.n,
        "bounded_batch_chunk": a.chunk, "warm_repeats": a.repeats, "python": sys.version.split()[0],
        "platform": platform.platform(), "processor": platform.processor(), "cpu_count": os.cpu_count(),
        "ram_gb": ram_gb(),
    }
    ref = pb.BatchPricerBridge(binary).run(reqs)
    ref_prices = [r["price"] for r in ref]
    results = {}

    def legacy():
        b = pb.PricerBridge(binary)
        return [b.price(*k)["price"] for k in keys]

    def bounded():
        b = pb.BatchPricerBridge(binary)
        out = []
        for i in range(0, len(reqs), a.chunk):
            out.extend(r["price"] for r in b.run(reqs[i:i + a.chunk]))
        return out

    def whole():
        return [r["price"] for r in pb.BatchPricerBridge(binary).run(reqs)]

    def persistent():
        with pb.PersistentPricerBridge(binary) as p:
            return [r["price"] for r in p.run(reqs)]

    variants = [("legacy_process_per_call", legacy), ("batch_bounded_chunks", bounded),
                ("batch_whole", whole), ("persistent_open_pipe", persistent)]
    for name, fn in variants:
        cold, prices = timed(fn)                       # cold = first run in this process (includes disk/AV/import warm-up)
        failures = sum(1 for x, y in zip(prices, ref_prices) if x != y) + abs(len(prices) - len(ref_prices))
        warm = []
        for _ in range(a.repeats):
            dt, prices = timed(fn)
            failures += sum(1 for x, y in zip(prices, ref_prices) if x != y) + abs(len(prices) - len(ref_prices))
            warm.append(dt)
        results[name] = {"cold_start_s": cold, "warm_s": warm, "median_s": statistics.median(warm),
                         "p95_s": pct(warm, 0.95), "min_s": min(warm), "throughput_req_per_s_median": a.n / statistics.median(warm),
                         "per_request_ms_median": 1000 * statistics.median(warm) / a.n, "price_mismatches_vs_reference": failures}
    mem = {}
    mem["legacy_child_peak_working_set_bytes_max_of_20"] = max(child_peak_legacy(binary, k) for k in keys[:20])
    mem["batch_child_peak_working_set_bytes"] = child_peak_batch(binary, reqs, persistent=False)
    mem["persistent_child_peak_working_set_bytes"] = child_peak_batch(binary, reqs, persistent=True)
    mem["python_parent_peak_working_set_bytes"] = own_peak()
    out = {"meta": meta, "results": results, "memory": mem}
    text = json.dumps(out, indent=2)
    print(text)
    if a.out:
        open(a.out, "w").write(text)


if __name__ == "__main__":
    main()
```
