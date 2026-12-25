#!/usr/bin/env python3
# Started and stopped by serve_bench.py (child process, SIGTERM = stop). Stand-alone check (no NPU work, read-only smi calls):
#   python3 smi_sampler.py --out /tmp/s.jsonl --devices npu4,npu5 --duration-s 5
"""TASK-107 device sampler (DEC-089 sections 4, 5, 9): a SEPARATE process (KN-016: no device handle shared with the measured process) that every
`--interval` seconds appends one JSON line to `--out` and flushes it.

Per sample (kind "sample"):
  t_ns / t_end_ns   time.time_ns() before the three smi calls and after the last one returns (analysis uses the midpoint t_mid_ns)
  dev[<npuN>]       power_w, temp_c, core_clock_mhz, governor (`furiosa-smi info --format json`; keys as kb/common/rngd_vs_gpu_bench/benchmark_soak.py:41-48)
                    mem_used_b, mem_total_b, pe_util (`furiosa-smi status`: --format json when its --help lists json, else the table "used/total GiB" column)
  ps                processes on the selected devices (`furiosa-smi ps`, json when listed by --help, else the table): pid, devices, cmd
  load1             os.getloadavg()[0]
  watch             VmRSS / VmHWM (kB) of --watch-pid (/proc/<pid>/status), the measured process
  err               parse / call errors of this sample (raw text head kept only on error)
The three smi commands run concurrently (Popen) so they see the same instant; a sample that ends after the next due time is marked `late`.
The first line (kind "header") holds argv, pid, devices, the detected formats and the `--help` texts; the last line (kind "end") the stop reason.
Stop: SIGTERM / SIGINT, --duration-s elapsed, or --watch-pid gone.
--fake: no furiosa-smi call; constant synthetic values (power 40 W / 38 W, used 0 B, no process) for the CPU pipeline test (serve_bench --dry-schedule).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time

SMI = "furiosa-smi"
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
NPU_RE = re.compile(r"npu\d+")
MEM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*GiB")
GIB = 1 << 30


def num(s) -> float | None:
    if isinstance(s, (int, float)):
        return float(s)
    m = NUM_RE.search(str(s or ""))
    return float(m.group(0)) if m else None


def run_many(cmds: list[list[str]], timeout: float) -> list[dict]:
    """Start every command, then collect each: {rc, out, err, ms} (rc None + error text on spawn failure / timeout)."""
    procs = []
    for c in cmds:
        t0 = time.perf_counter()
        try:
            procs.append((subprocess.Popen(c, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True), t0, None))
        except OSError as e:
            procs.append((None, t0, f"{type(e).__name__}: {e}"))
    out = []
    for p, t0, err in procs:
        if p is None:
            out.append({"rc": None, "out": "", "err": err, "ms": 0.0})
            continue
        try:
            o, e = p.communicate(timeout=timeout)
            out.append({"rc": p.returncode, "out": o or "", "err": e or "", "ms": round((time.perf_counter() - t0) * 1e3, 1)})
        except subprocess.TimeoutExpired:
            p.kill()
            p.communicate()
            out.append({"rc": None, "out": "", "err": f"timeout {timeout} s", "ms": round((time.perf_counter() - t0) * 1e3, 1)})
    return out


def json_supported(sub: str) -> tuple[bool, str]:
    """True when `furiosa-smi <sub> --help` lists json among the --format values."""
    r = run_many([[SMI, sub, "--help"]], 10)[0]
    txt = r["out"] + r["err"]
    line = next((ln for ln in txt.splitlines() if "--format" in ln), "")
    return ("json" in line), txt[:1500]


def parse_info_json(txt: str, devices: list[str]) -> dict:
    out = {}
    for item in json.loads(txt):
        d = item.get("dev_name") or item.get("device")
        if d in devices:
            out[d] = {"power_w": num(item.get("power")), "temp_c": num(item.get("temperature")), "core_clock_mhz": num(item.get("core_clock")),
                      "governor": item.get("governor")}
    return out


def parse_status_json(txt: str, devices: list[str]) -> dict:
    out = {}
    for item in json.loads(txt):
        d = item.get("device") or item.get("dev_name")
        if d in devices:
            mem = item.get("memory") or {}
            out[d] = {"mem_used_b": mem.get("used_size"), "mem_total_b": mem.get("total_size"),
                      "pe_util": [pe.get("pe_utilization") for pe in item.get("pe_utilizations") or []]}
    return out


def parse_status_table(txt: str, devices: list[str]) -> dict:
    """Normal table: the row holding the device name also holds `used/total GiB` (notes/server/docs/.../furiosa_smi_cli.md `furiosa-smi status`)."""
    out = {}
    for ln in txt.splitlines():
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        hit = [c for c in cells if c in devices]
        m = MEM_RE.search(ln)
        if hit and m:
            out[hit[0]] = {"mem_used_b": int(float(m.group(1)) * GIB), "mem_total_b": int(float(m.group(2)) * GIB), "pe_util": None, "mem_from": "table_gib"}
    return out


def ps_entry(pid, text: str, cmd: str) -> dict:
    return {"pid": pid, "devices": sorted(set(NPU_RE.findall(text))), "cmd": cmd[:300]}


def parse_ps_json(txt: str) -> list[dict]:
    """Entry keys are not documented: pid = first integer value whose key contains 'pid', devices = every npuN in the entry text."""
    out = []
    for item in json.loads(txt or "[]"):
        if not isinstance(item, dict):
            out.append(ps_entry(None, json.dumps(item), json.dumps(item)))
            continue
        pid = next((int(v) for k, v in item.items() if "pid" in k.lower() and str(v).isdigit()), None)
        cmd = str(item.get("cmd") or item.get("command") or "")
        out.append(ps_entry(pid, json.dumps(item, ensure_ascii=False), cmd))
    return out


def parse_ps_table(txt: str) -> list[dict]:
    out = []
    for ln in txt.splitlines():
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if len(cells) >= 3 and cells[0].isdigit():
            out.append(ps_entry(int(cells[0]), cells[1], cells[2]))
    return out


def proc_mem(pid: int) -> dict | None:
    try:
        with open(f"/proc/{pid}/status", encoding="utf-8") as f:
            v = {ln.split(":")[0]: int(ln.split()[1]) for ln in f if ln.startswith(("VmRSS:", "VmHWM:"))}
        return {"vmrss_kb": v.get("VmRSS"), "vmhwm_kb": v.get("VmHWM")}
    except (OSError, ValueError, IndexError):
        return None


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class Sampler:
    def __init__(self, a):
        self.a = a
        self.devices = [d for d in a.devices.split(",") if d]
        if a.fake:
            self.status_json, self.ps_json, self.helps = True, True, {"status": "fake", "ps": "fake"}
        else:
            self.status_json, hs = json_supported("status")
            self.ps_json, hp = json_supported("ps")
            self.helps = {"status": hs, "ps": hp}

    def read(self) -> dict:
        devs = {d: {} for d in self.devices}
        err, ps = [], []
        if self.a.fake:
            for i, d in enumerate(self.devices):
                devs[d] = {"power_w": 40.0 - 2.0 * i, "temp_c": 38.0, "core_clock_mhz": 2000.0, "governor": "fake", "mem_used_b": 0, "mem_total_b": 51002736640,
                           "pe_util": None}
            return {"dev": devs, "ps": ps, "err": err}
        cmds = [[SMI, "info", "--format", "json"], [SMI, "status"] + (["--format", "json"] if self.status_json else []),
                [SMI, "ps"] + (["--format", "json"] if self.ps_json else [])]
        r_info, r_stat, r_ps = run_many(cmds, self.a.call_timeout)
        for name, r, fn in (("info", r_info, lambda t: parse_info_json(t, self.devices)),
                            ("status", r_stat, (lambda t: parse_status_json(t, self.devices)) if self.status_json else (lambda t: parse_status_table(t, self.devices)))):
            try:
                if r["rc"] != 0:
                    raise RuntimeError(f"rc={r['rc']} {r['err'][:300]}")
                for d, v in fn(r["out"]).items():
                    devs[d].update(v)
            except Exception as e:  # noqa: BLE001 - recorded per sample
                err.append({"call": name, "error": f"{type(e).__name__}: {e}"[:400], "raw": r["out"][:2000]})
        try:
            if r_ps["rc"] != 0:
                raise RuntimeError(f"rc={r_ps['rc']} {r_ps['err'][:300]}")
            allp = parse_ps_json(r_ps["out"]) if self.ps_json else parse_ps_table(r_ps["out"])
            ps = [p for p in allp if not p["devices"] or set(p["devices"]) & set(self.devices)]  # unknown device list kept (conservative)
        except Exception as e:  # noqa: BLE001
            ps = None
            err.append({"call": "ps", "error": f"{type(e).__name__}: {e}"[:400], "raw": r_ps["out"][:2000]})
        for d in self.devices:
            if not devs[d]:
                err.append({"call": "parse", "error": f"device {d} missing in smi output"})
        return {"dev": devs, "ps": ps, "err": err, "call_ms": [r_info["ms"], r_stat["ms"], r_ps["ms"]]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--devices", default="npu4,npu5")
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--watch-pid", type=int, default=None)
    ap.add_argument("--duration-s", type=float, default=None)
    ap.add_argument("--call-timeout", type=float, default=5.0)
    ap.add_argument("--fake", action="store_true")
    a = ap.parse_args(argv)
    stop = {"why": None}

    def on_sig(signum, _frame):
        stop["why"] = signal.Signals(signum).name

    signal.signal(signal.SIGTERM, on_sig)
    signal.signal(signal.SIGINT, on_sig)
    s = Sampler(a)
    with open(a.out, "a", encoding="utf-8") as f:
        def put(rec):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()

        put({"kind": "header", "t_ns": time.time_ns(), "pid": os.getpid(), "argv": list(sys.argv), "devices": s.devices, "interval_s": a.interval,
             "watch_pid": a.watch_pid, "fake": a.fake, "status_json": s.status_json, "ps_json": s.ps_json, "help": s.helps})
        t_begin = time.monotonic()
        due = t_begin
        n = 0
        while stop["why"] is None:
            t0 = time.time_ns()
            pc0 = time.perf_counter_ns()
            rec = s.read()
            t1 = time.time_ns()
            rec = {"kind": "sample", "i": n, "t_ns": t0, "t_end_ns": t1, "t_mid_ns": (t0 + t1) // 2, "perf_ns": pc0, **rec, "load1": os.getloadavg()[0]}
            if a.watch_pid:
                rec["watch"] = proc_mem(a.watch_pid)
            due += a.interval
            now = time.monotonic()
            if now > due:
                rec["late"] = round(now - due, 3)
                due = now
            put(rec)
            n += 1
            if a.duration_s is not None and now - t_begin >= a.duration_s:
                stop["why"] = "duration"
                break
            if a.watch_pid and not alive(a.watch_pid):
                stop["why"] = "watch_pid_gone"
                break
            while stop["why"] is None and time.monotonic() < due:
                time.sleep(min(0.05, max(0.0, due - time.monotonic())))
        put({"kind": "end", "t_ns": time.time_ns(), "samples": n, "reason": stop["why"]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
