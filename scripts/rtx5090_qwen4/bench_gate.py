#!/usr/bin/env python3
"""
Reproducible Steady-State Benchmark & Lossless Greedy Parity Gate
for RTX 5090 D SGLang Qwen4-35B-A3B-NVFP4 (+ DFlash2).

Usage examples:
  ~/sglang/.venv/bin/python ~/sglang/bench/bench_gate.py --tag baseline_dflash2 --save-golden
  ~/sglang/.venv/bin/python ~/sglang/bench/bench_gate.py --spec-off --tag baseline_raw --save-golden
  ~/sglang/.venv/bin/python ~/sglang/bench/bench_gate.py --tag opt_marlin --extra-args "--chunked-prefill-size 8192"
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import atexit
import difflib
import fcntl
import json
import os
import random
import re
import shlex
import signal
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import aiohttp

HOME = Path.home()
SGLANG_ROOT = HOME / "sglang"
REPO_DIR = SGLANG_ROOT / "src" / "sglang-qwen4"
MODEL_DIR = SGLANG_ROOT / "models" / "Qwen4-35B-A3B-NVFP4"
BENCH_DIR = SGLANG_ROOT / "bench"
RESULTS_DIR = BENCH_DIR / "results"
LOGS_DIR = BENCH_DIR / "logs"
HISTORY_JSONL = BENCH_DIR / "history.jsonl"
HISTORY_MD = BENCH_DIR / "history.md"
START_SCRIPT_DEFAULT = SGLANG_ROOT / "start-qwen4-5090.sh"
LOCK_PATH = "/tmp/gpu5090.lock"
MODEL_NAME = "Qwen4-35B-A3B"


# ---------------------------------------------------------------------------
# GPU Mutex (deadlock-safe whether invoked directly or inside `flock`)
# ---------------------------------------------------------------------------
class GPULock:
    def __init__(self, path: str = LOCK_PATH):
        self.path = path
        self.fd: Optional[int] = None
        self.owned = False

    def _already_held_by_ancestor(self) -> bool:
        if os.environ.get("GPU5090_LOCK_HELD") == "1":
            return True
        fd_dir = Path("/proc/self/fd")
        if fd_dir.exists():
            for entry in fd_dir.iterdir():
                try:
                    target = os.readlink(entry)
                    if os.path.realpath(target) == os.path.realpath(self.path):
                        return True
                except OSError:
                    pass
        return False

    def __enter__(self):
        if self._already_held_by_ancestor():
            self.owned = False
            os.environ["GPU5090_LOCK_HELD"] = "1"
            return self
        self.fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o666)
        fcntl.flock(self.fd, fcntl.LOCK_EX)
        self.owned = True
        os.environ["GPU5090_LOCK_HELD"] = "1"
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.owned and self.fd is not None:
            try:
                fcntl.flock(self.fd, fcntl.LOCK_UN)
            finally:
                os.close(self.fd)
                self.fd = None
                self.owned = False


# ---------------------------------------------------------------------------
# Hardware Telemetry Sampler (nvidia-smi + /proc/meminfo)
# ---------------------------------------------------------------------------
class TelemetrySampler:
    def __init__(self, interval_s: float = 0.25):
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._phase = "idle"
        self._samples: list[dict[str, Any]] = []
        self._thread: Optional[threading.Thread] = None

    def set_phase(self, phase: str):
        with self._lock:
            self._phase = phase

    @staticmethod
    def _read_host_ram_gib() -> float:
        info = {}
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 2:
                        info[parts[0].rstrip(":")] = int(parts[1])
            total_kb = info.get("MemTotal", 0)
            avail_kb = info.get("MemAvailable", 0)
            return (total_kb - avail_kb) / (1024.0 * 1024.0)
        except Exception:
            return 0.0

    @staticmethod
    def query_gpu_once() -> Optional[dict[str, float]]:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,utilization.memory,power.draw,clocks.current.sm,memory.used,memory.total,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=3,
            ).strip()
            line = out.splitlines()[0]
            vals = [float(x.strip()) for x in line.split(",")]
            return {
                "gpu_util_pct": vals[0],
                "mem_bw_util_pct": vals[1],
                "power_w": vals[2],
                "sm_clock_mhz": vals[3],
                "vram_used_mib": vals[4],
                "vram_total_mib": vals[5],
                "temp_c": vals[6],
            }
        except Exception:
            return None

    def _run(self):
        while not self._stop.is_set():
            g = self.query_gpu_once()
            ram = self._read_host_ram_gib()
            if g is not None:
                with self._lock:
                    phase = self._phase
                g["host_ram_gib"] = round(ram, 2)
                g["phase"] = phase
                g["ts"] = time.time()
                with self._lock:
                    self._samples.append(g)
            self._stop.wait(self.interval_s)

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)

    def summarize(self) -> dict[str, Any]:
        with self._lock:
            samples = list(self._samples)

        def agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
            if not rows:
                return {}
            keys = [
                "gpu_util_pct",
                "mem_bw_util_pct",
                "power_w",
                "sm_clock_mhz",
                "vram_used_mib",
                "host_ram_gib",
            ]
            out = {"n_samples": len(rows)}
            for k in keys:
                vals = [r[k] for r in rows]
                out[f"{k}_mean"] = round(statistics.mean(vals), 1)
                out[f"{k}_max"] = round(max(vals), 1)
            return out

        by_phase: dict[str, list[dict[str, Any]]] = {}
        active_rows = []
        for s in samples:
            p = s["phase"]
            by_phase.setdefault(p, []).append(s)
            if p != "idle":
                active_rows.append(s)

        return {
            "active_overall": agg(active_rows),
            "by_phase": {p: agg(rows) for p, rows in by_phase.items() if p != "idle"},
        }


# ---------------------------------------------------------------------------
# Server Launch Parsing & Lifecycle Management
# ---------------------------------------------------------------------------
def parse_start_script_exports(script_path: Path) -> dict[str, str]:
    """Parse `export KEY=VALUE` assignments from start-qwen4-5090.sh."""
    exports: dict[str, str] = {}
    for line in script_path.read_text().splitlines():
        s = line.strip()
        if not s.startswith("export "):
            continue
        m = re.match(r'^export\s+([A-Za-z_][A-Za-z0-9_]*)=(.+)$', s)
        if not m:
            continue
        key, raw_val = m.group(1), m.group(2).strip()
        # Strip surrounding double/single quotes
        if (raw_val.startswith('"') and raw_val.endswith('"')) or (
            raw_val.startswith("'") and raw_val.endswith("'")
        ):
            raw_val = raw_val[1:-1]
        # Skip PATH / LD_LIBRARY_PATH (handled explicitly below)
        if key in ("PATH", "LD_LIBRARY_PATH"):
            continue
        raw_val = raw_val.replace("${HOME}", str(HOME))
        # Expand ${VAR:-default}
        def _expand(match):
            var_name, default_val = match.group(1), match.group(2)
            return os.environ.get(var_name, default_val)
        raw_val = re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*):-([^}]*)\}", _expand, raw_val)
        exports[key] = raw_val
    return exports


def parse_start_script(script_path: Path) -> list[str]:
    """Parse sglang.launch_server CLI args from start-qwen4-5090.sh."""
    text = script_path.read_text()
    joined = re.sub(r"\\\n\s*", " ", text)
    launch_line = None
    for line in joined.splitlines():
        s = line.strip()
        if "sglang.launch_server" in s and not s.startswith("#"):
            launch_line = s
            break
    if not launch_line:
        raise RuntimeError(f"Could not find sglang.launch_server command in {script_path}")

    idx = launch_line.index("sglang.launch_server") + len("sglang.launch_server")
    arg_str = launch_line[idx:].strip()
    arg_str = arg_str.replace("${HOME}", str(HOME))
    arg_str = re.sub(r"\$\{HOST:-([^}]+)\}", r"\1", arg_str)
    arg_str = re.sub(r"\$\{PORT:-([^}]+)\}", r"\1", arg_str)
    tokens = shlex.split(arg_str)
    tokens = [t for t in tokens if t != "$@" and t != "$*"]
    return tokens


def strip_flag(args: list[str], flag: str) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(args):
        tok = args[i]
        if tok == flag:
            i += 1
            if i < len(args) and not args[i].startswith("--"):
                i += 1
            continue
        if tok.startswith(flag + "="):
            i += 1
            continue
        out.append(tok)
        i += 1
    return out


def strip_prefix_flags(args: list[str], prefix: str) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(args):
        tok = args[i]
        if tok.startswith(prefix):
            if "=" in tok:
                i += 1
            else:
                i += 1
                if i < len(args) and not args[i].startswith("--"):
                    i += 1
            continue
        out.append(tok)
        i += 1
    return out


def merge_args(base_args: list[str], extra_args: list[str]) -> list[str]:
    """Override matching flags in base_args with extra_args."""
    args = list(base_args)
    i = 0
    to_append: list[str] = []
    while i < len(extra_args):
        tok = extra_args[i]
        if tok == "--drop-flag" and i + 1 < len(extra_args):
            args = strip_flag(args, extra_args[i + 1])
            i += 2
            continue
        if tok.startswith("--"):
            flag_name = tok.split("=", 1)[0]
            args = strip_flag(args, flag_name)
            to_append.append(tok)
            if "=" not in tok and i + 1 < len(extra_args) and not extra_args[i + 1].startswith("--"):
                to_append.append(extra_args[i + 1])
                i += 2
                continue
        else:
            to_append.append(tok)
        i += 1
    return args + to_append


def gpu_compute_apps() -> list[str]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        return [l.strip() for l in out.splitlines() if l.strip()]
    except Exception:
        return []


class SGLangServer:
    def __init__(
        self,
        start_script: Path,
        port: int,
        spec_off: bool,
        extra_args: str,
        log_path: Path,
    ):
        self.start_script = start_script
        self.port = port
        self.spec_off = spec_off
        self.extra_args = extra_args
        self.log_path = log_path
        self.proc: Optional[subprocess.Popen] = None
        self.log_fp = None
        self.final_args: list[str] = []
        self._cleaned = False

    def build_cmd(self) -> tuple[list[str], dict[str, str]]:
        args = parse_start_script(self.start_script)
        if self.spec_off:
            args = strip_prefix_flags(args, "--speculative-")
            args = strip_flag(args, "--enable-linear-replayssm-spec")
            args = strip_flag(args, "--max-mamba-cache-size")

        override = ["--host", "127.0.0.1", "--port", str(self.port)]
        if "--decode-log-interval" not in self.extra_args:
            override += ["--decode-log-interval", "10"]
        args = merge_args(args, override)

        if self.extra_args.strip():
            args = merge_args(args, shlex.split(self.extra_args))

        self.final_args = args
        cmd = [str(SGLANG_ROOT / ".venv" / "bin" / "python"), "-m", "sglang.launch_server"] + args

        env = os.environ.copy()
        script_exports = parse_start_script_exports(self.start_script)
        for k, v in script_exports.items():
            env.setdefault(k, v)
        cuda_home = "/usr/local/cuda-13.5"
        env["CUDA_HOME"] = cuda_home
        env["PATH"] = f"{cuda_home}/bin:{SGLANG_ROOT / '.venv' / 'bin'}:{env.get('PATH', '')}"
        env["LD_LIBRARY_PATH"] = f"{cuda_home}/lib64:{env.get('LD_LIBRARY_PATH', '')}"
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0")
        env["HF_HUB_OFFLINE"] = env.get("HF_HUB_OFFLINE", "1")
        env["FLASHINFER_WORKSPACE_BASE"] = str(SGLANG_ROOT / "cache")
        env["MAX_JOBS"] = env.get("MAX_JOBS", "4")
        env["CMAKE_BUILD_PARALLEL_LEVEL"] = env.get("CMAKE_BUILD_PARALLEL_LEVEL", "4")
        return cmd, env

    def start(self, timeout_s: int = 420) -> float:
        apps = gpu_compute_apps()
        if apps:
            raise RuntimeError(f"GPU not clean before benchmark launch! Compute apps: {apps}")

        cmd, env = self.build_cmd()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_fp = open(self.log_path, "w", buffering=1)
        t0 = time.perf_counter()
        self.proc = subprocess.Popen(
            cmd,
            cwd="/tmp",
            env=env,
            stdout=self.log_fp,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        atexit.register(self.stop)

        import urllib.request

        url = f"http://127.0.0.1:{self.port}/health"
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if self.proc.poll() is not None:
                tail = self._read_log_tail(60)
                raise RuntimeError(
                    f"SGLang server exited early with code {self.proc.returncode}.\n--- LOG TAIL ---\n{tail}"
                )
            try:
                with urllib.request.urlopen(url, timeout=2) as resp:
                    if resp.status == 200:
                        return time.perf_counter() - t0
            except Exception:
                pass
            time.sleep(1.0)

        tail = self._read_log_tail(60)
        self.stop()
        raise TimeoutError(f"SGLang server did not become healthy in {timeout_s}s.\n--- LOG TAIL ---\n{tail}")

    def _read_log_tail(self, lines: int = 60) -> str:
        try:
            txt = self.log_path.read_text(errors="replace")
            return "\n".join(txt.splitlines()[-lines:])
        except Exception:
            return ""

    def log_size(self) -> int:
        try:
            return self.log_path.stat().st_size
        except Exception:
            return 0

    def read_log_slice(self, start_offset: int) -> str:
        try:
            with open(self.log_path, "rb") as f:
                f.seek(start_offset)
                return f.read().decode("utf-8", errors="replace")
        except Exception:
            return ""

    def parse_startup_info(self) -> dict[str, Any]:
        txt = self.log_path.read_text(errors="replace") if self.log_path.exists() else ""
        info: dict[str, Any] = {}
        m = re.search(r"max_running_requests is capped to (\d+)([^\n]*)", txt)
        if m:
            info["max_running_requests_capped_to"] = int(m.group(1))
            info["max_running_requests_cap_reason"] = m.group(2).strip()
        m2 = re.search(r"max_running_requests=(\d+)", txt)
        if m2:
            info["max_running_requests_effective"] = int(m2.group(1))
        m3 = re.search(r"Draft metadata glue graph[^\n]*", txt)
        if m3:
            info["draft_glue_graph"] = m3.group(0).strip()
        m4 = re.search(r"available gpu memory[^\n]*", txt, re.IGNORECASE)
        if m4:
            info["avail_gpu_mem_line"] = m4.group(0).strip()
        m5 = re.search(r"max_total_num_tokens=(\d+)", txt)
        if m5:
            info["max_total_num_tokens"] = int(m5.group(1))
        m6 = re.search(r"GDN[^\n]*verify=[^\n]*", txt)
        if m6:
            info["gdn_backend_line"] = m6.group(0).strip()
        else:
            m6b = re.search(r"verify=[^\n,]+[^\n]*", txt)
            if m6b:
                info["gdn_backend_line"] = m6b.group(0).strip()
        m7 = re.search(r"Capture cuda graph[^\n]*", txt)
        if m7:
            info["cuda_graph_line"] = m7.group(0).strip()
        return info

    def stop(self):
        if self._cleaned:
            return
        self._cleaned = True
        if self.proc is not None and self.proc.poll() is None:
            try:
                pgid = os.getpgid(self.proc.pid)
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            deadline = time.time() + 12.0
            while time.time() < deadline:
                if self.proc.poll() is not None:
                    break
                time.sleep(0.25)
            if self.proc.poll() is None:
                try:
                    pgid = os.getpgid(self.proc.pid)
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    self.proc.wait(timeout=5)
                except Exception:
                    pass
        if self.log_fp is not None:
            try:
                self.log_fp.close()
            except Exception:
                pass
            self.log_fp = None

        deadline = time.time() + 15.0
        while time.time() < deadline:
            if not gpu_compute_apps():
                break
            time.sleep(0.5)


# ---------------------------------------------------------------------------
# Deterministic Prompt Generators & Correctness Validators
# ---------------------------------------------------------------------------
ARITH_EXPR = "(347 * 289) - (193 * 146) + 5819"
ARITH_EXPECTED = (347 * 289) - (193 * 146) + 5819  # 77924

# Exact Mac M5 Max code-edit parity workloads (from bench_4workloads.py / bench_5workloads.py)
MAC_SAMPLE_FILE = '''"""Async token-bucket rate limiter and circuit breaker for local inference gateways."""
from __future__ import annotations

import asyncio
import dataclasses
import logging
import time
from collections import deque
from typing import Any, Awaitable, Callable, Deque, Dict, Optional, TypeVar

logger = logging.getLogger(__name__)
T = TypeVar("T")


@dataclasses.dataclass
class RateLimitConfig:
    requests_per_second: float = 20.0
    burst_capacity: int = 40
    max_queue_wait_s: float = 5.0
    key_ttl_s: float = 300.0
    cleanup_interval_s: float = 60.0


@dataclasses.dataclass
class CircuitBreakerConfig:
    failure_threshold: int = 5
    recovery_timeout_s: float = 30.0
    half_open_max_calls: int = 2
    tracked_status_codes: tuple[int, ...] = (500, 502, 503, 504)


class RateLimitExceededError(RuntimeError):
    def __init__(self, key: str, retry_after_s: float) -> None:
        super().__init__(f"Rate limit exceeded for {key!r}; retry after {retry_after_s:.2f}s")
        self.key = key
        self.retry_after_s = retry_after_s


class CircuitOpenError(RuntimeError):
    def __init__(self, service: str, remaining_s: float) -> None:
        super().__init__(f"Circuit breaker open for {service!r}; {remaining_s:.2f}s remaining")
        self.service = service
        self.remaining_s = remaining_s


class _BucketState:
    __slots__ = ("tokens", "last_refill", "last_seen")

    def __init__(self, capacity: float, now: float) -> None:
        self.tokens = capacity
        self.last_refill = now
        self.last_seen = now


class AsyncTokenBucketLimiter:
    def __init__(self, config: RateLimitConfig) -> None:
        if config.requests_per_second <= 0:
            raise ValueError("requests_per_second must be positive")
        if config.burst_capacity <= 0:
            raise ValueError("burst_capacity must be positive")
        self._cfg = config
        self._buckets: Dict[str, _BucketState] = {}
        self._lock = asyncio.Lock()
        self._last_cleanup = time.monotonic()

    def _refill(self, bucket: _BucketState, now: float) -> None:
        elapsed = max(0.0, now - bucket.last_refill)
        if elapsed > 0.0:
            bucket.tokens = min(
                float(self._cfg.burst_capacity),
                bucket.tokens + elapsed * self._cfg.requests_per_second,
            )
            bucket.last_refill = now
        bucket.last_seen = now

    def _evict_stale(self, now: float) -> None:
        if now - self._last_cleanup < self._cfg.cleanup_interval_s:
            return
        cutoff = now - self._cfg.key_ttl_s
        stale = [k for k, v in self._buckets.items() if v.last_seen < cutoff]
        for key in stale:
            del self._buckets[key]
        self._last_cleanup = now

    async def acquire(self, key: str, cost: float = 1.0) -> float:
        if cost <= 0:
            raise ValueError("cost must be positive")
        if cost > self._cfg.burst_capacity:
            raise ValueError("cost cannot exceed burst_capacity")
        deadline = time.monotonic() + self._cfg.max_queue_wait_s
        while True:
            async with self._lock:
                now = time.monotonic()
                self._evict_stale(now)
                bucket = self._buckets.get(key)
                if bucket is None:
                    bucket = _BucketState(float(self._cfg.burst_capacity), now)
                    self._buckets[key] = bucket
                self._refill(bucket, now)
                if bucket.tokens >= cost:
                    bucket.tokens -= cost
                    return 0.0
                deficit = cost - bucket.tokens
                wait_s = deficit / self._cfg.requests_per_second
            if time.monotonic() + wait_s > deadline:
                raise RateLimitExceededError(key, wait_s)
            await asyncio.sleep(min(wait_s, 0.05))


class AsyncCircuitBreaker:
    def __init__(self, service: str, config: CircuitBreakerConfig) -> None:
        self._service = service
        self._cfg = config
        self._state = "closed"
        self._failures: Deque[float] = deque(maxlen=config.failure_threshold)
        self._opened_at: float = 0.0
        self._half_open_inflight: int = 0
        self._lock = asyncio.Lock()

    @property
    def state(self) -> str:
        return self._state

    async def _before_call(self) -> None:
        async with self._lock:
            now = time.monotonic()
            if self._state == "open":
                elapsed = now - self._opened_at
                if elapsed < self._cfg.recovery_timeout_s:
                    raise CircuitOpenError(self._service, self._cfg.recovery_timeout_s - elapsed)
                self._state = "half_open"
                self._half_open_inflight = 0
            if self._state == "half_open":
                if self._half_open_inflight >= self._cfg.half_open_max_calls:
                    raise CircuitOpenError(self._service, 1.0)
                self._half_open_inflight += 1

    async def _on_success(self) -> None:
        async with self._lock:
            if self._state == "half_open":
                self._half_open_inflight = max(0, self._half_open_inflight - 1)
                self._state = "closed"
                self._failures.clear()
                logger.info("Circuit breaker closed for %s", self._service)

    async def _on_failure(self, now: float) -> None:
        async with self._lock:
            if self._state == "half_open":
                self._half_open_inflight = max(0, self._half_open_inflight - 1)
                self._state = "open"
                self._opened_at = now
                logger.warning("Circuit breaker re-opened for %s", self._service)
                return
            self._failures.append(now)
            if len(self._failures) >= self._cfg.failure_threshold:
                self._state = "open"
                self._opened_at = now
                logger.warning("Circuit breaker opened for %s", self._service)

    async def call(self, fn: Callable[[], Awaitable[T]]) -> T:
        await self._before_call()
        try:
            result = await fn()
        except Exception:
            await self._on_failure(time.monotonic())
            raise
        await self._on_success()
        return result


class GatewayResiliencePolicy:
    def __init__(
        self,
        service: str,
        rate_cfg: Optional[RateLimitConfig] = None,
        cb_cfg: Optional[CircuitBreakerConfig] = None,
    ) -> None:
        self.limiter = AsyncTokenBucketLimiter(rate_cfg or RateLimitConfig())
        self.breaker = AsyncCircuitBreaker(service, cb_cfg or CircuitBreakerConfig())

    async def execute(self, key: str, fn: Callable[[], Awaitable[T]], cost: float = 1.0) -> T:
        await self.limiter.acquire(key, cost=cost)
        return await self.breaker.call(fn)
'''

MAC_BIG_FILE = (
    MAC_SAMPLE_FILE
    + "\n\n"
    + MAC_SAMPLE_FILE.replace("AsyncTokenBucketLimiter", "SyncFallbackTokenBucket")
    .replace("AsyncCircuitBreaker", "SecondaryCircuitBreaker")
    .replace("GatewayResiliencePolicy", "BackupGatewayPolicy")
)

MAC_AGENTIC_MED_PROMPT = (
    "Below is a Python module. Return the COMPLETE updated file with exactly two targeted changes:\n"
    "1) In `AsyncTokenBucketLimiter`, add a `stats()` method returning `{active_keys, total_acquired, total_rejected}` and increment those counters.\n"
    "2) In `AsyncCircuitBreaker`, add a `reset()` async method that clears failures and sets state to `'closed'`.\n"
    "Keep every other line, docstring, and signature verbatim. Output ONLY the complete Python file.\n\n```python\n"
    + MAC_SAMPLE_FILE
    + "\n```"
)

MAC_AGENTIC_BIG_PROMPT = (
    "Return the COMPLETE Python file below with ONLY one change: in `BackupGatewayPolicy.execute`, "
    'add `logger.debug("executing %s", key)` right before `await self.limiter.acquire(key, cost=cost)`. '
    "Keep every other line verbatim. Output ONLY the Python file.\n\n```python\n"
    + MAC_BIG_FILE
    + "\n```"
)

CODE_EDIT_SNIPPET = '''"""Asynchronous TTL-aware Token Bucket & LRU Cache service module."""

from __future__ import annotations

import asyncio
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Generic, Hashable, Iterable, List, Optional, Tuple, TypeVar

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


@dataclass
class CacheMetrics:
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    expirations: int = 0
    puts: int = 0
    deletes: int = 0
    total_lookup_ns: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return (self.hits / total) if total > 0 else 0.0

    def snapshot(self) -> Dict[str, Any]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "expirations": self.expirations,
            "puts": self.puts,
            "deletes": self.deletes,
            "hit_rate": round(self.hit_rate, 4),
            "avg_lookup_us": round((self.total_lookup_ns / max(1, self.hits + self.misses)) / 1000.0, 2),
        }


@dataclass
class CacheEntry(Generic[V]):
    value: V
    created_at: float
    expires_at: Optional[float]
    size_bytes: int = 1
    access_count: int = 0
    tags: Tuple[str, ...] = field(default_factory=tuple)

    def is_expired(self, now: float) -> bool:
        return self.expires_at is not None and now >= self.expires_at


class TokenBucketLimiter:
    """Sliding token bucket for per-tenant admission control."""

    def __init__(self, rate_per_sec: float, burst_capacity: float, clock: Callable[[], float] = time.monotonic):
        if rate_per_sec <= 0 or burst_capacity <= 0:
            raise ValueError("rate_per_sec and burst_capacity must be positive")
        self.rate_per_sec = float(rate_per_sec)
        self.burst_capacity = float(burst_capacity)
        self._clock = clock
        self._tokens = float(burst_capacity)
        self._last_refill = self._clock()
        self._lock = asyncio.Lock()

    def _refill(self, now: float) -> None:
        elapsed = max(0.0, now - self._last_refill)
        if elapsed > 0:
            self._tokens = min(self.burst_capacity, self._tokens + elapsed * self.rate_per_sec)
            self._last_refill = now

    async def allow(self, cost: float = 1.0) -> bool:
        if cost <= 0:
            return True
        async with self._lock:
            now = self._clock()
            self._refill(now)
            if self._tokens >= cost:
                self._tokens -= cost
                return True
            return False

    async def wait_time(self, cost: float = 1.0) -> float:
        async with self._lock:
            now = self._clock()
            self._refill(now)
            if self._tokens >= cost:
                return 0.0
            return (cost - self._tokens) / self.rate_per_sec


class AsyncTTLLRUCache(Generic[K, V]):
    """In-memory bounded LRU cache supporting per-entry TTL, byte budgets, and tag invalidation."""

    def __init__(
        self,
        max_items: int = 1024,
        max_bytes: int = 64 * 1024 * 1024,
        default_ttl_s: Optional[float] = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        if max_items <= 0 or max_bytes <= 0:
            raise ValueError("max_items and max_bytes must be positive")
        self.max_items = max_items
        self.max_bytes = max_bytes
        self.default_ttl_s = default_ttl_s
        self._clock = clock
        self._store: OrderedDict[K, CacheEntry[V]] = OrderedDict()
        self._tag_index: Dict[str, set[K]] = {}
        self._current_bytes = 0
        self._metrics = CacheMetrics()
        self._lock = asyncio.Lock()

    def _remove_key_unlocked(self, key: K) -> Optional[CacheEntry[V]]:
        entry = self._store.pop(key, None)
        if entry is None:
            return None
        self._current_bytes -= entry.size_bytes
        for tag in entry.tags:
            bucket = self._tag_index.get(tag)
            if bucket is not None:
                bucket.discard(key)
                if not bucket:
                    self._tag_index.pop(tag, None)
        return entry

    def _purge_expired_unlocked(self, now: float, limit: int = 64) -> int:
        removed = 0
        expired_keys: List[K] = []
        for k, entry in self._store.items():
            if entry.is_expired(now):
                expired_keys.append(k)
                if len(expired_keys) >= limit:
                    break
        for k in expired_keys:
            self._remove_key_unlocked(k)
            self._metrics.expirations += 1
            removed += 1
        return removed

    def _evict_if_needed_unlocked(self) -> int:
        evicted = 0
        while self._store and (len(self._store) > self.max_items or self._current_bytes > self.max_bytes):
            oldest_key, _ = next(iter(self._store.items()))
            self._remove_key_unlocked(oldest_key)
            self._metrics.evictions += 1
            evicted += 1
        return evicted

    async def get(self, key: K, default: Optional[V] = None) -> Optional[V]:
        t0 = time.perf_counter_ns()
        async with self._lock:
            now = self._clock()
            entry = self._store.get(key)
            if entry is None:
                self._metrics.misses += 1
                self._metrics.total_lookup_ns += time.perf_counter_ns() - t0
                return default
            if entry.is_expired(now):
                self._remove_key_unlocked(key)
                self._metrics.expirations += 1
                self._metrics.misses += 1
                self._metrics.total_lookup_ns += time.perf_counter_ns() - t0
                return default
            self._store.move_to_end(key, last=True)
            entry.access_count += 1
            self._metrics.hits += 1
            self._metrics.total_lookup_ns += time.perf_counter_ns() - t0
            return entry.value

    async def put(
        self,
        key: K,
        value: V,
        ttl_s: Optional[float] = None,
        size_bytes: int = 1,
        tags: Iterable[str] = (),
    ) -> bool:
        """Insert or update an entry.

        BUGGY IMPLEMENTATION BELOW:
        1) If size_bytes > self.max_bytes, it still inserts and then evicts itself instead of rejecting.
        2) If ttl_s == 0, `ttl_s or self.default_ttl_s` mistakenly falls back to default_ttl_s.
        3) Updating an existing key forgets to subtract the old size_bytes and clean stale tags.
        4) Does not purge expired entries before evicting live entries.
        """
        async with self._lock:
            now = self._clock()
            effective_ttl = ttl_s or self.default_ttl_s
            expires_at = (now + effective_ttl) if effective_ttl is not None else None
            entry = CacheEntry(
                value=value,
                created_at=now,
                expires_at=expires_at,
                size_bytes=size_bytes,
                tags=tuple(tags),
            )
            self._store[key] = entry
            self._store.move_to_end(key, last=True)
            self._current_bytes += size_bytes
            for tag in entry.tags:
                self._tag_index.setdefault(tag, set()).add(key)
            self._metrics.puts += 1
            self._evict_if_needed_unlocked()
            return True

    async def delete(self, key: K) -> bool:
        async with self._lock:
            removed = self._remove_key_unlocked(key)
            if removed is not None:
                self._metrics.deletes += 1
                return True
            return False

    async def invalidate_tag(self, tag: str) -> int:
        async with self._lock:
            keys = list(self._tag_index.get(tag, ()))
            for k in keys:
                self._remove_key_unlocked(k)
                self._metrics.deletes += 1
            return len(keys)

    async def stats(self) -> Dict[str, Any]:
        async with self._lock:
            snap = self._metrics.snapshot()
            snap["items"] = len(self._store)
            snap["bytes"] = self._current_bytes
            snap["tags"] = len(self._tag_index)
            return snap
'''


def build_parity_cases() -> list[dict[str, Any]]:
    return [
        {
            "name": "zh_prose",
            "enable_thinking": False,
            "max_tokens": 256,
            "messages": [
                {
                    "role": "user",
                    "content": "请用流畅、严谨的中文写一段约200字的科普短文，解释为什么在大语言模型单请求自回归解码阶段，GPU显存带宽而不是算力通常是主要瓶颈，并简要提及量化和投机解码如何缓解这一瓶颈。",
                }
            ],
        },
        {
            "name": "json_out",
            "enable_thinking": False,
            "max_tokens": 320,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Return ONLY a single valid JSON object (no markdown fences, no extra text) "
                        "with top-level key \"gpus\" containing a list of exactly 3 objects for "
                        "\"RTX 5090 D\", \"H100 SXM\", and \"B200\". Each object must contain keys: "
                        "\"name\" (string), \"arch\" (string), \"vram_gb\" (integer), "
                        "\"bandwidth_gbps\" (integer), and \"features\" (array of 2 short strings)."
                    ),
                }
            ],
        },
        {
            "name": "thinking",
            "enable_thinking": True,
            "max_tokens": 2048,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        f"Compute the exact integer value of {ARITH_EXPR}. "
                        "Verify each intermediate multiplication carefully, and end your final answer "
                        "with the exact line: FINAL_ANSWER: <integer>"
                    ),
                }
            ],
        },
        {
            "name": "code_edit",
            "enable_thinking": False,
            "max_tokens": 640,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Below is a Python module implementing `AsyncTTLLRUCache`. "
                        "Fix all 4 bugs listed in the docstring of `AsyncTTLLRUCache.put` "
                        "(reject entries with `size_bytes <= 0` or `size_bytes > self.max_bytes` returning False, "
                        "handle `ttl_s == 0` properly without falling back to default_ttl_s, "
                        "cleanly remove an existing key before reinserting so byte count and tags stay exact, "
                        "and purge expired entries before evicting live entries). "
                        "Output ONLY the corrected Python method `async def put(...)` inside a single ```python code block.\n\n"
                        f"```python\n{CODE_EDIT_SNIPPET}\n```"
                    ),
                }
            ],
        },
        {
            "name": "conv",
            "enable_thinking": False,
            "max_tokens": 512,
            "messages": [
                {"role": "user", "content": "Hi! Can you help me understand KV cache management in modern LLM inference engines?"},
                {
                    "role": "assistant",
                    "content": "Sure! Modern LLM engines decouple logical token sequences from physical GPU memory blocks so memory is not fragmented and shared prefixes can be reused across requests.",
                },
                {
                    "role": "user",
                    "content": "Great. Now give a concise bilingual comparison (first a short English paragraph, then a short Chinese paragraph) of PagedAttention vs RadixAttention prefix caching in SGLang.",
                },
            ],
        },
        {
            "name": "agentic_med",
            "enable_thinking": False,
            "max_tokens": 2400,
            "messages": [
                {
                    "role": "user",
                    "content": MAC_AGENTIC_MED_PROMPT,
                }
            ],
        },
        {
            "name": "agentic_big",
            "enable_thinking": False,
            "max_tokens": 3800,
            "messages": [
                {
                    "role": "user",
                    "content": MAC_AGENTIC_BIG_PROMPT,
                }
            ],
        },
    ]


def has_repetition_loop(text: str) -> bool:
    if len(text) < 120:
        return False
    window = 24
    counts: dict[str, int] = {}
    for i in range(0, len(text) - window, 6):
        sub = text[i : i + window]
        if sub.strip() == "":
            continue
        c = counts.get(sub, 0) + 1
        counts[sub] = c
        if c >= 6:
            return True
    return False


def has_code_repetition_loop(text: str) -> bool:
    """Detect degenerate repetition loops in large multi-class Python files without false-positiving on legit repeated idioms."""
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 16]
    if len(lines) < 20:
        return False
    run = 1
    for i in range(1, len(lines)):
        if lines[i] == lines[i - 1]:
            run += 1
            if run >= 6:
                return True
        else:
            run = 1
    # Check repeating 4-line blocks
    block_counts: dict[tuple[str, ...], int] = {}
    for i in range(len(lines) - 3):
        blk = tuple(lines[i : i + 4])
        c = block_counts.get(blk, 0) + 1
        block_counts[blk] = c
        if c >= 6:
            return True
    return False


def _extract_python_code(content: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", content, re.DOTALL)
    return m.group(1) if m else content.strip()


def validate_parity_case(name: str, content: str, reasoning: str, finish_reason: Optional[str]) -> tuple[bool, list[str]]:
    errors: list[str] = []
    if not content or not content.strip():
        errors.append("empty_content")
        return False, errors

    if name in ("agentic_med", "agentic_big"):
        if has_code_repetition_loop(content) or has_repetition_loop(reasoning):
            errors.append("repetition_loop_detected")
    else:
        if has_repetition_loop(content) or has_repetition_loop(reasoning):
            errors.append("repetition_loop_detected")

    if name == "zh_prose":
        cjk = sum(1 for ch in content if "\u4e00" <= ch <= "\u9fff")
        if len(content.strip()) < 80:
            errors.append(f"too_short({len(content.strip())})")
        if cjk < 40:
            errors.append(f"low_cjk({cjk})")
    elif name == "json_out":
        raw = content.strip()
        try:
            obj = json.loads(raw)
        except Exception as e:
            errors.append(f"json_parse_error:{e}")
            obj = None
        if isinstance(obj, dict):
            gpus = obj.get("gpus")
            if not isinstance(gpus, list) or len(gpus) != 3:
                errors.append("json_gpus_len!=3")
            else:
                req_keys = {"name", "arch", "vram_gb", "bandwidth_gbps", "features"}
                for idx, g in enumerate(gpus):
                    if not isinstance(g, dict) or not req_keys.issubset(g.keys()):
                        errors.append(f"json_gpu_{idx}_missing_keys")
        elif obj is not None:
            errors.append("json_not_object")
    elif name == "thinking":
        if not reasoning or len(reasoning.strip()) < 20:
            errors.append("missing_reasoning_content")
        clean_num = content.replace(",", "")
        if str(ARITH_EXPECTED) not in clean_num:
            errors.append(f"wrong_arithmetic(expected {ARITH_EXPECTED})")
        if finish_reason == "length":
            errors.append("truncated_by_max_tokens")
    elif name == "code_edit":
        m = re.search(r"```(?:python)?\s*\n(.*?)```", content, re.DOTALL)
        code = m.group(1) if m else content
        if "async def put" not in code:
            errors.append("missing_async_def_put")
        indented = "\n".join("    " + line for line in code.splitlines())
        try:
            ast.parse(f"class _Tmp:\n{indented}\n")
        except SyntaxError as e:
            errors.append(f"python_syntax_error:{e}")
        if "_remove_key_unlocked" not in code:
            errors.append("missing_remove_key_fix")
        if "_purge_expired_unlocked" not in code:
            errors.append("missing_purge_expired_fix")
    elif name == "conv":
        cjk = sum(1 for ch in content if "\u4e00" <= ch <= "\u9fff")
        ascii_alpha = sum(1 for ch in content if ch.isascii() and ch.isalpha())
        if cjk < 20:
            errors.append(f"missing_chinese({cjk})")
        if ascii_alpha < 50:
            errors.append(f"missing_english({ascii_alpha})")
    elif name == "agentic_med":
        code = _extract_python_code(content)
        if finish_reason == "length":
            errors.append("truncated_by_max_tokens")
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            errors.append(f"python_syntax_error:{e}")
            tree = None
        for cls_name in ("AsyncTokenBucketLimiter", "AsyncCircuitBreaker", "GatewayResiliencePolicy"):
            if f"class {cls_name}" not in code:
                errors.append(f"missing_class_{cls_name}")
        for tok in ("active_keys", "total_acquired", "total_rejected"):
            if tok not in code:
                errors.append(f"missing_stats_field_{tok}")
        if tree is not None:
            classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
            lim = classes.get("AsyncTokenBucketLimiter")
            if lim is None or not any(
                isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "stats" for n in lim.body
            ):
                errors.append("missing_limiter_stats_method")
            cb = classes.get("AsyncCircuitBreaker")
            if cb is None or not any(
                isinstance(n, ast.AsyncFunctionDef) and n.name == "reset" for n in cb.body
            ):
                errors.append("missing_breaker_async_reset_method")
    elif name == "agentic_big":
        # Exact Mac validity check + full Python AST + verbatim edit verification
        if not ("logger.debug" in content and "BackupGatewayPolicy" in content):
            errors.append("failed_mac_big_marker_check")
        code = _extract_python_code(content)
        if finish_reason == "length":
            errors.append("truncated_by_max_tokens")
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            errors.append(f"python_syntax_error:{e}")
            tree = None
        for cls_name in (
            "AsyncTokenBucketLimiter",
            "AsyncCircuitBreaker",
            "GatewayResiliencePolicy",
            "SyncFallbackTokenBucket",
            "SecondaryCircuitBreaker",
            "BackupGatewayPolicy",
        ):
            if f"class {cls_name}" not in code:
                errors.append(f"missing_class_{cls_name}")
        if tree is not None:
            classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
            bgp = classes.get("BackupGatewayPolicy")
            exec_fn = None
            if bgp is not None:
                for n in bgp.body:
                    if isinstance(n, ast.AsyncFunctionDef) and n.name == "execute":
                        exec_fn = n
                        break
            if exec_fn is None:
                errors.append("missing_BackupGatewayPolicy_execute")
            else:
                exec_src = ast.get_source_segment(code, exec_fn) or ""
                idx_dbg = exec_src.find("logger.debug")
                idx_acq = exec_src.find("self.limiter.acquire")
                if idx_dbg < 0:
                    errors.append("missing_logger_debug_in_BackupGatewayPolicy_execute")
                elif idx_acq < 0 or idx_dbg > idx_acq:
                    errors.append("logger_debug_not_before_acquire")
        if len(code.splitlines()) < 340:
            errors.append(f"incomplete_file_lines({len(code.splitlines())})")
        else:
            sim = difflib.SequenceMatcher(None, MAC_BIG_FILE, code).ratio()
            if sim < 0.90:
                errors.append(f"low_verbatim_preservation(sim={sim:.3f})")

    return (len(errors) == 0), errors


def compare_to_golden(actual: dict[str, Any], golden: dict[str, Any]) -> dict[str, Any]:
    a_c = actual.get("content", "")
    g_c = golden.get("content", "")
    a_r = actual.get("reasoning_content", "")
    g_r = golden.get("reasoning_content", "")
    exact = (a_c == g_c) and (a_r == g_r)

    a_full = (a_r + "\n---\n" + a_c) if (a_r or g_r) else a_c
    g_full = (g_r + "\n---\n" + g_c) if (a_r or g_r) else g_c

    min_len = min(len(a_full), len(g_full))
    first_diff = min_len
    for idx in range(min_len):
        if a_full[idx] != g_full[idx]:
            first_diff = idx
            break
    if first_diff == min_len and len(a_full) == len(g_full):
        first_diff = -1
    max_len = max(1, len(a_full), len(g_full))
    prefix_ratio = 1.0 if first_diff == -1 else (first_diff / max_len)
    sim = difflib.SequenceMatcher(None, g_full, a_full).ratio()
    res: dict[str, Any] = {
        "exact_match": exact,
        "first_diff_char": first_diff,
        "prefix_match_ratio": round(prefix_ratio, 4),
        "similarity": round(sim, 4),
    }
    if not exact and first_diff >= 0:
        s = max(0, first_diff - 25)
        res["diff_snippet_golden"] = g_full[s : first_diff + 45]
        res["diff_snippet_actual"] = a_full[s : first_diff + 45]
    return res


# ---------------------------------------------------------------------------
# Realistic Synthetic Long-Prompt Builder (exact token count via Qwen4Tokenizer)
# ---------------------------------------------------------------------------
TECH_SENTENCES = [
    "In Blackwell SM120 architectures, Tensor Memory Accelerator units overlap asynchronous global-to-shared transfers with warp-group matrix multiply-accumulate instructions across GDDR7 channels.",
    "Hybrid recurrent-attention models combine Gated DeltaNet linear recurrence layers with sparse full-attention blocks, reducing per-token KV cache footprint while maintaining long-range retrieval accuracy.",
    "Radix tree prefix caching matches shared token trajectories across multi-turn sessions by hashing block boundaries and preserving recurrent state checkpoints at regular token intervals.",
    "Block speculative verification evaluates K candidate draft tokens in parallel inside a single target forward pass, shifting decode execution from pure memory-bandwidth bound toward compute efficiency.",
    "NVFP4 block-scaled quantization stores 4-bit mantissa weights alongside per-16-element FP8 E4M3 micro-scales and a tensor-level FP32 global scale factor to preserve numerical fidelity.",
    "Per-layer embedding offload streams compressed n-gram projection vectors from pinned host DDR5 memory across PCIe Gen5 lanes while overlapping compute kernels on independent CUDA streams.",
    "Continuous batching schedulers balance prefill chunk sizes against active decode queues so time-to-first-token spikes do not stall steady-state inter-token latency for concurrent users.",
    "CUDA graph capture eliminates Python dispatcher overhead and driver launch latency during fixed-shape verification steps, keeping GPU compute units saturated across microsecond kernels.",
    "Sparse indexer modules score historical key pages using low-precision FP8 dot products before routing only top-k relevant pages into the dense flash attention kernel.",
    "Warp-specialized persistent GEMM kernels assign producer warps to descriptor loads and consumer warps to register-resident epilogue reductions without global memory round-trips.",
    "Memory pool fragmentation increases tail latency when variable-length agentic tool responses interleave with short conversational queries under tight VRAM envelopes.",
    "Hyper-connection residual streams mix multiple hidden branches through learned gating weights that can be fused directly into adjacent RMSNorm layer boundaries.",
]


class PromptTokenSizer:
    def __init__(self, model_dir: Path):
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)

    def build_unique_doc(self, target_tokens: int, seed: int, topic_tag: str) -> str:
        rng = random.Random(seed)
        est_sentences = max(20, int(target_tokens / 18) + 25)
        parts = [f"Technical Telemetry Dossier [{topic_tag} | run-seed={seed} | nonce={rng.randint(10**8, 10**9 - 1)}]\n"]
        for i in range(est_sentences):
            s = rng.choice(TECH_SENTENCES)
            layer_id = rng.randint(0, 63)
            bw = round(rng.uniform(410.0, 1740.0), 1)
            lat = round(rng.uniform(12.5, 980.0), 2)
            parts.append(f"[Sec {i:04d} | L{layer_id:02d} | {bw} GB/s | {lat} us | id={rng.randint(1000,9999)}] {s}\n")
        raw = "".join(parts)
        ids = self.tok.encode(raw, add_special_tokens=False)
        if len(ids) < target_tokens:
            while len(ids) < target_tokens:
                extra = f"[Pad {len(ids)} | {rng.randint(10000,99999)}] {rng.choice(TECH_SENTENCES)}\n"
                ids.extend(self.tok.encode(extra, add_special_tokens=False))
        ids = ids[:target_tokens]
        return self.tok.decode(ids, skip_special_tokens=True)


# ---------------------------------------------------------------------------
# Async Streaming OpenAI Client + Spec Accept Parser
# ---------------------------------------------------------------------------
def extract_spec_details(obj: Any) -> Optional[dict[str, Any]]:
    if isinstance(obj, dict):
        if "spec_accept_length" in obj or "spec_verify_ct" in obj:
            return obj
        for v in obj.values():
            found = extract_spec_details(v)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for v in obj:
            found = extract_spec_details(v)
            if found is not None:
                return found
    return None


def parse_accept_len_from_log(log_slice: str) -> dict[str, Optional[float]]:
    accept_lens = [float(x) for x in re.findall(r"accept len:\s*([0-9]+(?:\.[0-9]+)?)", log_slice)]
    block_lens = [float(x) for x in re.findall(r"block accept len:\s*([0-9]+(?:\.[0-9]+)?)", log_slice)]
    accept_rates = [float(x) for x in re.findall(r"accept rate:\s*([0-9]+(?:\.[0-9]+)?)", log_slice)]
    return {
        "log_accept_len": round(statistics.mean(accept_lens), 3) if accept_lens else None,
        "log_block_accept_len": round(statistics.mean(block_lens), 3) if block_lens else None,
        "log_accept_rate": round(statistics.mean(accept_rates), 3) if accept_rates else None,
    }


async def flush_cache(session: aiohttp.ClientSession, port: int):
    try:
        async with session.post(f"http://127.0.0.1:{port}/flush_cache", timeout=aiohttp.ClientTimeout(total=15)) as r:
            await r.read()
    except Exception:
        pass


async def stream_chat_request(
    session: aiohttp.ClientSession,
    port: int,
    messages: list[dict[str, str]],
    max_tokens: int,
    enable_thinking: bool = False,
    temperature: float = 0.0,
    seed: int = 42,
) -> dict[str, Any]:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 1.0,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
        "return_spec_tokens_details": True,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }

    t_start = time.perf_counter()
    t_first: Optional[float] = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: dict[str, Any] = {}
    spec_details: Optional[dict[str, Any]] = None
    finish_reason: Optional[str] = None

    async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=300)) as resp:
        if resp.status != 200:
            body = await resp.text()
            raise RuntimeError(f"HTTP {resp.status} from server: {body[:400]}")
        async for raw_line in resp.content:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            if chunk.get("usage"):
                usage = chunk["usage"]
            sd = extract_spec_details(chunk)
            if sd is not None:
                spec_details = sd

            choices = chunk.get("choices") or []
            if choices:
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = c0["finish_reason"]
                delta = c0.get("delta") or {}
                rc = delta.get("reasoning_content") or ""
                ct = delta.get("content") or ""
                if (rc or ct) and t_first is None:
                    t_first = time.perf_counter()
                if rc:
                    reasoning_parts.append(rc)
                if ct:
                    content_parts.append(ct)

    t_end = time.perf_counter()
    if t_first is None:
        t_first = t_end

    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    ttft_s = max(1e-6, t_first - t_start)
    decode_s = max(1e-6, t_end - t_first)
    total_s = max(1e-6, t_end - t_start)

    decode_tok_s = ((completion_tokens - 1) / decode_s) if completion_tokens > 1 else (completion_tokens / total_s)
    ms_per_tok = (1000.0 / decode_tok_s) if decode_tok_s > 0 else 0.0
    prefill_tok_s = (prompt_tokens / ttft_s) if prompt_tokens > 0 else 0.0

    accept_len = None
    block_accept_len = None
    verify_ct = None
    if spec_details:
        al = spec_details.get("spec_accept_length")
        if al and al > 0:
            accept_len = round(float(al), 3)
        bal = spec_details.get("spec_block_accept_length")
        if bal and bal > 0:
            block_accept_len = round(float(bal), 3)
        vc = spec_details.get("spec_verify_ct")
        if vc and vc > 0:
            verify_ct = int(vc)
            if accept_len is None and completion_tokens > 0:
                accept_len = round(completion_tokens / verify_ct, 3)

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "t_start": t_start,
        "t_first": t_first,
        "t_end": t_end,
        "ttft_ms": round(ttft_s * 1000.0, 2),
        "decode_s": round(decode_s, 4),
        "total_s": round(total_s, 4),
        "decode_tok_s": round(decode_tok_s, 2),
        "ms_per_tok": round(ms_per_tok, 3),
        "e2e_tok_s": round(completion_tokens / total_s, 2),
        "prefill_tok_s": round(prefill_tok_s, 1),
        "accept_len": accept_len,
        "block_accept_len": block_accept_len,
        "spec_verify_ct": verify_ct,
        "finish_reason": finish_reason,
        "content": "".join(content_parts),
        "reasoning_content": "".join(reasoning_parts),
    }


def summarize_trials(trials: list[dict[str, Any]], log_spec: dict[str, Optional[float]]) -> dict[str, Any]:
    tok_s = [t["decode_tok_s"] for t in trials]
    ms_tok = [t["ms_per_tok"] for t in trials]
    ttfts = [t["ttft_ms"] for t in trials]
    prefill = [t["prefill_tok_s"] for t in trials]
    comp = [t["completion_tokens"] for t in trials]
    ptok = [t["prompt_tokens"] for t in trials]
    als = [t["accept_len"] for t in trials if t.get("accept_len") is not None]
    bals = [t["block_accept_len"] for t in trials if t.get("block_accept_len") is not None]

    accept_len_val = round(statistics.mean(als), 3) if als else log_spec.get("log_accept_len")
    block_al_val = round(statistics.mean(bals), 3) if bals else log_spec.get("log_block_accept_len")

    return {
        "n_trials": len(trials),
        "prompt_tokens": int(round(statistics.mean(ptok))),
        "completion_tokens": int(round(statistics.mean(comp))),
        "decode_tok_s_median": round(statistics.median(tok_s), 2),
        "decode_tok_s_mean": round(statistics.mean(tok_s), 2),
        "ms_per_tok_median": round(statistics.median(ms_tok), 3),
        "ms_per_tok_mean": round(statistics.mean(ms_tok), 3),
        "ttft_ms_median": round(statistics.median(ttfts), 2),
        "ttft_ms_mean": round(statistics.mean(ttfts), 2),
        "prefill_tok_s_median": round(statistics.median(prefill), 1),
        "prefill_tok_s_mean": round(statistics.mean(prefill), 1),
        "accept_len": accept_len_val,
        "block_accept_len": block_al_val,
        "log_accept_len": log_spec.get("log_accept_len"),
    }


def detect_max_running_requests(server: SGLangServer, server_info: dict[str, Any]) -> int:
    if "max_running_requests_capped_to" in server_info:
        return int(server_info["max_running_requests_capped_to"])
    if "max_running_requests_effective" in server_info:
        return int(server_info["max_running_requests_effective"])
    fa = server.final_args
    for i, tok in enumerate(fa):
        if tok == "--max-running-requests" and i + 1 < len(fa):
            try:
                return int(fa[i + 1])
            except ValueError:
                pass
        elif tok.startswith("--max-running-requests="):
            try:
                return int(tok.split("=", 1)[1])
            except ValueError:
                pass
    return 12


# ---------------------------------------------------------------------------
# Main Benchmark Suite Execution
# ---------------------------------------------------------------------------
async def run_suite(
    server: SGLangServer,
    server_info: dict[str, Any],
    sampler: TelemetrySampler,
    sizer: PromptTokenSizer,
    args: argparse.Namespace,
) -> dict[str, Any]:
    port = args.port
    spec_off = args.spec_off
    mode = "raw" if spec_off else "dflash"
    results: dict[str, Any] = {"mode": mode, "parity": {}, "speed": {}}

    conn = aiohttp.TCPConnector(limit=64)
    async with aiohttp.ClientSession(connector=conn) as session:
        # 1. WARMUP (Short decode + 2K/4K/8K prefill + prefix-cached extend + c=2 JIT before ANY timing!)
        print("[bench_gate] Warming up decode + prefill JIT kernels...", flush=True)
        sampler.set_phase("warmup")
        t_w0 = time.perf_counter()
        await stream_chat_request(
            session, port, [{"role": "user", "content": "Briefly explain CUDA warps in 3 sentences."}],
            max_tokens=64, enable_thinking=False,
        )
        if not args.mac_parity_only:
            await stream_chat_request(
                session, port, [{"role": "user", "content": "What is 17 * 23?"}],
                max_tokens=96, enable_thinking=True,
            )
        warm_2k = sizer.build_unique_doc(2000, seed=9001, topic_tag="warmup2k")
        await stream_chat_request(
            session, port, [{"role": "user", "content": f"Summarize the key theme in one sentence:\n\n{warm_2k}"}],
            max_tokens=16, enable_thinking=False,
        )
        warm_4k = sizer.build_unique_doc(4050, seed=9002, topic_tag="warmup4k")
        await stream_chat_request(
            session, port, [{"role": "user", "content": f"Summarize the key theme in one sentence:\n\n{warm_4k}"}],
            max_tokens=16, enable_thinking=False,
        )
        if not args.mac_parity_only:
            # Warm up 8K prefill + prefix-cached turn-2 extend JIT (sparse QSA extend with cached tokens > 2048)
            warm_8k = sizer.build_unique_doc(8100, seed=9003, topic_tag="warmup8k")
            warm_t1_msgs = [
                {"role": "system", "content": f"Reference dossier:\n\n{warm_8k}"},
                {"role": "user", "content": "Acknowledge receipt briefly."},
            ]
            await flush_cache(session, port)
            wr1 = await stream_chat_request(session, port, warm_t1_msgs, max_tokens=16, enable_thinking=False)
            warm_t2_doc = sizer.build_unique_doc(115, seed=9004, topic_tag="warmup_t2")
            warm_t2_msgs = warm_t1_msgs + [
                {"role": "assistant", "content": wr1["content"] or "Acknowledged."},
                {"role": "user", "content": f"Note addendum:\n\n{warm_t2_doc}"},
            ]
            await stream_chat_request(session, port, warm_t2_msgs, max_tokens=16, enable_thinking=False)
            # Warm up batch=2 decode path
            await flush_cache(session, port)
            await asyncio.gather(
                stream_chat_request(session, port, [{"role": "user", "content": "Count from 1 to 10."}], max_tokens=32, enable_thinking=False),
                stream_chat_request(session, port, [{"role": "user", "content": "Name 5 planets."}], max_tokens=32, enable_thinking=False),
            )
        await flush_cache(session, port)
        results["warmup_s"] = round(time.perf_counter() - t_w0, 2)
        print(f"[bench_gate] Warmup complete in {results['warmup_s']}s.", flush=True)

        # 2. CORRECTNESS & GREEDY PARITY GATE
        if not args.skip_parity:
            parity_cases = build_parity_cases()
            if args.mac_parity_only:
                parity_cases = [c for c in parity_cases if c["name"] in ("agentic_med", "agentic_big")]
            print(f"[bench_gate] Running Correctness & Greedy Parity Gate ({len(parity_cases)} workloads)...", flush=True)
            sampler.set_phase("parity")
            golden_path = BENCH_DIR / (args.golden_name or f"golden_{mode}.json")
            golden_raw_path = BENCH_DIR / "golden_raw.json"
            golden_data = json.loads(golden_path.read_text()) if golden_path.exists() else None
            golden_raw_data = json.loads(golden_raw_path.read_text()) if golden_raw_path.exists() else None

            parity_outputs: dict[str, Any] = {}
            structural_all_pass = True
            exact_matches = 0

            for case in parity_cases:
                await flush_cache(session, port)
                log_off = server.log_size()
                out = await stream_chat_request(
                    session,
                    port,
                    case["messages"],
                    max_tokens=case["max_tokens"],
                    enable_thinking=case["enable_thinking"],
                    temperature=0.0,
                    seed=42,
                )
                log_spec = parse_accept_len_from_log(server.read_log_slice(log_off))
                ok, errs = validate_parity_case(
                    case["name"], out["content"], out["reasoning_content"], out["finish_reason"]
                )
                if not ok:
                    structural_all_pass = False

                entry: dict[str, Any] = {
                    "structural_pass": ok,
                    "errors": errs,
                    "prompt_tokens": out["prompt_tokens"],
                    "completion_tokens": out["completion_tokens"],
                    "finish_reason": out["finish_reason"],
                    "ttft_ms": out["ttft_ms"],
                    "decode_tok_s": out["decode_tok_s"],
                    "e2e_tok_s": out["e2e_tok_s"],
                    "accept_len": out["accept_len"] if out["accept_len"] is not None else log_spec.get("log_accept_len"),
                    "block_accept_len": out["block_accept_len"] if out["block_accept_len"] is not None else log_spec.get("log_block_accept_len"),
                    "spec_verify_ct": out["spec_verify_ct"],
                    "content": out["content"],
                    "reasoning_content": out["reasoning_content"],
                }
                if golden_data and case["name"] in golden_data:
                    cmp_same = compare_to_golden(entry, golden_data[case["name"]])
                    entry["vs_golden"] = cmp_same
                    if cmp_same["exact_match"]:
                        exact_matches += 1
                if (not spec_off) and golden_raw_data and case["name"] in golden_raw_data:
                    entry["vs_golden_raw"] = compare_to_golden(entry, golden_raw_data[case["name"]])

                parity_outputs[case["name"]] = entry
                status_str = "PASS" if ok else f"FAIL({errs})"
                eq_str = ""
                if "vs_golden" in entry:
                    v = entry["vs_golden"]
                    eq_str = " | EXACT" if v["exact_match"] else f" | DIFF@char{v['first_diff_char']}(sim={v['similarity']})"
                print(
                    f"  parity/{case['name']:11s}: {status_str}{eq_str} "
                    f"(comp={out['completion_tokens']}, {out['decode_tok_s']:.1f} tok/s, TTFT={out['ttft_ms']:.1f}ms, al={entry['accept_len']})",
                    flush=True,
                )

            saved_fresh_golden = False
            if args.save_golden or not golden_path.exists():
                golden_to_save = dict(golden_data) if (args.update_missing_golden and golden_data) else {}
                for k, v in parity_outputs.items():
                    if args.update_missing_golden and k in golden_to_save:
                        continue
                    golden_to_save[k] = {
                        "content": v["content"],
                        "reasoning_content": v["reasoning_content"],
                        "completion_tokens": v["completion_tokens"],
                        "finish_reason": v["finish_reason"],
                    }
                golden_path.write_text(json.dumps(golden_to_save, ensure_ascii=False, indent=2))
                print(f"[bench_gate] Saved golden parity outputs to {golden_path}", flush=True)
                if not args.update_missing_golden:
                    saved_fresh_golden = True
            elif args.update_missing_golden and golden_data is not None:
                updated = False
                golden_to_save = dict(golden_data)
                for k, v in parity_outputs.items():
                    if k not in golden_to_save:
                        golden_to_save[k] = {
                            "content": v["content"],
                            "reasoning_content": v["reasoning_content"],
                            "completion_tokens": v["completion_tokens"],
                            "finish_reason": v["finish_reason"],
                        }
                        updated = True
                if updated:
                    golden_path.write_text(json.dumps(golden_to_save, ensure_ascii=False, indent=2))
                    print(f"[bench_gate] Updated missing golden keys in {golden_path}", flush=True)

            if not structural_all_pass:
                gate_status = "FAIL"
            elif saved_fresh_golden:
                gate_status = "SAVED_GOLDEN"
            elif exact_matches == len(parity_cases):
                gate_status = "PASS_EXACT"
            else:
                gate_status = "PASS_STRUCT_WITH_DIFF"

            results["parity"] = {
                "structural_all_pass": structural_all_pass,
                "exact_matches": exact_matches,
                "total_cases": len(parity_cases),
                "golden_file": golden_path.name,
                "gate_status": gate_status,
                "cases": {
                    k: {kk: vv for kk, vv in v.items() if kk not in ("content", "reasoning_content")}
                    for k, v in parity_outputs.items()
                },
            }

        # 3. SINGLE-REQUEST STEADY-STATE DECODE SUITE
        print("[bench_gate] Running steady-state decode benchmarks...", flush=True)
        sampler.set_phase("decode")
        decode_prompts = {
            "conv": (
                False,
                256,
                [
                    {"role": "user", "content": "Explain how modern GPU memory hierarchies (registers, SRAM/SMEM, L2, HBM/GDDR7) affect LLM inference latency and throughput."},
                    {"role": "assistant", "content": "During decode, small batch sizes make weight loads from off-chip memory the bottleneck, while prefill becomes compute-bound on Tensor Cores."},
                    {"role": "user", "content": "Now dive deeper into how FlashAttention and speculative decoding exploit SRAM and arithmetic intensity to speed up both phases. Give a clear technical breakdown."},
                ],
            ),
            "prose": (
                False,
                256,
                [
                    {
                        "role": "user",
                        "content": "请撰写一篇结构清晰、内容详实的中文技术文章（约400字），介绍混合线性注意力架构（如 Gated DeltaNet 与稀疏全注意力结合）在长上下文推理中的显存优势与工程实现挑战。",
                    }
                ],
            ),
            "thinking": (
                True,
                384,
                [
                    {
                        "role": "user",
                        "content": "A GPU has 1792 GB/s memory bandwidth and 32 GB VRAM. A sparse MoE model activates 3.2 GB of NVFP4 weights per token plus 180 MB of KV and state reads. Compute the theoretical memory-bound decode latency in ms/token and max tok/s, then compute effective throughput if speculative decoding achieves 4.5 accepted tokens per verify step at 1.35x step latency.",
                    }
                ],
            ),
            "json": (
                False,
                256,
                [
                    {
                        "role": "user",
                        "content": (
                            "Generate a valid JSON object containing a \"benchmarks\" array with 5 entries for "
                            "SGLang inference scenarios (short_chat, long_prefill, code_edit, json_extract, reasoning). "
                            "Each entry must have keys: scenario, prompt_tokens, output_tokens, bottleneck, recommended_flags (array of 3 strings), notes."
                        ),
                    }
                ],
            ),
            "code_edit": (
                False,
                256,
                [
                    {
                        "role": "user",
                        "content": (
                            "Rewrite `AsyncTTLLRUCache.put` from the following Python module to fix all 4 bugs cleanly, "
                            "and also add a concise unit-test function `test_put_fixes()` verifying all 4 behaviors:\n\n"
                            f"```python\n{CODE_EDIT_SNIPPET}\n```"
                        ),
                    }
                ],
            ),
            "agentic_med": (
                False,
                2400,
                [{"role": "user", "content": MAC_AGENTIC_MED_PROMPT}],
            ),
            "agentic_big": (
                False,
                3800,
                [{"role": "user", "content": MAC_AGENTIC_BIG_PROMPT}],
            ),
        }

        if spec_off:
            raw_keys = ("agentic_med", "agentic_big") if args.mac_parity_only else ("conv", "prose", "code_edit")
            raw_trials = []
            log_off = server.log_size()
            for wname in raw_keys:
                eth, mtok, msgs = decode_prompts[wname]
                await flush_cache(session, port)
                r = await stream_chat_request(session, port, msgs, max_tokens=mtok, enable_thinking=eth)
                raw_trials.append(r)
                if args.mac_parity_only:
                    s_one = summarize_trials([r], {})
                    ok_one, errs_one = validate_parity_case(wname, r["content"], r["reasoning_content"], r["finish_reason"])
                    s_one["valid"] = ok_one
                    s_one["errors"] = errs_one
                    results["speed"][f"raw_{wname}"] = s_one
                    print(
                        f"  raw_{wname:11s}: {s_one['decode_tok_s_median']:6.2f} tok/s | comp={s_one['completion_tokens']} | "
                        f"TTFT {s_one['ttft_ms_median']:6.1f} ms | valid={ok_one}",
                        flush=True,
                    )
            if not args.mac_parity_only:
                log_spec = parse_accept_len_from_log(server.read_log_slice(log_off))
                results["speed"]["raw_decode"] = summarize_trials(raw_trials, log_spec)
                rd = results["speed"]["raw_decode"]
                print(
                    f"  raw_decode: {rd['decode_tok_s_median']:.2f} tok/s median ({rd['ms_per_tok_median']:.2f} ms/tok, mean={rd['decode_tok_s_mean']:.2f})",
                    flush=True,
                )
        else:
            run_workloads = (
                [("agentic_med", decode_prompts["agentic_med"]), ("agentic_big", decode_prompts["agentic_big"])]
                if args.mac_parity_only
                else list(decode_prompts.items())
            )
            for wname, (eth, mtok, msgs) in run_workloads:
                if wname in ("agentic_med", "agentic_big"):
                    n_rep = 1 if args.quick else 2
                else:
                    n_rep = 2 if args.quick else 3
                trials = []
                log_off = server.log_size()
                for _ in range(n_rep):
                    await flush_cache(session, port)
                    r = await stream_chat_request(session, port, msgs, max_tokens=mtok, enable_thinking=eth)
                    trials.append(r)
                log_spec = parse_accept_len_from_log(server.read_log_slice(log_off))
                s = summarize_trials(trials, log_spec)
                extra_str = ""
                if wname in ("agentic_med", "agentic_big"):
                    val_flags = [
                        validate_parity_case(wname, t["content"], t["reasoning_content"], t["finish_reason"])[0]
                        for t in trials
                    ]
                    s["valid"] = all(val_flags)
                    extra_str = f" | comp={s['completion_tokens']} | valid={s['valid']}"
                results["speed"][f"dflash_{wname}"] = s
                print(
                    f"  dflash_{wname:11s}: {s['decode_tok_s_median']:6.2f} tok/s (mean {s['decode_tok_s_mean']:6.2f}) | "
                    f"TTFT {s['ttft_ms_median']:6.1f} ms | accept_len={s['accept_len']} (block={s['block_accept_len']}){extra_str}",
                    flush=True,
                )

        if args.mac_parity_only:
            sampler.set_phase("idle")
            return results

        # 4. COLD PREFILL SUITE (4K & 16K unique uncached prompts)
        print("[bench_gate] Running cold prefill benchmarks (4K & 16K)...", flush=True)
        for label, target_toks, n_trials, base_seed in [
            ("prefill_cold_4k", 4050, 2 if args.quick else 3, 4000),
            ("prefill_cold_16k", 16340, 1 if args.quick else 2, 16000),
        ]:
            sampler.set_phase(label)
            trials = []
            for i in range(n_trials):
                doc = sizer.build_unique_doc(target_toks, seed=base_seed + i * 17, topic_tag=f"{label}_t{i}")
                msgs = [
                    {
                        "role": "user",
                        "content": f"Read the following technical telemetry dossier and reply with ONLY its dossier ID and one-sentence summary:\n\n{doc}",
                    }
                ]
                await flush_cache(session, port)
                r = await stream_chat_request(session, port, msgs, max_tokens=16, enable_thinking=False)
                trials.append(r)
            s = summarize_trials(trials, {})
            results["speed"][label] = {
                "n_trials": s["n_trials"],
                "prompt_tokens": s["prompt_tokens"],
                "ttft_ms_median": s["ttft_ms_median"],
                "ttft_ms_mean": s["ttft_ms_mean"],
                "prefill_tok_s_median": s["prefill_tok_s_median"],
                "prefill_tok_s_mean": s["prefill_tok_s_mean"],
            }
            print(
                f"  {label:18s}: prompt={s['prompt_tokens']} tok | TTFT {s['ttft_ms_median']:7.1f} ms | "
                f"prefill {s['prefill_tok_s_median']:7.1f} tok/s (mean {s['prefill_tok_s_mean']:.1f})",
                flush=True,
            )

        # 5. MULTI-TURN PREFIX-CACHED PREFILL (8K shared prefix + 128 new)
        print("[bench_gate] Running multi-turn prefix cache benchmark (8K -> turn2 +128)...", flush=True)
        sampler.set_phase("prefill_prefix")
        n_pairs = 1 if args.quick else 2
        t1_list, t2_list, sp_list = [], [], []
        p1_toks, p2_toks = [], []
        for i in range(n_pairs):
            prefix_doc = sizer.build_unique_doc(8100, seed=8000 + i * 31, topic_tag=f"prefix8k_t{i}")
            followup_doc = sizer.build_unique_doc(115, seed=8500 + i * 31, topic_tag=f"turn2_t{i}")
            turn1_msgs = [
                {"role": "system", "content": f"You are a systems performance analyst. Reference dossier:\n\n{prefix_doc}"},
                {"role": "user", "content": "Acknowledge receipt of the dossier in one short sentence."},
            ]
            await flush_cache(session, port)
            r1 = await stream_chat_request(session, port, turn1_msgs, max_tokens=24, enable_thinking=False)
            turn2_msgs = turn1_msgs + [
                {"role": "assistant", "content": r1["content"] or "Acknowledged."},
                {
                    "role": "user",
                    "content": f"Now incorporate this addendum and give a one-sentence conclusion:\n\n{followup_doc}",
                },
            ]
            r2 = await stream_chat_request(session, port, turn2_msgs, max_tokens=16, enable_thinking=False)
            t1_list.append(r1["ttft_ms"])
            t2_list.append(r2["ttft_ms"])
            sp_list.append(r1["ttft_ms"] / max(0.1, r2["ttft_ms"]))
            p1_toks.append(r1["prompt_tokens"])
            p2_toks.append(r2["prompt_tokens"])

        results["speed"]["prefill_prefix_turn2"] = {
            "n_pairs": n_pairs,
            "turn1_prompt_tokens": int(round(statistics.mean(p1_toks))),
            "turn2_prompt_tokens": int(round(statistics.mean(p2_toks))),
            "turn1_ttft_ms_median": round(statistics.median(t1_list), 2),
            "turn2_ttft_ms_median": round(statistics.median(t2_list), 2),
            "speedup_median": round(statistics.median(sp_list), 2),
            "turn1_ttft_ms_mean": round(statistics.mean(t1_list), 2),
            "turn2_ttft_ms_mean": round(statistics.mean(t2_list), 2),
        }
        pt = results["speed"]["prefill_prefix_turn2"]
        print(
            f"  prefill_prefix_turn2: T1({pt['turn1_prompt_tokens']}t)={pt['turn1_ttft_ms_median']:.1f}ms -> "
            f"T2({pt['turn2_prompt_tokens']}t)={pt['turn2_ttft_ms_median']:.1f}ms | speedup={pt['speedup_median']:.2f}x",
            flush=True,
        )

        # 6. CONCURRENCY SUITE (c=2, c=4, c=8, c=12, plus c=16/24 when max_running_requests permits)
        eff_max_req = detect_max_running_requests(server, server_info)
        if args.conc_levels:
            conc_levels = [int(x.strip()) for x in args.conc_levels.split(",") if x.strip()]
        elif spec_off:
            conc_levels = [2]
        else:
            conc_levels = [2, 4, 8, 12]
            if eff_max_req >= 16:
                conc_levels.append(16)
            if eff_max_req >= 24:
                conc_levels.append(24)
        print(f"[bench_gate] Running concurrency benchmarks {conc_levels} (effective max_running_requests={eff_max_req})...", flush=True)
        for c in conc_levels:
            sampler.set_phase(f"concurrent_c{c}")
            await flush_cache(session, port)
            log_off = server.log_size()
            tasks = []
            for j in range(c):
                p_doc = sizer.build_unique_doc(96, seed=7000 + c * 100 + j, topic_tag=f"conc_c{c}_r{j}")
                msgs = [
                    {
                        "role": "user",
                        "content": f"Based on the following technical snippet, write a clear ~200-word explanation of GPU inference optimization strategies:\n\n{p_doc}",
                    }
                ]
                tasks.append(stream_chat_request(session, port, msgs, max_tokens=256, enable_thinking=False))
            t_wall0 = time.perf_counter()
            outs = await asyncio.gather(*tasks)
            wall_s = time.perf_counter() - t_wall0
            log_spec = parse_accept_len_from_log(server.read_log_slice(log_off))

            total_comp = sum(o["completion_tokens"] for o in outs)
            decode_window_s = max(1e-6, max(o["t_end"] for o in outs) - min(o["t_first"] for o in outs))
            agg_decode_tok_s = sum(max(0, o["completion_tokens"] - 1) for o in outs) / decode_window_s
            agg_e2e_tok_s = total_comp / max(1e-6, wall_s)
            per_req_tok_s = [o["decode_tok_s"] for o in outs]
            ttfts = [o["ttft_ms"] for o in outs]
            als = [o["accept_len"] for o in outs if o.get("accept_len") is not None]
            accept_val = round(statistics.mean(als), 3) if als else log_spec.get("log_accept_len")

            results["speed"][f"concurrent_c{c}"] = {
                "concurrency": c,
                "total_completion_tokens": total_comp,
                "wall_s": round(wall_s, 3),
                "agg_decode_tok_s": round(agg_decode_tok_s, 2),
                "agg_e2e_tok_s": round(agg_e2e_tok_s, 2),
                "per_req_decode_tok_s_median": round(statistics.median(per_req_tok_s), 2),
                "per_req_decode_tok_s_mean": round(statistics.mean(per_req_tok_s), 2),
                "ttft_ms_median": round(statistics.median(ttfts), 1),
                "ttft_ms_max": round(max(ttfts), 1),
                "accept_len": accept_val,
            }
            cs = results["speed"][f"concurrent_c{c}"]
            print(
                f"  concurrent_c{c}: agg_decode={cs['agg_decode_tok_s']:6.2f} tok/s (e2e={cs['agg_e2e_tok_s']:6.2f}) | "
                f"per_req_med={cs['per_req_decode_tok_s_median']:6.2f} tok/s | TTFT med/max={cs['ttft_ms_median']:.0f}/{cs['ttft_ms_max']:.0f} ms | accept={accept_val}",
                flush=True,
            )

        sampler.set_phase("idle")

    return results


def git_info() -> dict[str, Any]:
    def run_git(*a: str) -> str:
        try:
            return subprocess.check_output(["git", "-C", str(REPO_DIR), *a], text=True, timeout=5).strip()
        except Exception:
            return ""

    return {
        "branch": run_git("rev-parse", "--abbrev-ref", "HEAD"),
        "commit": run_git("rev-parse", "--short", "HEAD"),
        "dirty": bool(run_git("status", "--porcelain")),
    }


def regenerate_history_md():
    if not HISTORY_JSONL.exists():
        return
    rows = []
    for line in HISTORY_JSONL.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    lines = [
        "# RTX 5090 D SGLang Qwen4-35B-A3B Benchmark History\n",
        "| Timestamp | Tag | Git | Mode | Parity | Raw/Conv tok/s | Prose | Think | JSON | CodeEdit | AgenticMed | AgenticBig | AcceptLen | Cold 4K (tok/s) | Cold 16K (tok/s) | Prefix T2 (ms / x) | C2 agg | C4 agg | C8 agg | C12 agg | C16 agg | C24 agg | MaxReq | GPU% | MemBW% | W | VRAM MiB |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        sp = r.get("speed", {})
        par = r.get("parity", {})
        si = r.get("server_info", {})
        hw = r.get("telemetry", {}).get("active_overall", {})
        mode = r.get("mode", "")
        if mode == "raw":
            conv_v = sp.get("raw_decode", {}).get("decode_tok_s_median", "-")
            prose_v = think_v = json_v = code_v = al_v = "-"
            amed_v = sp.get("raw_agentic_med", {}).get("decode_tok_s_median", "-")
            abig_v = sp.get("raw_agentic_big", {}).get("decode_tok_s_median", "-")
        else:
            conv_v = sp.get("dflash_conv", {}).get("decode_tok_s_median", "-")
            prose_v = sp.get("dflash_prose", {}).get("decode_tok_s_median", "-")
            think_v = sp.get("dflash_thinking", {}).get("decode_tok_s_median", "-")
            json_v = sp.get("dflash_json", {}).get("decode_tok_s_median", "-")
            code_v = sp.get("dflash_code_edit", {}).get("decode_tok_s_median", "-")
            amed_v = sp.get("dflash_agentic_med", {}).get("decode_tok_s_median", "-")
            abig_v = sp.get("dflash_agentic_big", {}).get("decode_tok_s_median", "-")
            als = [
                sp.get(f"dflash_{w}", {}).get("accept_len")
                for w in ("conv", "prose", "thinking", "json", "code_edit")
                if sp.get(f"dflash_{w}", {}).get("accept_len") is not None
            ]
            al_v = f"{statistics.mean(als):.2f}" if als else "-"

        p4k = sp.get("prefill_cold_4k", {}).get("prefill_tok_s_median", "-")
        p16k = sp.get("prefill_cold_16k", {}).get("prefill_tok_s_median", "-")
        pt2 = sp.get("prefill_prefix_turn2", {})
        pt2_s = f"{pt2['turn2_ttft_ms_median']} / {pt2['speedup_median']}x" if pt2 else "-"
        c2 = sp.get("concurrent_c2", {}).get("agg_decode_tok_s", "-")
        c4 = sp.get("concurrent_c4", {}).get("agg_decode_tok_s", "-")
        c8 = sp.get("concurrent_c8", {}).get("agg_decode_tok_s", "-")
        c12 = sp.get("concurrent_c12", {}).get("agg_decode_tok_s", "-")
        c16 = sp.get("concurrent_c16", {}).get("agg_decode_tok_s", "-")
        c24 = sp.get("concurrent_c24", {}).get("agg_decode_tok_s", "-")
        mreq = si.get("max_running_requests_capped_to", si.get("max_running_requests_effective", "-"))
        g_info = r.get("git", {})
        g_str = f"{g_info.get('commit', '?')}{'*' if g_info.get('dirty') else ''}"
        par_str = par.get("gate_status", "SKIP")
        if par.get("total_cases"):
            par_str += f" ({par.get('exact_matches', 0)}/{par['total_cases']})"
        lines.append(
            f"| {r.get('timestamp', '')} | `{r.get('tag', '')}` | `{g_str}` | {mode} | {par_str} | "
            f"{conv_v} | {prose_v} | {think_v} | {json_v} | {code_v} | {amed_v} | {abig_v} | {al_v} | "
            f"{p4k} | {p16k} | {pt2_s} | {c2} | {c4} | {c8} | {c12} | {c16} | {c24} | {mreq} | "
            f"{hw.get('gpu_util_pct_mean', '-')} | {hw.get('mem_bw_util_pct_mean', '-')} | "
            f"{hw.get('power_w_mean', '-')} | {hw.get('vram_used_mib_max', '-')} |"
        )
    HISTORY_MD.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="RTX 5090 D SGLang Qwen4 Benchmark & Parity Gate")
    parser.add_argument("--tag", default=None, help="Run tag name (e.g. baseline_dflash2)")
    parser.add_argument("--extra-args", default="", help="Extra/override server args quoted as a string")
    parser.add_argument("--spec-off", action="store_true", help="Disable speculative decoding (--speculative-* removed)")
    parser.add_argument("--skip-parity", action="store_true", help="Skip correctness & greedy parity gate")
    parser.add_argument("--save-golden", action="store_true", help="Save/overwrite golden parity outputs for this mode")
    parser.add_argument("--port", type=int, default=30001, help="Benchmark server port (default 30001)")
    parser.add_argument("--start-script", default=str(START_SCRIPT_DEFAULT), help="Path to start-qwen4-5090.sh")
    parser.add_argument("--quick", action="store_true", help="Fewer repeat trials for rapid iteration")
    parser.add_argument("--mac-parity-only", action="store_true", help="Run only Mac-parity code-edit workloads (agentic_med + agentic_big)")
    parser.add_argument("--conc-levels", default="", help="Optional comma-separated concurrency levels override (e.g. 2,4,8,12,16)")
    parser.add_argument("--golden-name", default="", help="Optional golden filename inside ~/sglang/bench/ (default: golden_{mode}.json)")
    parser.add_argument("--update-missing-golden", action="store_true", help="Only populate missing keys in golden file without overwriting existing ones")
    args = parser.parse_args()

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    tag = args.tag or f"run_{ts}"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOGS_DIR / f"{tag}_{ts}.log"

    print("[bench_gate] Loading Qwen4Tokenizer for exact prompt sizing...", flush=True)
    sizer = PromptTokenSizer(MODEL_DIR)

    with GPULock(LOCK_PATH):
        print(
            f"[bench_gate] Acquired GPU lock {LOCK_PATH}. Launching SGLang on port {args.port} (tag={tag}, spec_off={args.spec_off})...",
            flush=True,
        )
        server = SGLangServer(
            start_script=Path(args.start_script),
            port=args.port,
            spec_off=args.spec_off,
            extra_args=args.extra_args,
            log_path=log_path,
        )

        def handle_sig(signum, frame):
            print(f"\n[bench_gate] Received signal {signum}, shutting down server...", flush=True)
            server.stop()
            sys.exit(128 + signum)

        signal.signal(signal.SIGINT, handle_sig)
        signal.signal(signal.SIGTERM, handle_sig)

        sampler = TelemetrySampler(interval_s=0.25)
        try:
            startup_s = server.start(timeout_s=420)
            print(f"[bench_gate] Server healthy in {startup_s:.1f}s (log: {log_path})", flush=True)
            server_info = server.parse_startup_info()
            print(f"[bench_gate] Server startup info: {json.dumps(server_info)}", flush=True)

            sampler.start()
            suite_res = asyncio.run(run_suite(server, server_info, sampler, sizer, args))
            sampler.stop()
            telemetry = sampler.summarize()
        finally:
            sampler.stop()
            server.stop()
            rem = gpu_compute_apps()
            print(f"[bench_gate] Server terminated. Remaining GPU compute apps: {len(rem)}", flush=True)
            if rem:
                print(f"[bench_gate] WARNING: leftover GPU apps: {rem}", flush=True)

    record = {
        "timestamp": ts,
        "tag": tag,
        "git": git_info(),
        "spec_off": args.spec_off,
        "mode": suite_res["mode"],
        "extra_args": args.extra_args,
        "server_args": server.final_args,
        "env_flags": {k: v for k, v in sorted(os.environ.items()) if k.startswith("SGLANG_")},
        "startup_s": round(startup_s, 2),
        "warmup_s": suite_res.get("warmup_s"),
        "server_info": server_info,
        "parity": suite_res["parity"],
        "speed": suite_res["speed"],
        "telemetry": telemetry,
        "log_path": str(log_path),
    }

    out_path = RESULTS_DIR / f"{tag}_{ts}.json"
    out_path.write_text(json.dumps(record, ensure_ascii=False, indent=2))
    latest_path = RESULTS_DIR / f"latest_{tag}.json"
    latest_path.write_text(json.dumps(record, ensure_ascii=False, indent=2))

    with open(HISTORY_JSONL, "a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    regenerate_history_md()

    print("\n================ BENCH_GATE SUMMARY ================", flush=True)
    print(f"Tag: {tag} | Git: {record['git']} | Mode: {record['mode']} | Startup: {record['startup_s']}s", flush=True)
    if record["parity"]:
        p = record["parity"]
        print(f"Parity Gate: {p['gate_status']} (struct={p['structural_all_pass']}, exact={p['exact_matches']}/{p['total_cases']})", flush=True)
    hw = telemetry.get("active_overall", {})
    if hw:
        print(
            f"Telemetry (active mean/max): GPU {hw.get('gpu_util_pct_mean')}%/{hw.get('gpu_util_pct_max')}% | "
            f"MemBW {hw.get('mem_bw_util_pct_mean')}%/{hw.get('mem_bw_util_pct_max')}% | "
            f"Power {hw.get('power_w_mean')}W/{hw.get('power_w_max')}W | "
            f"SM {hw.get('sm_clock_mhz_mean')}/{hw.get('sm_clock_mhz_max')} MHz | "
            f"VRAM {hw.get('vram_used_mib_max')} MiB | RAM {hw.get('host_ram_gib_max')} GiB",
            flush=True,
        )
    print(f"Saved JSON: {out_path}", flush=True)
    print(f"Updated History: {HISTORY_MD}", flush=True)
    print("====================================================\n", flush=True)

    if record["parity"] and not record["parity"]["structural_all_pass"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
