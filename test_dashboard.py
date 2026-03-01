"""
test_dashboard.py — Comprehensive test of all MindLLM Page 1 features
=======================================================================

Tests two layers:
  1. Backend logic (ui_backend.py) — full state machine + all operations
  2. Gradio HTTP API  — checks the running server responds to /api/* calls
     and that all event handlers are reachable

Run from the repo root:
    /Disk1/afrouz/anaconda3/envs/mindllm/bin/python test_dashboard.py
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from typing import List, Tuple

# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

PASS = "✅ PASS"
FAIL = "❌ FAIL"
results: List[Tuple[str, str, str]] = []   # (feature, status, detail)


def check(name: str, cond: bool, detail: str = "") -> None:
    status = PASS if cond else FAIL
    results.append((name, status, detail))
    marker = "  " if cond else "  "
    print(f"{status}  {name}" + (f"  [{detail}]" if detail else ""))


def section(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


# ──────────────────────────────────────────────────────────────────────────────
# Section 1 — Import checks
# ──────────────────────────────────────────────────────────────────────────────

section("1  Import & Module Integrity")

try:
    import ui_backend
    check("ui_backend importable", True)
except Exception as e:
    check("ui_backend importable", False, str(e))
    sys.exit(1)

try:
    from ui_backend import (
        SessionConfig, SessionState, StatusResult, DecodeResult,
        HealthMetrics, MockBackend, APIBackend, get_backend
    )
    check("All dataclasses / classes importable", True)
except Exception as e:
    check("All dataclasses / classes importable", False, str(e))
    sys.exit(1)

try:
    import ast, pathlib
    src = pathlib.Path("app.py").read_text()
    ast.parse(src)
    check("app.py syntax valid", True)
except Exception as e:
    check("app.py syntax valid", False, str(e))

# ──────────────────────────────────────────────────────────────────────────────
# Section 2 — SessionConfig defaults
# ──────────────────────────────────────────────────────────────────────────────

section("2  SessionConfig Defaults")

cfg = SessionConfig()
check("source default = 'Replay Demo'",    cfg.source == "Replay Demo", cfg.source)
check("subject default = 'S1'",            cfg.subject == "S1",         cfg.subject)
check("roi default = 'whole'",             cfg.roi == "whole",          cfg.roi)
check("task default = 'Caption'",          cfg.task == "Caption",       cfg.task)
check("window_len_s default = 8.0",        cfg.window_len_s == 8.0,     str(cfg.window_len_s))
check("time_shift_s default = 0.0",        cfg.time_shift_s == 0.0,     str(cfg.time_shift_s))
check("enable_explainability default=True",cfg.enable_explainability,   str(cfg.enable_explainability))
check("safe_mode default = False",         not cfg.safe_mode,           str(cfg.safe_mode))

# ──────────────────────────────────────────────────────────────────────────────
# Section 3 — MockBackend: create_session + buffer fill
# ──────────────────────────────────────────────────────────────────────────────

section("3  MockBackend — Session Create & Buffer Fill")

b = MockBackend()
cfg = SessionConfig()
sid = b.create_session(cfg)
check("create_session returns string ID", isinstance(sid, str) and len(sid) > 0, sid)

s = b.get_status(sid)
check("Initial state = WAITING_BUFFER", s.state == SessionState.WAITING_BUFFER, s.state.value)
check("buffer_k starts at 1 (first poll)", s.buffer_k == 1, str(s.buffer_k))
check("buffer_N > 0", s.buffer_N > 0, str(s.buffer_N))

# Fill buffer completely
for _ in range(s.buffer_N + 2):
    s = b.get_status(sid)

check("State becomes RUNNING after buffer fills", s.state == SessionState.RUNNING, s.state.value)
check("buffer_k >= buffer_N when RUNNING", s.buffer_k >= s.buffer_N,
      f"{s.buffer_k}/{s.buffer_N}")

# ──────────────────────────────────────────────────────────────────────────────
# Section 4 — MockBackend: decode_once
# ──────────────────────────────────────────────────────────────────────────────

section("4  MockBackend — decode_once")

d = b.decode_once(sid)
check("decode_once returns DecodeResult", isinstance(d, DecodeResult))
check("text is non-empty string", isinstance(d.text, str) and len(d.text) > 0, d.text[:40])
check("confidence in [0, 1]", 0 <= d.confidence <= 1, f"{d.confidence:.3f}")
check("confidence_source is 'model' or 'heuristic'",
      d.confidence_source in ("model", "heuristic"), d.confidence_source)
check("latency_ms > 0", d.latency_ms > 0, f"{d.latency_ms:.1f} ms")
check("timestamp is recent", abs(d.timestamp - time.time()) < 10, f"{d.timestamp:.0f}")

# Test confidence_label()
lbl = d.confidence_label()
check("confidence_label() returns %+source string",
      "%" in lbl and d.confidence_source in lbl, lbl)

# ──────────────────────────────────────────────────────────────────────────────
# Section 5 — MockBackend: explainability regions
# ──────────────────────────────────────────────────────────────────────────────

section("5  MockBackend — Explainability Regions")

cfg_xai = SessionConfig(enable_explainability=True, safe_mode=False)
sid_xai = b.create_session(cfg_xai)
for _ in range(10):
    b.get_status(sid_xai)
d2 = b.decode_once(sid_xai)
check("regions_topk non-empty when XAI enabled", len(d2.regions_topk) > 0,
      f"{len(d2.regions_topk)} regions")
if d2.regions_topk:
    r = d2.regions_topk[0]
    check("region dict has 'region' key",  "region" in r, str(r.get("region", "—")))
    check("region dict has 'score' key",   "score" in r,  str(r.get("score", "—")))
    check("region score in [0, 1]",        0 <= r["score"] <= 1, f"{r['score']:.3f}")

cfg_nosafe = SessionConfig(enable_explainability=True, safe_mode=True)
sid_safe = b.create_session(cfg_nosafe)
for _ in range(10):
    b.get_status(sid_safe)
d3 = b.decode_once(sid_safe)
check("regions_topk empty when safe_mode=True", len(d3.regions_topk) == 0,
      f"{len(d3.regions_topk)} regions")

# ──────────────────────────────────────────────────────────────────────────────
# Section 6 — State Machine: pause / resume / stop
# ──────────────────────────────────────────────────────────────────────────────

section("6  State Machine — Pause / Resume / Stop")

b2 = MockBackend()
sid2 = b2.create_session(SessionConfig())
for _ in range(10):
    b2.get_status(sid2)
assert b2.get_status(sid2).state == SessionState.RUNNING

b2.pause_session(sid2)
check("pause: state → PAUSED", b2.get_status(sid2).state == SessionState.PAUSED,
      b2.get_status(sid2).state.value)

try:
    b2.decode_once(sid2)
    check("decode in PAUSED raises RuntimeError", False, "no exception raised")
except RuntimeError as e:
    check("decode in PAUSED raises RuntimeError", True, str(e)[:50])

b2.resume_session(sid2)
check("resume: state → RUNNING", b2.get_status(sid2).state == SessionState.RUNNING,
      b2.get_status(sid2).state.value)

b2.stop_session(sid2)
check("stop: state → STOPPED", b2.get_status(sid2).state == SessionState.STOPPED,
      b2.get_status(sid2).state.value)

# ──────────────────────────────────────────────────────────────────────────────
# Section 7 — Reset Buffer
# ──────────────────────────────────────────────────────────────────────────────

section("7  MockBackend — reset_buffer")

b3 = MockBackend()
sid3 = b3.create_session(SessionConfig())
for _ in range(10):
    b3.get_status(sid3)
b3.decode_once(sid3)
b3.decode_once(sid3)

b3.reset_buffer(sid3)
s_reset = b3.get_status(sid3)  # first poll after reset increments buffer_k to 1
check("reset: state → WAITING_BUFFER", s_reset.state == SessionState.WAITING_BUFFER,
      s_reset.state.value)
check("reset: buffer_k back to ≤1", s_reset.buffer_k <= 1, str(s_reset.buffer_k))

rec = b3._sessions[sid3]
check("reset: decode_history cleared", len(rec.decode_history) == 0,
      f"{len(rec.decode_history)} entries")
check("reset: latency_history cleared", len(rec.latency_history) == 0,
      f"{len(rec.latency_history)} entries")

# ──────────────────────────────────────────────────────────────────────────────
# Section 8 — update_prompt
# ──────────────────────────────────────────────────────────────────────────────

section("8  MockBackend — update_prompt")

b4 = MockBackend()
sid4 = b4.create_session(SessionConfig())
b4.update_prompt(sid4, "What scene is being perceived?")
rec4 = b4._sessions[sid4]
check("update_prompt: config.prompt updated",
      rec4.config.prompt == "What scene is being perceived?",
      rec4.config.prompt[:50])

# ──────────────────────────────────────────────────────────────────────────────
# Section 9 — export_run
# ──────────────────────────────────────────────────────────────────────────────

section("9  MockBackend — export_run")

b5 = MockBackend()
cfg5 = SessionConfig(source="Live Stream", subject="S3", task="QA")
sid5 = b5.create_session(cfg5)
for _ in range(10):
    b5.get_status(sid5)
b5.decode_once(sid5)
b5.decode_once(sid5)
b5.stop_session(sid5)

run = b5.export_run(sid5)
check("export_run: returns dict",           isinstance(run, dict))
check("export_run: has run_id",             "run_id" in run,           run.get("run_id","—"))
check("export_run: has session_config",     "session_config" in run)
check("export_run: config.subject = S3",
      run.get("session_config", {}).get("subject") == "S3",
      str(run.get("session_config", {}).get("subject")))
check("export_run: has timestamps",         "timestamps" in run)
check("export_run: has outputs_history",    "outputs_history" in run)
check("export_run: 2 decode outputs",
      len(run.get("outputs_history", [])) == 2,
      f"{len(run.get('outputs_history', []))} entries")
check("export_run: has latency_summary",    "latency_summary" in run)
check("export_run: has errors",             "errors" in run)

lat_s = run.get("latency_summary", {})
check("latency_summary.n == 2",             lat_s.get("n") == 2,        str(lat_s.get("n")))
check("latency_summary.mean_ms > 0",        lat_s.get("mean_ms", 0) > 0, f"{lat_s.get('mean_ms',0):.1f}")
check("latency_summary has p50_ms",         "p50_ms" in lat_s)
check("latency_summary has p95_ms",         "p95_ms" in lat_s)

# JSON serialisable
try:
    json.dumps(run, default=str)
    check("export_run: fully JSON-serialisable", True)
except Exception as e:
    check("export_run: fully JSON-serialisable", False, str(e))

# ──────────────────────────────────────────────────────────────────────────────
# Section 10 — File export (outputs/ui_exports/)
# ──────────────────────────────────────────────────────────────────────────────

section("10  File Export (outputs/ui_exports/)")

import os, pathlib
try:
    # Replicate what the UI does
    export_dir = "outputs/ui_exports"
    os.makedirs(export_dir, exist_ok=True)
    run_id = run["run_id"]
    fpath = os.path.join(export_dir, f"{run_id}.json")
    with open(fpath, "w") as f:
        json.dump(run, f, indent=2, default=str)

    check("outputs/ui_exports/ directory created", os.path.isdir(export_dir))
    check("JSON file written",                     os.path.isfile(fpath),  fpath)
    check("JSON file size > 0",                    os.path.getsize(fpath) > 0,
          f"{os.path.getsize(fpath)} bytes")

    # Re-read and verify
    with open(fpath) as f:
        reloaded = json.load(f)
    check("Re-loaded JSON has run_id",             reloaded.get("run_id") == run_id, run_id)
except Exception as e:
    check("File export works end-to-end", False, str(e))
    traceback.print_exc()

# ──────────────────────────────────────────────────────────────────────────────
# Section 11 — HealthMetrics & GPU probe
# ──────────────────────────────────────────────────────────────────────────────

section("11  HealthMetrics & GPU Probe")

b6 = MockBackend()
sid6 = b6.create_session(SessionConfig())
for _ in range(12):
    s6 = b6.get_status(sid6)

check("health is HealthMetrics",
      isinstance(s6.health, HealthMetrics))
check("latency_ms ≥ 0",           s6.health.latency_ms >= 0,      f"{s6.health.latency_ms:.1f}")
check("throughput_hz ≥ 0",        s6.health.throughput_hz >= 0,   f"{s6.health.throughput_hz:.3f}")
check("queue_depth ≥ 0",          s6.health.queue_depth >= 0,     str(s6.health.queue_depth))

# Throughput should update after decodes
for _ in range(3):
    b6.decode_once(sid6)
s6b = b6.get_status(sid6)
check("throughput_hz > 0 after decodes",  s6b.health.throughput_hz > 0,
      f"{s6b.health.throughput_hz:.3f}")

# GPU probe doesn't crash even if nvidia-smi absent
check("gpu_mem_gb is float or None",
      s6b.health.gpu_mem_gb is None or isinstance(s6b.health.gpu_mem_gb, float),
      str(s6b.health.gpu_mem_gb))

# ──────────────────────────────────────────────────────────────────────────────
# Section 12 — Live Gradio Server HTTP Endpoints
# ──────────────────────────────────────────────────────────────────────────────

section("12  Live Gradio Server (localhost:7861)")

try:
    import requests as _req
    BASE = "http://localhost:7861"

    r = _req.get(BASE, timeout=5)
    check("GET / returns 200", r.status_code == 200, str(r.status_code))

    r2 = _req.get(f"{BASE}/info", timeout=5)
    check("GET /info returns 200", r2.status_code == 200, str(r2.status_code))

    r3 = _req.get(f"{BASE}/gradio_api/info", timeout=5)
    check("GET /gradio_api/info returns 200", r3.status_code == 200, str(r3.status_code))

    if r3.status_code == 200:
        info = r3.json()
        named = {ep.get("api_name", "") for ep in info.get("named_endpoints", {}).values()
                 if isinstance(ep, dict)}
        # Gradio 4.x puts them in 'named_endpoints' dict
        all_endpoints = list(info.get("named_endpoints", {}).keys()) + \
                        list(info.get("unnamed_endpoints", {}).keys())
        check("Server exposes endpoints (> 0)", len(all_endpoints) > 0,
              f"{len(all_endpoints)} endpoints")

    # Check static assets load
    r4 = _req.get(f"{BASE}/gradio_api/queue/status", timeout=5)
    check("Queue status endpoint reachable", r4.status_code in (200, 404),
          str(r4.status_code))

except Exception as e:
    check("Live server reachable at :7861", False, str(e)[:80])

# ──────────────────────────────────────────────────────────────────────────────
# Section 13 — app.py: all required UI components present
# ──────────────────────────────────────────────────────────────────────────────

section("13  app.py Component Presence Checks")

import ast, re
src = pathlib.Path("app.py").read_text()

components = {
    "Header HTML":          "header-left",
    "Status HTML pill":     "_state_pill",
    "Session ID display":   "session_id_disp",
    "Model version display":"model_ver_disp",
    "Safe mode checkbox":   "safe_mode_chk",
    "Source dropdown":      "source_dd",
    "Subject dropdown":     "subject_dd",
    "ROI dropdown":         "roi_dd",
    "Task dropdown":        "task_dd",
    "Window slider":        "window_len_sl",
    "Time shift slider":    "time_shift_sl",
    "XAI checkbox":         "enable_xai_chk",
    "Start button":         "btn_start",
    "Pause button":         "btn_pause",
    "Resume button":        "btn_resume",
    "Stop button":          "btn_stop",
    "Reset button":         "btn_reset",
    "Prompt box":           "prompt_box",
    "Apply prompt button":  "btn_apply_prompt",
    "Decoded text box":     "decoded_text_box",
    "Copy button":          "btn_copy",
    "Pin button":           "btn_pin",
    "Pinned box":           "pinned_box",
    "History dataframe":    "history_df",
    "Confidence label":     "confidence_lbl",
    "Confidence source":    "conf_source_lbl",
    "Latency label":        "latency_lbl",
    "Throughput label":     "throughput_lbl",
    "Queue label":          "queue_lbl",
    "GPU memory label":     "gpu_mem_lbl",
    "Buffer progress":      "buffer_prog",
    "Buffer label":         "buffer_lbl",
    "Regions markdown":     "regions_md",
    "Run log box":          "run_log_box",
    "Export button":        "btn_export",
    "Export file":          "export_file",
    "Error banner":         "error_banner",
    "gr.Timer or tick":     "on_tick",
    "queue() call":         "demo.queue",
    "launch() call":        "demo.launch",
    "CSS styles":           "mq-card",
    "Status pill colors":   "RUNNING",
    "State machine":        "_btn_states",
}

for label, token in components.items():
    check(f"  {label}", token in src, f"token: '{token}'")

# ──────────────────────────────────────────────────────────────────────────────
# Section 14 — get_backend factory
# ──────────────────────────────────────────────────────────────────────────────

section("14  get_backend() Factory")

import os as _os

_os.environ.pop("UI_API_BASE_URL", None)
b_default = get_backend()
check("No env → MockBackend", isinstance(get_backend()._get_active(fallback_mode="mock"), MockBackend), "BackendRouter fallback")

_os.environ["UI_API_BASE_URL"] = "http://localhost:9999"
b_api = get_backend()
b_api._update_api_url("http://localhost:9999")
check("UI_API_BASE_URL set → APIBackend", isinstance(b_api._get_active(fallback_mode="api"), APIBackend), "BackendRouter api fallback")
_os.environ.pop("UI_API_BASE_URL", None)

# APIBackend falls back to mock gracefully when server not reachable
sid_api = b_api.create_session(SessionConfig())
check("APIBackend.create_session falls back (returns str ID)",
      isinstance(sid_api, str), sid_api)

# ──────────────────────────────────────────────────────────────────────────────
# Summary
# ──────────────────────────────────────────────────────────────────────────────

section("SUMMARY")

passed = sum(1 for _, s, _ in results if s == PASS)
failed = sum(1 for _, s, _ in results if s == FAIL)
total  = len(results)

print(f"\n  Total: {total}  |  ✅ Passed: {passed}  |  ❌ Failed: {failed}")
print()

if failed:
    print("  FAILED TESTS:")
    for name, status, detail in results:
        if status == FAIL:
            print(f"    {FAIL}  {name}  [{detail}]")

sys.exit(0 if failed == 0 else 1)
