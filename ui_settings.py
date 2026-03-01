"""
ui_settings.py — MindLLM Settings & Admin Pure Functions
========================================================

Encapsulates state transitions and logic for Page 5 (Settings/Admin).
These functions are pure or cleanly separated from Gradio to enable
headless testing without the complexity of UI lifecycle.
"""

import os
import json
import time

def apply_backend_mode(app_state: dict, new_mode: str) -> dict:
    """Updates the backend mode in the app state context."""
    state = dict(app_state)
    state["settings"]["backend_mode"] = new_mode
    _log_setting(state, f"Backend mode changed to: {new_mode}")
    return state


def apply_api_settings(app_state: dict, url: str, timeout: float) -> dict:
    state = dict(app_state)
    state["settings"]["api_base_url"] = url.strip()
    state["settings"]["api_timeout_s"] = float(timeout)
    _log_setting(state, f"API Settings updated: {url} (timeout={timeout}s)")
    return state


def apply_checkpoint(app_state: dict, dropdown_val: str, override_path: str, tag: str) -> dict:
    state = dict(app_state)
    path = override_path.strip() if override_path.strip() else (dropdown_val or "")
    state["settings"]["checkpoint_path"] = path
    state["settings"]["checkpoint_tag"] = tag
    
    # We also keep app_state["config"] updated for export completeness if needed
    if "config" not in state:
        state["config"] = {}
    
    state["config"]["checkpoint_path"] = path
    state["config"]["checkpoint_tag"] = tag
    state["config"]["is_finetuned"] = ("ft" in path.lower() or "ft" in tag.lower())
    
    _log_setting(state, f"Global Checkpoint set to: {path} (tag: {tag})")
    return state


def apply_safety_settings(app_state: dict, safe_mode: bool, decode_interval: float, max_decodes: int) -> dict:
    state = dict(app_state)
    state["settings"]["safe_mode"] = bool(safe_mode)
    state["settings"]["decode_interval_s"] = float(decode_interval)
    state["settings"]["max_decodes_per_min"] = int(max_decodes)
    
    # Sync with config
    if "config" not in state:
        state["config"] = {}
    state["config"]["safe_mode"] = bool(safe_mode)
    
    _log_setting(state, f"Safety updated: SafeMode={safe_mode}, Interval={decode_interval}s, MaxDecodes={max_decodes}/min")
    return state


def apply_logging(app_state: dict, log_level: str, verbose: bool) -> dict:
    state = dict(app_state)
    state["settings"]["log_level"] = log_level
    state["settings"]["verbose_ui_log"] = bool(verbose)
    _log_setting(state, f"Logging updated: Level={log_level}, Verbose={verbose}")
    return state


def test_api_connection(url: str, timeout: float) -> str:
    """Synchronous test of the API endpoint."""
    if not url.strip():
        return "FAIL: URL is empty."
    try:
        import requests
        # Attempt to reach the base URL or a /health endpoint
        target = f"{url.rstrip('/')}/health"
        r = requests.get(target, timeout=timeout)
        if r.status_code == 200:
            return f"OK: Connection successful to {target}."
        return f"WARNING: Connected but received status code {r.status_code}."
    except Exception as exc:
        return f"FAIL: {type(exc).__name__} - {str(exc)}"


def get_health_diagnostics(app_state: dict) -> dict:
    import psutil
    import shutil
    
    stats = {}
    
    # RAM and CPU
    stats["cpu_percent"] = f"{psutil.cpu_percent(interval=None)}%"
    mem = psutil.virtual_memory()
    stats["ram_gb"] = f"{mem.used / (1024**3):.1f} / {mem.total / (1024**3):.1f} GB"
    
    # Disk space
    try:
        total, used, free = shutil.disk_usage(os.path.dirname(__file__) or ".")
        stats["disk_free_gb"] = f"{free / (1024**3):.1f} GB"
    except:
        stats["disk_free_gb"] = "N/A"
        
    # GPU
    stats["gpu"] = "N/A"
    try:
        import subprocess
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
            timeout=1
        ).decode().strip().split("\n")[0]
        util, used_mb, total_mb = [float(x) for x in out.split(",")]
        stats["gpu"] = f"{util}% util | {used_mb / 1024:.1f} / {total_mb / 1024:.1f} GB"
    except:
        pass
        
    # Exports dir
    export_dir = os.path.join(os.path.dirname(__file__), "outputs", "ui_exports")
    os.makedirs(export_dir, exist_ok=True)
    stats["exports_writable"] = "Yes" if os.access(export_dir, os.W_OK) else "No"
    
    # API
    if app_state["settings"]["backend_mode"] == "API":
        api_res = test_api_connection(app_state["settings"]["api_base_url"], app_state["settings"]["api_timeout_s"])
        stats["api_status"] = api_res
    else:
        stats["api_status"] = "N/A (Not in API mode)"
        
    return stats


def export_env_snapshot(app_state: dict) -> str:
    export_dir = os.path.join(os.path.dirname(__file__), "outputs", "ui_exports")
    os.makedirs(export_dir, exist_ok=True)
    
    import platform
    try:
        import gradio as gr
        gr_version = gr.__version__
    except ImportError:
        gr_version = "N/A (headless)"
    
    snapshot = {
        "timestamp": time.time(),
        "timestamp_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "settings": app_state.get("settings", {}),
        "env": {
            "python_version": platform.python_version(),
            "gradio_version": gr_version,
            "use_real_model": os.environ.get("USE_REAL_MODEL", "0"),
        }
    }
    
    filename = f"env_snapshot_{int(time.time())}.json"
    path = os.path.join(export_dir, filename)
    with open(path, "w") as f:
        json.dump(snapshot, f, indent=2, default=str)
        
    return path


def _log_setting(app_state: dict, msg: str) -> None:
    if "log_lines" not in app_state:
        app_state["log_lines"] = []
    ts = time.strftime("%H:%M:%S")
    app_state["log_lines"].append(f"[{ts}] {msg}")
    if len(app_state["log_lines"]) > 200:
        app_state["log_lines"] = app_state["log_lines"][-200:]
