import os
import json
from ui_backend import SessionState
from typing import Dict, Any

_EXPORT_DIR = os.path.join(os.path.dirname(__file__), "outputs", "ui_exports")

def _make_initial_state() -> Dict[str, Any]:
    """Fresh UI app state dict stored in gr.State."""
    return {
        "session_id": None,
        "state": SessionState.IDLE,
        "history": [],          # list of {ts, text, confidence, latency_ms, regions_topk}
        "log_lines": [],
        "errors": [],
        "run_start_ts": None,
        "pinned_text": None,
        "last_decode_ts": 0.0,
        "is_replay": False,
        "replay_t": 0,
        "replay_sample": None,
        "replay_step": 1,
        "replay": {
            "preset_name": None,
            "preset_notes": None
        },
        "config": {
            "subject": None,
            "roi": None,
            "task": None,
            "window_length": None,
            "delta": None,
            "explainability": None,
            "prompt": None
        },
        "settings": {
            "backend_mode": "Mock",  # "Mock" | "API" | "Local"
            "api_base_url": "http://127.0.0.1:8000",
            "api_timeout_s": 5.0,
            "use_real_model": False,
            "checkpoint_path": "",
            "checkpoint_tag": "base",
            "safe_mode": True,
            "decode_interval_s": 0.5,
            "max_decodes_per_min": 120,
            "log_level": "INFO",
            "verbose_ui_log": False,
        }
    }

def _save_export(run_data: Dict) -> str:
    os.makedirs(_EXPORT_DIR, exist_ok=True)
    import uuid
    run_id = run_data.get("run_id", str(uuid.uuid4())[:8])
    path = os.path.join(_EXPORT_DIR, f"{run_id}.json")
    with open(path, "w") as f:
        json.dump(run_data, f, indent=2, default=str)
    return path
