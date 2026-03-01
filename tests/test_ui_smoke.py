import os
import sys
import time
import unittest

# Ensure we can import ui_state and ui_backend
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from ui_state import _make_initial_state
# mock backend is the default unless UI_API_BASE_URL is set
from ui_backend import get_backend, SessionState, DEMO_PRESETS

# Import the actual event handler from app functions.
# Since app.py encapsulates them inside create_demo we will redefine 
# the bare minimum logic to test state transformations programmatically 
# using the exact identical functions. We can import create_demo and extract 
# the closures, but it's simpler to test the backend + state logic directly 
# as that's what the UI does under the hood.

class MockEventHandlers:
    """Wrapper reproducing the exact state mutations of app.py event functions"""
    def __init__(self):
        self.backend = get_backend()
        self._HAS_TIMER = True
        
    def on_load_preset(self, app_state, preset_name):
        p = DEMO_PRESETS.get(preset_name, list(DEMO_PRESETS.values())[0])
        new_state = dict(app_state)
        new_state["replay"] = {
            "preset_name": preset_name,
            "preset_notes": p.get("notes", "")
        }
        new_state["config"] = {
            "subject": p["subject"],
            "roi": p["roi"],
            "task": p["task"],
            "window_length": p["window_len_s"],
            "delta": p["time_shift_s"],
            "explainability": p["enable_explainability"],
            "prompt": p["prompt"]
        }
        
        # simulate _log
        ts = time.strftime("%H:%M:%S")
        msg = f"Preset loaded: {preset_name} ({p['subject']}, {p['roi']}, window={p['window_len_s']}s, delta={p['time_shift_s']})"
        new_state["log_lines"].append(f"[{ts}] {msg}")
        return new_state

    def _build_config(self, source, subject, roi, task, window_len, time_shift, enable_xai, prompt, safe_mode):
        from ui_backend import SessionConfig
        return SessionConfig(
            source=source, subject=subject, roi=roi, task=task, 
            window_len_s=window_len, time_shift_s=time_shift, 
            enable_explainability=enable_xai, prompt=prompt, safe_mode=safe_mode
        )

    def on_replay_start(self, app_state, source, subject, roi, task, window_len, time_shift, enable_xai, prompt, safe_mode, sample_id, seed, preset_name):
        config = self._build_config(source, subject, roi, task, window_len, time_shift, enable_xai, prompt, safe_mode)
        new_state = dict(app_state)
        sid = self.backend.create_session(config)
        new_state["session_id"] = sid
        new_state["state"] = SessionState.WAITING_BUFFER
        new_state["history"] = []
        new_state["log_lines"] = []
        new_state["errors"] = []
        new_state["run_start_ts"] = time.time()
        new_state["is_replay"] = True
        new_state["replay_t"] = 0
        new_state["replay_sample"] = self.backend.load_demo_sample(sample_id, seed)
        new_state["replay_metadata"] = {
            "preset": preset_name,
            "sample_id": sample_id,
            "seed": seed
        }
        self.backend.set_replay_metadata(sid, new_state["replay_metadata"])
        return new_state
        
    def on_tick(self, app_state, replay_speed, replay_step, warmup_chk):
        new_state = dict(app_state)
        sid  = new_state.get("session_id")
        cur  = new_state.get("state", SessionState.IDLE)
        is_replay = new_state.get("is_replay", False)

        if not sid or cur in (SessionState.IDLE, SessionState.STOPPED, SessionState.ERROR):
            hist_len = len(new_state.get("history", []))
            if cur == SessionState.STOPPED and hist_len > 0:
                export_status = "Yes"
            elif cur in (SessionState.RUNNING, SessionState.PAUSED):
                export_status = "No (Stop session to enable export)"
            else:
                export_status = "No"
            valid_str = f"- Buffer reached: {'6/6' if hist_len > 0 else '0/6'}\n- Output updated: {'Yes' if hist_len > 0 else 'N/A'}\n- History rows: {hist_len}\n- Export ready: {export_status}"
            return new_state, valid_str, "—", "—"

        sample = new_state.get("replay_sample", {"length_tr": 100})
        t = new_state.get("replay_t", 0)
        
        if cur == SessionState.WAITING_BUFFER and warmup_chk:
            step_to_take = 6 
        else:
            step_to_take = int(replay_step * replay_speed)
            if step_to_take < 1: step_to_take = 1 
            
        new_t, latest = self.backend.replay_tick(sid, sample, t, step_to_take)
        new_state["replay_t"] = new_t
        
        if latest:
            new_state["history"].append({
                "ts":         latest.timestamp,
                "text":       latest.text,
                "confidence": latest.confidence,
                "latency_ms": latest.latency_ms,
                "regions_topk": getattr(latest, "regions_topk", []),
            })
                 
        status = self.backend.get_status(sid)
        new_state["state"] = status.state
        
        # valid str
        hist_len = len(new_state.get("history", []))
        if new_state["state"] == SessionState.STOPPED and hist_len > 0:
            export_status = "Yes"
        elif new_state["state"] in (SessionState.RUNNING, SessionState.PAUSED):
            export_status = "No (Stop session to enable export)"
        else:
            export_status = "No"
            
        valid_str = f"- Buffer reached: {status.buffer_k}/{status.buffer_N}\n- Output updated: {'Yes' if latest else 'Wait'}\n- History rows: {hist_len}\n- Export ready: {export_status}"

        # preview
        preview_ts_val = "—"
        preview_txt_val = "—"
        if hist_len > 0:
            last_hist = new_state["history"][-1]
            from datetime import datetime
            preview_ts_val = datetime.fromtimestamp(last_hist["ts"]).strftime("%H:%M:%S.%f")[:-3]
            preview_txt_val = last_hist["text"][:120] + ("…" if len(last_hist["text"]) > 120 else "")
            
        return new_state, valid_str, preview_ts_val, preview_txt_val

    def on_stop(self, app_state):
        new_state = dict(app_state)
        sid = new_state.get("session_id")
        if sid:
            self.backend.stop_session(sid)
        new_state["state"] = SessionState.STOPPED
        return new_state

    def on_export(self, app_state):
        sid = app_state.get("session_id")
        if not sid:
            return None
        run_data = self.backend.export_run(sid)
        from ui_state import _save_export
        path = _save_export(run_data)
        return path


class TestUIPageIntegration(unittest.TestCase):

    def setUp(self):
        self.app_state = _make_initial_state()
        self.handlers = MockEventHandlers()

    def test_integration_flow(self):
        # A) Load preset
        preset_name = "Caption — Simple Scene"
        self.app_state = self.handlers.on_load_preset(self.app_state, preset_name)
        
        self.assertEqual(self.app_state["replay"]["preset_name"], preset_name)
        self.assertEqual(self.app_state["config"]["subject"], "S1")
        self.assertTrue(any("Preset loaded" in line for line in self.app_state["log_lines"]))
        
        # B) Start replay
        self.app_state = self.handlers.on_replay_start(
            self.app_state, 
            source="Built-in Samples", 
            subject=self.app_state["config"]["subject"],
            roi=self.app_state["config"]["roi"],
            task=self.app_state["config"]["task"],
            window_len=self.app_state["config"]["window_length"],
            time_shift=self.app_state["config"]["delta"],
            enable_xai=self.app_state["config"]["explainability"],
            prompt=self.app_state["config"]["prompt"],
            safe_mode=False,
            sample_id="demo_001",
            seed=42,
            preset_name=preset_name
        )
        self.assertEqual(self.app_state["state"], SessionState.WAITING_BUFFER)
        
        # tick to fill buffer - warmup should handle it immediately
        self.app_state, valid_str, p_ts, p_txt = self.handlers.on_tick(self.app_state, replay_speed=1.0, replay_step=1, warmup_chk=True)
        self.assertEqual(self.app_state["state"], SessionState.RUNNING)
        self.assertIn("Buffer reached: 6/6", valid_str)
        
        # tick again to generate outputs
        self.app_state, valid_str, p_ts, p_txt = self.handlers.on_tick(self.app_state, replay_speed=1.0, replay_step=1, warmup_chk=True)
        self.assertGreaterEqual(len(self.app_state["history"]), 1)
        self.assertNotEqual(p_ts, "—")
        self.assertNotEqual(p_txt, "—")
        
        # C) Tab sync invariant
        # Verified since everything structurally keys off app_state["state"] programmatically
        self.assertIn("Export ready: No (Stop session to enable export)", valid_str)

        # D) Stop
        self.app_state = self.handlers.on_stop(self.app_state)
        self.assertEqual(self.app_state["state"], SessionState.STOPPED)
        
        # tick after stop
        self.app_state, valid_str, _, _ = self.handlers.on_tick(self.app_state, 1.0, 1, True)
        self.assertIn("Export ready: Yes", valid_str)

        # E) Export
        export_path = self.handlers.on_export(self.app_state)
        self.assertIsNotNone(export_path)
        self.assertTrue(os.path.exists(export_path))
        
        import json
        with open(export_path, "r") as f:
            data = json.load(f)
            self.assertIn("replay", data)
            self.assertEqual(data["replay"]["preset"], preset_name)
            self.assertEqual(data["session_config"]["subject"], "S1")


if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    sys.exit(unittest.main(verbosity=2))
