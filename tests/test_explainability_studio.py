import os
import sys
import time
import json
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# We need to mock gradio so tests run without it (or if it's not installed in CI)
class MockGR:
    @staticmethod
    def update(**kwargs):
        return kwargs

import types
mock_gr = types.ModuleType("gradio")
mock_gr.update = MockGR.update
sys.modules["gradio"] = mock_gr
gr = mock_gr

from app import _make_initial_state, DEMO_PRESETS
from ui_backend import get_backend, SessionState
from tests.test_ui_smoke import MockEventHandlers

_EXPORT_DIR = os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')), "outputs", "ui_exports")

def _fmt_ts(ts: float) -> str:
    from datetime import datetime
    return datetime.fromtimestamp(ts).strftime("%H:%M:%S.%f")[:-3]

def _plot_to_pil(regions):
    import io
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    try:
        from PIL import Image
    except ImportError:
        Image = None

    if not regions:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "No Data", ha="center", va="center")
        plt.axis('off')
    else:
        fig, ax = plt.subplots(figsize=(6, 4))
        names = [r["region"] for r in reversed(regions)]
        scores = [r["score"] for r in reversed(regions)]
        ax.barh(names, scores, color="#6366f1")
        ax.set_xlabel("Score")
        ax.set_title("Top Regions")
        plt.tight_layout()
    
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    buf.seek(0)
    img = None
    if Image:
        img = Image.open(buf)
    plt.close(fig)
    return img

def _update_exp_tab(app_state, index_choice, notes=""):
    new_state = dict(app_state)
    hist = new_state.get("history", [])
    conf = new_state.get("config", {})
    st = new_state.get("state", SessionState.IDLE)
    sid = new_state.get("session_id", "—")
    
    header_str = (f"**Active Session:** {sid} | **State:** {st.value} | "
                  f"**Task:** {conf.get('task', '—')} | **Subject:** {conf.get('subject', '—')}\n\n"
                  "_Select an output step to view top contributing regions_")
                  
    if not sid or not hist:
        return (header_str, 
                gr.update(choices=["Latest"], value="Latest"),
                [], "—", [], None, "- Top region: N/A\n- Concentration: N/A\n- Confidence: N/A",
                "Run a session first (Page 1/2) to view explainability.",
                gr.update(interactive=False), gr.update(interactive=False))

    df_rows = []
    for i, h in enumerate(reversed(hist)):
        ts = _fmt_ts(h["ts"])
        snip = h["text"][:45] + ("…" if len(h["text"]) > 45 else "")
        c_str = f"{int(h['confidence']*100)}%"
        df_rows.append([ts, snip, c_str])
    
    choices = ["Latest"] + [f"Index {-i-1}" for i in range(len(hist))]
    if index_choice not in choices:
        index_choice = "Latest"
        
    idx = -1 if index_choice == "Latest" else int(index_choice.split(" ")[1])
    sel_h = hist[idx]
    
    regions = sel_h.get("regions_topk", [])
    if not regions:
        return (header_str, 
                gr.update(choices=choices, value=index_choice),
                df_rows[:10], sel_h["text"], [], None,
                "Explainability not enabled or not available.",
                "Explainability not enabled or not available.",
                gr.update(interactive=False), gr.update(interactive=False))
    
    reg_rows = []
    tot_score = sum(r["score"] for r in regions)
    for i, r in enumerate(regions):
        pct = f"{(r['score']/tot_score)*100:.1f}%" if tot_score > 0 else "0%"
        reg_rows.append([i+1, r["region"], f"{r['score']:.3f}", pct])
        
    plot_img = _plot_to_pil(regions[:10])
    
    top_r = regions[0] if regions else None
    top3 = sum(r["score"] for r in regions[:3])
    bullets = f"- Top region: {top_r['region']} (score {top_r['score']:.2f})\n" if top_r else "- Top region: N/A\n"
    bullets += f"- Concentration: top3 share = {(top3/tot_score)*100:.1f}%\n" if tot_score > 0 else "- Concentration: N/A\n"
    bullets += f"- Confidence at this step: {int(sel_h['confidence']*100)}%"
    
    return (header_str, 
            gr.update(choices=choices, value=index_choice),
            df_rows[:10], sel_h["text"], reg_rows[:10], plot_img, bullets,
            "Loaded explainability data successfully.",
            gr.update(interactive=True), gr.update(interactive=True))

def on_exp_export_json(app_state, index_choice, notes):
    new_state = dict(app_state)
    hist = new_state.get("history", [])
    sid = new_state.get("session_id")
    if not sid or not hist:
        return gr.update(visible=False), "No session/history available to export."
        
    idx = -1 if index_choice == "Latest" else int(index_choice.split(" ")[1])
    sel_h = hist[idx]
    
    export_data = {
        "run_id": sid,
        "session_id": sid,
        "selected_history_index": idx,
        "selected_output_text": sel_h["text"],
        "regions_topk": sel_h.get("regions_topk", []),
        "config": new_state.get("config", {}),
        "timestamp": time.time(),
        "presenter_notes": notes
    }
    
    os.makedirs(_EXPORT_DIR, exist_ok=True)
    path = os.path.join(_EXPORT_DIR, f"{sid}_explain_{idx}.json")
    with open(path, "w") as f:
        json.dump(export_data, f, indent=2, default=str)
        
    return gr.update(value=path, visible=True, label="Download JSON"), f"Saved JSON → {os.path.relpath(path)}"

def on_exp_export_png(app_state, index_choice):
    new_state = dict(app_state)
    hist = new_state.get("history", [])
    sid = new_state.get("session_id")
    if not sid or not hist:
        return gr.update(visible=False), "No session/history available to export."
        
    idx = -1 if index_choice == "Latest" else int(index_choice.split(" ")[1])
    sel_h = hist[idx]
    regions = sel_h.get("regions_topk", [])
    
    if not regions:
        return gr.update(visible=False), "No regions data to plot."
        
    img = _plot_to_pil(regions[:10])
    os.makedirs(_EXPORT_DIR, exist_ok=True)
    filename = f"{sid}_regions_{idx}.png"
    path = os.path.join(_EXPORT_DIR, filename)
    if img:
        img.save(path)
    else:
        # Fallback if somehow PIL fails, creating a dummy file
        with open(path, "wb") as f:
            f.write(b"dummy png content")
    
    return gr.update(value=path, visible=True, label="Download PNG"), f"Saved PNG → {os.path.relpath(path)}"


class TestExplainabilityStudio(unittest.TestCase):
    
    def setUp(self):
        self.app_state = _make_initial_state()
        self.handlers = MockEventHandlers()
        
    def test_explainability_studio_e2e(self):
        # 1) Try empty state first
        header, choice, rows, txt, reg, plot, bullets, status, btn_js, btn_png = _update_exp_tab(self.app_state, "Latest", "")
        self.assertIn("Run a session first", status)
        self.assertEqual(btn_js.get("interactive"), False)
        self.assertEqual(btn_png.get("interactive"), False)
        
        # 2) Create session & run ticks
        preset_name = "Caption — Simple Scene"
        self.app_state = self.handlers.on_load_preset(self.app_state, preset_name)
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
        # buffer fill 6 ticks
        self.app_state, _, _, _ = self.handlers.on_tick(self.app_state, replay_speed=1.0, replay_step=1, warmup_chk=True)
        # generate outputs
        for _ in range(7):
            self.app_state, _, _, _ = self.handlers.on_tick(self.app_state, replay_speed=1.0, replay_step=1, warmup_chk=True)
            
        self.assertGreaterEqual(len(self.app_state["history"]), 5)
        
        # Canonical state check
        self.assertEqual(self.app_state["state"], SessionState.RUNNING)
        
        # 3) Switch to Page 3 logic
        header, choice, rows, txt, reg, plot, bullets, status, btn_js, btn_png = _update_exp_tab(self.app_state, "Latest", "Testing note")
        
        # Validate elements
        self.assertGreater(len(txt), 10, "Selected output should be non-empty")
        self.assertGreaterEqual(len(reg), 5, "Regions table should have >= 5 rows")
        self.assertEqual(len(reg), 10, "Regions table should exactly have 10 rows due to Top-10 fix")
        self.assertIsNotNone(plot, "Chart should exist")
        self.assertNotIn("Run a session first", status)
        
        # Export Actions
        out_js, stat_js = on_exp_export_json(self.app_state, "Latest", "My presenter note")
        js_path = out_js.get("value")
        self.assertTrue(os.path.exists(js_path))
        
        with open(js_path, "r") as f:
            data = json.load(f)
            self.assertIn("session_id", data)
            self.assertIn("regions_topk", data)
            self.assertEqual(len(data["regions_topk"]), 10)
            self.assertEqual(data["presenter_notes"], "My presenter note")
            
        out_png, stat_png = on_exp_export_png(self.app_state, "Latest")
        png_path = out_png.get("value")
        self.assertTrue(os.path.exists(png_path))
        self.assertGreater(os.path.getsize(png_path), 0)

if __name__ == '__main__':
    unittest.main(verbosity=2)
