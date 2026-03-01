"""
app.py — MindLLM Live Real-Time Decode Dashboard (Page 1)
==========================================================

A single Gradio Blocks page that provides:
  • Session configuration (data source, subject, ROI, task, window, shift)
  • Start / Pause / Resume / Stop / Reset controls with state-machine enforcement
  • Live decoded text stream + short history table + confidence indicator
  • Real-time monitoring: latency (p50/p95), throughput, queue, GPU memory
  • Buffer fill progress bar
  • Lightweight explainability summary (Top-5 brain regions)
  • Scrolling run log
  • JSON export (saved to outputs/ui_exports/<run_id>.json + Gradio download)

Launch:
    python app.py

Environment variables:
    UI_SERVER_NAME   — bind address  (default: 0.0.0.0)
    UI_SERVER_PORT   — port          (default: 7860)
    UI_API_BASE_URL  — remote API;   if set, uses APIBackend instead of MockBackend
    UI_CHECKPOINT    — checkpoint path passed to underlying model layer (optional)
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import time
import uuid
from datetime import datetime
import pandas as pd
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr

from ui_backend import (
    AbstractBackend,
    DecodeResult,
    SessionConfig,
    SessionState,
    StatusResult,
    get_backend,
    DEMO_PRESETS,
)

from ui_state import _EXPORT_DIR, _make_initial_state, _save_export

from runs_store import (
    list_runs,
    load_run,
    list_artifacts,
    create_bundle,
    save_notes,
    load_notes,
)

import ui_settings

from src.ui.mu_theme import load_base64, MU_CSS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_str() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _fmt_ts(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%H:%M:%S.%f")[:-3]


def _state_color(state: SessionState) -> str:
    return {
        SessionState.IDLE:           "var(--mu-neutral)",
        SessionState.SETUP:          "var(--mu-purple)",
        SessionState.WAITING_BUFFER: "var(--c-wait)",
        SessionState.RUNNING:        "var(--c-run)",
        SessionState.PAUSED:         "var(--c-pause)",
        SessionState.STOPPED:        "var(--mu-neutral)",
        SessionState.ERROR:          "var(--c-err)",
    }.get(state, "var(--mu-neutral)")


def _state_pill(state: SessionState) -> str:
    col = _state_color(state)
    return (
        f'<span class="mu-status-pill" style="background:{col};">{state.value}</span>'
    )


def _log(app_state: Dict, msg: str) -> None:
    ts = _now_str()
    app_state["log_lines"].append(f"[{ts}] {msg}")
    # Keep last 200 lines
    if len(app_state["log_lines"]) > 200:
        app_state["log_lines"] = app_state["log_lines"][-200:]


def _log_text(app_state: Dict) -> str:
    return "\n".join(app_state["log_lines"][-60:])


def _btn_states(state: SessionState) -> Tuple[gr.Button, gr.Button, gr.Button, gr.Button, gr.Button]:
    """Return interactive flag for (start, pause, resume, stop, reset) buttons."""
    s = state
    return (
        gr.update(interactive=s in (SessionState.IDLE, SessionState.STOPPED, SessionState.ERROR)),   # start
        gr.update(interactive=s == SessionState.RUNNING),                                            # pause
        gr.update(interactive=s == SessionState.PAUSED),                                             # resume
        gr.update(interactive=s in (SessionState.RUNNING, SessionState.PAUSED, SessionState.WAITING_BUFFER, SessionState.ERROR)),  # stop
        gr.update(interactive=s in (SessionState.RUNNING, SessionState.PAUSED, SessionState.STOPPED, SessionState.WAITING_BUFFER)),  # reset
    )


def _history_data(history: List[Dict]) -> List[List[str]]:
    recent = history[-5:]
    rows = []
    for h in reversed(recent):
        ts = _fmt_ts(h["ts"])
        snippet = h["text"][:45] + ("…" if len(h["text"]) > 45 else "")
        conf = f"{int(h['confidence']*100)}%"
        rows.append([ts, snippet, conf])
    # Pad to 5 rows
    while len(rows) < 5:
        rows.append(["—", "—", "—"])
    return rows


def _regions_md(regions: List[Dict]) -> str:
    if not regions:
        return "_Explainability not enabled or not yet available._"
    lines = ["| Region | Score |", "|--------|-------|"]
    for r in regions:
        bar_pct = int(r["score"] * 10)
        bar = "█" * bar_pct + "░" * (10 - bar_pct)
        lines.append(f"| {r['region']} | {bar} {r['score']:.2f} |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------

_CSS = MU_CSS


# ---------------------------------------------------------------------------
# Main UI builder
# ---------------------------------------------------------------------------

def create_demo(backend: AbstractBackend, checkpoint_path: str = ""):
    with gr.Blocks(
        title="MindLLM — Real-Time fMRI Decode"
    ) as demo:

        # ── Shared state ──────────────────────────────────────────────────
        _init_settings = _make_initial_state()["settings"]
        app_state = gr.State(value=_make_initial_state)

        # ==================================================================
        # HEADER
        # ==================================================================
        def _build_header_html(state_pill, session_id, checkpoint, is_connected=True, backend_name="Mock"):
            conn_class = "mq-badge-connected" if is_connected else "mq-badge-disconnected"
            conn_text = "Connected" if is_connected else "Disconnected"
            return (
                f'<div class="mq-header-container">'
                f'<div class="mq-header-left">'
                f'<h1>Live Session</h1>'
                f'<p class="serif-subtitle">Stream brain signals and generate text in real time.</p>'
                f'</div>'
                f'<div class="mq-header-right">'
                f'<div class="mq-badge {conn_class}">{conn_text}</div>'
                f'<div class="mq-badge">Backend: {backend_name}</div>'
                f'<div class="mq-badge">ckpt: {checkpoint}</div>'
                f'{state_pill}'
                f'</div></div>'
            )

        status_html = gr.HTML(
            value=_build_header_html(_state_pill(SessionState.IDLE), "—", checkpoint_path or "(mock backend)")
        )
        
        with gr.Row(visible=False):
            last_update_ts = gr.Textbox(value="—")
            session_id_disp = gr.Textbox(value="—")
            model_ver_disp = gr.Textbox(value=checkpoint_path or "(mock backend)")

        # ==================================================================
        # MAIN BODY — Tabs
        # ==================================================================
        with gr.Tabs():
            # ==============================================================
            # TAB 1: Live Session
            # ==============================================================
            with gr.TabItem("Live Session Dashboard", id="tab_live"):
                
                # ==============================================================
                # QUICKSTART BAR
                # ==============================================================
                with gr.Row(elem_classes=["mq-quickstart-container"]):
                    with gr.Column(elem_classes=["mq-step-card"], scale=1):
                        gr.HTML('<div class="mq-step-number">Step 1</div><div style="font-weight:600; font-size:16px;">Select Subject</div>')
                        subject_dd = gr.Dropdown(
                            choices=["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"],
                            value="S1", allow_custom_value=True, interactive=True, show_label=False
                        )
                    with gr.Column(elem_classes=["mq-step-card"], scale=1):
                        gr.HTML('<div class="mq-step-number">Step 2</div><div style="font-weight:600; font-size:16px;">Choose Model</div>')
                        _ckpts = sorted(glob.glob(os.path.join(os.environ.get("MINDLLM_CKPTS", "./checkpoints"), "*.ckpt")))
                        checkpoint_dd = gr.Dropdown(
                            choices=_ckpts if _ckpts else ["No checkpoints found"],
                            value=_ckpts[0] if _ckpts else None, interactive=True, show_label=False
                        )
                    with gr.Column(elem_classes=["mq-step-card"], scale=1):
                        gr.HTML('<div class="mq-step-number">Step 3</div><div style="font-weight:600; font-size:16px;">Start Session</div>')
                        btn_start = gr.Button("Start Session", elem_id="btn-start", variant="primary", interactive=True)

                # ==============================================================
                # MAIN GRID (3 Columns)
                # ==============================================================
                with gr.Row():
                    
                    # ── LEFT COLUMN: Setup & Controls ─────────────────────────
                    with gr.Column(scale=1, min_width=280):
                        with gr.Group(elem_classes=["mq-card"]):
                            gr.HTML('<div class="mq-card-title">Session Setup</div>')
                            
                            source_dd = gr.Dropdown(
                                label="Data Source / Input Type",
                                choices=["Live Stream", "Replay Demo", "File Upload"],
                                value="Replay Demo", interactive=True,
                            )
                            
                            with gr.Accordion("Advanced Settings", open=False):
                                roi_dd = gr.Dropdown(
                                    label="ROI", choices=["whole", "nsdgeneral", "custom"],
                                    value="whole", interactive=True,
                                )
                                task_dd = gr.Dropdown(
                                    label="Task", choices=["Caption", "QA", "Memory", "Reasoning"],
                                    value="Caption", interactive=True,
                                )
                                window_len_sl = gr.Slider(
                                    minimum=1.0, maximum=30.0, value=8.0, step=0.5, label="Window Length (s)"
                                )
                                time_shift_sl = gr.Slider(
                                    minimum=-4.0, maximum=4.0, value=0.0, step=0.5, label="Time Shift Δ (s)"
                                )
                                enable_xai_chk = gr.Checkbox(label="Enable Explainability", value=True)
                                safe_mode_chk = gr.Checkbox(label="Safe Mode (reduce GPU load)", value=False)
                                checkpoint_override_txt = gr.Textbox(label="Manual Checkpoint Override", value="", interactive=True)
                                checkpoint_tag_txt = gr.Textbox(label="Checkpoint Tag/Notes", value="", interactive=True)
                        
                        with gr.Group(elem_classes=["mq-card"]):
                            gr.HTML('<div class="mq-card-title">Session Controls</div>')
                            with gr.Row(elem_classes=["mq-actions"]):
                                btn_pause  = gr.Button("Pause",  elem_id="btn-pause",  interactive=False, variant="secondary")
                                btn_resume = gr.Button("Resume", elem_id="btn-resume", interactive=False, variant="secondary")
                            with gr.Row(elem_classes=["mq-actions"]):
                                btn_stop   = gr.Button("Stop",   elem_id="btn-stop",   interactive=False, variant="stop")
                                btn_reset  = gr.Button("Reset",  elem_id="btn-reset",  interactive=False, variant="secondary")
                            error_banner = gr.HTML(value='<div id="error-banner"></div>', visible=False)
                            
                        with gr.Group(elem_classes=["mq-card"]):
                            gr.HTML('<div class="mq-card-title">Prompt / Instruction</div>')
                            prompt_box = gr.Textbox(
                                label="Instruction",
                                value="Please describe the fMRI as simply as possible.",
                                lines=2, interactive=True,
                            )
                            btn_apply_prompt = gr.Button("Apply", size="sm", variant="secondary")

                    # ── CENTER COLUMN: Live Output ────────────────────────────
                    with gr.Column(scale=2, min_width=380):
                        with gr.Group(elem_classes=["mq-card"]):
                            gr.HTML('<div class="mq-card-title">Current Output</div>')
                            decoded_text_box = gr.Textbox(
                                value="Start a session to see real-time decoded text and logs.",
                                lines=8, interactive=False, show_label=False, elem_id="decoded-text",
                            )
                            
                            provenance_strip = gr.HTML(
                                value='<div class="mq-provenance"><span>Run: —</span><span>ckpt: —</span><span>Dataset: —</span><span>Seed: 42</span></div>'
                            )
                            
                            with gr.Row(elem_classes=["mq-actions"]):
                                btn_copy = gr.Button("📋 Copy", size="sm", variant="secondary")
                                btn_pin  = gr.Button("📌 Pin", size="sm", variant="secondary")
                                
                            pinned_box = gr.Textbox(
                                label="📌 Pinned", value="", lines=2, interactive=False, visible=False, elem_id="pinned-box"
                            )
                            
                        with gr.Group(elem_classes=["mq-card"]):
                            gr.HTML('<div class="mq-card-title">Output History</div>')
                            history_df = gr.Dataframe(
                                headers=["Time", "Output Snippet", "Confidence"],
                                value=_history_data([]), row_count=5, column_count=(3, "fixed"),
                                interactive=False, wrap=True,
                            )

                    # ── RIGHT COLUMN: Health + Quality ────────────────────────
                    with gr.Column(scale=1, min_width=280):
                        with gr.Group(elem_classes=["mq-card"]):
                            gr.HTML('<div class="mq-card-title">System Health</div>')
                            latency_lbl    = gr.Textbox(label="Latency (cur / p50)", value="— ms", interactive=False, max_lines=1)
                            # Latency Chart
                            latency_plot = gr.LinePlot(
                                value=None, x="time", y="latency", title="", height=120, x_title="Time", y_title="Latency (ms)",
                                tooltip=["time", "latency"]
                            )
                            
                            buffer_lbl = gr.Textbox(value="Buffer: 0 / 6 TR", interactive=False, max_lines=1, show_label=False)
                            # Buffer Chart
                            buffer_plot = gr.LinePlot(
                                value=None, x="time", y="buffer", title="", height=120, x_title="Time", y_title="Fill %",
                                tooltip=["time", "buffer"]
                            )

                            throughput_lbl = gr.Textbox(label="Throughput", value="— /s", interactive=False, max_lines=1, visible=False)
                            queue_lbl      = gr.Textbox(label="Queue Depth", value="—", interactive=False, max_lines=1, visible=False)
                            gpu_mem_lbl    = gr.Textbox(label="GPU Memory", value="N/A", interactive=False, max_lines=1, visible=False)

                        with gr.Group(elem_classes=["mq-card"]):
                            gr.HTML('<div class="mq-card-title">Quality & Confidence</div>')
                            confidence_lbl = gr.HTML(
                                value='<div id="conf-label" style="font-size:28px;font-weight:700;text-align:center;color:#415364;">— %</div>',
                            )
                            # Confidence Chart
                            confidence_plot = gr.LinePlot(
                                value=None, x="time", y="confidence", title="", height=120, x_title="Time", y_title="Confidence %",
                                tooltip=["time", "confidence"]
                            )
                            conf_source_lbl = gr.Textbox(label="Source", value="—", interactive=False, max_lines=1, visible=False)
                            
                            gr.HTML('<div style="margin-top:16px;" class="mq-card-title">Top Brain Regions</div>')
                            regions_md = gr.Markdown(value="_Explainability not enabled or not yet available._")

                        with gr.Group(elem_classes=["mq-card"]):
                            gr.HTML('<div class="mq-card-title">Run Log</div>')
                            run_log_box = gr.Textbox(
                                value="", lines=6, interactive=False, show_label=False, elem_id="run-log"
                            )
                            
                            with gr.Row():
                                btn_export   = gr.Button("Export Run JSON", variant="secondary", interactive=False)
                                export_file  = gr.File(label="Download", visible=False)
                            export_status_lbl = gr.Textbox(value="No export yet.", interactive=False, show_label=False, max_lines=2, container=False)

            # ==============================================================
            # TAB 2: Replay & Demo Gallery
            # ==============================================================
            with gr.TabItem("Replay & Demo Gallery", id="tab_replay"):
                with gr.Row():
                    # LEFT COLUMN: DEMO PICKER
                    with gr.Column(scale=1, min_width=300):
                        with gr.Group(elem_classes=["mu-card"]):
                            gr.HTML('<div class="mu-card-title">🎯 Demo Presets</div>')
                            preset_dd = gr.Dropdown(
                                label="Select Demo Preset",
                                choices=list(DEMO_PRESETS.keys()),
                                value=list(DEMO_PRESETS.keys())[0],
                                interactive=True,
                            )
                            preset_desc_md = gr.Markdown(
                                value=f"**Notes:** {DEMO_PRESETS[list(DEMO_PRESETS.keys())[0]]['notes']}"
                            )
                            preset_prompt_disp = gr.Textbox(
                                label="Preset Prompt/Question",
                                value=DEMO_PRESETS[list(DEMO_PRESETS.keys())[0]]["prompt"],
                                interactive=False,
                                lines=2,
                            )
                            with gr.Row():
                                btn_load_preset = gr.Button("Load Preset into Session", variant="primary")
                                btn_send_prompt = gr.Button("Send prompt to Page 1", variant="secondary")
                            
                            
                    # RIGHT COLUMN: REPLAY CONTROLS
                    with gr.Column(scale=2, min_width=400):
                        with gr.Group(elem_classes=["mu-card"]):
                            gr.HTML('<div class="mu-card-title">🔄 Replay Source & Controls</div>')
                            with gr.Row():
                                replay_src_rad = gr.Radio(
                                    label="Replay Source",
                                    choices=["Built-in Samples", "Synthetic Stream"],
                                    value="Built-in Samples"
                                )
                                sample_id_dd = gr.Dropdown(
                                    label="Sample ID",
                                    choices=backend.list_demo_samples(),
                                    value=backend.list_demo_samples()[0] if backend.list_demo_samples() else None,
                                )
                            
                            with gr.Row(elem_classes=["mu-actions"]):
                                btn_replay_start = gr.Button("▶ Start Replay", variant="primary")
                                btn_replay_pause = gr.Button("⏸ Pause", interactive=False)
                                btn_replay_resume = gr.Button("⏵ Resume", interactive=False)
                                btn_replay_stop = gr.Button("■ Stop", variant="stop", interactive=False)
                                btn_replay_step = gr.Button("⏭ Step Once")
                                btn_replay_reset = gr.Button("↺ Reset")
                                
                            with gr.Accordion("Replay Parameters", open=False):
                                replay_speed_rad = gr.Radio(
                                    label="Speed Multiplier",
                                    choices=[0.25, 0.5, 1.0, 2.0, 4.0],
                                    value=1.0
                                )
                                replay_step_sl = gr.Slider(minimum=1, maximum=10, value=1, step=1, label="Step size (ticks)")
                                replay_seed_num = gr.Number(label="Random Seed", value=42, precision=0)
                                replay_warmup_chk = gr.Checkbox(label="Warm-up buffer (fill before decode)", value=True)
                                
                # BOTTOM STRIP: DEMO STATUS
                with gr.Row():
                    with gr.Column(scale=2):
                        with gr.Group(elem_classes=["mu-card"]):
                            gr.HTML('<div class="mu-card-title">📊 Replay Status</div>')
                            with gr.Row():
                                replay_preset_disp = gr.Textbox(label="Current Preset", value="—", interactive=False)
                                replay_sample_disp = gr.Textbox(label="Sample ID", value="—", interactive=False)
                                replay_pos_disp = gr.Textbox(label="Position", value="0 / 0", interactive=False)
                                replay_state_disp = gr.Textbox(label="State", value="IDLE", interactive=False)
                    
                    with gr.Column(scale=1):
                        with gr.Group(elem_classes=["mu-card"]):
                            gr.HTML('<div class="mu-card-title">✅ Quick Validation</div>')
                            validation_md = gr.Markdown(
                                "- Buffer reached: N/A\n- Output updated: N/A\n- History rows: 0\n- Export ready: No"
                            )

                        with gr.Group(elem_classes=["mu-card"]):
                            gr.HTML('<div class="mu-card-title">👀 Last Output Preview</div>')
                            with gr.Row():
                                replay_output_time = gr.Textbox(label="Time", value="—", interactive=False, scale=1)
                                replay_output_preview = gr.Textbox(label="Snippet", value="—", interactive=False, scale=3)

            # ==============================================================
            # TAB 3: Explainability Studio
            # ==============================================================
            with gr.TabItem("Explainability Studio", id="tab_explain"):
                # Top header strip
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.HTML('<div class="mu-card-title">🔍 Explainability Studio</div>')
                        exp_header_info = gr.Markdown(
                            "**Active Session:** — | **State:** IDLE | **Task:** — | **Subject:** —\n\n"
                            "_Select an output step to view top contributing regions_"
                        )
                
                with gr.Row():
                    # LEFT PANEL
                    with gr.Column(scale=1, min_width=250):
                        with gr.Group(elem_classes=["mu-card"]):
                            gr.HTML('<div class="mu-card-title">🕒 Select Output Step</div>')
                            exp_history_dd = gr.Dropdown(
                                label="History Index",
                                choices=["Latest"],
                                value="Latest",
                                interactive=True
                            )
                            exp_history_df = gr.Dataframe(
                                headers=["Time", "Snippet", "Confidence"],
                                value=[],
                                row_count=10,
                                column_count=(3, "fixed"),
                                interactive=False,
                                wrap=True
                            )
                            with gr.Row():
                                btn_exp_latest = gr.Button("Use Latest", size="sm")
                                btn_exp_refresh = gr.Button("Refresh", size="sm")
                                
                    # CENTER PANEL
                    with gr.Column(scale=2, min_width=350):
                        with gr.Group(elem_classes=["mu-card"]):
                            gr.HTML('<div class="mu-card-title">📊 Attribution Summary</div>')
                            exp_selected_text = gr.Textbox(
                                label="Selected Output",
                                value="—",
                                interactive=False,
                                lines=2
                            )
                            exp_regions_df = gr.Dataframe(
                                headers=["Rank", "Region Name", "Score", "% of Top-10"],
                                value=[],
                                interactive=False,
                                wrap=True
                            )
                            exp_regions_plot = gr.Plot(label="Top-10 Regions Chart", show_label=False)
                            
                    # RIGHT PANEL
                    with gr.Column(scale=1, min_width=250):
                        with gr.Group(elem_classes=["mu-card"]):
                            gr.HTML('<div class="mu-card-title">📝 Notes + QA for Seminar</div>')
                            exp_auto_bullets = gr.Markdown(
                                "- Top region: N/A\n- Concentration: N/A\n- Confidence: N/A"
                            )
                            exp_presenter_notes = gr.Textbox(
                                label="Presenter Notes",
                                value="",
                                lines=6,
                                interactive=True
                            )
                            
                # BOTTOM STRIP
                with gr.Row():
                    with gr.Column(scale=1):
                        with gr.Group(elem_classes=["mu-card"]):
                            gr.HTML('<div class="mu-card-title">💾 Export Artifacts</div>')
                            with gr.Row():
                                btn_exp_export_json = gr.Button("Export Explainability JSON", variant="secondary")
                                btn_exp_export_png  = gr.Button("Export Figure PNG", variant="secondary")
                            
                            exp_export_file_json = gr.File(label="Download JSON", visible=False)
                            exp_export_file_png  = gr.File(label="Download PNG", visible=False)
                            exp_export_status = gr.Textbox(
                                value="Ready to export.",
                                interactive=False,
                                show_label=False,
                                max_lines=2,
                                container=False
                            )

            # ==============================================================
            # TAB 4: Runs & Artifacts
            # ==============================================================
            with gr.TabItem("Runs & Artifacts", id="tab_runs"):
                # Top header strip
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.HTML('<div class="mu-card-title">📦 Seminar Run Browser</div>')
                        gr.Markdown("_Browse, inspect, and package past runs and artifacts into ZIP bundles for seminars._")
                
                # TOP ROW: Controls
                with gr.Row():
                    run_search = gr.Textbox(label="Search Runs (ID, Task, Subject)", placeholder="Filter runs...", scale=3)
                    run_max_runs = gr.Slider(minimum=10, maximum=1000, value=200, step=10, label="Max runs to show", scale=1)
                    run_refresh_btn = gr.Button("🔄 Refresh List", scale=1)
                
                with gr.Row():
                    # LEFT: Run List
                    with gr.Column(scale=5, min_width=300):
                        with gr.Group(elem_classes=["mu-card"]):
                            gr.HTML('<div class="mu-card-title">📋 Available Runs</div>')
                            run_list_df = gr.Dataframe(
                                headers=["Time", "Run ID", "Task", "Subject", "Mode"],
                                value=[],
                                interactive=False,
                                wrap=True,
                                row_count=10,
                            )
                    
                    # CENTER: Run Details
                    with gr.Column(scale=4, min_width=250):
                        with gr.Group(elem_classes=["mu-card"]):
                            gr.HTML('<div class="mu-card-title">🔍 Run Details</div>')
                            run_full_id_box = gr.Textbox(label="Full Run ID", interactive=False, max_lines=1)
                            run_meta_json = gr.JSON(label="Configuration & Metrics", value={})
                            run_history_df = gr.Dataframe(
                                headers=["Time", "Snippet", "Conf.", "Lat."],
                                value=[],
                                interactive=False,
                                wrap=True,
                                row_count=5,
                                label="Last Outputs Preview"
                            )
                        
                    # RIGHT: Artifacts & Bundle
                    with gr.Column(scale=3, min_width=200):
                        with gr.Group(elem_classes=["mu-card"]):
                            gr.HTML('<div class="mu-card-title">📂 Artifacts</div>')
                            run_artifacts_file = gr.File(label="Run Artifacts (Downloadable)", file_count="multiple", interactive=False)
                        
                        with gr.Group(elem_classes=["mu-card"]):
                            run_bundle_btn = gr.Button("📦 Create ZIP Bundle", variant="primary", interactive=False)
                            run_bundle_file = gr.File(label="Download Bundle", visible=False)
                            run_bundle_path = gr.Textbox(label="Bundle Path", interactive=False, visible=False, max_lines=1)
                            run_bundle_helper = gr.HTML(visible=False)
                            
                        with gr.Group(elem_classes=["mu-card"]):
                            gr.HTML('<div class="mu-card-title">📝 Seminar Notes</div>')
                            run_notes_box = gr.Textbox(label="Notes (Sidecar)", lines=3, interactive=True)
                            run_notes_save_btn = gr.Button("Save Notes", size="sm", interactive=False)
                            run_notes_status = gr.Textbox(show_label=False, container=False, value="", interactive=False)

            # ==============================================================
            # TAB 5: Settings / Admin
            # ==============================================================
            with gr.TabItem("Settings / Admin", id="tab_settings"):
                with gr.Row():
                    # LEFT COLUMN: Runtime Settings
                    with gr.Column(scale=1, min_width=300):
                        with gr.Group(elem_classes=["mu-card"]):
                            gr.HTML('<div class="mu-card-title">⚙ Backend Mode</div>')
                            set_backend_rad = gr.Radio(
                                label="Mode", choices=["Mock", "API", "Local"],
                                value=_init_settings["backend_mode"], interactive=True
                            )
                            set_backend_btn = gr.Button("Apply Backend Mode", size="sm")

                        with gr.Group(elem_classes=["mu-card"]):
                            gr.HTML('<div class="mu-card-title">🌐 API Settings</div>')
                            set_api_url_txt = gr.Textbox(
                                label="API Base URL", value=_init_settings["api_base_url"], interactive=True
                            )
                            set_api_timeout_num = gr.Number(
                                label="Timeout (s)", value=_init_settings["api_timeout_s"], interactive=True
                            )
                            with gr.Row():
                                set_api_apply_btn = gr.Button("Apply API Settings", size="sm")
                                set_api_test_btn = gr.Button("Test API Connection", size="sm")
                            set_api_status_txt = gr.Textbox(
                                show_label=False, interactive=False, container=False
                            )

                        with gr.Group(elem_classes=["mu-card"]):
                            gr.HTML('<div class="mu-card-title">💾 Checkpoint Settings</div>')
                            _set_ckpts = sorted(glob.glob(os.path.join(os.environ.get("MINDLLM_CKPTS", "./checkpoints"), "*.ckpt")))
                            set_ckpt_dd = gr.Dropdown(
                                label="Select Checkpoint", choices=_set_ckpts if _set_ckpts else ["No checkpoints found"],
                                value=_set_ckpts[0] if _set_ckpts else None, interactive=True
                            )
                            set_ckpt_override_txt = gr.Textbox(
                                label="Manual Checkpoint Path", value=_init_settings["checkpoint_path"], interactive=True
                            )
                            set_ckpt_tag_txt = gr.Textbox(
                                label="Checkpoint Tag (base/fine-tuned/custom)",
                                value=_init_settings["checkpoint_tag"], interactive=True
                            )
                            set_ckpt_apply_btn = gr.Button("Apply Checkpoint", size="sm")

                        with gr.Group(elem_classes=["mu-card"]):
                            gr.HTML('<div class="mu-card-title">🛡 Safety & Rate Limits</div>')
                            set_safe_mode_chk = gr.Checkbox(
                                label="Safe Mode (reduce GPU & polling load)",
                                value=_init_settings["safe_mode"], interactive=True
                            )
                            set_decode_int_sl = gr.Slider(
                                minimum=0.25, maximum=2.0, step=0.05, label="Decode Interval (s)",
                                value=_init_settings["decode_interval_s"], interactive=True
                            )
                            set_max_decodes_sl = gr.Slider(
                                minimum=30, maximum=600, step=10, label="Max Decodes / min",
                                value=_init_settings["max_decodes_per_min"], interactive=True
                            )
                            set_safety_apply_btn = gr.Button("Apply Safety Settings", size="sm")

                    # RIGHT COLUMN: Diagnostics & Logging
                    with gr.Column(scale=1, min_width=300):
                        with gr.Group(elem_classes=["mu-card"]):
                            gr.HTML('<div class="mu-card-title">🩺 Health & Diagnostics</div>')
                            set_health_json = gr.JSON(label="System Status", value={})
                            with gr.Row():
                                set_health_run_btn = gr.Button("Run Health Check Now", size="sm")
                                set_latest_logs_btn = gr.Button("Open Latest Logs", size="sm")
                            set_health_logs_txt = gr.Textbox(
                                label="Latest Run Logs", lines=10, interactive=False, visible=False
                            )

                        with gr.Group(elem_classes=["mu-card"]):
                            gr.HTML('<div class="mu-card-title">📝 Logging Controls</div>')
                            set_log_level_dd = gr.Dropdown(
                                label="Log Level", choices=["INFO", "DEBUG", "WARN"],
                                value=_init_settings["log_level"], interactive=True
                            )
                            set_log_verbose_chk = gr.Checkbox(
                                label="Verbose UI Log",
                                value=_init_settings["verbose_ui_log"], interactive=True
                            )
                            set_log_apply_btn = gr.Button("Apply Logging", size="sm")

                # BOTTOM STRIP: Export Env Snapshot
                with gr.Row():
                    with gr.Column(scale=1):
                        with gr.Group(elem_classes=["mu-card"]):
                            gr.HTML('<div class="mu-card-title">📥 Export Environment Snapshot</div>')
                            with gr.Row():
                                set_snapshot_btn = gr.Button("Export Settings Snapshot JSON", variant="primary")
                                set_snapshot_file = gr.File(label="Download Snapshot", visible=False)
                            set_snapshot_status = gr.Textbox(show_label=False, interactive=False, container=False)

        # ==================================================================
        # POLLING TIMER  (version-agnostic: gr.Timer on 4.x, hidden Number on 3.x)
        # ==================================================================
        _HAS_TIMER = hasattr(gr, "Timer")
        if _HAS_TIMER:
            timer = gr.Timer(value=0.5, active=False)
        else:
            # Gradio 3.x: a hidden Number that polls via every=
            # We'll toggle polling by changing _poll_active state
            timer = None
            _tick_trigger = gr.Number(
                value=0, visible=False, label="_tick", precision=0
            )

        # ==============================================================
        # EVENT FUNCTIONS
        # ==============================================================

        # ── Helpers shared across handlers ──────────────────────────────

        def _build_config(source, subject, roi, task, window_len, time_shift,
                          enable_xai, prompt, safe_mode, ckpt_dd="", ckpt_over="", ckpt_tag="") -> SessionConfig:
            
            c_path = ckpt_over.strip() if ckpt_over.strip() else (ckpt_dd or "")
            c_ft = "ft" in c_path.lower() or "ft" in ckpt_tag.lower()
            return SessionConfig(
                source=source,
                subject=subject,
                roi=roi,
                task=task,
                window_len_s=window_len,
                time_shift_s=time_shift,
                enable_explainability=enable_xai,
                prompt=prompt,
                safe_mode=safe_mode,
                checkpoint_path=c_path,
                checkpoint_tag=ckpt_tag,
                is_finetuned=c_ft,
            )

        def _conf_html(conf: float, source: str) -> str:
            pct = int(conf * 100)
            if pct >= 75:
                clr = "#22c55e"
            elif pct >= 45:
                clr = "#f59e0b"
            else:
                clr = "#ef4444"
            return (
                f'<div id="conf-label" style="font-size:32px;font-weight:800;'
                f'text-align:center;color:{clr};">{pct}%</div>'
            )

        def _update_all_displays(app_state, status: StatusResult,
                                 latest_result: Optional[DecodeResult] = None):
            st: SessionState = status.state

            # Status pill
            pill = _build_header_html(_state_pill(st), app_state.get("session_id") or "—", app_state.get("settings", {}).get("checkpoint_path", "(mock backend)") if isinstance(app_state, dict) else "(mock backend)")
            ts_str = _now_str()

            # Buffer
            buf_ratio = status.buffer_k / max(status.buffer_N, 1)
            buf_label = (
                f"Buffer: {status.buffer_k} / {status.buffer_N} TR"
                + ("  ✓ Ready" if st == SessionState.RUNNING else "  ⏳ Waiting…")
            )

            # Health
            h = status.health
            lat_str = f"{h.latency_ms:.0f} ms / {h.latency_p50_ms:.0f} ms"
            thr_str = f"{h.throughput_hz:.2f} /s"
            q_str   = str(h.queue_depth)
            gpu_str = f"{h.gpu_mem_gb:.2f} GB" if h.gpu_mem_gb is not None else "N/A"

            # Decode outputs
            decoded_val    = gr.update()
            history_val    = gr.update()
            conf_html_val  = gr.update()
            conf_src_val   = gr.update()
            regions_val    = gr.update()

            if latest_result is not None:
                decoded_val   = latest_result.text
                history_val   = _history_data(app_state["history"])
                conf_html_val = _conf_html(latest_result.confidence, latest_result.confidence_source)
                conf_src_val  = latest_result.confidence_label()
                if latest_result.regions_topk:
                    regions_val = _regions_md(latest_result.regions_topk)

            # Session ID
            sid_val = app_state.get("session_id") or "—"
            log_val = _log_text(app_state)

            # Error banner
            err_visible = st == SessionState.ERROR
            err_html = (
                f'<div id="error-banner" class="visible">⚠ ERROR: {status.error_msg}</div>'
                if err_visible else
                '<div id="error-banner"></div>'
            )

            # CHARTS GENERATION
            hist = app_state.get("history", [])
            if not hist:
                df_lat = pd.DataFrame(columns=["time", "latency"])
                df_conf = pd.DataFrame(columns=["time", "confidence"])
            else:
                start_ts = app_state.get("run_start_ts", hist[0]["ts"])
                times = [max(0, h["ts"] - start_ts) for h in hist]
                lats = [h.get("latency_ms", 0) for h in hist]
                confs = [h.get("confidence", 0) * 100 for h in hist]
                df_lat = pd.DataFrame({"time": times, "latency": lats})
                df_conf = pd.DataFrame({"time": times, "confidence": confs})

            buf_pct = (status.buffer_k / max(status.buffer_N, 1)) * 100
            buf_hist = app_state.get("buffer_history", [])
            if status.state in (SessionState.RUNNING, SessionState.WAITING_BUFFER):
                buf_hist.append({"time": time.time(), "buffer": buf_pct})
            app_state["buffer_history"] = buf_hist

            if not buf_hist:
                df_buf = pd.DataFrame(columns=["time", "buffer"])
            else:
                start_ts = app_state.get("run_start_ts", buf_hist[0]["time"])
                b_times = [max(0, b["time"] - start_ts) for b in buf_hist]
                b_pcts = [b["buffer"] for b in buf_hist]
                df_buf = pd.DataFrame({"time": b_times, "buffer": b_pcts})

            return (
                pill, ts_str, sid_val,
                lat_str, thr_str, q_str, gpu_str,
                buf_ratio, buf_label,
                decoded_val, history_val,
                conf_html_val, conf_src_val,
                regions_val,
                log_val,
                gr.update(visible=err_visible, value=err_html),
                gr.update(value=df_lat),
                gr.update(value=df_buf),
                gr.update(value=df_conf),
            )

        # ── START ───────────────────────────────────────────────────────

        def on_start(app_state, source, subject, roi, task, window_len,
                     time_shift, enable_xai, prompt, safe_mode,
                     checkpoint_dd, checkpoint_override_txt, checkpoint_tag_txt):
            config = _build_config(source, subject, roi, task, window_len,
                                   time_shift, enable_xai, prompt, safe_mode,
                                   checkpoint_dd, checkpoint_override_txt, checkpoint_tag_txt)
            new_state = dict(app_state)
            
            use_real_model = os.environ.get("USE_REAL_MODEL", "0") == "1"
            _log(new_state, f"Selected checkpoint: {config.checkpoint_path or 'default'}")
            if config.is_finetuned:
                _log(new_state, f"Note: Checkpoint detected as fine-tuned (tag: {config.checkpoint_tag}).")
            if use_real_model:
                _log(new_state, "USE_REAL_MODEL=1 -> Loading real model layer...")
            else:
                _log(new_state, "Mock mode active (USE_REAL_MODEL=0). Real model NOT loaded.")
                
            try:
                sid = backend.create_session(config, backend_mode=new_state["settings"]["backend_mode"], api_url=new_state["settings"]["api_base_url"])
                new_state["session_id"] = sid
                new_state["state"] = SessionState.WAITING_BUFFER
                new_state["history"] = []
                new_state["buffer_history"] = []
                new_state["log_lines"] = []
                new_state["errors"] = []
                new_state["run_start_ts"] = time.time()
                _log(new_state, f"Session {sid} created. Source={source}, Subject={subject}, Task={task}")
                _log(new_state, "Filling buffer — please wait…")
            except Exception as exc:
                new_state["state"] = SessionState.ERROR
                new_state["errors"].append(str(exc))
                _log(new_state, f"ERROR starting session: {exc}")

            st = new_state["state"]
            if _HAS_TIMER:
                return (
                    new_state,
                    _state_pill(st),
                    new_state.get("session_id") or "—",
                    "Buffer: 0 / 6 TR  ⏳ Waiting…",
                    _log_text(new_state),
                    config.checkpoint_path or "(mock backend)",
                    gr.update(active=True),          # activate gr.Timer
                    *_btn_states(st),
                    gr.update(interactive=False),    # export disabled while running
                    gr.update(interactive=False), gr.update(interactive=False), gr.update(interactive=False), gr.update(interactive=False), # replay buttons disabled
                )
            # Gradio 3.x: no timer output
            return (
                new_state,
                _state_pill(st),
                new_state.get("session_id") or "—",
                "Buffer: 0 / 6 TR  ⏳ Waiting…",
                _log_text(new_state),
                config.checkpoint_path or "(mock backend)",
                *_btn_states(st),
                gr.update(interactive=False),
                gr.update(interactive=False), gr.update(interactive=False), gr.update(interactive=False), gr.update(interactive=False),
            )

        _start_outputs_base = [
            app_state, status_html, session_id_disp,
            buffer_lbl, run_log_box, model_ver_disp,
        ]
        _start_outputs_btns = [
            btn_start, btn_pause, btn_resume, btn_stop, btn_reset,
            btn_export, btn_replay_start, btn_replay_pause, btn_replay_resume, btn_replay_stop
        ]
        btn_start.click(
            fn=on_start,
            inputs=[app_state, source_dd, subject_dd, roi_dd, task_dd,
                    window_len_sl, time_shift_sl, enable_xai_chk,
                    prompt_box, safe_mode_chk,
                    checkpoint_dd, checkpoint_override_txt, checkpoint_tag_txt],
            outputs=(
                _start_outputs_base + [timer] + _start_outputs_btns
                if _HAS_TIMER
                else _start_outputs_base + _start_outputs_btns
            ),
        )

        # ── PAUSE ───────────────────────────────────────────────────────

        def on_pause(app_state):
            new_state = dict(app_state)
            sid = new_state.get("session_id")
            if sid:
                backend.pause_session(sid)
                new_state["state"] = SessionState.PAUSED
                _log(new_state, "Session paused.")
            st = new_state["state"]
            return new_state, _state_pill(st), _log_text(new_state), *_btn_states(st), gr.update(interactive=False), gr.update(interactive=False), gr.update(interactive=True)

        btn_pause.click(
            fn=on_pause,
            inputs=[app_state],
            outputs=[app_state, status_html, run_log_box,
                     btn_start, btn_pause, btn_resume, btn_stop, btn_reset,
                     btn_replay_start, btn_replay_pause, btn_replay_resume],
        )

        # ── RESUME ──────────────────────────────────────────────────────

        def on_resume(app_state):
            new_state = dict(app_state)
            sid = new_state.get("session_id")
            if sid:
                backend.resume_session(sid)
                new_state["state"] = SessionState.RUNNING
                _log(new_state, "Session resumed.")
            st = new_state["state"]
            return new_state, _state_pill(st), _log_text(new_state), *_btn_states(st), gr.update(interactive=False), gr.update(interactive=True), gr.update(interactive=False)

        btn_resume.click(
            fn=on_resume,
            inputs=[app_state],
            outputs=[app_state, status_html, run_log_box,
                     btn_start, btn_pause, btn_resume, btn_stop, btn_reset,
                     btn_replay_start, btn_replay_pause, btn_replay_resume],
        )

        # ── STOP ────────────────────────────────────────────────────────

        def on_stop(app_state):
            new_state = dict(app_state)
            sid = new_state.get("session_id")
            if sid:
                backend.stop_session(sid)
            new_state["state"] = SessionState.STOPPED
            _log(new_state, "Session stopped.")
            st = new_state["state"]
            has_history = len(new_state.get("history", [])) > 0
            if _HAS_TIMER:
                return (
                    new_state,
                    _state_pill(st),
                    _log_text(new_state),
                    gr.update(active=False),       # stop gr.Timer
                    *_btn_states(st),
                    gr.update(interactive=has_history),
                    gr.update(interactive=True), gr.update(interactive=False), gr.update(interactive=False), gr.update(interactive=False),
                )
            return (
                new_state,
                _state_pill(st),
                _log_text(new_state),
                *_btn_states(st),
                gr.update(interactive=has_history),
                gr.update(interactive=True), gr.update(interactive=False), gr.update(interactive=False), gr.update(interactive=False),
            )

        _stop_outputs_base = [app_state, status_html, run_log_box]
        _stop_outputs_btns = [
            btn_start, btn_pause, btn_resume, btn_stop, btn_reset, btn_export,
            btn_replay_start, btn_replay_pause, btn_replay_resume, btn_replay_stop
        ]
        btn_stop.click(
            fn=on_stop,
            inputs=[app_state],
            outputs=(
                _stop_outputs_base + [timer] + _stop_outputs_btns
                if _HAS_TIMER
                else _stop_outputs_base + _stop_outputs_btns
            ),
        )

        # ── RESET ───────────────────────────────────────────────────────

        def on_reset(app_state):
            new_state = dict(app_state)
            sid = new_state.get("session_id")
            if sid:
                backend.reset_buffer(sid)
            new_state["history"] = []
            new_state["buffer_history"] = []
            new_state["log_lines"] = []
            new_state["state"] = SessionState.WAITING_BUFFER if sid else SessionState.IDLE
            new_state["is_replay"] = False
            new_state["replay_t"] = 0
            _log(new_state, "Buffer and history reset.")
            st = new_state["state"]
            pill = _build_header_html(_state_pill(st), app_state.get("session_id") or "—", app_state.get("settings", {}).get("checkpoint_path", "(mock backend)") if isinstance(app_state, dict) else "(mock backend)")
            
            valid_md_text = "- Buffer reached: 0/6\\n- Output updated: N/A\\n- History rows: 0\\n- Export ready: No"
            
            return (
                new_state, pill,
                _history_data([]),
                "[Waiting for decoding to start…]",
                0.0, "Buffer: 0 / 6 TR  ⏳ Waiting…",
                _log_text(new_state),
                gr.update(value=None), gr.update(value=None), gr.update(value=None),
                '<div class="mq-provenance"><span>Run: —</span><span>ckpt: —</span><span>Dataset: —</span><span>Seed: 42</span></div>',
                *_btn_states(st),
                gr.update(interactive=True), gr.update(interactive=False), gr.update(interactive=False), gr.update(interactive=False),
                "0 / 0", "IDLE", valid_md_text, "—", "—"
            )

        btn_reset.click(
            fn=on_reset,
            inputs=[app_state],
            outputs=[app_state, status_html,
                     history_df, decoded_text_box,
                     buffer_lbl, run_log_box,
                     latency_plot, buffer_plot, confidence_plot, provenance_strip,
                     btn_start, btn_pause, btn_resume, btn_stop, btn_reset,
                     btn_replay_start, btn_replay_pause, btn_replay_resume, btn_replay_stop,
                     replay_pos_disp, replay_state_disp, validation_md, replay_output_time, replay_output_preview],
        )

        # ── APPLY PROMPT ────────────────────────────────────────────────

        def on_apply_prompt(app_state, prompt):
            new_state = dict(app_state)
            sid = new_state.get("session_id")
            if sid and new_state["state"] not in (SessionState.IDLE, SessionState.STOPPED):
                backend.update_prompt(sid, prompt)
                _log(new_state, f"Prompt updated: '{prompt[:60]}…'")
            else:
                _log(new_state, "Prompt queued (takes effect on next start).")
            return new_state, _log_text(new_state)

        btn_apply_prompt.click(
            fn=on_apply_prompt,
            inputs=[app_state, prompt_box],
            outputs=[app_state, run_log_box],
        )

        # ── PIN OUTPUT ──────────────────────────────────────────────────

        def on_pin(app_state, current_text):
            new_state = dict(app_state)
            new_state["pinned_text"] = current_text
            _log(new_state, "Output pinned.")
            return new_state, gr.update(value=current_text, visible=True), _log_text(new_state)

        btn_pin.click(
            fn=on_pin,
            inputs=[app_state, decoded_text_box],
            outputs=[app_state, pinned_box, run_log_box],
        )

        # ── COPY (JS clipboard, no server round-trip) ────────────────────
        btn_copy.click(
            fn=None,
            inputs=[decoded_text_box],
            outputs=[],
            js=(
                "(text) => {"
                "  navigator.clipboard && navigator.clipboard.writeText(text);"
                "  return [];"
                "}"
            ),
        )

        # ── TASK CHANGES prompt label hint ──────────────────────────────
        def on_task_change(task):
            if task == "QA":
                return gr.update(label="Question (for QA task)")
            return gr.update(label="Instruction (optional)")

        task_dd.change(fn=on_task_change, inputs=[task_dd], outputs=[prompt_box])

        # ── EXPORT ──────────────────────────────────────────────────────

        def on_export(app_state):
            sid = app_state.get("session_id")
            if not sid:
                return app_state, gr.update(visible=False), "No session to export."
            try:
                run_data = backend.export_run(sid)
                run_data["settings"] = app_state.get("settings", {})
                path = _save_export(run_data)
                _log(app_state, f"Exported run to: {path}")
                return (
                    app_state,
                    gr.update(value=path, visible=True, label="Download JSON"),
                    f"Saved → {os.path.relpath(path)}",
                )
            except Exception as exc:
                _log(app_state, f"Export error: {exc}")
                return app_state, gr.update(visible=False), f"Export failed: {exc}"

        btn_export.click(
            fn=on_export,
            inputs=[app_state],
            outputs=[app_state, export_file, export_status_lbl],
        )

        # ==================================================================
        # REPLAY & DEMO CALLBACS
        # ==================================================================
        
        def on_preset_change(preset_name):
            d = DEMO_PRESETS.get(preset_name, list(DEMO_PRESETS.values())[0])
            return f"**Notes:** {d.get('notes', '')}", d.get("prompt", "")
            
        preset_dd.change(fn=on_preset_change, inputs=[preset_dd], outputs=[preset_desc_md, preset_prompt_disp])

        def on_send_prompt(app_state, prompt_val):
            new_state = dict(app_state)
            if "config" not in new_state:
                new_state["config"] = {}
            new_state["config"]["prompt"] = prompt_val
            _log(new_state, f"Prompt sent to Page 1: '{prompt_val[:60]}…'")
            return new_state, prompt_val, _log_text(new_state)

        btn_send_prompt.click(
            fn=on_send_prompt,
            inputs=[app_state, preset_prompt_disp],
            outputs=[app_state, prompt_box, run_log_box]
        )
        
        def on_load_preset(app_state, preset_name):
            p = DEMO_PRESETS.get(preset_name, list(DEMO_PRESETS.values())[0])
            new_state = dict(app_state)
            
            # update app_state["replay"]
            new_state["replay"] = {
                "preset_name": preset_name,
                "preset_notes": p.get("notes", "")
            }
            # update app_state["config"]
            new_state["config"] = {
                "subject": p["subject"],
                "roi": p["roi"],
                "task": p["task"],
                "window_length": p["window_len_s"],
                "delta": p["time_shift_s"],
                "explainability": p["enable_explainability"],
                "prompt": p["prompt"]
            }
            
            _log(new_state, f"Preset loaded: {preset_name} ({p['subject']}, {p['roi']}, window={p['window_len_s']}s, delta={p['time_shift_s']})")
            
            return (
                new_state,
                _log_text(new_state),
                p["subject"], p["roi"], p["task"],
                p["window_len_s"], p["time_shift_s"],
                p["prompt"], p["enable_explainability"],
                preset_name
            )
            
        btn_load_preset.click(
            fn=on_load_preset,
            inputs=[app_state, preset_dd],
            outputs=[
                app_state,
                run_log_box,
                subject_dd, roi_dd, task_dd,
                window_len_sl, time_shift_sl,
                prompt_box, enable_xai_chk,
                replay_preset_disp
            ]
        )
        
        def on_replay_start(app_state, source, subject, roi, task, window_len, time_shift, enable_xai, prompt, safe_mode, sample_id, seed, preset_name):
            config = _build_config(source, subject, roi, task, window_len, time_shift, enable_xai, prompt, safe_mode)
            new_state = dict(app_state)
            
            try:
                sid = backend.create_session(config, backend_mode=new_state["settings"]["backend_mode"], api_url=new_state["settings"]["api_base_url"])
                new_state["session_id"] = sid
                new_state["state"] = SessionState.WAITING_BUFFER
                new_state["history"] = []
                new_state["buffer_history"] = []
                new_state["log_lines"] = []
                new_state["errors"] = []
                new_state["run_start_ts"] = time.time()
                
                # Replay specific state
                new_state["is_replay"] = True
                new_state["replay_t"] = 0
                new_state["replay_sample"] = backend.load_demo_sample(sample_id, seed)
                new_state["replay_metadata"] = {
                    "preset": preset_name,
                    "sample_id": sample_id,
                    "seed": seed
                }
                backend.set_replay_metadata(sid, new_state["replay_metadata"])
                
                _log(new_state, f"Replay Session {sid} created using preset {preset_name}.")
            except Exception as exc:
                new_state["state"] = SessionState.ERROR
                new_state["errors"].append(str(exc))
                _log(new_state, f"ERROR starting replay session: {exc}")

            valid_md_text = "- Buffer reached: 0/6\n- Output updated: N/A\n- History rows: 0\n- Export ready: No"

            base_res = [
                new_state, _state_pill(new_state["state"]), new_state.get("session_id") or "—",
                "Buffer: 0 / 6 TR  ⏳ Waiting…", _log_text(new_state), sample_id, "0 / 100", "RUNNING", valid_md_text, "—", "—"
            ]
            
            st = new_state["state"]
            
            if _HAS_TIMER:
                return tuple(base_res + [gr.update(active=True), *_btn_states(st), 
                                  gr.update(interactive=False), gr.update(interactive=False), 
                                  gr.update(interactive=True), gr.update(interactive=False), gr.update(interactive=True)])
            return tuple(base_res + [*_btn_states(st), gr.update(interactive=False), 
                              gr.update(interactive=False), gr.update(interactive=True), gr.update(interactive=False), gr.update(interactive=True)])


        _rs_outputs_base = [app_state, status_html, session_id_disp, buffer_lbl, run_log_box, replay_sample_disp, replay_pos_disp, replay_state_disp, validation_md, replay_output_time, replay_output_preview]
        
        def on_replay_pause(app_state):
            new_state = dict(app_state)
            sid = new_state.get("session_id")
            if sid:
                backend.pause_session(sid)
                new_state["state"] = SessionState.PAUSED
                _log(new_state, "Replay paused.")
            st = new_state["state"]
            return (new_state, _state_pill(st), _log_text(new_state), st.value,
                    *_btn_states(st), gr.update(interactive=False), gr.update(interactive=False), gr.update(interactive=True))

        def on_replay_resume(app_state):
            new_state = dict(app_state)
            sid = new_state.get("session_id")
            if sid:
                backend.resume_session(sid)
                new_state["state"] = SessionState.RUNNING
                _log(new_state, "Replay resumed.")
            st = new_state["state"]
            return (new_state, _state_pill(st), _log_text(new_state), st.value,
                    *_btn_states(st), gr.update(interactive=False), gr.update(interactive=True), gr.update(interactive=False))

        def on_replay_stop(app_state):
            new_state, pill, log_txt, *rest = on_stop(app_state)
            st = new_state.get("state", SessionState.STOPPED)
            # Find timer element if it exists in the output list.
            if _HAS_TIMER:
                rest_btns = rest[1:] # skip the timer
                timer_upd = rest[0]
                return tuple([new_state, pill, log_txt, st.value, timer_upd] + list(rest_btns))
            return tuple([new_state, pill, log_txt, st.value] + list(rest))

        _rs_outputs_btns = [btn_start, btn_pause, btn_resume, btn_stop, btn_reset, btn_export, btn_replay_start, btn_replay_pause, btn_replay_resume, btn_replay_stop]
        
        btn_replay_start.click(
            fn=on_replay_start,
            inputs=[app_state, replay_src_rad, subject_dd, roi_dd, task_dd,
                    window_len_sl, time_shift_sl, enable_xai_chk,
                    prompt_box, safe_mode_chk, sample_id_dd, replay_seed_num, preset_dd],
            outputs=(_rs_outputs_base + [timer] + _rs_outputs_btns if _HAS_TIMER else _rs_outputs_base + _rs_outputs_btns)
        )
        
        btn_replay_pause.click(fn=on_replay_pause, inputs=[app_state], outputs=[app_state, status_html, run_log_box, replay_state_disp, btn_start, btn_pause, btn_resume, btn_stop, btn_reset, btn_replay_start, btn_replay_pause, btn_replay_resume])
        btn_replay_resume.click(fn=on_replay_resume, inputs=[app_state], outputs=[app_state, status_html, run_log_box, replay_state_disp, btn_start, btn_pause, btn_resume, btn_stop, btn_reset, btn_replay_start, btn_replay_pause, btn_replay_resume])
        btn_replay_stop.click(fn=on_replay_stop, inputs=[app_state], outputs=([app_state, status_html, run_log_box, replay_state_disp] + [timer] + _stop_outputs_btns if _HAS_TIMER else [app_state, status_html, run_log_box, replay_state_disp] + _stop_outputs_btns))

        # ==================================================================
        # EXPLAINABILITY STUDIO CALLBACKS
        # ==================================================================
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import io
        from PIL import Image

        def _plot_to_pil(regions):
            if not regions:
                fig, ax = plt.subplots(figsize=(6, 4))
                fig.patch.set_facecolor('none')
                ax.set_facecolor('none')
                ax.text(0.5, 0.5, "No Data", ha="center", va="center", color="#D6D2C4")
                plt.axis('off')
            else:
                fig, ax = plt.subplots(figsize=(6, 4))
                fig.patch.set_facecolor('none')
                ax.set_facecolor('none')
                names = [r["region"] for r in reversed(regions)]
                scores = [r["score"] for r in reversed(regions)]
                ax.barh(names, scores, color="#A6192E")
                ax.set_xlabel("Score", color="#D6D2C4")
                ax.set_title("Top Regions", color="#D6D2C4")
                ax.tick_params(colors="#D6D2C4")
                for spine in ax.spines.values():
                    spine.set_color("rgba(255, 255, 255, 0.08)")
                plt.tight_layout()
            
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=100, transparent=True)
            buf.seek(0)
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

            # build table rows
            df_rows = []
            for i, h in enumerate(reversed(hist)):
                ts = _fmt_ts(h["ts"])
                snip = h["text"][:45] + ("…" if len(h["text"]) > 45 else "")
                c_str = f"{int(h['confidence']*100)}%"
                df_rows.append([ts, snip, c_str])
            
            # handle index choice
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
            
            # region table
            reg_rows = []
            tot_score = sum(r["score"] for r in regions)
            for i, r in enumerate(regions):
                pct = f"{(r['score']/tot_score)*100:.1f}%" if tot_score > 0 else "0%"
                reg_rows.append([i+1, r["region"], f"{r['score']:.3f}", pct])
                
            plot_img = _plot_to_pil(regions[:10])
            
            # bullets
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

        btn_exp_refresh.click(
            fn=lambda s, i, n: _update_exp_tab(s, i, n),
            inputs=[app_state, exp_history_dd, exp_presenter_notes],
            outputs=[exp_header_info, exp_history_dd, exp_history_df, exp_selected_text, exp_regions_df, exp_regions_plot, exp_auto_bullets, exp_export_status, btn_exp_export_json, btn_exp_export_png]
        )
        
        btn_exp_latest.click(
            fn=lambda s, n: _update_exp_tab(s, "Latest", n),
            inputs=[app_state, exp_presenter_notes],
            outputs=[exp_header_info, exp_history_dd, exp_history_df, exp_selected_text, exp_regions_df, exp_regions_plot, exp_auto_bullets, exp_export_status, btn_exp_export_json, btn_exp_export_png]
        )
        
        exp_history_dd.change(
            fn=lambda s, i, n: _update_exp_tab(s, i, n),
            inputs=[app_state, exp_history_dd, exp_presenter_notes],
            outputs=[exp_header_info, exp_history_dd, exp_history_df, exp_selected_text, exp_regions_df, exp_regions_plot, exp_auto_bullets, exp_export_status, btn_exp_export_json, btn_exp_export_png]
        )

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
                "settings": new_state.get("settings", {}),
                "timestamp": time.time(),
                "presenter_notes": notes
            }
            
            os.makedirs(_EXPORT_DIR, exist_ok=True)
            path = os.path.join(_EXPORT_DIR, f"{sid}_explain_{idx}.json")
            with open(path, "w") as f:
                json.dump(export_data, f, indent=2, default=str)
                
            return gr.update(value=path, visible=True, label="Download JSON"), f"Saved JSON → {os.path.relpath(path)}"

        btn_exp_export_json.click(
            fn=on_exp_export_json,
            inputs=[app_state, exp_history_dd, exp_presenter_notes],
            outputs=[exp_export_file_json, exp_export_status]
        )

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
            img.save(path)
            
            return gr.update(value=path, visible=True, label="Download PNG"), f"Saved PNG → {os.path.relpath(path)}"

        btn_exp_export_png.click(
            fn=on_exp_export_png,
            inputs=[app_state, exp_history_dd],
            outputs=[exp_export_file_png, exp_export_status]
        )

        # ==================================================================
        # PERIODIC TICK (gr.Timer)
        # ==================================================================

        def on_tick(app_state, replay_speed, replay_step, warmup_chk):
            """Called every 0.5 s. Polls backend status and optionally decodes. Handles replay if is_replay is true."""
            new_state = dict(app_state)
            sid  = new_state.get("session_id")
            cur  = new_state.get("state", SessionState.IDLE)
            
            is_replay = new_state.get("is_replay", False)

            # Nothing to do when idle / stopped
            if not sid or cur in (SessionState.IDLE, SessionState.STOPPED,
                                  SessionState.ERROR):
                
                # Quick validation read
                hist_len = len(new_state.get("history", []))
                
                if cur == SessionState.STOPPED and hist_len > 0:
                    export_status = "Yes"
                elif cur in (SessionState.RUNNING, SessionState.PAUSED):
                    export_status = "No (Stop session to enable export)"
                else:
                    export_status = "No"
                    
                valid_str = f"- Buffer reached: {'6/6' if hist_len > 0 else '0/6'}\n- Output updated: {'Yes' if hist_len > 0 else 'N/A'}\n- History rows: {hist_len}\n- Export ready: {export_status}"
                
                return (
                    new_state,
                    _state_pill(cur), _now_str(), new_state.get("session_id") or "—",
                    "— ms", "— /s", "—", "N/A",
                    gr.update(), gr.update(),
                    gr.update(), gr.update(),
                    gr.update(), gr.update(),
                    gr.update(),
                    gr.update(),
                    _log_text(new_state),
                    gr.update(visible=False, value='<div id="error-banner"></div>'),
                    gr.update(), gr.update(), valid_str, gr.update(), gr.update()
                )

            latest: Optional[DecodeResult] = None
            
            if is_replay:
                if cur == SessionState.PAUSED:
                    status = backend.get_status(sid)
                else:    
                    # Apply replay logic
                    sample = new_state.get("replay_sample", {"length_tr": 100})
                    t = new_state.get("replay_t", 0)
                    
                    if cur == SessionState.WAITING_BUFFER and warmup_chk:
                        step_to_take = 6 # simulate immediate buffer fill
                    else:
                        step_to_take = int(replay_step * replay_speed)
                        if step_to_take < 1: step_to_take = 1 # at least 1 per tick to advance slowly
                        
                    new_t, latest = backend.replay_tick(sid, sample, t, step_to_take)
                    new_state["replay_t"] = new_t
                    
                    if latest:
                        new_state["history"].append({
                            "ts":         latest.timestamp,
                            "text":       latest.text,
                            "confidence": latest.confidence,
                            "latency_ms": latest.latency_ms,
                            "regions_topk": getattr(latest, "regions_topk", []),
                        })
                        _log(new_state,
                             f"Replay Decoded [{int(latest.confidence*100)}%]: {latest.text[:60]}…")
                             
                    if new_t >= sample.get("length_tr", 100):
                        _log(new_state, "Replay tracking reached end of sample.")
                        
                    status = backend.get_status(sid)
                    new_state["state"] = status.state
            else:
                # Normal Live Poll status
                try:
                    status = backend.get_status(sid)
                    new_state["state"] = status.state
                except Exception as exc:
                    new_state["state"] = SessionState.ERROR
                    new_state["errors"].append(str(exc))
                    _log(new_state, f"Status poll error: {exc}")
                    status = StatusResult(state=SessionState.ERROR, error_msg=str(exc))

                # Attempt decode if RUNNING
                if new_state["state"] == SessionState.RUNNING:
                    now = time.time()
                    decode_int = new_state.get("settings", {}).get("decode_interval_s", 0.5)
                    max_dec = new_state.get("settings", {}).get("max_decodes_per_min", 120)
                    min_interval = max(decode_int, 60.0 / max(max_dec, 1))
                    
                    if now - new_state.get("last_decode_ts", 0) >= min_interval:
                        try:
                            latest = backend.decode_once(sid)
                            new_state["last_decode_ts"] = now
                            new_state["history"].append({
                                "ts":         latest.timestamp,
                                "text":       latest.text,
                                "confidence": latest.confidence,
                                "latency_ms": latest.latency_ms,
                                "regions_topk": getattr(latest, "regions_topk", []),
                            })
                            _log(new_state,
                                 f"Decoded [{int(latest.confidence*100)}%]: {latest.text[:60]}…")
                        except Exception as exc:
                            new_state["state"] = SessionState.ERROR
                            new_state["errors"].append(str(exc))
                            _log(new_state, f"Decode error: {exc}")

            # Build all display updates
            (pill, ts_str, sid_val,
             lat_str, thr_str, q_str, gpu_str,
             buf_ratio, buf_label,
             decoded_val, history_val,
             conf_html_val, conf_src_val,
             regions_val,
             log_val,
             err_update,
             df_lat, df_buf, df_conf) = _update_all_displays(new_state, status, latest)
             
            # Update replay positions
            replay_pos = f"{new_state.get('replay_t', 0)} / {new_state.get('replay_sample', {}).get('length_tr', 100)}" if is_replay else "0 / 0"
            replay_st_val = cur.value if is_replay else "IDLE"
            
            # Update validation
            hist_len = len(new_state.get("history", []))
            if cur == SessionState.STOPPED and hist_len > 0:
                export_status = "Yes"
            elif cur in (SessionState.RUNNING, SessionState.PAUSED):
                export_status = "No (Stop session to enable export)"
            else:
                export_status = "No"
                
            valid_str = f"- Buffer reached: {status.buffer_k}/{status.buffer_N}\n- Output updated: {'Yes' if latest else 'Wait'}\n- History rows: {hist_len}\n- Export ready: {export_status}"

            # Update Preview card
            preview_ts_val = "—"
            preview_txt_val = "—"
            if hist_len > 0:
                last_hist = new_state["history"][-1]
                preview_ts_val = _fmt_ts(last_hist["ts"])
                preview_txt_val = last_hist["text"][:120] + ("…" if len(last_hist["text"]) > 120 else "")

            # Update provenance strip
            conf = new_state.get("config", {})
            subject_val = conf.get("subject", "S1")
            dataset_val = f"NSD ({subject_val})" if "nsd" in conf.get("roi", "").lower() else f"Dataset: {subject_val}"
            prov_html = f'''<div class="mq-provenance"><span>Run: {sid_val[:8]}</span><span>ckpt: {conf.get("checkpoint_path", "Mock") or "Mock"}</span><span>{dataset_val}</span><span>Params: w={conf.get("window_len_s", 8)}</span><span>Seed: 42</span></div>'''
            
            return (
                new_state,
                pill, ts_str, sid_val,
                lat_str, thr_str, q_str, gpu_str,
                buf_ratio, buf_label,
                decoded_val, history_val,
                conf_html_val, conf_src_val,
                regions_val,
                log_val,
                err_update,
                df_lat, df_buf, df_conf,
                prov_html,
                replay_pos, replay_st_val, valid_str,
                preview_ts_val, preview_txt_val
            )

        _tick_outputs = [
            app_state,
            status_html, last_update_ts, session_id_disp,
            latency_lbl, throughput_lbl, queue_lbl, gpu_mem_lbl,
            buffer_lbl,
            decoded_text_box, history_df,
            confidence_lbl, conf_source_lbl,
            regions_md,
            run_log_box,
            error_banner,
            latency_plot, buffer_plot, confidence_plot,
            provenance_strip,
            replay_pos_disp, replay_state_disp, validation_md,
            replay_output_time, replay_output_preview
        ]

        def on_replay_step(app_state, replay_speed, replay_step, warmup_chk):
            new_state = dict(app_state)
            if new_state.get("state") == SessionState.PAUSED:
                # temporally resume, step, then pause
                new_state["state"] = SessionState.RUNNING
                new_state, pill, ts_str, sid_val, lat_str, thr_str, q_str, gpu_str, buf_ratio, buf_label, decoded_val, history_val, conf_html_val, conf_src_val, regions_val, log_val, err_update, replay_pos, replay_st_val, valid_str = on_tick(new_state, replay_speed, replay_step, warmup_chk)
                new_state["state"] = SessionState.PAUSED
                pill = _state_pill(SessionState.PAUSED)
                replay_st_val = SessionState.PAUSED.value
                return new_state, pill, ts_str, sid_val, lat_str, thr_str, q_str, gpu_str, buf_ratio, buf_label, decoded_val, history_val, conf_html_val, conf_src_val, regions_val, log_val, err_update, replay_pos, replay_st_val, valid_str
            return on_tick(new_state, replay_speed, replay_step, warmup_chk)

        btn_replay_step.click(fn=on_replay_step, inputs=[app_state, replay_speed_rad, replay_step_sl, replay_warmup_chk], outputs=_tick_outputs)

        if _HAS_TIMER:
            timer.tick(fn=on_tick, inputs=[app_state, replay_speed_rad, replay_step_sl, replay_warmup_chk], outputs=_tick_outputs)
        else:
            # Gradio 3.x: every= on the hidden trigger component
            _tick_trigger.change(
                fn=on_tick,
                inputs=[app_state, replay_speed_rad, replay_step_sl, replay_warmup_chk],
                outputs=_tick_outputs,
                every=0.5,
            )

        # ── TAB 4: Runs & Artifacts Handlers ────────────────────────────
        def _refresh_runs(app_stat, search_txt, max_runs):
            runs = list_runs(_EXPORT_DIR)
            if search_txt:
                q = search_txt.lower()
                runs = [r for r in runs if q in r.run_id.lower() or q in r.task.lower() or q in r.subject.lower()]
            
            runs = runs[:int(max_runs)]
            rows = [[r.time, r.run_id[:8], r.task, r.subject, r.mode] for r in runs]
            new_state = dict(app_stat)
            new_state["cached_runs"] = runs
            return new_state, gr.update(value=rows)

        run_refresh_btn.click(
            fn=_refresh_runs,
            inputs=[app_state, run_search, run_max_runs],
            outputs=[app_state, run_list_df]
        )
        run_search.submit(
            fn=_refresh_runs,
            inputs=[app_state, run_search, run_max_runs],
            outputs=[app_state, run_list_df]
        )
        
        run_max_runs.change(
            fn=_refresh_runs,
            inputs=[app_state, run_search, run_max_runs],
            outputs=[app_state, run_list_df]
        )

        def _select_run(app_stat, evt: gr.SelectData):
            row_idx = evt.index[0]
            runs = app_stat.get("cached_runs", [])
            
            # Default empty updates
            empty_updates = (app_stat, "", {}, [], gr.update(value=None), gr.update(interactive=False), "", gr.update(interactive=False), "", gr.update(visible=False), gr.update(visible=False))
            
            if row_idx >= len(runs):
                return empty_updates
            
            run_id = runs[row_idx].run_id
            data = load_run(run_id, _EXPORT_DIR)
            if not data:
                return empty_updates[:-3] + ("Failed to load run data.", gr.update(visible=False), gr.update(visible=False))
            
            # Config
            config = data.get("session_config", {})
            metrics = data.get("latency_summary", {})
            meta = {
                "checkpoint": config.get("checkpoint_path", ""),
                "task": config.get("task", ""),
                "subject": config.get("subject", ""),
                "roi": config.get("roi", ""),
                "window": config.get("window_len_s", ""),
                "prompt": config.get("prompt", ""),
            }
            if config.get("sample_id"):
                meta["sample_id"] = config["sample_id"]
            if metrics:
                meta["latency_p50"] = metrics.get("p50_ms", 0)
                meta["latency_p95"] = metrics.get("p95_ms", 0)
                
            # History
            raw_hist = data.get("outputs_history", [])
            hist_rows = []
            for h in raw_hist[-5:]:
                hist_rows.append([
                    _fmt_ts(h.get("timestamp", 0)),
                    h.get("text", ""),
                    f"{h.get('confidence', 0):.2f}",
                    f"{h.get('latency_ms', 0):.0f}"
                ])
                
            # Artifacts
            artifacts = list_artifacts(run_id, _EXPORT_DIR)
            
            # Notes
            notes_str = load_notes(run_id, _EXPORT_DIR)
            
            # Store selected run in state
            new_state = dict(app_stat)
            new_state["selected_run_id"] = run_id
            
            return new_state, run_id, meta, hist_rows, gr.update(value=artifacts), gr.update(interactive=True), notes_str, gr.update(interactive=True), f"Loaded {run_id[:8]}", gr.update(visible=False), gr.update(visible=False)

        run_list_df.select(
            fn=_select_run,
            inputs=[app_state],
            outputs=[app_state, run_full_id_box, run_meta_json, run_history_df, run_artifacts_file, run_bundle_btn, run_notes_box, run_notes_save_btn, run_notes_status, run_bundle_path, run_bundle_helper]
        )

        def _create_bundle(app_stat):
            run_id = app_stat.get("selected_run_id")
            if not run_id:
                return gr.update(visible=False), gr.update(visible=False), gr.update(visible=False)
            zip_path = create_bundle(run_id, _EXPORT_DIR)
            if zip_path:
                helper_html = f"<div style='font-size: 0.9em; color: #666; margin-top: 5px; padding: 4px; background: #f1f5f9; border-radius: 4px;'>To inspect: <code>unzip -l {zip_path}</code></div>"
                return gr.update(value=zip_path, visible=True), gr.update(value=zip_path, visible=True), gr.update(value=helper_html, visible=True)
            return gr.update(visible=False), gr.update(visible=False), gr.update(visible=False)

        run_bundle_btn.click(
            fn=_create_bundle,
            inputs=[app_state],
            outputs=[run_bundle_file, run_bundle_path, run_bundle_helper]
        )

        def _save_run_notes(app_stat, notes_txt):
            run_id = app_stat.get("selected_run_id")
            if not run_id:
                return "No run selected."
            success = save_notes(run_id, notes_txt, _EXPORT_DIR)
            return "Notes saved successfully." if success else "Failed to save notes."
            
        run_notes_save_btn.click(
            fn=_save_run_notes,
            inputs=[app_state, run_notes_box],
            outputs=[run_notes_status]
        )

        demo.load(
            fn=_refresh_runs,
            inputs=[app_state, run_search, run_max_runs],
            outputs=[app_state, run_list_df]
        )

        # ==================================================================
        # SETTINGS / ADMIN CALLBACKS
        # ==================================================================
        
        def on_apply_backend(app_state, mode):
            new_state = ui_settings.apply_backend_mode(app_state, mode)
            return new_state, _log_text(new_state)
            
        set_backend_btn.click(
            fn=on_apply_backend,
            inputs=[app_state, set_backend_rad],
            outputs=[app_state, run_log_box]
        )
        
        def on_apply_api(app_state, url, timeout):
            new_state = ui_settings.apply_api_settings(app_state, url, timeout)
            return new_state, _log_text(new_state)
            
        set_api_apply_btn.click(
            fn=on_apply_api,
            inputs=[app_state, set_api_url_txt, set_api_timeout_num],
            outputs=[app_state, run_log_box]
        )
        
        def on_test_api(url, timeout):
            res = ui_settings.test_api_connection(url, timeout)
            return gr.update(value=res, visible=True)
            
        set_api_test_btn.click(
            fn=on_test_api,
            inputs=[set_api_url_txt, set_api_timeout_num],
            outputs=[set_api_status_txt]
        )
        
        def on_apply_checkpoint(app_state, dd_val, override_val, tag_val):
            new_state = ui_settings.apply_checkpoint(app_state, dd_val, override_val, tag_val)
            header_disp = new_state["settings"]["checkpoint_path"] or "(mock backend)"
            return new_state, _log_text(new_state), header_disp
            
        set_ckpt_apply_btn.click(
            fn=on_apply_checkpoint,
            inputs=[app_state, set_ckpt_dd, set_ckpt_override_txt, set_ckpt_tag_txt],
            outputs=[app_state, run_log_box, model_ver_disp]
        )
        
        def on_apply_safety(app_state, safe_mode, decode_int, max_decodes):
            new_state = ui_settings.apply_safety_settings(app_state, safe_mode, decode_int, max_decodes)
            return new_state, _log_text(new_state)
            
        set_safety_apply_btn.click(
            fn=on_apply_safety,
            inputs=[app_state, set_safe_mode_chk, set_decode_int_sl, set_max_decodes_sl],
            outputs=[app_state, run_log_box]
        )
        
        def on_health_check(app_state):
            stats = ui_settings.get_health_diagnostics(app_state)
            return stats
            
        set_health_run_btn.click(
            fn=on_health_check,
            inputs=[app_state],
            outputs=[set_health_json]
        )
        
        def on_latest_logs(app_state):
            return gr.update(value=_log_text(app_state), visible=True)
            
        set_latest_logs_btn.click(
            fn=on_latest_logs,
            inputs=[app_state],
            outputs=[set_health_logs_txt]
        )
        
        def on_apply_logging(app_state, level, verbose):
            new_state = ui_settings.apply_logging(app_state, level, verbose)
            # Update root logger if needed
            logger.setLevel(getattr(logging, level, logging.INFO))
            return new_state, _log_text(new_state)
            
        set_log_apply_btn.click(
            fn=on_apply_logging,
            inputs=[app_state, set_log_level_dd, set_log_verbose_chk],
            outputs=[app_state, run_log_box]
        )
        
        def on_snapshot(app_state):
            path = ui_settings.export_env_snapshot(app_state)
            return gr.update(value=path, visible=True), f"Exported to {os.path.basename(path)}"
            
        set_snapshot_btn.click(
            fn=on_snapshot,
            inputs=[app_state],
            outputs=[set_snapshot_file, set_snapshot_status]
        )
        
    return demo


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="MindLLM Live Real-Time Decode Dashboard"
    )
    parser.add_argument(
        "--checkpoint", default="checkpoints/mindllm-base.ckpt",
        help="Path to MindLLM checkpoint (.ckpt); used to mark model version in header.",
    )
    parser.add_argument(
        "--subject", type=int, default=1,
        help="Default NSD subject ID (1–8).",
    )
    parser.add_argument("--port",  type=int, default=int(os.environ.get("UI_SERVER_PORT", 7860)))
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    server_name = os.environ.get("UI_SERVER_NAME", "0.0.0.0")
    server_port = args.port

    backend = get_backend()
    logger.info(f"Backend: {type(backend).__name__}")

    ckpt_label = (
        os.path.basename(args.checkpoint)
        if os.path.exists(args.checkpoint)
        else f"{os.path.basename(args.checkpoint)} (not found)"
    )

    demo = create_demo(backend=backend, checkpoint_path=ckpt_label)
    demo.queue(
        default_concurrency_limit=1,
        max_size=32,
    )
    demo.launch(
        server_name=server_name,
        server_port=server_port,
        share=args.share,
        show_error=True,
    )


if __name__ == "__main__":
    main()
