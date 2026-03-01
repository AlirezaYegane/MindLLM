"""
ui_backend.py — MindLLM Real-Time UI Backend Contract
=======================================================

Provides a clean interface between the Gradio UI (app.py) and the actual
decoding pipeline.  Two implementations are included:

  MockBackend   — always available; simulates buffer fill + dummy decoding.
                  Used for demos without a live pipeline.
  APIBackend    — thin HTTP wrapper; activated when the environment variable
                  UI_API_BASE_URL is set.

Usage (UI should call get_backend() once at startup):
    backend = get_backend()
    sid     = backend.create_session(config)
    status  = backend.get_status(sid)
    result  = backend.decode_once(sid)
    ...
    run_data = backend.export_run(sid)
"""

from __future__ import annotations

import os
import random
import time
import uuid
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Dict, List, Optional, Any, Tuple

# ---------------------------------------------------------------------------
# Demo Presets
# ---------------------------------------------------------------------------

DEMO_PRESETS = {
    "Caption — Simple Scene": {
        "subject": "S1", "roi": "whole", "task": "Caption",
        "window_len_s": 8.0, "time_shift_s": 0.0,
        "prompt": "Please describe the fMRI as simply as possible.",
        "enable_explainability": True,
        "notes": "Stable outputs mapping visual representations into short generic descriptors."
    },
    "QA — Short Answer": {
        "subject": "S2", "roi": "nsdgeneral", "task": "QA",
        "window_len_s": 8.0, "time_shift_s": 2.0,
        "prompt": "What scene is being perceived?",
        "enable_explainability": True,
        "notes": "Responds directly to the prompt with a short noun phrase."
    },
    "Memory — Recall Detail": {
        "subject": "S3", "roi": "whole", "task": "Memory",
        "window_len_s": 12.0, "time_shift_s": -2.0,
        "prompt": "Recall the specific objects present in the trial.",
        "enable_explainability": True,
        "notes": "Longer integration window extracting higher-order semantic details."
    },
    "Reasoning — Multi-step": {
        "subject": "S4", "roi": "whole", "task": "Reasoning",
        "window_len_s": 16.0, "time_shift_s": 0.0,
        "prompt": "Explain the relationship between the objects in the scene.",
        "enable_explainability": False,
        "notes": "Slowest updating rate, outputs full sentences tracking multi-step logic."
    },
    "Stress Test — High Latency": {
        "subject": "S1", "roi": "whole", "task": "Caption",
        "window_len_s": 4.0, "time_shift_s": 0.0,
        "prompt": "Describe.",
        "enable_explainability": True,
        "notes": "(Mock only) Simulates high GPU contention, dropping frames occasionally."
    },
}

class SessionState(str, Enum):
    """Linear state machine for a decoding session."""
    IDLE            = "IDLE"
    SETUP           = "SETUP"
    WAITING_BUFFER  = "WAITING_BUFFER"
    RUNNING         = "RUNNING"
    PAUSED          = "PAUSED"
    STOPPED         = "STOPPED"
    ERROR           = "ERROR"


@dataclass
class SessionConfig:
    """All user-configurable session parameters."""
    source: str = "Replay Demo"          # "Live Stream" | "Replay Demo" | "File Upload"
    subject: str = "S1"                  # "S1" … "S8" or free text
    roi: str = "whole"                   # "whole" | "nsdgeneral" | "custom"
    task: str = "Caption"                # "Caption" | "QA" | "Memory" | "Reasoning"
    window_len_s: float = 8.0            # TR window length in seconds
    time_shift_s: float = 0.0            # hemodynamic shift offset
    enable_explainability: bool = True   # enable lightweight XAI summary
    prompt: str = "Please describe the fMRI as simply as possible."
    safe_mode: bool = False              # reduces GPU load
    checkpoint_path: str = ""
    checkpoint_tag: str = ""
    is_finetuned: bool = False


@dataclass
class HealthMetrics:
    """System health snapshot returned by get_status()."""
    latency_ms: float = 0.0
    latency_p50_ms: float = 0.0
    latency_p95_ms: float = 0.0
    throughput_hz: float = 0.0          # successful decodes per second
    queue_depth: int = 0
    gpu_mem_gb: Optional[float] = None  # None → not available
    cpu_pct: Optional[float] = None


@dataclass
class StatusResult:
    """Snapshot of the current session returned on every poll tick."""
    state: SessionState = SessionState.IDLE
    buffer_k: int = 0                   # TRs currently in buffer
    buffer_N: int = 6                   # TRs required before decode starts
    last_ts: float = 0.0               # Unix timestamp of last update
    health: HealthMetrics = field(default_factory=HealthMetrics)
    error_msg: str = ""


@dataclass
class DecodeResult:
    """Single-shot decode output."""
    text: str = ""
    confidence: float = 0.0
    confidence_source: str = "heuristic"   # "model" | "heuristic"
    latency_ms: float = 0.0
    regions_topk: List[Dict[str, Any]] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)

    def confidence_label(self) -> str:
        pct = int(self.confidence * 100)
        return f"{pct}% ({self.confidence_source})"


# ---------------------------------------------------------------------------
# Internal session record (shared by all backends)
# ---------------------------------------------------------------------------

@dataclass
class _SessionRecord:
    session_id: str
    config: SessionConfig
    state: SessionState = SessionState.WAITING_BUFFER
    buffer_k: int = 0
    created_ts: float = field(default_factory=time.time)
    last_decode_ts: float = 0.0
    decode_history: List[Dict[str, Any]] = field(default_factory=list)
    latency_history: List[float] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    _decode_count: int = 0
    _throughput_window: List[float] = field(default_factory=list)
    replay_metadata: Optional[Dict[str, Any]] = None


# ---------------------------------------------------------------------------
# AbstractBackend (interface)
# ---------------------------------------------------------------------------

class AbstractBackend:
    """Protocol / interface for both mock and real backends."""

    def create_session(self, config: SessionConfig) -> str:
        raise NotImplementedError

    def get_status(self, session_id: str) -> StatusResult:
        raise NotImplementedError

    def decode_once(self, session_id: str) -> DecodeResult:
        raise NotImplementedError

    def pause_session(self, session_id: str) -> None:
        raise NotImplementedError

    def resume_session(self, session_id: str) -> None:
        raise NotImplementedError

    def stop_session(self, session_id: str) -> None:
        raise NotImplementedError

    def reset_buffer(self, session_id: str) -> None:
        raise NotImplementedError

    def update_prompt(self, session_id: str, prompt: str) -> None:
        raise NotImplementedError

    def export_run(self, session_id: str) -> Dict[str, Any]:
        """Export session log, optionally including replay context."""
        raise NotImplementedError

    def list_demo_samples(self) -> List[str]:
        raise NotImplementedError

    def load_demo_sample(self, sample_id: str, seed: int) -> Dict[str, Any]:
        raise NotImplementedError

    def replay_tick(self, session_id: str, sample_data: Dict, t: int, step: int) -> Tuple[int, Optional[DecodeResult]]:
        raise NotImplementedError

    def set_replay_metadata(self, session_id: str, metadata: Dict[str, Any]) -> None:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# MockBackend
# ---------------------------------------------------------------------------

# Dummy decoded sentences for the mock (visual cortex / fMRI-style outputs)
_MOCK_OUTPUTS: List[tuple[str, float]] = [
    ("a brown dog running through a grassy field", 0.92),
    ("a person riding a bicycle on a city street", 0.87),
    ("a kitchen with stainless steel appliances", 0.78),
    ("a group of people sitting at a dining table", 0.83),
    ("a cat sleeping on a couch near a window", 0.91),
    ("an airplane flying through a clear blue sky", 0.75),
    ("a red car parked on a suburban street", 0.88),
    ("a sandy beach with palm trees and crashing waves", 0.69),
    ("a laptop computer open on a wooden desk", 0.85),
    ("a person holding a colourful umbrella in the rain", 0.72),
]

_MOCK_REGIONS: List[Dict[str, Any]] = [
    {"region": "V1 (Primary Visual)", "score": 0.91},
    {"region": "PPA (Parahippocampal)", "score": 0.74},
    {"region": "FFA (Fusiform Face)", "score": 0.62},
    {"region": "LO (Lateral Occipital)", "score": 0.55},
    {"region": "PFC (Prefrontal)", "score": 0.38},
    {"region": "MT (Middle Temporal)", "score": 0.25},
    {"region": "EBA (Extrastriate Body)", "score": 0.18},
    {"region": "RSC (Retrosplenial)", "score": 0.12},
    {"region": "VWFA (Visual Word Form)", "score": 0.08},
    {"region": "STS (Superior Temporal)", "score": 0.04},
]

# Buffer required before decoding (in simulated TR poll calls)
_BUFFER_FILL_STEPS: int = 8   # each get_status call fills ~1; takes ~4 s at 2 calls/s
_BUFFER_N: int = 6            # TRs required


class MockBackend(AbstractBackend):
    """
    Fully simulated backend that requires no GPU or pipeline.

    Behaviour:
      - Buffer fills over the first ~4 seconds of polling.
      - Once buffer is full the session transitions to RUNNING.
      - decode_once() returns a rotating set of dummy sentences with jittered
        confidence and latency values.
    """

    def __init__(self) -> None:
        self._sessions: Dict[str, _SessionRecord] = {}

    # ---- helpers ----

    def _get(self, session_id: str) -> _SessionRecord:
        if session_id not in self._sessions:
            raise KeyError(f"Unknown session: {session_id}")
        return self._sessions[session_id]

    def _p50_p95(self, history: List[float]) -> tuple[float, float]:
        if not history:
            return 0.0, 0.0
        s = sorted(history)
        p50 = s[int(len(s) * 0.5)]
        p95 = s[min(int(len(s) * 0.95), len(s) - 1)]
        return p50, p95

    def _try_gpu_mem(self) -> Optional[float]:
        """Best-effort GPU memory query via nvidia-smi (no crash if absent)."""
        try:
            import subprocess
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used,memory.total",
                 "--format=csv,noheader,nounits"],
                timeout=1,
            ).decode().strip().split("\n")[0]
            used, total = [float(x) for x in out.split(",")]
            return round(used / 1024, 2)   # GB
        except Exception:
            return None

    # ---- public interface ----

    def create_session(self, config: SessionConfig) -> str:
        sid = str(uuid.uuid4())[:8]
        rec = _SessionRecord(
            session_id=sid,
            config=config,
            state=SessionState.WAITING_BUFFER,
        )
        self._sessions[sid] = rec
        return sid

    def get_status(self, session_id: str) -> StatusResult:
        rec = self._get(session_id)

        if rec.state == SessionState.WAITING_BUFFER:
            # Simulate buffer filling up each poll call
            rec.buffer_k = min(rec.buffer_k + 1, _BUFFER_N)
            if rec.buffer_k >= _BUFFER_N:
                rec.state = SessionState.RUNNING

        # Throughput: clean up window older than 10 s
        now = time.time()
        rec._throughput_window = [t for t in rec._throughput_window if now - t < 10]
        thr = len(rec._throughput_window) / 10.0

        lat = rec.latency_history[-1] if rec.latency_history else 0.0
        p50, p95 = self._p50_p95(rec.latency_history)

        return StatusResult(
            state=rec.state,
            buffer_k=rec.buffer_k,
            buffer_N=_BUFFER_N,
            last_ts=now,
            health=HealthMetrics(
                latency_ms=lat,
                latency_p50_ms=p50,
                latency_p95_ms=p95,
                throughput_hz=thr,
                queue_depth=random.randint(0, 3),
                gpu_mem_gb=self._try_gpu_mem(),
                cpu_pct=None,
            ),
            error_msg=rec.errors[-1] if rec.errors else "",
        )

    def decode_once(self, session_id: str) -> DecodeResult:
        rec = self._get(session_id)
        if rec.state not in (SessionState.RUNNING,):
            raise RuntimeError(f"Cannot decode in state {rec.state}")

        # Simulate inference latency (50–300 ms)
        lat = random.uniform(50, 300)
        if rec.config.safe_mode:
            lat *= 0.5
        time.sleep(lat / 1000.0)

        text, base_conf = _MOCK_OUTPUTS[rec._decode_count % len(_MOCK_OUTPUTS)]
        conf = float(min(max(base_conf + random.gauss(0, 0.06), 0.05), 0.99))

        # Heuristic source if output is very short
        conf_src = "model" if len(text) >= 10 else "heuristic"

        # Explainability: slightly jitter region scores
        regions = []
        if rec.config.enable_explainability and not rec.config.safe_mode:
            regions = [
                {"region": r["region"],
                 "score": round(min(max(r["score"] + random.gauss(0, 0.05), 0), 1), 3)}
                for r in _MOCK_REGIONS
            ]

        rec._decode_count += 1
        rec._throughput_window.append(time.time())
        rec.latency_history.append(lat)
        rec.last_decode_ts = time.time()

        result = DecodeResult(
            text=text,
            confidence=conf,
            confidence_source=conf_src,
            latency_ms=lat,
            regions_topk=regions,
        )

        # Store in history
        rec.decode_history.append({
            "timestamp": result.timestamp,
            "text": text,
            "confidence": conf,
            "latency_ms": lat,
            "regions_topk": regions,
        })

        return result

    def pause_session(self, session_id: str) -> None:
        rec = self._get(session_id)
        if rec.state == SessionState.RUNNING:
            rec.state = SessionState.PAUSED

    def resume_session(self, session_id: str) -> None:
        rec = self._get(session_id)
        if rec.state == SessionState.PAUSED:
            rec.state = SessionState.RUNNING

    def stop_session(self, session_id: str) -> None:
        rec = self._get(session_id)
        rec.state = SessionState.STOPPED

    def reset_buffer(self, session_id: str) -> None:
        rec = self._get(session_id)
        rec.buffer_k = 0
        rec.state = SessionState.WAITING_BUFFER
        rec.decode_history.clear()
        rec._throughput_window.clear()
        rec.latency_history.clear()
        rec._decode_count = 0

    def update_prompt(self, session_id: str, prompt: str) -> None:
        rec = self._get(session_id)
        rec.config.prompt = prompt

    def export_run(self, session_id: str) -> Dict[str, Any]:
        rec = self._get(session_id)
        p50, p95 = self._p50_p95(rec.latency_history)
        export_data = {
            "run_id": session_id,
            "session_config": asdict(rec.config),
            "timestamps": {
                "created": rec.created_ts,
                "last_decode": rec.last_decode_ts,
                "exported": time.time(),
            },
            "outputs_history": rec.decode_history,
            "latency_summary": {
                "n": len(rec.latency_history),
                "mean_ms": (sum(rec.latency_history) / len(rec.latency_history))
                           if rec.latency_history else 0.0,
                "p50_ms": p50,
                "p95_ms": p95,
            },
            "errors": rec.errors,
        }
        if rec.replay_metadata:
            export_data["replay"] = rec.replay_metadata
        return export_data

    # ---- replay logic ----

    def list_demo_samples(self) -> List[str]:
        return ["demo_001", "demo_002", "demo_003", "demo_004", "demo_005"]

    def load_demo_sample(self, sample_id: str, seed: int) -> Dict[str, Any]:
        """Provides dummy structure for replay loop; typically this would load an h5/npy."""
        return {
            "sample_id": sample_id,
            "seed": seed,
            "length_tr": 100,  # 100 fictitious ticks
        }

    def replay_tick(self, session_id: str, sample_data: Dict, t: int, step: int) -> Tuple[int, Optional[DecodeResult]]:
        rec = self._get(session_id)
        if rec.state not in (SessionState.RUNNING, SessionState.WAITING_BUFFER):
            return t, None

        # Advance buffer
        if rec.buffer_k < _BUFFER_N:
            rec.buffer_k = min(rec.buffer_k + step, _BUFFER_N)

        if rec.buffer_k >= _BUFFER_N and rec.state == SessionState.WAITING_BUFFER:
            rec.state = SessionState.RUNNING

        decode_result = None
        if rec.state == SessionState.RUNNING:
            try:
                # Use standard decode_once, which advances stats & logs to history
                decode_result = self.decode_once(session_id)
            except Exception as exc:
                rec.errors.append(str(exc))
                rec.state = SessionState.ERROR

        # Advance timeline
        new_t = min(t + step, sample_data.get("length_tr", 100))
        return new_t, decode_result

    def set_replay_metadata(self, session_id: str, metadata: Dict[str, Any]) -> None:
        rec = self._get(session_id)
        rec.replay_metadata = metadata


# ---------------------------------------------------------------------------
# APIBackend  (thin HTTP wrapper; stubs fall through to mock if not available)
# ---------------------------------------------------------------------------

class APIBackend(AbstractBackend):
    """
    Calls a remote REST API at UI_API_BASE_URL.

    Expected endpoints (all POST or GET):
        POST /session/create   body: SessionConfig JSON  → {session_id}
        GET  /session/{id}/status                        → StatusResult JSON
        POST /session/{id}/decode                        → DecodeResult JSON
        POST /session/{id}/pause
        POST /session/{id}/resume
        POST /session/{id}/stop
        POST /session/{id}/reset
        POST /session/{id}/prompt  body: {prompt}
        GET  /session/{id}/export                        → run dict JSON

    If an endpoint returns an error or is unreachable, falls back to MockBackend.
    """

    def __init__(self, base_url: str) -> None:
        self._base = base_url.rstrip("/")
        self._mock = MockBackend()   # fallback

    def _post(self, path: str, data: Optional[Dict] = None) -> Optional[Dict]:
        try:
            import requests
            r = requests.post(f"{self._base}{path}", json=data or {}, timeout=5)
            r.raise_for_status()
            return r.json()
        except Exception:
            return None

    def _get(self, path: str) -> Optional[Dict]:
        try:
            import requests
            r = requests.get(f"{self._base}{path}", timeout=5)
            r.raise_for_status()
            return r.json()
        except Exception:
            return None

    def create_session(self, config: SessionConfig) -> str:
        res = self._post("/session/create", asdict(config))
        if res and "session_id" in res:
            return res["session_id"]
        return self._mock.create_session(config)   # fallback

    def get_status(self, session_id: str) -> StatusResult:
        res = self._get(f"/session/{session_id}/status")
        if res:
            try:
                h = res.get("health", {})
                return StatusResult(
                    state=SessionState(res.get("state", "IDLE")),
                    buffer_k=res.get("buffer_k", 0),
                    buffer_N=res.get("buffer_N", 6),
                    last_ts=res.get("last_ts", time.time()),
                    health=HealthMetrics(**h) if h else HealthMetrics(),
                    error_msg=res.get("error_msg", ""),
                )
            except Exception:
                pass
        return self._mock.get_status(session_id)

    def decode_once(self, session_id: str) -> DecodeResult:
        res = self._post(f"/session/{session_id}/decode")
        if res:
            try:
                return DecodeResult(**res)
            except Exception:
                pass
        return self._mock.decode_once(session_id)

    def pause_session(self, session_id: str) -> None:
        if not self._post(f"/session/{session_id}/pause"):
            self._mock.pause_session(session_id)

    def resume_session(self, session_id: str) -> None:
        if not self._post(f"/session/{session_id}/resume"):
            self._mock.resume_session(session_id)

    def stop_session(self, session_id: str) -> None:
        if not self._post(f"/session/{session_id}/stop"):
            self._mock.stop_session(session_id)

    def reset_buffer(self, session_id: str) -> None:
        if not self._post(f"/session/{session_id}/reset"):
            self._mock.reset_buffer(session_id)

    def update_prompt(self, session_id: str, prompt: str) -> None:
        if not self._post(f"/session/{session_id}/prompt", {"prompt": prompt}):
            self._mock.update_prompt(session_id, prompt)

    def export_run(self, session_id: str) -> Dict[str, Any]:
        res = self._get(f"/session/{session_id}/export")
        if res:
            return res
        return self._mock.export_run(session_id)

    def list_demo_samples(self) -> List[str]:
        res = self._get("/demo/samples")
        if res and isinstance(res, list):
            return res
        return self._mock.list_demo_samples()

    def load_demo_sample(self, sample_id: str, seed: int) -> Dict[str, Any]:
        res = self._get(f"/demo/sample/{sample_id}?seed={seed}")
        if res:
            return res
        return self._mock.load_demo_sample(sample_id, seed)

    def replay_tick(self, session_id: str, sample_data: Dict, t: int, step: int) -> Tuple[int, Optional[DecodeResult]]:
        res = self._post(f"/session/{session_id}/replay_tick", {"sample_data": sample_data, "t": t, "step": step})
        if res and "t" in res:
            dr = DecodeResult(**res["decode_result"]) if res.get("decode_result") else None
            return res["t"], dr
        return self._mock.replay_tick(session_id, sample_data, t, step)

    def set_replay_metadata(self, session_id: str, metadata: Dict[str, Any]) -> None:
        if not self._post(f"/session/{session_id}/replay_metadata", metadata):
            self._mock.set_replay_metadata(session_id, metadata)


# ---------------------------------------------------------------------------
# Backend Router (Dynamic Switching)
# ---------------------------------------------------------------------------

class BackendRouter(AbstractBackend):
    """
    Stateful router that holds instances of multiple backends and delegates
    calls to the appropriate one based on a provided backend_mode string.
    
    The backend_mode can be temporarily or globally switched. By default,
    it delegates to 'mock' if not explicitly told otherwise.
    """
    def __init__(self):
        self.mock = MockBackend()
        self.api_base_url = os.environ.get("UI_API_BASE_URL", "http://127.0.0.1:8000")
        self.api = APIBackend(self.api_base_url)
        # Dictionary of session id -> string ("mock", "api", "local") indicating where it was created
        self._session_map: Dict[str, str] = {}
        
    def _update_api_url(self, url: str):
        if url and url != self.api_base_url:
            self.api_base_url = url
            self.api = APIBackend(self.api_base_url)

    def _get_active(self, session_id: str = None, fallback_mode: str = "mock") -> AbstractBackend:
        mode = fallback_mode.lower()
        if session_id and session_id in self._session_map:
            mode = self._session_map[session_id].lower()
            
        if mode == "api":
            return self.api
        # local could be added here in future
        return self.mock

    def create_session(self, config: SessionConfig, backend_mode: str = "mock", api_url: str = "") -> str:
        self._update_api_url(api_url)
        active = self._get_active(fallback_mode=backend_mode)
        sid = active.create_session(config)
        self._session_map[sid] = backend_mode
        return sid

    def get_status(self, session_id: str) -> StatusResult:
        active = self._get_active(session_id)
        return active.get_status(session_id)

    def decode_once(self, session_id: str) -> DecodeResult:
        active = self._get_active(session_id)
        return active.decode_once(session_id)

    def pause_session(self, session_id: str) -> None:
        active = self._get_active(session_id)
        active.pause_session(session_id)

    def resume_session(self, session_id: str) -> None:
        active = self._get_active(session_id)
        active.resume_session(session_id)

    def stop_session(self, session_id: str) -> None:
        active = self._get_active(session_id)
        active.stop_session(session_id)

    def reset_buffer(self, session_id: str) -> None:
        active = self._get_active(session_id)
        active.reset_buffer(session_id)

    def update_prompt(self, session_id: str, prompt: str) -> None:
        active = self._get_active(session_id)
        active.update_prompt(session_id, prompt)

    def export_run(self, session_id: str) -> Dict[str, Any]:
        active = self._get_active(session_id)
        return active.export_run(session_id)

    def list_demo_samples(self) -> List[str]:
        # Demo samples only makes sense on mock for now
        return self.mock.list_demo_samples()

    def load_demo_sample(self, sample_id: str, seed: int) -> Dict[str, Any]:
        return self.mock.load_demo_sample(sample_id, seed)

    def replay_tick(self, session_id: str, sample_data: Dict, t: int, step: int) -> Tuple[int, Optional[DecodeResult]]:
        active = self._get_active(session_id)
        return active.replay_tick(session_id, sample_data, t, step)

    def set_replay_metadata(self, session_id: str, metadata: Dict[str, Any]) -> None:
        active = self._get_active(session_id)
        active.set_replay_metadata(session_id, metadata)


# Global singleton router
_ROUTER = BackendRouter()

def get_backend() -> BackendRouter:
    """
    Returns the global BackendRouter instance.
    UI logic can create sessions dynamically on different backends.
    """
    return _ROUTER
