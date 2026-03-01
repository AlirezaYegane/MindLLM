import os
import glob
import json
import asyncio
import time
import uuid
from datetime import datetime
from typing import List, Optional, Dict, Any
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import yaml

# ------------------------------------------------------------------------
# 1. SCHEMAS
# ------------------------------------------------------------------------

class RunSummary(BaseModel):
    run_id: str
    created_at: str
    task: Optional[str]
    dataset: Optional[str]
    subject: Optional[str]
    mode: Optional[str]  # "fmri_static" | "fmri_timeseries"
    checkpoint: Optional[str]
    status: str
    kind: Optional[str] = None

class RunDetailArtifacts(BaseModel):
    metrics: Optional[str]
    samples: Optional[str]
    log: Optional[str]
    checkpoint: Optional[str]

class RunDetailPipeline(BaseModel):
    encoder: Optional[str]
    llm: Optional[str]
    embedding_dim: Optional[int]
    seed: Optional[int]

class RunDetail(BaseModel):
    run: RunSummary
    config: Optional[Dict[str, Any]]
    artifacts: RunDetailArtifacts
    pipeline: RunDetailPipeline

class MetricsResponse(BaseModel):
    final: Dict[str, Optional[float]]
    curves: Dict[str, List[Dict[str, float]]]

class SampleItem(BaseModel):
    stimulus_id: Optional[str]
    instruction: Optional[str]
    prediction: str
    reference: Optional[str]
    confidence: Optional[float]
    explainability: Optional[Dict[str, Any]] = None

class SamplesResponse(BaseModel):
    page: int
    page_size: int
    total: int
    items: List[SampleItem]

class SessionStartRequest(BaseModel):
    task: Optional[str] = None
    subject: Optional[str] = None
    mode: Optional[str] = None
    prompt: Optional[str] = None
    seed: Optional[int] = None

class SessionStopRequest(BaseModel):
    run_id: str

# ------------------------------------------------------------------------
# 2. APP SETUP
# ------------------------------------------------------------------------

app = FastAPI(title="MindLLM Research UI API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# ------------------------------------------------------------------------
# 3. SCANNER LOGIC
# ------------------------------------------------------------------------

def get_base_paths():
    return {
        "ui_exports": os.path.join(PROJECT_ROOT, "outputs", "ui_exports"),
        "outputs": os.path.join(PROJECT_ROOT, "outputs"),
        "results": os.path.join(PROJECT_ROOT, "results"),
        "checkpoints": os.path.join(PROJECT_ROOT, "checkpoints")
    }

def format_time(ts: float) -> str:
    return datetime.fromtimestamp(ts).isoformat()

def identify_runs() -> Dict[str, RunDetail]:
    """Scan and merge everything into a dictionary of RunDetail keyed by run_id"""
    paths = get_base_paths()
    runs_map: Dict[str, RunDetail] = {}

    # Check UI exports
    if os.path.exists(paths["ui_exports"]):
        for fpath in glob.glob(os.path.join(paths["ui_exports"], "*.json")):
            basename = os.path.basename(fpath)
            if "_explain" in basename or "_notes" in basename:
                continue
            run_id = basename.replace(".json", "")
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                
                cfg = data.get("session_config", {})
                replay = data.get("replay", {})
                ts_float = data.get("timestamps", {}).get("created", os.path.getmtime(fpath))
                
                mode_raw = cfg.get("encode_mode")
                mode = "fmri_static"
                if mode_raw == "static": mode = "fmri_static"
                elif mode_raw == "timeseries": mode = "fmri_timeseries"
                
                dataset = cfg.get("dataset") or replay.get("preset")
                checkpoint = cfg.get("checkpoint_tag") or cfg.get("checkpoint_path") or cfg.get("checkpoint") or data.get("checkpoint")
                
                # Setup RunDetail
                rd = RunDetail(
                    run=RunSummary(
                        run_id=data.get("run_id", run_id),
                        created_at=format_time(ts_float),
                        task=cfg.get("task"),
                        dataset=dataset,
                        subject=cfg.get("subject"),
                        mode=mode,
                        checkpoint=checkpoint,
                        status=data.get("status", "done"),
                        kind="session"
                    ),
                    config=cfg,
                    artifacts=RunDetailArtifacts(
                        metrics=fpath,
                        samples=fpath,
                        log=None,
                        checkpoint=None
                    ),
                    pipeline=RunDetailPipeline(
                        encoder=cfg.get("encoder"),
                        llm=cfg.get("llm_model"),
                        embedding_dim=cfg.get("embedding_dim"),
                        seed=cfg.get("seed")
                    )
                )
                runs_map[run_id] = rd
            except Exception:
                pass
    
    # Check Hydra outputs
    if os.path.exists(paths["outputs"]):
        for dpath in glob.glob(os.path.join(paths["outputs"], "*", "*")):
            if not os.path.isdir(dpath) or os.path.basename(os.path.dirname(dpath)) == "ui_exports":
                continue
            date_str = os.path.basename(os.path.dirname(dpath))
            time_str = os.path.basename(dpath)
            run_id = f"{date_str}_{time_str}"
            
            # Look for main.log, .hydra
            log_path = os.path.join(dpath, "main.log")
            hydra_dir = os.path.join(dpath, ".hydra")
            config_yaml = os.path.join(hydra_dir, "config.yaml")

            if os.path.exists(log_path) or os.path.exists(hydra_dir):
                cfg = None
                if os.path.exists(config_yaml):
                    try:
                        with open(config_yaml, "r", encoding="utf-8") as f:
                            cfg = yaml.safe_load(f)
                    except:
                        pass
                
                ts_float = os.path.getmtime(dpath)
                rd = RunDetail(
                    run=RunSummary(
                        run_id=run_id,
                        created_at=format_time(ts_float),
                        task=cfg.get("task") if cfg else None,
                        dataset=cfg.get("dataset") if cfg else None,
                        subject=cfg.get("subject") if cfg else None,
                        mode="fmri_static",
                        checkpoint=None,
                        status="done"
                    ),
                    config=cfg,
                    artifacts=RunDetailArtifacts(
                        metrics=None,
                        samples=None,
                        log=log_path if os.path.exists(log_path) else None,
                        checkpoint=None
                    ),
                    pipeline=RunDetailPipeline(
                        encoder=None,
                        llm=None,
                        embedding_dim=None,
                        seed=None
                    )
                )
                runs_map[run_id] = rd

    # Results json backup
    all_results_file = os.path.join(paths["results"], "all_results.json")
    if os.path.exists(all_results_file):
        try:
            with open(all_results_file, "r", encoding="utf-8") as f:
                ar = json.load(f)
            # If we want to expose this as a single "run" or attach it somehow
            if "run_experiments" not in runs_map:
                runs_map["run_experiments"] = RunDetail(
                    run=RunSummary(
                        run_id="run_experiments",
                        created_at=format_time(os.path.getmtime(all_results_file)),
                        task="all",
                        dataset=None,
                        subject=None,
                        mode=None,
                        checkpoint=None,
                        status="done"
                    ),
                    config=None,
                    artifacts=RunDetailArtifacts(
                        metrics=all_results_file,
                        samples=None,
                        log=None,
                        checkpoint=None
                    ),
                    pipeline=RunDetailPipeline()
                )
        except:
            pass

    return runs_map

def get_run_detail(run_id: str) -> Optional[RunDetail]:
    runs = identify_runs()
    return runs.get(run_id)

# ------------------------------------------------------------------------
# 4. ENDPOINTS
# ------------------------------------------------------------------------

@app.get("/health")
def health() -> Dict:
    return {"status": "ok"}

@app.get("/runs", response_model=Dict[str, List[RunSummary]])
def get_runs():
    runs = identify_runs()
    summaries = [r.run for r in runs.values()]
    summaries.sort(key=lambda x: x.created_at, reverse=True)
    return {"runs": summaries}

@app.get("/runs/{run_id}", response_model=RunDetail)
def get_run(run_id: str):
    rd = get_run_detail(run_id)
    if not rd:
        # Return a robust fallback 404-like or structured if requested
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="Run not found")
    return rd

@app.get("/runs/{run_id}/metrics", response_model=MetricsResponse)
def get_metrics(run_id: str):
    rd = get_run_detail(run_id)
    ret = MetricsResponse(final={}, curves={"train_loss": [], "val_loss": []})
    if not rd or not rd.artifacts.metrics:
        return ret
    
    # Try parsing
    try:
        if rd.artifacts.metrics.endswith(".json"):
            with open(rd.artifacts.metrics, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            if rd.run.kind == "session":
                ls = data.get("latency_summary", {})
                oh = data.get("outputs_history", [])
                
                if ls and "mean" in ls:
                    ret.final["latency_ms_mean"] = ls.get("mean")
                    ret.final["latency_ms_p50"] = ls.get("p50")
                    ret.final["latency_ms_p95"] = ls.get("p95")
                elif len(oh) > 0:
                    lats = [x.get("latency_ms", 0) for x in oh]
                    ret.final["latency_ms_mean"] = sum(lats) / len(lats)
                    lats.sort()
                    ret.final["latency_ms_p50"] = lats[len(lats)//2]
                    ret.final["latency_ms_p95"] = lats[int(len(lats)*0.95)]
                
                if len(oh) > 0:
                    confs = [x.get("confidence") for x in oh if x.get("confidence") is not None]
                    if confs:
                        ret.final["confidence_mean"] = sum(confs) / len(confs)
                        
            elif "session_config" in data:
                # Top k metrics
                if "metrics" in data:
                    ret.final = data["metrics"]
            elif "latency" in data or "compression" in data:
                 # All results json
                 if "compression" in data and "baseline" in data["compression"]:
                     ret.final = {"cider": data["compression"]["baseline"].get("cider"), "bleu4": data["compression"]["baseline"].get("bleu4")}
    except Exception:
        pass
    
    # Mocking some curves just to show graphs are working if we want
    # But strictly speaking we just return empty if they don't exist.
    return ret

@app.get("/runs/{run_id}/samples", response_model=SamplesResponse)
def get_samples(run_id: str, page: int = 1, page_size: int = 20):
    rd = get_run_detail(run_id)
    items = []
    if rd and rd.artifacts.samples:
        try:
            if rd.artifacts.samples.endswith(".json"):
                with open(rd.artifacts.samples, "r", encoding="utf-8") as f:
                    data = json.load(f)
                
                if rd.run.kind == "session":
                    cfg = data.get("session_config", {})
                    replay = data.get("replay", {})
                    outputs_history = data.get("outputs_history", [])
                    
                    stimulus_id = replay.get("sample_id")
                    instruction = cfg.get("prompt") or cfg.get("instruction") or "—"
                    
                    for item in outputs_history:
                        exp = None
                        if "regions_topk" in item:
                            exp = {"regions_topk": item["regions_topk"]}
                        items.append(SampleItem(
                            stimulus_id=stimulus_id,
                            instruction=instruction,
                            prediction=item.get("text", ""),
                            reference=None,
                            confidence=item.get("confidence"),
                            explainability=exp
                        ))
                elif "outputs" in data:
                    for i, out in enumerate(data["outputs"]):
                        items.append(SampleItem(
                            stimulus_id=out.get("sample_id", f"stim_{i}"),
                            instruction=out.get("instruction"),
                            prediction=out.get("text", ""),
                            reference=None,
                            confidence=None
                        ))
        except Exception:
            pass
    
    total = len(items)
    start = (page - 1) * page_size
    items_page = items[start:start+page_size]

    return SamplesResponse(
        page=page,
        page_size=page_size,
        total=total,
        items=items_page
    )

@app.get("/runs/{run_id}/logs/stream")
async def stream_logs(run_id: str, request: Request):
    
    async def log_generator():
        rd = get_run_detail(run_id)
        status = rd.run.status if rd else "done"
        
        # Heartbeat / starting message
        yield f"event: status\ndata: {json.dumps({'status': status})}\n\n"
        
        log_path = rd.artifacts.log if (rd and rd.artifacts) else None
        if log_path and os.path.exists(log_path):
            with open(log_path, "r", encoding="utf-8") as f:
                for line in f:
                    msg = line.strip()
                    if msg:
                        ev = {
                            "ts": datetime.now().strftime("%H:%M:%S"),
                            "level": "info",
                            "message": msg
                        }
                        yield f"event: log\ndata: {json.dumps(ev)}\n\n"
                yield f"event: status\ndata: {json.dumps({'status': 'done'})}\n\n"
        else:
            if status == "running":
                ev = {"ts": datetime.now().strftime("%H:%M:%S"), "level": "info", "message": f"Session {run_id} running."}
                yield f"event: log\ndata: {json.dumps(ev)}\n\n"
                
                i = 0
                while True:
                    if await request.is_disconnected():
                        break
                        
                    current_rd = get_run_detail(run_id)
                    current_status = current_rd.run.status if current_rd else "done"
                    if current_status != "running":
                        yield f"event: status\ndata: {json.dumps({'status': 'done'})}\n\n"
                        ev = {"ts": datetime.now().strftime("%H:%M:%S"), "level": "info", "message": "Session finished."}
                        yield f"event: log\ndata: {json.dumps(ev)}\n\n"
                        break
                        
                    ev = {"ts": datetime.now().strftime("%H:%M:%S"), "level": "info", "message": f"Simulated log heartbeat {i+1}..."}
                    yield f"event: log\ndata: {json.dumps(ev)}\n\n"
                    
                    progress = {"stage": "generating", "current": (i % 5) + 1, "total": 5}
                    yield f"event: progress\ndata: {json.dumps(progress)}\n\n"
                    
                    try:
                        paths = get_base_paths()
                        out_path = os.path.join(paths["ui_exports"], f"{run_id}.json")
                        if os.path.exists(out_path):
                            with open(out_path, "r", encoding="utf-8") as f:
                                data = json.load(f)
                            if "outputs_history" not in data:
                                data["outputs_history"] = []
                            data["outputs_history"].insert(0, {
                                "text": f"Simulated output token {i}",
                                "latency_ms": 150 + (i % 5) * 10,
                                "confidence": 0.5 + (0.01 * (i % 40))
                            })
                            with open(out_path, "w", encoding="utf-8") as f:
                                json.dump(data, f, indent=2)
                    except Exception:
                        pass
                    
                    i += 1
                    await asyncio.sleep(1.0)
            else:
                yield f"event: status\ndata: {json.dumps({'status': 'done'})}\n\n"

    return StreamingResponse(log_generator(), media_type="text/event-stream")

@app.post("/session/start")
def start_session(req: SessionStartRequest):
    run_id = f"ui_session_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    paths = get_base_paths()
    os.makedirs(paths["ui_exports"], exist_ok=True)
    out_path = os.path.join(paths["ui_exports"], f"{run_id}.json")
    
    data = {
        "run_id": run_id,
        "status": "running",
        "session_config": {
            "task": req.task,
            "subject": req.subject,
            "encode_mode": req.mode or "static",
            "prompt": req.prompt,
            "seed": req.seed
        },
        "replay": {},
        "outputs_history": [],
        "latency_summary": {},
        "timestamps": {"created": time.time()}
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return {"run_id": run_id, "status": "running"}

@app.post("/session/stop")
def stop_session(req: SessionStopRequest):
    paths = get_base_paths()
    out_path = os.path.join(paths["ui_exports"], f"{req.run_id}.json")
    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["status"] = "done"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        return {"status": "stopped"}
    else:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="Run not found")

