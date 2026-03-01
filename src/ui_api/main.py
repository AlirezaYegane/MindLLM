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
    error: Optional[str] = None
    warning: Optional[str] = None

class SampleItem(BaseModel):
    stimulus_id: Optional[str]
    instruction: Optional[str]
    prediction: str
    reference: Optional[Any]
    confidence: Optional[float]
    invalid_reason: Optional[str] = None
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

class EvalStartRequest(BaseModel):
    base_run_id: str
    task: str # "captioning" | "qa" | "vqa"
    split: str # "val" | "test"
    max_samples: Optional[int] = 200
    dataset_id: str # "coco-caption" | "vqav2" | "bit-qa"
    dataset_root: Optional[str] = None
    eval_mode: str = "session"
    eval_run_id: Optional[str] = None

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
        "checkpoints": os.path.join(PROJECT_ROOT, "checkpoints"),
        "runs": os.path.join(PROJECT_ROOT, "runs")
    }

def format_time(ts: float) -> str:
    return datetime.fromtimestamp(ts).isoformat()

def identify_runs() -> Dict[str, RunDetail]:
    """Scan and merge everything into a dictionary of RunDetail keyed by run_id"""
    paths = get_base_paths()
    runs_map: Dict[str, RunDetail] = {}

    # 1. Scan canonical runs/ directory
    if os.path.exists(paths["runs"]):
        for run_id in os.listdir(paths["runs"]):
            run_dir = os.path.join(paths["runs"], run_id)
            if not os.path.isdir(run_dir):
                continue
                
            kind_path = os.path.join(run_dir, "kind.json")
            if not os.path.exists(kind_path):
                continue
                
            try:
                with open(kind_path, "r", encoding="utf-8") as f:
                    kind = json.load(f).get("kind", "session")
            except:
                kind = "session"
                
            config_path = os.path.join(run_dir, "config.yaml")
            cfg = {}
            if os.path.exists(config_path):
                try:
                    with open(config_path, "r", encoding="utf-8") as f:
                        cfg = yaml.safe_load(f) or {}
                except:
                    pass
                    
            metrics_path = os.path.join(run_dir, "metrics.json")
            samples_path = os.path.join(run_dir, "samples.jsonl")
            log_path = os.path.join(run_dir, "train.log")
            
            # Exclude noise runs
            if run_id.startswith("env_snapshot") and not (os.path.exists(metrics_path) or os.path.exists(samples_path)):
                continue
                
            mode_raw = cfg.get("encode_mode") or cfg.get("mode")
            mode = "fmri_static"
            if mode_raw == "static": mode = "fmri_static"
            elif mode_raw == "timeseries": mode = "fmri_timeseries"
            
            dataset = cfg.get("dataset") or cfg.get("preset")
            subject = cfg.get("subject")
            task = cfg.get("task")
            checkpoint = cfg.get("checkpoint_tag") or cfg.get("checkpoint_path") or cfg.get("checkpoint")
            
            ts = os.path.getmtime(kind_path)
            
            runs_map[run_id] = RunDetail(
                run=RunSummary(
                    run_id=run_id,
                    created_at=format_time(ts),
                    task=task,
                    dataset=dataset,
                    subject=str(subject) if subject is not None else None,
                    mode=mode,
                    checkpoint=checkpoint,
                    status="done",
                    kind=kind
                ),
                config=cfg,
                artifacts=RunDetailArtifacts(
                    metrics=metrics_path if os.path.exists(metrics_path) else None,
                    samples=samples_path if os.path.exists(samples_path) else None,
                    log=log_path if os.path.exists(log_path) else None,
                    checkpoint=None
                ),
                pipeline=RunDetailPipeline(
                    encoder=cfg.get("encoder") if isinstance(cfg.get("encoder"), str) else None,
                    llm=cfg.get("llm_model") or cfg.get("model_id"),
                    embedding_dim=cfg.get("embedding_dim"),
                    seed=cfg.get("seed")
                )
            )

    # 2. Check legacy UI exports (fallback)
    if os.path.exists(paths["ui_exports"]):
        for fpath in glob.glob(os.path.join(paths["ui_exports"], "*.json")):
            basename = os.path.basename(fpath)
            if "_explain" in basename or "_notes" in basename or basename.startswith("env_snapshot"):
                continue
            run_id = basename.replace(".json", "")
            if run_id in runs_map:
                continue
                
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if "session_config" not in data and "outputs_history" not in data:
                    continue
                    
                cfg = data.get("session_config", {})
                replay = data.get("replay", {})
                ts_float = data.get("timestamps", {}).get("created", os.path.getmtime(fpath))
                
                mode_raw = cfg.get("encode_mode")
                mode = "fmri_static"
                if mode_raw == "static": mode = "fmri_static"
                elif mode_raw == "timeseries": mode = "fmri_timeseries"
                
                dataset = cfg.get("dataset") or replay.get("preset")
                checkpoint = cfg.get("checkpoint_tag") or cfg.get("checkpoint_path") or cfg.get("checkpoint") or data.get("checkpoint")
                
                real_run_id = data.get("run_id", run_id)
                runs_map[real_run_id] = RunDetail(
                    run=RunSummary(
                        run_id=real_run_id,
                        created_at=format_time(ts_float),
                        task=cfg.get("task"),
                        dataset=dataset,
                        subject=str(cfg.get("subject")) if cfg.get("subject") is not None else None,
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
            except Exception:
                pass

    return runs_map

def get_run_detail(run_id: str) -> Optional[RunDetail]:
    runs = identify_runs()
    return runs.get(run_id)

# ------------------------------------------------------------------------
# 4. JOBS STATE & RUNNER
# ------------------------------------------------------------------------
from .eval_runner import EvalJobRunner

# In-memory job registry: job_id -> EvalJobRunner
JOBS: Dict[str, EvalJobRunner] = {}

# ------------------------------------------------------------------------
# 5. ENDPOINTS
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
        if rd.artifacts.metrics.endswith("metrics.json"):
            # New canonical format
            with open(rd.artifacts.metrics, "r", encoding="utf-8") as f:
                data = json.load(f)
            if "final" in data:
                ret.final.update(data["final"])
            if "latency" in data and isinstance(data["latency"], dict) and "mean" in data["latency"]:
                ret.final["latency_ms_mean"] = data["latency"].get("mean")
                ret.final["latency_ms_p50"] = data["latency"].get("p50")
                ret.final["latency_ms_p95"] = data["latency"].get("p95")
            elif "latency" in data and isinstance(data["latency"], dict) and "total_ms" in data["latency"]:
                ret.final["latency_ms_mean"] = data["latency"]["total_ms"].get("mean")
            if "confidence_mean" in data:
                ret.final["confidence_mean"] = data.get("confidence_mean")
            if "compression" in data and "baseline" in data["compression"]:
                 if "cider" not in ret.final: ret.final["cider"] = data["compression"]["baseline"].get("cider")
                 if "bleu4" not in ret.final: ret.final["bleu4"] = data["compression"]["baseline"].get("bleu4")
        elif rd.artifacts.metrics.endswith(".json"):
            # Legacy ui_exports format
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
                if "metrics" in data:
                    ret.final = data["metrics"]
            elif "latency" in data or "compression" in data:
                 if "compression" in data and "baseline" in data["compression"]:
                     ret.final = {"cider": data["compression"]["baseline"].get("cider"), "bleu4": data["compression"]["baseline"].get("bleu4")}
            if "error" in data:
                ret.error = data["error"]
            if "warning" in data:
                ret.warning = data["warning"]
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
            if rd.artifacts.samples.endswith("samples.jsonl"):
                with open(rd.artifacts.samples, "r", encoding="utf-8") as f:
                    for line in f:
                        try:
                            item = json.load(f) if False else json.loads(line)
                            items.append(SampleItem(
                                stimulus_id=item.get("stimulus_id"),
                                instruction=item.get("instruction"),
                                prediction=item.get("prediction", ""),
                                reference=item.get("reference"),
                                confidence=item.get("scores", {}).get("confidence"),
                                invalid_reason=item.get("invalid_reason"),
                                explainability=None
                            ))
                        except Exception:
                            continue
            elif rd.artifacts.samples.endswith(".json"):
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
    # Also attempt to update legacy ui_exports for true safety and UI consistency
    out_path = os.path.join(paths["ui_exports"], f"{req.run_id}.json")
    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["status"] = "done"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            
    # And run sync for it to appear in runs/ directory. We're omitting it here to keep things simple
    # It will automatically sync on the next app restart or run scan from the UI.
    return {"status": "stopped"}

@app.post("/eval/start")
async def start_eval(req: EvalStartRequest):
    job_id = f"job_{uuid.uuid4().hex[:8]}"
    eval_run_id = req.eval_run_id or f"eval_{req.base_run_id}_{int(time.time())}"
    
    runner = EvalJobRunner(
        base_run_id=req.base_run_id,
        task=req.task,
        split=req.split,
        max_samples=req.max_samples,
        dataset_id=req.dataset_id,
        dataset_root=req.dataset_root,
        eval_run_id=eval_run_id,
        repo_root=PROJECT_ROOT,
        eval_mode=req.eval_mode
    )
    
    JOBS[job_id] = runner
    
    # Run in background
    def bg_task():
        runner.run()
        
    loop = asyncio.get_event_loop()
    loop.run_in_executor(None, bg_task)
    
    return {
        "eval_run_id": eval_run_id,
        "job_id": job_id,
        "status": "running"
    }

@app.get("/jobs/{job_id}")
def get_job_status(job_id: str):
    if job_id not in JOBS:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="Job not found")
        
    runner = JOBS[job_id]
    return {
        "job_id": job_id,
        "status": runner.status,
        "stage": runner.progress["stage"],
        "current": runner.progress["current"],
        "total": runner.progress["total"],
        "eval_run_id": runner.eval_run_id
    }

@app.get("/jobs/{job_id}/stream")
async def stream_job(job_id: str, request: Request):
    if job_id not in JOBS:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="Job not found")
        
    async def log_generator():
        runner = JOBS[job_id]
        
        while True:
            if await request.is_disconnected():
                break
                
            # Yield new logs
            logs = runner.extract_logs()
            for log in logs:
                yield f"event: log\ndata: {json.dumps(log)}\n\n"
                
            # Yield progress
            yield f"event: progress\ndata: {json.dumps(runner.progress)}\n\n"
            
            # Yield status
            yield f"event: status\ndata: {json.dumps({'status': runner.status})}\n\n"
            
            if runner.status in ["done", "failed"]:
                # Force one final extraction to make sure nothing was missed exactly as it finishes
                final_logs = runner.extract_logs()
                for log in final_logs:
                    yield f"event: log\ndata: {json.dumps(log)}\n\n"
                break
                
            await asyncio.sleep(0.5)
            
    return StreamingResponse(log_generator(), media_type="text/event-stream")


