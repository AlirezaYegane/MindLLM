import os
import glob
import json
import zipfile
import logging
from dataclasses import dataclass
from typing import List, Optional, Dict, Any

logger = logging.getLogger(__name__)

@dataclass
class RunSummary:
    time: str
    run_id: str
    task: str
    subject: str
    mode: str
    timestamp_float: float  # For sorting

def _format_time(ts: float) -> str:
    from datetime import datetime
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")

def list_runs(exports_dir: str) -> List[RunSummary]:
    if not os.path.isdir(exports_dir):
        return []

    runs = []
    # Find all main run JSONs (ignore _explain, _notes)
    for path in glob.glob(os.path.join(exports_dir, "*.json")):
        basename = os.path.basename(path)
        if "_explain" in basename or "_notes" in basename:
            continue
            
        run_id = basename.replace(".json", "")
        
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                
            config = data.get("session_config", {})
            timestamps = data.get("timestamps", {})
            
            # Replay has safe_mode=false usually... wait, let's look for replay metadata
            # Or mode = "Replay" if "sample_id" in config, else "Live"
            mode = "Replay" if "sample_id" in config or "seed" in config else "Live"
            
            ts_float = timestamps.get("created", os.path.getmtime(path))
            time_str = _format_time(ts_float)
            
            runs.append(RunSummary(
                time=time_str,
                run_id=data.get("run_id", run_id),
                task=config.get("task", "Unknown"),
                subject=config.get("subject", "Unknown"),
                mode=mode,
                timestamp_float=ts_float
            ))
            
        except Exception as e:
            logger.warning(f"Failed to parse {path}: {e}")
            # Fallback based on file stat if unreadable/malformed but exists
            try:
                ts_float = os.path.getmtime(path)
                runs.append(RunSummary(
                    time=_format_time(ts_float),
                    run_id=run_id,
                    task="Error",
                    subject="Error",
                    mode="Error",
                    timestamp_float=ts_float
                ))
            except OSError:
                continue

    # Sort newest first
    runs.sort(key=lambda r: r.timestamp_float, reverse=True)
    return runs

def load_run(run_id: str, exports_dir: str) -> Optional[Dict[str, Any]]:
    path = os.path.join(exports_dir, f"{run_id}.json")
    if not os.path.exists(path):
        return None
        
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.warning(f"Failed to load run {run_id}: {e}")
        return None

def list_artifacts(run_id: str, exports_dir: str) -> List[str]:
    artifacts = []
    
    # 1. Main JSON
    main_json = os.path.join(exports_dir, f"{run_id}.json")
    if os.path.exists(main_json):
        artifacts.append(main_json)
        
    # 2. Explain JSONs
    explain_pattern = os.path.join(exports_dir, f"{run_id}_explain*.json")
    artifacts.extend(sorted(glob.glob(explain_pattern)))
    
    # 3. Regions PNGs
    regions_pattern = os.path.join(exports_dir, f"{run_id}_regions*.png")
    artifacts.extend(sorted(glob.glob(regions_pattern)))
    
    # 4. Notes JSON
    notes_json = os.path.join(exports_dir, f"{run_id}_notes.json")
    if os.path.exists(notes_json):
        artifacts.append(notes_json)
        
    return artifacts

def create_bundle(run_id: str, exports_dir: str) -> Optional[str]:
    artifacts = list_artifacts(run_id, exports_dir)
    if not artifacts:
        return None
        
    zip_path = os.path.join(exports_dir, f"{run_id}_bundle.zip")
    
    try:
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
            for file_path in artifacts:
                arcname = os.path.basename(file_path)
                zf.write(file_path, arcname)
        return zip_path
    except Exception as e:
        logger.error(f"Failed to create bundle for {run_id}: {e}")
        return None

def load_notes(run_id: str, exports_dir: str) -> str:
    path = os.path.join(exports_dir, f"{run_id}_notes.json")
    if not os.path.exists(path):
        return ""
        
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data.get("notes", "")
    except Exception:
        return ""

def save_notes(run_id: str, text: str, exports_dir: str) -> bool:
    path = os.path.join(exports_dir, f"{run_id}_notes.json")
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"run_id": run_id, "notes": text}, f, indent=2)
        return True
    except Exception as e:
        logger.error(f"Failed to save notes for {run_id}: {e}")
        return False
