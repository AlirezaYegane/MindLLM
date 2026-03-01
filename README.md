# 🧠 MindLLM: A Subject-Agnostic and Versatile Model for fMRI-to-Text Decoding

This is the official implementation of ICML 2025 paper [MindLLM: A Subject-Agnostic and Versatile Model for fMRI-to-Text Decoding](https://arxiv.org/abs/2502.15786).

![main figure](./assets/teaser.jpg)

## Installation
```
conda create -n mindllm python=3.10 -y
conda activate mindllm
pip install -r requirements.txt
pip install flash-attn==2.5.6 --no-build-isolation

# Java should be installed for some metrics
```
## Dataset
Make sure you have [git-lfs](https://git-lfs.com/) installed. The dataset is host on [Huggingface](https://huggingface.co/datasets/BoltzmachineQ/brain-instruction-tuning)

## Pretrained checkpoints
Model weights can be downloaded from [Huggingface](https://huggingface.co/BoltzmachineQ/MindLLM/).

## Usage

### Pretraining
Pretrain MindLLM on a single subject (e.g., subject 1)
```shell
python main.py group_by_coco=false
```
Only current-image-based datasets can use `group_by_coco=True`. As long as you include `coco-caption-previous`, this should be set to `False`.

Pretrain MindLLM on subjects 1-7
```shell
python main.py group_by_coco=false "subjects=[1,2,3,4,5,6,7]"
```

### Finetuning
To finetune on downstream tasks (e.g., results in Table 2). For example,
```shell
# COCO QA
python main.py data.task=coco-qa data.split_val=true early_stop=true checkpoint=/path/to/mindllm-base.ckpt lr=1e-4

# A-OKVQA
python main.py data.batch_size=4 data.task=a-okvqa early_stop=true data.split_val=true checkpoint=mindllm-base.ckpt lr=5e-4
```

## Running the Live Decode UI

Start the real-time decoding dashboard:

```shell
python app.py
```

With options:
```shell
python app.py --checkpoint checkpoints/mindllm-base.ckpt --subject 1 --port 7860
```

The application contains four main tabs:
1. **Live Session Dashboard (Page 1):** Configures and controls a live fMRI decoding session.
2. **Replay & Demo Gallery (Page 2):** Allows users to load pre-configured demo presets (e.g., Captioning, QA, Reasoning) and step-by-step replay synthetic or recorded sessions to demonstrate the UI without needing live data. Replay settings will sync to Page 1.
3. **Explainability Studio (Page 3):** An explainability-focused view for the current session, allowing you to inspect decoded outputs, view top brain region attributions, and save run artifacts (JSON & PNG).
4. **Runs & Artifacts (Page 4):** A file-backed run browser that lets you inspect past runs, download explainability JSONs and PNGs, and create single ZIP bundles for seminars.

If the checkpoint is unavailable the UI launches in **Mock Mode** — the
backend simulates buffer fill, decoding, and latency without touching the GPU.

### Environment variables

| Variable | Default | Description |
|---|---|---|
| `UI_SERVER_NAME` | `0.0.0.0` | Bind address |
| `UI_SERVER_PORT` | `7860` | Port |
| `UI_API_BASE_URL` | *(unset)* | Remote API URL; if set, use real pipeline instead of mock |

### SSH tunnel (remote server)

```shell
# On your laptop:
ssh -N -L 7860:127.0.0.1:7860 user@server
# Then open: http://localhost:7860
```

### Exported run files

JSON run summaries are saved to `outputs/ui_exports/<run_id>.json` when you
click **Export Run JSON** in the dashboard. These files are excluded from
training artifacts and are safe to share.

### UI Smoke Test
To programmatically verify that the UI logic (Page 1 & 2 integration, buffer states, and exports) functions correctly without needing to click through the dashboard:

```shell
# Run headless UI tests via mock backend
python -m unittest tests/test_ui_smoke.py
```
This test exits `0` on success and `1` on failure, and does not require a GPU.

### Testing Page 4 (Runs & Artifacts)
To run unit tests for the local file-store exports without spinning up the dashboard, you must install the specific UI dev dependencies first:

```shell
conda activate mindllm-ui
python -m pip install -r requirements-ui-dev.txt
pytest -q tests/test_runs_store.py
```
