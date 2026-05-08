# Construction Safety Detection

FastAPI + Streamlit application for detecting construction-site safety objects
in images. The model architecture is YOLO11, but the submitted checkpoint should
be trained by the student on the local construction safety dataset.

## Scoring Plan

- Model: train YOLO11 yourself with `train_yolo.py` and use the generated
  checkpoint packaged at
  `model_training/weights/construction-safety-yolo11s.pt`.
- Images: the detector uses image input with `imgsz=640`, so the training and
  inference pipeline uses images at 500+ pixels.
- Demo: Streamlit is the GUI client and it calls the FastAPI REST endpoint
  `/detect`.

The old `data/results_yolov8n_100e` folder is not used as model evidence. The
committed model artifact in `model_training/` is the trained checkpoint used by
the API.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Train Your Own Model

Keep the dataset under `data/css-data`. The `data/` folder is ignored by git, but
the committed dataset config is in `configs/ppe_data.yaml`.

Recommended GPU training:

```bash
python train_yolo.py --epochs 100 --patience 20 --imgsz 640 --batch 16 --device 0
```

When training finishes, `train_yolo.py` automatically packages the app model to:

```text
model_training/weights/construction-safety-yolo11s.pt
```

It also refreshes compact evidence files in `model_training/evidence/`.

CPU smoke test:

```bash
python train_yolo.py --epochs 1 --imgsz 320 --batch 4 --device cpu --name smoke-test --fraction 0.05 --workers 0
```

After training, your evidence is in:

- `runs/detect/construction-safety-yolo11s/args.yaml`
- `runs/detect/construction-safety-yolo11s/results.csv`
- `runs/detect/construction-safety-yolo11s/results.png`
- `runs/detect/construction-safety-yolo11s/confusion_matrix.png`
- `runs/detect/construction-safety-yolo11s/weights/best.pt`

For the report or presentation, show the training command, `args.yaml`,
`results.csv` or `results.png`, and the timestamped output folder.

This repository already includes a packaged checkpoint so the demo can run
without retraining. Re-running training will replace it with the new `best.pt`
unless you pass `--no-package`.

## Run The Demo

Start the REST API:

```bash
uvicorn api.main:app --reload --port 8000
```

Start the Streamlit client:

```bash
streamlit run streamlit_app/app.py
```

Open:

- API docs: <http://localhost:8000/docs>
- Streamlit UI: <http://localhost:8501>

## API

`POST /detect` accepts multipart image upload with field name `file`.

```bash
curl -F "file=@site.jpg" http://localhost:8000/detect
```

Response:

```json
{
  "detections": [
    { "label": "Hardhat", "confidence": 0.92, "bbox": [10, 20, 100, 200] }
  ],
  "image_width": 1920,
  "image_height": 1080,
  "inference_ms": 12.3
}
```

Optional environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `MODEL_WEIGHTS_PATH` | `model_training/weights/construction-safety-yolo11s.pt` | Custom checkpoint path |
| `MAX_UPLOAD_MB` | `15` | Upload size limit |
| `API_URL` | `http://localhost:8000` | Streamlit backend URL |
