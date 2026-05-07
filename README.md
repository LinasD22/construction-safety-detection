# Construction Safety Detection

A FastAPI + Streamlit template for a computer-vision service that detects PPE
(hard hats, vests, …) in construction-site images. The model is intentionally
stubbed so the whole stack is runnable end-to-end before training is finished.

```
.
├── api/
│   ├── main.py              FastAPI app + /detect endpoint
│   ├── schemas.py           Pydantic request / response models
│   ├── config.py            Env-driven settings
│   └── models/
│       └── detector.py      <-- plug your real model in here
├── streamlit_app/
│   └── app.py               Polished UI that calls the API
├── .streamlit/config.toml   Dark theme
└── requirements.txt
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Run the API and the UI in two terminals:

```bash
uvicorn api.main:app --reload --port 8000
```

```bash
streamlit run streamlit_app/app.py
```

Then open:

- API docs: <http://localhost:8000/docs>
- Streamlit UI: <http://localhost:8501>

## API

`POST /detect` — multipart upload, field name `file`.

```bash
curl -F "file=@site.jpg" http://localhost:8000/detect
```

Response:

```json
{
  "detections": [
    { "label": "hardhat", "confidence": 0.92, "bbox": [x1, y1, x2, y2] }
  ],
  "image_width": 1920,
  "image_height": 1080,
  "inference_ms": 12.3
}
```

Other endpoints:

- `GET /health` — liveness + model-loaded flag.
- `GET /docs` — Swagger UI.

## Plugging in your model

Edit only [`api/models/detector.py`](api/models/detector.py). The class has two
methods to fill in:

- `_load(self)` — load weights once at startup.
- `predict(self, image)` — run inference on a single PIL image and return a
  `DetectionResult` (a list of `Detection(label, confidence, bbox)`).

A worked example for Ultralytics YOLO is included as a comment in that file.
The API and the Streamlit UI consume only the dataclass interface, so neither
of them has to change when you swap in the real model.

## Configuration

Environment variables (all optional):

| Variable             | Default | Purpose                          |
| -------------------- | ------- | -------------------------------- |
| `MODEL_WEIGHTS_PATH` | _none_  | Path to your weights file.       |
| `MAX_UPLOAD_MB`      | `15`    | Reject larger uploads with 413.  |
| `API_URL`            | `http://localhost:8000` | Base URL the Streamlit app calls. |
