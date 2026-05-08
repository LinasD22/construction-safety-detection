# Model Training Artifact

This folder contains the trained model artifact used by the FastAPI demo.

## Packaged Model

- `weights/construction-safety-yolo11s.pt`

The API loads this checkpoint by default through `api/config.py`, so another
developer can clone the repository, install dependencies, start FastAPI, and run
the Streamlit client without retraining.

## Training Evidence

Compact training outputs are stored in `evidence/`:

- `args.yaml`
- `results.csv`
- `results.png`
- `confusion_matrix.png`

The raw dataset and full training run folder are intentionally not committed.

## Reproduce Training

```bash
python train_yolo.py --model yolo11s.pt --epochs 100 --patience 20 --imgsz 640 --batch 16 --device 0 --name construction-safety-yolo11s
```
