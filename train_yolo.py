"""Train the construction safety detector on the local YOLO dataset."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO

CLASS_NAMES = [
    "Hardhat",
    "Mask",
    "NO-Hardhat",
    "NO-Mask",
    "NO-Safety Vest",
    "Person",
    "Safety Cone",
    "Safety Vest",
    "machinery",
    "vehicle",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data/css-data")
    parser.add_argument("--model", default="yolo11s.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--project", default="runs/detect")
    parser.add_argument("--name", default="construction-safety-yolo11s")
    parser.add_argument("--device", default=None, help="Use 0 for GPU, cpu for CPU, or omit for auto.")
    parser.add_argument("--fraction", type=float, default=1.0, help="Dataset fraction for training.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--package-dir", default="model_training")
    parser.add_argument("--package-name", default="construction-safety-yolo11s.pt")
    parser.add_argument("--no-package", action="store_true", help="Skip copying the trained model for the app.")
    return parser.parse_args()


def write_local_dataset_yaml(repo_root: Path, data_root: Path) -> Path:
    """Create a YAML file with absolute paths, avoiding stale Ultralytics settings."""
    config_path = repo_root / "configs" / "ppe_data.local.yaml"
    dataset = {
        "path": data_root.as_posix(),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(CLASS_NAMES),
        "names": CLASS_NAMES,
    }
    config_path.write_text(yaml.safe_dump(dataset, sort_keys=False), encoding="utf-8")
    return config_path


def package_training_run(run_dir: Path, package_dir: Path, package_name: str) -> None:
    """Copy the trained checkpoint and compact evidence for the demo app."""
    best_weights = run_dir / "weights" / "best.pt"
    if not best_weights.exists():
        raise FileNotFoundError(f"Training finished but best.pt was not found: {best_weights}")

    weights_dir = package_dir / "weights"
    evidence_dir = package_dir / "evidence"
    weights_dir.mkdir(parents=True, exist_ok=True)
    evidence_dir.mkdir(parents=True, exist_ok=True)

    packaged_weights = weights_dir / package_name
    shutil.copy2(best_weights, packaged_weights)

    evidence_files = [
        "args.yaml",
        "results.csv",
        "results.png",
        "confusion_matrix.png",
        "confusion_matrix_normalized.png",
    ]
    for filename in evidence_files:
        source = run_dir / filename
        if source.exists():
            shutil.copy2(source, evidence_dir / filename)

    print(f"Packaged model: {packaged_weights}")
    print(f"Packaged evidence: {evidence_dir}")


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent
    data_root = (repo_root / args.data_root).resolve()
    if not data_root.exists():
        raise FileNotFoundError(f"Dataset root not found: {data_root}")

    data_yaml = write_local_dataset_yaml(repo_root, data_root)
    project_dir = (repo_root / args.project).resolve()

    train_kwargs = {
        "data": str(data_yaml),
        "epochs": args.epochs,
        "patience": args.patience,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "project": str(project_dir),
        "name": args.name,
        "exist_ok": True,
        "fraction": args.fraction,
        "workers": args.workers,
    }
    if args.device is not None:
        train_kwargs["device"] = args.device

    model = YOLO(args.model)
    model.train(**train_kwargs)
    run_dir = project_dir / args.name

    if not args.no_package:
        package_training_run(
            run_dir=run_dir,
            package_dir=(repo_root / args.package_dir).resolve(),
            package_name=args.package_name,
        )


if __name__ == "__main__":
    main()
