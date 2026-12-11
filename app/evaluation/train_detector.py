"""CLI: ``uv run --group train python -m app.evaluation.train_detector`` (see docs/training.md).

Fine-tunes a YOLO-nano style detector on the dataset written by ``export_dataset`` and exports it
to ONNX in the layout ``PANELS_ML_OUTPUT_FORMAT=yolov8`` reads. Everything stays on this machine:
runs go to ``samples/training`` and the final model to ``models/`` (both git-ignored).

The weights are for private use. The training tool (Ultralytics) is AGPL and the pseudo-labels come
from the Inkwell-based pipeline, so do not share or serve the result without re-reading ADR 0002.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import Field, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class TrainSettings(BaseSettings):
    """``PANELS_TRAIN_*`` environment variables (also read from ``.env``)."""

    model_config = SettingsConfigDict(env_prefix="PANELS_TRAIN_", env_file=".env", extra="ignore")

    data: Path = Path("samples/dataset/data.yaml")
    runs_dir: Path = Path("samples/training")
    base_model: Path = Path("models/pretrained/yolov8n.pt")
    output_dir: Path = Path("models")
    epochs: int = Field(default=50, gt=0)
    patience: int = Field(default=15, ge=0)  # stop after this many epochs without improvement
    imgsz: int = Field(default=640, gt=0)
    batch: int = Field(default=32, gt=0)
    seed: int = 42
    device: str | None = None  # "0" for the first GPU, "cpu"; empty lets Ultralytics choose

    @field_validator("device", mode="before")
    @classmethod
    def _empty_means_auto(cls, value: object) -> object:
        return None if isinstance(value, str) and not value.strip() else value


def run_name(now: datetime | None = None) -> str:
    return "panels-" + (now or datetime.now(UTC)).strftime("%Y%m%d-%H%M")


def train_args(settings: TrainSettings, name: str) -> dict[str, Any]:
    """Arguments of ``YOLO.train``: one class, so the ``cls`` loss weight plays no part."""
    args: dict[str, Any] = {
        "data": str(settings.data.resolve()),
        "epochs": settings.epochs,
        "patience": settings.patience,
        "imgsz": settings.imgsz,
        "batch": settings.batch,
        "seed": settings.seed,
        "project": str(settings.runs_dir.resolve()),  # never the default ./runs, which is tracked
        "name": name,
        "exist_ok": False,
        "plots": True,
    }
    if settings.device is not None:
        args["device"] = settings.device
    return args


def check_inputs(settings: TrainSettings) -> str | None:
    """A message when something is missing, else None."""
    if not settings.data.is_file():
        return f"{settings.data} not found: run the dataset export first"
    train_images = settings.data.parent / "images" / "train"
    if not train_images.is_dir() or not any(train_images.iterdir()):
        return f"{train_images} is empty: the export wrote no training pages"
    if not settings.base_model.is_file():
        return (
            f"{settings.base_model} not found. Put a pretrained nano model there, e.g. "
            "`uv run --group train python -c \"from ultralytics import YOLO; YOLO('yolov8n.pt')\"` "
            "then move the downloaded yolov8n.pt to that path"
        )
    return None


def train(settings: TrainSettings, name: str) -> Path:
    """Run the training, export the best checkpoint to ONNX and return the copied model path."""
    from ultralytics import YOLO  # noqa: PLC0415  (optional `train` group)

    model = YOLO(str(settings.base_model))
    model.train(**train_args(settings, name))
    best = settings.runs_dir.resolve() / name / "weights" / "best.pt"
    exported = YOLO(str(best)).export(format="onnx", imgsz=settings.imgsz, dynamic=False)
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    target = settings.output_dir / f"{name}.onnx"
    shutil.copyfile(str(exported), target)
    return target


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m app.evaluation.train_detector",
        description="Fine-tune a panel detector on the exported dataset and export it to ONNX.",
    )
    p.add_argument("--name", help="run name (default: panels-<date>-<time>)")
    p.add_argument("--dry-run", action="store_true", help="check the inputs and print the plan")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        settings = TrainSettings()
    except ValidationError as error:
        print(f"Invalid PANELS_TRAIN_* settings:\n{error}", file=sys.stderr)
        return 2
    problem = check_inputs(settings)
    if problem:
        print(f"error: {problem}", file=sys.stderr)
        return 2
    name = args.name or run_name()
    plan = train_args(settings, name)
    print("Training plan:", *(f"  {k} = {v}" for k, v in plan.items()), sep="\n")
    if args.dry_run:
        return 0
    model = train(settings, name)
    print(
        f"\nModel written to {model}. Compare it with the current detector:\n"
        f"  uv run --group ml python -m app.evaluation --corpus samples/dataset/images/test "
        f"--ml-model {model} --detector ml"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
