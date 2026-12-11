import sys
import types
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from app.evaluation import train_detector as td


def settings(tmp_path: Path, **kw: Any) -> td.TrainSettings:
    return td.TrainSettings(
        _env_file=None,
        data=tmp_path / "ds" / "data.yaml",
        runs_dir=tmp_path / "runs",
        base_model=tmp_path / "yolov8n.pt",
        output_dir=tmp_path / "models",
        **kw,
    )


def prepare(tmp_path: Path) -> None:
    (tmp_path / "ds" / "images" / "train").mkdir(parents=True)
    (tmp_path / "ds" / "images" / "train" / "a.png").write_bytes(b"x")
    (tmp_path / "ds" / "data.yaml").write_text("names: {0: panel}\n")
    (tmp_path / "yolov8n.pt").write_bytes(b"x")


def test_run_name_and_args_keep_runs_out_of_the_tracked_folder(tmp_path: Path) -> None:
    assert td.run_name(datetime(2026, 12, 11, 9, 5, tzinfo=UTC)) == "panels-20261211-0905"
    args = td.train_args(settings(tmp_path, device="0"), "n")
    assert args["project"] == str((tmp_path / "runs").resolve())
    assert (args["epochs"], args["imgsz"], args["device"]) == (50, 640, "0")
    assert "device" not in td.train_args(settings(tmp_path), "n")


def test_inputs_are_checked(tmp_path: Path) -> None:
    s = settings(tmp_path)
    assert "export" in str(td.check_inputs(s))
    prepare(tmp_path)
    assert td.check_inputs(s) is None
    (tmp_path / "yolov8n.pt").unlink()
    assert "pretrained" in str(td.check_inputs(s))
    (tmp_path / "ds" / "images" / "train" / "a.png").unlink()
    assert "empty" in str(td.check_inputs(s))


def test_train_exports_and_copies_the_best_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepare(tmp_path)
    calls: list[tuple[str, dict[str, Any]]] = []

    class FakeYolo:
        def __init__(self, path: str) -> None:
            self.path = path

        def train(self, **kw: Any) -> None:
            calls.append(("train", kw))

        def export(self, **kw: Any) -> str:
            calls.append(("export", {"from": self.path, **kw}))
            onnx = tmp_path / "best.onnx"
            onnx.write_bytes(b"onnx")
            return str(onnx)

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=FakeYolo))
    target = td.train(settings(tmp_path), "run1")
    assert target == tmp_path / "models" / "run1.onnx"
    assert target.read_bytes() == b"onnx"
    assert calls[0][0] == "train"
    assert calls[1][1]["from"].endswith("run1/weights/best.pt")
    assert calls[1][1]["format"] == "onnx"


def test_main_dry_run_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    assert td.main(["--dry-run"]) == 2  # nothing exported yet
    prepare(tmp_path)
    monkeypatch.setenv("PANELS_TRAIN_DATA", str(tmp_path / "ds" / "data.yaml"))
    monkeypatch.setenv("PANELS_TRAIN_BASE_MODEL", str(tmp_path / "yolov8n.pt"))
    assert td.main(["--dry-run", "--name", "x"]) == 0
    assert "name = x" in capsys.readouterr().out
    monkeypatch.setenv("PANELS_TRAIN_EPOCHS", "0")
    assert td.main(["--dry-run"]) == 2
