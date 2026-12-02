import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import ExperimentConfig  # noqa: E402


def test_yaml_only():
    cfg = ExperimentConfig.load(ROOT / "configs/experiments/fast.yaml")
    assert cfg.name == "fast"
    assert cfg.train.epochs == 3
    assert cfg.model.dropout == 0.2  # not in the file -> model default


def test_baseline_matches_defaults():
    assert (
        ExperimentConfig.load(ROOT / "configs/experiments/baseline.yaml")
        == ExperimentConfig.load()
    )


def test_cli_overrides_nested_fields_over_yaml():
    cfg = ExperimentConfig.load(
        ROOT / "configs/experiments/fast.yaml",
        "--train.epochs 2 --model.lr 3e-4 --data.slow_features true",
    )
    assert (cfg.train.epochs, cfg.model.lr, cfg.data.slow_features) == (2, 3e-4, True)
    assert (
        cfg.train.batch_size == 1024
    )  # sibling keys from the YAML survive the override
    assert cfg.flat()["train.epochs"] == 2


def test_unknown_yaml_key_rejected(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("train:\n  epochs: 2\n  learning_rate: 0.1\n")
    with pytest.raises(ValueError, match="learning_rate"):
        ExperimentConfig.load(bad)


def test_unknown_cli_flag_rejected():
    with pytest.raises(SystemExit):
        ExperimentConfig.load(None, "--train.learning_rate 0.1")
