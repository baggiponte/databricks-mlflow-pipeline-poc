"""Experiment configuration: versioned YAML file + CLI overrides, validated with pydantic-settings.

Precedence (highest first): CLI overrides (`--train.epochs 2`) > YAML file > model defaults.
"""

from __future__ import annotations

import shlex
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)


class Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DataConfig(Section):
    n_customers: int = Field(15_000, gt=0)
    seed: int = 42
    slow_features: bool = True  # deliberately naive month encoding (bottleneck demo)


class ModelConfig(Section):
    hidden_1: int = Field(128, gt=0)
    hidden_2: int = Field(64, gt=0)
    dropout: float = Field(0.2, ge=0, lt=1)
    lr: float = Field(1e-3, gt=0)


class TrainConfig(Section):
    batch_size: int = Field(512, gt=0)
    epochs: int = Field(8, gt=0)
    seed: int = 7


class ExperimentConfig(BaseSettings):
    model_config = SettingsConfigDict(extra="forbid", cli_prog_name="experiment")

    name: str = "baseline"
    data: DataConfig = DataConfig()
    model: ModelConfig = ModelConfig()
    train: TrainConfig = TrainConfig()

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        **_: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Only explicit inputs: no env vars / dotenv leaking into an experiment.
        return (init_settings,)

    @classmethod
    def load(
        cls, path: str | Path | None = None, overrides: str | Sequence[str] = ()
    ) -> ExperimentConfig:
        """`overrides` is either argv-style tokens or a single shell-like string (split with shlex)."""
        args = shlex.split(overrides) if isinstance(overrides, str) else list(overrides)
        file_values: dict[str, Any] = (
            YamlConfigSettingsSource(cls, yaml_file=path)() if path else {}
        )
        # The CLI source is prepended by pydantic-settings, so it wins over the YAML values passed as init kwargs.
        return cls(**file_values, _cli_parse_args=args)

    def flat(self) -> dict[str, Any]:
        """`{"train.lr": 0.001, ...}` for mlflow.log_params."""
        out: dict[str, Any] = {}
        for key, value in self.model_dump().items():
            if isinstance(value, dict):
                out.update({f"{key}.{k}": v for k, v in value.items()})
            else:
                out[key] = value
        return out
