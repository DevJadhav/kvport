"""Typed, frozen experiment configuration. Unknown keys fail; no hidden paper defaults."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from kvport.envfile import load_envfile

load_envfile()

ROOT = Path(os.environ.get("KVPORT_ROOT", Path(__file__).resolve().parents[2]))
CONFIGS = ROOT / "configs"
SPECS = ROOT / "specs"


class FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelConfig(FrozenModel):
    repo_id: str
    revision: str = Field(min_length=7)
    tokenizer_repo_id: str
    tokenizer_revision: str = Field(min_length=7)
    dtype: Literal["bfloat16"] = "bfloat16"
    attention_backend: Literal["eager", "sdpa"] = "eager"
    expected_layers: int
    expected_kv_heads: int
    expected_query_heads: int
    expected_head_dim: int
    expected_hidden_size: int
    expected_rope_theta: float
    rope_scaling: dict[str, Any] | None = None
    qk_norm: bool
    adds_bos: bool
    capture_point: Literal["post_rope", "post_qk_norm_post_rope"]
    text_decoder_only: bool = False

    @model_validator(mode="after")
    def revision_not_main(self) -> ModelConfig:
        if self.revision.lower() == "main" or self.tokenizer_revision.lower() == "main":
            raise ValueError("revisions must be commit shas, never 'main'")
        return self

    @model_validator(mode="after")
    def capture_point_matches_qk_norm(self) -> ModelConfig:
        expected = "post_qk_norm_post_rope" if self.qk_norm else "post_rope"
        if self.capture_point != expected:
            raise ValueError(
                f"capture_point={self.capture_point!r} inconsistent with qk_norm={self.qk_norm!r}; "
                f"expected {expected!r}"
            )
        return self


class DataConfig(FrozenModel):
    repo_id: str = "HuggingFaceFW/fineweb-edu"
    revision: str = Field(min_length=7)
    subset: str = "sample-10BT"
    train_docs: int = 500
    selection_docs: int = 100
    dev_docs: int = 100
    test_docs: int = 256
    target_seq_len: int = 1024
    calibration_stride: int = 4
    split_seed: int = 20260825


class MapperConfig(FrozenModel):
    kind: Literal[
        "identity",
        "norm_rescaled",
        "random_orthogonal",
        "ridge",
        "lowrank",
        "kronecker",
        "paper_mlp",
        "residual_mlp",
    ]
    top_k: int = Field(ge=1, le=64)
    ridge_lambda: float = Field(default=0.01, ge=0.0)
    transport: Literal["endpoint", "strict_prefix", "overlap", "index_aligned", "replicate"] = (
        "endpoint"
    )
    rope_policy: Literal["strip_apply", "coupled", "strip_no_reapply"] = "strip_apply"
    hidden_dims: tuple[int, ...] = (1024, 1024)
    alpha: float = 1.0
    beta: float = 0.0
    gamma: float = 0.0
    rank: int | None = None
    zero_init_last: bool = True


class OptimizerConfig(FrozenModel):
    name: Literal["adam"] = "adam"
    lr: float = 1e-3
    betas: tuple[float, float] = (0.9, 0.999)
    epochs: int = 20
    batch_size: int = 4096
    early_stop_patience: int = 3
    grad_clip: float | None = None


class EvalConfig(FrozenModel):
    split: Literal["smoke", "selection", "dev", "audit", "test"]
    context_lengths: tuple[int, ...] = (1024,)
    bootstrap_replicates: int = 10_000
    alpha: float = 0.05
    holm_family: tuple[str, ...] = ()
    conditions: tuple[str, ...] = ("floor", "ceiling", "candidate")
    require_signed_candidate: bool = False


class TrainerConfig(FrozenModel):
    wave: str
    gpu_type: Literal["A100-80GB", "H100"]
    gpus_per_container: int = Field(ge=1, le=2)
    max_containers: int = Field(ge=1, le=10)
    timeout_s: int = 10_800
    seed: int

    @model_validator(mode="after")
    def cap(self) -> TrainerConfig:
        if self.gpus_per_container * self.max_containers > 10:
            raise ValueError("project-wide GPU cap")
        return self


class RunConfig(FrozenModel):
    source: ModelConfig
    target: ModelConfig
    data: DataConfig
    mapper: MapperConfig
    optimizer: OptimizerConfig | None = None
    evaluation: EvalConfig
    trainer: TrainerConfig

    @model_validator(mode="after")
    def frozen_test_rule(self) -> RunConfig:
        if self.evaluation.split == "test" and not self.evaluation.require_signed_candidate:
            raise ValueError("test split requires a signed candidate registry")
        if self.mapper.kind in ("paper_mlp", "residual_mlp") and self.optimizer is None:
            raise ValueError("MLP mappers require OptimizerConfig")
        return self


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open() as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"expected mapping in {path}")
    return data


def load_model_config(name: str) -> ModelConfig:
    return ModelConfig.model_validate(load_yaml(CONFIGS / "model" / f"{name}.yaml"))


def load_data_config(name: str) -> DataConfig:
    raw = load_yaml(CONFIGS / "data" / f"{name}.yaml")
    allowed = set(DataConfig.model_fields)
    return DataConfig.model_validate({k: v for k, v in raw.items() if k in allowed})


def iter_model_configs() -> dict[str, ModelConfig]:
    out: dict[str, ModelConfig] = {}
    for path in sorted((CONFIGS / "model").glob("*.yaml")):
        out[path.stem] = ModelConfig.model_validate(load_yaml(path))
    return out
