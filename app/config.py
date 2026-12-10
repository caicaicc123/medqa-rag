from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError, field_validator


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "models.yaml"
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


class AppOptions(BaseModel):
    default_model: str = "local"
    max_history_turns: int = Field(default=12, ge=1, le=100)
    request_timeout_seconds: int = Field(default=300, ge=30, le=3600)


class ModelProfile(BaseModel):
    display_name: str
    description: str = ""
    model_id: str
    model_path: str
    adapter_path: str = ""
    adapter_required: bool = False
    rag_aware_lora: bool = False
    device: str = "auto"
    dtype: str = "float16"
    attn_implementation: str = "sdpa"
    load_in_4bit: bool = False
    local_files_only: bool = True
    trust_remote_code: bool = False
    max_new_tokens: int = Field(default=512, ge=32, le=8192)
    context_window: int = Field(default=4096, ge=512, le=131072)
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    top_k: int = Field(default=20, ge=1, le=200)
    repetition_penalty: float = Field(default=1.05, ge=0.5, le=2.0)
    no_repeat_ngram_size: int = Field(default=4, ge=0, le=16)

    @field_validator("dtype")
    @classmethod
    def validate_dtype(cls, value: str) -> str:
        normalized = value.lower()
        if normalized not in {"auto", "float16", "bfloat16", "float32"}:
            raise ValueError("dtype 必须是 auto、float16、bfloat16 或 float32")
        return normalized

    @field_validator("device")
    @classmethod
    def validate_device(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in {"auto", "cpu", "cuda", "cuda:0"}:
            raise ValueError("device 必须是 auto、cpu、cuda 或 cuda:0")
        return normalized

    @field_validator("attn_implementation")
    @classmethod
    def validate_attention(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in {"eager", "sdpa", "flash_attention_2"}:
            raise ValueError(
                "attn_implementation 必须是 eager、sdpa 或 flash_attention_2"
            )
        return normalized


class RetrievalOptions(BaseModel):
    enabled: bool = True
    embedding_model_path: str
    index_dir: str
    device: str = "cpu"
    top_k: int = Field(default=5, ge=1, le=20)
    query_prefix: str = ""
    multi_channel: bool = True
    dense_candidates: int = Field(default=50, ge=5, le=500)
    lexical_candidates: int = Field(default=50, ge=5, le=500)
    rrf_k: int = Field(default=60, ge=1, le=1000)
    dense_weight: float = Field(default=1.0, gt=0.0, le=10.0)
    lexical_weight: float = Field(default=1.0, gt=0.0, le=10.0)


class RuntimeConfig(BaseModel):
    app: AppOptions
    models: Dict[str, ModelProfile]
    retrieval: RetrievalOptions

    def model_choices(self) -> Dict[str, ModelProfile]:
        return self.models


class ConfigError(RuntimeError):
    pass


def _expand_environment(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _expand_environment(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_environment(item) for item in value]
    if not isinstance(value, str):
        return value

    def replace(match: re.Match[str]) -> str:
        variable = match.group(1)
        fallback = match.group(2) or ""
        return os.environ.get(variable, fallback)

    return _ENV_PATTERN.sub(replace, value)


def load_config(config_path: Optional[Path] = None) -> RuntimeConfig:
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    selected_path = config_path or Path(
        os.environ.get("MEDICAL_QA_CONFIG", DEFAULT_CONFIG_PATH)
    )

    if not selected_path.is_absolute():
        selected_path = (PROJECT_ROOT / selected_path).resolve()
    if not selected_path.exists():
        raise ConfigError(f"找不到配置文件：{selected_path}")

    try:
        raw = yaml.safe_load(selected_path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"读取配置失败：{exc}") from exc

    try:
        config = RuntimeConfig.model_validate(_expand_environment(raw))
    except ValidationError as exc:
        raise ConfigError(f"配置格式不正确：\n{exc}") from exc

    if config.app.default_model not in config.models:
        raise ConfigError(
            f"default_model={config.app.default_model!r} 不在 models 配置中"
        )
    if not config.models:
        raise ConfigError("models 配置不能为空")
    return config
