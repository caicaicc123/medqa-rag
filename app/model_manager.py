from __future__ import annotations

import gc
import importlib.util
import logging
import platform
import threading
from pathlib import Path
from typing import Any, Dict, Optional

from app.config import ModelProfile, RuntimeConfig


logger = logging.getLogger(__name__)


class ModelLoadError(RuntimeError):
    pass


class ModelManager:
    """Single-model registry. Only one large model is kept in memory at a time."""

    def __init__(self, config: RuntimeConfig) -> None:
        self.config = config
        self._lock = threading.RLock()
        self._model: Any = None
        self._tokenizer: Any = None
        self._loaded_id: Optional[str] = None
        self._source: Optional[str] = None
        self._loaded_adapter: Optional[str] = None

    @property
    def loaded_id(self) -> Optional[str]:
        return self._loaded_id

    def profile(self, model_id: str) -> ModelProfile:
        try:
            return self.config.models[model_id]
        except KeyError as exc:
            choices = ", ".join(self.config.models)
            raise KeyError(f"未知模型 {model_id!r}，可选值：{choices}") from exc

    def _base_source(self, profile: ModelProfile) -> tuple[Optional[str], str]:
        model_path = Path(profile.model_path).expanduser()
        if (model_path / "config.json").is_file():
            return str(model_path), "local"
        if profile.local_files_only:
            return None, "missing"
        return profile.model_id, "hub"

    def _adapter_source(self, profile: ModelProfile) -> tuple[Optional[str], str]:
        if not profile.adapter_path:
            return None, "not_configured"
        adapter_path = Path(profile.adapter_path).expanduser()
        if (adapter_path / "adapter_config.json").is_file():
            return str(adapter_path), "ready"
        if profile.adapter_required:
            return None, "missing_required"
        return None, "not_found_optional"

    def public_status(self, model_id: str) -> Dict[str, Any]:
        profile = self.profile(model_id)
        source, source_kind = self._base_source(profile)
        adapter, adapter_kind = self._adapter_source(profile)
        return {
            "id": model_id,
            "display_name": profile.display_name,
            "description": profile.description,
            "base_model": profile.model_id,
            "source_kind": source_kind,
            "model_path": profile.model_path,
            "adapter_path": profile.adapter_path,
            "adapter_kind": adapter_kind,
            "load_in_4bit": profile.load_in_4bit,
            "context_window": profile.context_window,
            "default_max_new_tokens": profile.max_new_tokens,
            "available": source is not None
            and adapter_kind != "missing_required",
            "loaded": model_id == self._loaded_id,
            "resolved_source": source,
            "resolved_adapter": adapter,
        }

    def all_status(self) -> list[Dict[str, Any]]:
        return [self.public_status(model_id) for model_id in self.config.models]

    def runtime_status(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "python": platform.python_version(),
            "torch_installed": importlib.util.find_spec("torch") is not None,
            "cuda_available": False,
            "device_name": None,
        }
        if not result["torch_installed"]:
            return result
        try:
            import torch

            result["cuda_available"] = bool(torch.cuda.is_available())
            result["torch_version"] = torch.__version__
            if torch.cuda.is_available():
                result["device_name"] = torch.cuda.get_device_name(0)
        except Exception as exc:  # pragma: no cover - depends on machine setup
            logger.warning("读取 PyTorch 运行状态失败：%s", exc)
            result["error"] = str(exc)
        return result

    def load(self, model_id: str) -> Dict[str, Any]:
        with self._lock:
            profile = self.profile(model_id)
            if self._loaded_id == model_id and self._model is not None:
                return self.public_status(model_id)

            source, source_kind = self._base_source(profile)
            adapter, adapter_kind = self._adapter_source(profile)
            if source is None:
                raise ModelLoadError(
                    f"模型 {model_id} 的本机权重不存在：{profile.model_path}。"
                    "请先下载模型，或将服务器上的模型目录复制到此路径。"
                )
            if adapter_kind == "missing_required":
                raise ModelLoadError(
                    f"模型 {model_id} 要求 LoRA 权重，但未找到：{profile.adapter_path}"
                )

            self.unload()
            logger.info("正在加载模型 %s，来源：%s", model_id, source)

            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except ImportError as exc:
                raise ModelLoadError(
                    "缺少推理依赖。请先运行 scripts/setup_windows.ps1 安装环境。"
                ) from exc

            dtype = self._resolve_dtype(torch, profile.dtype)
            if not torch.cuda.is_available() and profile.dtype in {
                "float16",
                "bfloat16",
            }:
                dtype = torch.float32
            load_kwargs: Dict[str, Any] = {
                "trust_remote_code": profile.trust_remote_code,
                "local_files_only": profile.local_files_only or source_kind == "local",
                "low_cpu_mem_usage": True,
            }
            if dtype is not None:
                load_kwargs["torch_dtype"] = dtype
            attention = profile.attn_implementation
            if attention == "sdpa":
                from packaging.version import Version

                torch_version = Version(torch.__version__.split("+", 1)[0])
                if torch_version < Version("2.1.1"):
                    logger.warning(
                        "当前 PyTorch %s 低于 SDPA 所需的 2.1.1，自动回退到 eager",
                        torch.__version__,
                    )
                    attention = "eager"
            if attention == "flash_attention_2" and not torch.cuda.is_available():
                logger.warning("Flash Attention 2 需要 CUDA，自动回退到 eager")
                attention = "eager"
            load_kwargs["attn_implementation"] = attention

            if profile.load_in_4bit:
                if not torch.cuda.is_available():
                    raise ModelLoadError("4 bit 量化需要 CUDA GPU")
                try:
                    from transformers import BitsAndBytesConfig
                except ImportError as exc:
                    raise ModelLoadError(
                        "启用 4 bit 量化前请安装 bitsandbytes"
                    ) from exc
                compute_dtype = (
                    torch.bfloat16
                    if profile.dtype == "bfloat16"
                    else torch.float16
                )
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=compute_dtype,
                )

            if profile.device == "cpu" or not torch.cuda.is_available():
                if profile.device != "cpu" and not torch.cuda.is_available():
                    logger.warning("CUDA 不可用，模型将使用 CPU 运行")
                load_kwargs["device_map"] = {"": "cpu"}
            elif profile.device == "auto":
                load_kwargs["device_map"] = "auto"
            else:
                device_index = 0 if profile.device in {"cuda", "cuda:0"} else profile.device
                load_kwargs["device_map"] = {"": device_index}

            tokenizer_source = source
            if adapter and (Path(adapter) / "tokenizer_config.json").is_file():
                tokenizer_source = adapter

            try:
                tokenizer = AutoTokenizer.from_pretrained(
                    tokenizer_source,
                    trust_remote_code=profile.trust_remote_code,
                    local_files_only=load_kwargs["local_files_only"],
                    use_fast=True,
                )
                model = AutoModelForCausalLM.from_pretrained(source, **load_kwargs)

                if adapter:
                    try:
                        from peft import PeftModel
                    except ImportError as exc:
                        raise ModelLoadError(
                            "检测到 LoRA 权重，但未安装 peft"
                        ) from exc
                    logger.info("加载 LoRA adapter：%s", adapter)
                    model = PeftModel.from_pretrained(model, adapter)
            except ModelLoadError:
                raise
            except Exception as exc:
                raise ModelLoadError(
                    f"加载模型 {model_id} 失败：{type(exc).__name__}: {exc}"
                ) from exc

            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token
            model.eval()

            self._model = model
            self._tokenizer = tokenizer
            self._loaded_id = model_id
            self._source = source
            self._loaded_adapter = adapter
            logger.info("模型 %s 加载完成", model_id)
            return self.public_status(model_id)

    @staticmethod
    def _resolve_dtype(torch: Any, dtype_name: str) -> Optional[Any]:
        return {
            "auto": None,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }[dtype_name]

    def get_loaded(self) -> tuple[Any, Any, ModelProfile]:
        with self._lock:
            if self._model is None or self._tokenizer is None or self._loaded_id is None:
                raise ModelLoadError("模型尚未加载")
            return self._model, self._tokenizer, self.profile(self._loaded_id)

    def unload(self) -> None:
        with self._lock:
            self._model = None
            self._tokenizer = None
            self._loaded_id = None
            self._source = None
            self._loaded_adapter = None
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
