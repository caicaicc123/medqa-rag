from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import Any, AsyncIterator, Dict, List, Optional

from app.config import RuntimeConfig
from app.model_manager import ModelLoadError, ModelManager
from app.prompt import build_system_prompt


logger = logging.getLogger(__name__)


class ChatValidationError(ValueError):
    pass


class InferenceService:
    def __init__(self, config: RuntimeConfig) -> None:
        self.config = config
        self.manager = ModelManager(config)
        self._inference_lock = asyncio.Lock()

    async def switch_model(self, model_id: str) -> Dict[str, Any]:
        async with self._inference_lock:
            return await asyncio.to_thread(self.manager.load, model_id)

    async def preload_default(self) -> Dict[str, Any]:
        return await self.switch_model(self.config.app.default_model)

    async def stream_chat(
        self,
        model_id: str,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        max_new_tokens: Optional[int] = None,
        system_prompt: Optional[str] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        async with self._inference_lock:
            started = time.perf_counter()
            profile = self.manager.profile(model_id)
            try:
                if self.manager.loaded_id != model_id:
                    await asyncio.to_thread(self.manager.load, model_id)
                model, tokenizer, _ = self.manager.get_loaded()
                prompt, inputs = await asyncio.to_thread(
                    self._prepare_inputs,
                    tokenizer,
                    messages,
                    profile.context_window,
                    max_new_tokens or profile.max_new_tokens,
                    system_prompt,
                )
                streamer, worker, errors = await asyncio.to_thread(
                    self._start_generation,
                    model,
                    tokenizer,
                    prompt,
                    inputs,
                    temperature,
                    top_p,
                    max_new_tokens,
                    profile,
                )
            except Exception as exc:
                logger.exception("启动模型推理失败")
                yield {"type": "error", "message": str(exc)}
                return

            yield {
                "type": "start",
                "model": model_id,
                "display_name": profile.display_name,
            }

            iterator = iter(streamer)
            try:
                while True:
                    chunk = await asyncio.to_thread(self._next_chunk, iterator)
                    if chunk is _STREAM_END:
                        break
                    if chunk:
                        yield {"type": "delta", "content": chunk}
            except asyncio.CancelledError:
                logger.info("客户端断开，停止输出")
                if hasattr(streamer, "stop"):
                    streamer.stop()
                raise
            finally:
                await asyncio.to_thread(worker.join, 5)

            if errors:
                yield {
                    "type": "error",
                    "message": f"模型生成失败：{type(errors[0]).__name__}: {errors[0]}",
                }
                return

            yield {
                "type": "done",
                "model": model_id,
                "elapsed_seconds": round(time.perf_counter() - started, 2),
            }

    def _prepare_inputs(
        self,
        tokenizer: Any,
        messages: List[Dict[str, str]],
        context_window: int,
        requested_max_new_tokens: int,
        system_prompt: Optional[str] = None,
    ) -> tuple[str, Dict[str, Any]]:
        max_new_tokens = min(
            max(requested_max_new_tokens, 32),
            min(2048, context_window // 2),
        )
        history_limit = self.config.app.max_history_turns * 2
        clean_messages = [
            {"role": item["role"], "content": item["content"].strip()}
            for item in messages
            if item.get("content", "").strip()
        ][-history_limit:]

        if not clean_messages or clean_messages[-1]["role"] != "user":
            raise ChatValidationError("最后一条消息必须是用户问题")

        working = [
            {
                "role": "system",
                "content": system_prompt or build_system_prompt(),
            }
        ] + clean_messages
        token_budget = max(128, context_window - max_new_tokens)

        while True:
            prompt = tokenizer.apply_chat_template(
                working,
                tokenize=False,
                add_generation_prompt=True,
            )
            input_ids = tokenizer(
                prompt,
                return_tensors="pt",
                add_special_tokens=False,
            )
            if input_ids["input_ids"].shape[-1] <= token_budget:
                break
            if len(working) <= 2:
                raise ChatValidationError(
                    "当前问题过长，超过模型上下文限制，请缩短问题后重试"
                )
            remove_count = 2 if len(working) >= 3 else 1
            del working[1 : 1 + remove_count]

        inputs = {
            "input_ids": input_ids["input_ids"],
            "attention_mask": input_ids.get(
                "attention_mask",
                input_ids["input_ids"].new_ones(input_ids["input_ids"].shape),
            ),
        }
        return prompt, inputs

    def _start_generation(
        self,
        model: Any,
        tokenizer: Any,
        prompt: str,
        inputs: Dict[str, Any],
        temperature: Optional[float],
        top_p: Optional[float],
        max_new_tokens: Optional[int],
        profile: Any,
    ) -> tuple[Any, threading.Thread, List[BaseException]]:
        import torch
        from transformers import TextIteratorStreamer

        output_limit = min(
            max_new_tokens or profile.max_new_tokens,
            2048,
            profile.context_window // 2,
        )
        rounded_temperature = (
            profile.temperature if temperature is None else float(temperature)
        )
        streamer = TextIteratorStreamer(
            tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
            timeout=float(self.config.app.request_timeout_seconds),
        )
        errors: List[BaseException] = []
        input_device = model.get_input_embeddings().weight.device
        moved_inputs = {
            key: value.to(input_device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }

        generation_kwargs: Dict[str, Any] = {
            **moved_inputs,
            "streamer": streamer,
            "max_new_tokens": output_limit,
            "do_sample": rounded_temperature > 0.01,
            "repetition_penalty": profile.repetition_penalty,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "use_cache": True,
        }
        if generation_kwargs["do_sample"]:
            generation_kwargs.update(
                temperature=max(rounded_temperature, 0.01),
                top_p=profile.top_p if top_p is None else float(top_p),
                top_k=profile.top_k,
            )
        if profile.no_repeat_ngram_size > 0:
            generation_kwargs["no_repeat_ngram_size"] = profile.no_repeat_ngram_size

        def generate() -> None:
            try:
                with torch.inference_mode():
                    model.generate(**generation_kwargs)
            except BaseException as exc:  # propagate worker failures to async stream
                errors.append(exc)
                logger.exception("模型生成线程异常")
            finally:
                if hasattr(streamer, "end"):
                    streamer.end()

        worker = threading.Thread(
            target=generate,
            name="qwen-generation",
            daemon=True,
        )
        worker.start()
        return streamer, worker, errors

    @staticmethod
    def _next_chunk(iterator: Any) -> Any:
        try:
            return next(iterator)
        except StopIteration:
            return _STREAM_END


_STREAM_END = object()
