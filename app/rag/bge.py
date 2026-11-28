"""Minimal BGE encoder using Transformers without SentenceTransformers."""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence


class BGEEncoder:
    def __init__(self, model_path: str, device: str = "cpu") -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self.device = torch.device(device)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            local_files_only=Path(model_path).exists(),
            trust_remote_code=False,
        )
        self.model = AutoModel.from_pretrained(
            model_path,
            local_files_only=Path(model_path).exists(),
            trust_remote_code=False,
            torch_dtype=dtype,
        )
        self.model.to(self.device)
        self.model.eval()

    def encode(self, texts: Sequence[str], batch_size: int = 32) -> List[List[float]]:
        vectors = []
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            inputs = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            with self._torch.inference_mode():
                output = self.model(**inputs).last_hidden_state[:, 0]
                output = self._torch.nn.functional.normalize(output, p=2, dim=1)
            vectors.extend(output.float().cpu().tolist())
        return vectors
