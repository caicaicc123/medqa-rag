"""Download the configured embedding model through an accessible HF endpoint."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import urllib.request


MODEL_FILES = [
    "README.md",
    "config.json",
    "config_sentence_transformers.json",
    "model.safetensors",
    "modules.json",
    "sentence_bert_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
    "1_Pooling/config.json",
]


def download_direct_files(model_id: str, endpoint: str, destination: Path) -> None:
    base = f"{endpoint.rstrip('/')}/{model_id}/resolve/main"
    for relative in MODEL_FILES:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file() and target.stat().st_size > 0:
            continue
        print(f"Downloading {relative}", flush=True)
        with urllib.request.urlopen(f"{base}/{relative}", timeout=120) as response:
            with target.open("wb") as handle:
                while True:
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    handle.write(block)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="BAAI/bge-small-zh-v1.5")
    parser.add_argument(
        "--output", default="D:/Medical_Models/bge-small-zh-v1.5"
    )
    parser.add_argument("--endpoint", default=os.getenv("HF_ENDPOINT", "https://hf-mirror.com"))
    args = parser.parse_args()

    os.environ["HF_ENDPOINT"] = args.endpoint
    destination = Path(args.output).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import snapshot_download

        path = snapshot_download(
            repo_id=args.model_id,
            local_dir=str(destination),
            endpoint=args.endpoint,
        )
        print(path)
    except Exception as exc:
        print(f"Hub snapshot failed, using direct mirror files: {exc}")
        download_direct_files(args.model_id, args.endpoint, destination)
        print(destination)


if __name__ == "__main__":
    main()

