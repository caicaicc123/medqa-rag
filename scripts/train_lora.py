"""Train a local LoRA adapter for cMedQA2 medical answer generation."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, Iterator, List


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.prompt import build_system_prompt  # noqa: E402
from app.rag.naive_rag import build_rag_messages  # noqa: E402


def iter_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        default=str(ROOT / "models" / "Qwen2.5-0.5B-Instruct"),
    )
    parser.add_argument(
        "--data-dir",
        default=str(ROOT / "data" / "processed" / "cMedQA2"),
    )
    parser.add_argument(
        "--output-dir",
        default=str(
            ROOT / "outputs" / "qwen2.5-0.5b-medical-lora"
        ),
    )
    parser.add_argument("--max-seq-length", type=int, default=384)
    parser.add_argument("--per-device-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument(
        "--rag-sft-file",
        default=None,
        help="Use RAG-aware records containing question, answer, and evidence.",
    )
    parser.add_argument(
        "--init-adapter",
        default=None,
        help="Continue training from an existing PEFT LoRA adapter.",
    )
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--logging-steps", type=int, default=20)
    parser.add_argument("--save-steps", type=int, default=1000)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--version", default="v1.4.0")
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument(
        "--no-gradient-checkpointing",
        action="store_true",
    )
    parser.add_argument(
        "--compact-rag-prompt",
        action="store_true",
        help=(
            "Use a short training prompt that preserves the question and all "
            "five evidence blocks under the 512-token budget."
        ),
    )
    args = parser.parse_args()

    try:
        import torch
        from peft import LoraConfig, get_peft_model
        from torch.utils.data import Dataset
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise SystemExit(
            "Install torch, transformers, peft, and accelerate first."
        ) from exc

    data_dir = Path(args.data_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    torch.set_num_threads(max(1, args.threads))
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")

    records = []
    if args.rag_sft_file:
        for row in iter_jsonl(Path(args.rag_sft_file).resolve()):
            question = str(row.get("question") or "").strip()
            answer = str(row.get("answer") or "").strip()
            evidence = row.get("evidence")
            if question and answer and isinstance(evidence, list) and evidence:
                records.append(
                    {
                        "question": question,
                        "answer": answer,
                        "evidence": evidence,
                    }
                )
    else:
        questions = {
            str(row["question_id"]): row["content"]
            for row in iter_jsonl(data_dir / "questions.jsonl")
        }
        answers = {
            str(row["answer_id"]): row["content"]
            for row in iter_jsonl(data_dir / "answers.jsonl")
        }
        for pair in iter_jsonl(data_dir / "train_positive_pairs.jsonl"):
            question = questions.get(str(pair.get("question_id", "")))
            answer = answers.get(str(pair.get("answer_id", "")))
            if question and answer:
                records.append(
                    {
                        "question": question,
                        "answer": answer,
                        "evidence": None,
                    }
                )
    if not records:
        raise SystemExit("No valid training QA pairs found")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        local_files_only=True,
        trust_remote_code=False,
        use_fast=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    system_prompt = build_system_prompt()

    class MedicalDataset(Dataset):
        def __len__(self) -> int:
            return len(records)

        def __getitem__(self, index: int) -> Dict[str, List[int]]:
            record = records[index]
            question = record["question"]
            answer = record["answer"]
            citation_number = None
            prompt_budget = max(1, args.max_seq_length - 32)
            if record["evidence"]:
                evidence = list(record["evidence"])
                citation_number = index % len(evidence) + 1
                evidence = (
                    evidence[citation_number - 1 :]
                    + evidence[: citation_number - 1]
                )
                for evidence_chars in (80, 64, 48, 32, 24, 16):
                    messages = build_rag_messages(
                        [{"role": "user", "content": question}],
                        evidence,
                        compact=args.compact_rag_prompt,
                        max_chars_per_hit=evidence_chars,
                    )
                    prompt = tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    prompt_ids = tokenizer(
                        prompt,
                        add_special_tokens=False,
                    ).input_ids
                    if len(prompt_ids) <= prompt_budget:
                        break
            else:
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": question},
                ]
                prompt = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                prompt_ids = tokenizer(
                    prompt,
                    add_special_tokens=False,
                ).input_ids
            answer_ids = tokenizer(
                answer.strip(),
                add_special_tokens=False,
            ).input_ids
            if len(prompt_ids) > prompt_budget:
                raise ValueError(
                    "RAG prompt exceeds the reserved prompt budget: "
                    f"{len(prompt_ids)} > {prompt_budget}"
                )
            answer_budget = max(16, args.max_seq_length - len(prompt_ids))
            if citation_number is not None:
                citation_ids = tokenizer(
                    f" [{citation_number}]",
                    add_special_tokens=False,
                ).input_ids
                eos_ids = tokenizer(
                    tokenizer.eos_token,
                    add_special_tokens=False,
                ).input_ids
                content_budget = max(
                    1,
                    answer_budget - len(citation_ids) - len(eos_ids),
                )
                answer_ids = (
                    answer_ids[:content_budget]
                    + citation_ids
                    + eos_ids
                )
            else:
                answer_ids = answer_ids[:answer_budget]
                answer_ids.append(tokenizer.eos_token_id)
            input_ids = prompt_ids + answer_ids
            labels = [-100] * len(prompt_ids) + answer_ids
            return {
                "input_ids": input_ids,
                "attention_mask": [1] * len(input_ids),
                "labels": labels,
            }

    class CausalLMCollator:
        def __call__(self, features: List[Dict[str, List[int]]]) -> Dict[str, Any]:
            max_length = max(len(feature["input_ids"]) for feature in features)
            input_ids = []
            attention_mask = []
            labels = []
            for feature in features:
                padding = max_length - len(feature["input_ids"])
                input_ids.append(
                    feature["input_ids"]
                    + [tokenizer.pad_token_id] * padding
                )
                attention_mask.append(
                    feature["attention_mask"] + [0] * padding
                )
                labels.append(feature["labels"] + [-100] * padding)
            return {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(
                    attention_mask,
                    dtype=torch.long,
                ),
                "labels": torch.tensor(labels, dtype=torch.long),
            }

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    load_kwargs: Dict[str, Any] = {
        "local_files_only": True,
        "trust_remote_code": False,
        "torch_dtype": dtype,
        "attn_implementation": "sdpa",
    }
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            **load_kwargs,
        )
    except ImportError as exc:
        if "SDPA" not in str(exc):
            raise
        load_kwargs["attn_implementation"] = "eager"
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            **load_kwargs,
        )
    model.config.use_cache = False
    if args.init_adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(
            model,
            args.init_adapter,
            is_trainable=True,
        )
    else:
        model = get_peft_model(
            model,
            LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=[
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                ],
            ),
        )
    if (
        not args.no_gradient_checkpointing
        and hasattr(model, "enable_input_require_grads")
    ):
        model.enable_input_require_grads()
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        fp16=torch.cuda.is_available(),
        bf16=False,
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        gradient_checkpointing=not args.no_gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch",
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        max_grad_norm=1.0,
        report_to=[],
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        remove_unused_columns=False,
        seed=42,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=MedicalDataset(),
        data_collator=CausalLMCollator(),
    )
    started = time.perf_counter()
    result = trainer.train(
        resume_from_checkpoint=(
            str(Path(args.resume_from_checkpoint).resolve())
            if args.resume_from_checkpoint
            else None
        )
    )
    elapsed = time.perf_counter() - started
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(output_dir)
    summary = {
        "version": args.version,
        "model": args.model_path,
        "rag_sft_file": (
            str(Path(args.rag_sft_file).resolve())
            if args.rag_sft_file
            else None
        ),
        "init_adapter": args.init_adapter,
        "train_pairs": len(records),
        "max_seq_length": args.max_seq_length,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "epochs": args.num_train_epochs,
        "max_steps": args.max_steps,
        "elapsed_seconds": elapsed,
        "train_metrics": result.metrics,
        "compact_rag_prompt": args.compact_rag_prompt,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
