"""Evaluate direct Qwen answer selection on the official cMedQA2 test labels."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
import re
from pathlib import Path
import sys
import time
from typing import Any, Dict, Iterator, List, Set


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


SYSTEM_PROMPT = """你是医学问答评估助手。给定一个医学问题和若干候选回答，
请选择所有符合问题、医学知识正确的候选回答。只输出候选编号组成的JSON数组，
例如 [3,27]。不要解释，不要输出候选原文。"""


def iter_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def parse_indices(text: str, candidate_count: int) -> Set[int]:
    match = re.search(r"\[[^\]]*\]", text, re.DOTALL)
    payload = match.group(0) if match else text
    indices = {
        int(value)
        for value in re.findall(r"\d+", payload)
        if 1 <= int(value) <= candidate_count
    }
    return indices


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--processed-dir",
        default=str(ROOT / "data" / "processed" / "cMedQA2"),
    )
    parser.add_argument(
        "--profile",
        choices=["local", "server"],
        default="server",
        help="Formal evaluation must use server Qwen2.5-7B",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--model-id", default=None)
    parser.add_argument(
        "--candidate-max-chars",
        type=int,
        default=0,
        help="0 keeps complete candidate text",
    )
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--max-input-tokens", type=int, default=32000)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default=None)
    parser.add_argument("--metrics", default=None)
    args = parser.parse_args()

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit("Install torch and transformers first.") from exc

    processed = Path(args.processed_dir).resolve()
    questions = {
        row["question_id"]: row["content"]
        for row in iter_jsonl(processed / "questions.jsonl")
    }
    answers = {
        row["answer_id"]: row["content"]
        for row in iter_jsonl(processed / "answers.jsonl")
    }
    candidates_by_question: Dict[str, List[Dict[str, Any]]] = {}
    for row in iter_jsonl(processed / "test_candidate_labels.jsonl"):
        candidates_by_question.setdefault(row["question_id"], []).append(row)
    for rows in candidates_by_question.values():
        rows.sort(key=lambda item: int(item["candidate_index"]))

    cases = [
        {
            "question_id": question_id,
            "question": questions[question_id],
            "candidates": rows,
            "gold_indices": {
                int(row["candidate_index"]) + 1
                for row in rows
                if int(row["label"]) == 1
            },
        }
        for question_id, rows in candidates_by_question.items()
        if question_id in questions
    ]
    cases.sort(key=lambda item: int(item["question_id"]))
    if args.limit is not None:
        cases = cases[: args.limit]

    if args.model_path:
        model_path = args.model_path
        model_id = args.model_id or Path(model_path).name
        dtype_name = os.getenv("EVAL_DTYPE", "bfloat16")
    else:
        from app.config import load_config

        config = load_config()
        profile = config.models[args.profile]
        model_path = profile.model_path
        model_id = profile.model_id
        dtype_name = profile.dtype
    if not Path(model_path, "config.json").is_file():
        raise SystemExit(f"Model not found: {model_path}")

    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }.get(dtype_name, torch.float16)
    if not torch.cuda.is_available() and dtype in {torch.float16, torch.bfloat16}:
        dtype = torch.float32

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=False,
        use_fast=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    load_kwargs: Dict[str, Any] = {
        "local_files_only": True,
        "trust_remote_code": False,
        "torch_dtype": dtype,
        "attn_implementation": "eager",
    }
    if args.device == "auto":
        load_kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        **load_kwargs,
    )
    if args.device != "auto":
        model.to(args.device)
    model.eval()

    if args.output:
        output_path = Path(args.output).resolve()
    else:
        suffix = "server" if args.profile == "server" else "local0.5b"
        output_path = (
            ROOT
            / "artifacts"
            / "evaluation"
            / f"v1.0.0_cmedqa_selection_{suffix}.jsonl"
        ).resolve()
    if args.metrics:
        metrics_path = Path(args.metrics).resolve()
    else:
        filename = (
            "v1.0.0_cmedqa_selection.json"
            if args.profile == "server"
            else "v1.0.0_cmedqa_selection_local0.5b.json"
        )
        metrics_path = (ROOT / "reports" / "metrics" / filename).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    predictions = []
    tp = predicted_total = gold_total = 0
    invalid_outputs = 0
    started = time.perf_counter()

    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for index, case in enumerate(cases, start=1):
            candidate_lines = []
            for number, row in enumerate(case["candidates"], start=1):
                answer_text = answers.get(row["answer_id"], "")
                if args.candidate_max_chars > 0:
                    answer_text = answer_text[: args.candidate_max_chars]
                candidate_lines.append(f"{number}. {answer_text}")
            user_prompt = (
                f"问题：\n{case['question']}\n\n候选回答：\n"
                + "\n".join(candidate_lines)
                + "\n\n请输出所有正确候选编号的JSON数组。"
            )
            prompt = tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=False,
            )
            if inputs["input_ids"].shape[-1] > args.max_input_tokens:
                raise RuntimeError(
                    f"Question {case['question_id']} exceeds {args.max_input_tokens} "
                    f"input tokens: {inputs['input_ids'].shape[-1]}"
                )
            inputs = {key: value.to(model.device) for key, value in inputs.items()}
            sample_started = time.perf_counter()
            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                )
            new_tokens = generated[0, inputs["input_ids"].shape[1] :]
            raw_output = tokenizer.decode(
                new_tokens, skip_special_tokens=True
            ).strip()
            predicted_indices = parse_indices(raw_output, len(case["candidates"]))
            if not predicted_indices:
                invalid_outputs += 1
            gold = case["gold_indices"]
            overlap = predicted_indices & gold
            tp += len(overlap)
            predicted_total += len(predicted_indices)
            gold_total += len(gold)
            row = {
                "question_id": case["question_id"],
                "question": case["question"],
                "gold_indices": sorted(gold),
                "predicted_indices": sorted(predicted_indices),
                "raw_output": raw_output,
                "exact_match": int(predicted_indices == gold),
                "latency_seconds": time.perf_counter() - sample_started,
            }
            predictions.append(row)
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            handle.flush()
            if index % 20 == 0 or index == len(cases):
                print(f"evaluated={index}/{len(cases)}", flush=True)

    precision = tp / predicted_total if predicted_total else 0.0
    recall = tp / gold_total if gold_total else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    metrics = {
        "version": "v1.0.0",
        "configuration": "qwen_direct_cmedqa_answer_selection",
        "model_profile": args.profile,
        "model": model_id,
        "test_set": "cMedQA2 official test",
        "n_samples": len(predictions),
        "candidate_max_chars": args.candidate_max_chars,
        "generation_parameters": {
            "do_sample": False,
            "max_new_tokens": args.max_new_tokens,
            "max_input_tokens": args.max_input_tokens,
        },
        "metrics": {
            "accuracy_exact_match": (
                sum(row["exact_match"] for row in predictions) / len(predictions)
                if predictions
                else None
            ),
            "micro_precision": precision,
            "micro_recall": recall,
            "micro_f1": f1,
            "invalid_output_rate": (
                invalid_outputs / len(predictions) if predictions else None
            ),
            "avg_latency_seconds": (
                sum(row["latency_seconds"] for row in predictions) / len(predictions)
                if predictions
                else None
            ),
        },
        "metric_scope": {
            "accuracy_exact_match": (
                "selected candidate index set exactly equals all label=1 indices"
            ),
            "citation_f1": "not computed; this is not a citation task",
            "hallucination_rate": "not computed; no hallucination labels",
        },
        "evaluation_status": (
            "formal" if args.profile == "server" else "local_preliminary"
        ),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"predictions={output_path}")
    print(f"metrics={metrics_path}")


if __name__ == "__main__":
    main()

