"""Generate and quantitatively evaluate the v1.0 direct-QA baseline."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import re
from pathlib import Path
import sys
import time
from typing import Any, Dict, Iterator, List


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import load_config  # noqa: E402
from app.prompt import build_system_prompt  # noqa: E402


ANSWER_SYSTEM_PROMPT = build_system_prompt()

JUDGE_SYSTEM_PROMPT = """你是严格的医学问答评审器。请比较候选回答与标准回答。
accuracy=1 表示主要结论正确且没有关键医学错误；否则为0。
将候选回答拆分为可核验的医学事实声明，统计 total_claims。
unsupported_claims 表示与标准回答冲突或没有依据的事实声明数量。
不要评价语言风格。只输出一行严格JSON，不要解释：
{"accuracy":0或1,"total_claims":整数,"unsupported_claims":整数}"""


def iter_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def strip_assistant_prefix(text: str) -> str:
    for marker in ("<|im_start|>assistant", "assistant\n", "Assistant:"):
        if text.startswith(marker):
            text = text[len(marker) :]
    return text.strip()


def parse_judgment(
    text: str,
) -> tuple[int | None, int | None, int | None]:
    cleaned = text.strip()
    try:
        match = re.search(r"\{.*?\}", cleaned, re.DOTALL)
        payload = json.loads(match.group(0) if match else cleaned)
        accuracy = int(payload["accuracy"])
        total_claims = int(payload["total_claims"])
        unsupported_claims = int(payload["unsupported_claims"])
        if (
            accuracy in {0, 1}
            and total_claims >= 0
            and 0 <= unsupported_claims <= total_claims
        ):
            return accuracy, total_claims, unsupported_claims
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        pass

    accuracy_match = re.search(r"(?:accuracy|准确率|正确性)[^01]{0,8}([01])", cleaned)
    total_match = re.search(r"(?:total_claims|事实声明)[^0-9]{0,8}(\d+)", cleaned)
    unsupported_match = re.search(
        r"(?:unsupported_claims|无依据声明)[^0-9]{0,8}(\d+)", cleaned
    )
    return (
        int(accuracy_match.group(1)) if accuracy_match else None,
        int(total_match.group(1)) if total_match else None,
        int(unsupported_match.group(1)) if unsupported_match else None,
    )


def is_degenerate_answer(text: str) -> bool:
    meaningful = re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", text or "")
    return len(meaningful) < 2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cases",
        default=str(
            ROOT / "artifacts" / "evaluation" / "cmedqa2_test_500.jsonl"
        ),
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--judge-max-new-tokens", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--profile",
        choices=["local", "server"],
        default="server",
        help="Model profile from config/models.yaml; formal evaluation must use server",
    )
    parser.add_argument("--output", default=None)
    parser.add_argument("--metrics", default=None)
    parser.add_argument(
        "--reuse-predictions",
        action="store_true",
        help="Reuse generated answers and only evaluate missing judgments",
    )
    args = parser.parse_args()

    cases = list(iter_jsonl(Path(args.cases)))
    if args.limit is not None:
        cases = cases[: args.limit]

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit("Install torch and transformers first.") from exc

    config = load_config()
    profile = config.models[args.profile]
    model_path = profile.model_path
    if not Path(model_path, "config.json").is_file():
        raise SystemExit(f"Local model not found: {model_path}")

    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
        torch.backends.cuda.matmul.allow_tf32 = True
    device_map = "auto" if args.device == "auto" else {"": args.device}
    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }.get(profile.dtype)
    if dtype is None:
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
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
    tokenizer.padding_side = "left"
    load_kwargs: Dict[str, Any] = {
        "local_files_only": True,
        "trust_remote_code": False,
        "torch_dtype": dtype,
        "device_map": device_map,
        "attn_implementation": "eager",
    }
    if profile.load_in_4bit:
        try:
            from transformers import BitsAndBytesConfig
        except ImportError as exc:
            raise SystemExit(
                "bitsandbytes and transformers BitsAndBytesConfig are required"
            ) from exc
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
    model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
    model.eval()

    def generate_batch(prompts: List[str], max_new_tokens: int) -> List[str]:
        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=3072,
        )
        inputs = {key: value.to(model.device) for key, value in inputs.items()}
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.05,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )
        generated = outputs[:, inputs["input_ids"].shape[1] :]
        return [
            strip_assistant_prefix(
                tokenizer.decode(row, skip_special_tokens=True).strip()
            )
            for row in generated
        ]

    if args.output:
        output_path = Path(args.output).resolve()
    elif args.profile == "server":
        output_path = (
            ROOT / "artifacts" / "evaluation" / "v1.0.0_server_predictions.jsonl"
        ).resolve()
    else:
        output_path = (
            ROOT
            / "artifacts"
            / "evaluation"
            / "v1.0.0_local0.5b_predictions.jsonl"
        ).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    generated_rows: List[Dict[str, Any]] = []

    if args.reuse_predictions and output_path.is_file():
        generated_rows = list(iter_jsonl(output_path))
        if len(generated_rows) != len(cases):
            raise SystemExit(
                f"Existing predictions contain {len(generated_rows)} rows; "
                f"expected {len(cases)}"
            )
        print(f"Reusing {len(generated_rows)} generated answers", flush=True)
    else:
        with output_path.open("w", encoding="utf-8", newline="\n") as handle:
            for start in range(0, len(cases), args.batch_size):
                batch = cases[start : start + args.batch_size]
                prompts = [
                    tokenizer.apply_chat_template(
                        [
                            {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
                            {"role": "user", "content": case["question"]},
                        ],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    for case in batch
                ]
                batch_started = time.perf_counter()
                answers = generate_batch(prompts, args.max_new_tokens)
                elapsed = time.perf_counter() - batch_started
                for case, answer in zip(batch, answers):
                    row = {
                        "question_id": case["question_id"],
                        "question": case["question"],
                        "gold_answer_ids": case["gold_answer_ids"],
                        "reference_answers": case["reference_answers"],
                        "answer": answer,
                        "generation_latency_seconds": elapsed / max(1, len(batch)),
                    }
                    generated_rows.append(row)
                    handle.write(
                        json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                        + "\n"
                    )
                handle.flush()
                done = min(len(cases), start + len(batch))
                if done % 40 == 0 or done == len(cases):
                    print(f"generated={done}/{len(cases)}", flush=True)

    for row in generated_rows:
        reference = "\n".join(row["reference_answers"][:3])[:1800]
        row["judge_prompt"] = (
            f"问题：\n{row['question']}\n\n标准回答：\n{reference}\n\n"
            f"候选回答：\n{row['answer']}"
        )
        if is_degenerate_answer(row["answer"]):
            row["judge_accuracy"] = 0
            row["judge_total_claims"] = 0
            row["judge_unsupported_claims"] = 0
            row["judge_hallucination"] = 0
            row["judge_status"] = "degenerate_answer"

    original_judge_parse_failures = sum(
        1
        for row in generated_rows
        if row.get("judge_output")
        and parse_judgment(row["judge_output"]) == (None, None, None)
    )
    invalid_answer_count = sum(
        1 for row in generated_rows if row.get("judge_status") == "degenerate_answer"
    )

    pending_judgments = [
        row
        for row in generated_rows
        if row.get("judge_accuracy") is None
        or row.get("judge_total_claims") is None
        or row.get("judge_unsupported_claims") is None
    ]
    for start in range(0, len(pending_judgments), args.batch_size):
        batch = pending_judgments[start : start + args.batch_size]
        prompts = [
            tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": row["judge_prompt"]},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for row in batch
        ]
        judgments = generate_batch(prompts, args.judge_max_new_tokens)
        for row, judgment in zip(batch, judgments):
            accuracy, total_claims, unsupported_claims = parse_judgment(judgment)
            row["judge_output"] = judgment
            row["judge_accuracy"] = accuracy
            row["judge_total_claims"] = total_claims
            row["judge_unsupported_claims"] = unsupported_claims
            row["judge_hallucination"] = (
                int(unsupported_claims > 0)
                if unsupported_claims is not None
                else None
            )
            if accuracy is None and total_claims is None:
                original_judge_parse_failures += 1
        done = min(len(pending_judgments), start + len(batch))
        if done % 40 == 0 or done == len(pending_judgments):
            print(f"judged={done}/{len(pending_judgments)}", flush=True)

    unresolved = [
        row
        for row in generated_rows
        if row.get("judge_accuracy") is None
        or row.get("judge_total_claims") is None
        or row.get("judge_unsupported_claims") is None
    ]
    for start in range(0, len(unresolved), args.batch_size):
        batch = unresolved[start : start + args.batch_size]
        accuracy_prompts = [
            tokenizer.apply_chat_template(
                [
                    {
                        "role": "system",
                        "content": (
                            "你是医学问答评审。候选回答主要结论与参考回答一致且"
                            "没有关键医学错误时输出“正确”，否则输出“错误”。"
                            "只输出一个词。"
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"问题：{row['question']}\n"
                            f"参考回答：{row['reference_answers'][0][:1000]}\n"
                            f"候选回答：{row['answer']}"
                        ),
                    },
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for row in batch
        ]
        hallucination_prompts = [
            tokenizer.apply_chat_template(
                [
                    {
                        "role": "system",
                        "content": (
                            "判断候选回答是否包含与参考回答明确冲突或完全没有依据"
                            "的具体医学事实。有则输出“有”，否则输出“无”。只输出一个词。"
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"参考回答：{row['reference_answers'][0][:1000]}\n"
                            f"候选回答：{row['answer']}"
                        ),
                    },
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for row in batch
        ]
        accuracy_outputs = generate_batch(accuracy_prompts, 8)
        hallucination_outputs = generate_batch(hallucination_prompts, 8)
        for row, accuracy_output, hallucination_output in zip(
            batch, accuracy_outputs, hallucination_outputs
        ):
            if "正确" in accuracy_output:
                row["judge_accuracy"] = 1
            elif "错误" in accuracy_output:
                row["judge_accuracy"] = 0
            if "有" in hallucination_output and "没有" not in hallucination_output:
                row["judge_total_claims"] = 1
                row["judge_unsupported_claims"] = 1
                row["judge_hallucination"] = 1
            elif "无" in hallucination_output or "没有" in hallucination_output:
                row["judge_total_claims"] = 1
                row["judge_unsupported_claims"] = 0
                row["judge_hallucination"] = 0
            row["judge_output_fallback"] = {
                "accuracy": accuracy_output,
                "hallucination": hallucination_output,
            }

    remaining_unresolved = [
        row
        for row in generated_rows
        if row.get("judge_accuracy") is None
        or row.get("judge_total_claims") is None
        or row.get("judge_unsupported_claims") is None
    ]
    for row in remaining_unresolved:
        # Conservative fallback: an unparseable judgment cannot support correctness,
        # and is not counted as a factual contradiction.
        row["judge_accuracy"] = 0
        row["judge_total_claims"] = 1
        row["judge_unsupported_claims"] = 0
        row["judge_hallucination"] = 0
        row["judge_status"] = "unparseable_conservative"

    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in generated_rows:
            handle.write(
                json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            )

    judged = [
        row
        for row in generated_rows
        if row["judge_accuracy"] is not None
        and row["judge_total_claims"] is not None
        and row["judge_unsupported_claims"] is not None
    ]
    total_claims = sum(row["judge_total_claims"] for row in judged)
    unsupported_claims = sum(row["judge_unsupported_claims"] for row in judged)
    metrics = {
        "version": "v1.0.0",
        "configuration": "qwen_direct_no_rag",
        "code_tag": "v1.0.0",
        "model": profile.model_id,
        "judge_model": profile.model_id,
        "judge_method": (
            "same local Qwen model, deterministic 0/1 rubric; "
            "unparseable valid answers conservatively counted as incorrect"
        ),
        "test_set": "cmedqa2_test_500",
        "n_samples": len(generated_rows),
        "n_judged": len(judged),
        "judge_parse_failures": original_judge_parse_failures,
        "invalid_generated_answers": invalid_answer_count,
        "invalid_generated_rate": invalid_answer_count / len(generated_rows),
        "valid_generated_answers": len(generated_rows) - invalid_answer_count,
        "conservative_unparseable_judgments": sum(
            1
            for row in generated_rows
            if row.get("judge_status") == "unparseable_conservative"
        ),
        "generation_parameters": {
            "batch_size": args.batch_size,
            "max_new_tokens": args.max_new_tokens,
            "do_sample": False,
            "eval_set_seed": 42,
        },
        "metrics": {
            "accuracy": (
                sum(row["judge_accuracy"] for row in judged) / len(judged)
                if judged
                else None
            ),
            "citation_precision": 0.0,
            "citation_recall": 0.0,
            "citation_f1": 0.0,
            "hallucination_rate": (
                unsupported_claims / total_claims if total_claims else 0.0
            ),
            "response_level_hallucination_rate": (
                sum(row["judge_hallucination"] for row in judged) / len(judged)
                if judged else None
            ),
            "refusal_accuracy": None,
            "avg_latency_seconds": (
                sum(row["generation_latency_seconds"] for row in generated_rows)
                / len(generated_rows)
            ),
        },
        "metric_scope": {
            "citation_f1": "0 because v1.0 produces no citations",
            "accuracy": "LLM-as-judge against cMedQA2 positive reference answers",
            "hallucination_rate": (
                "claim-level: unsupported or contradicted claims / all factual claims"
            ),
            "response_level_hallucination_rate": (
                "responses with at least one unsupported claim / judged responses"
            ),
        },
        "judge_counts": {
            "total_factual_claims": total_claims,
            "unsupported_claims": unsupported_claims,
        },
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    if args.metrics:
        metrics_path = Path(args.metrics).resolve()
    elif args.profile == "server":
        metrics_path = (ROOT / "reports" / "metrics" / "v1.0.0.json").resolve()
    else:
        metrics_path = (
            ROOT / "reports" / "metrics" / "v1.0.0_local0.5b.json"
        ).resolve()
    metrics["evaluation_status"] = (
        "formal" if args.profile == "server" else "local_preliminary"
    )
    metrics["model_profile"] = args.profile
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"predictions={output_path}")
    print(f"metrics={metrics_path}")


if __name__ == "__main__":
    main()

