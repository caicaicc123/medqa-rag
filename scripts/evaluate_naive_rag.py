"""Evaluate a Naive RAG baseline using cMedQA2 labels without an LLM judge."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any, Dict, Iterator, List, Sequence, Set

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.rag.bge import BGEEncoder  # noqa: E402
from app.rag.naive_rag import (  # noqa: E402
    build_rag_messages,
    cited_answer_ids,
)


def iter_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def prf(predicted: Set[str], gold: Set[str]) -> tuple[float, float, float, int]:
    tp = len(predicted & gold)
    precision = tp / len(predicted) if predicted else 0.0
    recall = tp / len(gold) if gold else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return precision, recall, f1, tp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cases",
        default=str(
            ROOT / "artifacts" / "evaluation" / "cmedqa2_test_500.jsonl"
        ),
    )
    parser.add_argument(
        "--index-dir",
        default=str(ROOT / "artifacts" / "cmedqa2"),
    )
    parser.add_argument(
        "--bge-model-path",
        default="D:/Medical_Models/bge-small-zh-v1.5",
    )
    parser.add_argument(
        "--qwen-model-path",
        required=True,
    )
    parser.add_argument("--qwen-model-id", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bge-device", default="cpu")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--cpu-offload-layers", type=int, default=0)
    parser.add_argument(
        "--query-prefix",
        default="为这个句子生成表示以用于检索相关文章：",
    )
    parser.add_argument("--output", default=None)
    parser.add_argument("--metrics", default=None)
    args = parser.parse_args()

    try:
        import faiss
        import torch
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
        )
    except ImportError as exc:
        raise SystemExit("Install torch, transformers, and faiss-cpu first.") from exc

    cases = list(iter_jsonl(Path(args.cases)))
    if args.limit is not None:
        cases = cases[: args.limit]

    index_dir = Path(args.index_dir).resolve()
    index = faiss.read_index(str(index_dir / "cmedqa2.eval_answers.faiss"))
    metadata_path = index_dir / "cmedqa2.eval_answers.sqlite"
    bge = BGEEncoder(args.bge_model_path, device=args.bge_device)

    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    tokenizer = AutoTokenizer.from_pretrained(
        args.qwen_model_path,
        local_files_only=True,
        trust_remote_code=False,
        use_fast=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    load_kwargs: Dict[str, Any] = {
        "local_files_only": True,
        "trust_remote_code": False,
        "torch_dtype": dtype,
        "attn_implementation": "eager",
    }
    if args.load_in_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
            llm_int8_enable_fp32_cpu_offload=True,
        )
        if args.cpu_offload_layers > 0:
            from transformers import AutoConfig

            model_config = AutoConfig.from_pretrained(
                args.qwen_model_path,
                local_files_only=True,
                trust_remote_code=False,
            )
            layer_count = int(model_config.num_hidden_layers)
            gpu_layers = max(0, layer_count - args.cpu_offload_layers)
            device_map: Dict[str, Any] = {
                "model.embed_tokens": 0,
                "lm_head": "cpu",
                "model.norm": "cpu",
            }
            for layer in range(layer_count):
                device_map[f"model.layers.{layer}"] = (
                    0 if layer < gpu_layers else "cpu"
                )
            load_kwargs["device_map"] = device_map
            load_kwargs["max_memory"] = {0: "5GiB", "cpu": "160GiB"}
        else:
            load_kwargs["device_map"] = "auto"
    elif args.device == "auto":
        load_kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(
        args.qwen_model_path,
        **load_kwargs,
    )
    if not args.load_in_4bit and args.device != "auto":
        model.to(args.device)
    if args.load_in_4bit and args.cpu_offload_layers > 0:
        # The rotary embedding is a non-parameter module and is not covered by
        # Accelerate's layer device map. Keep it beside the GPU-resident layers.
        model.model.rotary_emb.to(0)
    model.eval()

    suffix = "server" if args.device == "cuda" else "local"
    output_path = (
        Path(args.output).resolve()
        if args.output
        else ROOT / "artifacts" / "evaluation" / f"v1.2.0_naive_rag_{suffix}.jsonl"
    )
    metrics_path = (
        Path(args.metrics).resolve()
        if args.metrics
        else ROOT / "reports" / "metrics" / "v1.2.0_naive_rag.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(metadata_path)
    connection.row_factory = sqlite3.Row
    precision_values = []
    recall_values = []
    f1_values = []
    retrieval_at = {1: [], 5: [], 10: []}
    predicted_total = gold_total = true_positive_total = 0
    invalid_citation_count = 0
    nonempty_answer_count = 0
    retrieval_times = []
    generation_times = []
    details = []

    try:
        for index_value, case in enumerate(cases, start=1):
            query_vector = np.asarray(
                bge.encode([f"{args.query_prefix}{case['question']}"]),
                dtype="float32",
            )
            retrieval_started = time.perf_counter()
            scores, positions = index.search(query_vector, max(10, args.top_k))
            retrieval_time = time.perf_counter() - retrieval_started
            retrieval_times.append(retrieval_time)

            ranked_rows = []
            for score, position in zip(scores[0], positions[0]):
                if int(position) < 0:
                    continue
                row = connection.execute(
                    "SELECT answer_id, question_id, answer FROM answers WHERE row_id = ?",
                    (int(position),),
                ).fetchone()
                if row is not None:
                    ranked_rows.append(
                        {
                            "answer_id": row["answer_id"],
                            "question_id": row["question_id"],
                            "answer": row["answer"],
                            "text": f"回答：{row['answer']}",
                            "score": float(score),
                            "source": "cMedQA2",
                        }
                    )

            gold_ids = set(case["gold_answer_ids"])
            ranked_ids = [row["answer_id"] for row in ranked_rows]
            for k in retrieval_at:
                retrieval_at[k].append(float(bool(set(ranked_ids[:k]) & gold_ids)))

            evidence = ranked_rows[: args.top_k]
            messages = build_rag_messages(
                [{"role": "user", "content": case["question"]}],
                evidence,
            )
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = tokenizer(prompt, return_tensors="pt")
            inputs = {key: value.to(model.device) for key, value in inputs.items()}
            generation_started = time.perf_counter()
            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                )
            generation_time = time.perf_counter() - generation_started
            generation_times.append(generation_time)
            answer = tokenizer.decode(
                generated[0, inputs["input_ids"].shape[1] :],
                skip_special_tokens=True,
            ).strip()
            nonempty_answer_count += int(bool(answer))
            predicted_ids = set(cited_answer_ids(answer, evidence))
            if not predicted_ids:
                invalid_citation_count += 1
            precision, recall, f1, tp = prf(predicted_ids, gold_ids)
            precision_values.append(precision)
            recall_values.append(recall)
            f1_values.append(f1)
            predicted_total += len(predicted_ids)
            gold_total += len(gold_ids)
            true_positive_total += tp
            details.append(
                {
                    "question_id": case["question_id"],
                    "question": case["question"],
                    "gold_answer_ids": sorted(gold_ids),
                    "retrieved_answer_ids": ranked_ids[: args.top_k],
                    "predicted_citation_ids": sorted(predicted_ids),
                    "answer": answer,
                    "citation_precision": precision,
                    "citation_recall": recall,
                    "citation_f1": f1,
                    "retrieval_latency_seconds": retrieval_time,
                    "generation_latency_seconds": generation_time,
                }
            )
            if index_value % 20 == 0 or index_value == len(cases):
                print(f"evaluated={index_value}/{len(cases)}", flush=True)
    finally:
        connection.close()

    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in details:
            handle.write(
                json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            )

    micro_precision = (
        true_positive_total / predicted_total if predicted_total else 0.0
    )
    micro_recall = true_positive_total / gold_total if gold_total else 0.0
    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if micro_precision + micro_recall
        else 0.0
    )
    metrics = {
        "version": "v1.2.0",
        "configuration": "naive_rag_bge_faiss_qwen",
        "model": args.qwen_model_id,
        "test_set": "cmedqa2_test_500",
        "n_samples": len(details),
        "retrieval_top_k": args.top_k,
        "metrics": {
            "accuracy": None,
            "retrieval_recall_at_1": float(np.mean(retrieval_at[1])),
            "retrieval_recall_at_5": float(np.mean(retrieval_at[5])),
            "retrieval_recall_at_10": float(np.mean(retrieval_at[10])),
            "citation_precision": float(np.mean(precision_values)),
            "citation_recall": float(np.mean(recall_values)),
            "citation_f1": float(np.mean(f1_values)),
            "citation_precision_micro": micro_precision,
            "citation_recall_micro": micro_recall,
            "citation_f1_micro": micro_f1,
            "answer_nonempty_rate": nonempty_answer_count / len(details),
            "invalid_citation_rate": invalid_citation_count / len(details),
            "avg_retrieval_latency_seconds": float(np.mean(retrieval_times)),
            "avg_generation_latency_seconds": float(np.mean(generation_times)),
            "hallucination_rate": None,
        },
        "metric_scope": {
            "accuracy": "not computed; no free-form answer labels",
            "citation": "model-emitted [n] markers mapped to cMedQA2 answer IDs",
            "hallucination_rate": "not computed; no hallucination labels",
        },
        "generation_parameters": {
            "do_sample": False,
            "max_new_tokens": args.max_new_tokens,
            "load_in_4bit": args.load_in_4bit,
            "cpu_offload_layers": args.cpu_offload_layers,
        },
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"details={output_path}")
    print(f"metrics={metrics_path}")


if __name__ == "__main__":
    main()
