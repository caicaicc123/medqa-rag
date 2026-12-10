"""Run dense, lexical, multi-channel, and no-RAG evaluations."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
import sys
import time
from typing import Any, Dict, Iterator, List, Sequence, Set

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.rag.bge import BGEEncoder  # noqa: E402
from app.rag.lexical import LexicalRetriever  # noqa: E402
from app.rag.multi_channel import reciprocal_rank_fusion  # noqa: E402
from app.rag.naive_rag import (  # noqa: E402
    build_rag_messages,
    cited_answer_ids,
    clean_generated_answer,
)
from app.prompt import build_system_prompt  # noqa: E402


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


def tokenize_for_rouge(text: str) -> List[str]:
    normalized = re.sub(r"\s+", "", text or "")
    return list(normalized)


def rouge_l_score(prediction: str, references: Sequence[str]) -> float | None:
    if not references:
        return None
    predicted = tokenize_for_rouge(prediction)
    if not predicted:
        return 0.0
    best = 0.0
    for reference in references:
        expected = tokenize_for_rouge(reference)
        if not expected:
            continue
        previous = [0] * (len(expected) + 1)
        for predicted_token in predicted:
            current = [0]
            for index, expected_token in enumerate(expected, start=1):
                if predicted_token == expected_token:
                    current.append(previous[index - 1] + 1)
                else:
                    current.append(max(previous[index], current[-1]))
            previous = current
        lcs = previous[-1]
        if lcs:
            precision = lcs / len(predicted)
            recall = lcs / len(expected)
            score = (
                2 * precision * recall / (precision + recall)
                if precision + recall
                else 0.0
            )
            best = max(best, score)
    return best


def load_resume_details(path: Path) -> Dict[str, Dict[str, Any]]:
    if not path.is_file():
        return {}
    details = {}
    for row in iter_jsonl(path):
        question_id = str(row.get("question_id", ""))
        if question_id and "retrieval_recall_at_10" in row:
            details[question_id] = row
    return details


def load_retrieval_cache(path: Path) -> Dict[str, Dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Retrieval cache not found: {path}")
    cache = {}
    for row in iter_jsonl(path):
        question_id = str(row.get("question_id", ""))
        hits = row.get("retrieval_hits")
        if question_id and isinstance(hits, list):
            cache[question_id] = row
    return cache


def fetch_answers(
    connection: sqlite3.Connection,
    row_ids: Sequence[int],
) -> Dict[int, sqlite3.Row]:
    if not row_ids:
        return {}
    placeholders = ",".join("?" for _ in row_ids)
    rows = connection.execute(
        f"""
        SELECT row_id, answer_id, question_id, answer
        FROM answers
        WHERE row_id IN ({placeholders})
        """,
        tuple(row_ids),
    ).fetchall()
    return {int(row["row_id"]): row for row in rows}


def rank_row_ids(
    query: str,
    *,
    retrieval_mode: str,
    top_k: int,
    bge: BGEEncoder | None,
    faiss_index: Any,
    lexical: LexicalRetriever | None,
    query_prefix: str,
    dense_candidates: int,
    lexical_candidates: int,
    rrf_k: int,
    dense_weight: float,
    lexical_weight: float,
) -> List[dict]:
    dense_hits = []
    lexical_hits = []
    if retrieval_mode in {"dense", "multi_channel"}:
        query_vector = np.asarray(
            bge.encode([f"{query_prefix}{query}"]),
            dtype="float32",
        )
        scores, positions = faiss_index.search(query_vector, dense_candidates)
        dense_hits = [
            {
                "row_id": int(position),
                "rank": rank,
                "score": float(score),
            }
            for rank, (score, position) in enumerate(
                zip(scores[0], positions[0]),
                start=1,
            )
            if int(position) >= 0
        ]

    if retrieval_mode in {"lexical", "multi_channel"}:
        if lexical is None:
            raise RuntimeError("Lexical retrieval requires a lexical index")
        lexical_hits = lexical.search(query, lexical_candidates)

    result_limit = max(10, top_k)
    if retrieval_mode == "dense":
        return dense_hits[:result_limit]
    if retrieval_mode == "lexical":
        return lexical_hits[:result_limit]

    return reciprocal_rank_fusion(
        {
            "dense": [hit["row_id"] for hit in dense_hits],
            "lexical": [hit["row_id"] for hit in lexical_hits],
        },
        limit=result_limit,
        rrf_k=rrf_k,
        weights={"dense": dense_weight, "lexical": lexical_weight},
    )


def aggregate_metrics(
    details: Sequence[Dict[str, Any]],
    retrieval_only: bool,
) -> Dict[str, Any]:
    if not details:
        raise ValueError("No evaluation details were produced")
    retrieval_rows = [
        row
        for row in details
        if row.get("retrieval_recall_at_1") is not None
    ]
    metrics: Dict[str, Any] = {
        "accuracy": None,
        "retrieval_recall_at_1": None,
        "retrieval_recall_at_5": None,
        "retrieval_recall_at_10": None,
        "avg_retrieval_latency_seconds": None,
        "hallucination_rate": None,
    }
    if retrieval_rows:
        metrics.update(
            {
                "retrieval_recall_at_1": float(
                    np.mean(
                        [row["retrieval_recall_at_1"] for row in retrieval_rows]
                    )
                ),
                "retrieval_recall_at_5": float(
                    np.mean(
                        [row["retrieval_recall_at_5"] for row in retrieval_rows]
                    )
                ),
                "retrieval_recall_at_10": float(
                    np.mean(
                        [row["retrieval_recall_at_10"] for row in retrieval_rows]
                    )
                ),
                "avg_retrieval_latency_seconds": float(
                    np.mean(
                        [
                            row["retrieval_latency_seconds"]
                            for row in retrieval_rows
                        ]
                    )
                ),
            }
        )
    if retrieval_only:
        metrics.update(
            {
                "citation_precision": None,
                "citation_recall": None,
                "citation_f1": None,
                "citation_precision_micro": None,
                "citation_recall_micro": None,
                "citation_f1_micro": None,
                "answer_nonempty_rate": None,
                "invalid_citation_rate": None,
                "avg_generation_latency_seconds": None,
                "rouge_l": None,
            }
        )
        return metrics

    metrics.update(
        {
            "citation_precision": None,
            "citation_recall": None,
            "citation_f1": None,
            "citation_precision_micro": None,
            "citation_recall_micro": None,
            "citation_f1_micro": None,
            "answer_nonempty_rate": float(
                np.mean([row["answer_nonempty"] for row in details])
            ),
            "invalid_citation_rate": None,
            "avg_generation_latency_seconds": float(
                np.mean([row["generation_latency_seconds"] for row in details])
            ),
            "rouge_l": None,
        }
    )
    citation_rows = [
        row for row in details if row.get("citation_precision") is not None
    ]
    if citation_rows:
        predicted_total = sum(
            row["predicted_citation_count"] for row in citation_rows
        )
        gold_total = sum(row["gold_answer_count"] for row in citation_rows)
        true_positive_total = sum(
            row["citation_true_positives"] for row in citation_rows
        )
        micro_precision = (
            true_positive_total / predicted_total if predicted_total else 0.0
        )
        micro_recall = true_positive_total / gold_total if gold_total else 0.0
        micro_f1 = (
            2
            * micro_precision
            * micro_recall
            / (micro_precision + micro_recall)
            if micro_precision + micro_recall
            else 0.0
        )
        metrics.update(
            {
                "citation_precision": float(
                    np.mean(
                        [
                            row["citation_precision"]
                            for row in citation_rows
                        ]
                    )
                ),
                "citation_recall": float(
                    np.mean(
                        [row["citation_recall"] for row in citation_rows]
                    )
                ),
                "citation_f1": float(
                    np.mean([row["citation_f1"] for row in citation_rows])
                ),
                "citation_precision_micro": micro_precision,
                "citation_recall_micro": micro_recall,
                "citation_f1_micro": micro_f1,
                "invalid_citation_rate": float(
                    np.mean(
                        [
                            row["no_valid_citation"]
                            for row in citation_rows
                        ]
                    )
                ),
            }
        )
    rouge_values = [
        row["rouge_l"]
        for row in details
        if row.get("rouge_l") is not None
    ]
    if rouge_values:
        metrics["rouge_l"] = float(np.mean(rouge_values))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cases",
        default=str(
            ROOT / "artifacts" / "evaluation" / "cmedqa2_test_4000.jsonl"
        ),
    )
    parser.add_argument(
        "--index-dir",
        default=str(ROOT / "artifacts" / "cmedqa2"),
    )
    parser.add_argument(
        "--lexical-index",
        default=None,
        help="Defaults to <index-dir>/cmedqa2.eval_answers.lexical.sqlite",
    )
    parser.add_argument(
        "--bge-model-path",
        default="D:/Medical_Models/bge-small-zh-v1.5",
    )
    parser.add_argument("--qwen-model-path", default=None)
    parser.add_argument("--qwen-model-id", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument(
        "--adapter-path",
        default=None,
        help="Optional PEFT LoRA adapter directory.",
    )
    parser.add_argument(
        "--retrieval-mode",
        choices=["none", "dense", "lexical", "multi_channel"],
        default="multi_channel",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--dense-candidates", type=int, default=50)
    parser.add_argument("--lexical-candidates", type=int, default=50)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--dense-weight", type=float, default=1.0)
    parser.add_argument("--lexical-weight", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bge-device", default="cpu")
    parser.add_argument(
        "--attn-implementation",
        choices=["eager", "sdpa"],
        default="sdpa",
    )
    parser.add_argument(
        "--compact-rag-prompt",
        action="store_true",
        help="Use the same compact prompt template as RAG-aware LoRA training.",
    )
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--cpu-offload-layers", type=int, default=0)
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument(
        "--reuse-retrieval",
        default=None,
        help="Reuse ranked retrieval_hits from an existing detail JSONL.",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--query-prefix",
        default="为这个句子生成表示以用于检索相关文章：",
    )
    parser.add_argument("--version", default="v1.3.0")
    parser.add_argument("--output", default=None)
    parser.add_argument("--metrics", default=None)
    args = parser.parse_args()

    if not args.retrieval_only and not args.qwen_model_path:
        parser.error("--qwen-model-path is required unless --retrieval-only is set")
    if args.retrieval_only and args.retrieval_mode == "none":
        parser.error("--retrieval-only cannot be used with --retrieval-mode none")
    if args.reuse_retrieval and args.retrieval_mode == "none":
        parser.error("--reuse-retrieval cannot be used with --retrieval-mode none")
    if args.adapter_path and not Path(args.adapter_path).is_dir():
        parser.error(f"Adapter directory not found: {args.adapter_path}")

    cases = list(iter_jsonl(Path(args.cases).resolve()))
    if args.limit is not None:
        cases = cases[: args.limit]
    if not cases:
        raise SystemExit("No evaluation cases found")

    index_dir = Path(args.index_dir).resolve()
    metadata_path = index_dir / "cmedqa2.eval_answers.sqlite"
    lexical_path = (
        Path(args.lexical_index).resolve()
        if args.lexical_index
        else index_dir / "cmedqa2.eval_answers.lexical.sqlite"
    )
    suffix = "server" if args.device == "cuda" else "local"
    output_path = (
        Path(args.output).resolve()
        if args.output
        else ROOT
        / "artifacts"
        / "evaluation"
        / f"{args.version}_{args.retrieval_mode}_{suffix}.jsonl"
    )
    metrics_path = (
        Path(args.metrics).resolve()
        if args.metrics
        else ROOT
        / "reports"
        / "metrics"
        / f"{args.version}_{args.retrieval_mode}.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    retrieval_cache = (
        load_retrieval_cache(Path(args.reuse_retrieval).resolve())
        if args.reuse_retrieval
        else {}
    )
    bge = None
    faiss_index = None
    lexical = None
    if (
        not retrieval_cache
        and args.retrieval_mode in {"dense", "multi_channel"}
    ):
        import faiss

        bge = BGEEncoder(args.bge_model_path, device=args.bge_device)
        faiss_index = faiss.read_index(
            str(index_dir / "cmedqa2.eval_answers.faiss")
        )
    if (
        not retrieval_cache
        and args.retrieval_mode in {"lexical", "multi_channel"}
    ):
        lexical = LexicalRetriever(lexical_path)
        if not lexical.ready:
            raise FileNotFoundError(f"Lexical index not found: {lexical_path}")

    tokenizer = None
    model = None
    torch = None
    if not args.retrieval_only:
        import torch
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
        )

        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
        tokenizer_source = args.qwen_model_path
        if args.adapter_path:
            adapter_tokenizer = Path(args.adapter_path) / "tokenizer_config.json"
            if adapter_tokenizer.is_file():
                tokenizer_source = args.adapter_path
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_source,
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
            "attn_implementation": args.attn_implementation,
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
        try:
            model = AutoModelForCausalLM.from_pretrained(
                args.qwen_model_path,
                **load_kwargs,
            )
        except ImportError as exc:
            if (
                load_kwargs.get("attn_implementation") != "sdpa"
                or "SDPA" not in str(exc)
            ):
                raise
            load_kwargs["attn_implementation"] = "eager"
            print(
                "SDPA is unavailable; retrying with eager attention.",
                flush=True,
            )
            model = AutoModelForCausalLM.from_pretrained(
                args.qwen_model_path,
                **load_kwargs,
            )
        if not args.load_in_4bit and args.device != "auto":
            model.to(args.device)
        if args.load_in_4bit and args.cpu_offload_layers > 0:
            model.model.rotary_emb.to(0)
        if args.adapter_path:
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise SystemExit(
                    "Install peft before loading a LoRA adapter."
                ) from exc
            model = PeftModel.from_pretrained(model, args.adapter_path)
        model.eval()

    completed = load_resume_details(output_path) if args.resume else {}
    resumed_count = len(completed)
    connection = (
        sqlite3.connect(metadata_path)
        if args.retrieval_mode != "none"
        else None
    )
    if connection is not None:
        connection.row_factory = sqlite3.Row
    mode = "a" if args.resume and output_path.is_file() else "w"
    retrieval_times = []
    generated_count = 0

    try:
        with output_path.open(mode, encoding="utf-8", newline="\n") as output:
            for index_value, case in enumerate(cases, start=1):
                question_id = str(case["question_id"])
                if question_id in completed:
                    continue

                if args.retrieval_mode == "none":
                    ranked = []
                    retrieval_time = None
                else:
                    cached = retrieval_cache.get(question_id)
                    if cached is not None:
                        ranked = cached["retrieval_hits"]
                        retrieval_time = float(
                            cached.get("retrieval_latency_seconds", 0.0)
                        )
                    else:
                        retrieval_started = time.perf_counter()
                        ranked = rank_row_ids(
                            case["question"],
                            retrieval_mode=args.retrieval_mode,
                            top_k=args.top_k,
                            bge=bge,
                            faiss_index=faiss_index,
                            lexical=lexical,
                            query_prefix=args.query_prefix,
                            dense_candidates=args.dense_candidates,
                            lexical_candidates=args.lexical_candidates,
                            rrf_k=args.rrf_k,
                            dense_weight=args.dense_weight,
                            lexical_weight=args.lexical_weight,
                        )
                        retrieval_time = time.perf_counter() - retrieval_started
                    retrieval_times.append(retrieval_time)

                ranked_row_ids = [int(hit["row_id"]) for hit in ranked]
                answer_rows = (
                    fetch_answers(connection, ranked_row_ids)
                    if connection is not None
                    else {}
                )
                ranked_answers = [
                    answer_rows[row_id]
                    for row_id in ranked_row_ids
                    if row_id in answer_rows
                ]
                ranked_ids = [str(row["answer_id"]) for row in ranked_answers]
                gold_ids = set(str(value) for value in case["gold_answer_ids"])
                recall_at = (
                    {
                        k: float(bool(set(ranked_ids[:k]) & gold_ids))
                        for k in (1, 5, 10)
                    }
                    if args.retrieval_mode != "none"
                    else {1: None, 5: None, 10: None}
                )

                evidence = [
                    {
                        "answer_id": str(row["answer_id"]),
                        "question_id": str(row["question_id"]),
                        "answer": row["answer"],
                        "text": f"回答：{row['answer']}",
                        "source": "cMedQA2",
                    }
                    for row in ranked_answers[: args.top_k]
                ]
                detail: Dict[str, Any] = {
                    "question_id": question_id,
                    "question": case["question"],
                    "retrieval_mode": args.retrieval_mode,
                    "gold_answer_ids": sorted(gold_ids),
                    "retrieved_answer_ids": ranked_ids[: args.top_k],
                    "retrieved_answer_ids_at_10": ranked_ids[:10],
                    "retrieval_hits": ranked,
                    "retrieval_recall_at_1": recall_at[1],
                    "retrieval_recall_at_5": recall_at[5],
                    "retrieval_recall_at_10": recall_at[10],
                    "retrieval_latency_seconds": retrieval_time,
                }

                if args.retrieval_only:
                    detail.update(
                        {
                            "answer": None,
                            "predicted_citation_ids": [],
                            "citation_precision": None,
                            "citation_recall": None,
                            "citation_f1": None,
                            "citation_true_positives": 0,
                            "predicted_citation_count": 0,
                            "gold_answer_count": len(gold_ids),
                            "answer_nonempty": None,
                            "no_valid_citation": None,
                            "generation_latency_seconds": None,
                        }
                    )
                else:
                    if args.retrieval_mode == "none":
                        messages = [
                            {
                                "role": "system",
                                "content": build_system_prompt(),
                            },
                            {
                                "role": "user",
                                "content": case["question"],
                            },
                        ]
                    else:
                        messages = build_rag_messages(
                            [{"role": "user", "content": case["question"]}],
                            evidence,
                            compact=args.compact_rag_prompt,
                        )
                    prompt = tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    inputs = tokenizer(prompt, return_tensors="pt")
                    inputs = {
                        key: value.to(model.device)
                        for key, value in inputs.items()
                    }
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
                    answer = tokenizer.decode(
                        generated[0, inputs["input_ids"].shape[1] :],
                        skip_special_tokens=True,
                    )
                    answer = clean_generated_answer(
                        answer,
                        question=case["question"],
                    )
                    reference_answers = [
                        str(value)
                        for value in case.get("reference_answers", [])
                        if value
                    ]
                    rouge_l = rouge_l_score(answer, reference_answers)
                    if args.retrieval_mode == "none":
                        detail.update(
                            {
                                "answer": answer,
                                "predicted_citation_ids": [],
                                "citation_precision": None,
                                "citation_recall": None,
                                "citation_f1": None,
                                "citation_true_positives": 0,
                                "predicted_citation_count": 0,
                                "gold_answer_count": len(gold_ids),
                                "answer_nonempty": bool(answer),
                                "no_valid_citation": None,
                                "generation_latency_seconds": generation_time,
                                "rouge_l": rouge_l,
                            }
                        )
                    else:
                        predicted_ids = set(cited_answer_ids(answer, evidence))
                        precision, recall, f1, tp = prf(
                            predicted_ids,
                            gold_ids,
                        )
                        detail.update(
                            {
                                "answer": answer,
                                "predicted_citation_ids": sorted(predicted_ids),
                                "citation_precision": precision,
                                "citation_recall": recall,
                                "citation_f1": f1,
                                "citation_true_positives": tp,
                                "predicted_citation_count": len(predicted_ids),
                                "gold_answer_count": len(gold_ids),
                                "answer_nonempty": bool(answer),
                                "no_valid_citation": not bool(predicted_ids),
                                "generation_latency_seconds": generation_time,
                                "rouge_l": rouge_l,
                            }
                        )
                    generated_count += 1

                completed[question_id] = detail
                output.write(
                    json.dumps(
                        detail,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
                output.flush()
                if index_value % 20 == 0 or index_value == len(cases):
                    print(
                        f"evaluated={index_value}/{len(cases)} "
                        f"generated={generated_count} "
                        f"reused={resumed_count}",
                        flush=True,
                    )
    finally:
        if connection is not None:
            connection.close()
        if lexical is not None:
            lexical.close()

    details = [completed[str(case["question_id"])] for case in cases]
    adapter_name = "lora" if args.adapter_path else "base"
    configuration = (
        f"{adapter_name}_no_rag"
        if args.retrieval_mode == "none"
        else f"{adapter_name}_{args.retrieval_mode}_rag"
    )
    metrics = {
        "version": args.version,
        "configuration": configuration,
        "model": None if args.retrieval_only else args.qwen_model_id,
        "adapter_path": args.adapter_path,
        "compact_rag_prompt": args.compact_rag_prompt,
        "test_set": Path(args.cases).stem,
        "n_samples": len(details),
        "retrieval_top_k": args.top_k,
        "retrieval_config": {
            "mode": args.retrieval_mode,
            "dense_candidates": args.dense_candidates,
            "lexical_candidates": args.lexical_candidates,
            "rrf_k": args.rrf_k,
            "dense_weight": args.dense_weight,
            "lexical_weight": args.lexical_weight,
        },
        "metrics": aggregate_metrics(details, args.retrieval_only),
        "metric_scope": {
            "accuracy": "not computed; no free-form answer labels",
            "citation": (
                "N/A: no retrieval evidence in no-RAG mode"
                if args.retrieval_mode == "none"
                else "model-emitted [n] markers mapped to cMedQA2 answer IDs"
            ),
            "hallucination_rate": "not computed; no hallucination labels",
            "rouge_l": "maximum character-level ROUGE-L over reference answers",
        },
        "evaluation_parameters": {
            "retrieval_only": args.retrieval_only,
            "do_sample": False,
            "max_new_tokens": (
                None if args.retrieval_only else args.max_new_tokens
            ),
            "load_in_4bit": args.load_in_4bit,
            "cpu_offload_layers": args.cpu_offload_layers,
            "adapter_path": args.adapter_path,
        },
        "resumed_samples": resumed_count,
        "generated_samples": generated_count,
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
