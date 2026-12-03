"""Build deterministic cMedQA2 test cases for end-to-end QA evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from typing import Any, Dict, Iterator


ROOT = Path(__file__).resolve().parents[1]


def iter_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--processed-dir",
        default=str(ROOT / "data" / "processed" / "cMedQA2"),
    )
    parser.add_argument("--count", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=None)
    parser.add_argument("--manifest", default=None)
    args = parser.parse_args()

    processed = Path(args.processed_dir).resolve()
    output = (
        Path(args.output).resolve()
        if args.output
        else ROOT
        / "artifacts"
        / "evaluation"
        / f"cmedqa2_test_{args.count}.jsonl"
    )
    manifest_path = (
        Path(args.manifest).resolve()
        if args.manifest
        else output.with_name(f"{output.stem}_manifest.json")
    )
    questions = {
        row["question_id"]: row["content"]
        for row in iter_jsonl(processed / "questions.jsonl")
    }
    answers = {
        row["answer_id"]: row["content"]
        for row in iter_jsonl(processed / "answers.jsonl")
    }
    positives: Dict[str, set[str]] = {}
    for row in iter_jsonl(processed / "test_candidate_labels.jsonl"):
        if int(row["label"]) == 1:
            positives.setdefault(row["question_id"], set()).add(row["answer_id"])

    eligible = sorted(
        (
            question_id
            for question_id, answer_ids in positives.items()
            if question_id in questions
            and any(answer_id in answers for answer_id in answer_ids)
        ),
        key=int,
    )
    if len(eligible) < args.count:
        raise SystemExit(
            f"Requested {args.count} cases but only {len(eligible)} are eligible"
        )
    rng = random.Random(args.seed)
    question_ids = sorted(rng.sample(eligible, args.count), key=int)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        for question_id in question_ids:
            gold_ids = sorted(positives[question_id], key=int)
            record = {
                "question_id": question_id,
                "question": questions[question_id],
                "gold_answer_ids": gold_ids,
                "reference_answers": [
                    answers[answer_id]
                    for answer_id in gold_ids
                    if answer_id in answers
                ],
            }
            handle.write(
                json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            )

    manifest = {
        "name": f"cmedqa2_test_{args.count}",
        "split": "test",
        "count": args.count,
        "seed": args.seed,
        "question_ids": question_ids,
        "source": "cMedQA2",
        "output": str(output),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({k: v for k, v in manifest.items() if k != "question_ids"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

