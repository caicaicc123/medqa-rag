"""Build the version comparison table from per-version metric reports."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    metrics_dir = ROOT / "reports" / "metrics"
    formal_v10 = metrics_dir / "v1.0.0.json"
    local_v10 = metrics_dir / "v1.0.0_local0.5b.json"
    v10_path = formal_v10 if formal_v10.is_file() else local_v10
    reports = {
        "v1.0.0": json.loads(v10_path.read_text(encoding="utf-8")),
        "v1.1.0": json.loads(
            (metrics_dir / "v1.1.0.json").read_text(encoding="utf-8")
        ),
    }
    versions = list(reports)
    v10_label = (
        "v1.0.0"
        if reports["v1.0.0"].get("evaluation_status") == "formal"
        else "v1.0.0 (local preliminary)"
    )

    def display(value: object, percent: bool = True) -> str:
        if value is None:
            return "N/A"
        if percent:
            return f"{float(value) * 100:.2f}%"
        return f"{float(value):.4f} s"

    columns = [
        ("Accuracy", "accuracy", True),
        ("Citation P", "citation_precision", True),
        ("Citation R", "citation_recall", True),
        ("Citation F1", "citation_f1", True),
        ("Hallucination", "hallucination_rate", True),
        ("Refusal Acc.", "refusal_accuracy", True),
        ("Latency", "avg_latency_seconds", False),
    ]
    rows = []
    for version in versions:
        report = reports[version]["metrics"]
        rows.append(
            {
                "version": version,
                **{
                    key: display(report.get(key), percent)
                    for _, key, percent in columns
                },
            }
        )

    markdown_lines = [
        "# v1.0 vs v1.1 指标对比",
        "",
        "v1.1 只有检索能力，没有生成回答。Accuracy、Hallucination 和 Refusal "
        "在 v1.1 中标记为 N/A；Citation P/R/F1 使用 Top-5 检索 answer ID 计算。",
        "",
        "| 版本 | 配置 | " + " | ".join(name for name, _, _ in columns) + " |",
        "|---|---|" + "---:|" * len(columns),
    ]
    for version, row in zip(versions, rows):
        display_version = v10_label if version == "v1.0.0" else version
        markdown_lines.append(
            f"| {display_version} | {reports[version]['configuration']} | "
            + " | ".join(row[key] for _, key, _ in columns)
            + " |"
        )
    markdown_lines.extend(
        [
            "",
            "## 口径说明",
            "",
            "- v1.0 使用本地 Qwen2.5-0.5B-Instruct，在固定 500 条 cMedQA2 "
            "test 问题上直接回答。",
            "- v1.0 使用同一个本地 Qwen 模型作为 Judge；15 条生成结果只包含无效"
            "标点，51 条 Judge 判断无法可靠解析，均按保守口径记为错误；该结果属于"
            "本地小模型初测，需在服务器 7B 上复测。",
            "- 正式的 v1.0 成绩为空，等待服务器 Qwen2.5-7B-Instruct 在相同 500 "
            "条问题上重新生成和 Judge。",
            "- v1.1 使用 BGE-small-zh-v1.5 + FAISS，在 226,266 条回答全语料上"
            "评估 4,000 条官方 test 问题。",
            "- 两组指标不是完全相同任务：v1.0 衡量直接回答质量，v1.1 衡量证据检索"
            "质量。最终 RAG 对比要使用相同 500 条问题并同时生成答案和引用。",
            "",
        ]
    )
    markdown_path = ROOT / "reports" / "metrics" / "version_comparison_v1.md"
    json_path = ROOT / "reports" / "metrics" / "version_comparison_v1.json"
    markdown_path.write_text("\n".join(markdown_lines), encoding="utf-8")
    json_path.write_text(
        json.dumps({"versions": versions, "rows": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(markdown_path)
    print(json_path)


if __name__ == "__main__":
    main()

