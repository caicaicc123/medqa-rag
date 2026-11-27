"""Plot the v1.0 and v1.1 metric snapshots."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics_dir = ROOT / "reports" / "metrics"
    formal_v10 = metrics_dir / "v1.0.0.json"
    local_v10 = metrics_dir / "v1.0.0_local0.5b.json"
    v10_path = formal_v10 if formal_v10.is_file() else local_v10
    v10 = json.loads(v10_path.read_text(encoding="utf-8"))[
        "metrics"
    ]
    v11 = json.loads((metrics_dir / "v1.1.0.json").read_text(encoding="utf-8"))[
        "metrics"
    ]

    figure, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    labels = ["Accuracy", "Citation F1", "Hallucination"]
    values = [
        v10["accuracy"] * 100,
        v10["citation_f1"] * 100,
        v10["hallucination_rate"] * 100,
    ]
    bars = axes[0].bar(labels, values, color=["#246b58", "#6f9f8c", "#d38b5d"])
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("Percent")
    axes[0].set_title("v1.0 Direct Qwen (local preliminary)")
    axes[0].grid(axis="y", alpha=0.2)
    for bar, value in zip(bars, values):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            value + 1.5,
            f"{value:.2f}%",
            ha="center",
        )

    labels = ["Recall@1", "Recall@5", "Recall@10", "Citation F1@5"]
    values = [
        v11["recall_at_1"] * 100,
        v11["recall_at_5"] * 100,
        v11["recall_at_10"] * 100,
        v11["citation_f1"] * 100,
    ]
    bars = axes[1].bar(labels, values, color=["#315f86", "#4e7fa8", "#6c9fc7", "#9d7bb7"])
    axes[1].set_ylim(0, max(30, max(values) + 5))
    axes[1].set_ylabel("Percent")
    axes[1].set_title("v1.1 Retrieval Baseline")
    axes[1].tick_params(axis="x", rotation=12)
    axes[1].grid(axis="y", alpha=0.2)
    for bar, value in zip(bars, values):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.7,
            f"{value:.2f}%",
            ha="center",
        )

    figure.suptitle("MediQwen Version Metrics", fontsize=15, fontweight="bold")
    figure.tight_layout()
    output = ROOT / "reports" / "figures" / "v1_metrics_comparison.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)
    print(output)


if __name__ == "__main__":
    main()

