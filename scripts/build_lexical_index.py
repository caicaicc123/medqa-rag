"""Build a SQLite FTS5 lexical retrieval index for cMedQA2 metadata."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.rag.lexical import build_lexical_database  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-db",
        default=str(ROOT / "artifacts" / "cmedqa2" / "cmedqa2.sqlite"),
    )
    parser.add_argument("--source-table", default="chunks")
    parser.add_argument("--id-column", default="row_id")
    parser.add_argument("--text-columns", default="question,answer")
    parser.add_argument(
        "--output",
        default=str(ROOT / "artifacts" / "cmedqa2" / "cmedqa2.lexical.sqlite"),
    )
    parser.add_argument("--batch-size", type=int, default=2000)
    parser.add_argument("--stats", default=None)
    args = parser.parse_args()

    stats = build_lexical_database(
        source_database=args.source_db,
        source_table=args.source_table,
        id_column=args.id_column,
        text_columns=args.text_columns.split(","),
        output_path=args.output,
        batch_size=args.batch_size,
    )
    stats["version"] = "v1.3.0"
    stats["generated_at"] = datetime.now(timezone.utc).isoformat()
    if args.stats:
        stats_path = Path(args.stats).resolve()
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        stats_path.write_text(
            json.dumps(stats, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
