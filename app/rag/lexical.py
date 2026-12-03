"""Chinese-aware lexical retrieval backed by SQLite FTS5."""

from __future__ import annotations

import re
import sqlite3
import threading
import unicodedata
from pathlib import Path
from typing import Iterable, List


_CJK_RUN = re.compile(r"[\u3400-\u9fff]+")
_LATIN_OR_NUMBER = re.compile(r"[a-z0-9]+")
_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _validate_identifier(value: str, label: str) -> str:
    if not _IDENTIFIER.fullmatch(value):
        raise ValueError(f"Invalid SQLite {label}: {value!r}")
    return value


def tokenize_chinese(text: str) -> List[str]:
    """Tokenize with CJK bigrams and normalized Latin/number tokens."""
    normalized = unicodedata.normalize("NFKC", text or "").lower()
    tokens: List[str] = []
    for run in _CJK_RUN.findall(normalized):
        if len(run) == 1:
            tokens.append(run)
            continue
        tokens.extend(run[index : index + 2] for index in range(len(run) - 1))
    tokens.extend(_LATIN_OR_NUMBER.findall(normalized))
    return tokens


def build_match_query(query: str) -> str:
    tokens = list(dict.fromkeys(tokenize_chinese(query)))
    return " OR ".join(f'"{token}"' for token in tokens)


class LexicalRetriever:
    def __init__(self, database_path: str | Path, table: str = "lexical_fts") -> None:
        self.database_path = Path(database_path)
        self.table = _validate_identifier(table, "table")
        self._connection: sqlite3.Connection | None = None
        self._lock = threading.RLock()

    @property
    def ready(self) -> bool:
        return self.database_path.is_file()

    def _load(self) -> sqlite3.Connection:
        if self._connection is not None:
            return self._connection
        if not self.ready:
            raise FileNotFoundError(f"Lexical index not found: {self.database_path}")
        connection = sqlite3.connect(
            f"file:{self.database_path.as_posix()}?mode=ro",
            uri=True,
            check_same_thread=False,
        )
        connection.execute("PRAGMA query_only=ON")
        self._connection = connection
        return connection

    def search(self, query: str, limit: int) -> List[dict]:
        match_query = build_match_query(query)
        if not match_query:
            return []
        limit = max(1, min(int(limit), 500))
        with self._lock:
            connection = self._load()
            rows = connection.execute(
                f"""
                SELECT rowid, bm25({self.table}) AS score
                FROM {self.table}
                WHERE {self.table} MATCH ?
                ORDER BY score
                LIMIT ?
                """,
                (match_query, limit),
            ).fetchall()
        return [
            {"row_id": int(row_id), "rank": rank, "score": float(score)}
            for rank, (row_id, score) in enumerate(rows, start=1)
        ]

    def close(self) -> None:
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None


def build_lexical_database(
    source_database: str | Path,
    source_table: str,
    id_column: str,
    text_columns: Iterable[str],
    output_path: str | Path,
    batch_size: int = 2000,
) -> dict:
    """Build a standalone contentless FTS5 index using source row IDs."""
    source_database = Path(source_database).resolve()
    output_path = Path(output_path).resolve()
    source_table = _validate_identifier(source_table, "source table")
    id_column = _validate_identifier(id_column, "ID column")
    columns = [_validate_identifier(column, "text column") for column in text_columns]
    if not columns:
        raise ValueError("At least one text column is required")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f"{output_path.name}.building")
    if temporary_path.exists():
        temporary_path.unlink()
    if output_path.exists():
        output_path.unlink()

    source = sqlite3.connect(
        f"file:{source_database.as_posix()}?mode=ro",
        uri=True,
    )
    target = sqlite3.connect(temporary_path)
    try:
        target.execute("PRAGMA journal_mode=OFF")
        target.execute("PRAGMA synchronous=OFF")
        target.execute("PRAGMA temp_store=MEMORY")
        target.execute(
            "CREATE VIRTUAL TABLE lexical_fts "
            "USING fts5(tokens, content='', tokenize='unicode61')"
        )
        target.execute(
            "CREATE TABLE lexical_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        target.executemany(
            "INSERT INTO lexical_meta(key, value) VALUES (?, ?)",
            [
                ("source_database", str(source_database)),
                ("source_table", source_table),
                ("id_column", id_column),
                ("text_columns", ",".join(columns)),
            ],
        )

        projected = ", ".join([id_column, *columns])
        cursor = source.execute(
            f"SELECT {projected} FROM {source_table} ORDER BY {id_column}"
        )
        total = source.execute(
            f"SELECT COUNT(*) FROM {source_table}"
        ).fetchone()[0]
        completed = 0
        pending = []
        for record in cursor:
            row_id = int(record[0])
            text = " ".join(str(value or "") for value in record[1:])
            tokens = tokenize_chinese(text)
            pending.append((row_id, " ".join(tokens)))
            if len(pending) < batch_size:
                continue
            target.executemany(
                "INSERT INTO lexical_fts(rowid, tokens) VALUES (?, ?)",
                pending,
            )
            target.commit()
            completed += len(pending)
            pending.clear()
            if completed % 10000 < batch_size or completed == total:
                print(f"indexed={completed}/{total}", flush=True)

        if pending:
            target.executemany(
                "INSERT INTO lexical_fts(rowid, tokens) VALUES (?, ?)",
                pending,
            )
            completed += len(pending)
            target.commit()
        target.execute("INSERT INTO lexical_fts(lexical_fts) VALUES('optimize')")
        target.execute(
            "INSERT OR REPLACE INTO lexical_meta(key, value) VALUES (?, ?)",
            ("rows", str(completed)),
        )
        target.commit()
    finally:
        source.close()
        target.close()

    temporary_path.replace(output_path)
    return {
        "source_database": str(source_database),
        "source_table": source_table,
        "id_column": id_column,
        "text_columns": columns,
        "rows": completed,
        "output": str(output_path),
        "bytes": output_path.stat().st_size,
    }
