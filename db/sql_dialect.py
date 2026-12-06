"""Translate SQLite-oriented SQL to PostgreSQL where patterns are fixed."""

from __future__ import annotations

import re


_QUOTED_OR_COMMENT = re.compile(
    r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|--[^\r\n]*|/\*.*?\*/",
    re.DOTALL,
)


def to_postgres(sql: str) -> str:
    """Best-effort ? -> %s and common SQLite idioms. Review generated SQL for edge cases."""
    protected: list[str] = []

    def protect(match: re.Match[str]) -> str:
        protected.append(match.group(0))
        return f"\x00{len(protected) - 1}\x00"

    out = _QUOTED_OR_COMMENT.sub(protect, sql).replace("?", "%s")
    out = re.sub(
        r"GROUP_CONCAT\s*\(\s*DISTINCT\s+([^)]+?)\s*\)",
        r"STRING_AGG(DISTINCT CAST(\1 AS TEXT), ',')",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"GROUP_CONCAT\s*\(\s*([^)]+?)\s*\)",
        r"STRING_AGG(CAST(\1 AS TEXT), ',')",
        out,
        flags=re.IGNORECASE,
    )
    # psycopg treats "%" as the start of a placeholder, so SQLite LIKE patterns
    # such as '.%' must be escaped after positional placeholders are rewritten.
    out = re.sub(r"(?<!%)%(?![%sbt(])", "%%", out)
    out = out.replace("CURRENT_TIMESTAMP", "NOW()")
    # INSERT OR IGNORE INTO papers -> ON CONFLICT DO NOTHING
    out = re.sub(
        r"INSERT OR IGNORE INTO papers\s*\(([^)]+)\)\s*VALUES\s*\(([^)]+)\)",
        r"INSERT INTO papers (\1) VALUES (\2) ON CONFLICT (id) DO NOTHING",
        out,
        flags=re.IGNORECASE | re.DOTALL,
    )
    out = re.sub(
        r"INSERT OR IGNORE INTO methods\s*\(([^)]+)\)\s*VALUES\s*\(([^)]+)\)",
        r"INSERT INTO methods (\1) VALUES (\2) ON CONFLICT (name) DO NOTHING",
        out,
        flags=re.IGNORECASE | re.DOTALL,
    )
    out = re.sub(
        r"INSERT OR IGNORE INTO taxonomy_nodes\s*\(([^)]+)\)\s*VALUES\s*\(([^)]+)\)",
        r"INSERT INTO taxonomy_nodes (\1) VALUES (\2) ON CONFLICT (id) DO NOTHING",
        out,
        flags=re.IGNORECASE | re.DOTALL,
    )
    out = out.replace("INSERT OR REPLACE INTO", "INSERT INTO")
    # Caller must add ON CONFLICT for REPLACE cases — handled in specialized paths
    # psycopg scans percent signs even inside quoted strings and comments.
    # Restore their SQL text without treating literal %s/%b/%t as parameters.
    return re.sub(
        r"\x00(\d+)\x00",
        lambda match: protected[int(match.group(1))].replace("%", "%%"),
        out,
    )
