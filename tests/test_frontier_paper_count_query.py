import sqlite3

import pytest

from meta_harness import frontier_source
from meta_harness.frontier_builder import FrontierBuildError


@pytest.fixture
def graph(monkeypatch):
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript("""
        CREATE TABLE papers (id TEXT PRIMARY KEY, title TEXT, published_date TEXT, status TEXT);
        CREATE TABLE results (id INTEGER PRIMARY KEY, paper_id TEXT, is_sota INTEGER);
        CREATE TABLE claims (id INTEGER PRIMARY KEY, paper_id TEXT, grounding_status TEXT);
        CREATE INDEX idx_results_paper ON results(paper_id);
        CREATE INDEX idx_claims_paper ON claims(paper_id);
    """)
    conn.executemany("INSERT INTO papers VALUES (?, ?, ?, 'reasoned')", [
        ("rich", "Rich evidence", "2026-03-01"),
        ("empty", "Empty paper", "2026-01-01"),
        ("claims-only", "Claims", "2026-02-01"),
        ("results-only", "Results", "2026-02-01"),
    ])
    conn.executemany("INSERT INTO results (paper_id, is_sota) VALUES ('rich', ?)",
                     [(int(i % 4 == 0),) for i in range(400)])
    conn.executemany("INSERT INTO claims (paper_id, grounding_status) VALUES ('rich', ?)",
                     [("verified" if i % 3 == 0 else "weak",) for i in range(600)])
    conn.executemany("INSERT INTO claims (paper_id, grounding_status) VALUES ('claims-only', ?)",
                     [("verified",), ("verified",), ("weak",)])
    conn.execute("INSERT INTO results (paper_id, is_sota) VALUES ('results-only', 1)")
    monkeypatch.setattr(frontier_source.db, "fetchall", lambda sql, params: [
        dict(row) for row in conn.execute(sql, params)
    ])
    try:
        yield conn
    finally:
        conn.close()


def test_rich_paper_counts_avoid_the_results_by_claims_product(graph):
    progress_calls = 0

    def progress():
        nonlocal progress_calls
        progress_calls += 1
        return 0

    graph.set_progress_handler(progress, 1000)
    rows = frontier_source.EvidenceGraphFrontierSource()._papers(["rich"])
    graph.set_progress_handler(None, 0)
    assert [(r["result_count"], r["sota_result_count"], r["grounded_claim_count"]) for r in rows] == [(400, 100, 200)]
    print(f"SQLite progress ticks (1000 VM instructions): {progress_calls}")
    # A generous instruction budget catches a multiplicative join without a
    # wall-clock assertion that depends on the machine running this test.
    assert progress_calls < 100


def test_zero_and_single_arm_counts_ordering_and_scope_are_preserved(graph):
    rows = frontier_source.EvidenceGraphFrontierSource()._papers([
        "empty", "results-only", "claims-only", "empty",
    ])
    assert [r["id"] for r in rows] == ["claims-only", "results-only", "empty"]
    assert [(r["result_count"], r["sota_result_count"], r["grounded_claim_count"]) for r in rows] == [
        (0, 0, 2), (1, 1, 0), (0, 0, 0),
    ]


def test_a_missing_linked_paper_is_still_refused(graph):
    with pytest.raises(FrontierBuildError, match="missing:unknown"):
        frontier_source.EvidenceGraphFrontierSource()._papers(["rich", "unknown"])
