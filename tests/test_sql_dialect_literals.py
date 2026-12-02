from db.sql_dialect import to_postgres


def test_question_marks_and_sql_keywords_inside_literals_are_preserved():
    source = "SELECT 'Why?', 'CURRENT_TIMESTAMP', 'GROUP_CONCAT(x)', CURRENT_TIMESTAMP WHERE id = ?"
    assert to_postgres(source) == "SELECT 'Why?', 'CURRENT_TIMESTAMP', 'GROUP_CONCAT(x)', NOW() WHERE id = %s"


def test_doubled_quotes_do_not_end_a_literal_early():
    source = "SELECT 'It''s a question?', \"literal?column\" FROM papers WHERE id = ?"
    assert to_postgres(source) == "SELECT 'It''s a question?', \"literal?column\" FROM papers WHERE id = %s"


def test_like_patterns_starting_with_placeholder_letters_are_escaped():
    source = "SELECT id FROM papers WHERE title LIKE '%science%' OR title LIKE '%biology%' OR title LIKE '%theory%' OR id = ?"
    assert to_postgres(source) == "SELECT id FROM papers WHERE title LIKE '%%science%%' OR title LIKE '%%biology%%' OR title LIKE '%%theory%%' OR id = %s"


def test_comments_do_not_create_bindings_or_receive_keyword_rewrites():
    source = "SELECT ? -- why? CURRENT_TIMESTAMP 100%\n/* GROUP_CONCAT(x)? %s */"
    assert to_postgres(source) == "SELECT %s -- why? CURRENT_TIMESTAMP 100%%\n/* GROUP_CONCAT(x)? %%s */"


def test_literal_parentheses_do_not_break_insert_or_aggregate_rewrites():
    assert to_postgres("INSERT OR IGNORE INTO papers (id, title) VALUES (?, 'why?)')") == (
        "INSERT INTO papers (id, title) VALUES (%s, 'why?)') ON CONFLICT (id) DO NOTHING"
    )
    assert to_postgres("SELECT GROUP_CONCAT('?)') FROM papers WHERE id = ?") == (
        "SELECT STRING_AGG(CAST('?)' AS TEXT), ',') FROM papers WHERE id = %s"
    )
