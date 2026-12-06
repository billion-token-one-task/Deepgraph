import json

import pytest

from agents.llm_client import parse_llm_json_text


@pytest.mark.parametrize("value", [
    "True False None are literal words",
    "Unicode “quotes” and reader’s apostrophe",
    "<thinking>quoted source material</thinking>",
    "```think\nquoted source material\n```",
    "```json {} ```",
    "```json [1,2] ```",
])
def test_valid_json_string_values_are_never_rewritten(value):
    expected = {"source": value}
    parsed, _ = parse_llm_json_text(json.dumps(expected, ensure_ascii=False))
    assert parsed == expected


def test_repairs_only_syntax_outside_strings():
    text = '{"source": "True False None, } and , ] with “quotes”", "ok": True,}'
    parsed, _ = parse_llm_json_text(text)
    assert parsed == {
        "source": "True False None, } and , ] with “quotes”",
        "ok": True,
    }


def test_fenced_json_preserves_literals_during_trailing_comma_repair():
    parsed, _ = parse_llm_json_text('```json\n{"value": "None, ]", "items": [1,],}\n```')
    assert parsed == {"value": "None, ]", "items": [1]}


def test_real_thinking_block_is_removed_but_fenced_evidence_is_kept():
    text = '<thinking>{"draft": 1}</thinking>\n```json\n{"source": "<thinking>None</thinking>"}\n```'
    parsed, _ = parse_llm_json_text(text)
    assert parsed == {"source": "<thinking>None</thinking>"}


def test_escaped_quotes_keep_literal_tokens_inside_the_string():
    parsed, _ = parse_llm_json_text(r'{"source": "say \"True\" and \\None", "ok": False,}')
    assert parsed == {"source": 'say "True" and \\None', "ok": False}


@pytest.mark.parametrize("text", [
    '\ufeff{"source": "```json {} ```"}',
    '{"source": "```json {} ```",}',
])
def test_repairable_outer_document_takes_precedence_over_quoted_fences(text):
    assert parse_llm_json_text(text) == ({"source": "```json {} ```"}, "direct")


@pytest.mark.parametrize("prefix", ["<thinking>x</thinking>", "Result: "])
def test_quoted_fences_remain_data_after_prose_or_thinking(prefix):
    parsed, _ = parse_llm_json_text(prefix + json.dumps({"source": "```json {} ```"}))
    assert parsed == {"source": "```json {} ```"}


def test_smart_structural_quotes_do_not_expose_string_literals_to_repair():
    parsed, _ = parse_llm_json_text('{“label”: “True None”, “ok”: True}')
    assert parsed == {"label": "True None", "ok": True}
