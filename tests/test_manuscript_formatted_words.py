import pytest

from agents.manuscript_length_auditor import word_count, _canonical_section_words


@pytest.mark.parametrize("command", [
    "emph", "textbf", "textit", "texttt", "textrm", "textsf", "textsc",
    "textnormal", "underline", "mbox",
])
def test_visible_formatting_preserves_the_prose_word_count(command):
    sentence = "We observe robust gains across multiple settings."
    formatted = rf"We \{command}{{observe robust gains}} across multiple settings."
    assert word_count(formatted) == word_count(sentence) == 7


def test_nested_formatting_counts_each_visible_word_once():
    assert word_count(r"\textbf{Robust \emph{model performance} improves}") == 4


def test_section_budget_includes_formatted_prose_and_excludes_labels():
    sections = _canonical_section_words(
        r"\section{Method}\label{sec:unrelated label words}"
        r"We \emph{evaluate robust models} on diverse tasks."
    )
    assert sections["method"] == 7


def test_citations_and_excluded_environments_stay_out_of_word_count():
    text = r"Useful evidence \cite{unrelated citation words}. \begin{equation}hidden words\end{equation}"
    assert word_count(text) == 2
