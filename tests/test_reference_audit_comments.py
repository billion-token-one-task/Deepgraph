from agents.reference_auditor import audit_references, cited_keys


def test_commented_citations_do_not_count_or_create_dangling_keys():
    tex = r"""\section{Introduction}
Visible text. % \cite{hidden}
% \cite{a,b,c,d,e,f}
"""
    audit = audit_references(main_tex=tex, bibtex="", min_references=0, min_cited_references=1)
    assert audit["unique_cited_count"] == 0
    assert audit["undefined_citations"] == []
    assert any(i["standard"] == "Reference auditor / cited-reference size" for i in audit["issues"])
    assert not any(i["standard"] == "Reference auditor / citation style" for i in audit["issues"])


def test_commented_sections_do_not_reassign_visible_citations():
    tex = r"""\section{Introduction}
% \section{Method}
Visible citation \cite{visible}.
"""
    audit = audit_references(main_tex=tex, bibtex="")
    assert audit["citation_distribution"]["introduction"]["keys"] == ["visible"]
    assert audit["citation_distribution"]["method"]["keys"] == []


def test_escaped_percent_is_text_but_percent_after_a_linebreak_is_a_comment():
    assert cited_keys(r"Gain 10\% over \cite{visible}. % \cite{hidden}") == ["visible"]
    assert cited_keys(r"A linebreak \\% \cite{hidden}" + "\n" + r"\cite{visible}") == ["visible"]
    assert cited_keys(r"A linebreak and percent \\\% \cite{visible}") == ["visible"]
