from agents.reference_auditor import audit_references, parse_bib_entries


BIBTEX = r'''
@Comment{archived, This is an explanatory note, not a reference.}
@STRING{venue="Research, Review"}
@PREAMBLE{"Prefix, text"}
@article{actual,
  title={An actual publication},
  author={A. Researcher},
  year={2025},
  journal=venue
}
'''


def test_bibtex_directives_are_not_publication_entries():
    entries = parse_bib_entries(BIBTEX)
    assert set(entries) == {"actual"}
    assert entries["actual"]["entry_type"] == "article"
    assert entries["actual"]["fields"]["title"] == "An actual publication"


def test_directives_cannot_inflate_the_bibliography_size_gate():
    audit = audit_references(
        main_tex=r"\section{Introduction}\cite{actual}", bibtex=BIBTEX,
        min_references=2, min_cited_references=1,
    )
    assert audit["bibliography_entry_count"] == 1
    assert audit["metadata_checked_count"] == 1
    assert audit["undefined_citations"] == []
    assert any(i["standard"] == "Reference auditor / bibliography size" for i in audit["issues"])
    assert not any(i["standard"] == "Reference auditor / metadata" for i in audit["issues"])
