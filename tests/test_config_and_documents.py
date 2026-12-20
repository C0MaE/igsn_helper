import pytest
from docx import Document

import config
from documents import is_input_file, load_document, markdown_table


def test_load_env(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text(
        '# comment\nIGSN_T_QUOTED="Example, Jane"\nIGSN_T_COMMENT=value   # note\n'
        "IGSN_T_EMPTY=          # e.g. something\nIGSN_T_SET=from file\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("IGSN_T_SET", "from shell")
    for key in ("IGSN_T_QUOTED", "IGSN_T_COMMENT", "IGSN_T_EMPTY"):
        monkeypatch.delenv(key, raising=False)
    config.load_env(env)
    import os
    assert os.environ["IGSN_T_QUOTED"] == "Example, Jane"
    assert os.environ["IGSN_T_COMMENT"] == "value"
    assert os.environ["IGSN_T_EMPTY"] == ""
    assert os.environ["IGSN_T_SET"] == "from shell"
    for key in ("IGSN_T_QUOTED", "IGSN_T_COMMENT", "IGSN_T_EMPTY"):
        monkeypatch.delenv(key)


def test_data_curator(monkeypatch):
    monkeypatch.setenv("IGSN_CURATOR_NAME", "Curator, Carla")
    monkeypatch.setenv("IGSN_CURATOR_ORCID", "orcid.org/0000-0002-1825-0097")
    monkeypatch.setenv("IGSN_CURATOR_AFFILIATION", "Example University")
    monkeypatch.setenv("IGSN_CURATOR_AFFILIATION_ROR", "https://ror.org/00example/")
    curator = config.data_curator()
    assert curator["familyName"] == "Curator" and curator["contributorType"] == "DataCurator"
    assert curator["nameIdentifiers"][0]["nameIdentifier"] == "https://orcid.org/0000-0002-1825-0097"
    assert curator["affiliation"][0]["affiliationIdentifier"] == "https://ror.org/00example"


def test_data_curator_needs_family_and_given_name(monkeypatch):
    monkeypatch.setenv("IGSN_CURATOR_NAME", "Carla Curator")
    with pytest.raises(ValueError):
        config.data_curator()
    monkeypatch.setenv("IGSN_CURATOR_NAME", "")
    assert config.data_curator() is None


def test_markdown_table():
    assert markdown_table([["A", "B"], ["1", "x|y"], ["", ""]]) == "| A | B |\n| --- | --- |\n| 1 | x\\|y |"


def test_is_input_file(tmp_path):
    for name in ("a.docx", "b.pdf", "~$a.docx", ".hidden.pdf", "records.json"):
        (tmp_path / name).write_bytes(b"")
    assert sorted(p.name for p in tmp_path.iterdir() if is_input_file(p)) == ["a.docx", "b.pdf"]


def test_docx_text_table_and_scripts(tmp_path):
    path = tmp_path / "submission.docx"
    doc = Document()
    doc.add_paragraph("Contact person: Jane Example")
    p = doc.add_paragraph("Compound: Co")
    p.add_run("3").font.subscript = True
    p.add_run("O")
    p.add_run("4").font.subscript = True
    table = doc.add_table(rows=2, cols=2)
    table.rows[0].cells[0].text, table.rows[0].cells[1].text = "Sample ID", "Mass (mg)"
    table.rows[1].cells[0].text, table.rows[1].cells[1].text = "PX-001", "250"
    doc.save(path)

    loaded = load_document(path)
    assert not loaded.fatal
    assert "Contact person: Jane Example" in loaded.text
    assert "Co<sub>3</sub>O<sub>4</sub>" in loaded.text
    assert "| Sample ID | Mass (mg) |" in loaded.text and "| PX-001 | 250 |" in loaded.text


def test_unsupported_and_empty_documents(tmp_path):
    old = tmp_path / "old.doc"
    old.write_bytes(b"")
    loaded = load_document(old)
    assert loaded.fatal and loaded.warnings  # with a hint how to convert it

    empty = tmp_path / "empty.docx"
    Document().save(empty)
    loaded = load_document(empty)
    assert loaded.fatal and "no text found in document" in loaded.warnings
