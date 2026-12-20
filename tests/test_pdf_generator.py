import pdfplumber
import pytest

import pdf_generator
from pdf_generator import _x


@pytest.fixture(autouse=True)
def pdf_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(pdf_generator, "PDF_OUTPUT_PATH", tmp_path)


def _text(path) -> str:
    with pdfplumber.open(path) as pdf:
        return "\n".join(page.extract_text() or "" for page in pdf.pages)


def test_markup_characters_are_escaped():
    assert _x("a < b & c > d") == "a &lt; b &amp; c &gt; d"
    assert _x(None) == ""


def test_unicode_scripts_become_markup():
    assert _x("Co₃O₄") == "Co<sub>3</sub>O<sub>4</sub>"
    assert _x("Fe²⁺") == "Fe<super>2+</super>"


def test_record_with_markup_like_text_renders():
    record = {
        "titles": [{"title": "Sample <b>x & y"}, {"title": "<PX-1>", "titleType": "AlternativeTitle"}],
        "creators": [{"name": "Example, A&B", "affiliation": [{"name": "Lab <1>"}]}],
        "contributors": [{"name": "Sample, <J>", "contributorType": "Producer"}],
        "descriptions": [{"description": "grain size < 63 µm, <sup", "descriptionType": "Abstract"}],
        "subjects": [{"subject": "a<b"}],
        "dates": [{"date": "2026-03-12", "dateType": "Created", "dateInformation": "<pressed>"}],
        "relatedIdentifiers": [{"relatedIdentifier": "10.1234/<x>", "relationType": "References"}],
    }
    path = pdf_generator.generate_igsn_pdf(record, "markup.pdf")
    text = _text(path)
    assert "Sample <b>x & y" in text
    assert "grain size < 63 µm, <sup" in text


def test_subscripts_are_not_lost():
    path = pdf_generator.generate_igsn_pdf({"titles": [{"title": "Co₃O₄ pellet"}]}, "scripts.pdf")
    text = _text(path)
    # sub-/superscripts are set on their own baseline, so the digits may come out on another line
    assert "3" in text and "4" in text and "pellet" in text
