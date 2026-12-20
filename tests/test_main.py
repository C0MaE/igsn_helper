import json

import pytest

import main
from conftest import FakeClient
from igsn import IGSNExtraction
from llm_client import GenerationError


def test_ask_json_retries_unusable_answer_with_other_seed(recorder):
    client = FakeClient(answers=['{"title": "only a title"}',
                                 {"title": "T", "abstract": "A", "keywords": [], "issues": []}])
    result = main.ask_json(client, "prompt", main.SampleText, recorder, "write sample 1")
    assert result["title"] == "T"
    assert [c["seed"] for c in client.calls] == [None, 1]
    assert [p["pass"] for p in recorder.passes] == ["write sample 1", "write sample 1 (retry 1)"]


def test_ask_json_gives_up_after_retries(recorder):
    client = FakeClient(answers=["not json", "still not json"])
    with pytest.raises(GenerationError, match="unusable answer"):
        main.ask_json(client, "prompt", main.SampleText, recorder, "write")


def test_single_call_extraction(recorder, extraction, source_text):
    client = FakeClient(answers=[extraction])
    result, notes = main.extract_data_to_json(client, source_text, recorder)
    assert len(result["samples"]) == 2 and notes == []
    IGSNExtraction.model_validate(result)


def test_too_long_answer_falls_back_to_steps(recorder, extraction, source_text, too_long, monkeypatch):
    monkeypatch.setattr(main, "BATCH_SIZE", 1)
    index = {"shared": extraction["shared"], "samples": [{"label": "PX-001"}, {"label": "PX-002"}]}
    client = FakeClient(answers=[too_long, index,
                                 {"samples": [extraction["samples"][0]]},
                                 {"samples": [extraction["samples"][1]]}])
    result, notes = main.extract_data_to_json(client, source_text, recorder)

    assert [s["sampleCode"] for s in result["samples"]] == ["PX-001", "PX-002"]
    assert result["shared"] == extraction["shared"]
    assert "extracted in steps" in notes[0]
    # each batch prompt names its samples, after the document
    assert client.calls[2]["prompt"].rstrip().endswith("1. PX-001")
    assert client.calls[3]["prompt"].rstrip().endswith("2. PX-002")
    # the failed first call is part of the provenance
    assert "error" in recorder.passes[0]


def test_batch_with_wrong_sample_count_is_noted(recorder, extraction, source_text):
    index = {"shared": extraction["shared"], "samples": [{"label": "PX-001"}, {"label": "PX-002"}]}
    client = FakeClient(answers=[index, {"samples": [extraction["samples"][0]]}])
    result, notes = main.extract_data_to_json(client, source_text, recorder, split=True)
    assert len(result["samples"]) == 1
    assert any("asked for 2 sample(s), got 1" in n for n in notes)


def test_failed_document_sets_exit_status(tmp_path, monkeypatch, too_long):
    """A document that fails gets a provenance file with the error, and main reports it."""
    submission = tmp_path / "broken.docx"
    from docx import Document
    doc = Document()
    doc.add_paragraph("Sample PX-1, a made-up pellet.")
    doc.save(submission)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(main, "JSON_OUTPUT_PATH", tmp_path / "json")
    monkeypatch.setattr(main, "OllamaClient", lambda **kw: FakeClient(answers=["{}", "{}", "{}", "{}"]))

    result = main.main(files=[submission], lookups=False)

    assert [f.name for f, _ in result["failed"]] == ["broken.docx"]
    provenance = json.loads((tmp_path / "json" / "broken.provenance.json").read_text())
    assert "unusable answer" in provenance["error"]
    assert provenance["source"]["fileSha256"]
