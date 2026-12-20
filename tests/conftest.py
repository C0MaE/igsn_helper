"""Shared fixtures. All test data is made up: no real submissions in tests."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from llm_client import LLMResponse, OutputTooLong

# ORCID's own documented example iD, not a real researcher.
EXAMPLE_ORCID = "0000-0002-1825-0097"

SOURCE_TEXT = f"""\
Sample registration request

Contact person: Jane Example (ORCID {EXAMPLE_ORCID}), Example University.
Prepared by: John Sample, Example University.

Sample preparation: powders were dried at 120 °C and pressed into pellets of 13 mm diameter.

| Sample ID | Compound | Mass (mg) | Pressed |
| --- | --- | --- | --- |
| PX-001 | Co<sub>3</sub>O<sub>4</sub> | 250 | 12.03.2026 |
| PX-002 | NiO | 310 | 13.03.2026 |

Related publication: https://doi.org/10.1234/example.5678
"""


def person(name, given, family, role="", orcid=None):
    return {
        "name": name, "givenName": given, "familyName": family, "role": role,
        "nameIdentifiers": ([{"nameIdentifier": orcid, "nameIdentifierScheme": "ORCID",
                              "schemeURI": "https://orcid.org/"}] if orcid else []),
        "affiliation": [{"name": "Example University"}],
    }


def sample(code, facts, dates=()):
    return {
        "sampleCode": code, "givenTitle": "", "givenDescription": "", "facts": list(facts),
        "subjects": [], "dates": [{"date": d, "dateType": "Created"} for d in dates],
        "relatedIdentifiers": [],
    }


@pytest.fixture
def source_text() -> str:
    return SOURCE_TEXT


@pytest.fixture
def extraction() -> dict:
    """A pass-1 answer as the model might give it for SOURCE_TEXT."""
    return {
        "shared": {
            "creators": [
                person("Example, Jane", "Jane", "Example", "Contact person", EXAMPLE_ORCID),
                person("Sample, John", "John", "Sample", "Prepared by"),
            ],
            "preparation": "powders were dried at 120 °C and pressed into pellets of 13 mm diameter.",
            "subjects": [{"subject": "pellets"}],
            "dates": [],
            "relatedIdentifiers": [{"relatedIdentifier": "https://doi.org/10.1234/example.5678",
                                    "relatedIdentifierType": "DOI", "relationType": "References"}],
        },
        "samples": [
            sample("PX-001", ["Compound: Co3O4", "Mass (mg): 250"], ["12.03.2026"]),
            sample("PX-002", ["Compound: NiO", "Mass (mg): 310"], ["13.03.2026"]),
        ],
    }


@dataclass
class FakeClient:
    """Stands in for OllamaClient: answers from a list, one per call.
    An answer that is an exception instance is raised instead."""

    answers: list
    options: dict = field(default_factory=lambda: {"seed": 0, "num_ctx": 16384, "num_predict": 8192})
    model: str = "fake"
    host: str | None = None
    calls: list = field(default_factory=list)

    def unload(self):
        pass

    def chat(self, prompt, schema=None, think=None, seed=None):
        self.calls.append({"prompt": prompt, "seed": seed})
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        content = answer if isinstance(answer, str) else json.dumps(answer)
        return LLMResponse(content=content, model=self.model, options=dict(self.options),
                           prompt_sha256="0", cache_key="0", cached=False, duration_s=0.1)


@pytest.fixture
def too_long() -> OutputTooLong:
    return OutputTooLong("output cut off at the limit of 8192 tokens")


@pytest.fixture
def recorder(tmp_path: Path):
    from provenance import ProvenanceRecorder

    source = tmp_path / "submission.docx"
    source.write_bytes(b"made-up document")
    return ProvenanceRecorder(source, SOURCE_TEXT)
