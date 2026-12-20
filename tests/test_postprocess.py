from datetime import date

import pytest

from conftest import EXAMPLE_ORCID
from postprocess import _iso_date, _plain, _strip_titles, build_records, contributor_type, verify_extraction


@pytest.mark.parametrize("raw, iso", [
    ("2026-03-12", "2026-03-12"),
    ("2026-03", "2026-03"),
    ("2025/2026", "2025/2026"),
    ("12.03.2026", "2026-03-12"),
    ("1. 3. 2026", "2026-03-01"),
    ("12 March 2026", "2026-03-12"),
    ("March 12, 2026", "2026-03-12"),
    ("12. Mär 2026", "2026-03-12"),
    ("3 Okt 2026", "2026-10-03"),
    ("03/04/2026", None),   # day/month order unknown
    ("31.02.2026", None),   # no such day
    ("spring 2026", None),
])
def test_iso_date(raw, iso):
    assert _iso_date(raw) == iso


@pytest.mark.parametrize("role, expected", [
    ("Data curator", "DataCurator"),
    ("Prepared by", "Producer"),
    ("sample preparation", "Producer"),
    ("Project leader", "ProjectLeader"),
    ("Principal investigator", "ContactPerson"),
    ("Contact person", "ContactPerson"),
    ("PhD student", "Researcher"),
    ("measurements", "DataCollector"),
    ("cook", None),
])
def test_contributor_type(role, expected):
    assert contributor_type(role) == expected


def test_strip_academic_titles():
    assert _strip_titles("Prof. Dr. Jane") == "Jane"
    assert _strip_titles("Dr.-Ing. John") == "John"
    assert _strip_titles("Drake") == "Drake"


def test_plain_converts_loader_markup():
    assert _plain("Co<sub>3</sub>O<sub>4</sub>") == "Co₃O₄"
    assert _plain({"a": ["Fe<sup>2+</sup>"]}) == {"a": ["Fe²⁺"]}
    assert _plain("x<sub>ab</sub>") == "xab"  # letters have no reliable Unicode form: kept as plain text


class TestVerifyExtraction:
    def test_keeps_copied_values(self, extraction, source_text):
        verified, changes = verify_extraction(extraction, source_text)
        assert verified["shared"]["creators"][0]["role"] == "Contact person"
        assert verified["samples"][0]["facts"] == ["Compound: Co3O4", "Mass (mg): 250"]
        assert not [c for c in changes if c.startswith("dropped")]

    def test_does_not_change_its_input(self, extraction, source_text):
        before = repr(extraction)
        extraction["shared"]["creators"][1]["role"] = "Supervisor"
        verify_extraction(extraction, source_text)
        assert repr(extraction) != before and extraction["shared"]["creators"][1]["role"] == "Supervisor"

    def test_drops_role_not_next_to_name(self, extraction, source_text):
        extraction["shared"]["creators"][1]["role"] = "Supervisor"
        verified, changes = verify_extraction(extraction, source_text)
        assert verified["shared"]["creators"][1]["role"] == ""
        assert any("dropped role 'Supervisor'" in c for c in changes)

    def test_drops_invented_fact_and_keyword(self, extraction, source_text):
        extraction["samples"][0]["facts"].append("Density: 6.11 g/cm3")
        extraction["samples"][0]["subjects"] = [{"subject": "spinel structure"}]
        verified, changes = verify_extraction(extraction, source_text)
        assert "Density: 6.11 g/cm3" not in verified["samples"][0]["facts"]
        assert verified["samples"][0]["subjects"] == []
        assert len([c for c in changes if c.startswith("sample 1: dropped")]) == 2

    def test_recovers_missed_orcid(self, extraction, source_text):
        extraction["shared"]["creators"][0]["nameIdentifiers"] = []
        verified, changes = verify_extraction(extraction, source_text)
        identifiers = verified["shared"]["creators"][0]["nameIdentifiers"]
        assert identifiers[0]["nameIdentifier"] == f"https://orcid.org/{EXAMPLE_ORCID}"
        assert verified["shared"]["creators"][1]["nameIdentifiers"] == []
        assert any("added ORCID" in c for c in changes)

    def test_sample_code_from_end_of_title(self, extraction, source_text):
        text = source_text + "\nCobalt oxide pellet (PX-001)\n"
        extraction["samples"][0].update(sampleCode="", givenTitle="Cobalt oxide pellet (PX-001)")
        verified, _ = verify_extraction(extraction, text)
        assert verified["samples"][0]["sampleCode"] == "PX-001"


class TestBuildRecords:
    @pytest.fixture
    def built(self, extraction, source_text):
        verified, _ = verify_extraction(extraction, source_text)
        texts = [{"title": "Cobalt oxide pellet", "abstract": "A Co3O4 pellet of 250 mg.",
                  "keywords": ["Co3O4", "PX-001"], "issues": []}, None]
        curator = {"name": "Curator, Carla", "nameType": "Personal", "givenName": "Carla",
                   "familyName": "Curator", "contributorType": "DataCurator",
                   "nameIdentifiers": [], "affiliation": []}
        return build_records(verified, source_text, today=date(2026, 6, 1), texts=texts, curator=curator)

    def test_one_record_per_sample(self, built):
        records, _ = built
        assert len(records) == 2
        assert records[0]["titles"][0]["title"] == "Cobalt oxide pellet"
        assert {"title": "PX-001", "titleType": "AlternativeTitle", "lang": "en-US"} in records[0]["titles"]

    def test_fixed_repository_fields(self, built):
        records, changes = built
        assert records[0]["publisher"]["name"] == "Kiel University"
        assert records[0]["types"] == {"resourceTypeGeneral": "PhysicalObject", "resourceType": "Material sample"}
        assert records[0]["publicationYear"] == "2026"
        assert "publicationYear: 2026 (registration year, none stated in source)" in changes

    def test_roles_become_contributors_plus_curator(self, built):
        records, _ = built
        types = [(c["name"], c["contributorType"]) for c in records[0]["contributors"]]
        assert types == [("Example, Jane", "ContactPerson"), ("Sample, John", "Producer"),
                         ("Curator, Carla", "DataCurator")]

    def test_dates_doi_and_keywords_normalized(self, built):
        records, _ = built
        assert records[0]["dates"] == [{"date": "2026-03-12", "dateType": "Created"}]
        assert records[0]["relatedIdentifiers"][0]["relatedIdentifier"] == "10.1234/example.5678"
        subjects = [s["subject"] for s in records[0]["subjects"]]
        assert "Co3O4" in subjects and "PX-001" not in subjects  # a sample code is no keyword

    def test_without_writing_pass_text_comes_from_document(self, built):
        records, changes = built
        assert records[1]["titles"][0]["title"] == "NiO"
        assert "sample 2: title and abstract taken from the document text (no writing pass)" in changes
