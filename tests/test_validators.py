from conftest import EXAMPLE_ORCID
from validators import date_forms, validate, check_samples


def record(**fields):
    base = {
        "creators": [{"name": "Example, Jane", "familyName": "Example",
                      "nameIdentifiers": [{"nameIdentifier": f"https://orcid.org/{EXAMPLE_ORCID}"}]}],
        "titles": [{"title": "Cobalt oxide pellet"}],
        "descriptions": [{"description": "A pellet of 250 mg.", "descriptionType": "Abstract"}],
        "publisher": {"name": "Kiel University"},
        "schemaVersion": "http://datacite.org/schema/kernel-4",
        "dates": [{"date": "2026-03-12", "dateType": "Created"}],
        "relatedIdentifiers": [{"relatedIdentifier": "10.1234/example.5678"}],
    }
    return base | fields


def kinds(findings):
    return sorted(f.kind for f in findings)


def test_clean_record_has_no_findings(source_text):
    assert validate(record(), source_text) == []


def test_invented_identifiers_are_errors(source_text):
    findings = validate(record(relatedIdentifiers=[{"relatedIdentifier": "10.9999/invented"}]), source_text)
    assert findings[0].severity == "error" and findings[0].kind == "doi"
    # the real DOI is now missing from the record
    assert "missing-doi" in kinds(findings)


def test_unknown_person_is_an_error(source_text):
    findings = validate(record(creators=[{"name": "Nobody, N", "familyName": "Nobody"}]), source_text)
    assert "creator-name" in kinds(findings)


def test_data_curator_is_not_checked_against_document(source_text):
    curator = {"name": "Curator, Carla", "familyName": "Curator", "contributorType": "DataCurator",
               "nameIdentifiers": [{"nameIdentifier": "https://orcid.org/0000-0001-2345-6789"}]}
    assert validate(record(contributors=[curator]), source_text) == []


def test_invented_numbers_and_dates_are_warnings(source_text):
    findings = validate(record(
        descriptions=[{"description": "A pellet of 275 mg.", "descriptionType": "Abstract"}],
        dates=[{"date": "2026-04-01", "dateType": "Created"}, {"date": "2026-03-12", "dateType": "Created"}],
    ), source_text)
    assert kinds(findings) == ["date", "dates", "number"]
    assert all(f.severity == "warning" for f in findings)


def test_date_forms():
    forms = date_forms("2026-03-12")
    assert {"12.03.2026", "12.3.2026", "12 March 2026", "March 12, 2026"} <= set(forms)
    assert date_forms("2026-03") == ["2026-03"]


def test_duplicate_titles():
    findings = check_samples([record(), record()])
    assert kinds(findings) == ["duplicate-title"] and findings[0].path == "records[1].titles[0]"
