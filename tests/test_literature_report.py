from ril.literature import parse_works, themes
from ril.report import report
import pandas as pd


def test_metadata_preserves_missing_abstract_and_source():
    records = parse_works({"message": {"items": [{"DOI": "10.1234/test", "title": ["Plant growth"],
        "author": [{"given": "A", "family": "Smith"}], "published": {"date-parts": [[2022]]}}]}})
    assert records[0]["url"] == "https://doi.org/10.1234/test"
    assert records[0]["abstract"] == ""
    assert records[0]["year"] == 2022
    assert records[0]["retrieved_utc"]
    assert themes(records)


def test_report_has_hash_and_sections():
    text = report(b"x\n1", "one row", [("Summary", pd.DataFrame({"x": [1]}))])
    assert "Input SHA-256:" in text
    assert "## Summary" in text
    assert "\n" in text
