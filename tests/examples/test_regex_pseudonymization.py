import importlib.util
from pathlib import Path

import pytest

MODULE_PATH = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "TAB"
    / "cloud_edge_collaborative_inference_bench"
    / "test_algorithms"
    / "privacy_desensitization"
    / "regex_pseudonymization.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location("regex_pseudonymization_under_test", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def pseudonymizer():
    return _load_module().RegexPseudonymization()


@pytest.mark.parametrize(
    "text",
    [
        "the quick brown fox jumps over the lazy dog",
        "please review the attached document before the meeting",
        "the results were inconclusive and need another run",
    ],
)
def test_ordinary_prose_is_left_untouched(pseudonymizer, text):
    """Case-sensitive patterns must not mask lower-case prose (issue #833)."""
    anonymized, _ = pseudonymizer.anonymize(text)
    assert anonymized == text


def test_capitalised_names_are_still_masked(pseudonymizer):
    anonymized, _ = pseudonymizer.anonymize("Please forward this to John Smith today")
    assert "[PERSON]" in anonymized
    assert "John Smith" not in anonymized


def test_upper_case_codes_are_still_masked(pseudonymizer):
    anonymized, _ = pseudonymizer.anonymize("Order AB12345 is on hold")
    assert "[CODE]" in anonymized
    assert "AB12345" not in anonymized


def test_lower_case_identifiers_are_not_masked_as_codes(pseudonymizer):
    anonymized, _ = pseudonymizer.anonymize("Order ab12345 is on hold")
    assert "ab12345" in anonymized


def test_email_is_still_masked(pseudonymizer):
    anonymized, _ = pseudonymizer.anonymize("contact john.doe@example.com for details")
    assert "[CODE]" in anonymized
    assert "john.doe@example.com" not in anonymized
