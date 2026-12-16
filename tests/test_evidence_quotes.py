"""Offline checks for quotes supplied by the faithfulness judge."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from tests.eval.evidence_quotes import audit_claims, verify_quote

EVAL = Path(__file__).parent / "eval"


def test_exact_match_takes_precedence_across_chunks():
    assert verify_quote("Katib trials", ["Katib\ntrials", "Start Katib trials."]) == ("exact", 1)


def test_whitespace_is_the_only_normalization():
    chunks = ["Use\t @dsl.component\n\nfor Python."]
    assert verify_quote(" Use @dsl.component  for\u00a0Python. ", chunks) == ("normalized", 0)
    assert verify_quote("use @dsl.component", chunks) == ("not_found", None)
    assert verify_quote("Use @dslXcomponent", chunks) == ("not_found", None)


@pytest.mark.parametrize("quote", ["Use Katib", "Use\n\nKatib", "Use\tKatib"])
def test_cannot_join_separate_hits(quote):
    assert verify_quote(quote, ["Use", "Katib"]) == ("not_found", None)


@pytest.mark.parametrize(
    ("quote", "chunk"),
    [
        ("SDK v2.1", "SDK v2.10"),
        ("SDK v2.1", "SDK\tv2.1.0"),
        ("v2.1", "v2.1-rc.1"),
        ("2.1", "2.1-rc.1"),
        ("2.1.0", "2.1.0-2"),
        ("2025", "2025-03-26"),
        ("2025-03-26", "2025-03-260"),
        ("5", "5ms-10ms"),
        ("10", "5ms-10ms"),
        ("5ms", "-5ms"),
        ("1e", "1e-3"),
        ("1.10", "v11.10"),
        ("10 trials", "110 trials"),
        ("default 3", "default 30"),
        ("２", "２１"),
        ("5", "0.5"),
        ("5", "-5"),
        ("5", "Set temperature to .5."),
        ("5", "Set temperature to -.5."),
        (".5", "-.5"),
        (".5", "+.5"),
        ("1", "1,024"),
        ("10", "10Gi"),
    ],
)
def test_partial_numbers_are_not_quotes(quote, chunk):
    assert verify_quote(quote, [chunk]) == ("not_found", None)


@pytest.mark.parametrize("number", ["5", ".5", "-.5", "+.5"])
def test_complete_numbers_match_before_sentence_punctuation(number):
    assert verify_quote(number, [f"Set temperature to {number}."]) == ("exact", 0)


@pytest.mark.parametrize("version", ["2.1+123", "2.1+build.123", "2.1-rc.1+123"])
def test_two_part_versions_keep_their_build_suffix(version):
    chunks = [f"Install SDK {version}."]
    assert verify_quote("SDK 2.1", chunks) == ("not_found", None)
    assert verify_quote("123", chunks) == ("not_found", None)
    assert verify_quote(f"SDK {version}", chunks) == ("exact", 0)
    assert verify_quote(f"SDK\t{version}", chunks) == ("normalized", 0)


@pytest.mark.parametrize("interval", ["5ms-10ms", "1.5-2.5ms"])
def test_complete_quantities_in_a_range(interval):
    for quote in [interval, *interval.split("-")]:
        assert verify_quote(quote, [f"The response time is {interval}."]) == ("exact", 0)


def test_later_occurrence_at_a_valid_boundary():
    assert verify_quote("SDK v2.1", ["SDK v2.10 replaces SDK v2.1."]) == ("exact", 0)
    assert verify_quote("v2.1", ["kfp-v2.1"]) == ("exact", 0)


@pytest.mark.parametrize("value", [42, False, [], {"text": "Katib"}])
def test_non_string_quotes_are_malformed(value):
    assert verify_quote(value, ["Katib", "42"]) == ("malformed", None)


def test_verdict_and_quote_are_independent():
    # The judge copied real text but overlooked the version mismatch.
    claims = [
        {"claim": "Install SDK v2.1", "supported": "yes", "evidence_quote": "Install SDK v2.10"},
        {"claim": "Use Katib", "supported": True, "evidence_quote": "Use Katib"},
        {"claim": "No SDK needed", "supported": False, "evidence_quote": "SDK v2.10"},
    ]
    results = audit_claims({"claims": claims}, ["Install SDK v2.10"])
    assert [(r["supported"], r["quote_status"]) for r in results] == [
        (True, "exact"),
        (True, "not_found"),
        (False, "exact"),
    ]


def test_quotes_are_required_only_for_supported_claims():
    claims = [
        {"claim": "A", "supported": "yes"},
        {"claim": "B", "supported": True, "evidence_quote": " \n "},
        {"claim": "C", "supported": "yes", "evidence_quote": None},
        {"claim": "D", "supported": "no"},
    ]
    assert [r["quote_status"] for r in audit_claims({"claims": claims}, [])] == [
        "missing",
        "missing",
        "missing",
        "not_required",
    ]
    assert audit_claims({"claims": []}, []) == []


@pytest.mark.parametrize(
    "reply", [{}, {"claims": {}}, {"claims": [None]}, {"claims": [{"claim": "A", "supported": 1}]}]
)
def test_malformed_reply_is_not_a_no_claim_answer(reply):
    with pytest.raises(ValueError):
        audit_claims(reply, [])


def test_cli_uses_only_the_supplied_hits_as_evidence(tmp_path):
    data = json.loads((EVAL / "flo_eval_dataset.json").read_text(encoding="utf-8"))
    hits = data["fixtures"]["kubeflow_releases"]["hits"]
    chunks = [hit["entity"]["content_text"] for hit in hits]
    case = tmp_path / "case.json"
    case.write_text(json.dumps({"q": "What changed?", "answer": "Invented feature", "chunks": chunks}))
    cmd = [sys.executable, "-I", "-S", str(EVAL / "evidence_quotes.py"), str(case)]
    prompt = subprocess.check_output([*cmd, "--prompt"], text=True)
    assert "evidence_quote" in prompt and json.dumps(chunks, ensure_ascii=False) in prompt

    reply = {
        "chunks": ["Invented feature"],
        "claims": [
            {"claim": "A", "supported": "yes", "evidence_quote": chunks[1]},
            {"claim": "B", "supported": "yes", "evidence_quote": "Invented feature"},
        ],
    }
    results = json.loads(subprocess.check_output(cmd, text=True, input=json.dumps(reply)))
    assert [(r["quote_status"], r["chunk_index"]) for r in results] == [("exact", 1), ("not_found", None)]


def test_cli_rejects_flattened_context(tmp_path):
    case = tmp_path / "case.json"
    case.write_text(json.dumps({"chunks": "Use\n\nKatib"}))
    cmd = [sys.executable, "-I", "-S", str(EVAL / "evidence_quotes.py"), str(case)]
    result = subprocess.run(cmd, input='{"claims":[]}', text=True, capture_output=True)
    assert result.returncode == 2
    assert "array of strings" in result.stderr
