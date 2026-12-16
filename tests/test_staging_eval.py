"""Deterministic tests for the end-to-end eval's report-only metrics (no network, no judge)."""

import json
import sys
from pathlib import Path

import pytest

EVAL_DIR = Path(__file__).parent / "eval"
sys.path.insert(0, str(EVAL_DIR))

import staging_eval as se  # noqa: E402

DOCS = "https://www.kubeflow.org/docs/"


@pytest.fixture(autouse=True)
def faithfulness_on(monkeypatch):
    """Test the enabled path even when the run inherits FAITHFULNESS=0; the off test sets it."""
    monkeypatch.setattr(se, "FAITHFULNESS", True)


def docs_response(*urls, text="### Result 1 [c1]\n\nsome text"):
    """A function_response data part as kagent sends it: the MCP CallToolResult, camelCase keys."""
    return {
        "id": "call-1",
        "name": "search_kubeflow_docs",
        "response": {
            "content": [{"type": "text", "text": text}],
            "structuredContent": {
                "citations": [{"id": f"c{i}", "url": u, "score": 0.5} for i, u in enumerate(urls, 1)],
                "retrieval": {"retrieval_mode": "hybrid"},
            },
            "isError": False,
        },
    }


def case(expect=None, q="How do I compile a KFP pipeline?"):
    expect = {"type": "call", "tools": ["search_kubeflow_docs"], **(expect or {})}
    return {"id": "c", "agent": "docs", "group": "g", "q": q, "expect": expect}


def out(sources=(), answer="An answer.", context="Retrieved text."):
    calls = [{"name": "search_kubeflow_docs", "args": {"query": "compile pipeline"}}]
    return {"sources": list(sources), "answer": answer, "context": context, "calls": calls, "error": None}


# ----- Citation URLs ---------------------------------------------------------------------


def test_citation_urls_read_the_mcp_result_kagent_passes_through():
    data = docs_response(DOCS + "a", DOCS + "b", DOCS + "a")
    assert se.citation_urls(data) == [DOCS + "a", DOCS + "b", DOCS + "a"]


def test_citation_urls_accept_the_shapes_the_widget_reads():
    encoded = {"response": {"result": json.dumps({"citations": [{"url": DOCS + "x"}]})}}
    assert se.citation_urls(encoded) == [DOCS + "x"]
    in_text = {"response": {"content": [{"type": "text", "text": json.dumps({"citations": [DOCS + "y"]})}]}}
    assert se.citation_urls(in_text) == [DOCS + "y"]
    assert se.citation_urls({"structured_content": {"citations": [{"url": DOCS + "z"}]}}) == [DOCS + "z"]


def test_citation_urls_skip_non_http_links_and_plain_text():
    data = {"citations": [{"url": "javascript:alert(1)"}, {"url": ""}, {"id": "c3"}, {"url": " " + DOCS + "ok "}]}
    assert se.citation_urls(data) == [DOCS + "ok"]
    assert se.citation_urls(docs_response()) == []
    assert se.citation_urls({"response": {"content": [{"type": "text", "text": "No results found."}]}}) == []
    assert se.citation_urls(None) == [] and se.citation_urls("not json") == []


def test_ask_keeps_citation_urls_of_every_tool_call_in_order(monkeypatch):
    def a2a_reply(*_args, **_kwargs):
        part = lambda kind, data: {"kind": "data", "data": data, "metadata": {"kagent_type": kind}}  # noqa: E731
        return {
            "result": {
                "status": {"state": "completed"},
                "history": [
                    {"role": "user", "parts": [{"kind": "text", "text": "q"}]},
                    {"role": "agent", "parts": [part("function_call", {"name": "search_kubeflow_docs", "args": {}})]},
                    {"role": "agent", "parts": [part("function_response", docs_response(DOCS + "a", DOCS + "b"))]},
                    {"role": "agent", "parts": [part("function_response", docs_response(DOCS + "c", text="more"))]},
                ],
                "artifacts": [{"parts": [{"kind": "text", "text": "The answer."}]}],
            }
        }

    monkeypatch.setattr(se, "http", a2a_reply)
    result = se.ask(case(), "ctx")
    assert result["sources"] == [DOCS + "a", DOCS + "b", DOCS + "c"]
    assert result["context"] == "### Result 1 [c1]\n\nsome text\n\nmore"
    assert result["answer"] == "The answer."


def test_ask_failure_has_no_sources(monkeypatch):
    def down(*_args, **_kwargs):
        raise se.urllib.error.URLError("connection refused")

    monkeypatch.setattr(se, "http", down)
    assert se.ask(case(), "ctx")["sources"] == []


# ----- Retrieval metrics -------------------------------------------------------------------


@pytest.mark.parametrize(
    "spelling",
    [
        "https://www.kubeflow.org/docs/components/katib/",
        "http://kubeflow.org/docs/components/katib",
        "https://www.kubeflow.org/docs/components/katib#install",
        "https://www.kubeflow.org/docs/components/katib/?ref=x",
        "https://www.kubeflow.org/docs/components/katib/_index",
        "www.kubeflow.org/docs/components/Katib",
    ],
)
def test_one_page_has_one_normalized_url(spelling):
    assert se.normalize_url(spelling) == "kubeflow.org/docs/components/katib"


def test_github_file_links_match_across_branches_but_not_files():
    blob = se.normalize_url("https://github.com/kubeflow/community-distribution/blob/master/README.md")
    assert blob == se.normalize_url("https://github.com/kubeflow/community-distribution/blob/main/README.md")
    assert blob != se.normalize_url("https://github.com/kubeflow/community-distribution/blob/master/OWNERS")
    assert (
        se.normalize_url(DOCS + "started/installing-kubeflow/index") == "kubeflow.org/docs/started/installing-kubeflow"
    )


def test_retrieval_scores_count_distinct_pages_in_rank_order():
    c = case({"source_urls": [DOCS + "a", DOCS + "b"]})
    retrieved = [DOCS + "a", DOCS + "a/", DOCS + "x", DOCS + "y", DOCS + "z", DOCS + "w"]
    scores = se.retrieval_scores(c, out(retrieved))
    assert scores == {"recall": 0.5, "precision": 0.2, "mrr": 1.0, "hit": True, "found": 1, "gold": 2, "pages": 5}
    third = se.retrieval_scores(c, out([DOCS + "x", DOCS + "y", DOCS + "b"]))
    assert third["mrr"] == pytest.approx(1 / 3) and third["recall"] == 0.5


def test_retrieval_scores_when_nothing_retrieved_no_gold_or_the_request_failed():
    c = case({"source_urls": [DOCS + "a"]})
    nothing = se.retrieval_scores(c, out([]))
    assert nothing == {"recall": 0.0, "precision": 0.0, "mrr": 0.0, "hit": False, "found": 0, "gold": 1, "pages": 0}
    assert se.retrieval_scores(case(), out([DOCS + "a"])) is None
    # A failed request is not a retrieval miss: the errors gate reports it.
    assert se.retrieval_scores(c, dict(out([]), error="connection refused")) is None


# ----- Reference metrics -------------------------------------------------------------------


def test_tokens_split_like_rouge_score_and_drop_urls():
    assert se.tokens("Use dsl.ParallelFor (see https://x.org/a?b=1), OK?") == ["use", "dsl", "parallelfor", "see", "ok"]


@pytest.mark.parametrize(
    "answer, reference, rouge, bleu",
    [
        # Values from rouge-score 0.1.2 (rougeL, no stemmer) and NLTK 3.9.1 sentence_bleu with
        # SmoothingFunction().method2 on the same tokens.
        ("the cat sat on the mat", "the cat is on the mat", 0.8333333333333334, 0.48549177170732344),
        (
            "Pass parallelism= to ParallelFor to cap how many run at once.",
            "Use the parallelism argument of dsl.ParallelFor to limit concurrent tasks.",
            0.2727272727272727,
            0.15320778812009203,
        ),
        ("Caching is on by default.", "Caching is on by default.", 1.0, 1.0),
        ("Katib is deprecated.", "Use the KFP SDK compiler.", 0.0, 0.0),
    ],
)
def test_rouge_l_and_bleu_match_the_reference_implementations(answer, reference, rouge, bleu):
    assert se.rouge_l(answer, reference) == pytest.approx(rouge, abs=1e-12)
    assert se.bleu(answer, reference) == pytest.approx(bleu, abs=1e-12)


def test_reference_scores_need_a_reference_and_an_answer():
    c = case({"reference": "Use the KFP SDK compiler."})
    assert se.reference_scores(c, out(answer="Use the KFP SDK compiler.")) == {"rouge_l": 1.0, "bleu": 1.0}
    assert se.reference_scores(c, out(answer="")) is None
    assert se.reference_scores(case(), out()) is None
    assert se.rouge_l("", "x") == 0.0 and se.bleu("x", "") == 0.0


# ----- Faithfulness --------------------------------------------------------------------------


def test_parse_claims_reads_fenced_json_and_ignores_trailing_text():
    reply = (
        "```json\n"
        '{"claims": [{"claim": "Caching is on by default.", "supported": "yes"},'
        ' {"claim": "It needs Redis.", "supported": "No"}, {"claim": "x", "supported": true}]}\n'
        "```\nThat is all {not json}."
    )
    assert se.parse_claims(reply) == [
        {"claim": "Caching is on by default.", "supported": True},
        {"claim": "It needs Redis.", "supported": False},
        {"claim": "x", "supported": True},
    ]


def test_parse_claims_rejects_replies_that_are_not_a_claim_list():
    for reply in ("I cannot do that.", '{"grounded": "yes"}', '{"claims": ["a", "b"]}', '{"claims": "none"}'):
        with pytest.raises(ValueError):
            se.parse_claims(reply)
    assert se.parse_claims('{"claims": []}') == []


def test_parse_claims_rejects_unreadable_entries_instead_of_dropping_them():
    for claims in (
        [{"claim": "A", "supported": "yes"}, "B"],
        [{"claim": "A", "supported": "yes"}, {"claim": " ", "supported": "yes"}],
        [{"claim": "A", "supported": "partly"}],
        [{"claim": "A"}],
    ):
        with pytest.raises(ValueError):
            se.parse_claims(json.dumps({"claims": claims}))
    assert se.parse_claims('{"claims": [{"claim": "A", "supported": " Yes."}]}') == [{"claim": "A", "supported": True}]


def test_parse_claims_keeps_at_most_max_claims():
    many = {"claims": [{"claim": f"c{i}", "supported": "yes"} for i in range(se.MAX_CLAIMS + 5)]}
    assert len(se.parse_claims(json.dumps(many))) == se.MAX_CLAIMS


def judge_reply(content):
    return lambda *_args, **_kwargs: {"choices": [{"message": {"content": content}}]}


def test_faithfulness_is_the_share_of_supported_claims(monkeypatch):
    claims = [{"claim": "a", "supported": "yes"}, {"claim": "b", "supported": "yes"}, {"claim": "c", "supported": "no"}]
    monkeypatch.setattr(se, "http", judge_reply(json.dumps({"claims": claims})))
    result = se.faithfulness(case(), out())
    assert result == {"score": pytest.approx(2 / 3), "claims": 3, "unsupported": ["c"]}


def test_faithfulness_has_no_score_without_claims_and_survives_judge_errors(monkeypatch):
    monkeypatch.setattr(se, "http", judge_reply('{"claims": []}'))
    assert se.faithfulness(case(), out(answer="I could not find that."))["score"] is None
    monkeypatch.setattr(se, "http", judge_reply("no idea"))
    assert "error" in se.faithfulness(case(), out())


def test_faithfulness_gives_no_score_when_the_judge_would_see_cut_text(monkeypatch):
    def no_judge(*_args, **_kwargs):
        raise AssertionError("the judge should not be called")

    monkeypatch.setattr(se, "http", no_judge)
    monkeypatch.setattr(se, "JUDGE_CONTEXT_CHARS", 20)
    monkeypatch.setattr(se, "JUDGE_ANSWER_CHARS", 10)
    assert se.faithfulness(case(), out(context="x" * 21)) == {"score": None, "truncated": True}
    assert se.faithfulness(case(), out(answer="y" * 11)) == {"score": None, "truncated": True}
    monkeypatch.setattr(se, "http", judge_reply('{"claims": [{"claim": "a", "supported": "yes"}]}'))
    assert se.faithfulness(case(), out(context="x" * 20, answer="y" * 10))["score"] == 1.0


def test_faithfulness_skips_no_call_cases_empty_answers_and_when_off(monkeypatch):
    monkeypatch.setattr(se, "http", judge_reply('{"claims": []}'))
    no_call = {"id": "hi", "agent": "docs", "q": "hi", "expect": {"type": "no_call"}}
    assert se.faithfulness(no_call, out()) is None
    assert se.faithfulness(case(), out(answer="")) is None
    monkeypatch.setattr(se, "FAITHFULNESS", False)
    assert se.faithfulness(case(), out()) is None


# ----- Summary and Langfuse scores -----------------------------------------------------------


def test_quality_summary_averages_each_metric_over_its_own_cases():
    rows = [
        {
            "retrieval": {"recall": 1.0, "precision": 0.5, "mrr": 1.0, "hit": True, "pages": 2},
            "reference": {"rouge_l": 0.4, "bleu": 0.2},
            "faithfulness": {"score": 1.0, "claims": 2, "unsupported": []},
        },
        {
            "retrieval": {"recall": 0.0, "precision": 0.0, "mrr": 0.0, "hit": False, "pages": 0},
            "reference": None,
            "faithfulness": {"score": None, "claims": 0, "unsupported": []},
        },
        {"retrieval": None, "reference": None, "faithfulness": {"error": "timeout"}},
        {"retrieval": None, "reference": None, "faithfulness": {"score": None, "truncated": True}},
    ]
    assert se.quality_summary(rows) == {
        "retrieval_cases": 2,
        "retrieval_hit": 0.5,
        "retrieval_recall": 0.5,
        "retrieval_precision": 0.25,
        "retrieval_mrr": 0.5,
        "reference_cases": 1,
        "rouge_l": 0.4,
        "bleu": 0.2,
        "faithfulness": 1.0,
        "faithfulness_cases": 1,
        "no_claims": 1,
        "faithfulness_truncated": 1,
        "faithfulness_errors": 1,
    }
    empty = se.quality_summary([{"retrieval": None, "reference": None, "faithfulness": None}])
    assert empty["retrieval_recall"] is None and empty["faithfulness"] is None and empty["retrieval_cases"] == 0


def test_quality_scores_are_numeric_langfuse_scores_with_useful_comments():
    row = {
        "retrieval": {
            "recall": 0.5,
            "precision": 0.3333333,
            "mrr": 0.3333333,
            "hit": True,
            "found": 1,
            "gold": 2,
            "pages": 3,
        },
        "reference": {"rouge_l": 0.25, "bleu": 0.1},
        "faithfulness": {"score": 0.5, "claims": 2, "unsupported": ["It needs Redis."]},
    }
    scores = {name: (value, dtype, comment) for name, value, dtype, comment in se.quality_scores(row)}
    assert set(scores) == {
        "retrieval_recall",
        "retrieval_precision",
        "retrieval_mrr",
        "rouge_l",
        "bleu",
        "faithfulness",
    }
    assert all(dtype == "NUMERIC" and isinstance(value, float) for value, dtype, _ in scores.values())
    assert scores["retrieval_mrr"][0] == 0.333 and scores["retrieval_precision"][0] == 0.333
    assert scores["retrieval_recall"][2] == "1 of 2 gold pages among 3 pages retrieved"
    assert scores["faithfulness"][2] == "unsupported: It needs Redis."
    assert se.quality_scores({"retrieval": None, "reference": None, "faithfulness": None}) == []


def test_evaluate_reports_new_metrics_without_changing_the_gates(monkeypatch, capsys):
    gold = case({"source_urls": [DOCS + "a"], "reference": "Use the compiler."})
    gold["id"] = "gold"
    plain = case()
    plain["id"] = "plain"
    monkeypatch.setattr(se, "load_cases", lambda: [gold, plain])
    monkeypatch.setattr(se, "git_context", lambda rev: {"sha": "abc1234", "pr": None, "author": None, "url": None})
    monkeypatch.setattr(se, "LF_PK", "")
    monkeypatch.setattr(se, "ask", lambda c, *_: dict(out([DOCS + "x"]), latency=1.0, t_start=0.0, t_end=1.0))
    monkeypatch.setattr(se, "judge", lambda *_: {"grounded": "yes", "answers": "yes", "reason": ""})
    monkeypatch.setattr(se, "http", judge_reply('{"claims": [{"claim": "a", "supported": "no"}]}'))
    summary = se.evaluate("ns", "abc1234")["summary"]
    assert summary["passed"] is True  # routing, grounded and errors only
    assert summary["retrieval_cases"] == 1 and summary["retrieval_recall"] == 0.0
    assert summary["reference_cases"] == 1 and summary["faithfulness"] == 0.0
    assert set(summary["gates"]) == {"min_routing", "min_grounded", "routing", "grounded", "errors"}
    log = capsys.readouterr().out
    # The missed gold page is listed in the log even though every gate passed.
    assert "gold " in log and "gold=miss faithfulness=0.00" in log and "plain" not in log


# ----- Dataset ---------------------------------------------------------------------------------


def dataset_cases():
    return json.loads((EVAL_DIR / "flo_eval_dataset.json").read_text(encoding="utf-8"))["cases"]


def test_gold_pages_and_references_are_well_formed():
    cases = dataset_cases()
    assert len({c["id"] for c in cases}) == len(cases)
    with_gold = [c for c in cases if "source_urls" in c["expect"]]
    assert len(with_gold) >= 20
    for c in cases:
        exp = c["expect"]
        if "source_urls" in exp or "reference" in exp:
            # Only cases the end-to-end eval runs: single-turn tool calls.
            assert exp["type"] == "call" and "q" in c and "history" not in c, c["id"]
        urls = exp.get("source_urls", [])
        assert isinstance(urls, list) and all(isinstance(u, str) for u in urls), c["id"]
        assert len({se.normalize_url(u) for u in urls}) == len(urls), c["id"]
        for u in urls:
            assert u.startswith("https://") and "#" not in u and not u.endswith("/"), (c["id"], u)
            if "kubeflow.org" in u:
                # The form docs-agent-mcp/pipelines/utils/canonical_rag_ingest.build_citation_url writes.
                assert u.startswith(DOCS), (c["id"], u)
        if "reference" in exp:
            ref = exp["reference"]
            assert isinstance(ref, str) and 20 < len(ref) <= 600, c["id"]
            assert "http" not in ref, c["id"]
            assert urls, f"{c['id']}: a reference answer needs the gold page it comes from"
