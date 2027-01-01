"""Exercise the eval's grading with scripted responses, without contacting a model."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent / "eval"))
import slm_tool_eval as evaluation


def test_repository_eval_contract():
    data = evaluation.dataset()
    cases = [case for case in data["cases"] if case["group"] == "repository"]
    assert len(cases) == 96
    assert len({c["id"] for c in data["cases"]}) == len(data["cases"])
    agent = data["agents"]["debug"]
    tools = {t["function"]["name"]: t["function"] for t in evaluation.tool_defs(agent["tools"])}
    assert set(tools["list_github_issues"]["parameters"]["required"]) == {"repo", "label"}
    for case in cases:
        expected = case["expect"]
        name = expected["tools"][0]
        assert name in tools
        args = {"repo": expected["repo"]}
        if name == "list_github_issues":
            args["label"] = "bug"
        else:
            args["query"] = "retries" if case["id"].endswith("-distractor") else case["q"]

        def grade(**extra):
            call = {"function": {"name": name, "arguments": json.dumps({**args, **extra})}}
            return evaluation.score(case, agent, {"tool_calls": [call]}, [], [])["pass"]

        assert grade()
        if case["id"].endswith("-distractor"):
            assert not grade(query=case["q"])
        assert not grade(repo="")
        assert not grade(unrecognized=True)
        assert not grade(repo="other/project")
        if name == "list_github_issues":
            assert not grade(label="wrong")
            assert not grade(page=2)
        else:
            assert not grade(query=42)


def test_index_regressions_check_rank_and_reject_wrong_repo():
    import index_retrieval
    import pytest

    data = evaluation.dataset()
    cases = [case for case in data["cases"] if case["group"] == "index_regression"]
    assert len(cases) == 6
    targets = {case["retrieval"]["query"]: case["retrieval"]["target"] for case in cases}

    def search(collection, query, k, fields, filter_expr):
        repo = json.loads(filter_expr.split(" == ")[1])
        assert k == 5
        assert collection == ("issues_rag_threads" if fields[0] == "issue_number" else "code_rag")
        return [
            {"entity": {fields[0]: targets[query], "repo_name": repo, "citation_url": f"https://github.com/{repo}/"}}
        ]

    assert index_retrieval.evaluate(search, cases)
    assert not index_retrieval.evaluate(lambda *a, **kw: [], cases)
    with pytest.raises(ValueError, match="Wrong repository"):
        index_retrieval.evaluate(lambda *a, **kw: [{"entity": {"repo_name": "wrong"}}], cases)
