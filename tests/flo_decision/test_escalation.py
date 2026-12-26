import json

import flo_runtime_proxy as p
from flo_decision.source_filter import strip_sources

FN = {lane: f"docs_agent__NS__flo_{lane}_worker" for lane in ("docs", "issues", "code", "web")}


def _turn(packets: dict[str, dict]) -> list[dict]:
    msgs = [
        {"role": "user", "content": "How do I install Kubeflow with Helm?"},
        {
            "role": "assistant",
            "tool_calls": [
                {"id": f"c_{lane}", "type": "function", "function": {"name": FN[lane], "arguments": "{}"}}
                for lane in packets
            ],
        },
    ]
    for lane, pk in packets.items():
        msgs.append(
            {
                "role": "tool",
                "tool_call_id": f"c_{lane}",
                "content": json.dumps({"kagent_usage_metadata": {}, "result": json.dumps(pk)}),
            }
        )
    return msgs


WEAK = {"corpus": "docs", "findings": [], "confidence": "low"}
PARTIAL = {
    "corpus": "docs",
    "findings": ["K3s ships a Helm controller"],
    "confidence": "med",
    "gaps": ["no Helm install steps"],
}
STRONG = {"corpus": "code", "findings": ["storage: 5Gi"], "confidence": "high"}
M = {"required": ["docs", "code"], "optional": [], "source": "router"}


def test_find_packet_unwraps_kagent_result():
    assert p.lane_packets(_turn({"docs": WEAK}), 0) == {"docs": WEAK}


def test_escalates_when_every_local_lane_is_weak():
    assert p.should_escalate_web(
        _turn({"docs": WEAK, "code": dict(PARTIAL, corpus="code")}), 0, FN, ["docs", "code"], 1, M
    )


def test_no_escalation_when_any_lane_is_strong_or_web_already_ran():
    assert not p.should_escalate_web(_turn({"docs": WEAK, "code": STRONG}), 0, FN, ["docs", "code"], 1, M)
    assert not p.should_escalate_web(_turn({"docs": WEAK, "web": WEAK}), 0, FN, ["docs", "web"], 1, M)


def test_no_escalation_without_web_tool_or_rounds_left():
    msgs = _turn({"docs": WEAK})
    assert not p.should_escalate_web(msgs, 0, {k: v for k, v in FN.items() if k != "web"}, ["docs"], 1, M)
    assert not p.should_escalate_web(msgs, 0, FN, ["docs"], p.MAX_ACT_ROUNDS, M)


def test_meta_words_are_neutralized():
    out = strip_sources("The packets do not provide a Helm command.\nThe scouts found no issue.\n")
    assert "packet" not in out.lower() and "scout" not in out.lower()
    assert "do not provide a Helm command" in out
