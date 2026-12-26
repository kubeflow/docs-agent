"""Run with pytest -m integration tests/test_widget_history.py and Playwright Chromium."""

import json
import os
from pathlib import Path

import pytest


@pytest.mark.integration
def test_think_handoff_and_local_history():
    playwright = pytest.importorskip("playwright.sync_api")
    frontend = Path(__file__).resolve().parents[1] / "frontend"
    requests = []

    def intercept(route):
        url = route.request.url
        if url == "https://flo.test/":
            route.fulfill(
                content_type="text/html",
                body="""<link rel="stylesheet" href="/chatbot.css">
                <script>window.FLO_UI={researchEnabled:true};window.KUBEFLOW_DOCS_AGENT_URL = location.origin + '/api/a2a/kubeflow-docs-agent';</script>
                <body><script src="/chatbot.js"></script></body>""",
            )
        elif url.endswith("/chatbot.js"):
            route.fulfill(path=frontend / "docs_scripts/chatbot.js", content_type="application/javascript")
        elif url.endswith("/chatbot.css"):
            route.fulfill(path=frontend / "docs_styles/chatbot.css", content_type="text/css")
        elif "/api/a2a/" in url:
            requests.append((url.split("/")[-1], route.request.post_data_json["params"]["message"]))
            parts = [
                {"kind": "text", "thought": True, "text": "Private fixture"},
                {"kind": "text", "text": f"Response {len(requests)}"},
            ]
            if url.endswith("flo-research"):
                for lane in ("docs", "code"):
                    name = f"flo_{lane}_worker"
                    source = {
                        "url": f"https://www.kubeflow.org/{lane}/",
                        "corpus": lane,
                        "source": "official",
                        "publisher": "untrusted-publisher",
                    }
                    packet = {"corpus": lane, "citations": [source], "query_used": "private-query"}
                    parts.insert(0, {"kind": "data", "data": {"name": name, "id": lane, "structuredContent": packet}})
                    parts.insert(
                        0, {"kind": "data", "data": {"name": name, "id": lane, "args": {"request": "private-query"}}}
                    )
            events = [{"message": {"kind": "message", "role": "assistant", "parts": parts}}, {"final": True}]
            if url.endswith("flo-research"):
                events[0]["metadata"] = {
                    "kagent_usage_metadata": {"thoughtsTokenCount": 17, "totalTokenCount": 50},
                    "flo_decision": {
                        "status": "routed",
                        "model": "flo-decision",
                        "latency_ms": 12,
                        "sources": ["docs", "code"],
                        "private": "private-query",
                    },
                }
            stream = "".join("data: " + json.dumps({"result": event}) + "\n\n" for event in events)
            route.fulfill(content_type="text/event-stream", body=stream)
        else:
            route.fulfill(status=404, body="")

    with playwright.sync_playwright() as pw:
        browser = pw.chromium.launch(channel=os.getenv("FLO_TEST_BROWSER_CHANNEL"))
        page = browser.new_page()
        page.set_default_timeout(5000)
        page.route("**/*", intercept)
        page.goto("https://flo.test/")
        page.locator("#chatbot-toggle").click()
        for i, question in enumerate(["Explain Katib", "What are its CRDs?", "How do I create one?"], 1):
            if i > 1:
                page.locator("#think-toggle").click()
            page.locator("#user-input").fill(question)
            page.locator("#user-input").press("Enter")
            page.get_by_text(f"Response {i}", exact=True).wait_for()
            page.locator("#send-message.stop-mode").wait_for(state="hidden")
            assert page.locator(".user-message").count() == i

        assert [agent for agent, _ in requests] == [
            "kubeflow-docs-agent",
            "kubeflow-docs-agent-think",
            "kubeflow-docs-agent",
        ]
        assert len({msg["contextId"] for _, msg in requests}) == 3
        assert "Explain Katib" in requests[1][1]["parts"][0]["text"]
        assert "Response 2" in requests[2][1]["parts"][0]["text"]
        assert "Private fixture" not in json.dumps(requests)
        saved = page.evaluate("localStorage.getItem('chatbot_chats_stack')")
        assert len(json.loads(saved)) == 1
        assert "Private fixture" not in saved

        page.evaluate("""() => {
            const chats = JSON.parse(localStorage.chatbot_chats_stack);
            const msg = chats[0].messages.at(-1);
            msg.researchSteps = {version: 1, steps: [
                {tool: 'flo_docs_worker', status: 'done', durationMs: 1420, packet: {query_used: 'private-tool-data'}},
                {tool: 'flo_code_worker', status: 'done'}, null, {tool: 'unknown'}
            ]};
            msg.citations = [{url: 'https://www.kubeflow.org/docs/'}, {url: 'javascript:alert(1)'}];
            localStorage.chatbot_chats_stack = JSON.stringify(chats);
        }""")
        for _ in range(2):
            page.reload()
            page.locator("#chatbot-toggle").click()
            assert page.locator(".flo-research-step").count() == 2
            assert "1.4s" in page.locator(".flo-research-step").first.text_content()
            assert page.locator('.citations-container a[href="https://www.kubeflow.org/docs/"]').count() == 1
            assert "private-tool-data" not in page.evaluate("localStorage.chatbot_chats_stack")
        page.reload()
        page.locator("#chatbot-toggle").click()
        assert page.locator(".user-message").count() == 3
        assert page.locator("#flo-history-button").is_visible()
        page.locator("#flo-history-button").click()
        assert page.locator("#chat-list").get_by_text("Explain Katib").is_visible()
        page.keyboard.press("Escape")
        page.locator("#header-expand-btn").click()
        assert page.locator(".flo-recent").get_by_text("Explain Katib").is_visible()
        assert not page.locator("#flo-history-button").is_visible()
        for theme in ("dark", "light"):
            page.evaluate("theme => document.documentElement.dataset.theme = theme", theme)
            scheme = page.locator("#chatbot-container").evaluate("e => getComputedStyle(e).colorScheme")
            assert (scheme == "dark") == (theme == "dark")
        page.once("dialog", lambda dialog: dialog.accept())
        page.locator("#header-options-btn").click()
        assert page.locator("#options-dropdown button").all_inner_texts() == [
            "New Chat",
            "Save Transcript",
            "Clear Chat",
        ]
        page.locator("#opt-clear-thread").click()
        page.reload()
        page.locator("#chatbot-toggle").click()
        assert page.locator(".user-message").count() == 0
        page.locator("#persona-research").dispatch_event("click")
        page.locator("#think-toggle").click()
        page.locator("#user-input").fill("Compare sources")
        page.locator("#user-input").press("Enter")
        page.get_by_text("Response 4", exact=True).wait_for()
        page.locator("#send-message.stop-mode").wait_for(state="hidden")
        assert requests[-1][0] == "flo-research"
        saved = page.evaluate("localStorage.chatbot_chats_stack")
        assert "17 thinking tokens" in page.locator(".flo-thinking-body").text_content()
        assert "flo-decision" in page.locator(".flo-thinking-body").text_content()
        assert "Private fixture" not in saved
        assert "private-query" not in saved
        assert "untrusted-publisher" not in saved
        assert page.locator(".citations-container .citation-prov--unverified").count() == 2
        page.reload()
        page.locator("#chatbot-toggle").click()
        assert page.locator(".flo-research-step").count() == 2
        assert page.locator(".citations-container a").count() == 2
        assert page.locator(".citations-container .citation-prov--unverified").count() == 2
        assert "17 thinking tokens" in page.locator(".flo-thinking-body").text_content()
        assert "flo-decision" in page.locator(".flo-thinking-body").text_content()
        page.evaluate("""() => {
            const chats = JSON.parse(localStorage.chatbot_chats_stack);
            for (const chat of chats) chat.savedAt = Date.now() - 31 * 86400000;
            localStorage.chatbot_chats_stack = JSON.stringify(chats);
        }""")
        page.reload()
        page.locator("#chatbot-toggle").click()
        assert page.evaluate("JSON.parse(localStorage.chatbot_chats_stack)") == []
        assert page.evaluate("localStorage.getItem('flo_active_chat')") is None
        browser.close()


@pytest.mark.integration
@pytest.mark.parametrize("touch", [False, True])
def test_persona_tools(touch):
    playwright = pytest.importorskip("playwright.sync_api")
    frontend = Path(__file__).resolve().parents[1] / "frontend"
    requests = []

    def intercept(route):
        url = route.request.url
        if url == "https://flo.test/":
            route.fulfill(
                content_type="text/html",
                body="""<link rel="stylesheet" href="/chatbot.css">
                <script>window.FLO_UI={researchEnabled:true};window.KUBEFLOW_DOCS_AGENT_URL=location.origin+'/a2a/docs-agent/kubeflow-docs-agent';</script>
                <body><script src="/chatbot.js"></script></body>""",
            )
        elif url.endswith("/chatbot.js"):
            route.fulfill(path=frontend / "docs_scripts/chatbot.js", content_type="application/javascript")
        elif url.endswith("/chatbot.css"):
            route.fulfill(path=frontend / "docs_styles/chatbot.css", content_type="text/css")
        elif url.endswith("/api/session"):
            route.fulfill(json={"access_token": "fixture", "expires_in": 300})
        elif url.endswith("/.well-known/agent-card.json"):
            assert route.request.headers.get("authorization") == "Bearer fixture"
            requests.append(url.split("/")[-3])
            if requests[-1] == "flo-research":
                route.fulfill(json={"skills": [{"name": "Compare releases", "tags": ["tool"]}]})
            else:
                route.fulfill(status=503)
        else:
            route.abort()

    with playwright.sync_playwright() as pw:
        browser = pw.chromium.launch(channel=os.getenv("FLO_TEST_BROWSER_CHANNEL") or None)
        page = browser.new_page(has_touch=touch, viewport={"width": 390 if touch else 1200, "height": 820})
        page.set_default_timeout(5000)
        page.route("**/*", intercept)
        page.goto("https://flo.test/")
        page.locator("#chatbot-toggle").click()
        tab = page.locator(".flo-tab").nth(2)
        tip = page.locator("#flo-mode-tools")
        if touch:
            tab.locator(".flo-tool-info").tap()
        else:
            tab.hover()
        tip.get_by_text("Compare releases").wait_for()
        assert "web" not in tip.inner_text().lower()
        assert page.locator(".flo-tab").first.get_attribute("aria-pressed") == "true"
        rect = tip.bounding_box()
        assert rect["x"] >= 0 and rect["x"] + rect["width"] <= page.viewport_size["width"]
        page.keyboard.press("Escape")
        assert not tip.is_visible()
        if not touch:
            tab.focus()
            page.keyboard.press("Shift+Tab")
            tip.get_by_text("Tool list unavailable").wait_for()
            assert requests == ["flo-research", "kubeflow-debug-agent"]
        browser.close()
