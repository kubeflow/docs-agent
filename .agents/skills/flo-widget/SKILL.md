---
name: flo-widget
description: Change Flo's chat controls, A2A streaming or citations in frontend/. Use for widget behavior and browser checks.
---

# Work on the Flo widget

Read AGENTS.md and frontend/README.md. Run `python frontend/demo/mock_server.py` from the repo root. The demo exercises rendering with canned text. Use a private staging endpoint only for authorized live checks.

1. Open a fresh page with a stale Research preference. Expect Docs, Think off and no Web. Minimize and reopen an active turn without losing its context.
2. Compare the A2A path with Think off and on. Expect `kubeflow-docs-agent` and `kubeflow-docs-agent-think`. Send a marked thought part in a fixture. With Think off it must never reach the answer, history or a progress panel.
3. Change modes and check that neither Web nor Think carries over. Test Web with each client flag missing and with a string value. Only two boolean true values should expose it. Check server policy separately with the flo-research-gates skill.
4. Test a long title, a narrow viewport and a late citation update. Keep Sources closed initially, preserve manual expansion, and check Enter, Space, focus and link destinations. Treat model text, titles and URLs as untrusted.
5. Test Docs → Think → Docs, refresh, then reopen the same browser profile. Check for one transcript, agent-specific context IDs and correctly attributed feedback. Verify deleted chats stay deleted and previous messages never enter a Web handoff.
6. Check the sidebar at desktop width and the History shortcut at phone width. Toggle the host page’s `data-theme` attribute while Flo is open. Keep the overflow menu limited to New Chat, Save Transcript and Clear Chat.
7. Run `node --check frontend/docs_scripts/chatbot.js` and `python -m pytest -q tests/test_widget_markdown.py tests/test_widget_flags.py`. Report the tested widget revision and distinguish live answers from fixtures.
