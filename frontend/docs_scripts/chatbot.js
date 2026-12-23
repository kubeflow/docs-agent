// Flo UI flags (killer plan Task 1). Override before chatbot loads if needed.
if (typeof window !== "undefined") window.FLO_UI = Object.assign(
    {
        researchEnabled: false,
        webEnabled: false,
        researchTrail: true,
        researchTrailDefaultOpen: false,
        // Orch is selected via Research persona — not a global override.
        useOrchAgent: false,
        // Agent behind the Research persona / web chip (Research orchestrator).
        researchAgent: 'flo-research',
        // Fetch each scout's kagent sub-session for its real tool URLs / provenance / trace.
        // Base defaults to the A2A endpoint's origin + '/kagent/sessions/'; failures are silent.
        subSessions: false,
        subSessionBase: ''
    },
    window.FLO_UI || {}
);

// Orch Agent-as-tool names look like docs_agent__NS__flo_docs_worker (underscores).
function floScoutKind(toolName) {
    const n = String(toolName || '');
    if (n === 'search_kubeflow_docs' || /flo[_-]?docs[_-]?worker|docs[_-]?worker|docs[_.-]?scout/i.test(n)) {
        return 'docs';
    }
    if (n === 'search_github_issues' || /flo[_-]?issues[_-]?worker|issues[_-]?worker|issues[_.-]?scout/i.test(n)) {
        return 'issues';
    }
    if (n === 'search_kubeflow_code' || /flo[_-]?code[_-]?worker|code[_-]?worker|code[_.-]?scout/i.test(n)) {
        return 'code';
    }
    if (/web_search|web_fetch|flo[_-]?web|web[_-]?worker|web[_.-]?scout/i.test(n)) return 'web';
    if (/prioritiz/i.test(n)) return 'prioritizer';
    if (/docs[_-]?guard|guard.*docs/i.test(n)) return 'docs_guard';
    if (/web[_-]?guard|guard.*web/i.test(n)) return 'web_guard';
    return n ? 'other' : '';
}

function floScoutForTool(toolName) {
    const kind = floScoutKind(toolName);
    return ({
        docs: 'Docs',
        issues: 'Issues',
        code: 'Code',
        web: 'Web',
        prioritizer: 'Prioritizer',
        docs_guard: 'Docs guard',
        web_guard: 'Web guard',
        other: 'Flo'
    })[kind] || '';
}

function floStatusForTool(toolName) {
    const kind = floScoutKind(toolName);
    if (kind === 'issues') return 'Searched GitHub issues';
    if (kind === 'code') return 'Searched code & manifests';
    if (kind === 'docs') return 'Searched documentation';
    if (kind === 'web') return 'Checked the web';
    if (kind === 'prioritizer') return 'Planned which sources to use';
    if (kind === 'docs_guard') return 'Checked claims against indexed sources';
    if (kind === 'web_guard') return 'Checked web allowlist / scope';
    return 'Consulted Kubeflow resources';
}

function floCorpusForTool(toolName) {
    const kind = floScoutKind(toolName);
    if (kind === 'docs' || kind === 'issues' || kind === 'code' || kind === 'web') return kind;
    return 'other';
}

function floCorpusForUrl(url) {
    const u = String(url || '').toLowerCase();
    if (!u) return 'other';
    if (/github\.com\/[^/]+\/[^/]+\/(issues|pull)\//.test(u)) return 'issues';
    if (/raw\.githubusercontent\.com\//.test(u) || /github\.com\/[^/]+\/[^/]+\/(blob|tree)\//.test(u)) return 'code';
    return 'other';
}

function floCorpusLabel(corpus) {
    return ({ docs: 'Docs', issues: 'Issues', code: 'Code', web: 'Web', other: 'Source' })[corpus] || 'Source';
}

function floIsHttpUrl(url) {
    return typeof url === 'string' && /^https?:\/\//i.test(url.trim());
}

// Real pages only — search-engine SERPs echo the query and are not sources.
function floIsSourceUrl(url) {
    if (!floIsHttpUrl(url)) return false;
    try {
        const u = new URL(url.trim());
        const path = (u.pathname || '/').replace(/\/+$/, '') || '/';
        return !(path === '/search' && u.searchParams.has('q'));
    } catch (e) {
        return false;
    }
}

function floHost(url) {
    try { return new URL(url).hostname.replace(/^www\./, ''); } catch (e) { return ''; }
}

// Provenance comes from the scout packet's `source`; unknown values are shown as-is.
function floProvenanceLabel(source, publisher) {
    const s = String(source || '').trim().toLowerCase();
    if (!s) return '';
    const base = ({
        official: 'Official',
        incubator: 'Incubator',
        'third-party': 'Third-party',
        unverified: 'Unverified',
        indexed: 'Indexed'
    })[s] || String(source).trim();
    const pub = String(publisher || '').trim();
    return (s === 'third-party' || s === 'unverified') && pub ? `${base} · ${pub}` : base;
}

function floProvenanceKey(source) {
    return String(source || '').toLowerCase().replace(/[^a-z-]/g, '') || 'unknown';
}

function floClip(v, n) {
    const s = String(v == null ? '' : v).replace(/\s+/g, ' ').trim();
    return s.length > n ? s.slice(0, n - 1) + '…' : s;
}

// Web tool trace rounds → [{ query, engines, engines_hit, unresponsive, raw, kept, dropped: [[rule, n]] }].
function floNormalizeTrace(rawTrace) {
    const list = Array.isArray(rawTrace) ? rawTrace : (rawTrace && typeof rawTrace === 'object' ? [rawTrace] : []);
    const names = (v) => (Array.isArray(v) ? v : (v != null && v !== '' ? [v] : []))
        .map((x) => floClip(x, 60)).filter(Boolean).slice(0, 20);
    const count = (v) => (v != null && v !== '' && Number.isFinite(Number(v)) ? Number(v) : null);
    return list.slice(0, 6).filter((t) => t && typeof t === 'object').map((t) => ({
        query: floClip(t.query, 160),
        engines: names(t.engines),
        engines_hit: names(t.engines_hit),
        unresponsive: names(t.unresponsive),
        raw: count(t.raw),
        kept: count(t.kept),
        dropped: (t.dropped && typeof t.dropped === 'object' && !Array.isArray(t.dropped))
            ? Object.keys(t.dropped).slice(0, 20).map((k) => [floClip(k, 60), floClip(t.dropped[k], 20)])
            : []
    }));
}

function floParseJsonish(v) {
    if (v && typeof v === 'object') return v;
    if (typeof v !== 'string') return null;
    const t = v.trim();
    if (t[0] !== '{' && t[0] !== '[') return null;
    try { return JSON.parse(t); } catch (e) { return null; }
}

// Tool calls/results from a scout's own kagent sub-session (GET <base><session id>).
// Indexed tools return structuredContent.citations; web tools return JSON text with results/trace.
// → { tools: [{ name, query }], rows: [{ url, title, source, publisher }], trace: [...] } or null.
function floParseSubSession(json) {
    const wrappers = json && json.data && Array.isArray(json.data.events) ? json.data.events : [];
    const ordered = wrappers.map((ev, i) => ({ ev: ev, i: i }))
        .sort((a, b) => {
            const ta = String((a.ev && a.ev.created_at) || '');
            const tb = String((b.ev && b.ev.created_at) || '');
            if (ta && tb && ta !== tb) return ta < tb ? -1 : 1;
            return b.i - a.i;
        })
        .map((x) => floParseJsonish(x.ev && x.ev.data))
        .filter(Boolean);
    const calls = {};
    const responses = [];
    ordered.forEach((e) => {
        const parts = (e.content && Array.isArray(e.content.parts)) ? e.content.parts : [];
        parts.forEach((p) => {
            if (!p || typeof p !== 'object') return;
            const fc = p.function_call || p.functionCall;
            const fr = p.function_response || p.functionResponse;
            if (fc && fc.name) calls[fc.id || fc.name] = fc;
            if (fr && fr.name) responses.push(fr);
        });
    });
    if (!responses.length) return null;

    const tools = [];
    const rows = [];
    const trace = [];
    const addRow = (r, fallbackSource) => {
        if (!r || typeof r !== 'object' || !floIsSourceUrl(r.url)) return;
        const url = r.url.trim();
        if (rows.some((x) => x.url === url)) return;
        rows.push({
            url: url,
            title: floClip(r.title || r.section || r.file_path || '', 160),
            source: floClip(r.source || fallbackSource || '', 40),
            publisher: floClip(r.publisher || '', 80)
        });
    };
    responses.forEach((fr) => {
        const resp = floParseJsonish(fr.response) || {};
        if (resp.isError === true) return;
        const call = calls[fr.id || fr.name] || calls[fr.name] || {};
        const args = floParseJsonish(call.args) || {};
        const firstString = Object.keys(args).map((k) => args[k]).find((v) => typeof v === 'string' && v.trim());
        tools.push({ name: floClip(fr.name, 80), query: floClip(args.query || args.url || firstString || '', 200) });

        const sc = floParseJsonish(resp.structuredContent || resp.structured_content);
        if (sc && Array.isArray(sc.citations)) {
            sc.citations.forEach((c) => addRow(c, 'indexed'));
            return;
        }
        let body = null;
        (Array.isArray(resp.content) ? resp.content : []).some((c) => {
            body = floParseJsonish(c && c.text);
            return !!body;
        });
        if (!body && sc) body = floParseJsonish(sc.result) || sc;
        if (!body || typeof body !== 'object') return;
        if (Array.isArray(body.results)) body.results.forEach((r) => addRow(r));
        else if (body.url) addRow(body);
        floNormalizeTrace(body.trace).forEach((t) => trace.push(t));
    });
    return { tools: tools.slice(0, 12), rows: rows.slice(0, 40), trace: trace.slice(0, 8) };
}

// Sites for a finished step: sub-session tool URLs (authoritative) ∪ packet searched ∪ packet citations,
// grouped by host in that order. Each URL keeps the provenance the data gave it.
function floSearchedHosts(step) {
    if (!step) return [];
    const p = step.packet || {};
    const entries = [];
    const add = (url, source, publisher) => {
        if (!floIsSourceUrl(url)) return;
        const u = url.trim();
        const found = entries.find((e) => e.url === u);
        if (found) {
            if (!found.source && source) { found.source = source; found.publisher = publisher || ''; }
            return;
        }
        entries.push({ url: u, source: source || '', publisher: publisher || '' });
    };
    ((step.sub && step.sub.rows) || []).forEach((r) => add(r.url, r.source, r.publisher));
    (p.searched || []).forEach((u) => add(u));
    (p.citations || []).forEach((c) => c && add(c.url, c.source, c.publisher));
    const byHost = [];
    entries.forEach((e) => {
        const host = floHost(e.url);
        if (!host) return;
        let h = byHost.find((x) => x.host === host);
        if (!h) { h = { host: host, urls: [] }; byHost.push(h); }
        h.urls.push(e);
    });
    return byHost;
}

// kagent_usage_metadata → { prompt, completion, total } (null when absent/empty).
function floUsageFrom(u) {
    if (!u || typeof u !== 'object') return null;
    const num = (v) => (Number.isFinite(Number(v)) ? Number(v) : 0);
    const prompt = num(u.promptTokenCount != null ? u.promptTokenCount : u.prompt_token_count);
    const completion = num(u.candidatesTokenCount != null ? u.candidatesTokenCount : u.candidates_token_count);
    let total = num(u.totalTokenCount != null ? u.totalTokenCount : u.total_token_count);
    if (!total) total = prompt + completion;
    if (!prompt && !completion && !total) return null;
    return { prompt: prompt, completion: completion, total: total };
}

function floFormatCount(n) {
    return Number(n || 0).toLocaleString('en-US');
}

function floDebugEnabled() {
    return !!(window.FLO_UI && window.FLO_UI.debug) || /[?&]flo_debug=1(&|$)/.test(location.search);
}

function floIsThoughtPart(part, message) {
    const thought = (v) => v === true || v === 'true' || v === 1;
    if (!part) return false;
    if (thought(part.thought)) return true;
    return thought(part.metadata && part.metadata.kagent_thought) ||
        thought(message && message.metadata && message.metadata.kagent_thought);
}

function floRunningStatusForTool(toolName) {
    const kind = floScoutKind(toolName);
    if (kind === 'issues') return 'Searching GitHub issues…';
    if (kind === 'code') return 'Searching code & manifests…';
    if (kind === 'docs') return 'Searching documentation…';
    if (kind === 'web') return 'Checking the web…';
    if (kind === 'prioritizer') return 'Planning research…';
    if (kind === 'docs_guard') return 'Grounding answer in docs…';
    if (kind === 'web_guard') return 'Checking web scope…';
    return 'Consulting Kubeflow resources…';
}

// Function to create chatbot HTML elements dynamically
function createChatbotElements() {
    try {
        // Check if elements already exist (prevent duplicates)
        if (document.getElementById('chatbot-container')) {
            console.log('Chatbot elements already exist, skipping creation');
            return true;
        }

        // Create chatbot backdrop
        const chatbotBackdrop = document.createElement('div');
        chatbotBackdrop.id = 'chatbot-backdrop';
        chatbotBackdrop.className = 'chatbot-backdrop';
        document.body.appendChild(chatbotBackdrop);

        // Create chatbot container
        const chatbotContainer = document.createElement('div');
        chatbotContainer.id = 'chatbot-container';
        chatbotContainer.className = 'chatbot-container';

        // Create chatbot header
        const chatbotHeader = document.createElement('div');
        chatbotHeader.className = 'chatbot-header';

        const brand = document.createElement('div');
        brand.className = 'chatbot-brand';
        brand.innerHTML = '<span class="chatbot-brand-avatar"><img src="https://cdn.jsdelivr.net/gh/kubeflow/docs-agent@main/assets/flo_avatar.png" alt="" /></span>';

        const brandText = document.createElement('div');
        brandText.className = 'chatbot-brand-text';

        const title = document.createElement('h3');
        title.className = 'chatbot-title';
        title.textContent = 'Flo';

        const subtitle = document.createElement('span');
        subtitle.className = 'chatbot-subtitle';
        subtitle.textContent = 'Kubeflow docs assistant';

        brandText.appendChild(title);
        brandText.appendChild(subtitle);
        brand.appendChild(brandText);

        const headerActions = document.createElement('div');
        headerActions.className = 'header-actions';

        const optionsBtn = document.createElement('button');
        optionsBtn.id = 'header-options-btn';
        optionsBtn.className = 'header-icon-btn';
        optionsBtn.title = 'Options';
        optionsBtn.innerHTML = '<svg viewBox="0 0 24 24"><path d="M6 12c0 1.1-.9 2-2 2s-2-.9-2-2 .9-2 2-2 2 .9 2 2zm12-2c-1.1 0-2 .9-2 2s.9 2 2 2 2-.9 2-2-.9-2-2-2zm-6 0c-1.1 0-2 .9-2 2s.9 2 2 2 2-.9 2-2-.9-2-2-2z"/></svg>';

        const minBtn = document.createElement('button');
        minBtn.id = 'header-min-btn';
        minBtn.className = 'header-icon-btn';
        minBtn.title = 'Minimize';
        minBtn.innerHTML = '<svg viewBox="0 0 24 24"><path d="M7.41 8.59L12 13.17l4.59-4.58L18 10l-6 6-6-6 1.41-1.41z"/></svg>';

        const expandBtn = document.createElement('button');
        expandBtn.id = 'header-expand-btn';
        expandBtn.className = 'header-icon-btn';
        expandBtn.title = 'Expand to dashboard';
        expandBtn.innerHTML = '<svg viewBox="0 0 24 24"><path d="M7 14H5v5h5v-2H7v-3zm-2-4h2V7h3V5H5v5zm12 7h-3v2h5v-5h-2v3zM14 5v2h3v3h2V5h-5z"/></svg>';

        const closeBtn = document.createElement('button');
        closeBtn.id = 'toggle-chatbot';
        closeBtn.className = 'header-icon-btn toggle-chatbot';
        closeBtn.title = 'Close assistant';
        closeBtn.innerHTML = '<svg viewBox="0 0 24 24"><path d="M19 6.41L17.59 5 12 10.59 6.41 5 5 6.41 10.59 12 5 17.59 6.41 19 12 13.41 17.59 19 19 17.59 13.41 12 19 6.41z"/></svg>';

        headerActions.appendChild(optionsBtn);
        headerActions.appendChild(expandBtn);
        headerActions.appendChild(closeBtn);

        chatbotHeader.appendChild(brand);
        chatbotHeader.appendChild(headerActions);

        // Options dropdown — 3 items only, SVG icons
        const optionsDropdown = document.createElement('div');
        optionsDropdown.id = 'options-dropdown';
        optionsDropdown.className = 'options-dropdown';

        const exportTranscriptOpt = document.createElement('button');
        exportTranscriptOpt.id = 'opt-export-transcript';
        exportTranscriptOpt.className = 'dropdown-item';
        exportTranscriptOpt.innerHTML = `<svg xmlns="http://www.w3.org/2000/svg" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg><span>Save Transcript</span>`;

        const newChatOpt = document.createElement('button');
        newChatOpt.id = 'opt-new-chat';
        newChatOpt.className = 'dropdown-item';
        newChatOpt.innerHTML = `<svg xmlns="http://www.w3.org/2000/svg" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="10" y1="10" x2="14" y2="10"/></svg><span>New Chat</span>`;

        const clearThreadOpt = document.createElement('button');
        clearThreadOpt.id = 'opt-clear-thread';
        clearThreadOpt.className = 'dropdown-item danger-item';
        clearThreadOpt.innerHTML = `<svg xmlns="http://www.w3.org/2000/svg" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6"/><path d="M14 11v6"/><path d="M9 6V4h6v2"/></svg><span>Clear Chat</span>`;

        optionsDropdown.appendChild(exportTranscriptOpt);
        optionsDropdown.appendChild(newChatOpt);
        optionsDropdown.appendChild(clearThreadOpt);

        chatbotHeader.appendChild(optionsDropdown);

        // Create sidebar strip
        const sidebarStrip = document.createElement('div');
        sidebarStrip.id = 'sidebar-strip';
        sidebarStrip.className = 'sidebar-strip';

        // Top section with logo and new chat
        const sidebarTop = document.createElement('div');
        sidebarTop.className = 'sidebar-top';

        const floLogo = document.createElement('img');
        floLogo.className = 'flo-logo';
        floLogo.src = 'https://cdn.jsdelivr.net/gh/kubeflow/docs-agent@main/assets/flo_avatar.png';
        floLogo.alt = 'Flo Logo';
        floLogo.title = 'Flo AI Companion';

        const newChatIcon = document.createElement('button');
        newChatIcon.id = 'sidebar-new-chat';
        newChatIcon.className = 'sidebar-icon-btn';
        newChatIcon.innerHTML = '✏️';
        newChatIcon.title = 'New chat';

        sidebarTop.appendChild(floLogo);
        sidebarTop.appendChild(newChatIcon);

        // Bottom section with expand icon
        const sidebarBottom = document.createElement('div');
        sidebarBottom.className = 'sidebar-bottom';

        const expandIcon = document.createElement('button');
        expandIcon.id = 'sidebar-expand';
        expandIcon.className = 'sidebar-icon-btn expand-btn';
        expandIcon.innerHTML = '☰';
        expandIcon.title = 'Chat history';

        sidebarBottom.appendChild(expandIcon);

        sidebarStrip.appendChild(sidebarTop);
        sidebarStrip.appendChild(sidebarBottom);

        // Create expanded sidebar
        const chatSidebar = document.createElement('div');
        chatSidebar.id = 'chat-sidebar';
        chatSidebar.className = 'chat-sidebar collapsed';

        const sidebarHeader = document.createElement('div');
        sidebarHeader.className = 'sidebar-header';
        sidebarHeader.innerHTML = '<h3>Chat History</h3>';

        const chatList = document.createElement('div');
        chatList.id = 'chat-list';
        chatList.className = 'chat-list';

        chatSidebar.appendChild(sidebarHeader);
        chatSidebar.appendChild(chatList);

        // Create main content area
        const mainContent = document.createElement('div');
        mainContent.id = 'main-content';
        mainContent.className = 'main-content';

        // Create chat messages area
        const chatMessages = document.createElement('div');
        chatMessages.id = 'chat-messages';
        chatMessages.className = 'chat-messages';

        // Create input container
        const chatInputContainer = document.createElement('div');
        chatInputContainer.className = 'chat-input-container';

        // Optimal: one composer card — textarea + bottom toolbar (Think | send).
        const inputWrapper = document.createElement('div');
        inputWrapper.className = 'input-wrapper composer';

        const userInput = document.createElement('textarea');
        userInput.id = 'user-input';
        userInput.className = 'chat-input';
        userInput.placeholder = 'Message Flo...';
        userInput.rows = 1;

        const composerToolbar = document.createElement('div');
        composerToolbar.className = 'composer-toolbar';

        const composerToolsLeft = document.createElement('div');
        composerToolsLeft.className = 'composer-tools-left';

        const thinkToggle = document.createElement('button');
        thinkToggle.id = 'think-toggle';
        thinkToggle.type = 'button';
        thinkToggle.className = 'composer-tool-chip';
        thinkToggle.setAttribute('role', 'switch');
        thinkToggle.setAttribute('aria-checked', 'false');
        thinkToggle.title = 'Think deeper · more careful, slower';
        thinkToggle.innerHTML = `
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9 18h6"/><path d="M10 22h4"/><path d="M12 2a7 7 0 0 0-4 12.7V17h8v-2.3A7 7 0 0 0 12 2z"/></svg>
            <span>Think</span>
        `;

        const webToggle = document.createElement('button');
        webToggle.id = 'web-toggle';
        webToggle.type = 'button';
        webToggle.className = 'composer-tool-chip';
        webToggle.setAttribute('role', 'switch');
        webToggle.setAttribute('aria-checked', 'false');
        webToggle.title = 'Mandate live web search (off) · only when you need fresh pages from the web';
        webToggle.innerHTML = `
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="10"/><path d="M2 12h20"/><path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/></svg>
            <span>Web</span>
        `;

        const sendButton = document.createElement('button');
        sendButton.id = 'send-message';
        sendButton.className = 'send-button';
        sendButton.innerHTML = '<svg viewBox="0 0 24 24"><path d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z"/></svg>';

        composerToolsLeft.appendChild(thinkToggle);
        if (window.FLO_UI.researchEnabled === true && window.FLO_UI.webEnabled === true) {
            composerToolsLeft.appendChild(webToggle);
        }
        composerToolbar.appendChild(composerToolsLeft);
        composerToolbar.appendChild(sendButton);

        inputWrapper.appendChild(userInput);
        inputWrapper.appendChild(composerToolbar);

        const disclaimer = document.createElement('div');
        disclaimer.className = 'disclaimer-text';
        disclaimer.innerHTML = 'AI answers can be wrong, so check the sources. Chats and feedback are recorded to improve Flo; please don\'t share personal information.';

        chatInputContainer.appendChild(inputWrapper);
        chatInputContainer.appendChild(disclaimer);

        // Assemble main content
        mainContent.appendChild(chatMessages);
        mainContent.appendChild(chatInputContainer);

        // Create chatbot body wrapper
        const chatbotBody = document.createElement('div');
        chatbotBody.className = 'chatbot-body';

        // Resolve active persona FIRST before any element creation references it
        let storedPersona = 'docs';
        try {
            const sp = localStorage.getItem('chatbot_current_persona');
            if (sp === 'docs' || sp === 'debug' || (sp === 'research' && window.FLO_UI.researchEnabled === true)) storedPersona = sp;
        } catch (e) { /* ignore */ }
        const activePersona = storedPersona;

        // Create LHS Persona panel
        const personaSidebar = document.createElement('div');
        personaSidebar.id = 'persona-sidebar';
        personaSidebar.className = 'persona-sidebar';

        // 1. Mascot simulator card
        const mascotCard = document.createElement('div');
        mascotCard.className = 'persona-card mascot-card';

        const mascotContent = document.createElement('div');
        mascotContent.className = 'persona-card-content mascot-content';

        const mascotVideo = document.createElement('video');
        mascotVideo.id = 'mascot-persona-video';
        mascotVideo.className = 'persona-video';
        mascotVideo.src = activePersona === 'debug' ? 'https://cdn.jsdelivr.net/gh/kubeflow/docs-agent@main/assets/flo_debugger.webm' : 'https://cdn.jsdelivr.net/gh/kubeflow/docs-agent@main/assets/flo.webm';
        mascotVideo.autoplay = true;
        mascotVideo.loop = true;
        mascotVideo.muted = true;
        mascotVideo.setAttribute('playsinline', '');
        mascotVideo.setAttribute('disablePictureInPicture', '');
        mascotVideo.dataset.persona = activePersona;

        const mascotLabel = document.createElement('div');
        mascotLabel.id = 'mascot-persona-label';
        mascotLabel.className = 'mascot-persona-label';
        mascotLabel.innerHTML = activePersona === 'debug'
            ? `<span class="mascot-badge debug-badge"><svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z"/></svg> Flo Debugger</span>`
            : activePersona === 'research'
            ? `<span class="mascot-badge research-badge"><svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg> Flo Research</span>`
            : `<span class="mascot-badge docs-badge"><svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/><path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/></svg> Flo AI Companion</span>`;

        mascotContent.appendChild(mascotVideo);
        mascotContent.appendChild(mascotLabel);
        mascotCard.appendChild(mascotContent);
        personaSidebar.appendChild(mascotCard);

        // 2. Select Persona Card
        const selectorCard = document.createElement('div');
        selectorCard.className = 'persona-card selector-card';

        const selectorHeader = document.createElement('div');
        selectorHeader.className = 'persona-card-header';
        selectorHeader.innerHTML = '<h4>PERSONA</h4>';

        const selectorContent = document.createElement('div');
        selectorContent.className = 'persona-card-content selector-content';
        // Options use activePersona declared above

        // Option 1: Docs Assistant — compact pill card
        const personaOptionDocs = document.createElement('div');
        personaOptionDocs.id = 'persona-docs';
        personaOptionDocs.className = `persona-pill${activePersona === 'docs' ? ' active' : ''}`;
        personaOptionDocs.innerHTML = `
            <div class="persona-pill-icon">
                <svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/><path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/></svg>
            </div>
            <div class="persona-pill-text">
                <span class="persona-pill-name">Flo AI Companion</span>
                <span class="persona-pill-sub">Docs &amp; Q&amp;A · RAG Search</span>
            </div>
            <div class="persona-pill-check${activePersona === 'docs' ? ' visible' : ''}">
                <svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>
            </div>
        `;
        selectorContent.appendChild(personaOptionDocs);

        // Option 2: Debugger Assistant — compact pill card
        const personaOptionDebug = document.createElement('div');
        personaOptionDebug.id = 'persona-debug';
        personaOptionDebug.className = `persona-pill${activePersona === 'debug' ? ' active' : ''}`;
        personaOptionDebug.innerHTML = `
            <div class="persona-pill-icon">
                <svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z"/></svg>
            </div>
            <div class="persona-pill-text">
                <span class="persona-pill-name">Flo Debugger</span>
                <span class="persona-pill-sub">Code · YAML · SDK Fixes</span>
            </div>
            <div class="persona-pill-check${activePersona === 'debug' ? ' visible' : ''}">
                <svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>
            </div>
        `;
        selectorContent.appendChild(personaOptionDebug);

        // Option 3: Flo Research — orch + scouts + web
        const personaOptionResearch = document.createElement('div');
        personaOptionResearch.id = 'persona-research';
        personaOptionResearch.className = `persona-pill${activePersona === 'research' ? ' active' : ''}`;
        personaOptionResearch.innerHTML = `
            <div class="persona-pill-icon">
                <svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>
            </div>
            <div class="persona-pill-text">
                <span class="persona-pill-name">Flo Research</span>
                <span class="persona-pill-sub">Scouts · Web · Plan</span>
            </div>
            <div class="persona-pill-check${activePersona === 'research' ? ' visible' : ''}">
                <svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>
            </div>
        `;
        if (window.FLO_UI.researchEnabled === true) selectorContent.appendChild(personaOptionResearch);

        selectorCard.appendChild(selectorHeader);
        selectorCard.appendChild(selectorContent);
        personaSidebar.appendChild(selectorCard);

        // Think lives on the chat composer + header (not a persona-sidebar card).

        // Assemble chatbot body
        chatbotBody.appendChild(personaSidebar);
        chatbotBody.appendChild(sidebarStrip);
        chatbotBody.appendChild(chatSidebar);
        chatbotBody.appendChild(mainContent);

        // Assemble chatbot container
        chatbotContainer.appendChild(chatbotHeader);
        chatbotContainer.appendChild(chatbotBody);
        document.body.appendChild(chatbotContainer);

        // Create chatbot toggle button
        const chatbotToggle = document.createElement('button');
        chatbotToggle.id = 'chatbot-toggle';
        chatbotToggle.className = 'chatbot-toggle';
        chatbotToggle.title = 'Chat with Flo';
        chatbotToggle.innerHTML = `<video class="flo-toggle-icon" src="${activePersona === 'debug' ? 'https://cdn.jsdelivr.net/gh/kubeflow/docs-agent@main/assets/flo_debugger.webm' : 'https://cdn.jsdelivr.net/gh/kubeflow/docs-agent@main/assets/flo.webm'}" autoplay loop muted playsinline disablePictureInPicture></video>`;

        const speechBubble = document.createElement('div');
        speechBubble.className = 'chatbot-speech-bubble';
        speechBubble.textContent = 'Ask Flo!';
        chatbotToggle.appendChild(speechBubble);

        document.body.appendChild(chatbotToggle);

        // Force a small delay to ensure DOM is updated
        return new Promise(resolve => {
            setTimeout(() => {
                // Verify all elements were created successfully
                const requiredElements = [
                    'chatbot-container', 'chatbot-backdrop', 'chat-messages',
                    'user-input', 'send-message', 'toggle-chatbot', 'chatbot-toggle',
                    'sidebar-strip', 'sidebar-new-chat', 'sidebar-expand', 'chat-sidebar', 'chat-list'
                ];

                const missingElements = requiredElements.filter(id => !document.getElementById(id));
                if (missingElements.length > 0) {
                    console.error('Failed to create chatbot elements:', missingElements);
                    resolve(false);
                } else {
                    console.log('All chatbot elements created successfully');
                    resolve(true);
                }
            }, 10);
        });

    } catch (error) {
        console.error('Error creating chatbot elements:', error);
        return false;
    }
}

const CITATION_MARKDOWN_LINK_RE = /\[([^\]]*)\]\(\s*https?:\/\/[^\s)]+\s*\)/gi;
const CITATION_BARE_URL_RE = /https?:\/\/[^\s<>)\]]+/gi;

function citationUrl(citation) {
    if (!citation) return '';
    if (typeof citation === 'string') return citation.trim();
    return String(citation.url || citation.link || citation.href || '').trim();
}

function sanitizeAnswerText(text) {
    if (!text) return '';
    let cleaned = text;
    // Drop markdown links / bare URLs (citations live in Sources).
    cleaned = cleaned.replace(new RegExp(CITATION_MARKDOWN_LINK_RE.source, 'gi'), '$1');
    cleaned = cleaned.replace(/\[([^\]]*)\]\(\s*\/[^\s)]*\s*\)/g, '$1'); // relative site links
    cleaned = cleaned.replace(/\*\*\s*https?:\/\/[^\s*]+\s*\*\*/gi, '');
    cleaned = cleaned.replace(new RegExp(CITATION_BARE_URL_RE.source, 'gi'), '');
    cleaned = cleaned.replace(/\[\s*\]\(\s*\)/g, '');
    // Leftover empty bold from "**https://…**" or "**\n**" after URL strip
    cleaned = cleaned.replace(/\*\*\s*\*\*/g, '');
    cleaned = cleaned.replace(/^[ \t]*\*\*[ \t]*$/gm, '');
    cleaned = cleaned.replace(/[ \t]+\n/g, '\n');
    cleaned = cleaned.replace(/\n{3,}/g, '\n\n');
    return cleaned.trim();
}

function cloneCitationsForHistory(citations) {
    const seen = new Set();
    const out = [];
    for (const citation of citations || []) {
        const url = citationUrl(citation);
        if (!url || seen.has(url)) continue;
        seen.add(url);
        out.push(typeof citation === 'string' ? { url: citation } : { ...citation });
    }
    return out;
}

function escapeMarkdownHtml(text) {
    return String(text).replace(/[&<>"']/g, function (character) {
        const entities = {
            '&': '&amp;',
            '<': '&lt;',
            '>': '&gt;',
            '"': '&quot;',
            "'": '&#39;'
        };
        return entities[character];
    });
}

function floMarkedParse(src) {
    if (typeof window === "undefined" || typeof window.DOMPurify?.sanitize !== "function") return null;
    const api = window.marked;
    if (!api) return null;
    if (!window.__floMarkedReady && typeof api.setOptions === 'function') {
        api.setOptions({
            gfm: true,
            breaks: true,
            pedantic: false,
            headerIds: false,
            mangle: false
        });
        window.__floMarkedReady = true;
    }
    if (typeof api.parse === 'function') return api.parse(src);
    if (typeof api.marked === 'function') return api.marked(src);
    if (typeof api === 'function') return api(src);
    return null;
}

function floSanitizeHtml(html) {
    if (window.DOMPurify && typeof window.DOMPurify.sanitize === 'function') {
        return window.DOMPurify.sanitize(html, {
            USE_PROFILES: { html: true }
        });
    }
    return html;
}

// Prefer marked (GFM tables/headers/lists) + DOMPurify; Prism still highlights fences.
// Protect code before URL strip so kubectl/YAML https:// lines survive.
function formatChatMarkdown(text, isStreaming = false) {
    if (!text) return '';

    let src = String(text);
    if (isStreaming) {
        const ticks = src.match(/```/g);
        if (ticks && ticks.length % 2 === 1) src += '\n```';
    }

    const codeBlocks = [];
    src = src.replace(/```[\s\S]*?```/g, function (block) {
        const key = `%%FLO_CODE_${codeBlocks.length}%%`;
        codeBlocks.push(block);
        return `\n${key}\n`;
    });
    const inlines = [];
    src = src.replace(/`[^`\n]+`/g, function (inline) {
        const key = `%%FLO_INLINE_${inlines.length}%%`;
        inlines.push(inline);
        return key;
    });

    src = sanitizeAnswerText(src);
    inlines.forEach(function (inline, index) {
        src = src.replace(`%%FLO_INLINE_${index}%%`, function () { return inline; });
    });
    codeBlocks.forEach(function (block, index) {
        src = src.replace(`%%FLO_CODE_${index}%%`, function () { return block; });
    });

    const parsed = floMarkedParse(src);
    if (parsed != null) return floSanitizeHtml(parsed);

    // Fallback if marked isn't on the page yet (headers / lists / bold / code)
    let formatted = src;
    const codeBlockPlaceholders = [];
    const inlineCodePlaceholders = [];
    formatted = formatted.replace(/```([^\r\n\x60]*)\r?\n([\s\S]*?)```/g, function (match, language, code) {
        language = (language || '').trim().split(/\s+/)[0].replace(/[^a-zA-Z0-9_-]/g, '');
        const placeholder = `__CODE_BLOCK_${codeBlockPlaceholders.length}__`;
        codeBlockPlaceholders.push(
            `<pre><code class="language-${language || 'text'}">${escapeMarkdownHtml(code.trim())}</code></pre>`
        );
        return placeholder;
    });
    formatted = formatted.replace(/`([^`\n]+)`/g, function (match, code) {
        const placeholder = `__INLINE_CODE_${inlineCodePlaceholders.length}__`;
        inlineCodePlaceholders.push(`<code>${escapeMarkdownHtml(code)}</code>`);
        return placeholder;
    });
    formatted = escapeMarkdownHtml(formatted);
    formatted = formatted.replace(/^######\s+(.+)$/gm, '<h6>$1</h6>');
    formatted = formatted.replace(/^#####\s+(.+)$/gm, '<h5>$1</h5>');
    formatted = formatted.replace(/^####\s+(.+)$/gm, '<h4>$1</h4>');
    formatted = formatted.replace(/^###\s+(.+)$/gm, '<h3>$1</h3>');
    formatted = formatted.replace(/^##\s+(.+)$/gm, '<h2>$1</h2>');
    formatted = formatted.replace(/^#\s+(.+)$/gm, '<h1>$1</h1>');
    formatted = formatted.replace(/(?:^|\n)((?:[\t ]*[-*+]\s+.+\n?)+)/g, function (match, block) {
        const items = String(block).trim().split(/\n/).filter(Boolean).map(function (line) {
            return '<li>' + line.replace(/^[\t ]*[-*+]\s+/, '') + '</li>';
        }).join('');
        return '\n<ul>' + items + '</ul>\n';
    });
    formatted = formatted.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
    formatted = formatted.replace(/\n/g, '<br>');
    formatted = formatted.replace(/<\/h([1-6])><br>/g, '</h$1>');
    formatted = formatted.replace(/<\/ul><br>/g, '</ul>');
    formatted = formatted.replace(/<br><ul>/g, '<ul>');
    inlineCodePlaceholders.forEach(function (inlineCode, index) {
        formatted = formatted.replace(`__INLINE_CODE_${index}__`, function () { return inlineCode; });
    });
    codeBlockPlaceholders.forEach(function (codeBlock, index) {
        formatted = formatted.replace(`__CODE_BLOCK_${index}__`, function () { return codeBlock; });
    });
    return formatted;
}

function createSSEFrameParser() {
    let buffer = '';
    let finished = false;

    function payloadFromFrame(frame) {
        const dataLines = [];
        const rawLines = [];

        for (const line of frame.split(/\r\n|\r|\n/)) {
            if (!line || line.startsWith(':')) continue;

            const colonIndex = line.indexOf(':');
            const field = colonIndex === -1 ? line : line.substring(0, colonIndex);
            let value = colonIndex === -1 ? '' : line.substring(colonIndex + 1);
            if (value.startsWith(' ')) value = value.substring(1);

            if (field === 'data') {
                dataLines.push(value);
            } else if (colonIndex === -1) {
                rawLines.push(line);
            }
        }

        if (dataLines.length > 0) return dataLines.join('\n');
        if (rawLines.length > 0) return rawLines.join('\n');
        return null;
    }

    function drainCompleteFrames(isFinal = false) {
        const payloads = [];
        const boundary = /(?:\r\n|\r(?!\n)|\n)(?:\r\n|\r(?!\n)|\n)/;
        let match;

        while ((match = boundary.exec(buffer)) !== null) {
            const matchEnd = match.index + match[0].length;
            if (!isFinal && matchEnd === buffer.length && match[0].endsWith('\r')) {
                break;
            }
            const frame = buffer.substring(0, match.index);
            buffer = buffer.substring(matchEnd);
            const payload = payloadFromFrame(frame);
            if (payload !== null) payloads.push(payload);
        }

        return payloads;
    }

    return {
        push(chunk) {
            if (finished || !chunk) return [];
            buffer += chunk;
            return drainCompleteFrames();
        },
        finish(chunk = '') {
            if (finished) return [];
            if (chunk) buffer += chunk;

            const payloads = drainCompleteFrames(true);
            const finalPayload = payloadFromFrame(buffer);
            if (finalPayload !== null) payloads.push(finalPayload);

            buffer = '';
            finished = true;
            return payloads;
        }
    };
}

document.addEventListener('DOMContentLoaded', async function () {
    console.log('Docs Bot Initialized (v1.1.0 - Kagent A2A, configurable URL)');

    // Create chatbot HTML structure dynamically and wait for completion
    const elementsCreated = await createChatbotElements();

    if (!elementsCreated) {
        console.error('Failed to create chatbot elements, aborting initialization');
        return;
    }

    // DOM Elements - with null checks
    const chatbotContainer = document.getElementById('chatbot-container');
    const chatbotBackdrop = document.getElementById('chatbot-backdrop');
    const chatMessages = document.getElementById('chat-messages');
    const userInput = document.getElementById('user-input');
    const sendButton = document.getElementById('send-message');
    const toggleButton = document.getElementById('toggle-chatbot');
    const chatbotToggle = document.getElementById('chatbot-toggle');
    const sidebarStrip = document.getElementById('sidebar-strip');
    const sidebarNewChat = document.getElementById('sidebar-new-chat');
    const sidebarExpand = document.getElementById('sidebar-expand');
    const chatSidebar = document.getElementById('chat-sidebar');
    const chatList = document.getElementById('chat-list');

    // New Interactive Elements
    const optionsBtn = document.getElementById('header-options-btn');
    const expandBtn = document.getElementById('header-expand-btn');
    const optionsDropdown = document.getElementById('options-dropdown');
    const personaOptionDocs = document.getElementById('persona-docs');
    const personaOptionDebug = document.getElementById('persona-debug');
    const personaOptionResearch = document.getElementById('persona-research');
    const thinkToggle = document.getElementById('think-toggle');
    const webToggle = document.getElementById('web-toggle');

    // Validate all required elements exist
    if (!chatbotContainer || !chatbotBackdrop || !chatMessages || !userInput || !sendButton || !toggleButton || !chatbotToggle || !sidebarStrip || !sidebarNewChat || !sidebarExpand || !chatSidebar || !chatList) {
        console.error('Some chatbot elements are missing:', {
            chatbotContainer: !!chatbotContainer,
            chatbotBackdrop: !!chatbotBackdrop,
            chatMessages: !!chatMessages,
            userInput: !!userInput,
            sendButton: !!sendButton,
            toggleButton: !!toggleButton,
            chatbotToggle: !!chatbotToggle,
            sidebarStrip: !!sidebarStrip,
            sidebarNewChat: !!sidebarNewChat,
            sidebarExpand: !!sidebarExpand,
            chatSidebar: !!chatSidebar,
            chatList: !!chatList
        });
        return;
    }

    // Helper to generate UUIDs for KAgent
    function generateUUID() {
        return crypto.randomUUID();
    }

    // State - TODO 1: Add chat stack state management ✅
    let isTyping = false;
    let currentMessageDiv = null;
    let currentMessageContent = '';
    let pendingCitations = []; // Citations collected for the current response
    let pendingResearchSteps = []; // Flo's research trail (collapsed UI)
    let pendingThinking = []; // Model thought segments (never part of the answer text)
    let thinkingSegmentOpen = false; // Partial thought chunks are still streaming into the last segment
    let pendingArtifactThoughts = []; // Thoughts seen only in artifact-update events (fallback)
    let pendingOrchUsage = null; // { prompt, completion, total, calls } for the orchestrator's own LLM calls
    let lastOrchUsageKey = ''; // kagent repeats the same usage tuple on consecutive events
    let pendingStageUsageKeys = []; // Scout stage tuples, so they are never counted as orchestrator
    // Live turn's steps/citations arrays plus, once finalized, its bubble and history entry, so
    // sub-session results that land after the answer still update the right message.
    let currentTurn = null;
    let subSessionRouteOk = true; // Cleared when the sub-session route is missing (e.g. production)
    let currentAbortController = null; // For cancelling in-flight fetch streams
    let currentReader = null; // Active ReadableStream reader
    let currentTaskId = null; // Active Kagent task ID
    let messagesHistory = []; // Current chat messages
    let chatsStack = []; // Stack of all chats: [{name: string, messages: array}, ...]
    let currentChatIndex = -1; // Index of current chat in stack, -1 for new unsaved chat
    let currentContextId = generateUUID(); // KAgent session ID
    let currentPersona = (() => {
        try {
            const sp = localStorage.getItem('chatbot_current_persona');
            if (sp === 'docs' || sp === 'debug' || (sp === 'research' && window.FLO_UI.researchEnabled === true)) return sp;
        } catch (e) { /* ignore */ }
        return 'docs';
    })();
    let thinkingEnabled = false; // Flag on all personas; Docs swaps to -think agent
    let webPreferred = false; // Composer Web chip → orch + web-first lane

    // TODO 2: Browser storage functions ✅
    function saveChatsToStorage() {
        try {
            localStorage.setItem('chatbot_chats_stack', JSON.stringify(chatsStack));
            console.log(`Saved ${chatsStack.length} chats to storage`);
        } catch (error) {
            console.error('Error saving chats to storage:', error);
        }
    }

    function loadChatsFromStorage() {
        try {
            const saved = localStorage.getItem('chatbot_chats_stack');
            if (saved) {
                chatsStack = JSON.parse(saved);
                console.log(`Loaded ${chatsStack.length} chats from storage`);
            }
        } catch (error) {
            console.error('Error loading chats from storage:', error);
            chatsStack = [];
        }
    }

    function generateChatName(messages) {
        // Generate name from first 3 words of first user message
        const firstUserMessage = messages.find(msg => msg.role === 'user');
        if (firstUserMessage) {
            const words = firstUserMessage.content.trim().split(/\s+/);
            const first3Words = words.slice(0, 3).join(' ');
            return first3Words || `Chat ${chatsStack.length + 1}`;
        }
        return `Chat ${chatsStack.length + 1}`;
    }

    // TODO 3: New chat functionality ✅
    function startNewChat() {
        // Save current chat to stack if it has messages
        if (messagesHistory.length > 1) { // More than just welcome message
            const chatName = generateChatName(messagesHistory);
            const currentChat = {
                name: chatName,
                contextId: currentContextId,
                messages: [...messagesHistory] // Copy array
            };

            if (currentChatIndex === -1) {
                // Push new chat to stack
                chatsStack.push(currentChat);
            } else {
                // Update existing chat in stack
                chatsStack[currentChatIndex] = currentChat;
            }

            // Save to storage
            saveChatsToStorage();
        }

        // Reset current chat state
        currentChatIndex = -1;
        messagesHistory = [];
        currentContextId = generateUUID();

        // Clear UI
        clearChatUI();

        // Add welcome message
        addWelcomeMessage();

        // Update sidebar
        updateSidebar();

        console.log('Started new chat');
    }

    function clearChatUI() {
        if (chatMessages) {
            chatMessages.innerHTML = '';
        }
    }

    function addWelcomeMessage() {
        const docsWelcomeMsg = "Hello! I'm Flo AI Companion, your friendly Kubeflow documentation assistant. How can I help you today?";
        const debugWelcomeMsg = "Hello! I'm Flo Debugger. Show me your error logs, Python pipelines, or YAML configurations, and I will help you debug them.";
        const researchWelcomeMsg = "Hello! I'm Flo Research. I'll check available sources and explain what I find.";
        const welcomeMsg = currentPersona === 'debug'
            ? debugWelcomeMsg
            : currentPersona === 'research'
            ? researchWelcomeMsg
            : docsWelcomeMsg;
        const welcomeDiv = addMessage(welcomeMsg, 'bot');
        messagesHistory.push({
            role: 'assistant',
            content: welcomeMsg
        });
        addSuggestions(welcomeDiv);
    }

    // Starter questions under the welcome message; they disappear once the user sends anything.
    const SUGGESTIONS = {
        docs: [
            'How do I install Kubeflow Pipelines?',
            'Create a Katib hyperparameter tuning experiment',
            'Serve a model with KServe'
        ],
        debug: [
            'My pipeline pod is stuck in Pending',
            'ImagePullBackOff on a Notebook server',
            'Katib trial fails with admission webhook denied'
        ],
        research: [
            'Is Katib admission webhook denial a known GitHub issue after upgrade?',
            'Find Notebook PVC size / storageClass defaults in the repo YAML',
            'Search the web for the Kubeflow Helm chart on Artifact Hub'
        ]
    };
    const SUGGESTION_ICON = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M19 9l1.25-2.75L23 5l-2.75-1.25L19 1l-1.25 2.75L15 5l2.75 1.25L19 9zm-7.5.5L9 4 6.5 9.5 1 12l5.5 2.5L9 20l2.5-5.5L17 12l-5.5-2.5zM19 15l-1.25 2.75L15 19l2.75 1.25L19 23l1.25-2.75L23 19l-2.75-1.25L19 15z"/></svg>';

    function addSuggestions(messageDiv) {
        const content = messageDiv && messageDiv.querySelector('.message-content');
        if (!content) return;
        const chips = document.createElement('div');
        chips.className = 'suggestion-chips';
        (SUGGESTIONS[currentPersona] || SUGGESTIONS.docs).forEach(text => {
            const chip = document.createElement('button');
            chip.type = 'button';
            chip.className = 'suggestion-chip';
            chip.innerHTML = SUGGESTION_ICON;
            chip.appendChild(document.createTextNode(text));
            chip.addEventListener('click', () => {
                userInput.value = text;
                handleSendMessage();
            });
            chips.appendChild(chip);
        });
        content.appendChild(chips);
    }

    function removeSuggestions() {
        chatMessages.querySelectorAll('.suggestion-chips').forEach(node => node.remove());
    }

    // Auto-save current chat periodically
    function autoSaveCurrentChat() {
        if (messagesHistory.length > 1) { // More than just welcome message
            const chatName = generateChatName(messagesHistory);
            const currentChat = {
                name: chatName,
                contextId: currentContextId,
                messages: [...messagesHistory]
            };

            if (currentChatIndex === -1) {
                // This is a new chat, push to stack
                chatsStack.push(currentChat);
                currentChatIndex = chatsStack.length - 1;
            } else {
                // Update existing chat
                chatsStack[currentChatIndex] = currentChat;
            }

            saveChatsToStorage();
            updateSidebar(); // Refresh sidebar to show updated chat names
        }
    }

    // Sidebar Management Functions
    function updateSidebar() {
        if (!chatList || !chatSidebar) return;

        // Only render chats if sidebar is expanded (not collapsed)
        if (chatSidebar.classList.contains('collapsed')) {
            chatList.innerHTML = ''; // Clear when collapsed
            return;
        }

        // Clear existing items
        chatList.innerHTML = '';

        // Add each chat to the sidebar
        chatsStack.forEach((chat, index) => {
            const chatItem = document.createElement('div');
            chatItem.className = 'chat-item';
            if (index === currentChatIndex) {
                chatItem.classList.add('active');
            }

            const chatName = document.createElement('div');
            chatName.className = 'chat-name';
            chatName.textContent = chat.name;

            const chatActions = document.createElement('div');
            chatActions.className = 'chat-actions';

            const deleteButton = document.createElement('button');
            deleteButton.className = 'delete-chat-btn';
            deleteButton.innerHTML = '×';
            deleteButton.title = 'Delete chat';
            deleteButton.onclick = (e) => {
                e.stopPropagation();
                deleteChat(index);
            };

            chatActions.appendChild(deleteButton);
            chatItem.appendChild(chatName);
            chatItem.appendChild(chatActions);

            // Click to switch to this chat
            chatItem.onclick = () => switchToChat(index);

            chatList.appendChild(chatItem);
        });

        // Add empty state if no chats
        if (chatsStack.length === 0) {
            const emptyState = document.createElement('div');
            emptyState.className = 'empty-state';
            emptyState.textContent = 'No saved chats yet';
            chatList.appendChild(emptyState);
        }
    }

    function toggleSidebar() {
        if (!chatSidebar) return;

        chatSidebar.classList.toggle('collapsed');
        if (!chatSidebar.classList.contains('collapsed')) {
            updateSidebar(); // Refresh the sidebar content when opening
        }
    }

    function closeSidebar() {
        if (!chatSidebar) return;

        chatSidebar.classList.add('collapsed');
    }

    function switchToChat(chatIndex) {
        if (chatIndex < 0 || chatIndex >= chatsStack.length) return;

        // Save current chat if it has changes
        autoSaveCurrentChat();

        // Load the selected chat
        const selectedChat = chatsStack[chatIndex];
        currentChatIndex = chatIndex;
        messagesHistory = [...selectedChat.messages];
        currentContextId = selectedChat.contextId || generateUUID();

        // Clear and rebuild UI
        clearChatUI();
        messagesHistory.forEach(msg => {
            if (msg.role === 'user') {
                addMessage(msg.content, 'user');
            } else if (msg.role === 'assistant') {
                addMessage(msg.content, 'bot', msg.citations || [], msg.researchSteps || [], {
                    thinking: msg.thinking,
                    usage: msg.usage
                });
                attachFeedback(chatMessages && chatMessages.lastElementChild, msg.turn, msg);
            }
        });

        // Update sidebar to show active chat
        updateSidebar();

    }

    function deleteChat(chatIndex) {
        if (chatIndex < 0 || chatIndex >= chatsStack.length) return;

        // Remove from stack
        chatsStack.splice(chatIndex, 1);

        // Update current chat index if needed
        if (currentChatIndex === chatIndex) {
            // If we're deleting the current chat, start a new one
            currentChatIndex = -1;
            messagesHistory = [];
            clearChatUI();
            addWelcomeMessage();
        } else if (currentChatIndex > chatIndex) {
            // Adjust current index if a chat before it was deleted
            currentChatIndex--;
        }

        // Save to storage and update sidebar
        saveChatsToStorage();
        updateSidebar();

    }

    // API Configuration — override for kubeflow.org, Vercel, or custom ingress:
    //   window.KUBEFLOW_DOCS_AGENT_URL = 'https://your-host/a2a/docs-agent/kubeflow-docs-agent'
    // or <script src="chatbot.js" data-agent-url="https://...">
    // or data-agent-base="http://LOAD_BALANCER_IP" (appends default A2A path below)
    const KAGENT_A2A_PATH = '/a2a/docs-agent/kubeflow-docs-agent';

    function resolveAgentApiUrl() {
        if (typeof window !== 'undefined' && window.KUBEFLOW_DOCS_AGENT_URL) {
            return String(window.KUBEFLOW_DOCS_AGENT_URL).replace(/\/$/, '');
        }
        const scriptEl = document.querySelector('script[data-agent-url], script[data-agent-base]');
        if (scriptEl?.dataset?.agentUrl) {
            return scriptEl.dataset.agentUrl.replace(/\/$/, '');
        }
        if (scriptEl?.dataset?.agentBase) {
            return scriptEl.dataset.agentBase.replace(/\/$/, '') + KAGENT_A2A_PATH;
        }
        return 'https://agent.example.com/a2a/docs-agent/kubeflow-docs-agent';
    }

    function usesResearchLane() {
        return window.FLO_UI.researchEnabled === true && (currentPersona === 'research' || !!webPreferred);
    }

    function getAPIUrl() {
        let agentName = 'kubeflow-docs-agent';
        if (usesResearchLane()) {
            agentName = (window.FLO_UI && window.FLO_UI.researchAgent) || 'flo-research';
        } else if (currentPersona === 'debug') {
            agentName = 'kubeflow-debug-agent';
        } else if (thinkingEnabled) {
            agentName = 'kubeflow-docs-agent-think';
        }
        const base = resolveAgentApiUrl();
        const configuredAgent = base.match(/(?:kubeflow-(?:docs|debug)-agent(?:-think)?|flo-research)\/?$/);

        if (configuredAgent) {
            return base.slice(0, configuredAgent.index) + agentName;
        } else {
            if (base.endsWith('/')) {
                return base + agentName;
            } else {
                return base + '/' + agentName;
            }
        }
    }
    // --- Anonymous session tokens ------------------------------------------
    // The gateway can require a short-lived session JWT on the agent paths.
    // There are no user accounts: the widget silently fetches an anonymous
    // token on first use and re-fetches it when the gateway rejects one.
    // Harmless when the gateway does not enforce sessions — the header is
    // simply ignored.
    const SESSION_PATH = '/api/session';
    // Refresh this many ms before expiry so a request never races the clock.
    const SESSION_REFRESH_MARGIN_MS = 60 * 1000;

    let sessionToken = null;
    let sessionExpiresAt = 0;
    let sessionFetch = null;
    let sessionEndpointAvailable = true; // Disabled only when the gateway has no session endpoint (404/405)
    const SESSION_RETRY_DELAYS_MS = [1000, 3000];

    function getSessionUrl() {
        // Always hit the agent gateway origin (/api/session), not a persona path.
        return new URL(SESSION_PATH, resolveAgentApiUrl()).toString();
    }

    // Decode a JWT payload without verifying it. Safe here because we are not
    // trusting the token, only reading the `exp` we were just handed in order
    // to decide when to ask for the next one — the gateway does the verifying.
    function decodeJwtPayload(token) {
        const payload = String(token).split('.')[1];
        if (!payload) {
            return null;
        }
        // base64url -> base64, restoring the padding atob() insists on.
        const base64 = payload.replace(/-/g, '+').replace(/_/g, '/');
        const padded = base64 + '='.repeat((4 - (base64.length % 4)) % 4);
        try {
            return JSON.parse(atob(padded));
        } catch (error) {
            return null;
        }
    }

    // Work out, in *browser* time, when this token stops being usable.
    function computeSessionExpiry(data, requestedAt) {
        const candidates = [];

        const claims = decodeJwtPayload(data.access_token);
        if (claims && typeof claims.exp === 'number' && typeof claims.iat === 'number'
            && claims.exp > claims.iat) {
            candidates.push(requestedAt + ((claims.exp - claims.iat) * 1000));
        }

        const ttlSeconds = Number(data.expires_in);
        if (Number.isFinite(ttlSeconds) && ttlSeconds > 0) {
            candidates.push(requestedAt + (ttlSeconds * 1000));
        }

        return candidates.length ? Math.min.apply(null, candidates) : 0;
    }

    function isSessionTokenUsable(now = Date.now()) {
        return Boolean(sessionToken) && now < sessionExpiresAt;
    }

    function isSessionTokenFresh(now = Date.now()) {
        return Boolean(sessionToken) && now < sessionExpiresAt - SESSION_REFRESH_MARGIN_MS;
    }

    // Rate limits (429), server errors and network failures are retried with
    // backoff and never disable sessions for the rest of the page.
    async function fetchSessionToken() {
        for (let attempt = 0; attempt <= SESSION_RETRY_DELAYS_MS.length; attempt++) {
            if (!sessionEndpointAvailable) return null;
            if (attempt > 0) {
                await new Promise((resolve) => setTimeout(resolve, SESSION_RETRY_DELAYS_MS[attempt - 1]));
            }
            try {
                const requestedAt = Date.now();
                const response = await fetch(getSessionUrl(), { method: 'POST' });
                if (response.status === 404 || response.status === 405) {
                    sessionEndpointAvailable = false;
                    return null;
                }
                if (!response.ok) {
                    if (response.status === 429 || response.status >= 500) continue;
                    return null;
                }
                const data = await response.json();
                sessionToken = data.access_token;
                sessionExpiresAt = computeSessionExpiry(data, requestedAt);
                return sessionToken;
            } catch (e) {}
        }
        return null;
    }

    // Returns a valid token, minting one if absent, near expiry, or already
    // past it. Concurrent callers share a single in-flight request.
    async function getSessionToken({ forceRefresh = false } = {}) {
        if (!sessionEndpointAvailable) return null;
        if (forceRefresh) {
            sessionToken = null;
            sessionExpiresAt = 0;
        }
        if (isSessionTokenFresh()) {
            return sessionToken;
        }

        if (!sessionFetch) {
            sessionFetch = fetchSessionToken().finally(() => { sessionFetch = null; });
        }
        return await sessionFetch;
    }

    // POST to the agent with a session token attached.
    async function postToAgent(payload, options = {}) {
        const send = async (token) => fetch(getAPIUrl(), {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'Accept': 'text/event-stream',
                ...(token ? { 'Authorization': `Bearer ${token}` } : {})
            },
            body: JSON.stringify(payload),
            signal: options.signal
        });

        let token = null;
        try {
            token = await getSessionToken();
        } catch (error) {}

        let response = await send(token);
        if (response.status === 401 || response.status === 403) {
            response = await send(await getSessionToken({ forceRefresh: true }));
        }
        return response;
    }

    // --- Answer feedback (thumbs up/down) ----------------------------------
    // POST /api/feedback on the same gateway. `turn` is the 0-based index of the
    // user message in this chat; each one is one trace in the chat's Langfuse
    // session (the A2A contextId), so the vote lands on the right answer.
    const FEEDBACK_PATH = '/api/feedback';
    let feedbackAvailable = true; // false once the gateway shows it has no feedback route

    async function sendFeedback(turn, value, comment = '') {
        const url = new URL(FEEDBACK_PATH, getAPIUrl()).toString();
        const body = JSON.stringify({ contextId: currentContextId, turn, value, comment });
        const send = async (token) => fetch(url, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                ...(token ? { 'Authorization': `Bearer ${token}` } : {})
            },
            body
        });
        let response = await send(await getSessionToken());
        if (response.status === 401 || response.status === 403) {
            response = await send(await getSessionToken({ forceRefresh: true }));
        }
        if (response.status === 404 || response.status === 405) {
            feedbackAvailable = false;
        }
        return response.ok;
    }

    const THUMB_UP_ICON = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M2 21h4V9H2v12zm20-11c0-1.1-.9-2-2-2h-6.31l.95-4.57.03-.32c0-.41-.17-.79-.44-1.06L13.17 1 6.59 7.59C6.22 7.95 6 8.45 6 9v10c0 1.1.9 2 2 2h9c.83 0 1.54-.5 1.84-1.22l3.02-7.05c.09-.23.14-.47.14-.73v-2z"/></svg>';
    const THUMB_DOWN_ICON = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M15 3H6c-.83 0-1.54.5-1.84 1.22l-3.02 7.05c-.09.23-.14.47-.14.73v2c0 1.1.9 2 2 2h6.31l-.95 4.57-.03.32c0 .41.17.79.44 1.06L9.83 23l6.59-6.59c.36-.36.58-.86.58-1.41V5c0-1.1-.9-2-2-2zm4 0v12h4V3h-4z"/></svg>';

    // Adds "Helpful? 👍 👎" under a finished answer. `entry` is the history entry,
    // so the vote survives switching chats and reloading the page.
    function attachFeedback(messageDiv, turn, entry) {
        if (!feedbackAvailable || !messageDiv || !Number.isInteger(turn)) return;
        const contentDiv = messageDiv.querySelector('.message-content') || messageDiv;
        const bar = document.createElement('div');
        bar.className = 'feedback-bar';
        bar.innerHTML =
            '<span class="feedback-label">Helpful?</span>' +
            `<button type="button" class="feedback-btn" data-value="up" aria-label="Helpful" title="Helpful">${THUMB_UP_ICON}</button>` +
            `<button type="button" class="feedback-btn" data-value="down" aria-label="Not helpful" title="Not helpful">${THUMB_DOWN_ICON}</button>` +
            '<span class="feedback-status" role="status"></span>';
        const status = bar.querySelector('.feedback-status');
        const buttons = bar.querySelectorAll('.feedback-btn');

        const mark = (value) => buttons.forEach(btn => {
            const on = btn.dataset.value === value;
            btn.classList.toggle('selected', on);
            btn.setAttribute('aria-pressed', on ? 'true' : 'false');
        });
        if (entry && entry.feedback) mark(entry.feedback);

        const submit = async (value, comment = '') => {
            mark(value);
            status.textContent = 'Sending…';
            let ok = false;
            try {
                ok = await sendFeedback(turn, value, comment);
            } catch (error) {}
            status.textContent = ok ? 'Thanks for the feedback' : 'Could not send feedback';
            if (ok && entry) {
                entry.feedback = value;
                autoSaveCurrentChat();
            }
            if (!feedbackAvailable) bar.remove();
            return ok;
        };

        buttons.forEach(btn => btn.addEventListener('click', async () => {
            const value = btn.dataset.value;
            const existing = bar.parentElement && bar.parentElement.querySelector('.feedback-comment');
            if (existing) existing.remove();
            const ok = await submit(value);
            if (!ok || value !== 'down') return;
            // Optional detail for a thumbs-down; sending it overwrites the same vote.
            const form = document.createElement('form');
            form.className = 'feedback-comment';
            form.innerHTML =
                '<input type="text" maxlength="1000" placeholder="What was wrong or missing? (optional)" aria-label="Feedback comment">' +
                '<button type="submit">Send</button>';
            form.addEventListener('submit', async (e) => {
                e.preventDefault();
                const text = form.querySelector('input').value.trim();
                if (text && await submit('down', text)) form.remove();
            });
            bar.insertAdjacentElement('afterend', form);
            form.querySelector('input').focus();
        }));

        contentDiv.appendChild(bar);
    }

    // Toggle Send button between "Send" (arrow) and "Stop" (square) mode
    function setStopButtonState(isStreaming) {
        if (!sendButton) return;
        if (isStreaming) {
            sendButton.classList.add('stop-mode');
            sendButton.title = 'Stop generation';
            sendButton.innerHTML = `
                <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                    <rect x="7" y="7" width="10" height="10" rx="1.5" />
                </svg>
            `;
        } else {
            sendButton.classList.remove('stop-mode');
            sendButton.title = 'Send message';
            sendButton.innerHTML = '<svg viewBox="0 0 24 24"><path d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z"/></svg>';
        }
    }

    // Stop / cancel in-flight generation
    async function stopGeneration() {
        if (currentAbortController) {
            currentAbortController.abort();
            currentAbortController = null;
        }

        if (currentReader) {
            try {
                await currentReader.cancel();
            } catch (e) {}
            currentReader = null;
        }

        currentTaskId = null;
        // Finalize the live trail before the typing indicator / pending steps are cleared.
        finalizeLiveResearchTrail();
        removeTypingIndicator();
        setStopButtonState(false);
        isTyping = false;

        // Context preservation:
        if (currentMessageContent && currentMessageContent.trim()) {
            // Append badge in UI
            if (currentMessageDiv) {
                const paragraph = currentMessageDiv.querySelector('p');
                if (paragraph) {
                    const formattedText = formatChatMarkdown(currentMessageContent.trim());
                    paragraph.innerHTML = formattedText + `<div class="interrupted-badge"><svg viewBox="0 0 24 24"><rect x="6" y="6" width="12" height="12" rx="2"/></svg> Response interrupted by user</div>`;
                }
                if (pendingCitations.length > 0) {
                    renderCitationsOnDiv(currentMessageDiv, pendingCitations);
                }
                renderThinkingPanel(currentMessageDiv, currentThinkingText(), false);
                renderTokenPanel(currentMessageDiv, pendingResearchSteps, pendingOrchUsage);
            }
            const historyEntry = {
                role: 'assistant',
                content: currentMessageContent.trim() + ' [Response interrupted by user]'
            };
            if (pendingCitations.length > 0) {
                historyEntry.citations = cloneCitationsForHistory(pendingCitations);
            }
            if (pendingResearchSteps.length > 0) {
                historyEntry.researchSteps = pendingResearchSteps.slice();
            }
            const thinkingText = currentThinkingText();
            if (thinkingText) historyEntry.thinking = thinkingText;
            if (pendingOrchUsage) historyEntry.usage = { orchestrator: Object.assign({}, pendingOrchUsage) };
            messagesHistory.push(historyEntry);
            if (currentTurn) {
                currentTurn.entry = historyEntry;
                currentTurn.host = currentMessageDiv;
            }
        } else if (currentMessageDiv) {
            // Cancelled before any text tokens were generated
            currentMessageDiv.remove();
        }
        currentTurn = null;

        currentMessageDiv = null;
        currentMessageContent = '';
        pendingCitations = [];
        pendingResearchSteps = [];
        resetTurnExtras();
        autoSaveCurrentChat();
        if (userInput) userInput.focus();
    }

    // API connection status
    let isConnected = false;

    // Initialize API connection
    function initializeAPI() {
        isConnected = true;
        console.log('API connection ready');
    }

    // Send message to API
    async function sendMessageToAPI(message, messagesHistory) {
        currentAbortController = new AbortController();
        currentTaskId = null;
        setStopButtonState(true);
        isTyping = true;

        try {
            const messageId = generateUUID();
            const rpcId = generateUUID();

            const payload = {
                jsonrpc: "2.0",
                method: "message/stream",
                params: {
                    message: {
                        kind: "message",
                        messageId: messageId,
                        role: "user",
                        parts: [{ "kind": "text", "text": message }],
                        contextId: currentContextId,
                        metadata: { "displaySource": "user" }
                    },
                    metadata: {}
                },
                id: rpcId
            };

            const response = await postToAgent(payload, { signal: currentAbortController.signal });

            if (response.status === 429) {
                throw new Error('Rate limit reached — please wait a moment and try again.');
            }
            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }

            // Handle streaming response
            const reader = response.body.getReader();
            currentReader = reader;
            const decoder = new TextDecoder();
            const frameParser = createSSEFrameParser();

            // Reset current message state
            currentMessageDiv = null;
            currentMessageContent = '';
            pendingCitations = [];
            pendingResearchSteps = [];
            resetTurnExtras();
            currentTurn = { steps: pendingResearchSteps, citations: pendingCitations, host: null, entry: null };

            function extractCitationsFromData(dataObj, depth) {
                depth = depth || 0;
                if (dataObj == null || depth > 7) return [];
                if (Array.isArray(dataObj)) {
                    const out = [];
                    dataObj.forEach((item) => {
                        extractCitationsFromData(item, depth + 1).forEach((c) => out.push(c));
                    });
                    return out;
                }
                if (typeof dataObj === 'string') {
                    const t = dataObj.trim();
                    if (t[0] !== '{' && t[0] !== '[') return [];
                    try {
                        return extractCitationsFromData(JSON.parse(t), depth + 1);
                    } catch (e) {
                        return [];
                    }
                }
                if (typeof dataObj !== 'object') return [];

                // Scout/worker packet { citations: [{ url, title, span, corpus? }] }
                const out = [];
                if (Array.isArray(dataObj.citations)) {
                    dataObj.citations.forEach((c) => {
                        if (!c) return;
                        if (typeof c === 'string') out.push({ url: c, corpus: dataObj.corpus });
                        else out.push(dataObj.corpus && !c.corpus ? Object.assign({}, c, { corpus: dataObj.corpus }) : c);
                    });
                }
                const nestKeys = ['packet', 'response', 'structuredContent', 'result', 'content', 'text', 'output', 'message'];
                nestKeys.forEach((key) => {
                    if (dataObj[key] === undefined) return;
                    extractCitationsFromData(dataObj[key], depth + 1).forEach((c) => out.push(c));
                });
                return out;
            }

            function ingestToolCitations(dataObj) {
                const found = extractCitationsFromData(dataObj);
                if (!found.length) return;
                handleAPIResponse({ type: 'citations', citations: found });
                setToolStatus('Analyzing sources & writing response...', 'sparkle');
            }

            while (true) {
                if (!isTyping || !currentAbortController || currentAbortController.signal.aborted) {
                    break;
                }

                const { done, value } = await reader.read();

                if (!isTyping || !currentAbortController || currentAbortController.signal.aborted) {
                    break;
                }

                const eventPayloads = done
                    ? frameParser.finish(decoder.decode())
                    : frameParser.push(decoder.decode(value, { stream: true }));

                for (const dataStr of eventPayloads) {
                    if (!isTyping || !currentAbortController || currentAbortController.signal.aborted) {
                        break;
                    }

                    try {
                        if (dataStr === '[DONE]') {
                            finalizeAssistantTurn(messagesHistory);
                            return;
                        }

                        const parsed = JSON.parse(dataStr);
                        const result = parsed.result;
                        if (!result) continue;

                        // Track active Task ID for cancellation
                        if (result.taskId) {
                            currentTaskId = result.taskId;
                        } else if (result.status && result.status.taskId) {
                            currentTaskId = result.status.taskId;
                        }

                        // Intercept Tool Invocations and Results
                        const msgForTools = (result.status && result.status.message) || result.message;

                        if (msgForTools) {
                            // Format 1: Kagent MCP tool calls & results come back as parts with kind="data"
                            const parts = msgForTools.parts;
                            if (parts && Array.isArray(parts)) {
                                for (const part of parts) {
                                    if (part.kind === 'data') {
                                        try {
                                            let dataObj = part.data;
                                            if (typeof dataObj === 'string') dataObj = JSON.parse(dataObj);

                                            if (dataObj && typeof dataObj === 'object') {
                                                const toolName = dataObj.name || '';
                                                // Tool invocation starting (has name/args, but no response yet)
                                                if (toolName && !dataObj.response && !dataObj.structuredContent) {
                                                    upsertResearchStep(toolName, 'running', dataObj.id);
                                                    if (toolName === 'search_github_issues') {
                                                        setToolStatus('Searching GitHub issues & discussions...', 'github');
                                                    } else if (toolName === 'search_kubeflow_code') {
                                                        setToolStatus('Searching code repositories...', 'code');
                                                    } else if (toolName === 'search_kubeflow_docs') {
                                                        setToolStatus('Searching Kubeflow documentation...', 'search');
                                                    } else {
                                                        setToolStatus('Consulting Kubeflow resources...', 'search');
                                                    }
                                                }

                                                // Tool result returned -> mark the matching step done
                                                if (toolName && (dataObj.response || dataObj.structuredContent)) {
                                                    const packet = floExtractWorkerPacket(dataObj);
                                                    const laneCorpus = floCorpusForTool(toolName);
                                                    if (packet && laneCorpus !== 'other') {
                                                        packet.citations.forEach((c) => { if (!c.corpus) c.corpus = laneCorpus; });
                                                    }
                                                    const stageUsage = floUsageFrom(
                                                        dataObj.response && dataObj.response.kagent_usage_metadata
                                                    );
                                                    if (stageUsage) {
                                                        pendingStageUsageKeys.push(
                                                            `${stageUsage.prompt}|${stageUsage.completion}|${stageUsage.total}`
                                                        );
                                                    }
                                                    const doneStep = upsertResearchStep(toolName, 'done', dataObj.id, packet, stageUsage);
                                                    const subId = dataObj.response && dataObj.response.subagent_session_id;
                                                    if (doneStep && subId) loadSubSession(doneStep, subId);
                                                    if (packet && packet.citations && packet.citations.length) {
                                                        ingestToolCitations({
                                                            corpus: packet.corpus,
                                                            citations: packet.citations
                                                        });
                                                    }
                                                }

                                                // Tool results with citations (MCP / agent-as-tool nesting)
                                                ingestToolCitations(dataObj);
                                            }
                                        } catch (e) { /* ignore parse error */ }
                                    }
                                }
                            }

                            // Format 2: Legacy metadata.tool_calls
                            const toolCalls = msgForTools.metadata && msgForTools.metadata.tool_calls;
                            if (toolCalls && Array.isArray(toolCalls)) {
                                for (const tool of toolCalls) {
                                    const toolName = tool.name || (tool.function && tool.function.name) || '';
                                    const legacyHasResult = !!(tool.function && tool.function.result);
                                    if (toolName) {
                                        upsertResearchStep(
                                            toolName,
                                            legacyHasResult ? 'done' : 'running',
                                            tool.id,
                                            legacyHasResult ? floExtractWorkerPacket(tool.function.result) : null
                                        );
                                    }
                                    if (toolName === 'search_github_issues') {
                                        setToolStatus('Searching GitHub issues & discussions...', 'github');
                                    } else if (toolName === 'search_kubeflow_code') {
                                        setToolStatus('Searching code repositories...', 'code');
                                    } else if (toolName === 'search_kubeflow_docs') {
                                        setToolStatus('Searching Kubeflow documentation...', 'search');
                                    } else if (toolName) {
                                        setToolStatus('Consulting Kubeflow resources...', 'search');
                                    }

                                    const rawResult = tool.function && tool.function.result;
                                    if (rawResult) {
                                        try {
                                            const toolData = typeof rawResult === 'string' ? JSON.parse(rawResult) : rawResult;
                                            ingestToolCitations(toolData);
                                        } catch (e) {}
                                    }
                                }
                            }
                        }

                        // Orchestrator's own LLM usage (event- or message-level metadata).
                        recordOrchUsage(
                            (result.metadata && result.metadata.kagent_usage_metadata) ||
                            (msgForTools && msgForTools.metadata && msgForTools.metadata.kagent_usage_metadata) ||
                            (result.artifact && result.artifact.metadata && result.artifact.metadata.kagent_usage_metadata)
                        );

                        // Extract message whether it's direct in result or inside result.status
                        const messageObj = result.message || (result.status && result.status.message);

                        if (messageObj && messageObj.parts) {
                            const isUserMessage = messageObj.role === 'user';
                            const isPartial = !(messageObj.metadata && messageObj.metadata.kagent_adk_partial === false);
                            const isDuplicateFinal = !isPartial && currentMessageContent.length > 0;

                            if (!isUserMessage) {
                                for (const part of messageObj.parts) {
                                    if (part.kind !== 'text' || !part.text) continue;
                                    if (floIsThoughtPart(part, messageObj)) {
                                        appendThought(part.text, isPartial);
                                        continue;
                                    }
                                    if (!isDuplicateFinal) {
                                        handleAPIResponse({ type: 'content', content: part.text });
                                    }
                                }
                                // A non-partial event ends the LLM call; the next thought starts a new segment.
                                if (!isPartial) thinkingSegmentOpen = false;
                            }
                        }

                        if (result.artifact && Array.isArray(result.artifact.parts)) {
                            result.artifact.parts.forEach((part) => {
                                if (part && part.kind === 'text' && part.text && floIsThoughtPart(part, result.artifact)) {
                                    pendingArtifactThoughts.push(part.text);
                                }
                            });
                        }

                        // Detect KAgent end of stream signal
                        const isFinal = result.final === true;
                        const turnComplete = messageObj && messageObj.metadata && messageObj.metadata.turn_complete;

                        if (isFinal || turnComplete) {
                            finalizeAssistantTurn(messagesHistory);
                            return;
                        }
                    } catch (parseError) {
                        // Ignore partial / heartbeat lines
                    }
                }

                if (done) {
                    if (currentMessageContent || pendingCitations.length > 0 || pendingResearchSteps.length > 0) {
                        finalizeAssistantTurn(messagesHistory);
                    }
                    break;
                }
            }

        } catch (error) {
            if (error.name === 'AbortError') {
                console.log('Stream aborted by user');
                // Cleanup handled in stopGeneration()
            } else {
                console.error('Error sending message to API:', error);
                // Don't leave the trail stuck on "● LIVE" after a mid-stream failure.
                finalizeLiveResearchTrail();
                removeTypingIndicator();
                removeToolStatus();
                addMessage('Sorry, there was an error processing your request. Please try again.', 'bot');
            }
        } finally {
            currentAbortController = null;
            currentReader = null;
            currentTaskId = null;
            isTyping = false;
            setStopButtonState(false);
            removeTypingIndicator();
            removeToolStatus();
        }
    }

    function setToolStatus(text, iconType = 'search') {
        // Live research trail already shows scout actions — skip the duplicate
        // "Consulting…" / "Searching…" pills (ugly double loaders). Keep only a
        // light writing cue after scouts finish, and only if no live trail host.
        const trailLive = !!(
            window.FLO_UI &&
            window.FLO_UI.researchTrail &&
            pendingResearchSteps &&
            pendingResearchSteps.length > 0
        );
        if (trailLive && iconType !== 'sparkle') {
            syncLiveResearchTrail();
            scrollToBottom();
            return;
        }
        if (trailLive && iconType === 'sparkle') {
            // Prefer updating the trail summary feel; no second purple pill.
            removeToolStatus();
            syncLiveResearchTrail();
            scrollToBottom();
            return;
        }

        let iconSvg = '';
        if (iconType === 'github') {
            iconSvg = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"></circle><line x1="12" y1="8" x2="12" y2="12"></line><line x1="12" y1="16" x2="12.01" y2="16"></line></svg>`;
        } else if (iconType === 'code') {
            iconSvg = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="16 18 22 12 16 6"></polyline><polyline points="8 6 2 12 8 18"></polyline></svg>`;
        } else if (iconType === 'sparkle') {
            iconSvg = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"></polygon></svg>`;
        } else {
            // Default: Search Document Icon
            iconSvg = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg>`;
        }

        const pillHtml = `
            <div class="flo-tool-status" id="active-tool-status">
                <div class="flo-tool-status-icon">${iconSvg}</div>
                <span class="flo-tool-status-text">${escapeHtml(text)}</span>
            </div>
        `;

        const typingIndicator = document.getElementById('typing-indicator');
        if (typingIndicator) {
            const contentDiv = typingIndicator.querySelector('.message-content');
            if (contentDiv) {
                // Preserve live trail if present; swap only the status pill.
                let existingStatus = contentDiv.querySelector('#active-tool-status');
                if (existingStatus) {
                    existingStatus.outerHTML = pillHtml;
                } else if (!contentDiv.querySelector('.flo-research, .flo-thinking')) {
                    contentDiv.innerHTML = pillHtml;
                } else {
                    const temp = document.createElement('div');
                    temp.innerHTML = pillHtml;
                    contentDiv.appendChild(temp.firstElementChild);
                }
            }
        } else if (currentMessageDiv) {
            const messageContent = currentMessageDiv.querySelector('.message-content');
            if (messageContent) {
                let existingStatus = messageContent.querySelector('#active-tool-status');
                if (!existingStatus) {
                    const temp = document.createElement('div');
                    temp.innerHTML = pillHtml;
                    messageContent.appendChild(temp.firstElementChild);
                } else {
                    existingStatus.outerHTML = pillHtml;
                }
            }
        } else {
            showTypingIndicator();
            const ti = document.getElementById('typing-indicator');
            if (ti) {
                const c = ti.querySelector('.message-content');
                if (c) c.innerHTML = pillHtml;
            }
        }
        syncLiveResearchTrail();
        scrollToBottom();
    }

    function removeToolStatus() {
        const activeStatuses = document.querySelectorAll('#active-tool-status');
        activeStatuses.forEach(el => el.remove());
    }

    // Thin alias kept for any legacy call site: a bare tool mention means "done".
    function recordResearchStep(toolName) {
        upsertResearchStep(toolName, 'done');
    }

    // Host for the live trail: the in-flight bot bubble, or the typing indicator before first token.
    function getLiveTrailHost() {
        return currentMessageDiv || document.getElementById('typing-indicator');
    }

    function syncLiveResearchTrail() {
        if (!pendingResearchSteps.length) return;
        const host = getLiveTrailHost();
        if (!host) return;
        renderResearchTrail(host, pendingResearchSteps.slice(), { live: true });
    }

    // Short worker packet from a tool result: { query_used, findings, confidence, corpus }.
    // Returns a trimmed copy (no raw MCP payload) or null when the result isn't packet-shaped.
    function floExtractWorkerPacket(data, depth) {
        depth = depth || 0;
        if (data == null || depth > 5) return null;
        if (typeof data === 'string') {
            const t = data.trim();
            if (t[0] !== '{' && t[0] !== '[') return null;
            try { return floExtractWorkerPacket(JSON.parse(t), depth + 1); } catch (e) { return null; }
        }
        if (Array.isArray(data)) {
            for (const item of data) {
                const nested = floExtractWorkerPacket(item && item.text !== undefined ? item.text : item, depth + 1);
                if (nested) return nested;
            }
            return null;
        }
        if (typeof data !== 'object') return null;
        const hasPacketBody = data.findings !== undefined || data.confidence !== undefined || data.corpus !== undefined;
        const looksLikePacket = hasPacketBody && (
            data.query_used !== undefined ||
            Array.isArray(data.citations) || Array.isArray(data.searched) || Array.isArray(data.trace)
        );
        if (looksLikePacket) {
            const clip = floClip;
            const rawFindings = Array.isArray(data.findings) ? data.findings : (data.findings ? [data.findings] : []);
            const findings = rawFindings.slice(0, 3).map((f) => {
                if (f && typeof f === 'object') return clip(f.text || f.summary || f.claim || f.title || '', 200);
                return clip(f, 200);
            }).filter(Boolean);
            const rawCites = Array.isArray(data.citations) ? data.citations : [];
            const citations = rawCites.slice(0, 6).map((c) => {
                if (!c) return null;
                if (typeof c === 'string') return { url: c, corpus: data.corpus || '' };
                const url = c.url || c.link || c.href || '';
                if (!url && !(c.file_path || c.file)) return null;
                return {
                    url: url,
                    title: c.title || c.name || '',
                    span: c.span || c.snippet || '',
                    file_path: c.file_path || c.file || '',
                    corpus: c.corpus || data.corpus || '',
                    source: clip(c.source, 40),
                    publisher: clip(c.publisher, 80)
                };
            }).filter(Boolean);
            const searched = (Array.isArray(data.searched) ? data.searched : [])
                .map((u) => (typeof u === 'string' ? u.trim() : ''))
                .filter(floIsSourceUrl)
                .filter((u, i, arr) => arr.indexOf(u) === i)
                .slice(0, 40);
            const trace = floNormalizeTrace(data.trace);
            return {
                query_used: clip(data.query_used, 200),
                findings: findings,
                confidence: data.confidence != null ? clip(data.confidence, 20) : '',
                corpus: data.corpus != null ? clip(data.corpus, 40) : '',
                citations: citations,
                searched: searched,
                trace: trace
            };
        }
        for (const key of ['packet', 'response', 'structuredContent', 'result', 'content']) {
            if (data[key] !== undefined) {
                const nested = floExtractWorkerPacket(data[key], depth + 1);
                if (nested) return nested;
            }
        }
        return null;
    }

    function upsertResearchStep(toolName, status, callId, packet, usage) {
        if (!window.FLO_UI || !window.FLO_UI.researchTrail) return;
        // Live scout trail is Research persona only (Docs keeps citations).
        if (typeof currentPersona !== 'undefined' && !usesResearchLane()) return;
        const scout = floScoutForTool(toolName);
        if (!scout) return;
        const isRunning = status === 'running';
        const summary = isRunning ? floRunningStatusForTool(toolName) : floStatusForTool(toolName);

        // Match by call id when the stream provides one, else by the latest open step for this tool.
        let existing = null;
        for (let i = pendingResearchSteps.length - 1; i >= 0; i--) {
            const s = pendingResearchSteps[i];
            if (s.tool !== toolName || s.scout !== scout) continue;
            if (callId && s.id) {
                if (s.id === callId) { existing = s; break; }
                continue;
            }
            if (s.status === 'running') { existing = s; break; }
        }

        let touched = existing;
        if (existing) {
            // Never regress a finished step back to running (repeated partial events).
            if (existing.status === 'done' && isRunning) return existing;
            existing.status = status;
            existing.summary = summary;
            if (packet && !isRunning) existing.packet = packet;
            if (usage && !isRunning) existing.usage = usage;
        } else {
            const last = pendingResearchSteps[pendingResearchSteps.length - 1];
            // Legacy dedupe: bare "done" for the same tool as the last step just confirms it.
            if (!isRunning && last && last.tool === toolName && last.scout === scout && !callId) {
                last.status = 'done';
                last.summary = summary;
                if (packet) last.packet = packet;
                if (usage) last.usage = usage;
                touched = last;
            } else {
                const step = {
                    scout: scout,
                    tool: toolName,
                    id: callId || undefined,
                    status: status,
                    corpus: floCorpusForTool(toolName),
                    summary: summary
                };
                if (packet && !isRunning) step.packet = packet;
                if (usage && !isRunning) step.usage = usage;
                pendingResearchSteps.push(step);
                touched = step;
            }
        }
        // Promote scout packet citations into Sources (trail chips ≠ citations).
        if (!isRunning && packet && packet.citations && packet.citations.length) {
            addCitations(packet.citations);
            if (currentMessageDiv && pendingCitations.length > 0) {
                renderCitationsOnDiv(currentMessageDiv, pendingCitations);
            }
        }
        syncLiveResearchTrail();
        return touched;
    }

    function subSessionUrl(sid) {
        const ui = window.FLO_UI || {};
        if (!ui.subSessions || !subSessionRouteOk) return '';
        if (!/^[A-Za-z0-9-]{8,80}$/.test(String(sid || ''))) return '';
        try {
            const api = new URL(resolveAgentApiUrl(), window.location.href);
            const base = new URL(ui.subSessionBase || '/kagent/sessions/', api.origin);
            if (base.origin !== api.origin || base.username || base.password || base.search || base.hash) return '';
            return base.href.replace(/\/?$/, '/') + encodeURIComponent(sid);
        } catch (e) {
            return '';
        }
    }

    // Best effort: a missing route / CORS failure disables further fetches; the trail keeps packet data.
    async function loadSubSession(step, sid) {
        const url = subSessionUrl(sid);
        if (!url) return;
        const turn = currentTurn;
        step.subSessionId = String(sid);
        for (let attempt = 0; attempt < 2; attempt++) {
            let sub = null;
            try {
                const res = await fetch(url, { redirect: 'error', headers: { Accept: 'application/json' } });
                const isJson = /json/i.test(res.headers.get('content-type') || '');
                if (!isJson) {
                    if (res.status === 404 || res.status === 405 || res.ok) subSessionRouteOk = false;
                    return;
                }
                if (!res.ok) return;
                sub = floParseSubSession(await res.json());
            } catch (e) {
                subSessionRouteOk = false;
                return;
            }
            if (sub) {
                applySubSession(turn, step, sub);
                return;
            }
            // The scout's events can land a moment after its result; retry once.
            await new Promise((resolve) => setTimeout(resolve, 1500));
        }
    }

    function applySubSession(turn, step, sub) {
        step.sub = sub;
        const citations = turn ? turn.citations : pendingCitations;
        const byUrl = new Map(sub.rows.map((r) => [r.url, r]));
        citations.forEach((c) => {
            if (!c || typeof c !== 'object') return;
            const r = byUrl.get(citationUrl(c));
            if (r && !c.source && r.source) {
                c.source = r.source;
                if (!c.publisher) c.publisher = r.publisher;
            }
        });
        // Scouts often drop URLs from their packets; then the tool's own results are the sources.
        const packetHasUrls = ((step.packet && step.packet.citations) || []).some((c) => c && floIsHttpUrl(c.url));
        if (!packetHasUrls && sub.rows.length) {
            const corpus = step.corpus && step.corpus !== 'other' ? step.corpus : '';
            addCitations(sub.rows.slice(0, 6).map((r) => ({
                url: r.url, title: r.title, source: r.source, publisher: r.publisher, corpus: corpus
            })), citations);
        }

        if (turn && turn.host) {
            renderResearchTrail(turn.host, turn.steps.slice(), { live: false });
            if (turn.citations.length) renderCitationsOnDiv(turn.host, turn.citations);
            if (turn.entry) {
                turn.entry.citations = cloneCitationsForHistory(turn.citations);
                saveChatsToStorage();
            }
        } else if (turn === currentTurn) {
            syncLiveResearchTrail();
            if (currentMessageDiv && pendingCitations.length > 0) {
                renderCitationsOnDiv(currentMessageDiv, pendingCitations);
            }
        }
    }

    function renderResearchTrail(messageDiv, steps, opts) {
        if (!window.FLO_UI || !window.FLO_UI.researchTrail || !messageDiv || !steps || !steps.length) return;
        const live = !!(opts && opts.live);
        const contentDiv = messageDiv.querySelector('.message-content') || messageDiv;
        let details = contentDiv.querySelector('.flo-research');
        const created = !details;
        if (!details) {
            details = document.createElement('details');
            details.className = 'flo-research';
            // Live trails start open so progress is visible; later user toggles are respected.
            details.open = live || !!window.FLO_UI.researchTrailDefaultOpen;
            const citations = contentDiv.querySelector('.citations-container');
            const toolPill = contentDiv.querySelector('#active-tool-status');
            if (citations) contentDiv.insertBefore(details, citations);
            else if (toolPill) contentDiv.insertBefore(details, toolPill);
            else contentDiv.appendChild(details);
        }
        const wasLive = details.classList.contains('flo-research-live');
        details.classList.toggle('flo-research-live', live);
        if (!created && wasLive && !live) {
            // Finalize: collapse to the configured default.
            details.open = !!window.FLO_UI.researchTrailDefaultOpen;
        }

        let summary = details.querySelector('.flo-research-summary');
        if (!summary) {
            summary = document.createElement('summary');
            summary.className = 'flo-research-summary';
            details.insertBefore(summary, details.firstChild);
        }
        summary.textContent = '';
        const label = document.createElement('span');
        label.className = 'flo-research-summary-label';
        const kinds = [];
        steps.forEach((s) => {
            const k = s.scout || '';
            if (k && !kinds.includes(k)) kinds.push(k);
        });
        if (live) {
            const active = steps.filter((s) => s.status === 'running').length;
            label.textContent = "Flo's agents";
            summary.appendChild(label);
            kinds.forEach((k) => {
                const chip = document.createElement('span');
                const key = String(k).toLowerCase().replace(/[^a-z]/g, '') || 'other';
                chip.className = `flo-research-scout flo-research-scout--${key}`;
                chip.textContent = k;
                summary.appendChild(chip);
            });
            const badge = document.createElement('span');
            badge.className = 'flo-research-live-badge';
            badge.textContent = active > 0 ? `● LIVE · ${active} active` : '● LIVE';
            summary.appendChild(badge);
        } else {
            const siteHosts = [];
            steps.forEach((s) => floSearchedHosts(s).forEach((h) => {
                if (!siteHosts.includes(h.host)) siteHosts.push(h.host);
            }));
            label.textContent = `Flo's agents · ${steps.length} step${steps.length === 1 ? '' : 's'}` +
                (siteHosts.length ? ` · ${siteHosts.length} site${siteHosts.length === 1 ? '' : 's'}` : '');
            summary.appendChild(label);
            kinds.forEach((k) => {
                const chip = document.createElement('span');
                const key = String(k).toLowerCase().replace(/[^a-z]/g, '') || 'other';
                chip.className = `flo-research-scout flo-research-scout--${key}`;
                chip.textContent = k;
                summary.appendChild(chip);
            });
        }

        let list = details.querySelector('.flo-research-list');
        if (!list) {
            list = document.createElement('ul');
            list.className = 'flo-research-list';
            details.appendChild(list);
        }
        list.textContent = '';
        steps.forEach((step) => {
            const li = document.createElement('li');
            li.className = `flo-research-step flo-research-step--${step.status || 'done'}`;
            // Cursor-like: spinner while running; action title; scout chip.
            const row = document.createElement('div');
            row.className = 'flo-research-step-main';
            if (step.status === 'running') {
                const spin = document.createElement('span');
                spin.className = 'flo-research-spinner';
                spin.setAttribute('aria-hidden', 'true');
                row.appendChild(spin);
            } else if (step.status === 'done') {
                const check = document.createElement('span');
                check.className = 'flo-research-check';
                check.setAttribute('aria-hidden', 'true');
                row.appendChild(check);
            }
            const title = document.createElement('span');
            title.className = 'flo-research-title';
            title.textContent = step.summary || step.tool || 'Working…';
            const chip = document.createElement('span');
            const scoutName = step.scout || 'Flo';
            const scoutKey = String(scoutName).toLowerCase().replace(/[^a-z]/g, '');
            chip.className = `flo-research-scout flo-research-scout--${scoutKey || 'other'}`;
            chip.textContent = scoutName;
            row.appendChild(title);
            row.appendChild(chip);
            li.appendChild(row);
            if (step.usage) li.appendChild(renderStageTokens(step.usage));
            const p = step.packet;
            const sub = step.sub;
            if (step.status === 'done' && sub && sub.tools && sub.tools.length) {
                li.appendChild(renderToolQueries(sub.tools));
            }
            const hosts = step.status === 'done' ? floSearchedHosts(step) : [];
            if (hosts.length) li.appendChild(renderSearchedSites(hosts, step));
            const trace = (sub && sub.trace && sub.trace.length) ? sub.trace : ((p && p.trace) || []);
            if (step.status === 'done' && trace.length) {
                li.appendChild(renderEngineTrace(trace, step));
            }
            if (step.status === 'done' && p && (p.query_used || (p.findings && p.findings.length))) {
                const pk = document.createElement('details');
                pk.className = 'flo-research-packet';
                // Live re-renders rebuild the list; remember the user's expand state.
                pk.open = !!step.packetOpen;
                pk.addEventListener('toggle', () => { step.packetOpen = pk.open; });
                const pkSum = document.createElement('summary');
                pkSum.textContent = 'Scout notes';
                pk.appendChild(pkSum);
                const addRow = (label, value) => {
                    if (!value) return;
                    const row = document.createElement('div');
                    row.className = 'flo-research-packet-row';
                    const k = document.createElement('strong');
                    k.textContent = label + ': ';
                    row.appendChild(k);
                    row.appendChild(document.createTextNode(value));
                    pk.appendChild(row);
                };
                addRow('Query', p.query_used);
                addRow('Corpus', p.corpus);
                addRow('Confidence', p.confidence);
                if (p.findings && p.findings.length) {
                    const ul = document.createElement('ul');
                    ul.className = 'flo-research-packet-findings';
                    p.findings.forEach((f) => {
                        const fi = document.createElement('li');
                        fi.textContent = f;
                        ul.appendChild(fi);
                    });
                    pk.appendChild(ul);
                }
                li.appendChild(pk);
            }
            list.appendChild(li);
        });
    }

    function renderStageTokens(usage) {
        const div = document.createElement('div');
        div.className = 'flo-research-tokens';
        div.textContent = `Tokens: ${floFormatCount(usage.prompt)} prompt · ` +
            `${floFormatCount(usage.completion)} completion · ${floFormatCount(usage.total)} total`;
        return div;
    }

    function renderToolQueries(tools) {
        const div = document.createElement('div');
        div.className = 'flo-research-queries';
        const k = document.createElement('span');
        k.className = 'flo-research-queries-label';
        k.textContent = 'Tool queries: ';
        div.appendChild(k);
        tools.forEach((t, i) => {
            if (i) div.appendChild(document.createTextNode(' · '));
            const name = document.createElement('code');
            name.textContent = t.name;
            div.appendChild(name);
            if (t.query) div.appendChild(document.createTextNode(` “${t.query}”`));
        });
        return div;
    }

    function renderSearchedSites(hosts, step) {
        const srow = document.createElement('div');
        srow.className = 'flo-research-sites';
        const lbl = document.createElement('span');
        lbl.className = 'flo-research-sites-label';
        lbl.textContent = `Sites searched (${hosts.length})`;
        srow.appendChild(lbl);
        const badge = (source, publisher) => {
            const label = floProvenanceLabel(source, publisher);
            if (!label) return null;
            const b = document.createElement('span');
            b.className = `citation-prov citation-prov--${floProvenanceKey(source)}`;
            b.textContent = label;
            return b;
        };
        const makeLink = (url, text, cls, prov) => {
            const a = document.createElement('a');
            a.href = url;
            a.target = '_blank';
            a.rel = 'noopener noreferrer';
            if (cls) a.className = cls;
            a.appendChild(document.createTextNode(text));
            const b = prov && badge(prov.source, prov.publisher);
            if (b) a.appendChild(b);
            a.title = prov && prov.source ? `${floProvenanceLabel(prov.source, prov.publisher)} · ${url}` : url;
            return a;
        };
        hosts.forEach((h) => {
            // One badge on the chip when every URL of the host carries the same provenance.
            const first = h.urls[0];
            const uniform = first.source && h.urls.every((u) => u.source === first.source && u.publisher === first.publisher);
            const hostProv = uniform ? first : null;
            const provClass = hostProv ? ` flo-site--${floProvenanceKey(hostProv.source)}` : '';
            if (h.urls.length === 1) {
                srow.appendChild(makeLink(first.url, h.host, 'flo-site' + provClass, hostProv));
                return;
            }
            const d = document.createElement('details');
            d.className = 'flo-site flo-site--multi' + provClass;
            if (!step.openHosts) step.openHosts = [];
            d.open = step.openHosts.includes(h.host);
            d.addEventListener('toggle', () => {
                step.openHosts = step.openHosts.filter((x) => x !== h.host);
                if (d.open) step.openHosts.push(h.host);
            });
            const s = document.createElement('summary');
            s.appendChild(document.createTextNode(`${h.host} · ${h.urls.length}`));
            const hb = hostProv && badge(hostProv.source, hostProv.publisher);
            if (hb) s.appendChild(hb);
            d.appendChild(s);
            const ul = document.createElement('ul');
            ul.className = 'flo-site-urls';
            h.urls.forEach((u) => {
                const li = document.createElement('li');
                li.appendChild(makeLink(u.url, u.url.replace(/^https?:\/\/[^/]+/i, '') || '/', '', hostProv ? null : u));
                ul.appendChild(li);
            });
            d.appendChild(ul);
            srow.appendChild(d);
        });
        return srow;
    }

    function renderEngineTrace(trace, step) {
        const union = (key) => {
            const out = [];
            trace.forEach((t) => (t[key] || []).forEach((n) => { if (!out.includes(n)) out.push(n); }));
            return out;
        };
        const hit = union('engines_hit');
        const unresponsive = union('unresponsive');
        const withCounts = trace.filter((t) => t.raw != null || t.kept != null);
        const parts = [];
        if (hit.length || unresponsive.length) parts.push(`${hit.length} answered`);
        if (unresponsive.length) parts.push(`${unresponsive.length} unresponsive`);
        if (withCounts.length) {
            const raw = withCounts.reduce((n, t) => n + (t.raw || 0), 0);
            const kept = withCounts.reduce((n, t) => n + (t.kept || 0), 0);
            parts.push(`${floFormatCount(raw)} → ${floFormatCount(kept)} kept`);
        }

        const d = document.createElement('details');
        d.className = 'flo-research-packet flo-research-engines';
        d.open = !!step.enginesOpen;
        d.addEventListener('toggle', () => { step.enginesOpen = d.open; });
        const sum = document.createElement('summary');
        sum.textContent = ['Engines'].concat(parts).join(' · ');
        d.appendChild(sum);
        const addRow = (parent, label, value) => {
            if (!value) return;
            const row = document.createElement('div');
            row.className = 'flo-research-packet-row';
            const k = document.createElement('strong');
            k.textContent = label + ': ';
            row.appendChild(k);
            row.appendChild(document.createTextNode(value));
            parent.appendChild(row);
        };
        trace.forEach((t, i) => {
            let parent = d;
            if (trace.length > 1) {
                parent = document.createElement('div');
                parent.className = 'flo-research-engines-round';
                const h = document.createElement('div');
                h.className = 'flo-research-engines-round-title';
                h.textContent = `Round ${i + 1}`;
                parent.appendChild(h);
                d.appendChild(parent);
            }
            addRow(parent, 'Query', t.query);
            addRow(parent, 'Engines', t.engines.join(', '));
            addRow(parent, 'Answered', t.engines_hit.join(', '));
            addRow(parent, 'Unresponsive', t.unresponsive.join(', '));
            if (t.raw != null || t.kept != null) {
                addRow(parent, 'Results', `${t.raw != null ? floFormatCount(t.raw) : '?'} raw → ` +
                    `${t.kept != null ? floFormatCount(t.kept) : '?'} kept`);
            }
            addRow(parent, 'Dropped', t.dropped.map(([rule, n]) => `${rule}: ${n}`).join(', '));
        });
        return d;
    }

    function resetTurnExtras() {
        pendingThinking = [];
        thinkingSegmentOpen = false;
        pendingArtifactThoughts = [];
        pendingOrchUsage = null;
        lastOrchUsageKey = '';
        pendingStageUsageKeys = [];
    }

    function recordOrchUsage(raw) {
        const u = floUsageFrom(raw);
        if (!u) return;
        const key = `${u.prompt}|${u.completion}|${u.total}`;
        if (key === lastOrchUsageKey || pendingStageUsageKeys.includes(key)) return;
        lastOrchUsageKey = key;
        if (!pendingOrchUsage) pendingOrchUsage = { prompt: 0, completion: 0, total: 0, calls: 0 };
        pendingOrchUsage.prompt += u.prompt;
        pendingOrchUsage.completion += u.completion;
        pendingOrchUsage.total += u.total;
        pendingOrchUsage.calls += 1;
    }

    const FLO_THINKING_MAX_CHARS = 20000;

    function currentThinkingText() {
        let text = pendingThinking.filter(Boolean).join('\n\n');
        if (!text && pendingArtifactThoughts.length) text = pendingArtifactThoughts.join('\n\n');
        return text.slice(0, FLO_THINKING_MAX_CHARS);
    }

    // Partial chunks extend the open segment; the non-partial event that follows repeats the
    // whole thought, so it replaces that segment instead of duplicating it.
    function appendThought(text, isPartial) {
        if (isPartial) {
            if (!thinkingSegmentOpen) {
                pendingThinking.push('');
                thinkingSegmentOpen = true;
            }
            pendingThinking[pendingThinking.length - 1] += text;
        } else if (thinkingSegmentOpen) {
            pendingThinking[pendingThinking.length - 1] = text;
            thinkingSegmentOpen = false;
        } else {
            pendingThinking.push(text);
        }
        renderThinkingPanel(getLiveTrailHost(), currentThinkingText(), true);
        scrollToBottom();
    }

    function renderThinkingPanel(messageDiv, text, live) {
        if (!messageDiv || !text) return;
        const contentDiv = messageDiv.querySelector('.message-content') || messageDiv;
        let d = contentDiv.querySelector('.flo-thinking');
        if (!d) {
            d = document.createElement('details');
            d.className = 'flo-thinking';
            const s = document.createElement('summary');
            s.className = 'flo-thinking-summary';
            d.appendChild(s);
            const body = document.createElement('div');
            body.className = 'flo-thinking-body';
            d.appendChild(body);
            contentDiv.insertBefore(d, contentDiv.firstChild);
            if (live) d.open = true;
        }
        d.classList.toggle('flo-thinking-live', !!live);
        d.querySelector('.flo-thinking-summary').textContent = live ? 'Thinking…' : 'Thinking';
        d.querySelector('.flo-thinking-body').textContent = text;
    }

    function renderTokenPanel(messageDiv, steps, orch) {
        if (!floDebugEnabled() || !messageDiv) return;
        const zero = { prompt: 0, completion: 0, total: 0 };
        const add = (a, r) => ({
            prompt: a.prompt + (r.prompt || 0),
            completion: a.completion + (r.completion || 0),
            total: a.total + (r.total || 0)
        });
        const stages = [];
        (steps || []).forEach((s) => {
            if (!s || !s.usage) return;
            const base = s.scout || s.tool || 'Stage';
            const n = stages.filter((x) => x.base === base).length;
            stages.push(Object.assign({ base: base, label: n ? `${base} #${n + 1}` : base }, s.usage));
        });
        if (!stages.length && !orch) return;
        const rows = stages.map((s) => ({ label: s.label, u: s }));
        if (orch) {
            rows.push({ label: `Orchestrator (${orch.calls || 0} call${orch.calls === 1 ? '' : 's'})`, u: orch });
        }
        const grand = rows.reduce((a, r) => add(a, r.u), zero);

        const contentDiv = messageDiv.querySelector('.message-content') || messageDiv;
        const old = contentDiv.querySelector('.flo-debug');
        if (old) old.remove();
        const d = document.createElement('details');
        d.className = 'flo-debug';
        const s = document.createElement('summary');
        s.textContent = `Debug / tokens · ${floFormatCount(grand.total)} total`;
        d.appendChild(s);
        const table = document.createElement('table');
        const head = table.insertRow();
        ['Stage', 'Prompt', 'Completion', 'Total'].forEach((h) => {
            const th = document.createElement('th');
            th.textContent = h;
            head.appendChild(th);
        });
        rows.concat([{ label: 'Grand total', u: grand, total: true }]).forEach((r) => {
            const tr = table.insertRow();
            if (r.total) tr.className = 'flo-debug-total';
            [r.label, floFormatCount(r.u.prompt), floFormatCount(r.u.completion), floFormatCount(r.u.total)]
                .forEach((v) => { tr.insertCell().textContent = v; });
        });
        d.appendChild(table);
        contentDiv.appendChild(d);
    }

    // End the live research trail (stop, error, or normal completion): running steps become done,
    // the trail re-renders non-live (no "● LIVE" badge) and the live class is removed.
    function finalizeLiveResearchTrail() {
        pendingResearchSteps.forEach((s) => {
            if (s.status === 'running') {
                s.status = 'done';
                s.summary = floStatusForTool(s.tool);
            }
        });
        const host = getLiveTrailHost();
        if (host && pendingResearchSteps.length > 0) {
            renderResearchTrail(host, pendingResearchSteps.slice(), { live: false });
            const trail = host.querySelector('.flo-research');
            if (trail) trail.classList.remove('flo-research-live');
        }
    }

    function finalizeAssistantTurn(messagesHistory) {
        removeToolStatus();
        // Anything still "running" at end of turn is finished from the user's point of view.
        finalizeLiveResearchTrail();
        if (currentMessageDiv && pendingCitations.length > 0) {
            renderCitationsOnDiv(currentMessageDiv, pendingCitations);
        }
        const thinkingText = currentThinkingText();
        if (currentMessageDiv) {
            renderThinkingPanel(currentMessageDiv, thinkingText, false);
            renderTokenPanel(currentMessageDiv, pendingResearchSteps, pendingOrchUsage);
        }

        const rawContent = currentMessageContent.trim();
        if (rawContent) {
            const historyEntry = {
                role: 'assistant',
                content: rawContent,
                // One trace per user message in this chat's session.
                turn: messagesHistory.filter(m => m.role === 'user').length - 1
            };
            if (pendingCitations.length > 0) {
                historyEntry.citations = cloneCitationsForHistory(pendingCitations);
            }
            if (pendingResearchSteps.length > 0) {
                historyEntry.researchSteps = pendingResearchSteps.slice();
            }
            if (thinkingText) historyEntry.thinking = thinkingText;
            if (pendingOrchUsage) historyEntry.usage = { orchestrator: Object.assign({}, pendingOrchUsage) };
            messagesHistory.push(historyEntry);
            attachFeedback(currentMessageDiv, historyEntry.turn, historyEntry);
            if (currentTurn) currentTurn.entry = historyEntry;
        }
        if (currentTurn) currentTurn.host = currentMessageDiv || null;
        currentTurn = null;

        currentMessageDiv = null;
        currentMessageContent = '';
        pendingCitations = [];
        pendingResearchSteps = [];
        resetTurnExtras();
        autoSaveCurrentChat();
        removeTypingIndicator();
        setStopButtonState(false);
        isTyping = false;
    }

    function handleAPIResponse(response) {
        // Handle different response types
        if (response.type === 'system') {
            return;
        }

        if (response.type === 'citations') {
            addCitations(response.citations);
            return;
        }

        if (response.type === 'content') {
            if (!isTyping) return; // Drop trailing content if user clicked stop

            // Remove any inline tool status pill as soon as real text streams
            removeToolStatus();

            if (!currentMessageDiv) {
                if (!chatMessages) {
                    console.error('Cannot display message: chat messages container not found');
                    return;
                }

                // Create new message div for the first token
                currentMessageDiv = document.createElement('div');
                currentMessageDiv.className = 'message bot-message';

                const avatarContainer = document.createElement('div');
                avatarContainer.className = 'flo-avatar-container';
                avatarContainer.innerHTML = '<img src="https://cdn.jsdelivr.net/gh/kubeflow/docs-agent@main/assets/flo_avatar.png" class="flo-avatar-img" alt="Flo" />';

                const contentDiv = document.createElement('div');
                contentDiv.className = 'message-content';

                const paragraph = document.createElement('p');
                currentMessageDiv.appendChild(avatarContainer);
                currentMessageDiv.appendChild(contentDiv);
                contentDiv.appendChild(paragraph);

                chatMessages.appendChild(currentMessageDiv);
                removeTypingIndicator();
                // Carry the live research trail from the typing indicator into the bubble.
                if (pendingResearchSteps.length > 0) {
                    renderResearchTrail(currentMessageDiv, pendingResearchSteps.slice(), { live: true });
                }
                renderThinkingPanel(currentMessageDiv, currentThinkingText(), true);
            }

            // Append new content
            currentMessageContent += response.content;
            const paragraph = currentMessageDiv.querySelector('p');

            const formattedText = formatChatMarkdown(currentMessageContent, true);
            paragraph.innerHTML = formattedText;

            // Apply syntax highlighting to any new code blocks
            if (window.Prism) {
                const codeBlocks = currentMessageDiv.querySelectorAll('pre code');
                codeBlocks.forEach(block => {
                    if (!block.classList.contains('prism-highlighted')) {
                        block.classList.add('prism-highlighted');
                        window.Prism.highlightElement(block);
                    }
                });
            }

            scrollToBottom();
        }

        // Handle end of message or errors
        if (response.type === 'end') {
            // Store the complete bot response in conversation history
            if (currentMessageContent.trim()) {
                messagesHistory.push({
                    role: 'assistant',
                    content: currentMessageContent.trim()
                });
            }
            currentMessageDiv = null;
            currentMessageContent = '';
            autoSaveCurrentChat();
        } else if (response.type === 'error') {
            removeTypingIndicator();
            addMessage('Error: ' + response.content, 'bot');
            currentMessageDiv = null;
            currentMessageContent = '';
        }
    }

    // Load chats from storage and initialize
    loadChatsFromStorage();

    // Load theme state
    if (localStorage.getItem('chatbot_dark_theme') === 'enabled') {
        if (chatbotContainer) chatbotContainer.classList.add('dark-theme');
    }

    // Add welcome message
    addWelcomeMessage();

    // Initialize API connection
    initializeAPI();

    // Icons for maximize and restore view modes
    const maxIcon = '<svg viewBox="0 0 24 24"><path d="M7 14H5v5h5v-2H7v-3zm-2-4h2V7h3V5H5v5zm12 7h-3v2h5v-5h-2v3zM14 5v2h3v3h2V5h-5z"/></svg>';
    const restoreIcon = '<svg viewBox="0 0 24 24"><path d="M5 16h3v3h2v-5H5v2zm3-8H5v2h5V5H8v3zm6 11h2v-3h3v-2h-5v5zm2-11V5h-2v5h5V8h-3z"/></svg>';

    function expandChatbot() {
        if (!chatbotContainer || !expandBtn) return;
        chatbotContainer.classList.add('expanded');
        if (chatbotBackdrop) chatbotBackdrop.style.display = 'block';
        expandBtn.innerHTML = restoreIcon;
        scrollToBottom();
    }

    function restoreChatbot() {
        if (!chatbotContainer || !expandBtn) return;
        chatbotContainer.classList.remove('expanded');
        if (chatbotBackdrop) chatbotBackdrop.style.display = 'none';
        expandBtn.innerHTML = maxIcon;
        scrollToBottom();
    }

    // Toggle options dropdown
    if (optionsBtn && optionsDropdown) {
        optionsBtn.addEventListener('click', function (e) {
            e.stopPropagation();
            optionsDropdown.classList.toggle('show');
        });
    }

    // Options dropdown actions
    const optExportTranscript = document.getElementById('opt-export-transcript');
    const optNewChat = document.getElementById('opt-new-chat');
    const optClearThread = document.getElementById('opt-clear-thread');

    if (optExportTranscript) {
        optExportTranscript.addEventListener('click', function (e) {
            e.stopPropagation();
            if (optionsDropdown) optionsDropdown.classList.remove('show');

            if (messagesHistory.length === 0) {
                alert("No messages to export.");
                return;
            }

            let transcriptText = "Kube Flow AI Companion - Chat Transcript\n";
            transcriptText += "========================================\n\n";

            messagesHistory.forEach(msg => {
                const role = msg.role === 'user' ? 'User' : 'Flo';
                transcriptText += `[${role}]: ${msg.content}\n\n`;
            });

            const blob = new Blob([transcriptText], { type: 'text/plain' });
            const a = document.createElement('a');
            a.href = URL.createObjectURL(blob);
            a.download = `flo_chat_transcript_${new Date().toISOString().slice(0, 10)}.txt`;
            document.body.appendChild(a);
            a.click();
            document.body.removeChild(a);
        });
    }

    if (optNewChat) {
        optNewChat.addEventListener('click', function (e) {
            e.stopPropagation();
            if (optionsDropdown) optionsDropdown.classList.remove('show');
            startNewChat();
        });
    }

    if (optClearThread) {
        optClearThread.addEventListener('click', function (e) {
            e.stopPropagation();
            if (optionsDropdown) optionsDropdown.classList.remove('show');
            if (confirm('Clear this chat session?')) {
                startNewChat();
            }
        });
    }


    // Expand Button
    if (expandBtn) {
        expandBtn.addEventListener('click', function (e) {
            e.stopPropagation();
            if (chatbotContainer.classList.contains('expanded')) {
                restoreChatbot();
            } else {
                expandChatbot();
            }
        });
    }

    // Close options dropdown on clicking outside
    document.addEventListener('click', function (e) {
        if (optionsDropdown && optionsDropdown.classList.contains('show')) {
            if (!optionsBtn.contains(e.target) && !optionsDropdown.contains(e.target)) {
                optionsDropdown.classList.remove('show');
            }
        }
    });



    // Event Listeners
    sendButton.addEventListener('click', function () {
        if (isTyping) {
            stopGeneration();
        } else {
            handleSendMessage();
        }
    });
    userInput.addEventListener('keypress', function (e) {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            if (!isTyping) {
                handleSendMessage();
            }
        }
    });

    // Auto-resize textarea
    userInput.addEventListener('input', function () {
        this.style.height = 'auto';
        this.style.height = Math.min(this.scrollHeight, 120) + 'px';
    });

    function openChatbot(e) {
        console.log("Flo toggle clicked!");
        if (e) e.preventDefault();
        chatbotContainer.style.display = 'flex';
        // Show backdrop only in expanded mode
        if (chatbotContainer.classList.contains('expanded')) {
            if (chatbotBackdrop) chatbotBackdrop.style.display = 'block';
        } else {
            if (chatbotBackdrop) chatbotBackdrop.style.display = 'none';
        }
        chatbotToggle.style.display = 'none'; // Hide the floating video toggle
        document.body.classList.add('chatbot-open'); // Prevent body scroll
        userInput.focus();
    }

    chatbotToggle.addEventListener('click', openChatbot);

    // Explicitly bind to the video in case clicks don't bubble
    const toggleVideo = chatbotToggle.querySelector('video');
    if (toggleVideo) {
        toggleVideo.addEventListener('click', function (e) {
            e.stopPropagation();
            openChatbot(e);
        });
    }

    toggleButton.addEventListener('click', function () {
        chatbotContainer.style.display = 'none';
        if (chatbotBackdrop) chatbotBackdrop.style.display = 'none';
        chatbotToggle.style.display = 'flex'; // Show the floating video toggle
        document.body.classList.remove('chatbot-open'); // Restore body scroll
    });

    chatbotBackdrop.addEventListener('click', function () {
        chatbotContainer.style.display = 'none';
        if (chatbotBackdrop) chatbotBackdrop.style.display = 'none';
        chatbotToggle.style.display = 'flex'; // Show the floating video toggle
        document.body.classList.remove('chatbot-open'); // Restore body scroll
    });

    // Persona Switch Logic
    function selectPersona(persona) {
        if (persona !== 'docs' && persona !== 'debug' && persona !== 'research') return;
        if (currentPersona === persona) return;

        currentPersona = persona;
        localStorage.setItem('chatbot_current_persona', persona);

        // Update pill-based selector active state
        [personaOptionDocs, personaOptionDebug, personaOptionResearch].forEach(el => {
            if (!el) return;
            const isActive = el.id === `persona-${persona}`;
            el.classList.toggle('active', isActive);
            const check = el.querySelector('.persona-pill-check');
            if (check) check.classList.toggle('visible', isActive);
        });

        // Swap mascot video source
        const mascotVid = document.getElementById('mascot-persona-video');
        if (mascotVid) {
            mascotVid.src = persona === 'debug' ? 'https://cdn.jsdelivr.net/gh/kubeflow/docs-agent@main/assets/flo_debugger.webm' : 'https://cdn.jsdelivr.net/gh/kubeflow/docs-agent@main/assets/flo.webm';
            mascotVid.dataset.persona = persona;
            mascotVid.load();
            mascotVid.play().catch(() => { });
        }

        // Swap launcher video source too
        const toggleVid = chatbotToggle ? chatbotToggle.querySelector('video') : null;
        if (toggleVid) {
            toggleVid.src = persona === 'debug' ? 'https://cdn.jsdelivr.net/gh/kubeflow/docs-agent@main/assets/flo_debugger.webm' : 'https://cdn.jsdelivr.net/gh/kubeflow/docs-agent@main/assets/flo.webm';
            toggleVid.load();
            toggleVid.play().catch(() => { });
        }

        // Swap mascot label badge
        const mascotLbl = document.getElementById('mascot-persona-label');
        if (mascotLbl) {
            mascotLbl.innerHTML = persona === 'debug'
                ? `<span class="mascot-badge debug-badge"><svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z"/></svg> Flo Debugger</span>`
                : persona === 'research'
                ? `<span class="mascot-badge research-badge"><svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg> Flo Research</span>`
                : `<span class="mascot-badge docs-badge"><svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/><path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/></svg> Flo AI Companion</span>`;
        }

        updateThinkToggle();

        // Start fresh session for the new persona
        startNewChat();
        console.log(`Persona switched to: ${persona}`);
    }

    function updateThinkToggle() {
        const on = !!thinkingEnabled;
        if (thinkToggle) {
            thinkToggle.classList.toggle('active', on);
            thinkToggle.setAttribute('aria-checked', String(on));
            thinkToggle.title = on
                ? 'Think deeper (on) · more careful, slower'
                : 'Think deeper (off) · more careful, slower';
        }
    }

    function updateWebToggle() {
        const on = !!webPreferred;
        if (webToggle) {
            webToggle.classList.toggle('active', on);
            webToggle.setAttribute('aria-checked', String(on));
            webToggle.title = on
                ? 'Web mandated · live web search for this chat'
                : 'Mandate live web search (off) · only when you need fresh pages from the web';
        }
        if (userInput) {
            userInput.placeholder = on ? 'Ask with live web…' : 'Message Flo...';
        }
    }

    // Kagent sessions are per agent, so switching modes starts a new chat.
    function toggleThinking() {
        thinkingEnabled = !thinkingEnabled;
        updateThinkToggle();
        startNewChat();
        console.log(`Thinking ${thinkingEnabled ? 'on' : 'off'}`);
    }

    function toggleWebPreferred() {
        webPreferred = !webPreferred;
        updateWebToggle();
        // Web chip uses the Research orch (flo-research) — new session when leaving docs/debug.
        currentContextId = generateUUID();
        console.log(`Web preferred ${webPreferred ? 'on' : 'off'}`);
    }

    if (thinkToggle) {
        thinkToggle.addEventListener('click', toggleThinking);
    }
    if (webToggle) {
        webToggle.addEventListener('click', toggleWebPreferred);
    }
    updateThinkToggle();
    updateWebToggle();

    if (personaOptionDocs) {
        personaOptionDocs.addEventListener('click', function () {
            selectPersona('docs');
        });
    }

    if (personaOptionDebug) {
        personaOptionDebug.addEventListener('click', function () {
            selectPersona('debug');
        });
    }

    if (personaOptionResearch) {
        personaOptionResearch.addEventListener('click', function () {
            selectPersona('research');
        });
    }

    // New chat button event listener
    sidebarNewChat.addEventListener('click', function () {
        console.log('Sidebar new chat clicked');
        startNewChat();
    });

    // Sidebar expand button event listener
    sidebarExpand.addEventListener('click', function () {
        console.log('Sidebar expand clicked');
        toggleSidebar();
    });

    // Click outside sidebar to close
    document.addEventListener('click', function (e) {
        const sidebar = document.getElementById('chat-sidebar');
        const sidebarStrip = document.getElementById('sidebar-strip');
        const expandBtn = document.getElementById('sidebar-expand');

        if (sidebar && !sidebar.classList.contains('collapsed')) {
            // Check if click is outside sidebar and sidebar strip
            if (!sidebar.contains(e.target) && !sidebarStrip.contains(e.target) && e.target !== expandBtn) {
                closeSidebar();
            }
        }
    });

    // Auto-save on page unload
    window.addEventListener('beforeunload', function () {
        autoSaveCurrentChat();
    });

    // Auto-save every 30 seconds
    setInterval(autoSaveCurrentChat, 30000);

    function formatMarkdown(text, isStreaming = false) {
        return formatChatMarkdown(text, isStreaming);
    }

    function handleSendMessage() {
        const message = userInput.value.trim();
        if (!message || isTyping) return;
        removeSuggestions();

        // Add user message to history / UI as typed (no hidden prompt pollution).
        messagesHistory.push({
            role: 'user',
            content: message
        });
        addMessage(message, 'user');
        userInput.value = '';
        userInput.style.height = 'auto';

        // Web chip = hard mandate. Research alone stays docs-first for "what is…".
        const apiMessage = webPreferred
            ? `${message}\n\n[WEB_MANDATE] Use flo-web-worker first on allowlisted live web, then answer.`
            : message;

        showTypingIndicator();

        if (isConnected) {
            sendMessageToAPI(apiMessage, messagesHistory);
        } else {
            console.error('API not connected');
            removeTypingIndicator();
            addMessage('Unable to connect to the server. Please try again later.', 'bot');
        }

        autoSaveCurrentChat();
    }

    function addMessage(text, sender, citations = [], researchSteps = [], extras = {}) {
        if (!chatMessages) {
            console.error('Cannot add message: chat messages container not found');
            return;
        }

        const messageDiv = document.createElement('div');
        messageDiv.className = `message ${sender}-message`;

        if (sender === 'bot') {
            const avatarContainer = document.createElement('div');
            avatarContainer.className = 'flo-avatar-container';
            avatarContainer.innerHTML = '<img src="https://cdn.jsdelivr.net/gh/kubeflow/docs-agent@main/assets/flo_avatar.png" class="flo-avatar-img" alt="Flo" />';
            messageDiv.appendChild(avatarContainer);
        }

        const contentDiv = document.createElement('div');
        contentDiv.className = 'message-content';

        const paragraph = document.createElement('p');

        // Format the text based on sender
        if (sender === 'bot') {
            paragraph.innerHTML = formatChatMarkdown(text);

            // Apply syntax highlighting after DOM insertion
            setTimeout(() => {
                if (window.Prism) {
                    const codeBlocks = paragraph.querySelectorAll('pre code');
                    codeBlocks.forEach(block => {
                        if (!block.classList.contains('prism-highlighted')) {
                            block.classList.add('prism-highlighted');
                            window.Prism.highlightElement(block);
                        }
                    });
                }
            }, 10);
        } else {
            paragraph.textContent = text;
        }

        contentDiv.appendChild(paragraph);
        messageDiv.appendChild(contentDiv);

        chatMessages.appendChild(messageDiv);

        if (sender === 'bot' && researchSteps && researchSteps.length > 0) {
            renderResearchTrail(messageDiv, researchSteps);
        }
        if (sender === 'bot' && citations && citations.length > 0) {
            renderCitationsOnDiv(messageDiv, citations);
        }
        if (sender === 'bot' && extras) {
            if (extras.thinking) renderThinkingPanel(messageDiv, String(extras.thinking), false);
            renderTokenPanel(messageDiv, researchSteps, extras.usage && extras.usage.orchestrator);
        }

        scrollToBottom();
        return messageDiv;
    }

    function formatCitationInfo(citation) {
        let url = '';
        let rawFile = '';
        let title = '';
        let span = '';

        if (typeof citation === 'string') {
            url = citation;
        } else if (citation && typeof citation === 'object') {
            url = citation.url || citation.link || citation.href || '';
            rawFile = citation.file_path || citation.file || citation.filepath || '';
            title = citation.title || citation.section || '';
            span = citation.span || citation.snippet || '';
        }

        if (!url && !rawFile) return null;

        // Friendly title calculation
        if (!title) {
            if (rawFile) {
                // e.g. "content/en/docs/components/katib/user-guides/hp-tuning/configure-algorithm.md"
                const cleanPath = rawFile.replace(/^content\/[a-z]{2}\/docs\//, '').replace(/\.md$/, '');
                const segments = cleanPath.split('/').filter(Boolean);
                title = segments.map(s => s.replace(/[-_]/g, ' ').replace(/\b\w/g, c => c.toUpperCase())).join(' › ');
            } else if (url) {
                try {
                    const u = new URL(url);
                    const pathParts = u.pathname.replace(/^\/docs\//, '').replace(/\/$/, '').split('/').filter(Boolean);
                    if (pathParts.length > 0) {
                        title = pathParts.map(s => s.replace(/[-_]/g, ' ').replace(/\b\w/g, c => c.toUpperCase())).join(' › ');
                    } else {
                        title = u.hostname;
                    }
                } catch (e) {
                    title = url.replace(/^https?:\/\//, '');
                }
            }
        }

        // Domain / breadcrumb
        let domain = 'Kubeflow Documentation';
        try {
            if (url) {
                const u = new URL(url);
                domain = u.hostname.replace(/^www\./, '');
            }
        } catch (e) {}

        // Prefer scout-declared corpus (web/issues/code) over URL heuristics —
        // kubeflow.org hits from the web scout should stay WEB, not flip to DOCS.
        const declared = String(
            (typeof citation === 'object' && (citation.corpus || citation.source || citation.source_type)) || ''
        ).toLowerCase();
        const declaredOk = ['docs', 'issues', 'code', 'web'].includes(declared);
        const corpus = declaredOk ? declared : floCorpusForUrl(url);
        const subtitle = domain;

        return {
            url: url || '#',
            title: title || 'Kubeflow Documentation',
            domain: domain,
            subtitle: subtitle,
            corpus: corpus,
            span: span,
            provenance: (typeof citation === 'object' && citation && citation.source) || '',
            publisher: (typeof citation === 'object' && citation && citation.publisher) || ''
        };
    }

    function addCitations(citations, target) {
        if (!citations || citations.length === 0) return;
        const list = target || pendingCitations;

        // Add unique citations to pendingCitations buffer (mounted upon turn completion)
        citations.forEach(c => {
            if (!c) return;
            const url = typeof c === 'string' ? c : (c.url || c.link || c.href || '');
            // Scout packets may cite file_path without url — still keep if path exists
            const filePath = typeof c === 'object' ? (c.file_path || c.file || c.filepath || '') : '';
            if (!url && !filePath) return;

            const alreadyExists = list.some(existing => {
                const existingUrl = typeof existing === 'string' ? existing : (existing.url || existing.link || existing.href || '');
                const existingPath = typeof existing === 'object' ? (existing.file_path || existing.file || existing.filepath || '') : '';
                if (url && existingUrl) return existingUrl === url;
                if (filePath && existingPath) return existingPath === filePath;
                return false;
            });

            if (!alreadyExists) {
                list.push(c);
            }
        });
    }

    function renderCitationsOnDiv(botMessageDiv, citations) {
        if (!botMessageDiv || !citations || citations.length === 0) return;

        const messageContent = botMessageDiv.querySelector('.message-content');
        if (!messageContent) return;

        // Replace any existing citations container in place (late sub-session merges re-render it).
        const existingCitations = messageContent.querySelector('.citations-container');
        const anchor = existingCitations ? existingCitations.nextSibling : messageContent.querySelector('.flo-debug');
        if (existingCitations) {
            existingCitations.remove();
        }

        const validCitations = citations
            .map(formatCitationInfo)
            .filter((info) => info && floIsSourceUrl(info.url));

        if (validCitations.length === 0) {
            return;
        }

        const citationsDiv = document.createElement('div');
        citationsDiv.className = 'citations-container';

        // Header
        const citationsHeader = document.createElement('div');
        citationsHeader.className = 'citations-header';

        const headerLeft = document.createElement('div');
        headerLeft.className = 'citations-header-left';
        headerLeft.innerHTML = `
            <div class="citations-icon-badge">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"></path>
                    <path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"></path>
                </svg>
            </div>
            <span class="citations-title">Sources &amp; References</span>
            <span class="citations-count-pill">${validCitations.length}</span>
        `;

        const citationsToggle = document.createElement('span');
        citationsToggle.className = 'citations-toggle expanded';
        citationsToggle.innerHTML = `
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
                <polyline points="6 9 12 15 18 9"></polyline>
            </svg>
        `;

        citationsHeader.appendChild(headerLeft);
        citationsHeader.appendChild(citationsToggle);

        // Content
        const citationsContent = document.createElement('div');
        citationsContent.className = 'citations-content expanded';

        const citationsGrid = document.createElement('div');
        citationsGrid.className = 'citations-grid';

        validCitations.forEach((info, index) => {
            const link = document.createElement('a');
            link.className = 'citation-pill';
            link.style.setProperty('--i', index);
            link.href = info.url;
            link.target = '_blank';
            link.rel = 'noopener noreferrer';

            const provLabel = floProvenanceLabel(info.provenance, info.publisher);
            const provBadge = provLabel
                ? `<span class="citation-prov citation-prov--${floProvenanceKey(info.provenance)}">${escapeHtml(provLabel)}</span> `
                : '';
            link.innerHTML = `
                <div class="citation-pill-left">
                    <div class="citation-doc-icon">
                        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                            <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>
                            <polyline points="14 2 14 8 20 8"></polyline>
                            <line x1="16" y1="13" x2="8" y2="13"></line>
                            <line x1="16" y1="17" x2="8" y2="17"></line>
                            <polyline points="10 9 9 9 8 9"></polyline>
                        </svg>
                    </div>
                    <div class="citation-pill-text">
                        <span class="citation-pill-title"><span class="citation-corpus citation-corpus--${info.corpus}">${escapeHtml(floCorpusLabel(info.corpus))}</span> ${provBadge}${escapeHtml(info.title)}</span>
                        <span class="citation-pill-sub">${escapeHtml(info.subtitle || info.domain)}</span>
                    </div>
                </div>
                <span class="citation-external-icon">
                    <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
                        <line x1="7" y1="17" x2="17" y2="7"></line>
                        <polyline points="7 7 17 7 17 17"></polyline>
                    </svg>
                </span>
            `;

            citationsGrid.appendChild(link);
        });

        citationsContent.appendChild(citationsGrid);

        // Accordion Toggle
        citationsHeader.addEventListener('click', function () {
            const isExpanded = citationsContent.classList.contains('expanded');
            if (isExpanded) {
                citationsContent.classList.remove('expanded');
                citationsToggle.classList.remove('expanded');
            } else {
                citationsContent.classList.add('expanded');
                citationsToggle.classList.add('expanded');
            }
            scrollToBottom();
        });

        citationsDiv.appendChild(citationsHeader);
        citationsDiv.appendChild(citationsContent);
        if (anchor && anchor.parentNode === messageContent) messageContent.insertBefore(citationsDiv, anchor);
        else messageContent.appendChild(citationsDiv);

        scrollToBottom();
    }

    function showTypingIndicator() {
        if (isTyping || !chatMessages) return;

        isTyping = true;

        const typingDiv = document.createElement('div');
        typingDiv.id = 'typing-indicator';
        typingDiv.className = 'message bot-message typing-indicator';

        const avatarContainer = document.createElement('div');
        avatarContainer.className = 'flo-avatar-container';
        avatarContainer.innerHTML = '<img src="https://cdn.jsdelivr.net/gh/kubeflow/docs-agent@main/assets/flo_avatar.png" class="flo-avatar-img" alt="Flo" />';

        const contentDiv = document.createElement('div');
        contentDiv.className = 'message-content';

        const typingAnimation = document.createElement('div');
        typingAnimation.className = 'typing-animation';
        typingAnimation.innerHTML = '<video class="flo-loader-icon" src="https://cdn.jsdelivr.net/gh/kubeflow/docs-agent@main/assets/flo_loader.webm" autoplay loop muted playsinline disablePictureInPicture></video>';

        contentDiv.appendChild(typingAnimation);
        typingDiv.appendChild(avatarContainer);
        typingDiv.appendChild(contentDiv);
        chatMessages.appendChild(typingDiv);

        scrollToBottom();
    }

    function removeTypingIndicator() {
        const typingIndicator = document.getElementById('typing-indicator');
        if (typingIndicator) {
            typingIndicator.remove();
        }
    }

    function scrollToBottom() {
        if (chatMessages) {
            chatMessages.scrollTop = chatMessages.scrollHeight;
        }
    }

    function escapeHtml(text) {
        const div = document.createElement('div');
        div.textContent = text;
        return div.innerHTML;
    }

    console.log('Chatbot initialized with chat stack system');
});
