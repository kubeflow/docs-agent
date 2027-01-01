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
        brand.innerHTML = '<span class="chatbot-brand-avatar"><img src="https://cdn.jsdelivr.net/gh/SanthoshToorpu/docs-agent@main/assets/flo_avatar.png" alt="" /></span>';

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
        floLogo.src = 'https://cdn.jsdelivr.net/gh/SanthoshToorpu/docs-agent@main/assets/flo_avatar.png';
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

        const inputWrapper = document.createElement('div');
        inputWrapper.className = 'input-wrapper';

        const userInput = document.createElement('textarea');
        userInput.id = 'user-input';
        userInput.className = 'chat-input';
        userInput.placeholder = 'Message Flo...';
        userInput.rows = 1;

        const sendButton = document.createElement('button');
        sendButton.id = 'send-message';
        sendButton.className = 'send-button';
        sendButton.innerHTML = '<svg viewBox="0 0 24 24"><path d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z"/></svg>';

        inputWrapper.appendChild(userInput);
        inputWrapper.appendChild(sendButton);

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
        const activePersona = 'docs';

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
        mascotVideo.src = activePersona === 'debug' ? 'https://cdn.jsdelivr.net/gh/SanthoshToorpu/docs-agent@main/assets/flo_debugger.webm' : 'https://cdn.jsdelivr.net/gh/SanthoshToorpu/docs-agent@main/assets/flo.webm';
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

        selectorCard.appendChild(selectorHeader);
        selectorCard.appendChild(selectorContent);
        personaSidebar.appendChild(selectorCard);

        // 3. Thinking toggle (docs persona only): routes to the thinking agent
        const thinkCard = document.createElement('div');
        thinkCard.className = 'persona-card selector-card';
        thinkCard.innerHTML = '<div class="persona-card-header"><h4>THINKING</h4></div>';

        const thinkContent = document.createElement('div');
        thinkContent.className = 'persona-card-content selector-content';

        const thinkToggle = document.createElement('div');
        thinkToggle.id = 'think-toggle';
        thinkToggle.className = 'persona-pill';
        thinkToggle.setAttribute('role', 'switch');
        thinkToggle.setAttribute('aria-checked', 'false');
        thinkToggle.tabIndex = 0;
        thinkToggle.innerHTML = `
            <div class="persona-pill-icon">
                <svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 18h6"/><path d="M10 22h4"/><path d="M12 2a7 7 0 0 0-4 12.7V17h8v-2.3A7 7 0 0 0 12 2z"/></svg>
            </div>
            <div class="persona-pill-text">
                <span class="persona-pill-name">Think deeper</span>
                <span class="persona-pill-sub">More careful · ~2x slower</span>
            </div>
            <div class="persona-pill-check">
                <svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>
            </div>
        `;
        thinkContent.appendChild(thinkToggle);
        thinkCard.appendChild(thinkContent);
        personaSidebar.appendChild(thinkCard);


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
        chatbotToggle.innerHTML = `<video class="flo-toggle-icon" src="${activePersona === 'debug' ? 'https://cdn.jsdelivr.net/gh/SanthoshToorpu/docs-agent@main/assets/flo_debugger.webm' : 'https://cdn.jsdelivr.net/gh/SanthoshToorpu/docs-agent@main/assets/flo.webm'}" autoplay loop muted playsinline disablePictureInPicture></video>`;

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
    cleaned = cleaned.replace(new RegExp(CITATION_MARKDOWN_LINK_RE.source, 'gi'), '$1');
    cleaned = cleaned.replace(new RegExp(CITATION_BARE_URL_RE.source, 'gi'), '');
    cleaned = cleaned.replace(/\[\s*\]\(\s*\)/g, '');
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

// Protect fences first, then strip prose URLs. Links belong in Sources, not
// the bubble — but kubectl/YAML inside ``` must keep their https:// lines.
function formatChatMarkdown(text, isStreaming = false) {
    if (!text) return '';

    let formatted = text;
    const codeBlockPlaceholders = [];
    const inlineCodePlaceholders = [];

    function preserveCodeBlock(infoString, code, trimCode) {
        const placeholder = `__CODE_BLOCK_${codeBlockPlaceholders.length}__`;
        const rawLanguage = (infoString || '').trim().split(/\s+/)[0] || '';
        const safeLanguage = rawLanguage.replace(/[^a-zA-Z0-9_-]/g, '') || 'text';
        const codeText = trimCode ? code.trim() : code;
        codeBlockPlaceholders.push(
            `<pre><code class="language-${safeLanguage}">${escapeMarkdownHtml(codeText)}</code></pre>`
        );
        return placeholder;
    }

    formatted = formatted.replace(/```([^\r\n`]*)\r?\n([\s\S]*?)```/g, function (match, infoString, code) {
        return preserveCodeBlock(infoString, code, !isStreaming);
    });

    if (isStreaming) {
        const incompleteCodeRegex = /```([^\r\n`]*)\r?\n([\s\S]*)$/;
        if (incompleteCodeRegex.test(formatted) && !formatted.endsWith('```')) {
            formatted = formatted.replace(incompleteCodeRegex, function (match, infoString, code) {
                return preserveCodeBlock(infoString, code, false);
            });
        }
    }

    formatted = formatted.replace(/`([^`\n]+)`/g, function (match, code) {
        const placeholder = `__INLINE_CODE_${inlineCodePlaceholders.length}__`;
        inlineCodePlaceholders.push(`<code>${escapeMarkdownHtml(code)}</code>`);
        return placeholder;
    });

    formatted = sanitizeAnswerText(formatted);
    formatted = escapeMarkdownHtml(formatted);
    formatted = formatted.replace(/\n/g, '<br>');
    formatted = formatted.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');

    inlineCodePlaceholders.forEach(function (inlineCode, index) {
        formatted = formatted.replace(`__INLINE_CODE_${index}__`, function () {
            return inlineCode;
        });
    });
    codeBlockPlaceholders.forEach(function (codeBlock, index) {
        formatted = formatted.replace(`__CODE_BLOCK_${index}__`, function () {
            return codeBlock;
        });
    });

    return formatted;
}

function removeClearedChatFromStack(chatsStack, currentChatIndex) {
    if (!Array.isArray(chatsStack)) return [];
    if (Number.isInteger(currentChatIndex) && currentChatIndex >= 0 && currentChatIndex < chatsStack.length) {
        return chatsStack.filter((_, index) => index !== currentChatIndex);
    }
    return [...chatsStack];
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
    const thinkToggle = document.getElementById('think-toggle');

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
    let currentAbortController = null; // For cancelling in-flight fetch streams
    let currentReader = null; // Active ReadableStream reader
    let currentTaskId = null; // Active Kagent task ID
    let activeRequestId = 0; // Monotonic guard so cancelled requests cannot clobber newer ones
    let messagesHistory = []; // Current chat messages
    let chatsStack = []; // Stack of all chats: [{name: string, messages: array}, ...]
    let currentChatIndex = -1; // Index of current chat in stack, -1 for new unsaved chat
    let currentContextId = generateUUID(); // KAgent session ID
    let currentPersona = 'docs';
    let thinkingEnabled = false; // Docs persona only; selects the thinking agent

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
                console.log(`Pushed new chat to stack: "${chatName}"`);
            } else {
                // Update existing chat in stack
                chatsStack[currentChatIndex] = currentChat;
                console.log(`Updated existing chat: "${chatName}"`);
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

    function clearCurrentChat() {
        // Invalidate and abort any in-flight stream without saving partial output
        activeRequestId += 1;
        if (currentAbortController) {
            currentAbortController.abort();
            currentAbortController = null;
        }
        if (currentReader) {
            currentReader.cancel().catch(() => {});
            currentReader = null;
        }
        currentTaskId = null;
        isTyping = false;
        currentMessageDiv = null;
        currentMessageContent = '';
        pendingCitations = [];
        removeTypingIndicator();
        removeToolStatus();
        setStopButtonState(false);

        // Remove the active chat from saved history instead of persisting it
        if (currentChatIndex >= 0 && currentChatIndex < chatsStack.length) {
            chatsStack = removeClearedChatFromStack(chatsStack, currentChatIndex);
            saveChatsToStorage();
        }

        // Reset current chat state with a fresh session context
        currentChatIndex = -1;
        messagesHistory = [];
        currentContextId = generateUUID();

        clearChatUI();
        addWelcomeMessage();
        updateSidebar();
    }

    function clearChatUI() {
        if (chatMessages) {
            chatMessages.innerHTML = '';
        }
    }

    function addWelcomeMessage() {
        const docsWelcomeMsg = "Hello! I'm Flo AI Companion, your friendly Kubeflow documentation assistant. How can I help you today?";
        const debugWelcomeMsg = "Hello! I'm Flo Debugger. Show me your error logs, Python pipelines, or YAML configurations, and I will help you debug them.";
        const welcomeMsg = currentPersona === 'debug' ? debugWelcomeMsg : docsWelcomeMsg;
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
            'Explain this Katib trial error'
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
                console.log(`Auto-saved new chat: "${chatName}"`);
            } else {
                // Update existing chat
                chatsStack[currentChatIndex] = currentChat;
                console.log(`Auto-saved existing chat: "${chatName}"`);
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
                addMessage(msg.content, 'bot', msg.citations || []);
                attachFeedback(chatMessages && chatMessages.lastElementChild, msg.turn, msg);
            }
        });

        // Update sidebar to show active chat
        updateSidebar();

        console.log(`Switched to chat: ${selectedChat.name}`);
    }

    function deleteChat(chatIndex) {
        if (chatIndex < 0 || chatIndex >= chatsStack.length) return;

        const chatToDelete = chatsStack[chatIndex];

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

        console.log(`Deleted chat: ${chatToDelete.name}`);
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

    function getAPIUrl() {
        let agentName = 'kubeflow-docs-agent';
        if (currentPersona === 'debug') {
            agentName = 'kubeflow-debug-agent';
        } else if (thinkingEnabled) {
            agentName = 'kubeflow-docs-agent-think';
        }
        const base = resolveAgentApiUrl();
        const configuredAgent = base.match(/kubeflow-(?:docs|debug)-agent(?:-think)?\/?$/);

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
        return new URL(SESSION_PATH, getAPIUrl()).toString();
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
                <svg viewBox="0 0 24 24" width="16" height="16" fill="currentColor">
                    <rect x="6" y="6" width="12" height="12" rx="2" />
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
            }
            const historyEntry = {
                role: 'assistant',
                content: currentMessageContent.trim() + ' [Response interrupted by user]'
            };
            if (pendingCitations.length > 0) {
                historyEntry.citations = cloneCitationsForHistory(pendingCitations);
            }
            messagesHistory.push(historyEntry);
        } else if (currentMessageDiv) {
            // Cancelled before any text tokens were generated
            currentMessageDiv.remove();
        }

        currentMessageDiv = null;
        currentMessageContent = '';
        pendingCitations = [];
        autoSaveCurrentChat();
        if (userInput) userInput.focus();
    }

    // API connection status
    let isConnected = false;

    // Initialize API connection
    function initializeAPI() {
        const apiUrl = getAPIUrl();
        console.log('Initializing API connection to', apiUrl);
        isConnected = true;
        console.log('API connection ready');
    }

    // Send message to API
    async function sendMessageToAPI(message, messagesHistory) {
        const requestId = ++activeRequestId;
        const controller = new AbortController();
        const isActiveRequest = () => requestId === activeRequestId && !controller.signal.aborted;
        currentAbortController = controller;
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

            const response = await postToAgent(payload, { signal: controller.signal });
            if (!isActiveRequest()) return;

            if (response.status === 429) {
                throw new Error('Rate limit reached — please wait a moment and try again.');
            }
            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }

            // Handle streaming response
            const reader = response.body.getReader();
            if (!isActiveRequest()) {
                reader.cancel().catch(() => {});
                return;
            }
            currentReader = reader;
            const decoder = new TextDecoder();
            const frameParser = createSSEFrameParser();

            // Reset current message state
            currentMessageDiv = null;
            currentMessageContent = '';
            pendingCitations = [];

            function extractCitationsFromData(dataObj) {
                if (!dataObj) return [];
                if (Array.isArray(dataObj)) return dataObj;
                if (typeof dataObj === 'string') {
                    try {
                        return extractCitationsFromData(JSON.parse(dataObj));
                    } catch (e) { return []; }
                }
                if (dataObj.citations && Array.isArray(dataObj.citations)) {
                    return dataObj.citations;
                }
                if (dataObj.response) {
                    const nested = extractCitationsFromData(dataObj.response);
                    if (nested.length > 0) return nested;
                }
                if (dataObj.structuredContent) {
                    const nested = extractCitationsFromData(dataObj.structuredContent);
                    if (nested.length > 0) return nested;
                }
                if (dataObj.result) {
                    const nested = extractCitationsFromData(dataObj.result);
                    if (nested.length > 0) return nested;
                }
                if (dataObj.content && Array.isArray(dataObj.content)) {
                    for (const item of dataObj.content) {
                        const nested = extractCitationsFromData(item.text || item);
                        if (nested.length > 0) return nested;
                    }
                }
                return [];
            }

            while (true) {
                if (!isTyping || !isActiveRequest()) {
                    break;
                }

                const { done, value } = await reader.read();

                if (!isTyping || !isActiveRequest()) {
                    break;
                }

                const eventPayloads = done
                    ? frameParser.finish(decoder.decode())
                    : frameParser.push(decoder.decode(value, { stream: true }));

                for (const dataStr of eventPayloads) {
                    if (!isTyping || !isActiveRequest()) {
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

                                                // Tool results with citations
                                                const foundCitations = extractCitationsFromData(dataObj);
                                                if (foundCitations && foundCitations.length > 0) {
                                                    handleAPIResponse({ type: 'citations', citations: foundCitations });
                                                    setToolStatus('Analyzing sources & writing response...', 'sparkle');
                                                }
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
                                            const foundCitations = extractCitationsFromData(toolData);
                                            if (foundCitations && foundCitations.length > 0) {
                                                handleAPIResponse({ type: 'citations', citations: foundCitations });
                                                setToolStatus('Analyzing sources & writing response...', 'sparkle');
                                            }
                                        } catch (e) {}
                                    }
                                }
                            }
                        }

                        // Extract message whether it's direct in result or inside result.status
                        const messageObj = result.message || (result.status && result.status.message);

                        if (messageObj && messageObj.parts) {
                            const isUserMessage = messageObj.role === 'user';
                            const isDuplicateFinal = messageObj.metadata && messageObj.metadata.kagent_adk_partial === false && currentMessageContent.length > 0;

                            if (!isUserMessage && !isDuplicateFinal) {
                                for (const part of messageObj.parts) {
                                    if (part.kind === 'text' && part.text) {
                                        handleAPIResponse({ type: 'content', content: part.text });
                                    }
                                }
                            }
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
                    if (currentMessageContent || pendingCitations.length > 0) {
                        finalizeAssistantTurn(messagesHistory);
                    }
                    break;
                }
            }

        } catch (error) {
            if (!isActiveRequest() || error.name === 'AbortError') {
                console.log('Stream aborted by user');
                // Cleanup handled in stopGeneration() / clearCurrentChat()
            } else {
                console.error('Error sending message to API:', error);
                removeTypingIndicator();
                removeToolStatus();
                addMessage('Sorry, there was an error processing your request. Please try again.', 'bot');
            }
        } finally {
            if (requestId === activeRequestId) {
                currentAbortController = null;
                currentReader = null;
                currentTaskId = null;
                isTyping = false;
                setStopButtonState(false);
                removeTypingIndicator();
                removeToolStatus();
            }
        }
    }

    function setToolStatus(text, iconType = 'search') {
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
                contentDiv.innerHTML = pillHtml;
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
        scrollToBottom();
    }

    function removeToolStatus() {
        const activeStatuses = document.querySelectorAll('#active-tool-status');
        activeStatuses.forEach(el => el.remove());
    }

    function finalizeAssistantTurn(messagesHistory) {
        removeToolStatus();
        if (currentMessageDiv && pendingCitations.length > 0) {
            renderCitationsOnDiv(currentMessageDiv, pendingCitations);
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
            messagesHistory.push(historyEntry);
            attachFeedback(currentMessageDiv, historyEntry.turn, historyEntry);
        }

        currentMessageDiv = null;
        currentMessageContent = '';
        pendingCitations = [];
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
                avatarContainer.innerHTML = '<img src="https://cdn.jsdelivr.net/gh/SanthoshToorpu/docs-agent@main/assets/flo_avatar.png" class="flo-avatar-img" alt="Flo" />';

                const contentDiv = document.createElement('div');
                contentDiv.className = 'message-content';

                const paragraph = document.createElement('p');
                currentMessageDiv.appendChild(avatarContainer);
                currentMessageDiv.appendChild(contentDiv);
                contentDiv.appendChild(paragraph);

                chatMessages.appendChild(currentMessageDiv);
                removeTypingIndicator();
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
                clearCurrentChat();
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
        if (persona !== 'docs' && persona !== 'debug') return;
        if (currentPersona === persona) return;

        currentPersona = persona;
        localStorage.setItem('chatbot_current_persona', persona);

        // Update pill-based selector active state
        [personaOptionDocs, personaOptionDebug].forEach(el => {
            if (!el) return;
            const isActive = el.id === `persona-${persona}`;
            el.classList.toggle('active', isActive);
            const check = el.querySelector('.persona-pill-check');
            if (check) check.classList.toggle('visible', isActive);
        });

        // Swap mascot video source
        const mascotVid = document.getElementById('mascot-persona-video');
        if (mascotVid) {
            mascotVid.src = persona === 'debug' ? 'https://cdn.jsdelivr.net/gh/SanthoshToorpu/docs-agent@main/assets/flo_debugger.webm' : 'https://cdn.jsdelivr.net/gh/SanthoshToorpu/docs-agent@main/assets/flo.webm';
            mascotVid.dataset.persona = persona;
            mascotVid.load();
            mascotVid.play().catch(() => { });
        }

        // Swap launcher video source too
        const toggleVid = chatbotToggle ? chatbotToggle.querySelector('video') : null;
        if (toggleVid) {
            toggleVid.src = persona === 'debug' ? 'https://cdn.jsdelivr.net/gh/SanthoshToorpu/docs-agent@main/assets/flo_debugger.webm' : 'https://cdn.jsdelivr.net/gh/SanthoshToorpu/docs-agent@main/assets/flo.webm';
            toggleVid.load();
            toggleVid.play().catch(() => { });
        }

        // Swap mascot label badge
        const mascotLbl = document.getElementById('mascot-persona-label');
        if (mascotLbl) {
            mascotLbl.innerHTML = persona === 'debug'
                ? `<span class="mascot-badge debug-badge"><svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z"/></svg> Flo Debugger</span>`
                : `<span class="mascot-badge docs-badge"><svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/><path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/></svg> Flo AI Companion</span>`;
        }



        updateThinkToggle();

        // Start fresh session for the new persona
        startNewChat();
        console.log(`Persona switched to: ${persona}`);
    }

    function updateThinkToggle() {
        if (!thinkToggle) return;
        const available = currentPersona === 'docs';
        const on = available && thinkingEnabled;
        thinkToggle.classList.toggle('active', on);
        thinkToggle.classList.toggle('disabled', !available);
        thinkToggle.setAttribute('aria-checked', String(on));
        thinkToggle.setAttribute('aria-disabled', String(!available));
        const check = thinkToggle.querySelector('.persona-pill-check');
        if (check) check.classList.toggle('visible', on);
    }

    // Kagent sessions are per agent, so switching modes starts a new chat.
    function toggleThinking() {
        if (currentPersona !== 'docs') return;
        thinkingEnabled = !thinkingEnabled;
        updateThinkToggle();
        startNewChat();
        console.log(`Thinking ${thinkingEnabled ? 'on' : 'off'}`);
    }

    if (thinkToggle) {
        thinkToggle.addEventListener('click', toggleThinking);
        thinkToggle.addEventListener('keydown', function (e) {
            if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                toggleThinking();
            }
        });
    }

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

        // Add user message to history
        messagesHistory.push({
            role: 'user',
            content: message
        });

        // Add user message to UI
        addMessage(message, 'user');
        userInput.value = '';
        userInput.style.height = 'auto';

        // Show typing indicator
        showTypingIndicator();

        // Send message to API
        if (isConnected) {
            sendMessageToAPI(message, messagesHistory);
        } else {
            console.error('API not connected');
            removeTypingIndicator();
            addMessage('Unable to connect to the server. Please try again later.', 'bot');
        }

        // Auto-save after user message
        autoSaveCurrentChat();
    }

    function addMessage(text, sender, citations = []) {
        if (!chatMessages) {
            console.error('Cannot add message: chat messages container not found');
            return;
        }

        const messageDiv = document.createElement('div');
        messageDiv.className = `message ${sender}-message`;

        if (sender === 'bot') {
            const avatarContainer = document.createElement('div');
            avatarContainer.className = 'flo-avatar-container';
            avatarContainer.innerHTML = '<img src="https://cdn.jsdelivr.net/gh/SanthoshToorpu/docs-agent@main/assets/flo_avatar.png" class="flo-avatar-img" alt="Flo" />';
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

        if (sender === 'bot' && citations && citations.length > 0) {
            renderCitationsOnDiv(messageDiv, citations);
        }

        scrollToBottom();
        return messageDiv;
    }

    function formatCitationInfo(citation) {
        let url = '';
        let rawFile = '';
        let title = '';

        if (typeof citation === 'string') {
            url = citation;
        } else if (citation && typeof citation === 'object') {
            url = citation.url || citation.link || citation.href || '';
            rawFile = citation.file_path || citation.file || citation.filepath || '';
            title = citation.title || citation.section || '';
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

        return {
            url: url || '#',
            title: title || 'Kubeflow Documentation',
            domain: domain
        };
    }

    function addCitations(citations) {
        if (!citations || citations.length === 0) return;

        // Add unique citations to pendingCitations buffer (mounted upon turn completion)
        citations.forEach(c => {
            if (!c) return;
            const url = typeof c === 'string' ? c : (c.url || c.link || c.href || '');
            if (!url) return;

            const alreadyExists = pendingCitations.some(existing => {
                const existingUrl = typeof existing === 'string' ? existing : (existing.url || existing.link || existing.href || '');
                return existingUrl === url;
            });

            if (!alreadyExists) {
                pendingCitations.push(c);
            }
        });
    }

    function renderCitationsOnDiv(botMessageDiv, citations) {
        if (!botMessageDiv || !citations || citations.length === 0) return;

        const messageContent = botMessageDiv.querySelector('.message-content');
        if (!messageContent) return;

        // Remove any existing citations container in this message to avoid duplicates
        const existingCitations = messageContent.querySelector('.citations-container');
        if (existingCitations) {
            existingCitations.remove();
        }

        const validCitations = citations
            .map(formatCitationInfo)
            .filter(Boolean);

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
                        <span class="citation-pill-title">${escapeHtml(info.title)}</span>
                        <span class="citation-pill-sub">${escapeHtml(info.domain)}</span>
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
        messageContent.appendChild(citationsDiv);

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
        avatarContainer.innerHTML = '<img src="https://cdn.jsdelivr.net/gh/SanthoshToorpu/docs-agent@main/assets/flo_avatar.png" class="flo-avatar-img" alt="Flo" />';

        const contentDiv = document.createElement('div');
        contentDiv.className = 'message-content';

        const typingAnimation = document.createElement('div');
        typingAnimation.className = 'typing-animation';
        typingAnimation.innerHTML = '<video class="flo-loader-icon" src="https://cdn.jsdelivr.net/gh/SanthoshToorpu/docs-agent@main/assets/flo_loader.webm" autoplay loop muted playsinline disablePictureInPicture></video>';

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
