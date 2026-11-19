/**
 * Main Application Entry Point (chat page)
 */
import { API } from './api.js?v=6';
import { UI, copyText } from './ui.js?v=7';
import { Chat } from './chat.js?v=10';
import { Usage } from './usage.js?v=2';
import { initChatFiles, getCurrentTempFile, getCurrentFileInfo } from './chat_files.js?v=6';
import { icon } from './icons.js?v=1';
import { toast } from './toast.js?v=1';
import { confirmDialog } from './confirm.js?v=1';
import { openProviderSheet, openAddModelDialog, refreshProviderModels, PROVIDERS_CHANGED } from './providers_ui.js?v=2';

let currentChatId = null;
let currentPersonaId = null;       // null = server uses the persona saved in Settings
let abortController = null;        // set while a run is streaming (Stop button)

document.addEventListener('DOMContentLoaded', async () => {
    // 1. Initial Load
    UI.init();
    Usage.init();
    initChatFiles();
    loadHistory();
    loadPersonasForMenu();
    loadModels();

    // 2. Event listeners
    UI.elements.sendBtn.addEventListener('click', handleSend);
    UI.elements.queryInput.addEventListener('keydown', (e) => {
        // Enter sends, Shift+Enter = newline; never while an IME (Thai/Japanese/...) is composing
        if (e.key === 'Enter' && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
            e.preventDefault();
            if (!abortController) handleSend();   // Enter never stops a run; use the Stop button
        }
    });

    // Remember the model choice in /api/settings (gen_provider / gen_model)
    UI.elements.modelSelector.addEventListener('change', async () => {
        const { provider, model } = UI.getSelectedModel();
        if (!provider) return;
        try {
            await API.saveSettings({ gen_provider: provider, gen_model: model });
        } catch (err) {
            console.warn('Failed to save model choice:', err);
        }
    });

    // Add provider / model without leaving the page
    document.getElementById('modelAddProviderBtn').addEventListener('click', () => {
        UI.picker.close();
        openProviderSheet({});
    });
    document.getElementById('modelAddModelBtn').addEventListener('click', () => {
        UI.picker.close();
        openAddModelDialog({ providerId: UI.getSelectedModel().provider || null });
    });
    const refreshBtn = document.getElementById('modelRefreshBtn');
    refreshBtn.addEventListener('click', async () => {
        const { provider } = UI.getSelectedModel();
        if (!provider) { toast('เลือกโมเดลของผู้ให้บริการก่อน แล้วจึงรีเฟรชรายการ', 'bad'); return; }
        refreshBtn.disabled = true;
        refreshBtn.firstElementChild.classList.add('spin');
        try { await refreshProviderModels(provider); } catch (e) { /* toasted */ }
        finally { refreshBtn.disabled = false; refreshBtn.firstElementChild.classList.remove('spin'); }
    });
    // any provider/model change (from the sheet or the dialog) refreshes the picker and selects the new model
    window.addEventListener(PROVIDERS_CHANGED, (e) => loadModels(e.detail || {}));

    UI.elements.newChatBtn.addEventListener('click', () => {
        currentChatId = null;
        UI.clearChat();
        Usage.reset();
        UI.closeSidebarIfMobile();
        loadHistory(); // Refresh to clear active state
        UI.elements.queryInput.focus();
    });

    // Delegated clicks: citation markers / source chips, code copy
    document.addEventListener('click', async (e) => {
        const cite = e.target.closest('.cite, .source-chip');
        if (cite) {
            const msg = cite.closest('.message-ai');
            if (msg) UI.openSources(msg._sources || UI.currentSources, cite.dataset.id);
            return;
        }
        const copy = e.target.closest('.code-copy');
        if (copy) {
            const code = copy.closest('.codeblock').querySelector('pre');
            if (await copyText(code ? code.innerText : '')) {
                const label = copy.querySelector('span');
                const old = label.textContent;
                label.textContent = 'คัดลอกแล้ว';
                setTimeout(() => { label.textContent = old; }, 1800);
            }
        }
    });
});

async function loadHistory() {
    try {
        const chats = await API.fetchChats();
        UI.renderHistory(
            chats,
            currentChatId,
            (id) => switchChat(id),
            (id) => deleteChat(id)
        );
    } catch (err) {
        console.error("Failed to load history:", err);
    }
}

async function switchChat(chatId) {
    UI.closeSidebarIfMobile();
    if (currentChatId === chatId) return;
    currentChatId = chatId;

    UI.clearChat();
    Usage.reset();
    loadHistory(); // Update active state in sidebar

    try {
        const messages = await API.fetchMessages(chatId);
        if (currentChatId !== chatId) return;   // user switched again while loading
        let lastOwner = null;
        messages.forEach((msg) => {
            if (msg.role === 'user') {
                UI.addUserMessage(msg.content, null, false);
            } else {
                // For AI messages, metadata (steps, timeline, sources...) is stored as JSON
                let meta = null;
                try { meta = msg.metadata ? (typeof msg.metadata === 'string' ? JSON.parse(msg.metadata) : msg.metadata) : null; } catch { meta = null; }
                const { contentEl, thoughtEl, messageEl, stepsEl, rootEl } = UI.addAIMessage(false);
                if (thoughtEl) thoughtEl.remove();
                const total = (meta && (meta.total_sources || (meta.sources || []).length)) || 0;
                Chat.paint(contentEl, msg.content, total);
                if (meta) {
                    Chat.renderSavedTimeline(meta, stepsEl);
                    if (meta.sources && meta.sources.length) { UI.setMessageSources(rootEl, meta.sources); lastOwner = rootEl; }
                    Chat.totalSources = total;
                    Usage.add(meta.usage);
                    Chat.renderTiming(meta, messageEl, msg.content);
                }
            }
        });
        UI.sourcesOwner = lastOwner;
        UI.renderSources(lastOwner ? lastOwner._sources : []);   // the panel shows the latest answer's sources
        UI.scrollToBottom(true);
    } catch (err) {
        console.error("Failed to load messages:", err);
    }
}

async function deleteChat(chatId) {
    if (!await confirmDialog({ title: 'ลบแชทนี้?', message: 'แชทและข้อความทั้งหมดในแชทนี้จะถูกลบถาวร', confirmText: 'ลบแชท', danger: true })) return;
    try {
        await API.deleteChat(chatId);
        if (currentChatId === chatId) {
            currentChatId = null;
            UI.clearChat();
            Usage.reset();
        }
        loadHistory();
    } catch (err) {
        toast("ลบแชทไม่สำเร็จ", 'bad');
    }
}

async function handleSend() {
    // While a run is streaming the button is "Stop"
    if (abortController) {
        abortController.abort();
        return;
    }

    const query = UI.elements.queryInput.value.trim();
    if (!query) return;

    const tempFilePath = getCurrentTempFile();
    const fileInfo = getCurrentFileInfo();

    // UI Feedback
    UI.addUserMessage(query, fileInfo);
    UI.resetInput();

    const parts = UI.addAIMessage();
    const { thoughtEl, messageEl } = parts;

    abortController = new AbortController();
    UI.setStreaming(true);
    const { provider, model } = UI.getSelectedModel();

    try {
        const response = await API.ask({
            query,
            provider,
            model,
            use_web_search: UI.isWebSearchActive(),
            chat_id: currentChatId,
            persona_id: currentPersonaId,
            temp_file_path: tempFilePath,
            temp_file_name: fileInfo ? fileInfo.name : null
        }, abortController.signal);

        await Chat.handleStream(
            response.body.getReader(),
            parts,
            (newId) => {
                if (!currentChatId) {
                    currentChatId = newId;
                    loadHistory();
                }
            }
        );
    } catch (err) {
        if (thoughtEl) thoughtEl.hidden = true;
        if (err.name === 'AbortError') {
            // Stop pressed: the server cancels the run when the connection closes
            messageEl.appendChild(Chat.alert('cancelled', 'circle-stop', 'หยุดการทำงานแล้ว'));
        } else {
            messageEl.appendChild(Chat.alert('error', 'alert-triangle', `เกิดข้อผิดพลาด: ${err.message}`));
        }
    } finally {
        abortController = null;
        UI.setStreaming(false);
        loadHistory();   // refresh titles
    }
}

/** Load providers' models into the picker; detail.select + detail.model picks a freshly added model. */
async function loadModels(detail = {}) {
    try {
        const [models, settings] = await Promise.all([API.fetchModels(), API.fetchSettings().catch(() => ({}))]);
        let wanted = settings.gen_provider && settings.gen_model ? `${settings.gen_provider}:${settings.gen_model}` : null;
        if (detail.select && detail.providerId && detail.model) wanted = `${detail.providerId}:${detail.model}`;
        UI.renderModelOptions(models, wanted);
        if (detail.select && wanted && UI.elements.modelSelector.value === wanted) {
            // persist the new choice exactly like a manual pick
            UI.elements.modelSelector.dispatchEvent(new Event('change'));
        }
    } catch (err) {
        console.error('Failed to load models:', err);
    }
}

async function loadPersonasForMenu() {
    const menuEl = UI.elements.personaFloatingMenu;
    const labelEl = document.getElementById('currentPersonaLabel');
    try {
        const data = await API.fetchPersonas();
        const personas = data.personas || {};
        menuEl.innerHTML = '';

        // Show the persona saved in Settings as the initial selection
        let activeId = data.default;
        try {
            const st = await API.fetchSettings();
            if (personas[st.persona_id]) activeId = st.persona_id;
        } catch (e) { /* keep default */ }
        if (personas[activeId] && labelEl) labelEl.textContent = `บทบาท: ${personas[activeId].meta.label}`;

        Object.keys(personas).forEach((id) => {
            const p = personas[id];
            const item = document.createElement('button');
            item.type = 'button';
            item.className = 'menu-item';
            item.setAttribute('role', 'menuitemradio');
            item.setAttribute('aria-checked', String(id === activeId));
            item.dataset.id = id;
            const text = document.createElement('span');
            text.className = 'grow';
            text.textContent = p.meta.label;
            if (p.meta.description) {
                const d = document.createElement('small');
                d.textContent = p.meta.description;
                text.appendChild(d);
            }
            item.innerHTML = icon('check');
            item.insertBefore(text, null);
            item.addEventListener('click', () => {
                currentPersonaId = id;
                if (labelEl) labelEl.textContent = `บทบาท: ${p.meta.label}`;
                menuEl.querySelectorAll('.menu-item').forEach((m) => m.setAttribute('aria-checked', String(m === item)));
                UI.persona.close(true);
            });
            menuEl.appendChild(item);
        });
    } catch (err) {
        console.error("Failed to load personas for menu:", err);
    }
}
