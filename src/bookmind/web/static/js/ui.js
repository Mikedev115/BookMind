/**
 * UI Module - DOM rendering for the chat page: sidebar, model picker, messages, sources panel.
 */
import { icon, esc } from './icons.js?v=1';

const $ = (id) => document.getElementById(id);
const store = {
    get(k) { try { return localStorage.getItem(k); } catch (e) { return null; } },
    set(k, v) { try { localStorage.setItem(k, v); } catch (e) { /* storage blocked */ } },
};

export async function copyText(text) {
    try {
        await navigator.clipboard.writeText(text);
        return true;
    } catch (e) {
        // insecure-context fallback
        const ta = document.createElement('textarea');
        ta.value = text;
        ta.style.cssText = 'position:fixed;opacity:0';
        document.body.appendChild(ta);
        ta.select();
        let ok = false;
        try { ok = document.execCommand('copy'); } catch (err) { ok = false; }
        ta.remove();
        return ok;
    }
}

/** Generic popover: toggle button, outside-click, Escape (focus returns to the button). */
function bindPopover(button, panel, { onOpen, onClose } = {}) {
    const api = {
        isOpen: () => !panel.hidden,
        open() {
            if (!panel.hidden) return;
            panel.hidden = false;
            button.setAttribute('aria-expanded', 'true');
            if (onOpen) onOpen();
        },
        close(restoreFocus = false) {
            if (panel.hidden) return;
            panel.hidden = true;
            button.setAttribute('aria-expanded', 'false');
            if (onClose) onClose();
            if (restoreFocus) button.focus();
        },
    };
    button.addEventListener('click', (e) => { e.stopPropagation(); api.isOpen() ? api.close() : api.open(); });
    document.addEventListener('click', (e) => {
        if (api.isOpen() && !panel.contains(e.target) && !button.contains(e.target)) api.close();
    });
    panel.addEventListener('keydown', (e) => { if (e.key === 'Escape') { e.stopPropagation(); api.close(true); } });
    return api;
}

export const UI = {
    elements: {},
    stick: true,                 // follow the stream only while the reader is at the bottom
    sourcesOwner: null,
    currentSources: [],
    modelData: {},
    pickerIndex: -1,

    init() {
        const ids = ['chatMessages', 'queryInput', 'sendBtn', 'modelSelector', 'sidebar', 'sidebarToggle', 'sidebarClose', 'scrim',
            'sourcesPanel', 'sourcesToggle', 'sourcesClose', 'sourcesList', 'historyList', 'newChatBtn', 'webSearchBtn',
            'scrollDownBtn', 'composer', 'app', 'main', 'modelPickerBtn', 'modelPickerLabel', 'modelPicker', 'modelSearch', 'modelList',
            'personaMenuBtn', 'personaFloatingMenu', 'composerBox'];
        ids.forEach((id) => { this.elements[id] = $(id); });
        const E = this.elements;

        this.initSidebar();
        this.initScroll();
        this.initComposerSize();
        this.initModelPicker();

        this.persona = bindPopover(E.personaMenuBtn, E.personaFloatingMenu, {
            onOpen: () => {
                const items = [...E.personaFloatingMenu.querySelectorAll('[role^="menuitem"]')];
                (items.find((i) => i.getAttribute('aria-checked') === 'true') || items[0] || E.personaMenuBtn).focus();
            },
        });
        E.personaFloatingMenu.addEventListener('keydown', (e) => {
            const items = [...E.personaFloatingMenu.querySelectorAll('[role^="menuitem"]')];
            const i = items.indexOf(document.activeElement);
            const go = (n) => { e.preventDefault(); if (items.length) items[(n + items.length) % items.length].focus(); };
            if (e.key === 'ArrowDown') go(i + 1);
            else if (e.key === 'ArrowUp') go(i - 1);
            else if (e.key === 'Home') go(0);
            else if (e.key === 'End') go(items.length - 1);
        });

        // input: auto-grow (CSS field-sizing where supported, otherwise JS) + send button state
        const autoGrow = CSS.supports && CSS.supports('field-sizing', 'content')
            ? () => {}
            : () => { E.queryInput.style.height = 'auto'; E.queryInput.style.height = Math.min(E.queryInput.scrollHeight, 200) + 'px'; };
        E.queryInput.addEventListener('input', () => { autoGrow(); this.updateSendState(); });
        this.resetInput = () => { E.queryInput.value = ''; E.queryInput.style.height = ''; this.updateSendState(); };
        this.fillInput = (text) => { E.queryInput.value = text; autoGrow(); this.updateSendState(); E.queryInput.focus(); };
        this.elements.main.addEventListener('click', (e) => {
            const sug = e.target.closest('.suggestion');
            if (sug) this.fillInput(sug.dataset.prompt);
        });

        E.webSearchBtn.addEventListener('click', () => {
            const on = E.webSearchBtn.classList.toggle('active');
            E.webSearchBtn.setAttribute('aria-pressed', String(on));
        });

        // sources panel
        E.sourcesToggle.addEventListener('click', () => this.toggleSources());
        E.sourcesClose.addEventListener('click', () => this.closeSources(true));
        document.addEventListener('keydown', (e) => {
            if (e.key === 'Escape' && !E.sourcesPanel.inert) this.closeSources(true);
        });

        this.showHero();
    },

    /* ── sidebar ─────────────────────────────────────────────────── */
    initSidebar() {
        const E = this.elements;
        this.mobileMq = window.matchMedia('(max-width: 860px)');
        const saved = store.get('bookmind-sidebar');
        this.sidebarOpen = this.mobileMq.matches ? false : saved !== '0';
        const apply = () => this.setSidebar(this.sidebarOpen, false, false, false);
        apply();
        const onMq = () => { this.sidebarOpen = this.mobileMq.matches ? false : store.get('bookmind-sidebar') !== '0'; apply(); };
        this.mobileMq.addEventListener ? this.mobileMq.addEventListener('change', onMq) : this.mobileMq.addListener(onMq);

        E.sidebarToggle.addEventListener('click', () => this.setSidebar(!this.sidebarOpen));
        E.sidebarClose.addEventListener('click', () => this.setSidebar(false, true, true));
        E.scrim.addEventListener('click', () => this.setSidebar(false, true, true));
        E.sidebar.addEventListener('keydown', (e) => {
            if (e.key === 'Escape' && this.mobileMq.matches && this.sidebarOpen) { this.setSidebar(false, true, true); }
        });
    },

    setSidebar(open, persist = true, focusToggle = false, animate = true) {
        const E = this.elements;
        this.sidebarOpen = open;
        E.app.dataset.sidebar = open ? 'open' : 'closed';
        E.sidebar.inert = !open;
        E.sidebarToggle.setAttribute('aria-expanded', String(open));
        // desktop: the content area is resized at once and slid in with a compositor-only transform (no per-frame layout)
        if (animate && !this.mobileMq.matches && !this.reduceMotion() && E.main.animate) {
            E.main.animate([{ transform: `translateX(${open ? -260 : 260}px)` }, { transform: 'none' }], { duration: 240, easing: 'cubic-bezier(.22,.61,.36,1)' });
        }
        if (persist && !this.mobileMq.matches) store.set('bookmind-sidebar', open ? '1' : '0');
        if (open && this.mobileMq.matches) (E.newChatBtn).focus();
        else if (!open && focusToggle) E.sidebarToggle.focus();
    },

    reduceMotion() { return window.matchMedia('(prefers-reduced-motion: reduce)').matches; },

    closeSidebarIfMobile() {
        if (this.mobileMq.matches && this.sidebarOpen) this.setSidebar(false, false);
    },

    /* ── scrolling ───────────────────────────────────────────────── */
    initScroll() {
        const { chatMessages: box, scrollDownBtn: btn } = this.elements;
        box.addEventListener('scroll', () => {
            this.stick = box.scrollHeight - box.scrollTop - box.clientHeight < 90;
            btn.hidden = this.stick;
        }, { passive: true });
        btn.addEventListener('click', () => this.scrollToBottom(true));
    },

    scrollToBottom(force = false) {
        const box = this.elements.chatMessages;
        if (!force && !this.stick) return;
        box.scrollTop = box.scrollHeight;
        this.stick = true;
        this.elements.scrollDownBtn.hidden = true;
    },

    /** Keep --composer-h in sync so the thread never hides under the floating composer. */
    initComposerSize() {
        const { composer, app } = this.elements;
        const set = () => app.style.setProperty('--composer-h', composer.offsetHeight + 'px');
        set();
        if (window.ResizeObserver) new ResizeObserver(set).observe(composer);
    },

    /* ── model picker ────────────────────────────────────────────── */
    initModelPicker() {
        const E = this.elements;
        this.picker = bindPopover(E.modelPickerBtn, E.modelPicker, {
            onOpen: () => { E.modelSearch.value = ''; this.renderModelList(); E.modelSearch.focus(); },
        });
        E.modelSearch.addEventListener('input', () => this.renderModelList());
        E.modelSearch.addEventListener('keydown', (e) => {
            const opts = [...E.modelList.querySelectorAll('.model-opt')];
            if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
                e.preventDefault();
                if (!opts.length) return;
                this.pickerIndex = (this.pickerIndex + (e.key === 'ArrowDown' ? 1 : -1) + opts.length) % opts.length;
                this.highlightModel(opts);
            } else if (e.key === 'Enter' && !e.isComposing) {
                e.preventDefault();
                const o = opts[this.pickerIndex] || opts[0];
                if (o) this.chooseModel(o.dataset.value);
            }
        });
        E.modelList.addEventListener('click', (e) => {
            const o = e.target.closest('.model-opt');
            if (o) this.chooseModel(o.dataset.value);
        });
    },

    highlightModel(opts) {
        opts.forEach((o, i) => o.classList.toggle('kb', i === this.pickerIndex));
        const cur = opts[this.pickerIndex];
        if (cur) {
            cur.scrollIntoView({ block: 'nearest' });
            this.elements.modelSearch.setAttribute('aria-activedescendant', cur.id);
        }
    },

    chooseModel(value) {
        const sel = this.elements.modelSelector;
        if (sel.value !== value) {
            sel.value = value;
            sel.dispatchEvent(new Event('change', { bubbles: true }));   // main.js persists the choice
        }
        this.updateModelLabel();
        this.picker.close(true);
    },

    updateModelLabel() {
        const { modelSelector: sel, modelPickerLabel: label, modelPickerBtn: btn } = this.elements;
        const { provider, model } = this.getSelectedModel();
        if (!provider) {
            label.textContent = sel.options.length && sel.value === '' && sel.options[0].textContent ? sel.options[0].textContent : 'เลือกโมเดล';
            btn.title = 'โมเดลตอบคำถาม';
            return;
        }
        label.textContent = model.split('/').pop();
        btn.title = `${provider} · ${model}`;
    },

    renderModelList() {
        const list = this.elements.modelList;
        const q = this.elements.modelSearch.value.trim().toLowerCase();
        const current = this.elements.modelSelector.value;
        let html = '';
        let n = 0;
        let curIdx = -1;
        for (const provider of Object.keys(this.modelData || {}).sort()) {
            const models = (this.modelData[provider] || []).filter((m) => !q || m.toLowerCase().includes(q) || provider.toLowerCase().includes(q));
            if (!models.length) continue;
            html += `<div class="model-group" role="presentation"><span class="avatar" aria-hidden="true">${esc(provider.charAt(0))}</span>${esc(provider)}</div>`;
            for (const m of models) {
                const v = `${provider}:${m}`;
                const sel = v === current;
                if (sel) curIdx = n;
                html += `<button type="button" class="model-opt" role="option" id="mo-${n}" aria-selected="${sel}" data-value="${esc(v)}"><span class="grow">${esc(m)}</span>${sel ? icon('check') : ''}</button>`;
                n++;
            }
        }
        if (!n) html = `<div class="empty">${q ? 'ไม่พบโมเดลที่ค้นหา' : 'ยังไม่มีโมเดล · เพิ่มผู้ให้บริการหรือโมเดลด้านล่าง'}</div>`;
        list.innerHTML = html;
        this.pickerIndex = curIdx >= 0 && !q ? curIdx : (n ? 0 : -1);
        const opts = [...list.querySelectorAll('.model-opt')];
        if (opts.length) {
            this.highlightModel(opts);
            if (curIdx >= 0 && !q) opts[curIdx].scrollIntoView({ block: 'center' });
        }
    },

    /** Fill the (hidden) model <select> from {provider_id: [models]}; value is "provider:model". */
    renderModelOptions(data, selected) {
        const sel = this.elements.modelSelector;
        this.modelData = data || {};
        const prev = sel.value;
        sel.innerHTML = '';
        let count = 0;
        for (const provider of Object.keys(this.modelData).sort()) {
            const models = this.modelData[provider] || [];
            if (!models.length) continue;
            const group = document.createElement('optgroup');
            group.label = provider;
            models.forEach((model) => {
                const opt = document.createElement('option');
                opt.value = `${provider}:${model}`;
                opt.textContent = model;
                group.appendChild(opt);
                count++;
            });
            sel.appendChild(group);
        }
        if (!count) {
            sel.innerHTML = '<option value="">ยังไม่มีโมเดล</option>';
            this.updateModelLabel();
            return;
        }
        const wanted = selected || prev;
        if (wanted && [...sel.options].some((o) => o.value === wanted)) sel.value = wanted;
        this.updateModelLabel();
        if (this.picker && this.picker.isOpen()) this.renderModelList();
    },

    /** Returns {provider, model} from the selector, or {} when nothing is selectable. */
    getSelectedModel() {
        const v = this.elements.modelSelector ? this.elements.modelSelector.value : '';
        const i = v.indexOf(':');
        return i < 0 ? {} : { provider: v.slice(0, i), model: v.slice(i + 1) };
    },

    isWebSearchActive() {
        return this.elements.webSearchBtn.classList.contains('active');
    },

    /** Send button doubles as the Stop button while a run is streaming. */
    setStreaming(on) {
        this.streaming = on;
        const btn = this.elements.sendBtn;
        btn.classList.toggle('stop', on);
        btn.title = on ? 'หยุด' : 'ส่ง';
        btn.setAttribute('aria-label', on ? 'หยุด' : 'ส่ง');
        btn.innerHTML = icon(on ? 'stop' : 'arrow-up');
        this.elements.composerBox.setAttribute('aria-busy', String(on));
        this.updateSendState();
    },

    /* ── history ─────────────────────────────────────────────────── */
    parseDate(s) {
        if (!s) return new Date(0);
        const iso = /[zZ]|[+-]\d\d:?\d\d$/.test(s) ? s : s.replace(' ', 'T') + 'Z';   // SQLite stores UTC
        const d = new Date(iso);
        return isNaN(d) ? new Date(0) : d;
    },

    groupOf(date) {
        const startOfDay = (d) => new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime();
        const days = Math.round((startOfDay(new Date()) - startOfDay(date)) / 86400000);
        if (days <= 0) return 'วันนี้';
        if (days === 1) return 'เมื่อวาน';
        if (days <= 7) return '7 วันที่ผ่านมา';
        return 'เก่ากว่า';
    },

    renderHistory(chats, activeChatId, onSelect, onDelete) {
        const root = this.elements.historyList;
        root.innerHTML = '';
        if (!chats || chats.length === 0) {
            root.innerHTML = '<p class="empty">ยังไม่มีประวัติการแชท<br>เริ่มคุยกับ BookMind ได้เลย</p>';
            return;
        }
        const order = ['วันนี้', 'เมื่อวาน', '7 วันที่ผ่านมา', 'เก่ากว่า'];
        const groups = new Map(order.map((g) => [g, []]));
        chats.forEach((c) => groups.get(this.groupOf(this.parseDate(c.updated_at || c.created_at))).push(c));

        order.forEach((g) => {
            const items = groups.get(g);
            if (!items.length) return;
            const sec = document.createElement('section');
            sec.className = 'history-group';
            sec.setAttribute('aria-label', g);
            sec.innerHTML = `<h3 class="history-label">${g}</h3>`;
            items.forEach((chat) => {
                const row = document.createElement('div');
                row.className = 'history-item' + (chat.id === activeChatId ? ' active' : '');
                const open = document.createElement('button');
                open.type = 'button';
                open.className = 'history-open';
                if (chat.id === activeChatId) open.setAttribute('aria-current', 'true');
                open.innerHTML = `<span class="history-title">${esc(chat.title || 'แชทใหม่')}</span>`;
                open.title = chat.title || '';
                open.addEventListener('click', () => onSelect(chat.id));
                const del = document.createElement('button');
                del.type = 'button';
                del.className = 'history-del';
                del.setAttribute('aria-label', `ลบแชท ${chat.title || ''}`.trim());
                del.title = 'ลบแชท';
                del.innerHTML = icon('trash');
                del.addEventListener('click', (e) => { e.stopPropagation(); onDelete(chat.id); });
                row.append(open, del);
                sec.appendChild(row);
            });
            root.appendChild(sec);
        });
    },

    /* ── thread ──────────────────────────────────────────────────── */
    showHero() {
        this.elements.chatMessages.appendChild($('heroTemplate').content.cloneNode(true));
        this.elements.main.classList.add('is-empty');
    },

    hideHero() {
        const hero = $('welcomeHero');
        if (hero) hero.remove();
        this.elements.main.classList.remove('is-empty');
    },

    /** Send is greyed out while the box is empty (it stays enabled as Stop during a run). */
    updateSendState() {
        const { sendBtn, queryInput } = this.elements;
        sendBtn.disabled = !this.streaming && !queryInput.value.trim();
    },

    clearChat() {
        this.elements.chatMessages.innerHTML = '';
        this.showHero();
        this.sourcesOwner = null;
        this.renderSources([]);
        this.closeSources();
        this.stick = true;
        this.elements.scrollDownBtn.hidden = true;
    },

    escapeHtml: esc,

    addUserMessage(text, fileInfo = null, animate = true) {
        this.hideHero();

        const el = document.createElement('div');
        el.className = 'message message-user' + (animate ? ' enter' : '');
        let html = '';
        if (fileInfo && fileInfo.name) {
            html += `<div class="file-attachment-badge">${icon('paperclip')} <span>${esc(fileInfo.name)}</span></div>`;
            if (fileInfo.type && fileInfo.type.startsWith('image/') && fileInfo.dataUrl) {
                html += `<div class="file-preview-image"><img src="${fileInfo.dataUrl}" alt="${esc(fileInfo.name)}"></div>`;
            }
        }
        html += `<div class="user-text">${esc(text)}</div>`;
        el.innerHTML = `<div class="bubble">${html}</div>`;
        this.elements.chatMessages.appendChild(el);
        this.scrollToBottom(true);
    },

    addAIMessage(animate = true) {
        this.hideHero();

        const messageEl = document.createElement('div');
        messageEl.className = 'message message-ai' + (animate ? ' enter' : '');

        const body = document.createElement('div');
        body.className = 'msg-body';

        const thoughtEl = document.createElement('div');
        thoughtEl.className = 'thought-trace';
        thoughtEl.hidden = true;
        thoughtEl.innerHTML = '<span class="dots" aria-hidden="true"><i></i><i></i><i></i></span><span class="thought-text">กำลังคิด...</span>';

        // live tool timeline for this answer (filled by Chat.processEvent)
        const stepsEl = document.createElement('div');
        stepsEl.className = 'agentic-steps';

        const contentEl = document.createElement('div');
        contentEl.className = 'message-content md';

        const sourcesEl = document.createElement('div');
        sourcesEl.className = 'msg-sources';
        sourcesEl.hidden = true;

        body.append(thoughtEl, stepsEl, contentEl, sourcesEl);
        messageEl.appendChild(body);
        this.elements.chatMessages.appendChild(messageEl);
        this.scrollToBottom(true);

        return { messageEl: body, rootEl: messageEl, contentEl, thoughtEl, stepsEl, sourcesEl };
    },

    /* ── sources ─────────────────────────────────────────────────── */
    sourceIcon(kind) { return kind === 'web' ? 'globe' : kind === 'attachment' ? 'paperclip' : 'book-open'; },

    /** Attach the sources of one answer: citation chips under the message + its slice of the panel. */
    setMessageSources(rootEl, sources) {
        rootEl._sources = sources || [];
        const box = rootEl.querySelector('.msg-sources');
        if (!box) return;
        box.innerHTML = '';
        box.hidden = !rootEl._sources.length;
        if (rootEl._sources.length) {
            const label = document.createElement('span');
            label.className = 'msg-sources-label';
            label.textContent = 'แหล่งอ้างอิง';
            box.appendChild(label);
            rootEl._sources.forEach((s, i) => {
                const rank = s.rank || (i + 1);
                const b = document.createElement('button');
                b.type = 'button';
                b.className = 'source-chip';
                b.dataset.id = rank;
                b.title = s.title || '';
                b.innerHTML = `<span class="num-badge">${rank}</span><span class="src-label">${esc(s.title || 'ไม่ระบุ')}</span>`;
                box.appendChild(b);
            });
        }
        this.sourcesOwner = rootEl;
        this.renderSources(rootEl._sources);
    },

    /** Render the sources panel (numbered cards). Safe to call repeatedly. */
    renderSources(sources) {
        this.currentSources = sources || [];
        const list = this.elements.sourcesList;
        list.innerHTML = '';
        if (!this.currentSources.length) {
            list.innerHTML = '<p class="empty">ยังไม่มีแหล่งอ้างอิงในแชตนี้<br>เมื่อ BookMind ค้นหนังสือ แหล่งที่ใช้จะแสดงที่นี่</p>';
            return;
        }
        this.currentSources.forEach((src, i) => {
            const rank = src.rank || (i + 1);
            const card = document.createElement('article');
            card.className = 'source-card';
            card.id = `source-card-${rank}`;
            const safeUrl = /^https?:\/\//i.test(src.url || '') ? src.url : '';
            const link = safeUrl
                ? `<a class="source-link" href="${esc(safeUrl)}" target="_blank" rel="noopener noreferrer">${esc(safeUrl)}</a>`
                : '';
            const score = typeof src.score === 'number' ? `<span class="pill">${Math.round(src.score * 100)}%</span>` : '';
            card.innerHTML = `
                <header class="source-head">
                    <span class="num-badge">${rank}</span>
                    <h3 class="source-title">${icon(this.sourceIcon(src.kind))}<span>${esc(src.title || 'ไม่ระบุ')}</span></h3>
                    ${score}
                </header>
                ${link}
                <p class="source-text">${esc(src.text || '')}</p>`;
            list.appendChild(card);
        });
    },

    openSources(sources, rank = null) {
        const E = this.elements;
        if (Array.isArray(sources)) this.renderSources(sources);
        else if (!E.sourcesList.childElementCount) this.renderSources([]);   // opening before any answer: say so, do not show a blank panel
        E.sourcesPanel.inert = false;
        E.app.classList.add('sources-open');
        E.sourcesToggle.setAttribute('aria-expanded', 'true');
        if (rank != null) {
            const card = $(`source-card-${rank}`);
            if (card) {
                card.scrollIntoView({ behavior: 'smooth', block: 'center' });
                card.classList.remove('highlight-animation');
                void card.offsetWidth;   // restart the animation
                card.classList.add('highlight-animation');
            }
        }
    },

    closeSources(focusToggle = false) {
        const E = this.elements;
        E.sourcesPanel.inert = true;
        E.app.classList.remove('sources-open');
        E.sourcesToggle.setAttribute('aria-expanded', 'false');
        if (focusToggle) E.sourcesToggle.focus();
    },

    toggleSources() {
        this.elements.app.classList.contains('sources-open') ? this.closeSources() : this.openSources();
    },
};
