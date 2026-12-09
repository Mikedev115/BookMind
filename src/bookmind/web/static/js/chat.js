/**
 * Chat Module - streaming of one agent run: tool timeline, reasoning, tokens, sources
 *
 * SSE events handled: chat_id, session_init, status, step_start, token, reasoning,
 * tool_call, tool_result, sources, retry, error, cancelled, done
 *
 * Streaming mechanics (kept from the original): tokens are appended to run.stepText and the *current answer
 * element only* is re-rendered at most once per animation frame; the rest of the thread is never touched.
 */
import { UI, copyText } from './ui.js?v=9';
import { Usage } from './usage.js?v=2';
import { icon } from './icons.js?v=1';

const TOOL_ICONS = {
    search_books: 'library',
    read_book: 'book-open',
    list_books: 'list',
    web_search: 'globe',
    web_fetch: 'link',
    read_attachment: 'paperclip',
};
const TOOL_LABELS = {
    search_books: 'ค้นคลังหนังสือ',
    read_book: 'อ่านหนังสือ',
    list_books: 'ดูรายการหนังสือ',
    web_search: 'ค้นเว็บ',
    web_fetch: 'เปิดหน้าเว็บ',
    read_attachment: 'อ่านไฟล์แนบ',
};

function argsToText(args, max) {
    if (args == null) return '';
    if (typeof args === 'string') {
        try { args = JSON.parse(args); } catch { return args.slice(0, max); }
    }
    if (typeof args !== 'object') return String(args).slice(0, max);
    for (const key of ['query', 'queries', 'url', 'title', 'book', 'id', 'find']) {
        if (args[key] != null) {
            const v = Array.isArray(args[key]) ? args[key].join(' | ') : String(args[key]);
            return v.slice(0, max);
        }
    }
    const raw = JSON.stringify(args);
    return raw === '{}' ? '' : raw.slice(0, max);
}
const summarizeArgs = (args) => argsToText(args, 80);

function el(tag, className, text) {
    const e = document.createElement(tag);
    if (className) e.className = className;
    if (text != null) e.textContent = text;
    return e;
}

function fmtSeconds(sec) {
    const n = Number(sec);
    return Number.isFinite(n) ? `${n.toFixed(n < 10 ? 2 : 1)}s` : '';
}

/* Code blocks / tables / links get their final markup straight from the markdown renderer, so the per-frame
   streaming render is a single innerHTML with no DOM post-processing. */
const escHtml = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
if (window.marked && marked.use) {
    marked.use({
        renderer: {
            code(code, infostring) {
                const text = typeof code === 'object' && code !== null ? code.text : code;   // marked >= 13 passes a token
                const lang = ((typeof code === 'object' && code !== null ? code.lang : infostring) || '').split(/\s/)[0];
                return `<div class="codeblock"><div class="code-head"><span class="code-lang">${escHtml(lang || 'code')}</span>` +
                    `<button type="button" class="code-copy" aria-label="คัดลอกโค้ด"><span>คัดลอก</span></button></div>` +
                    `<pre><code${lang ? ` class="language-${escHtml(lang)}"` : ''}>${escHtml(text)}</code></pre></div>`;
            },
            table(header, body) {
                return `<div class="table-wrap"><table><thead>${header}</thead><tbody>${body}</tbody></table></div>`;
            },
        },
    });
}
if (window.DOMPurify) {
    DOMPurify.addHook('afterSanitizeAttributes', (node) => {
        if (node.tagName === 'A' && node.hasAttribute('href')) { node.setAttribute('target', '_blank'); node.setAttribute('rel', 'noopener noreferrer'); }
    });
}

/** [n] -> citation chips, but never inside code spans / fences. */
function linkCitations(text, total) {
    return text.split(/(```[\s\S]*?```|`[^`\n]*`)/).map((part, i) => {
        if (i % 2) return part;
        return part.replace(/\[(\d+)\]/g, (match, id) => {
            const n = parseInt(id, 10);
            return n > 0 && n <= (total || 0)
                ? `<button type="button" class="cite" data-id="${n}" aria-label="แหล่งอ้างอิง ${n}">${n}</button>`
                : match;
        });
    }).join('');
}

export const Chat = {
    totalSources: 0,
    sourceMap: new Map(),

    /** Markdown -> sanitized HTML with clickable [n] citations (validated against the number of known sources). */
    renderAnswer(text, total) {
        const html = marked.parse(linkCitations(text, total));
        return window.DOMPurify ? DOMPurify.sanitize(html) : html;
    },

    /** Render markdown into one element (used for saved messages and the final pass of a run). */
    paint(target, text, total) {
        target.innerHTML = this.renderAnswer(text, total);
    },

    /**
     * Start of the first block that can no longer change while text is still streaming in, or `from` if none.
     * A safe boundary is a blank line outside a code fence whose next line starts a plain block (not indented, not a list
     * item), so finished blocks can be rendered once and never touched again.
     */
    safeSplit(text, from) {
        let fence = false, safe = from, pos = 0;
        const lines = text.split('\n');
        for (let i = 0; i < lines.length - 1; i++) {
            const line = lines[i];
            pos += line.length + 1;                       // start of line i+1
            if (/^ {0,3}(```|~~~)/.test(line)) fence = !fence;
            if (fence || line.trim() !== '') continue;    // not a blank line
            const next = lines[i + 1];
            if (i + 1 === lines.length - 1 && next === '') continue;
            if (next === '' || /^[\s>]/.test(next) || /^([-*+]|\d+[.)])\s/.test(next) || /^\s*$/.test(next)) continue;
            if (/^\[[^\]]+\]:/.test(next)) continue;      // link reference definitions
            if (pos > safe) safe = pos;
        }
        return safe;
    },

    /** Streaming render: commit finished blocks once, re-render only the growing tail block. */
    renderStream(run) {
        const text = run.stepText;
        if (!run.tailEl || !run.tailEl.isConnected) {
            run.contentEl.innerHTML = '';
            run.tailEl = el('div', 'md-tail');
            run.contentEl.appendChild(run.tailEl);
            run.committed = 0;
        }
        const split = this.safeSplit(text, run.committed);
        if (split > run.committed) {
            const tmp = document.createElement('div');
            tmp.innerHTML = this.renderAnswer(text.slice(run.committed, split), this.totalSources);
            run.tailEl.before(...tmp.childNodes);
            run.committed = split;
        }
        const tail = text.slice(run.committed);
        run.tailEl.innerHTML = tail ? this.renderAnswer(tail, this.totalSources) : '';
    },

    /**
     * Read the SSE stream of one run and render it.
     * parts = { contentEl, thoughtEl, messageEl, stepsEl, rootEl, sourcesEl } from UI.addAIMessage().
     */
    async handleStream(reader, parts, onChatId) {
        const run = this.newRun(parts, onChatId);
        const decoder = new TextDecoder();
        let buffer = '';
        let currentEvent = null;

        this.setThought(run, 'กำลังคิด...');

        try {
            while (true) {
                const { done, value } = await reader.read();
                if (done) break;

                buffer += decoder.decode(value, { stream: true });
                const lines = buffer.split(/\r?\n/);
                buffer = lines.pop();

                for (const line of lines) {
                    if (line.startsWith('event:')) {
                        currentEvent = line.slice(6).trim();
                    } else if (line.startsWith('data:') && currentEvent) {
                        let data;
                        try {
                            data = JSON.parse(line.slice(5).trim());
                        } catch (e) {
                            console.warn('SSE Parse Error:', e, line);
                            currentEvent = null;
                            continue;
                        }
                        this.processEvent(currentEvent, data, run);
                        currentEvent = null;
                    }
                }
            }
        } catch (err) {
            this.finishRun(run);
            throw err;
        }
        this.finishRun(run);
        return run;
    },

    newRun(parts, onChatId) {
        this.totalSources = 0;
        this.sourceMap = new Map();
        return {
            ...parts,
            onChatId,
            stepText: '',       // text streamed in the current step
            step: 0,
            markers: new Set(),
            rows: new Map(),    // tool call id -> step element
            reasoning: new Map(), // step -> {details, textEl}
            renderQueued: false,
            finished: false,
            gotDone: false,
        };
    },

    setThought(run, text) {
        if (!run.thoughtEl) return;
        run.thoughtEl.hidden = false;
        run.thoughtEl.querySelector('.thought-text').textContent = text;
    },

    hideThought(run) {
        if (run.thoughtEl) run.thoughtEl.hidden = true;
    },

    scheduleRender(run) {
        if (run.renderQueued) return;
        run.renderQueued = true;
        requestAnimationFrame(() => {
            if (!run.renderQueued) return;   // already flushed by renderNow
            run.renderQueued = false;
            this.renderStream(run);
            UI.scrollToBottom();
        });
    },

    /** Flush now. final = one clean full render (end of run); otherwise rebuild the streaming structure (e.g. new sources). */
    renderNow(run, final = false) {
        run.renderQueued = false;
        if (final) {
            this.paint(run.contentEl, run.stepText, this.totalSources);
            run.tailEl = null;
        } else {
            run.tailEl = null;   // forces a rebuild so citation chips are re-validated
            this.renderStream(run);
        }
    },

    addMarker(run, step) {
        if (run.markers.has(step)) return;
        run.markers.add(step);
        run.stepsEl.appendChild(el('div', 'agent-step-marker', `รอบที่ ${step}`));
    },

    /** A collapsible, flat tool-step chip. */
    makeStep() {
        const row = el('div', 'step');
        const head = el('button', 'step-head');
        head.type = 'button';
        head.tabIndex = -1;
        head.setAttribute('aria-expanded', 'false');
        const ic = el('span', 'step-icon');
        const label = el('span', 'step-label');
        const title = el('span', 'step-title');
        const time = el('span', 'step-time');
        const chev = el('span', 'step-chev');
        chev.innerHTML = icon('chevron-down');
        head.append(ic, label, title, time, chev);
        const body = el('div', 'step-body');
        body.hidden = true;
        row.append(head, body);
        head.addEventListener('click', () => {
            if (!row.classList.contains('has-body')) return;
            const open = !row.classList.contains('open');
            row.classList.toggle('open', open);
            head.setAttribute('aria-expanded', String(open));
            body.hidden = !open;
        });
        return row;
    },

    setStepIcon(row, name, spin = false) {
        row.querySelector('.step-icon').innerHTML = icon(name, spin ? 'spin' : '');
    },

    processEvent(event, data, run) {
        switch (event) {
            case 'chat_id':
                if (run.onChatId) run.onChatId(data.chat_id);
                break;

            case 'session_init':
                break;

            case 'status':
                if (!run.stepText) this.setThought(run, data.message);
                break;

            case 'step_start':
                run.step = data.step;
                // Step markers only when there is more than one step
                if (data.step > 1) {
                    if (!run.markers.has(1)) {
                        run.markers.add(1);
                        run.stepsEl.prepend(el('div', 'agent-step-marker', 'รอบที่ 1'));
                    }
                    this.addMarker(run, data.step);
                }
                if (!run.stepText) this.setThought(run, data.final ? 'กำลังสรุปคำตอบ...' : (data.step > 1 ? `กำลังคิด (รอบที่ ${data.step})...` : 'กำลังคิด...'));
                break;

            case 'reasoning': {
                let r = run.reasoning.get(data.step);
                if (!r) {
                    const details = el('details', 'reasoning-block');
                    details.appendChild(el('summary', null, 'ความคิดของโมเดล'));
                    const textEl = el('div', 'reasoning-text');
                    details.appendChild(textEl);
                    run.stepsEl.appendChild(details);
                    r = { details, textEl };
                    run.reasoning.set(data.step, r);
                }
                r.textEl.textContent += data.text;
                break;
            }

            case 'token':
                this.hideThought(run);
                run.stepText += data.text;
                this.scheduleRender(run);
                break;

            case 'tool_call': {
                // Text written before a tool call is narration, not the answer: move it into the timeline.
                if (run.stepText.trim()) {
                    run.stepsEl.appendChild(el('div', 'agent-narration', run.stepText.trim()));
                }
                run.stepText = '';
                run.contentEl.innerHTML = '';
                run.tailEl = null;
                const name = data.name || 'tool';
                const row = this.makeStep();
                row.classList.add('running');
                row.dataset.name = name;
                row._args = data.arguments;
                this.setStepIcon(row, 'loader', true);
                row.querySelector('.step-label').textContent = TOOL_LABELS[name] || name;
                const summary = summarizeArgs(data.arguments);
                row.querySelector('.step-title').textContent = summary ? '· ' + summary : '· กำลังทำงาน…';
                run.stepsEl.appendChild(row);
                run.rows.set(data.id, row);
                this.setThought(run, `กำลังเรียก ${TOOL_LABELS[name] || name}...`);
                UI.scrollToBottom();
                break;
            }

            case 'tool_result': {
                let row = run.rows.get(data.id);
                if (!row) {   // result without a call (should not happen): still show it
                    row = this.makeStep();
                    run.stepsEl.appendChild(row);
                }
                this.fillToolRow(row, data);
                this.setThought(run, 'กำลังคิด...');
                UI.scrollToBottom();
                break;
            }

            case 'sources': {
                (data.sources || []).forEach((s, i) => {
                    this.sourceMap.set(s.rank || (this.sourceMap.size + i + 1), s);
                });
                this.totalSources = Math.max(data.total || 0, this.sourceMap.size);
                UI.setMessageSources(run.rootEl, [...this.sourceMap.entries()].sort((a, b) => a[0] - b[0]).map((e) => e[1]));
                if (run.stepText) this.renderNow(run);   // re-validate [n] badges
                break;
            }

            case 'retry': {
                const b = this.alert('warn', 'refresh',
                    `เชื่อมต่อโมเดลไม่สำเร็จ ลองใหม่ครั้งที่ ${data.attempt} ใน ${Number(data.delay || 0).toFixed(1)}s`);
                if (data.error) {
                    const small = el('small', null, String(data.error).slice(0, 300));
                    b.lastElementChild.appendChild(small);
                }
                run.stepsEl.appendChild(b);
                break;
            }

            case 'error':
                this.hideThought(run);
                run.contentEl.parentElement.appendChild(this.alert('error', 'alert-triangle', `เกิดข้อผิดพลาด: ${data.message || 'ไม่ทราบสาเหตุ'}`));
                break;

            case 'cancelled':
                this.hideThought(run);
                run.contentEl.parentElement.appendChild(this.alert('cancelled', 'circle-stop', 'หยุดการทำงานแล้ว'));
                break;

            case 'done':
                run.gotDone = true;
                if (run.stepText) this.renderNow(run, true);
                this.hideThought(run);
                this.renderTiming(data, run.messageEl, run.stepText || run.contentEl.innerText);
                Usage.add(data.usage);
                break;
        }
    },

    fillToolRow(row, data) {
        const failed = !!data.error;
        const name = data.name || row.dataset.name || '';
        row.classList.remove('running');
        row.classList.add(failed ? 'error' : 'done');
        this.setStepIcon(row, failed ? 'alert-circle' : (TOOL_ICONS[name] || 'wrench'));
        row.querySelector('.step-label').textContent = TOOL_LABELS[name] || name || 'tool';
        row.querySelector('.step-title').textContent = data.title ? '· ' + data.title : '';
        row.querySelector('.step-time').textContent = fmtSeconds(data.duration);

        // expandable details: arguments, full result title, error
        const args = argsToText(data.arguments != null ? data.arguments : row._args, 400);
        const body = row.querySelector('.step-body');
        body.innerHTML = '';
        const add = (k, v) => {
            if (!v) return;
            const dl = el('dl');
            dl.append(el('dt', null, k), el('dd', null, v));
            body.appendChild(dl);
        };
        add('คำค้น / พารามิเตอร์', args);
        add('ผลลัพธ์', data.title);
        if (failed && typeof data.error === 'string') add('ข้อผิดพลาด', data.error.slice(0, 300));
        const has = body.childElementCount > 0;
        row.classList.toggle('has-body', has);
        row.querySelector('.step-head').tabIndex = has ? 0 : -1;
    },

    alert(kind, iconName, text) {
        const a = el('div', `banner ${kind}`);
        a.setAttribute('role', kind === 'error' ? 'alert' : 'status');
        a.insertAdjacentHTML('afterbegin', icon(iconName));
        a.appendChild(el('span', null, text));
        return a;
    },

    /** Stream ended (normally, aborted or broken): freeze any rows still spinning. */
    finishRun(run) {
        if (run.finished) return;
        run.finished = true;
        this.hideThought(run);
        if (run.renderQueued || run.stepText) this.renderNow(run, true);
        run.rows.forEach((row) => {
            if (row.classList.contains('running')) {
                row.classList.remove('running');
                row.classList.add('error');
                this.setStepIcon(row, 'ban');
                row.querySelector('.step-title').textContent = '· ถูกหยุดก่อนเสร็จ';
            }
        });
    },

    /** Re-render the saved tool timeline of an old message (from message metadata). */
    renderSavedTimeline(meta, stepsEl) {
        const timeline = (meta && meta.timeline) || [];
        let lastStep = null;
        const multiStep = new Set(timeline.map((t) => t.step)).size > 1;
        timeline.forEach((t) => {
            if (multiStep && t.step !== lastStep) {
                stepsEl.appendChild(el('div', 'agent-step-marker', `รอบที่ ${t.step}`));
                lastStep = t.step;
            }
            const row = this.makeStep();
            row.dataset.name = t.name || '';
            this.fillToolRow(row, t);
            stepsEl.appendChild(row);
        });
    },

    /** Action row under an answer: copy + a quiet line of run stats. */
    renderTiming(data, messageEl, textToCopy) {
        const actions = el('div', 'msg-actions');
        const copyBtn = el('button', 'icon-btn');
        copyBtn.type = 'button';
        copyBtn.title = 'คัดลอกคำตอบ';
        copyBtn.setAttribute('aria-label', 'คัดลอกคำตอบ');
        copyBtn.innerHTML = icon('copy');
        copyBtn.addEventListener('click', async () => {
            if (await copyText(textToCopy || '')) {
                copyBtn.innerHTML = icon('check');
                copyBtn.title = 'คัดลอกแล้ว';
                setTimeout(() => { copyBtn.innerHTML = icon('copy'); copyBtn.title = 'คัดลอกคำตอบ'; }, 2000);
            }
        });
        actions.appendChild(copyBtn);

        const bits = [];
        const total = data.total_time || data.duration || 0;
        if (total) bits.push(`${parseFloat(total).toFixed(1)} วินาที`);
        if (data.tool_calls) bits.push(`เครื่องมือ ${data.tool_calls} ครั้ง`);
        if (data.steps > 1) bits.push(`${data.steps} รอบ`);
        const who = data.model || data.provider;
        if (who) bits.push(String(who).split('/').pop());
        if (bits.length) {
            const meta = el('span', 'msg-meta', bits.join(' · '));
            meta.title = `${data.provider || ''} ${data.model || ''}`.trim();
            actions.appendChild(meta);
        }
        messageEl.appendChild(actions);
        UI.scrollToBottom();
    },
};
