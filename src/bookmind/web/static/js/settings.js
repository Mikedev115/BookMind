/* Settings page — every page of it, wired to the API the server already exposes.
 *
 *   GET/POST /api/settings      every saved value (the page never invents a default it cannot show)
 *   GET      /api/rag-models    what the embedder/reranker/index really use, and what is installed
 *   GET      /api/providers     providers (no keys), POST .../test and .../models/refresh
 *   GET      /api/llm-models    {provider: [model, …]} for the model picker
 *   GET      /api/tools         tool catalog + which ones are switched off
 *   GET      /api/tokenize      one sample of the tokenizer in use (BM25 page)
 *   POST     /api/v1/admin/index  rebuild the index in the process that holds the store
 *
 * A value is only written on "บันทึก"; the bar at the bottom names how many are waiting.
 */
import { icon, esc } from './icons.js?v=1';
import { toast } from './toast.js?v=1';
import { confirmDialog } from './confirm.js?v=1';
import { openProviderSheet, PROVIDERS_CHANGED } from './providers_ui.js?v=3';

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

const NAV = [
    { label: 'เริ่มต้น', items: [{ id: 'overview', label: 'ภาพรวม', icon: 'cpu' }] },
    { label: 'โมเดล', items: [
        { id: 'llm', label: 'ตัวตอบ (LLM)', icon: 'message' },
        { id: 'embedding', label: 'Embedding', icon: 'layers' },
        { id: 'reranker', label: 'Reranker', icon: 'list' },
        { id: 'providers', label: 'ผู้ให้บริการ', icon: 'server' },
    ] },
    { label: 'การค้นหา', items: [
        { id: 'search', label: 'การค้นหา', icon: 'search' },
        { id: 'bm25', label: 'BM25 และตัวตัดคำ', icon: 'type' },
        { id: 'index', label: 'ดัชนีและข้อมูล', icon: 'database' },
    ] },
    { label: 'เอเจนต์', items: [
        { id: 'agent', label: 'Agent', icon: 'brain' },
        { id: 'tools', label: 'เครื่องมือ', icon: 'wrench' },
        { id: 'persona', label: 'บทบาท', icon: 'user-circle' },
    ] },
    { label: 'แอป', items: [
        { id: 'appearance', label: 'การแสดงผล', icon: 'sun' },
        { id: 'about', label: 'เกี่ยวกับและวินิจฉัย', icon: 'info' },
    ] },
];
const PAGE_LABEL = Object.fromEntries(NAV.flatMap((g) => g.items.map((it) => [it.id, it.label])));
const TONE_LABEL = { polite: 'สุภาพ', formal: 'เป็นทางการ', friendly: 'เป็นกันเอง', concise: 'กระชับ', detailed: 'ละเอียด', humorous: 'สนุกสนาน', serious: 'จริงจัง', empathetic: 'ให้กำลังใจ', creative: 'สร้างสรรค์', neutral: 'ทั่วไป' };
const LANG_LABEL = { th: 'ไทย', en: 'English', zh: '中文', ja: '日本語' };

const state = {
    settings: {}, rag: null, providers: [], models: {}, llmDefault: null,
    tools: null, personas: null, docs: [], about: null,
};
const draft = new Map();          // key -> value, only the keys the person changed
let current = 'overview';
let saving = false;

/* ── data ─────────────────────────────────────────────────────────── */
async function getJSON(url, options) {
    const res = await fetch(url, options);
    if (!res.ok) throw new Error(`${url} → ${res.status}`);
    return res.json();
}

async function loadAll() {
    const settled = await Promise.allSettled([
        getJSON('/api/settings'),
        getJSON('/api/rag-models'),
        getJSON('/api/providers'),
        getJSON('/api/llm-models'),
        getJSON('/api/llm-default'),
        getJSON('/api/tools'),
        getJSON('/api/personas'),
        getJSON('/api/documents'),
        getJSON('/api/about'),
    ]);
    const [settings, rag, providers, models, llmDefault, tools, personas, docs, about] = settled.map((r) => (r.status === 'fulfilled' ? r.value : null));
    Object.assign(state, {
        settings: settings || {}, rag, providers: Array.isArray(providers) ? providers : [],
        models: models || {}, llmDefault, tools, personas, docs: (docs && docs.documents) || [],
        about,
    });
    if (state.about && $('#railVersion')) $('#railVersion').textContent = `ตั้งค่า · ${state.about.version}`;
}

/* ── values ───────────────────────────────────────────────────────── */
const setting = (key, fallback = '') => (draft.has(key) ? draft.get(key) : (state.settings[key] ?? fallback));
const numSetting = (key, fallback) => {
    const v = parseFloat(setting(key, fallback));
    return Number.isFinite(v) ? v : fallback;
};
const providerById = (id) => state.providers.find((p) => p.id === id) || null;
const SOURCE_LABEL = { db: 'ตั้งไว้ในหน้านี้', env: 'จาก .env', default: 'ค่าเริ่มต้นของระบบ' };

function size(bytes) {
    if (!bytes) return '';
    return bytes >= 1024 ** 3 ? `${(bytes / 1024 ** 3).toFixed(1)} GB` : `${Math.round(bytes / 1024 ** 2)} MB`;
}

function shownModel(kind) {
    const key = kind === 'embedding' ? 'embedding_model' : 'reranker_model';
    if (draft.has(key) && draft.get(key)) return { model: draft.get(key), pending: true };
    const live = kind === 'embedding'
        ? (state.rag && state.rag.embedding && state.rag.embedding.model)
        : (state.rag && state.rag.reranker && state.rag.reranker.model);
    return { model: live || '', pending: false };
}

function llmCurrent() {
    const provider = setting('gen_provider') || (state.llmDefault && state.llmDefault.provider) || 'llamacpp';
    const model = setting('gen_model') || (state.llmDefault && state.llmDefault.model) || '';
    return { provider, model };
}

function pageHead(title, lead) {
    return `<div class="page-head"><h1>${title}</h1><p>${lead}</p></div>`;
}

/* ── nav + routing ────────────────────────────────────────────────── */
function renderNav(filter = '') {
    const q = filter.trim().toLowerCase();
    const nav = $('#railNav');
    let html = '';
    let hits = 0;
    NAV.forEach((group) => {
        const items = group.items.filter((it) => !q || it.label.toLowerCase().includes(q));
        if (!items.length) return;
        hits += items.length;
        html += `<div class="rail-group"><div class="rail-label">${group.label}</div>`;
        items.forEach((it) => {
            const bad = it.id === 'index' && state.rag && !state.rag.index_matches_embedding;
            html += `<button class="rail-item" type="button" data-page="${it.id}"${it.id === current ? ' aria-current="page"' : ''}>
                ${icon(it.icon)}<span>${it.label}</span>${bad ? '<span class="mark" title="ดัชนีไม่ตรงกับ Embedding">!</span>' : ''}
            </button>`;
        });
        html += '</div>';
    });
    nav.innerHTML = hits ? html : `<p class="rail-empty">ไม่พบหัวข้อที่ตรงกับ “${esc(filter)}”</p>`;
}

const VIEWS = {};
function route(id) {
    if (!VIEWS[id]) id = 'overview';
    current = id;
    renderNav($('#navSearch').value);
    $('#crumb').textContent = PAGE_LABEL[id] || '';
    document.title = `ตั้งค่า · ${PAGE_LABEL[id] || ''} | BookMind`;
    const view = $('#view');
    try {
        view.innerHTML = `<div class="page-in">${VIEWS[id]()}</div>`;
    } catch (err) {
        console.error(err);
        view.innerHTML = `<div class="hint warn">${icon('alert-triangle')}<div>วาดหน้านี้ไม่สำเร็จ: ${esc(err.message)}</div></div>`;
    }
    window.scrollTo(0, 0);
    if (location.hash !== `#${id}`) history.replaceState(null, '', `#${id}`);
    afterRender(id);
}

/* ── unsaved changes ──────────────────────────────────────────────── */
function setDraft(key, value) {
    draft.set(key, value);
    syncSavebar();
}
function syncSavebar() {
    const bar = $('#savebar');
    const n = draft.size;
    bar.classList.toggle('on', n > 0);
    $('#dirtyCount').textContent = `${n} รายการ`;
    const st = $('#saveState');
    st.classList.toggle('dirty', n > 0);
    document.getElementById('saveStateText').textContent = n ? 'ยังไม่บันทึก' : 'บันทึกแล้ว';
}
async function saveAll() {
    if (!draft.size || saving) return;
    saving = true;
    const btn = $('#saveBtn');
    btn.disabled = true;
    btn.textContent = 'กำลังบันทึก…';
    try {
        const payload = Object.fromEntries(draft);
        await getJSON('/api/settings', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
        });
        Object.assign(state.settings, payload);
        draft.clear();
        syncSavebar();
        toast('บันทึกแล้ว — มีผลกับคำถามถัดไป');
        await loadAll();
        route(current);
    } catch (err) {
        toast(`บันทึกไม่สำเร็จ: ${err.message}`, 'bad');
    } finally {
        saving = false;
        btn.disabled = false;
        btn.textContent = 'บันทึก';
    }
}

/* ── controls shared by every page ───────────────────────────────── */
function syncRange(el) {
    const min = parseFloat(el.min) || 0;
    const max = parseFloat(el.max) || 100;
    const v = parseFloat(el.value) || 0;
    el.style.setProperty('--pct', `${((v - min) / (max - min)) * 100}%`);
}

function rangeBlock({ key, label, desc, min, max, step, value, badge, format }) {
    return `<div class="row-block">
        <div class="range-head">
            <label class="row-title" for="f-${key}">${label}</label>
            <span class="value-badge" data-badge="${key}">${format ? format(value) : value}</span>
        </div>
        <input type="range" id="f-${key}" data-key="${key}" min="${min}" max="${max}" step="${step}" value="${value}">
        <div class="row-desc">${desc}</div>
    </div>`;
}
/* ═══ ภาพรวม ═══════════════════════════════════════════════════════ */
VIEWS.overview = () => {
    const { provider, model } = llmCurrent();
    const p = providerById(provider);
    const rag = state.rag;
    const emb = rag && rag.embedding;
    const rer = rag && rag.reranker;
    const index = rag && rag.index;
    const shownEmb = shownModel('embedding');
    const shownRer = shownModel('reranker');
    const mismatch = !!(rag && index && index.embedding_model !== shownEmb.model);
    const down = state.providers.filter((x) => x.builtin && !x.available);
    const noKey = state.providers.filter((x) => x.requires_key && !x.has_key);

    const issues = [];
    if (mismatch) {
        issues.push(`<div class="issue"><span class="state warn">${icon('alert-triangle')}</span>
            <span class="txt">ดัชนีสร้างด้วย <b>${esc(index.embedding_model)}</b> แต่ Embedding ตอนนี้คือ <b>${esc(emb.model)}</b>
            <small>ค้นหาจะไม่คืนผลจนกว่าจะสร้างดัชนีใหม่</small></span>
            <button class="btn btn-primary btn-sm" type="button" data-page="index">สร้างดัชนีใหม่</button></div>`);
    }
    down.forEach((x) => issues.push(`<div class="issue"><span class="state warn">${icon('alert-triangle')}</span>
        <span class="txt">${esc(x.name)} ไม่ตอบ <small>${esc(x.base_url || '')}</small></span>
        <button class="btn btn-ghost btn-sm" type="button" data-page="providers">ตรวจสอบ</button></div>`));
    noKey.forEach((x) => issues.push(`<div class="issue"><span class="state warn">${icon('key')}</span>
        <span class="txt">${esc(x.name)} ยังไม่มีคีย์ <small>ใช้โมเดลของค่ายนี้ไม่ได้จนกว่าจะใส่คีย์</small></span>
        <button class="btn btn-ghost btn-sm" type="button" data-page="providers">ใส่คีย์</button></div>`));
    const problemCount = issues.length;
    if (!problemCount) {
        issues.push(`<div class="issue"><span class="state ok">${icon('check')}</span>
            <span class="txt">ทุกอย่างพร้อมใช้งาน <small>ไม่พบดัชนีที่ชนกับโมเดล หรือผู้ให้บริการที่ขาดการตั้งค่า</small></span></div>`);
    }

    return `${pageHead('ภาพรวม', 'สถานะที่หน้าแชทใช้อยู่ตอนนี้ และจุดที่ควรจัดการก่อน')}
    <div class="ov-grid">
        <button class="ov-card" type="button" data-page="llm">
            <span class="k">${icon('message')} ตัวตอบ</span>
            <span class="v">${esc(model || 'ยังไม่ได้เลือกโมเดล')}</span>
            <span class="s">${esc(provider)} ${p ? '· ' + (p.builtin ? 'ในเครื่อง' : 'คลาวด์') : ''}</span>
        </button>
        <button class="ov-card" type="button" data-page="embedding">
            <span class="k">${icon('layers')} Embedding</span>
            <span class="v mono">${esc(shownEmb.model || '—')}</span>
            <span class="s">${mismatch ? '<span class="pill pill-orange">ไม่ตรงกับดัชนี</span>' : '<span class="pill pill-green">ตรงกับดัชนี</span>'}</span>
        </button>
        <button class="ov-card" type="button" data-page="reranker">
            <span class="k">${icon('list')} Reranker</span>
            <span class="v mono">${esc(shownRer.model || '—')}</span>
            <span class="s">${scrRerankMode()}</span>
        </button>
        <button class="ov-card" type="button" data-page="index">
            <span class="k">${icon('database')} ดัชนี</span>
            <span class="v">${index && index.chunks != null ? Number(index.chunks).toLocaleString('th-TH') + ' ชิ้น' : 'ยังไม่มีดัชนี'}</span>
            <span class="s">${state.docs.length} เอกสารในคลัง</span>
        </button>
    </div>
    <section class="section">
        <div class="section-head"><h2>ต้องตรวจ</h2><p>${problemCount ? problemCount + ' รายการ' : 'ไม่มี'}</p></div>
        <div class="card issue-list">${issues.join('')}</div>
    </section>`;
};

function scrRerankMode() {
    const mode = setting('rerank_mode', 'auto');
    return { auto: 'อัตโนมัติ', always: 'ใช้ทุกครั้ง', never: 'ปิดอยู่' }[mode] || 'อัตโนมัติ';
}

/* ═══ ตัวตอบ (LLM) ═════════════════════════════════════════════════ */
VIEWS.llm = () => {
    const { provider, model } = llmCurrent();
    const p = providerById(provider);
    const count = (state.models[provider] || []).length;
    const initials = (provider || 'llm').slice(0, 2);
    return `${pageHead('ตัวตอบ (LLM)', 'โมเดลที่ใช้ตอบและเรียกเครื่องมือ · ค่าเริ่มต้นนี้ใช้กับแชทใหม่ เปลี่ยนเฉพาะแชทได้จากช่องโมเดลบนหน้าแชท')}
    <div class="model-card">
        <div class="model-logo${p && p.builtin ? ' local' : ''}">${esc(initials)}</div>
        <div class="model-body">
            <div class="model-name">${esc(model || 'ยังไม่ได้เลือก')} <code>${esc(provider)}</code></div>
            <div class="model-meta">${esc((p && p.base_url) || '')}${count ? ' · ' + count + ' โมเดล' : ''}</div>
            <div class="model-tags">
                ${p && p.builtin ? '<span class="pill">ในเครื่อง · ไม่คิดค่าโทเคน</span>' : ''}
                ${p && p.requires_key ? (p.has_key ? '<span class="pill pill-green">มีคีย์แล้ว</span>' : '<span class="pill pill-orange">ยังไม่มีคีย์</span>') : ''}
                ${p && p.builtin ? (p.available ? '<span class="pill pill-green">เชื่อมต่อได้</span>' : '<span class="pill pill-orange">ยังไม่ตอบ</span>') : ''}
            </div>
        </div>
        <div class="model-actions">
            <button class="btn btn-ghost btn-sm" type="button" data-test-provider="${esc(provider)}">ทดสอบ</button>
            <button class="btn btn-primary btn-sm" type="button" data-pick="llm">เปลี่ยนโมเดล…</button>
        </div>
    </div>
    <div class="hint" style="margin-top:12px">${icon('info')}<div>Agent ต้องใช้โมเดลที่รองรับ tool calling · llama-server ต้องเปิด <code>--jinja</code> ไม่งั้นโมเดลจะไม่ถูกเรียกเครื่องมือเลย</div></div>
    <section class="section">
        <div class="section-head"><h2>ผู้ให้บริการที่ใช้ได้</h2><button class="btn btn-ghost btn-sm" type="button" data-page="providers">จัดการผู้ให้บริการ</button></div>
        <div class="card">
            ${state.providers.length ? state.providers.map((x) => `<div class="prov-row">
                <span class="prov-mark">${esc((x.name || x.id).slice(0, 2).toUpperCase())}</span>
                <div class="prov-info"><b>${esc(x.name)}${x.id === provider ? ' <span class="pill pill-green">ใช้อยู่</span>' : ''}</b>
                    <small>${(x.models || []).length} โมเดล${x.has_key ? ' · มีคีย์' : (x.requires_key ? ' · ไม่มีคีย์' : ' · ไม่ต้องใช้คีย์')}</small></div>
            </div>`).join('') : '<p class="empty">ยังไม่มีผู้ให้บริการ</p>'}
        </div>
    </section>`;
};

/* ═══ Embedding ════════════════════════════════════════════════════ */
VIEWS.embedding = () => {
    const rag = state.rag;
    const emb = rag && rag.embedding;
    const index = rag && rag.index;
    const shown = shownModel('embedding');
    const mismatch = !!(rag && index && index.embedding_model !== shown.model);
    const device = setting('rag_device', (rag && rag.device && rag.device.value) || 'auto');
    return `${pageHead('Embedding', 'โมเดลที่แปลงข้อความเป็นเวกเตอร์สำหรับค้นหาตามความหมาย · เปลี่ยนแล้วต้องสร้างดัชนีใหม่')}
    <div class="model-card">
        <div class="model-logo${emb && emb.installed ? ' local' : ''}">E</div>
        <div class="model-body">
            <div class="model-name"><code>${esc(shown.model || '—')}</code></div>
            <div class="model-meta">${shown.pending ? 'เลือกไว้ — ยังไม่บันทึก' : (SOURCE_LABEL[emb && emb.source] || '') + ' · ' + (emb && emb.installed ? 'ติดตั้งในเครื่องแล้ว' : 'จะดาวน์โหลดตอนใช้ครั้งแรก')}</div>
            <div class="model-tags">${shown.pending ? '<span class="pill pill-orange">รอบันทึก</span>' : ''}${mismatch
                ? `<span class="pill pill-orange">ดัชนีสร้างด้วย ${esc(index.embedding_model)}</span>`
                : '<span class="pill pill-green">ตรงกับดัชนีปัจจุบัน</span>'}</div>
        </div>
        <div class="model-actions"><button class="btn btn-primary btn-sm" type="button" data-pick="embedding">เปลี่ยนโมเดล…</button></div>
    </div>
    ${mismatch ? `<div class="hint warn" style="margin-top:12px">${icon('alert-triangle')}
        <div><b>ต้องสร้างดัชนีใหม่</b> — ดัชนีเดิมใช้กับโมเดลใหม่ไม่ได้ ถ้าไม่สร้าง ค้นหาจะไม่คืนผล</div>
        <button class="btn btn-ghost btn-sm" type="button" data-page="index">เปิดหน้าดัชนี</button></div>` : ''}
    <section class="section">
        <div class="section-head"><h2>การประมวลผล</h2></div>
        <div class="card">
            <div class="row">
                <div class="row-text"><label class="row-title" for="dev">อุปกรณ์ที่ใช้</label><div class="row-desc">ใช้ร่วมกับ Reranker · มีผลเมื่อโหลดดัชนีครั้งถัดไป</div></div>
                <div class="row-control"><select class="select" id="dev" data-key="rag_device">
                    <option value="auto"${device === 'auto' ? ' selected' : ''}>auto — ใช้ GPU ถ้า VRAM พอ</option>
                    <option value="cuda"${device === 'cuda' ? ' selected' : ''}>cuda — บังคับ GPU</option>
                    <option value="cpu"${device === 'cpu' ? ' selected' : ''}>cpu — บังคับ CPU</option>
                </select></div>
            </div>
            <div class="row">
                <div class="row-text"><label class="row-title" for="vram">VRAM ขั้นต่ำก่อนเลือก GPU (GB)</label><div class="row-desc">โหมด auto จะใช้ GPU เมื่อเหลือ VRAM มากกว่าค่านี้</div></div>
                <div class="row-control"><input class="input" style="min-width:0;width:96px;text-align:right" id="vram" type="number" min="0" step="0.5" value="${numSetting('min_free_vram_gb', 2)}" data-key="min_free_vram_gb"></div>
            </div>
        </div>
    </section>`;
};

/* ═══ Reranker ═════════════════════════════════════════════════════ */
VIEWS.reranker = () => {
    const rag = state.rag;
    const rer = rag && rag.reranker;
    const shown = shownModel('reranker');
    const mode = setting('rerank_mode', 'auto');
    return `${pageHead('Reranker', 'จัดอันดับผลค้นหาใหม่ก่อนส่งให้โมเดล · เปลี่ยนได้ทันที ไม่ต้องสร้างดัชนีใหม่')}
    <div class="model-card">
        <div class="model-logo${rer && rer.installed ? ' local' : ''}">R</div>
        <div class="model-body">
            <div class="model-name"><code>${esc(shown.model || '—')}</code></div>
            <div class="model-meta">${shown.pending ? 'เลือกไว้ — ยังไม่บันทึก' : (SOURCE_LABEL[rer && rer.source] || '') + ' · ' + (rer && rer.installed ? 'ติดตั้งในเครื่องแล้ว' : 'จะดาวน์โหลดตอนใช้ครั้งแรก')}</div>
            <div class="model-tags">${shown.pending ? '<span class="pill pill-orange">รอบันทึก</span>' : ''}<span class="pill">ไม่ต้องสร้างดัชนีใหม่</span></div>
        </div>
        <div class="model-actions"><button class="btn btn-primary btn-sm" type="button" data-pick="reranker">เปลี่ยนโมเดล…</button></div>
    </div>
    <section class="section">
        <div class="section-head"><h2>การทำงาน</h2></div>
        <div class="card">
            <div class="row">
                <div class="row-text"><label class="row-title" for="rerankMode">ใช้ Rerank เมื่อไร</label><div class="row-desc">auto = รีแรงค์เมื่อคะแนนสูสี · always = ทุกคำถาม (แม่นขึ้น ช้าลง)</div></div>
                <div class="row-control"><select class="select" id="rerankMode" data-key="rerank_mode">
                    <option value="auto"${mode === 'auto' ? ' selected' : ''}>auto — ตามความจำเป็น</option>
                    <option value="always"${mode === 'always' ? ' selected' : ''}>always — ทุกคำถาม</option>
                    <option value="never"${mode === 'never' ? ' selected' : ''}>never — ไม่ใช้</option>
                </select></div>
            </div>
            <div class="row">
                <div class="row-text"><span class="row-title">อุปกรณ์ที่ใช้</span><div class="row-desc">ตั้งร่วมกับ Embedding ที่หน้า Embedding</div></div>
                <div class="row-control"><button class="btn btn-ghost btn-sm" type="button" data-page="embedding">ไปตั้งค่า</button></div>
            </div>
        </div>
    </section>`;
};

/* ═══ ผู้ให้บริการ ══════════════════════════════════════════════════ */
VIEWS.providers = () => {
    const rows = state.providers.map((p) => {
        const status = !p.enabled ? '<span class="pill">ปิดอยู่</span>'
            : p.requires_key && !p.has_key ? '<span class="pill pill-orange">ไม่มีคีย์</span>'
                : p.builtin && !p.available ? '<span class="pill pill-orange">ไม่ตอบ</span>'
                    : '<span class="pill pill-green">พร้อมใช้</span>';
        const meta = [p.base_url, `${(p.models || []).length} โมเดล`, p.requires_key ? (p.has_key ? 'มีคีย์' : 'ไม่มีคีย์') : 'ไม่ต้องใช้คีย์'].filter(Boolean).join(' · ');
        return `<div class="prov-row">
            <span class="prov-mark">${esc((p.name || p.id).slice(0, 2).toUpperCase())}</span>
            <div class="prov-info"><b>${esc(p.name)}${p.id === llmCurrent().provider ? ' <span class="pill pill-green">ค่าเริ่มต้น</span>' : ''}</b><small>${esc(meta)}</small></div>
            ${status}
            <div class="prov-actions">
                <button class="btn btn-ghost btn-sm" type="button" data-test-provider="${esc(p.id)}">ทดสอบ</button>
                <button class="btn btn-ghost btn-sm" type="button" data-edit-provider="${esc(p.id)}">แก้ไข</button>
            </div>
        </div>`;
    }).join('');
    return `${pageHead('ผู้ให้บริการ', 'ที่ที่โมเดลอยู่ — ในเครื่องไม่ต้องใช้คีย์ ค่ายภายนอกใส่คีย์แล้วทดสอบได้ทันที')}
    <section class="section">
        <div class="section-head"><h2>ตั้งไว้ ${state.providers.length} ราย</h2>
            <button class="btn btn-ghost btn-sm" type="button" id="addProviderBtn">${icon('plus')} เพิ่มผู้ให้บริการ</button></div>
        <div class="card">${rows || '<p class="empty">ยังไม่มีผู้ให้บริการ</p>'}</div>
    </section>
    <div class="hint">${icon('key')}<div>คีย์เก็บในเครื่องนี้และไม่ถูกส่งกลับมาแสดงอีก · การเปลี่ยนแปลงมีผลทันที ไม่ต้องรีสตาร์ต</div></div>`;
};

/* ═══ การค้นหา ══════════════════════════════════════════════════════ */
const PRESETS = {
    1: { name: 'ระดับ 1 · เร็ว ประหยัด', desc: 'ดึงน้อย ใช้โทเคนน้อย เหมาะกับคำถามสั้น ๆ', v: { chunk_size: 300, chunk_overlap: 50, top_k_retrieval: 6, top_k_display: 3, hybrid_dense_weight: 0.7, relevance_threshold: 0.2, rerank_score_gap: 0.25 } },
    2: { name: 'ระดับ 2 · มาตรฐาน', desc: 'จุดสมดุลระหว่างความเร็ว ความลึก และความถูกต้อง เหมาะกับงานทั่วไปส่วนใหญ่', v: { chunk_size: 500, chunk_overlap: 100, top_k_retrieval: 10, top_k_display: 5, hybrid_dense_weight: 0.7, relevance_threshold: 0.15, rerank_score_gap: 0.15 } },
    3: { name: 'ระดับ 3 · เจาะลึก', desc: 'ชิ้นข้อมูลยาวและกว้างขึ้น เหมาะกับเนื้อหาที่ต่อเนื่องกัน', v: { chunk_size: 800, chunk_overlap: 150, top_k_retrieval: 15, top_k_display: 6, hybrid_dense_weight: 0.75, relevance_threshold: 0.12, rerank_score_gap: 0.12 } },
    4: { name: 'ระดับ 4 · แม่นยำสูง', desc: 'กรองละเอียดและเก็บแคนดิเดตมาก เหมาะกับรายละเอียดปลีกย่อย', v: { chunk_size: 1000, chunk_overlap: 200, top_k_retrieval: 20, top_k_display: 8, hybrid_dense_weight: 0.8, relevance_threshold: 0.1, rerank_score_gap: 0.08 } },
    5: { name: 'ระดับ 5 · วิเคราะห์ขั้นสูง', desc: 'กว้างและลึกที่สุด ช้าลงแต่ครบถ้วนที่สุด', v: { chunk_size: 1200, chunk_overlap: 250, top_k_retrieval: 30, top_k_display: 10, hybrid_dense_weight: 0.85, relevance_threshold: 0.08, rerank_score_gap: 0.05 } },
};

function searchValues() {
    return {
        chunk_size: numSetting('chunk_size', 500),
        chunk_overlap: numSetting('chunk_overlap', 100),
        top_k_retrieval: numSetting('top_k_retrieval', 10),
        top_k_display: numSetting('top_k_display', 5),
        hybrid_dense_weight: numSetting('hybrid_dense_weight', 0.7),
        relevance_threshold: numSetting('relevance_threshold', 0.15),
        rerank_score_gap: numSetting('rerank_score_gap', 0.15),
    };
}
function matchedPreset(v) {
    for (const [id, p] of Object.entries(PRESETS)) {
        const same = Object.keys(p.v).every((k) => Math.abs(p.v[k] - v[k]) < (k.includes('weight') || k.includes('threshold') || k.includes('gap') ? 0.011 : 0.5));
        if (same) return id;
    }
    return 'custom';
}

VIEWS.search = () => {
    const v = searchValues();
    const active = matchedPreset(v);
    const dense = v.hybrid_dense_weight;
    const desc = active === 'custom'
        ? { name: 'อิสระ · กำหนดเอง', desc: 'ปรับทุกค่าเอง เหมาะกับการทดลองเฉพาะเรื่อง' }
        : PRESETS[active];
    return `${pageHead('การค้นหา', 'โปรไฟล์สำเร็จรูป 5 ระดับ หรือปรับเองทีละขั้น · ค่าที่นี่กำหนดว่าดึงอะไรมาบ้างก่อนให้โมเดลตอบ')}
    <div class="ladder" role="group" aria-label="โปรไฟล์การค้นหา">
        ${[1, 2, 3, 4, 5].map((n) => `<button type="button" data-preset="${n}" aria-pressed="${String(active) === String(n)}">
            <span class="lv">ระดับ ${n}</span><span class="nm">${PRESETS[n].name.split('· ')[1]}</span></button>`).join('')}
        <button type="button" data-preset="custom" aria-pressed="${active === 'custom'}">
            <span class="lv">อิสระ</span><span class="nm">กำหนดเอง</span></button>
    </div>
    <div class="preset-desc" id="presetDesc"><b>${desc.name}</b> — ${desc.desc}</div>

    <section class="section">
        <div class="section-head"><h2>ขั้นตอนการค้นหา</h2><p id="searchSummary"></p></div>
        <div class="stage">
            <div class="stage-head"><span class="stage-no">1</span><h3>เตรียมข้อมูล</h3><small>มีผลเมื่อนำเข้าข้อมูลใหม่</small></div>
            ${rangeBlock({ key: 'chunk_size', label: 'ขนาดชิ้นข้อมูล', desc: 'กล่องข้อความที่แบ่งไว้ให้ค้น · เล็ก = ตรงจุด ใหญ่ = ได้บริบทมาก', min: 100, max: 2000, step: 50, value: v.chunk_size })}
            ${rangeBlock({ key: 'chunk_overlap', label: 'ส่วนคาบเกี่ยว', desc: 'ข้อความที่ซ้อนกันระหว่างสองชิ้น เพื่อไม่ให้ประเด็นขาดตรงรอยต่อ', min: 0, max: 500, step: 10, value: v.chunk_overlap })}
        </div>
        <div class="stage">
            <div class="stage-head"><span class="stage-no">2</span><h3>ค้นหาข้อมูล</h3><small>ทุกคำถาม</small></div>
            ${rangeBlock({ key: 'top_k_retrieval', label: 'ดึงผลลัพธ์กี่ชิ้นแรก', desc: 'จำนวนแคนดิเดตจาก Vector Search ก่อนเข้าขั้นรีแรงค์', min: 1, max: 50, step: 1, value: v.top_k_retrieval })}
            ${rangeBlock({ key: 'relevance_threshold', label: 'เกณฑ์คะแนนขั้นต่ำ', desc: 'ต่ำกว่านี้ถูกคัดออกทันที · สูงเกินไปจะไม่เหลืออะไรให้ตอบ', min: 0, max: 1, step: 0.01, value: v.relevance_threshold, format: (x) => Number(x).toFixed(2) })}
            <div class="row-block">
                <div class="range-head">
                    <label class="row-title" for="f-hybrid_dense_weight">น้ำหนักความหมาย vs คำสำคัญ</label>
                    <span class="value-badge" data-badge="hybrid_dense_weight"></span>
                </div>
                <input type="range" id="f-hybrid_dense_weight" data-key="hybrid_dense_weight" min="0" max="1" step="0.05" value="${dense}">
                <div class="track" aria-hidden="true"><div class="b" id="semanticW"></div><div class="a" id="keywordW"></div></div>
                <div class="track-labels"><span>ความหมาย (Semantic)</span><span>คำสำคัญ (Keyword)</span></div>
            </div>
        </div>
        <div class="stage">
            <div class="stage-head"><span class="stage-no">3</span><h3>ส่งให้โมเดลตอบ</h3><small>ทุกคำถาม</small></div>
            ${rangeBlock({ key: 'top_k_display', label: 'ส่งให้โมเดลกี่ชิ้น', desc: 'ยิ่งมากยิ่งมีบริบท แต่เปลืองโทเคนและอาจรบกวนคำตอบ', min: 1, max: 20, step: 1, value: v.top_k_display })}
            ${rangeBlock({ key: 'rerank_score_gap', label: 'ช่องว่างคะแนนที่หยุดรีแรงค์', desc: 'ถ้าคะแนนนำขาดชัด ระบบข้ามรีแรงค์เพื่อประหยัดเวลา', min: 0, max: 1, step: 0.01, value: v.rerank_score_gap, format: (x) => Number(x).toFixed(2) })}
        </div>
    </section>
    <div class="hint">${icon('info')}<div>ส่งผลไปให้โมเดล ${v.top_k_display} ชิ้นจาก ${v.top_k_retrieval} ชิ้นที่ดึงมา — ตัวเลขนี้คือค่าใช้จ่ายโทเคนต่อคำถามโดยตรง</div></div>`;
};

/* ═══ BM25 และตัวตัดคำ ══════════════════════════════════════════════ */
VIEWS.bm25 = () => {
    const variant = setting('bm25_variant', 'okapi');
    const tokenizer = setting('keyword_tokenizer', 'auto');
    return `${pageHead('BM25 และตัวตัดคำ', 'ค้นหาตามคำสำคัญ ทำงานคู่กับการค้นหาความหมาย · เปลี่ยนแล้วระบบสร้างดัชนีคำสำคัญใหม่ให้เอง')}
    <section class="section">
        <div class="section-head"><h2>ตัวจัดอันดับ</h2></div>
        <div class="card">
            <div class="row">
                <div class="row-text"><label class="row-title" for="bm25Variant">รูปแบบ BM25</label><div class="row-desc">okapi = ค่ามาตรฐาน · plus = ชดเชยคำที่พบยาก · l = ปรับตามความยาวเอกสาร</div></div>
                <div class="row-control"><select class="select" id="bm25Variant" data-key="bm25_variant">
                    <option value="okapi"${variant === 'okapi' ? ' selected' : ''}>okapi</option>
                    <option value="plus"${variant === 'plus' ? ' selected' : ''}>plus</option>
                    <option value="l"${variant === 'l' ? ' selected' : ''}>l</option>
                </select></div>
            </div>
            <div class="row">
                <div class="row-text"><label class="row-title" for="bm25K1">k1 — ความอิ่มตัวของความถี่คำ</label><div class="row-desc">1.2–2.0 คือช่วงปกติ</div></div>
                <div class="row-control"><input class="input" style="min-width:0;width:96px;text-align:right" id="bm25K1" type="number" min="0" max="5" step="0.1" value="${numSetting('bm25_k1', 1.5)}" data-key="bm25_k1"></div>
            </div>
            <div class="row">
                <div class="row-text"><label class="row-title" for="bm25B">b — การปรับตามความยาวเอกสาร</label><div class="row-desc">0 = ไม่สนความยาว · 1 = ปรับเต็มที่</div></div>
                <div class="row-control"><input class="input" style="min-width:0;width:96px;text-align:right" id="bm25B" type="number" min="0" max="1" step="0.05" value="${numSetting('bm25_b', 0.75)}" data-key="bm25_b"></div>
            </div>
            <div class="row">
                <div class="row-text"><label class="row-title" for="tokenizer">ตัวตัดคำ</label><div class="row-desc">ภาษาไทยไม่มีช่องว่างระหว่างคำ — ตัวตัดคำมีผลกับคุณภาพการค้นแบบตรงตัว</div></div>
                <div class="row-control"><select class="select" id="tokenizer" data-key="keyword_tokenizer">
                    <option value="auto"${tokenizer === 'auto' ? ' selected' : ''}>auto — ตัดคำตามภาษา: ไทยเป็นคำ อังกฤษเป็นคำเต็ม CJK เป็นกลุ่มตัวอักษร (แนะนำ)</option>
                    <option value="thai-newmm"${tokenizer === 'thai-newmm' ? ' selected' : ''}>thai-newmm — ตัดคำไทย</option>
                    <option value="char-ngram"${tokenizer === 'char-ngram' ? ' selected' : ''}>char-ngram — กลุ่มตัวอักษร</option>
                    <option value="simple"${tokenizer === 'simple' ? ' selected' : ''}>simple — แบ่งด้วยช่องว่าง</option>
                </select></div>
            </div>
        </div>
    </section>
    <section class="section">
        <div class="section-head"><h2>ลองตัดคำ</h2><p>เห็นผลจริงก่อนบันทึก</p></div>
        <div class="card">
            <div class="row-block">
                <label class="row-title" for="tokDemo">ข้อความตัวอย่าง</label>
                <input class="input" id="tokDemo" type="text" value="ค้นหาหนังสือด้วยเวกเตอร์และคำสำคัญ">
                <div class="chips" id="tokChips"></div>
                <div class="row-desc">แต่ละชิปคือหนึ่งคำที่ BM25 ใช้สร้างดัชนี — พิมพ์แล้วเห็นทันที</div>
            </div>
        </div>
    </section>
    <div class="hint">${icon('info')}<div>เปลี่ยนค่าในหน้านี้ ระบบจะสร้างดัชนีคำสำคัญใหม่ให้อัตโนมัติ และ<b>ไม่ต้อง</b> embed ข้อมูลใหม่</div></div>`;
};

/* ═══ ดัชนีและข้อมูล ════════════════════════════════════════════════ */
VIEWS.index = () => {
    const rag = state.rag;
    const index = rag && rag.index;
    const emb = rag && rag.embedding;
    const mismatch = !!(rag && !rag.index_matches_embedding);
    return `${pageHead('ดัชนีและข้อมูล', 'สิ่งที่ระบบค้นจริง ๆ อยู่ในเครื่องนี้ · สร้างใหม่ได้เมื่อเปลี่ยนโมเดลหรือเพิ่มหนังสือ')}
    <section class="section">
        <div class="section-head"><h2>สถานะดัชนี</h2></div>
        <div class="card">
            <dl>
                <div class="kv-row"><dt>เอกสารในคลัง</dt><dd class="plain">${state.docs.length} เล่ม</dd></div>
                <div class="kv-row"><dt>ชิ้นข้อมูล</dt><dd>${index && index.chunks != null ? Number(index.chunks).toLocaleString('th-TH') : '—'}</dd></div>
                <div class="kv-row"><dt>Embedding ที่ใช้สร้างดัชนี</dt><dd>${esc(index ? index.embedding_model : '—')}</dd></div>
                <div class="kv-row"><dt>Embedding ที่ตั้งไว้ตอนนี้</dt><dd style="${mismatch ? 'color:var(--amber-text)' : ''}">${esc(emb ? emb.model : '—')}</dd></div>
                <div class="kv-row"><dt>มิติเวกเตอร์</dt><dd>${index && index.dimension ? index.dimension : '—'}</dd></div>
            </dl>
        </div>
        ${mismatch ? `<div class="hint warn" style="margin-top:12px">${icon('alert-triangle')}
            <div>โมเดลสองตัวไม่ตรงกัน — ต้องสร้างดัชนีใหม่ ไม่งั้นผลค้นหาจะว่าง</div>
            <button class="btn btn-primary btn-sm" type="button" id="rebuildBtn">สร้างดัชนีใหม่</button></div>`
            : `<div class="hint ok" style="margin-top:12px">${icon('check-circle')}<div>ดัชนีตรงกับ Embedding ที่ตั้งไว้</div></div>`}
    </section>
    <section class="section">
        <div class="section-head"><h2>งานที่ทำได้</h2></div>
        <div class="card">
            <div class="row">
                <div class="row-text"><span class="row-title">สร้างดัชนีความหมายใหม่ทั้งหมด</span><div class="row-desc">embed ใหม่ทุกชิ้นจากไฟล์ในคลัง · ใช้ GPU ถ้ามี · ระหว่างนี้คำค้นจะช้าลง</div></div>
                <div class="row-control"><button class="btn btn-ghost btn-sm" type="button" id="rebuildFullBtn">เริ่ม</button></div>
            </div>
            <div class="row">
                <div class="row-text"><span class="row-title">เปิดคลังเอกสาร</span><div class="row-desc">อัปโหลด เพิ่ม และลบหนังสือ</div></div>
                <div class="row-control"><a class="btn btn-ghost btn-sm" href="/admin">เปิดคลัง</a></div>
            </div>
        </div>
    </section>`;
};

/* ═══ Agent ═════════════════════════════════════════════════════════ */
VIEWS.agent = () => `${pageHead('Agent', 'ขอบเขตการทำงานของ Agent — วนเรียกเครื่องมือจนตอบได้เอง กดหยุดได้ทุกเมื่อจากหน้าแชท')}
    <section class="section">
        <div class="card">
            <div class="row">
                <div class="row-text"><label class="row-title" for="agentSteps">จำนวนรอบสูงสุด</label><div class="row-desc">0 = ไม่จำกัด (แนะนำ) · ตั้งค่าเพื่อกันโมเดลวนนานเกินไป</div></div>
                <div class="row-control"><input class="input" style="min-width:0;width:96px;text-align:right" id="agentSteps" type="number" min="0" max="200" value="${numSetting('agent_max_steps', 0)}" data-key="agent_max_steps"></div>
            </div>
            <div class="row">
                <div class="row-text"><label class="row-title" for="agentTimeout">เวลาสูงสุดต่อการเรียกเครื่องมือ (วินาที)</label><div class="row-desc">เครื่องมือที่ช้ากว่านี้จะถูกรายงานว่ายังรันอยู่ โดยไม่ฆ่าทั้งรอบ</div></div>
                <div class="row-control"><input class="input" style="min-width:0;width:96px;text-align:right" id="agentTimeout" type="number" min="5" max="600" step="5" value="${numSetting('agent_tool_timeout', 60)}" data-key="agent_tool_timeout"></div>
            </div>
            <div class="row">
                <div class="row-text"><span class="row-title">เครื่องมือที่ Agent เรียกได้</span><div class="row-desc">${state.tools ? state.tools.tools.length + ' ตัว · เปิด ' + state.tools.tools.filter((t) => !t.disabled).length + ' ตัว' : ''}</div></div>
                <div class="row-control"><button class="btn btn-ghost btn-sm" type="button" data-page="tools">เปิด/ปิดเครื่องมือ</button></div>
            </div>
        </div>
    </section>
    <div class="hint">${icon('info')}<div>Agent ที่ไม่จำกัดรอบอาจใช้โทเคนมาก — ดูยอดโทเคนสะสมได้จากป้ายบนแชท</div></div>`;

/* ═══ เครื่องมือ ════════════════════════════════════════════════════ */
VIEWS.tools = () => {
    if (!state.tools) return `${pageHead('เครื่องมือ', 'โหลดรายการเครื่องมือไม่สำเร็จ')}`;
    const groups = state.tools.groups.map((g) => {
        const items = state.tools.tools.filter((t) => t.group === g.id);
        return `<div class="section-head" style="margin:14px 0 8px"><h2 style="font-size:var(--fs-xs);color:var(--text-3)">${esc(g.label)}</h2></div>
        <div class="card">${items.map((t) => `<div class="row">
            <div class="row-text"><label class="row-title" for="tool-${t.name}"><code>${esc(t.name)}</code> · ${esc(t.label)}</label>
                <div class="row-desc">${esc(t.description)}</div></div>
            <input class="switch" type="checkbox" id="tool-${t.name}" data-tool="${esc(t.name)}"${t.disabled ? '' : ' checked'}>
        </div>`).join('')}</div>`;
    }).join('');
    return `${pageHead('เครื่องมือ', 'ทุกเครื่องมือที่ Agent เห็นในพรอมป์ · ปิดตัวที่ไม่ใช้เพื่อลดรายการที่โมเดลต้องอ่าน')}
    <section class="section">${groups}</section>
    <div class="hint">${icon('info')}<div>เครื่องมือที่ปิดจะไม่ถูกส่งให้โมเดลเลยทั้งชื่อและคำอธิบาย — ไม่ใช่แค่ซ่อนจากผลลัพธ์</div></div>`;
};

/* ═══ บทบาท ════════════════════════════════════════════════════════ */
VIEWS.persona = () => {
    const data = state.personas || { personas: {}, default: 'default' };
    const list = Object.entries(data.personas || {});
    const chosen = setting('persona_id', data.default || 'default');
    const p = (data.personas || {})[chosen] || (data.personas || {})[data.default] || null;
    return `${pageHead('บทบาท', 'บุคลิกและคำสั่งของ AI · เลือกบทบาทเริ่มต้น หรือสร้างบทบาทใหม่')}
    <div class="grid-2" style="align-items:start">
        <div>
            <div class="card"><div class="row">
                <div class="row-text"><label class="row-title" for="personaDefault">บทบาทเริ่มต้น</label><div class="row-desc">ใช้เมื่อไม่ได้เลือกบทบาทในแชท</div></div>
                <div class="row-control"><select class="select" id="personaDefault" data-key="persona_id">
                    ${list.map(([id, item]) => `<option value="${esc(id)}"${id === chosen ? ' selected' : ''}>${esc((item.meta && item.meta.label) || id)}</option>`).join('')}
                </select></div>
            </div></div>
            <div class="persona-list" style="margin-top:10px">
                ${list.map(([id, item]) => `<button class="persona-item" type="button" data-persona-id="${esc(id)}" aria-pressed="${id === chosen}">
                    <b>${esc((item.meta && item.meta.label) || id)}</b>
                    <span>${esc((item.meta && item.meta.description) || '')}</span></button>`).join('')}
            </div>
        </div>
        <div class="card">
            ${p ? `<div class="row-block">
                <div class="row-title">${esc((p.meta && p.meta.label) || chosen)}</div>
                <div class="row-desc">${esc((p.meta && p.meta.description) || '')}</div>
                <div class="chips">
                    <span class="pill">น้ำเสียง: ${esc(TONE_LABEL[(p.prompt && p.prompt.tone) || ''] || (p.prompt && p.prompt.tone) || '—')}</span>
                    <span class="pill">ภาษา: ${esc(LANG_LABEL[(p.prompt && p.prompt.language) || ''] || (p.prompt && p.prompt.language) || '—')}</span>
                    <span class="pill">อุณหภูมิ: ${esc(String((p.model_config && p.model_config.temperature) ?? '—'))}</span>
                </div>
                <pre class="pv-prompt" style="margin:0;padding:12px 14px;border-radius:var(--r-md);background:var(--surface);font-family:var(--font);font-size:var(--fs-sm);line-height:1.7;color:var(--text-2);white-space:pre-wrap;max-height:220px;overflow:auto">${esc((p.prompt && p.prompt.system_role) || '')}</pre>
            </div>` : '<p class="empty">ไม่พบบทบาทนี้</p>'}
        </div>
    </div>
    <section class="section">
        <div class="section-head"><h2>สร้างบทบาทใหม่</h2></div>
        <div class="card">
            <div class="row-block">
                <div class="field"><label class="field-label" for="npLabel">ชื่อบทบาท</label><input class="input" id="npLabel" placeholder="เช่น ผู้ช่วยนักการตลาด"></div>
                <div class="field"><label class="field-label" for="npPrompt">คำสั่งควบคุมบทบาท (System prompt)</label>
                    <textarea class="textarea" id="npPrompt" rows="5" placeholder="พิมพ์คำสั่งให้ AI สวมบทบาท…"></textarea></div>
                <div class="field"><span class="field-label">น้ำเสียง (เลือกได้หลายอัน)</span>
                    <div class="chips" id="npTones">${['สุภาพ', 'เป็นทางการ', 'เป็นกันเอง', 'กระชับ', 'ละเอียด', 'จริงจัง', 'ให้กำลังใจ'].map((t) => `<button class="chip chip-toggle" type="button" data-tone="${t}" aria-pressed="false">${t}</button>`).join('')}</div></div>
                <div class="field"><span class="field-label">ภาษา</span>
                    <div class="seg" id="npLang">
                        ${[['th', 'ไทย'], ['en', 'English'], ['zh', '中文'], ['ja', '日本語']].map(([v, l], i) => `<button class="seg-btn" type="button" data-lang="${v}" aria-pressed="${i === 0}">${l}</button>`).join('')}
                    </div></div>
                <div class="field"><label class="field-label" for="npTemp">ความสร้างสรรค์ (0.0–1.0)</label>
                    <input class="input" style="width:120px" id="npTemp" type="number" min="0" max="1" step="0.1" value="0.5"></div>
            </div>
            <div class="row-foot" style="display:flex;justify-content:flex-end;padding:0 20px 16px">
                <button class="btn btn-primary btn-sm" type="button" id="npSave">สร้างบทบาท</button>
            </div>
        </div>
    </section>`;
};

/* ═══ การแสดงผล ════════════════════════════════════════════════════ */
VIEWS.appearance = () => {
    const prefs = window.BookMindPrefs ? window.BookMindPrefs.get() : { fontSize: 'm', motion: 'full' };
    return `${pageHead('การแสดงผล', 'ลักษณะหน้าจอของทั้งแอป · ค่าในหน้านี้ใช้ทันทีและจำไว้ในเครื่องนี้')}
    <section class="section">
        <div class="card">
            <div class="row">
                <div class="row-text"><span class="row-title">ธีม</span><div class="row-desc">ตามระบบคือใช้ค่าจาก Windows</div></div>
                <div class="row-control"><div class="seg" role="group" aria-label="ธีม">
                    <button class="seg-btn" type="button" data-theme-set="light" aria-pressed="false">สว่าง</button>
                    <button class="seg-btn" type="button" data-theme-set="dark" aria-pressed="false">มืด</button>
                    <button class="seg-btn" type="button" data-theme-set="system" aria-pressed="false">ตามระบบ</button>
                </div></div>
            </div>
            <div class="row">
                <div class="row-text"><span class="row-title">ขนาดตัวอักษร</span><div class="row-desc">มีผลกับข้อความทั้งแอป</div></div>
                <div class="row-control"><div class="seg" role="group" aria-label="ขนาดตัวอักษร">
                    <button class="seg-btn" type="button" data-font-size="s" aria-pressed="${prefs.fontSize === 's'}">ก</button>
                    <button class="seg-btn" type="button" data-font-size="m" aria-pressed="${prefs.fontSize === 'm'}" style="font-size:15px">ก</button>
                    <button class="seg-btn" type="button" data-font-size="l" aria-pressed="${prefs.fontSize === 'l'}" style="font-size:17px">ก</button>
                </div></div>
            </div>
            <div class="row">
                <div class="row-text"><label class="row-title" for="motionSwitch">ลดการเคลื่อนไหว</label><div class="row-desc">ปิดแอนิเมชันที่เลื่อนและจางหาย สำหรับคนที่ไวต่อการขยับ</div></div>
                <input class="switch" type="checkbox" id="motionSwitch"${prefs.motion === 'reduce' ? ' checked' : ''}>
            </div>
        </div>
    </section>
    <section class="section">
        <div class="section-head"><h2>ตัวอย่าง</h2></div>
        <div class="preview-box"><p style="font-size:var(--fs-sm);color:var(--text-2);line-height:1.75">การอ่านหนังสือคือการคุยกับคนที่คิดลึกกว่าตัวเรา — BookMind ช่วยพาไปถึงข้อความที่ใช่ โดยอ้างอิงเล่มและหน้าให้ตรวจตามได้</p>
        <p style="margin-top:8px"><span class="pill">หนังสือ: วิธีคิดแบบนักอ่าน · น. 42</span></p></div>
    </section>`;
};

/* ═══ เกี่ยวกับและวินิจฉัย ══════════════════════════════════════════ */
VIEWS.about = () => {
    const a = state.about || {};
    const rag = state.rag;
    const index = rag && rag.index;
    return `${pageHead('เกี่ยวกับและวินิจฉัย', 'เวอร์ชันและสุขภาพของระบบ · ข้อมูลนี้ใช้แนบตอนแจ้งปัญหา')}
    <section class="section">
        <div class="section-head"><h2>รุ่นที่ติดตั้ง</h2></div>
        <div class="card"><dl>
            <div class="kv-row"><dt>BookMind</dt><dd>${esc(a.version || '—')}</dd></div>
            <div class="kv-row"><dt>Python</dt><dd>${esc(a.python || '—')}</dd></div>
            <div class="kv-row"><dt>ระบบปฏิบัติการ</dt><dd>${esc(a.platform || '—')}</dd></div>
            <div class="kv-row"><dt>โฟลเดอร์ข้อมูล</dt><dd>${esc(a.base_dir || '—')}</dd></div>
        </dl></div>
    </section>
    <section class="section">
        <div class="section-head"><h2>สุขภาพระบบ</h2><button class="btn btn-ghost btn-sm" type="button" id="testAllBtn">ทดสอบผู้ให้บริการทั้งหมด</button></div>
        <div class="card issue-list" id="healthList">
            <div class="issue"><span class="state ${rag && rag.index_matches_embedding ? 'ok' : 'warn'}">${icon(rag && rag.index_matches_embedding ? 'check' : 'alert-triangle')}</span>
                <span class="txt">ดัชนี ${index && index.chunks != null ? Number(index.chunks).toLocaleString('th-TH') + ' ชิ้น' : 'ยังไม่มี'}
                <small>${rag && rag.index_matches_embedding ? 'ตรงกับ Embedding ที่ตั้งไว้' : 'ไม่ตรงกับ Embedding ที่ตั้งไว้ — ดูที่หน้า Embedding'}</small></span></div>
            ${state.providers.map((p) => `<div class="issue"><span class="state ${p.builtin ? (p.available ? 'ok' : 'warn') : (p.enabled ? 'ok' : 'warn')}">${icon(p.builtin ? (p.available ? 'check' : 'alert-triangle') : (p.enabled ? 'check' : 'ban'))}</span>
                <span class="txt">${esc(p.name)} <small>${esc(p.base_url || '')} · ${p.builtin ? (p.available ? 'ตอบอยู่' : 'ไม่ตอบ') : (p.enabled ? 'เปิดใช้อยู่' : 'ปิดอยู่')}</small></span></div>`).join('')}
        </div>
    </section>
    <section class="section">
        <div class="section-head"><h2>ข้อมูลสำหรับแจ้งปัญหา</h2></div>
        <div class="card"><div class="row">
            <div class="row-text"><span class="row-title">คัดลอกข้อมูลวินิจฉัย</span><div class="row-desc">รุ่น, โมเดล, ดัชนี และรายชื่อผู้ให้บริการ — ไม่มีคีย์หรือเนื้อหาหนังสือ</div></div>
            <div class="row-control"><button class="btn btn-ghost btn-sm" type="button" id="copyDiagBtn">คัดลอก</button></div>
        </div>
        <div class="row">
            <div class="row-text"><span class="row-title">คู่มือและเอกสาร</span><div class="row-desc">README, การตั้งค่า และ /v1 API</div></div>
            <div class="row-control"><a class="btn btn-ghost btn-sm" href="/docs/technical_guide.md" target="_blank" rel="noopener">เปิดเอกสาร</a></div>
        </div></div>
    </section>`;
};
/* ═══ ตัวเลือกโมเดล (หน้าต่างเดียว ใช้ทั้งสามชนิด) ══════════════════ */
const RECOMMENDED = {
    embedding: ['BAAI/bge-m3', 'intfloat/multilingual-e5-large', 'intfloat/multilingual-e5-base', 'nomic-ai/nomic-embed-text-v1.5'],
    reranker: ['BAAI/bge-reranker-v2-m3', 'jinaai/jina-reranker-v2-base-multilingual'],
};
const PICK_TITLE = {
    llm: ['เลือกโมเดลตอบ', 'โมเดลจากผู้ให้บริการที่ตั้งไว้'],
    embedding: ['เลือกโมเดล Embedding', 'ติดตั้งในเครื่อง หรือใส่ HuggingFace id เอง'],
    reranker: ['เลือกโมเดล Reranker', 'ติดตั้งในเครื่อง หรือใส่ HuggingFace id เอง'],
};
let picker = null;

function pickerGroups(kind) {
    if (kind === 'llm') {
        return Object.entries(state.models)
            .filter(([, models]) => models && models.length)
            .map(([provider, models]) => {
                const p = providerById(provider);
                return {
                    id: provider,
                    label: (p && p.name) || provider,
                    note: p ? p.base_url : '',
                    items: models.map((m) => ({ id: m, model: m, meta: p && p.builtin ? 'ในเครื่อง' : 'คลาวด์' })),
                };
            });
    }
    const local = (state.rag && state.rag.local_models ? state.rag.local_models : [])
        .filter((m) => m.kind === kind || m.kind === 'other')
        .map((m) => ({ id: m.id, model: m.id, meta: size(m.size_bytes) || 'ติดตั้งในเครื่อง' }));
    const have = new Set(local.map((m) => m.id));
    const suggest = RECOMMENDED[kind].filter((id) => !have.has(id)).map((id) => ({ id, model: id, meta: 'จะดาวน์โหลดตอนใช้ครั้งแรก' }));
    return [
        { id: 'local', label: 'ติดตั้งในเครื่องแล้ว', note: '', items: local },
        { id: 'suggest', label: 'แนะนำ', note: 'HuggingFace', items: suggest },
    ].filter((g) => g.items.length);
}

function currentPick(kind) {
    if (kind === 'llm') { const c = llmCurrent(); return { provider: c.provider, model: c.model }; }
    const model = kind === 'embedding' ? (state.rag && state.rag.embedding.model) : (state.rag && state.rag.reranker.model);
    return { provider: null, model };
}

function openModelPicker(kind, trigger) {
    const [title, sub] = PICK_TITLE[kind];
    const cur = currentPick(kind);
    picker = { kind, selProvider: cur.provider, selProviderOrig: cur.provider, sel: cur.model || '', q: '', group: 'all', orig: cur.model || '', trigger };
    const filterIds = kind === 'llm' ? pickerGroups('llm').map((g) => g.id) : [];
    const root = $('#modalRoot');
    root.innerHTML = `<div class="modal" id="pickModal">
        <div class="modal-card picker-card" role="dialog" aria-modal="true" aria-labelledby="pickTitle">
            <div class="picker-head">
                <div><h2 id="pickTitle">${esc(title)}</h2><p>${esc(sub)}</p></div>
                <button class="icon-btn" type="button" id="pickClose" aria-label="ปิด">${icon('x')}</button>
            </div>
            <div class="picker-tools">
                <label class="rail-search" style="display:block">
                    ${icon('search')}
                    <input id="pickSearch" type="text" placeholder="ค้นหาชื่อหรือรหัสโมเดล" aria-label="ค้นหาโมเดล" autocomplete="off" style="padding-right:14px">
                </label>
                ${filterIds.length > 1 ? `<div class="chips">
                    <button class="chip chip-toggle active" type="button" data-pick-group="all" aria-pressed="true">ทั้งหมด</button>
                    ${filterIds.map((id) => `<button class="chip chip-toggle" type="button" data-pick-group="${esc(id)}" aria-pressed="false">${esc((providerById(id) || {}).name || id)}</button>`).join('')}
                </div>` : ''}
            </div>
            <div class="picker-list" id="pickList" role="listbox" aria-labelledby="pickTitle"></div>
            <div class="pick-manual" id="pickManual" hidden>
                <input class="input" id="pickManualInput" placeholder="HuggingFace id หรือ path ในเครื่อง เช่น Qwen/Qwen3-Embedding-4B" spellcheck="false">
                <button class="btn btn-ghost" type="button" id="pickManualAdd">ใช้รหัสนี้</button>
            </div>
            ${kind === 'embedding' ? `<div class="pick-note warn">${icon('alert-triangle')}<span>เปลี่ยน Embedding ต้องสร้างดัชนีใหม่ — ยังไม่สร้างจนกว่าจะสั่งในหน้าดัชนี</span></div>` : ''}
            <div class="pick-foot">
                <button class="btn btn-quiet btn-sm" type="button" id="pickExtra">${kind === 'llm' ? 'จัดการผู้ให้บริการ' : 'ไม่เห็นที่ต้องการ? เพิ่มรหัสเอง'}</button>
                <span class="spacer"></span>
                <button class="btn btn-ghost" type="button" id="pickCancel">ยกเลิก</button>
                <button class="btn btn-primary" type="button" id="pickApply" disabled>ใช้โมเดลนี้</button>
            </div>
        </div>
    </div>`;
    renderPickList();
    $('#pickClose').onclick = closePicker;
    $('#pickCancel').onclick = closePicker;
    $('#pickModal').addEventListener('mousedown', (e) => { if (e.target.id === 'pickModal') closePicker(); });
    $('#pickApply').onclick = applyPick;
    $('#pickSearch').oninput = (e) => { picker.q = e.target.value.trim().toLowerCase(); renderPickList(); };
    $$('#modalRoot [data-pick-group]').forEach((b) => {
        b.onclick = () => {
            picker.group = b.dataset.pickGroup;
            $$('#modalRoot [data-pick-group]').forEach((x) => { x.classList.toggle('active', x === b); x.setAttribute('aria-pressed', String(x === b)); });
            renderPickList();
        };
    });
    $('#pickExtra').onclick = () => {
        if (kind === 'llm') { closePicker(); route('providers'); return; }
        const row = $('#pickManual');
        row.hidden = !row.hidden;
        if (!row.hidden) $('#pickManualInput').focus();
    };
    $('#pickManualAdd').onclick = () => {
        const v = $('#pickManualInput').value.trim();
        if (!v) return;
        picker.sel = v;
        picker.selProvider = null;
        applyPick();
    };
    setTimeout(() => $('#pickSearch').focus(), 20);
}

function renderPickList() {
    const groups = pickerGroups(picker.kind)
        .filter((g) => picker.group === 'all' || g.id === picker.group)
        .map((g) => ({
            ...g,
            items: g.items.filter((it) => !picker.q || it.model.toLowerCase().includes(picker.q)),
        }))
        .filter((g) => g.items.length);
    let html = '';
    groups.forEach((g) => {
        html += `<div class="pick-group-label">${esc(g.label)}${g.note ? ` <span>· ${esc(g.note)}</span>` : ''}</div>`;
        g.items.forEach((it) => {
            const selected = picker.sel === it.model && (!picker.selProvider || picker.selProvider === g.id);
            const key = picker.kind === 'llm' ? `${g.id}|${it.model}` : it.id;
            html += `<button class="pick-opt" type="button" role="option" data-key-val="${esc(key)}" data-provider="${esc(g.id)}" data-model="${esc(it.model)}" aria-selected="${selected}">
                <span class="pick-radio" aria-hidden="true"></span>
                <span class="pick-body"><b class="mono">${esc(it.model)}</b><small>${esc(it.meta || '')}</small></span>
            </button>`;
        });
    });
    $('#pickList').innerHTML = html || '<p class="empty">ไม่พบโมเดลที่ตรงกับคำค้น</p>';
    const unchanged = picker.kind === 'llm'
        ? picker.sel === picker.orig && picker.selProvider === picker.selProviderOrig
        : picker.sel === picker.orig;
    $('#pickApply').disabled = !picker.sel || unchanged;
    $$('#pickList .pick-opt').forEach((b) => {
        b.onclick = () => {
            picker.sel = b.dataset.model;
            picker.selProvider = picker.kind === 'llm' ? b.dataset.provider : null;
            $$('#pickList .pick-opt').forEach((x) => x.setAttribute('aria-selected', String(x === b)));
            $('#pickApply').disabled = false;
        };
    });
}

function applyPick() {
    if (!picker || !picker.sel) return;
    if (picker.kind === 'llm') {
        if (picker.selProvider) setDraft('gen_provider', picker.selProvider);
        setDraft('gen_model', picker.sel);
    } else {
        setDraft(picker.kind === 'embedding' ? 'embedding_model' : 'reranker_model', picker.sel);
    }
    closePicker();
    route(current);
    toast('เลือกโมเดลแล้ว — กดบันทึกเพื่อให้มีผล');
}

function closePicker() {
    const trigger = picker && picker.trigger;
    picker = null;
    $('#modalRoot').innerHTML = '';
    if (trigger) trigger.focus();
}

/* ═══ การกระทำ ═════════════════════════════════════════════════════ */
async function testProvider(id, btn) {
    if (!id) return;
    const label = btn ? btn.textContent : '';
    if (btn) { btn.disabled = true; btn.textContent = 'กำลังทดสอบ…'; }
    try {
        const r = await getJSON(`/api/providers/${encodeURIComponent(id)}/test`, { method: 'POST' });
        toast(r.message || (r.ok ? 'เชื่อมต่อได้' : 'เชื่อมต่อไม่สำเร็จ'), r.ok ? 'ok' : 'bad');
    } catch (err) {
        toast(`ทดสอบไม่สำเร็จ: ${err.message}`, 'bad');
    } finally {
        if (btn) { btn.disabled = false; btn.textContent = label; }
    }
}

async function rebuildIndex(btn) {
    const ok = await confirmDialog({
        title: 'สร้างดัชนีใหม่',
        message: `จะ embed ข้อมูลใหม่ทุกชิ้นจาก ${state.docs.length} เอกสาร ใช้เวลาหลายนาที และระหว่างนั้นคำค้นจะช้าลง`,
        confirmText: 'สร้างดัชนี',
    });
    if (!ok) return;
    const label = btn.textContent;
    btn.disabled = true;
    btn.textContent = 'กำลังสร้าง…';
    try {
        const r = await getJSON('/api/v1/admin/index', {
            method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ force: true }),
        });
        toast(r.message || 'สร้างดัชนีแล้ว');
        await loadAll();
        route(current);
        renderNav($('#navSearch').value);
    } catch (err) {
        toast(`สร้างดัชนีไม่สำเร็จ: ${err.message}`, 'bad');
    } finally {
        btn.disabled = false;
        btn.textContent = label;
    }
}

async function createPersona(btn) {
    const label = $('#npLabel').value.trim();
    const prompt = $('#npPrompt').value.trim();
    if (!label || !prompt) { toast('ใส่ชื่อบทบาทและคำสั่งควบคุมก่อน', 'bad'); return; }
    const tones = $$('#npTones .chip-toggle').filter((b) => b.getAttribute('aria-pressed') === 'true').map((b) => b.dataset.tone);
    const lang = $('#npLang .seg-btn[aria-pressed="true"]');
    btn.disabled = true;
    try {
        await getJSON('/api/personas', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                label, description: '', system_role: prompt,
                tone: tones.join(',') || 'neutral', language: lang ? lang.dataset.lang : 'th',
                temperature: parseFloat($('#npTemp').value) || 0.5,
            }),
        });
        toast(`สร้างบทบาท “${label}” แล้ว`);
        await loadAll();
        route(current);
        renderNav($('#navSearch').value);
    } catch (err) {
        toast(`สร้างบทบาทไม่สำเร็จ: ${err.message}`, 'bad');
    } finally {
        btn.disabled = false;
    }
}

async function copyDiagnostics(btn) {
    const rag = state.rag || {};
    const lines = [
        `BookMind ${(state.about && state.about.version) || '?'}`,
        `Python ${(state.about && state.about.python) || '?'} · ${(state.about && state.about.platform) || '?'}`,
        `LLM: ${llmCurrent().provider} / ${llmCurrent().model}`,
        `Embedding: ${(rag.embedding && rag.embedding.model) || '?'}`,
        `Reranker: ${(rag.reranker && rag.reranker.model) || '?'}`,
        `Index: ${rag.index ? rag.index.chunks + ' chunks · ' + rag.index.embedding_model : 'none'} (${rag.index_matches_embedding ? 'ตรง' : 'ไม่ตรง'})`,
        `Providers: ${state.providers.map((p) => p.id + (p.enabled ? '' : ' (off)')).join(', ')}`,
    ];
    try {
        await navigator.clipboard.writeText(lines.join('\n'));
        toast('คัดลอกข้อมูลวินิจฉัยแล้ว');
    } catch (err) {
        toast('เบราว์เซอร์ไม่อนุญาตให้คัดลอก — เลือกข้อความจากรายการแทน', 'bad');
    }
}

/* ═══ หลังวาดหน้า + ค่าที่ต้องคำนวณ ════════════════════════════════ */
function updateSearchBits() {
    const v = searchValues();
    const el = (key) => $(`#f-${key}`);
    if ($('#view').querySelector('#f-chunk_size')) {
        const set = (key, text) => { const b = $(`[data-badge="${key}"]`); if (b) b.textContent = text; };
        set('chunk_size', `${v.chunk_size} ตัวอักษร`);
        set('chunk_overlap', `${v.chunk_overlap} ตัวอักษร`);
        set('top_k_retrieval', `${v.top_k_retrieval} ชิ้น`);
        set('top_k_display', `${v.top_k_display} ชิ้น`);
        set('relevance_threshold', v.relevance_threshold.toFixed(2));
        set('rerank_score_gap', v.rerank_score_gap.toFixed(2));
        set('hybrid_dense_weight', `ความหมาย ${Math.round(v.hybrid_dense_weight * 100)}% · คำสำคัญ ${Math.round((1 - v.hybrid_dense_weight) * 100)}%`);
        const sem = $('#semanticW');
        const kw = $('#keywordW');
        if (sem) { sem.style.width = `${v.hybrid_dense_weight * 100}%`; kw.style.width = `${(1 - v.hybrid_dense_weight) * 100}%`; }
        const sum = $('#searchSummary');
        if (sum) sum.textContent = `ดึง ${v.top_k_retrieval} ชิ้น → รีแรงค์ → ส่งให้โมเดล ${v.top_k_display} ชิ้น`;
        const desc = $('#presetDesc');
        if (desc) {
            const active = matchedPreset(v);
            const d = active === 'custom' ? { name: 'อิสระ · กำหนดเอง', desc: 'ปรับทุกค่าเอง เหมาะกับการทดลองเฉพาะเรื่อง' } : PRESETS[active];
            desc.innerHTML = `<b>${esc(d.name)}</b> — ${esc(d.desc)}`;
            $$('[data-preset]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.preset === active)));
        }
    }
    if (el('genTemp')) {
        const b = $('[data-badge="genTemp"]');
        if (b) b.textContent = Number(el('genTemp').value).toFixed(2);
    }
}

let tokTimer = null;
function bindTokenizerPreview() {
    const input = $('#tokDemo');
    const run = async () => {
        if (!input) return;
        const tokenizer = setting('keyword_tokenizer', 'auto');
        try {
            const r = await getJSON(`/api/tokenize?text=${encodeURIComponent(input.value)}&tokenizer=${encodeURIComponent(tokenizer)}`);
            $('#tokChips').innerHTML = r.tokens.map((t) => `<span class="chip">${esc(t)}</span>`).join('') || '<span class="help">ไม่มีคำให้ตัด</span>';
        } catch (err) {
            $('#tokChips').innerHTML = `<span class="help">ตัดคำไม่สำเร็จ: ${esc(err.message)}</span>`;
        }
    };
    if (input) input.addEventListener('input', () => { clearTimeout(tokTimer); tokTimer = setTimeout(run, 220); });
    run();
}

function afterRender(id) {
    $$('#view input[type="range"]').forEach(syncRange);
    updateSearchBits();
    if (id === 'bm25') bindTokenizerPreview();
    if (id === 'index') {
        const full = $('#rebuildFullBtn');
        const fix = $('#rebuildBtn');
        if (full) full.onclick = () => rebuildIndex(full);
        if (fix) fix.onclick = () => rebuildIndex(fix);
    }
    if (id === 'about') {
        const all = $('#testAllBtn');
        if (all) all.onclick = async () => {
            for (const p of state.providers) await testProvider(p.id);
        };
        const copy = $('#copyDiagBtn');
        if (copy) copy.onclick = () => copyDiagnostics(copy);
    }
    if (id === 'persona') {
        const save = $('#npSave');
        if (save) save.onclick = () => createPersona(save);
        $$('#npTones .chip-toggle').forEach((b) => { b.onclick = () => b.setAttribute('aria-pressed', String(b.getAttribute('aria-pressed') !== 'true')); });
        $$('#npLang .seg-btn').forEach((b) => { b.onclick = () => $$('#npLang .seg-btn').forEach((x) => x.setAttribute('aria-pressed', String(x === b))); });
        $$('#view .persona-item').forEach((b) => { b.onclick = () => { setDraft('persona_id', b.dataset.personaId); route('persona'); }; });
    }
    if (id === 'appearance') {
        const motion = $('#motionSwitch');
        if (motion) motion.onchange = () => { if (window.BookMindPrefs) window.BookMindPrefs.setMotion(motion.checked ? 'reduce' : 'full'); };
        const raster = window.BookMindPrefs ? window.BookMindPrefs.get() : null;
        if (raster) $$('#view [data-font-size]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.fontSize === raster.fontSize)));
    }
}

/* ═══ เหตุการณ์ร่วม ════════════════════════════════════════════════ */
document.addEventListener('click', (e) => {
    const page = e.target.closest('[data-page]');
    if (page) { route(page.dataset.page); return; }
    const pick = e.target.closest('[data-pick]');
    if (pick) { openModelPicker(pick.dataset.pick, pick); return; }
    const test = e.target.closest('[data-test-provider]');
    if (test) { testProvider(test.dataset.testProvider, test); return; }
    const edit = e.target.closest('[data-edit-provider]');
    if (edit) {
        const provider = providerById(edit.dataset.editProvider);
        if (provider) openProviderSheet({ provider, onSaved: async () => { await loadAll(); route('providers'); renderNav($('#navSearch').value); } });
        return;
    }
    if (e.target.closest('#addProviderBtn')) {
        openProviderSheet({ onSaved: async () => { await loadAll(); route('providers'); renderNav($('#navSearch').value); } });
        return;
    }
    const preset = e.target.closest('[data-preset]');
    if (preset) {
        const id = preset.dataset.preset;
        const p = PRESETS[id];
        if (p) Object.entries(p.v).forEach(([k, v]) => setDraft(k, String(v)));
        $$('[data-preset]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.preset === id)));
        if (p) {
            const desc = $('#presetDesc');
            if (desc) desc.innerHTML = `<b>${esc(p.name)}</b> — ${esc(p.desc)}`;
            $$('#view input[type="range"]').forEach((r) => { const key = r.dataset.key; if (key && draft.has(key)) r.value = draft.get(key); syncRange(r); });
            updateSearchBits();
        }
        return;
    }
    const font = e.target.closest('[data-font-size]');
    if (font) {
        if (window.BookMindPrefs) window.BookMindPrefs.setFontSize(font.dataset.fontSize);
        $$('#view [data-font-size]').forEach((b) => b.setAttribute('aria-pressed', String(b === font)));
        return;
    }
});

document.addEventListener('input', (e) => {
    const el = e.target.closest('[data-key]');
    if (el) {
        setDraft(el.dataset.key, el.value);
        if (el.type === 'range') { syncRange(el); updateSearchBits(); }
    }
    if (e.target.matches('#tkDemo')) return;
    const tool = e.target.closest('[data-tool]');
    if (tool) syncTools();
});

function syncTools() {
    const off = $$('#view [data-tool]').filter((el) => !el.checked).map((el) => el.dataset.tool);
    setDraft('tools_disabled', JSON.stringify(off));
}

document.addEventListener('change', (e) => {
    const tool = e.target.closest('[data-tool]');
    if (tool) syncTools();
});

document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && picker) closePicker();
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        $('#navSearch').focus();
    }
});

window.addEventListener(PROVIDERS_CHANGED, async () => {
    await loadAll();
    if (current === 'providers' || current === 'llm' || current === 'overview') route(current);
    renderNav($('#navSearch').value);
});

/* ═══ เริ่ม ════════════════════════════════════════════════════════ */
$('#navSearch').addEventListener('input', (e) => renderNav(e.target.value));
$('#saveBtn').addEventListener('click', saveAll);
$('#discardBtn').addEventListener('click', () => {
    draft.clear();
    syncSavebar();
    route(current);
});

(async function init() {
    try {
        await loadAll();
    } catch (err) {
        $('#view').innerHTML = `<div class="hint warn">${icon('alert-triangle')}<div>โหลดการตั้งค่าไม่สำเร็จ: ${esc(err.message)}</div></div>`;
        return;
    }
    renderNav('');
    const fromHash = (location.hash || '').slice(1);
    route(VIEWS[fromHash] ? fromHash : 'overview');
    syncSavebar();
})();
