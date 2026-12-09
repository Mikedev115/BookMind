/**
 * Provider management component — shared by /providers, /settings and the chat model picker.
 *
 *   openProviderSheet({ provider, onSaved })   add (provider = null) or edit a provider in a glass sheet
 *   openAddModelDialog({ providerId, onAdded }) add a manual model id to a provider
 *   refreshProviderModels(id)                   POST /models/refresh (toasts the result)
 *   PROVIDERS_CHANGED                           window event fired after anything changed; detail = { providerId, model, select }
 *
 * API keys are write-only: the server only returns has_key / key_count, and this file never logs or echoes a key.
 */
import { icon, esc } from './icons.js?v=1';
import { toast } from './toast.js?v=1';
import { confirmDialog } from './confirm.js?v=1';

export const PROVIDERS_CHANGED = 'bookmind:providers-changed';

export const FORMAT_PATH = {
    'openai-chat': '/chat/completions',
    'openai-responses': '/responses',
    'anthropic-messages': '/v1/messages',
};
export const FORMAT_LABEL = {
    'openai-chat': 'OpenAI Chat',
    'openai-responses': 'OpenAI Responses',
    'anthropic-messages': 'Anthropic Messages',
};

/* ── api ─────────────────────────────────────────────────────────────── */
export async function api(method, url, body) {
    let res;
    try {
        res = await fetch(url, {
            method,
            headers: body ? { 'Content-Type': 'application/json' } : undefined,
            body: body ? JSON.stringify(body) : undefined,
        });
    } catch (e) {
        throw new Error('เชื่อมต่อเซิร์ฟเวอร์ไม่ได้ ลองใหม่อีกครั้ง');
    }
    let data = null;
    try { data = await res.json(); } catch (e) { /* not JSON */ }
    if (!res.ok) {
        const detail = data && data.detail;
        if (typeof detail === 'string') throw new Error(detail);
        if (res.status === 422) throw new Error('ข้อมูลไม่ครบหรือรูปแบบไม่ถูกต้อง');
        throw new Error(`คำขอล้มเหลว (${res.status})`);
    }
    return data;
}

export const listProviders = () => api('GET', '/api/providers');

export function notifyChanged(detail = {}) {
    window.dispatchEvent(new CustomEvent(PROVIDERS_CHANGED, { detail }));
}

export async function refreshProviderModels(providerId) {
    try {
        const r = await api('POST', `/api/providers/${encodeURIComponent(providerId)}/models/refresh`);
        toast(`ดึงรายการโมเดลได้ ${r.fetched} รายการ`);
        notifyChanged({ providerId });
        return r;
    } catch (e) {
        toast(e.message, 'bad');
        throw e;
    }
}

export async function addManualModel(providerId, model) {
    const providers = await listProviders();
    const p = providers.find((x) => x.id === providerId);
    if (!p) throw new Error('ไม่พบผู้ให้บริการนี้');
    const list = p.manual_models.slice();
    if (!list.includes(model)) list.push(model);
    const saved = await api('POST', '/api/providers', { id: providerId, manual_models: list });
    notifyChanged({ providerId, model, select: true });
    return saved;
}

/* ── tiny helpers ────────────────────────────────────────────────────── */
let restoreFocusTo = null;

function trapTab(root, ev) {
    if (ev.key !== 'Tab') return;
    const f = [...root.querySelectorAll('button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])')]
        .filter((n) => !n.disabled && !n.hidden && n.offsetParent !== null);
    if (!f.length) return;
    const first = f[0], last = f[f.length - 1];
    if (ev.shiftKey && document.activeElement === first) { ev.preventDefault(); last.focus(); }
    else if (!ev.shiftKey && document.activeElement === last) { ev.preventDefault(); first.focus(); }
}

async function withBusy(btn, label, fn) {
    const html = btn.innerHTML;
    btn.disabled = true;
    btn.innerHTML = `${icon('loader', 'spin')} ${esc(label)}`;
    try { return await fn(); } finally { btn.disabled = false; btn.innerHTML = html; }
}

/* ═══ Provider sheet ═══════════════════════════════════════════════════ */
const SHEET_HTML = `
<div id="pvModal" class="modal" hidden>
  <div class="modal-card" role="dialog" aria-modal="true" aria-labelledby="pvModalTitle">
    <div class="modal-head">
      <div class="modal-title"><h2 id="pvModalTitle">เพิ่มผู้ให้บริการใหม่</h2><span id="pvDirty" class="pill pill-orange" hidden>ยังไม่บันทึก</span></div>
      <button id="pvCloseBtn" class="icon-btn" type="button" aria-label="ปิด">${icon('x')}</button>
    </div>
    <div class="modal-body">
      <div class="grid-2">
        <div class="field">
          <label class="field-label" for="pvId">Provider ID</label>
          <input id="pvId" class="input" placeholder="เช่น my-vllm" autocomplete="off" spellcheck="false">
          <small class="help">ใช้ได้เฉพาะ a-z, 0-9 และ - · ตั้งแล้วเปลี่ยนไม่ได้</small>
        </div>
        <div class="field">
          <label class="field-label" for="pvName">ชื่อที่แสดง</label>
          <input id="pvName" class="input" placeholder="เว้นว่างได้ · ภาษาไทยได้" autocomplete="off">
          <small class="help">เว้นว่างจะใช้ Provider ID แทน</small>
        </div>
      </div>
      <div class="field">
        <label class="field-label" for="pvBase">Base URL</label>
        <input id="pvBase" class="input" placeholder="https://example.com/v1" autocomplete="off" spellcheck="false" inputmode="url">
        <small id="pvBaseHint" class="help"></small>
      </div>
      <div class="field">
        <label class="field-label" for="pvFormat">รูปแบบ API</label>
        <select id="pvFormat" class="select">
          <option value="openai-chat">OpenAI Chat Completions (/chat/completions)</option>
          <option value="openai-responses">OpenAI Responses (/responses)</option>
          <option value="anthropic-messages">Anthropic Messages (/v1/messages)</option>
        </select>
      </div>
      <div class="field">
        <label class="field-label" for="pvKey">API Key</label>
        <input id="pvKey" type="password" class="input" autocomplete="new-password" spellcheck="false" placeholder="ไม่ต้องใส่ถ้าปลายทางไม่ใช้คีย์">
        <small id="pvKeyHint" class="help">ใส่หลายคีย์คั่นด้วยคอมม่าเพื่อหมุนเวียนใช้ · เก็บในเครื่องนี้ และจะไม่ถูกแสดงอีก</small>
        <label class="check" id="pvClearKeyRow" hidden><input type="checkbox" id="pvClearKey"> ลบคีย์ที่บันทึกไว้</label>
      </div>
      <div class="field">
        <div class="field-head">
          <label class="field-label" for="pvModelInput">โมเดล</label>
          <button id="pvFetchBtn" class="btn btn-ghost btn-sm" type="button">${icon('refresh')} ดึงรายการโมเดล</button>
        </div>
        <div class="inline-add">
          <input id="pvModelInput" class="input" placeholder="พิมพ์ชื่อโมเดลเอง แล้วกด Enter" autocomplete="off" spellcheck="false">
          <button id="pvAddModelBtn" class="btn btn-ghost" type="button">เพิ่มโมเดล</button>
        </div>
        <div id="pvModels" class="chips"></div>
        <small class="help">ชื่อที่ไม่อยู่ในรายการก็ส่งไปตามที่พิมพ์ · ถ้าไม่มีรายการเลย ระบบจะถาม /models ตอนใช้งาน</small>
      </div>
      <div class="switch-row">
        <label for="pvEnabled">เปิดใช้งาน</label>
        <input type="checkbox" id="pvEnabled" class="switch" checked>
      </div>
      <div id="pvTestResult" class="banner" role="status" hidden></div>
    </div>
    <div class="modal-foot">
      <button id="pvTestBtn" class="btn btn-ghost" type="button">${icon('plug')} บันทึกและทดสอบการเชื่อมต่อ</button>
      <span class="spacer"></span>
      <button id="pvCancelBtn" class="btn btn-ghost" type="button">ยกเลิก</button>
      <button id="pvSaveBtn" class="btn btn-primary" type="button">บันทึก</button>
    </div>
  </div>
</div>`;

let sheet = null;      // { el, refs }
let edit = null;       // state of the open form
let onSavedCb = null;

function buildSheet() {
    if (sheet) return sheet;
    const wrap = document.createElement('div');
    wrap.innerHTML = SHEET_HTML.trim();
    const root = wrap.firstElementChild;
    document.body.appendChild(root);
    const $ = (id) => root.querySelector('#' + id);
    const r = {
        modal: root, title: $('pvModalTitle'), closeBtn: $('pvCloseBtn'), cancelBtn: $('pvCancelBtn'),
        id: $('pvId'), name: $('pvName'), base: $('pvBase'), baseHint: $('pvBaseHint'), format: $('pvFormat'),
        key: $('pvKey'), keyHint: $('pvKeyHint'), clearKeyRow: $('pvClearKeyRow'), clearKey: $('pvClearKey'),
        modelInput: $('pvModelInput'), addModelBtn: $('pvAddModelBtn'), models: $('pvModels'), fetchBtn: $('pvFetchBtn'),
        enabled: $('pvEnabled'), testBtn: $('pvTestBtn'), saveBtn: $('pvSaveBtn'), result: $('pvTestResult'), dirty: $('pvDirty'),
    };
    sheet = { el: root, r };

    r.base.addEventListener('input', updateBaseHint);
    r.format.addEventListener('change', updateBaseHint);
    r.id.addEventListener('input', () => { r.id.value = r.id.value.toLowerCase().replace(/[^a-z0-9-]/g, ''); });
    r.addModelBtn.addEventListener('click', addModelFromInput);
    r.modelInput.addEventListener('keydown', (ev) => {
        if (ev.key === 'Enter' && !ev.isComposing) { ev.preventDefault(); addModelFromInput(); }
    });
    r.models.addEventListener('click', (ev) => {
        const b = ev.target.closest('button[data-rm]');
        if (!b) return;
        edit.manual.splice(Number(b.dataset.rm), 1);
        renderChips();
    });
    r.closeBtn.addEventListener('click', requestClose);
    r.cancelBtn.addEventListener('click', requestClose);
    root.addEventListener('mousedown', (ev) => { if (ev.target === root) requestClose(); });
    root.addEventListener('input', updateDirty);
    root.addEventListener('change', updateDirty);
    root.addEventListener('keydown', (ev) => {
        if (ev.key === 'Escape') { ev.stopPropagation(); requestClose(); }
        else trapTab(root, ev);
    });

    r.saveBtn.addEventListener('click', () => withBusy(r.saveBtn, 'กำลังบันทึก…', async () => {
        try {
            const saved = await saveForm();
            toast('บันทึกแล้ว');
            notifyChanged({ providerId: saved.id, model: firstModel(saved), select: edit.created });
            const cb = onSavedCb;
            closeSheet();
            if (cb) cb(saved);
        } catch (e) { showResult(false, e.message); }
    }));

    r.testBtn.addEventListener('click', () => withBusy(r.testBtn, 'กำลังทดสอบ…', async () => {
        try {
            const saved = await saveForm();
            const t = await api('POST', `/api/providers/${encodeURIComponent(saved.id)}/test`);
            showResult(t.ok, t.message);
            const fresh = (await listProviders()).find((x) => x.id === saved.id);
            if (fresh) { edit.fetched = fresh.fetched_models.slice(); renderChips(); }
            notifyChanged({ providerId: saved.id, model: firstModel(fresh || saved), select: edit.created });
            if (onSavedCb) onSavedCb(fresh || saved);
        } catch (e) { showResult(false, e.message); }
    }));

    r.fetchBtn.addEventListener('click', () => withBusy(r.fetchBtn, 'กำลังดึง…', async () => {
        try {
            const saved = await saveForm();
            const res = await api('POST', `/api/providers/${encodeURIComponent(saved.id)}/models/refresh`);
            edit.fetched = res.provider.fetched_models.slice();
            renderChips();
            showResult(true, `ดึงรายการโมเดลได้ ${res.fetched} รายการ`);
            notifyChanged({ providerId: saved.id, model: firstModel(res.provider), select: edit.created });
            if (onSavedCb) onSavedCb(res.provider);
        } catch (e) { showResult(false, e.message); }
    }));
    return sheet;
}

/* "ยังไม่บันทึก": compare the form with what was loaded / last saved (a typed key counts as a change) */
let baseline = '';
function snapshot() {
    const { r } = sheet;
    return JSON.stringify([r.id.value.trim(), r.name.value.trim(), r.base.value.trim(), r.format.value, r.enabled.checked,
        edit.manual, r.key.value.trim() ? 'key' : '', r.clearKey.checked, r.modelInput.value.trim()]);
}
function isDirty() { return !!sheet && !sheet.el.hidden && snapshot() !== baseline; }
function updateDirty() { if (sheet) sheet.r.dirty.hidden = !isDirty(); }
async function requestClose() {
    if (isDirty() && !await confirmDialog({
        title: 'ปิดโดยยังไม่บันทึก?', message: 'การเปลี่ยนแปลงที่ยังไม่บันทึกจะหายไป',
        confirmText: 'ปิดโดยไม่บันทึก', cancelText: 'กลับไปแก้ไข', danger: true })) return;
    closeSheet();
}

const firstModel = (p) => (p && ((p.manual_models || [])[0] || (p.fetched_models || [])[0])) || null;

/* path จริงของปลายทางที่มี client เฉพาะ: ไม่ใช่ /chat/completions ของ OpenAI
 * (เลือก "รูปแบบ API" ไม่มีผลกับสองเจ้านี้ — ฟอร์มจึงต้องบอกเส้นทางที่ระบบจะเรียกจริง) */
const CLIENT_PATH = { ollama: '/api/chat', llamacpp: '/v1/chat/completions' };

function updateBaseHint() {
    const { r } = sheet;
    const clientPath = CLIENT_PATH[r.id.value.trim()];
    let base = r.base.value.trim().replace(/\/+$/, '');
    if (clientPath) {
        r.baseHint.textContent = base
            ? `จะเรียก ${base}${clientPath} (API ของโปรแกรมนี้เอง)`
            : `ระบบจะต่อ ${clientPath} ท้าย Base URL`;
        return;
    }
    const path = FORMAT_PATH[r.format.value] || '';
    if (r.format.value === 'anthropic-messages') base = base.replace(/\/v1$/, '');
    r.baseHint.textContent = base ? `จะเรียก ${base}${path}` : `ระบบจะต่อ ${path} ท้าย Base URL`;
}

function renderChips() {
    const { r } = sheet;
    const manual = edit.manual.map((m, i) =>
        `<span class="chip">${esc(m)}<button type="button" class="chip-x" data-rm="${i}" aria-label="ลบโมเดล ${esc(m)}">${icon('x')}</button></span>`);
    const fetched = edit.fetched.filter((m) => !edit.manual.includes(m)).slice(0, 60)
        .map((m) => `<span class="chip chip-soft">${esc(m)}</span>`);
    const more = edit.fetched.filter((m) => !edit.manual.includes(m)).length - 60;
    if (more > 0) fetched.push(`<span class="chip chip-soft">+${more} รายการ</span>`);
    r.models.innerHTML = manual.concat(fetched).join('') || '<small class="help">ยังไม่มีรายการโมเดล</small>';
    updateDirty();
}

function addModelFromInput() {
    const { r } = sheet;
    // accepts several ids pasted at once (comma / newline separated)
    r.modelInput.value.split(/[,\n]/).map((s) => s.trim()).filter(Boolean).forEach((m) => {
        if (!edit.manual.includes(m)) edit.manual.push(m);
    });
    r.modelInput.value = '';
    renderChips();
}

function showResult(ok, message) {
    const { r } = sheet;
    r.result.hidden = false;
    r.result.className = 'banner ' + (ok ? 'ok' : 'error');
    r.result.innerHTML = `${icon(ok ? 'check-circle' : 'alert-triangle')}<span></span>`;
    r.result.lastElementChild.textContent = message;
}

function formBody() {
    const { r } = sheet;
    const body = {
        id: r.id.value.trim().toLowerCase(),
        name: r.name.value.trim(),
        base_url: r.base.value.trim(),
        api_format: r.format.value,
        manual_models: edit.manual,
        enabled: r.enabled.checked,
    };
    const key = r.key.value.trim();
    if (key) body.api_key = key;
    if (r.clearKey.checked && !key) body.clear_key = true;
    return body;
}

async function saveForm() {
    const { r } = sheet;
    addModelFromInput();
    const body = formBody();
    if (!body.id) throw new Error('กรอก Provider ID ก่อน');
    if (!body.base_url) throw new Error('กรอก Base URL ก่อน');
    const saved = await api('POST', '/api/providers', body);
    // after a save the form is the editor of this provider; the typed key is already sent, wipe it from the screen
    edit.exists = true;
    edit.hasKey = saved.has_key;
    edit.fetched = saved.fetched_models.slice();
    edit.manual = saved.manual_models.slice();
    r.id.disabled = true;
    r.key.value = '';
    r.clearKey.checked = false;
    r.clearKeyRow.hidden = !(saved.has_key && saved.key_source === 'stored');
    renderChips();
    baseline = snapshot();
    updateDirty();
    return saved;
}

export function openProviderSheet({ provider = null, onSaved = null } = {}) {
    const { r, el } = buildSheet();
    const p = provider;
    restoreFocusTo = document.activeElement;
    onSavedCb = onSaved;
    edit = {
        exists: !!p, created: !p, builtin: !!(p && p.builtin), hasKey: !!(p && p.has_key),
        manual: p ? p.manual_models.slice() : [],
        fetched: p ? p.fetched_models.slice() : [],
    };
    r.title.textContent = p ? `แก้ไข ${p.name}` : 'เพิ่มผู้ให้บริการใหม่';
    r.id.value = p ? p.id : '';
    r.id.disabled = !!p;
    r.name.value = p ? p.name : '';
    r.base.value = p ? p.base_url : '';
    r.format.value = p ? p.api_format : 'openai-chat';
    // providers with a special client (llama.cpp / Ollama) can't change format
    r.format.disabled = !!(p && p.builtin && ['llamacpp', 'ollama'].includes(p.id));
    r.key.value = '';
    r.clearKey.checked = false;
    r.clearKeyRow.hidden = !(p && p.has_key && p.key_source === 'stored');
    r.keyHint.textContent = p && p.has_key
        ? (p.key_source === 'env'
            ? 'ตอนนี้ใช้คีย์จากไฟล์ .env — ใส่คีย์ใหม่ที่นี่เพื่อใช้แทน'
            : 'มีคีย์บันทึกไว้แล้ว (ไม่แสดงอีก) · เว้นว่างเพื่อคงเดิม หรือใส่ใหม่เพื่อแทนที่')
        : 'ใส่หลายคีย์คั่นด้วยคอมม่าเพื่อหมุนเวียนใช้ · เก็บในเครื่องนี้ และจะไม่ถูกแสดงอีก';
    r.enabled.checked = p ? p.enabled : true;
    r.modelInput.value = '';
    r.result.hidden = true;
    r.fetchBtn.disabled = false;
    updateBaseHint();
    renderChips();
    baseline = snapshot();
    r.dirty.hidden = true;
    el.hidden = false;
    (p ? r.name : r.id).focus();
}

export function closeSheet() {
    if (!sheet || sheet.el.hidden) return;
    sheet.el.hidden = true;
    sheet.r.key.value = '';
    onSavedCb = null;
    if (restoreFocusTo && restoreFocusTo.focus) { try { restoreFocusTo.focus(); } catch (e) { /* element gone */ } }
}

/* ═══ Add-model dialog ═════════════════════════════════════════════════ */
let mdlg = null;

export async function openAddModelDialog({ providerId = null, onAdded = null } = {}) {
    if (!mdlg) {
        const wrap = document.createElement('div');
        wrap.innerHTML = `
<div class="modal" id="amModal" hidden>
  <div class="modal-card modal-sm" role="dialog" aria-modal="true" aria-labelledby="amTitle">
    <div class="modal-head">
      <h2 id="amTitle">เพิ่มโมเดล</h2>
      <button class="icon-btn" type="button" id="amClose" aria-label="ปิด">${icon('x')}</button>
    </div>
    <div class="modal-body">
      <div class="field">
        <label class="field-label" for="amProvider">ผู้ให้บริการ</label>
        <select id="amProvider" class="select"></select>
      </div>
      <div class="field">
        <label class="field-label" for="amModel">รหัสโมเดล (Model ID)</label>
        <input id="amModel" class="input" placeholder="เช่น gpt-4o-mini" autocomplete="off" spellcheck="false">
        <small class="help">เก็บเป็นโมเดลที่เพิ่มเองของผู้ให้บริการนี้ · ใส่หลายชื่อคั่นด้วยคอมม่าได้</small>
      </div>
      <div id="amErr" class="banner error" role="alert" hidden></div>
    </div>
    <div class="modal-foot">
      <span class="spacer"></span>
      <button class="btn btn-ghost" type="button" id="amCancel">ยกเลิก</button>
      <button class="btn btn-primary" type="button" id="amSave">เพิ่มโมเดล</button>
    </div>
  </div>
</div>`;
        const root = wrap.firstElementChild;
        document.body.appendChild(root);
        const q = (id) => root.querySelector('#' + id);
        mdlg = { root, provider: q('amProvider'), model: q('amModel'), err: q('amErr'), save: q('amSave'), cb: null, restore: null };
        const close = () => {
            root.hidden = true;
            if (mdlg.restore && mdlg.restore.focus) { try { mdlg.restore.focus(); } catch (e) { /* gone */ } }
        };
        mdlg.close = close;
        q('amClose').addEventListener('click', close);
        q('amCancel').addEventListener('click', close);
        root.addEventListener('mousedown', (ev) => { if (ev.target === root) close(); });
        root.addEventListener('keydown', (ev) => {
            if (ev.key === 'Escape') { ev.stopPropagation(); close(); } else trapTab(root, ev);
            if (ev.key === 'Enter' && ev.target === mdlg.model && !ev.isComposing) { ev.preventDefault(); q('amSave').click(); }
        });
        q('amSave').addEventListener('click', () => withBusy(q('amSave'), 'กำลังเพิ่ม…', async () => {
            const ids = mdlg.model.value.split(/[,\n]/).map((s) => s.trim()).filter(Boolean);
            const pid = mdlg.provider.value;
            mdlg.err.hidden = true;
            if (!pid) { mdlg.err.textContent = 'เลือกผู้ให้บริการก่อน'; mdlg.err.hidden = false; return; }
            if (!ids.length) { mdlg.err.textContent = 'กรอกรหัสโมเดลก่อน'; mdlg.err.hidden = false; mdlg.model.focus(); return; }
            try {
                for (const id of ids) await addManualModel(pid, id);
                toast(`เพิ่มโมเดล ${ids[0]}${ids.length > 1 ? ` และอีก ${ids.length - 1} รายการ` : ''} แล้ว`);
                const cb = mdlg.cb;
                close();
                if (cb) cb(pid, ids[0]);
            } catch (e) { mdlg.err.textContent = e.message; mdlg.err.hidden = false; }
        }));
    }
    mdlg.restore = document.activeElement;
    mdlg.cb = onAdded;
    mdlg.err.hidden = true;
    mdlg.model.value = '';
    try {
        const providers = (await listProviders()).filter((p) => p.enabled);
        mdlg.provider.innerHTML = providers.map((p) => `<option value="${esc(p.id)}">${esc(p.name)}</option>`).join('');
        if (providerId && providers.some((p) => p.id === providerId)) mdlg.provider.value = providerId;
    } catch (e) {
        mdlg.provider.innerHTML = '';
        mdlg.err.textContent = e.message;
        mdlg.err.hidden = false;
    }
    mdlg.root.hidden = false;
    mdlg.model.focus();
}
