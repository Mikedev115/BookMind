/* หน้าจัดการผู้ให้บริการโมเดล (Providers) — รายการ + เปิด/ปิด/ทดสอบ/แก้ไข/ลบ
 * ฟอร์มเพิ่ม/แก้ไขใช้คอมโพเนนต์ร่วม providers_ui.js (เหมือนที่เปิดได้จากหน้าแชทและหน้าตั้งค่า)
 * คีย์เป็น write-only: เซิร์ฟเวอร์ส่งกลับแค่ has_key / key_count */
import { icon, esc } from './icons.js?v=1';
import { toast } from './toast.js?v=1';
import { confirmDialog } from './confirm.js?v=1';
import { api, listProviders, openProviderSheet, FORMAT_LABEL, PROVIDERS_CHANGED } from './providers_ui.js?v=3';

const list = document.getElementById('pvList');
const count = document.getElementById('pvCount');
let providers = [];
let localStates = {};   // id -> ผลตรวจเซิร์ฟเวอร์ local (รันอยู่ไหม/โมเดล/คำใบ้)

async function load() {
    try {
        providers = await listProviders();
    } catch (e) {
        list.innerHTML = `<p class="empty">โหลดรายการไม่สำเร็จ: ${esc(e.message)}</p>`;
        return;
    }
    render();
    refreshModelCounts();
    loadLocalStates();
}

/* สถานะเซิร์ฟเวอร์ในเครื่อง: ถามครั้งเดียวได้ครบทั้งรันอยู่/ไม่รัน/โมเดล — หน้าจอไม่ต้องรอกดอะไร */
async function loadLocalStates() {
    try {
        const states = await api('GET', '/api/local-servers');
        let changed = false;
        for (const st of states) {
            const prev = localStates[st.id];
            if (!prev || prev.running !== st.running || (prev.models || []).length !== (st.models || []).length) changed = true;
            localStates[st.id] = st;
            // ตัวเลขบนแถวใช้รายการที่ตรวจได้จริง ไม่รอแคชเดิมของ registry (ผลตรวจคือของสด ณ ตอนโหลด)
            const p = providers.find((x) => x.id === st.id);
            const ids = (st.models || []).map((m) => m.id);
            if (p && st.running && ids.length && ids.join('\u0000') !== p.models.join('\u0000')) {
                p.models = ids;
                changed = true;
            }
        }
        if (changed) render();
    } catch (e) {
        /* สถานะเป็นข้อมูลเสริม — ดึงไม่ได้ก็ไม่ควรเด้ง error ใส่ผู้ใช้ */
    }
}

/* โมเดลที่ตรวจได้สด ๆ — ส่งให้ชีตแก้ไข แสดงได้ทันทีโดยไม่ต้องกด "ดึงรายการโมเดล" */
function withLocalModels(p) {
    const st = localStates[p.id];
    if (!st || !st.running || !(st.models || []).length) return p;
    return { ...p, fetched_models: st.models.map((m) => m.id) };
}

/* เชื่อมต่อได้แล้วให้รายชื่อโมเดลกลับมาเอง — ไม่ต้องกด "ดึงรายการโมเดล"
 * /api/llm-models ถาม /models เฉพาะรายที่แคชเก่าหรือยังว่าง แล้วคืนทั้งชุด:
 * ตัวเลขโมเดลจึงอัปเดตเองหลังเพิ่ม/แก้/ทดสอบ โดยไม่บล็อกการวาดรายการ */
let refreshingCounts = false;
async function refreshModelCounts() {
    if (refreshingCounts) return;
    refreshingCounts = true;
    try {
        const byId = await api('GET', '/api/llm-models');
        let changed = false;
        for (const p of providers) {
            const models = byId[p.id];
            if (!models || models.join('\u0000') === p.models.join('\u0000')) continue;
            p.models = models;
            changed = true;
        }
        if (changed) render();
    } catch (e) {
        /* ตัวเลขโมเดลเป็นข้อมูลเสริม: ดึงไม่ได้ก็ปล่อยเลขเดิมไว้ ไม่เด้ง error ใส่ผู้ใช้ */
    } finally {
        refreshingCounts = false;
    }
}

function statusPill(p) {
    if (!p.enabled) return '<span class="pill">ปิดอยู่</span>';
    if (p.requires_key && !p.has_key) return '<span class="pill pill-orange">ยังไม่มีคีย์</span>';
    const st = localStates[p.id];
    if (st && st.running) return '<span class="pill pill-green">กำลังทำงาน</span>';
    if (st && !st.running) return '<span class="pill pill-orange">ไม่ได้เปิด</span>';
    return '<span class="pill pill-green">พร้อมใช้</span>';
}

/* แถวของเซิร์ฟเวอร์ที่ไม่ได้เปิด: บอกเหตุและวิธีเปิด — "ทำไมโมเดลไม่ขึ้น" ต้องตอบได้บนหน้านี้ */
function localHint(p) {
    const st = localStates[p.id];
    if (!st || st.running) return '';
    const why = st.error ? esc(st.error) : 'ยังไม่ได้เปิด';
    return `<div class="pv-hint">${icon('info')} <span>${why}${st.hint ? ` — ${esc(st.hint)}` : ''}</span></div>`;
}

function render() {
    count.hidden = !providers.length;
    count.textContent = providers.length;
    if (!providers.length) {
        list.innerHTML = '<p class="empty">ยังไม่มีผู้ให้บริการ — กด “เพิ่มผู้ให้บริการใหม่” เพื่อเริ่มต้น</p>';
        return;
    }
    list.innerHTML = providers.map((p) => `
        <div class="row pv-row ${p.enabled ? '' : 'is-off'}" data-id="${esc(p.id)}">
            <span class="avatar ${p.logo ? 'has-logo' : ''}" aria-hidden="true">${p.logo
                ? `<img class="avatar-img" src="/static/logos/${esc(p.logo)}.svg?v=1" alt="">`
                : esc((p.name || p.id).charAt(0))}</span>
            <div class="row-text">
                <div class="row-title pv-name">
                    <span>${esc(p.name)}</span>
                    <span class="pv-id">${esc(p.id)}</span>
                </div>
                <div class="pv-tags">
                    ${statusPill(p)}
                    <span class="pill">${esc(FORMAT_LABEL[p.api_format] || p.api_format)}</span>
                    ${p.builtin ? '<span class="pill">มากับระบบ</span>' : ''}
                </div>
                <div class="pv-meta">
                    <span><code>${esc(p.base_url)}</code></span>
                    <span>${icon('key')} ${p.has_key ? (p.key_source === 'env' ? 'คีย์จาก .env' : `มีคีย์ ${p.key_count} ตัว`) : 'ไม่มีคีย์'}</span>
                    <span>${icon('cube')} ${p.models.length} โมเดล</span>
                </div>
                ${localHint(p)}
            </div>
            <div class="row-control pv-actions">
                <button class="btn btn-ghost btn-sm" data-act="test" type="button">${icon('plug')} ทดสอบ</button>
                <button class="btn btn-ghost btn-sm" data-act="edit" type="button">${icon('pen')} แก้ไข</button>
                ${p.builtin ? '' : `<button class="btn btn-danger btn-sm" data-act="delete" type="button">${icon('trash')} ลบ</button>`}
                <input type="checkbox" class="switch" data-act="toggle" aria-label="เปิดใช้งาน ${esc(p.name)}" ${p.enabled ? 'checked' : ''}>
            </div>
        </div>`).join('');
}

list.addEventListener('click', async (ev) => {
    const btn = ev.target.closest('button[data-act]');
    if (!btn) return;
    const id = btn.closest('.pv-row').dataset.id;
    const p = providers.find((x) => x.id === id);
    if (!p) return;
    const act = btn.dataset.act;
    const html = btn.innerHTML;
    try {
        if (act === 'edit') {
            openProviderSheet({ provider: withLocalModels(p), onSaved: load });
        } else if (act === 'delete') {
            if (!await confirmDialog({ title: `ลบผู้ให้บริการ “${p.name}” ?`, message: 'คีย์ที่บันทึกไว้จะถูกลบไปด้วย', confirmText: 'ลบ', danger: true })) return;
            await api('DELETE', `/api/providers/${encodeURIComponent(id)}`);
            toast('ลบแล้ว');
            await load();
        } else if (act === 'test') {
            btn.disabled = true;
            btn.innerHTML = `${icon('loader', 'spin')} กำลังทดสอบ…`;
            const r = await api('POST', `/api/providers/${encodeURIComponent(id)}/test`);
            toast(r.message, r.ok ? 'ok' : 'bad');
            await load();
        }
    } catch (e) {
        toast(e.message, 'bad');
    } finally {
        if (btn.isConnected) { btn.disabled = false; btn.innerHTML = html; }
    }
});

list.addEventListener('change', async (ev) => {
    const sw = ev.target.closest('input[data-act="toggle"]');
    if (!sw) return;
    const id = sw.closest('.pv-row').dataset.id;
    sw.disabled = true;
    try {
        await api('POST', '/api/providers', { id, enabled: sw.checked });
    } catch (e) {
        toast(e.message, 'bad');
    }
    await load();
});

document.getElementById('pvAddBtn').addEventListener('click', () => openProviderSheet({ onSaved: load }));
window.addEventListener(PROVIDERS_CHANGED, load);

load();
