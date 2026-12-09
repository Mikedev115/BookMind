/* คลังเอกสาร: อัปโหลด / รายการ / ลองใหม่ / ลบ */
import { icon, esc } from './icons.js?v=1';
import { toast } from './toast.js?v=1';
import { confirmDialog } from './confirm.js?v=1';

let allDocuments = [];
let currentPage = 1;
const pageSize = 10;
let parseOptions = { parsers: [] };      // filled from /api/rag-models: only what is installed here

const $ = (id) => document.getElementById(id);

async function loadDocuments() {
    try {
        const response = await fetch('/api/documents');
        const data = await response.json();
        allDocuments = (data.documents || []).reverse();
        const pages = Math.max(1, Math.ceil(allDocuments.length / pageSize));
        if (currentPage > pages) currentPage = pages;
        renderTable();
    } catch (err) {
        console.error('Failed to load documents:', err);
        toast('โหลดรายการเอกสารไม่สำเร็จ', 'bad');
    }
}

async function loadParseOptions() {
    try {
        const response = await fetch('/api/rag-models');
        const data = await response.json();
        parseOptions = { parsers: (data.parsers || []).filter((p) => p.available).map((p) => p.name) };
    } catch (err) {
        parseOptions = { parsers: [] };
    }
}

function parseCell(doc) {
    const parser = doc.parser || '';
    const ocr = doc.ocr && doc.ocr !== 'null' ? ` + ${doc.ocr}` : '';
    const label = parser ? `${esc(parser)}${esc(ocr)}` : '<span class="parse-none">—</span>';
    if (doc.status !== 'COMPLETED') return label;
    // the select is "what to use next" and starts at the configured reader; the chip above is
    // "what read this file". Selecting the current parser here would show the last run again and
    // hide that choosing nothing is the normal case.
    const options = ['', ...parseOptions.parsers].map((name) =>
        `<option value="${esc(name)}">${name ? esc(name) : 'ตามค่าตั้ง'}</option>`).join('');
    return `<div class="parse-cell">
            <span class="pill" title="ตัวอ่านที่ใช้กับไฟล์นี้">${label}</span>
            <select class="input parse-select" data-role="parser" aria-label="ตัวอ่านเมื่ออ่านใหม่: ${esc(doc.filename)}">${options}</select>
            <button type="button" class="icon-btn" data-act="reparse" title="อ่านใหม่" aria-label="อ่านใหม่: ${esc(doc.filename)}">${icon('refresh')}</button>
        </div>`;
}

function statusPill(status) {
    const s = String(status || '');
    const cls = `status-${s.toLowerCase()}`;
    const map = {
        COMPLETED: ['pill-green', 'check-circle', ''],
        ERROR: ['pill-red', 'alert-circle', ''],
        PROCESSING: ['pill-orange', 'loader', 'spin'],
    };
    const [tone, ic, spin] = map[s] || ['', 'clock', ''];
    return `<span class="pill ${tone} status-pill ${cls}">${icon(ic, spin)} ${esc(s)}</span>`;
}

function renderTable() {
    const body = $('docTableBody');
    const start = (currentPage - 1) * pageSize;
    const pageDocs = allDocuments.slice(start, start + pageSize);
    $('emptyState').hidden = allDocuments.length > 0;

    body.innerHTML = pageDocs.map((doc) => `
        <tr data-id="${Number(doc.id)}">
            <td data-label="ชื่อไฟล์"><span class="cell-file">${icon('file-text')}<span>${esc(doc.filename)}</span></span></td>
            <td data-label="ชื่อหนังสือ">${esc(doc.book_title || '-')}</td>
            <td data-label="หมวดหมู่"><span class="pill">${esc(doc.category || 'General')}</span></td>
            <td data-label="อ่านด้วย">${parseCell(doc)}</td>
            <td data-label="สถานะ">${statusPill(doc.status)}</td>
            <td data-label="ชิ้นส่วน" class="num">${Number(doc.total_chunks) || 0}</td>
            <td class="actions">
                ${doc.status === 'ERROR' ? `<button type="button" class="icon-btn" data-act="retry" aria-label="ลองใหม่: ${esc(doc.filename)}" title="ลองใหม่">${icon('refresh')}</button>` : ''}
                <button type="button" class="icon-btn icon-danger" data-act="delete" aria-label="ลบ: ${esc(doc.filename)}" title="ลบ">${icon('trash')}</button>
            </td>
        </tr>`).join('');
    renderPagination();
}

function renderPagination() {
    const el = $('pagination');
    el.innerHTML = '';
    const totalPages = Math.ceil(allDocuments.length / pageSize);
    if (totalPages <= 1) return;

    const info = document.createElement('span');
    info.className = 'pagination-info';
    info.textContent = `หน้า ${currentPage} จาก ${totalPages} (ทั้งหมด ${allDocuments.length} รายการ)`;
    el.appendChild(info);

    const mk = (html, disabled, onClick, active = false, label = '') => {
        const b = document.createElement('button');
        b.type = 'button';
        b.className = `btn btn-ghost btn-sm pagination-btn${active ? ' active' : ''}`;
        b.innerHTML = html;
        b.disabled = disabled;
        if (label) b.setAttribute('aria-label', label);
        if (active) b.setAttribute('aria-current', 'page');
        b.addEventListener('click', onClick);
        el.appendChild(b);
    };
    mk(`${icon('chevron-left')} ก่อนหน้า`, currentPage === 1, () => { currentPage--; renderTable(); });
    for (let i = 1; i <= totalPages; i++) mk(String(i), false, () => { currentPage = i; renderTable(); }, i === currentPage, `หน้า ${i}`);
    mk(`ถัดไป ${icon('chevron-right')}`, currentPage === totalPages, () => { currentPage++; renderTable(); });
}

/* ── row actions (event delegation) ── */
$('docTableBody').addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-act]');
    if (!btn) return;
    const id = btn.closest('tr').dataset.id;
    if (btn.dataset.act === 'retry') retryDoc(id, btn);
    else if (btn.dataset.act === 'reparse') reparseDoc(id, btn);
    else if (btn.dataset.act === 'delete') deleteDoc(id);
});

async function reparseDoc(id, btn) {
    const select = btn.closest('td').querySelector('select[data-role="parser"]');
    const parser = select ? select.value : '';
    const label = btn.innerHTML;
    btn.disabled = true;
    btn.innerHTML = icon('loader', 'spin');
    try {
        const response = await fetch(`/api/documents/${id}/reparse`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ parser: parser || null }),
        });
        const result = await response.json().catch(() => ({}));
        if (response.ok && result.success) toast(result.message, 'ok');
        else toast('อ่านใหม่ไม่สำเร็จ: ' + (result.message || response.status), 'bad');
    } catch (err) {
        toast('เชื่อมต่อเซิร์ฟเวอร์ไม่ได้', 'bad');
    }
    btn.disabled = false;
    btn.innerHTML = label;
    loadDocuments();
}

async function retryDoc(id, btn) {
    btn.disabled = true;
    btn.innerHTML = icon('loader', 'spin');
    try {
        const response = await fetch(`/api/retry/${id}`, { method: 'POST' });
        const result = await response.json();
        if (result.success) loadDocuments();
        else { toast('ลองใหม่ไม่สำเร็จ: ' + result.message, 'bad'); loadDocuments(); }
    } catch (err) {
        toast('เชื่อมต่อเซิร์ฟเวอร์ไม่ได้', 'bad');
        loadDocuments();
    }
}

async function deleteDoc(id) {
    if (!await confirmDialog({ title: 'ลบเอกสารนี้?', message: 'เนื้อหาจะถูกลบออกจากดัชนี (AI จะไม่ค้นเจออีก) และไฟล์ต้นฉบับจะถูกลบด้วย', confirmText: 'ลบเอกสาร', danger: true })) return;
    try {
        const res = await fetch(`/api/documents/${id}`, { method: 'DELETE' });
        if (!res.ok) {
            const body = await res.json().catch(() => ({}));
            toast('ลบไม่สำเร็จ: ' + (body.message || res.status), 'bad');
        }
        loadDocuments();
    } catch (err) {
        toast('ลบไม่สำเร็จ', 'bad');
    }
}

/* ── upload: drag & drop + file list ── */
const fileInput = $('fileInput');
const dropzone = $('dropzone');
const fileList = $('fileList');

function showSelected() {
    const files = [...fileInput.files];
    fileList.hidden = files.length === 0;
    fileList.innerHTML = files.map((f) => `<li>${icon('file')}<span class="fl-name">${esc(f.name)}</span><span class="fl-size">${(f.size / 1024 / 1024 >= 1 ? (f.size / 1024 / 1024).toFixed(1) + ' MB' : Math.max(1, Math.round(f.size / 1024)) + ' KB')}</span></li>`).join('');
}
fileInput.addEventListener('change', showSelected);
['dragenter', 'dragover'].forEach((t) => dropzone.addEventListener(t, (e) => { e.preventDefault(); dropzone.classList.add('dragover'); }));
['dragleave', 'drop'].forEach((t) => dropzone.addEventListener(t, (e) => { e.preventDefault(); dropzone.classList.remove('dragover'); }));
dropzone.addEventListener('drop', (e) => {
    if (e.dataTransfer && e.dataTransfer.files.length) {
        fileInput.files = e.dataTransfer.files;
        showSelected();
    }
});

const uploadForm = $('uploadForm');
const uploadLabel = $('uploadBtn').innerHTML;
uploadForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const files = fileInput.files;
    const bookTitle = $('bookTitle').value;
    const category = $('category').value;
    const uploadBtn = $('uploadBtn');
    uploadBtn.disabled = true;

    let successCount = 0;
    for (let i = 0; i < files.length; i++) {
        const file = files[i];
        uploadBtn.innerHTML = `${icon('loader', 'spin')} (${i + 1}/${files.length}) กำลังประมวลผล ${esc(file.name)}`;

        const formData = new FormData();
        formData.append('file', file);
        formData.append('book_title', files.length === 1 && bookTitle ? bookTitle : file.name.split('.')[0]);
        formData.append('category', category || 'General');

        try {
            const response = await fetch('/api/upload', { method: 'POST', body: formData });
            const result = await response.json();
            if (result.success) successCount++;
        } catch (err) {
            console.error('Upload error:', err);
        }
    }

    toast(`อัปโหลดเสร็จสิ้น ${successCount} ไฟล์ — AI กำลังเริ่มสร้างเวกเตอร์ในฉากหลัง`, successCount ? 'ok' : 'bad');
    uploadForm.reset();
    showSelected();
    loadDocuments();
    uploadBtn.disabled = false;
    uploadBtn.innerHTML = uploadLabel;
});

// Auto refresh the table while something is processing
setInterval(() => {
    if (document.querySelector('.status-processing')) loadDocuments();
}, 3000);

loadParseOptions().then(loadDocuments);
