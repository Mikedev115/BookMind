/* Settings page — loads/saves /api/settings, personas, RAG tuning. Provider/model adding is shared with the chat page. */
import { API } from './api.js?v=6';
import { toast } from './toast.js?v=1';
import { openProviderSheet, openAddModelDialog, refreshProviderModels, PROVIDERS_CHANGED } from './providers_ui.js?v=2';

let allModels = {};
let allPersonas = {};

const $ = (id) => document.getElementById(id);
const val = (id) => $(id).value;
const ADD_PROVIDER = '__add_provider__';
const ADD_MODEL = '__add_model__';

const RAG_PRESETS = {
    "1": {
        name: "ระดับ 1: รวดเร็ว & ประหยัด (Fast & Light)",
        desc: "เหมาะสำหรับการตอบคำถามทั่วไปอย่างรวดเร็ว ประหยัดรอบการทำงานของ AI และประหยัดโทเคนการประมวลผล",
        values: { chunkSize: 300, chunkOverlap: 50, topKRetrieval: 6, topKDisplay: 3, hybridDenseWeight: 0.70, relevanceThreshold: 0.20, rerankScoreGap: 0.25 }
    },
    "2": {
        name: "ระดับ 2: มาตรฐาน (Balanced - ค่าเริ่มต้น)",
        desc: "จุดสมดุลที่ดีที่สุดระหว่างความเร็ว ความลึก และความถูกต้องของข้อมูล เหมาะสำหรับระบบการทำงานทั่วไปส่วนใหญ่",
        values: { chunkSize: 500, chunkOverlap: 100, topKRetrieval: 10, topKDisplay: 5, hybridDenseWeight: 0.70, relevanceThreshold: 0.15, rerankScoreGap: 0.15 }
    },
    "3": {
        name: "ระดับ 3: เจาะลึก & เน้นบริบท (Detailed Context)",
        desc: "ค้นหาชิ้นข้อมูลที่ยาวและกว้างขึ้น เหมาะสำหรับวิเคราะห์คู่มือหรือเนื้อหาที่มีความต่อเนื่องเชื่อมโยงสูง",
        values: { chunkSize: 800, chunkOverlap: 150, topKRetrieval: 15, topKDisplay: 6, hybridDenseWeight: 0.75, relevanceThreshold: 0.12, rerankScoreGap: 0.12 }
    },
    "4": {
        name: "ระดับ 4: ความแม่นยำสูง (High Precision)",
        desc: "เพิ่มความครอบคลุมและคัดกรองอย่างละเอียด เหมาะกับการค้นหารายละเอียดปลีกย่อยในข้อมูลที่อาจมีความขัดแย้งกัน",
        values: { chunkSize: 1000, chunkOverlap: 200, topKRetrieval: 20, topKDisplay: 8, hybridDenseWeight: 0.80, relevanceThreshold: 0.10, rerankScoreGap: 0.08 }
    },
    "5": {
        name: "ระดับ 5: วิเคราะห์ขั้นสูงสุด (Agentic Ultimate)",
        desc: "ค้นหาข้อมูลขนาดกว้างและเปิดให้ AI วิเคราะห์ประเมินผลหลายๆ รอบจนกว่าจะมั่นใจที่สุด ช้าลงแต่ครบถ้วนที่สุด",
        values: { chunkSize: 1200, chunkOverlap: 250, topKRetrieval: 30, topKDisplay: 10, hybridDenseWeight: 0.85, relevanceThreshold: 0.08, rerankScoreGap: 0.05 }
    }
};

/* ── range sliders: paint the filled part of the track ── */
function syncRange(el) {
    const min = parseFloat(el.min) || 0, max = parseFloat(el.max) || 100, v = parseFloat(el.value) || 0;
    el.style.setProperty('--pct', `${((v - min) / (max - min)) * 100}%`);
}
const syncAllRanges = () => document.querySelectorAll('input[type="range"]').forEach(syncRange);

/* ── personas ── */
async function loadPersonasUI() {
    const personas = await API.fetchPersonas();
    allPersonas = personas.personas || {};
    const pSelect = $('personaId');
    pSelect.innerHTML = '';
    for (const [id, p] of Object.entries(allPersonas)) {
        const opt = document.createElement('option');
        opt.value = id;
        opt.textContent = p.meta?.label || id;
        pSelect.appendChild(opt);
    }
    updatePersonaDetails();
    return personas;
}

function updatePersonaDetails() {
    const id = $('personaId').value;
    const p = allPersonas[id];
    if (!p) return;
    $('pdLabel').textContent = p.meta?.label || id;
    $('pdDesc').textContent = p.meta?.description || '-';
    $('pdPrompt').textContent = p.prompt?.system_role || '';
    $('pdTone').textContent = p.prompt?.tone || 'N/A';
    $('pdLang').textContent = p.prompt?.language || 'N/A';
    $('pdTemp').textContent = p.model_config?.temperature || 'N/A';
}
$('personaId').addEventListener('change', updatePersonaDetails);

/* ── init ── */
async function init() {
    try {
        const [models, settings] = await Promise.all([API.fetchModels(), API.fetchSettings()]);
        allModels = models;

        fillProviders(settings.gen_provider);
        fillModels(settings.gen_provider, settings.gen_model);

        // RAG model cards (independent keys). The saved value is only an override: the box shows what is
        // really in use (and where it comes from) once /api/rag-models answers.
        $('embeddingModel').value = settings.embedding_model || '';
        $('rerankerModel').value = settings.reranker_model || '';
        loadRagModels();
        const dev = settings.rag_device || 'auto';
        $('ragDeviceEmb').value = dev;
        $('ragDeviceRer').value = dev;
        $('keywordRetriever').value = settings.keyword_retriever || 'bm25';
        $('bm25Variant').value = settings.bm25_variant || 'okapi';
        $('bm25K1').value = settings.bm25_k1 !== undefined ? settings.bm25_k1 : 1.5;
        $('bm25B').value = settings.bm25_b !== undefined ? settings.bm25_b : 0.75;
        $('keywordTokenizer').value = settings.keyword_tokenizer || 'thai-newmm';

        // Agent
        $('agentMaxSteps').value = settings.agent_max_steps !== undefined ? settings.agent_max_steps : 0;
        $('agentToolTimeout').value = settings.agent_tool_timeout !== undefined ? settings.agent_tool_timeout : 60;

        // Persona
        const personasData = await loadPersonasUI();
        const pSelect = $('personaId');
        if (settings.persona_id) pSelect.value = settings.persona_id;
        else if (personasData.default) pSelect.value = personasData.default;
        updatePersonaDetails();

        // RAG tuning
        $('chunkSize').value = settings.chunk_size || 500;
        $('chunkOverlap').value = settings.chunk_overlap !== undefined ? settings.chunk_overlap : 100;
        $('topKRetrieval').value = settings.top_k_retrieval || 10;
        $('topKDisplay').value = settings.top_k_display || 5;
        const denseW = settings.hybrid_dense_weight !== undefined ? parseFloat(settings.hybrid_dense_weight) : 0.7;
        $('hybridDenseWeight').value = denseW;
        $('hybridBm25Weight').value = (1.0 - denseW).toFixed(2);
        $('relevanceThreshold').value = settings.relevance_threshold !== undefined ? settings.relevance_threshold : 0.15;
        $('rerankScoreGap').value = settings.rerank_score_gap !== undefined ? settings.rerank_score_gap : 0.15;

        checkCurrentPresetMatches();
    } catch (err) {
        console.error("Init failed:", err);
        toast('โหลดการตั้งค่าไม่สำเร็จ', 'bad');
    }
    updateSliderBadges();
}


/* ── RAG models: what is really in use + what is installed on this machine ── */
const SOURCE_LABEL = { db: 'ตั้งไว้ในหน้านี้', env: 'จากไฟล์ .env', default: 'ค่าเริ่มต้นของระบบ' };

function formatSize(bytes) {
    if (!bytes) return '';
    return bytes >= 1024 ** 3 ? `${(bytes / 1024 ** 3).toFixed(1)} GB` : `${Math.round(bytes / 1024 ** 2)} MB`;
}

function renderRagModel(kind, info, installedList, indexNote) {
    const input = $(`${kind}Model`);
    const note = $(`${kind}ModelInfo`);
    const chips = $(`${kind}LocalChips`);
    const datalist = $(`${kind}ModelList`);

    // nothing saved here -> show the model that is actually used as the placeholder
    if (info.source !== 'db') input.placeholder = info.model;
    note.textContent = `กำลังใช้: ${info.model} · ${SOURCE_LABEL[info.source] || info.source} · ` +
        (info.installed ? 'ติดตั้งในเครื่องแล้ว' : 'ยังไม่พบในเครื่อง (จะดาวน์โหลดตอนใช้ครั้งแรก)');

    // candidates: models of this kind first, then the rest (a name can't always tell the kind apart)
    const list = installedList.filter((m) => m.kind === kind).concat(installedList.filter((m) => m.kind === 'other'));
    datalist.replaceChildren(...list.map((m) => { const o = document.createElement('option'); o.value = m.id; return o; }));
    chips.replaceChildren();
    if (!list.length) return;
    const label = document.createElement('span');
    label.className = 'help';
    label.textContent = 'ในเครื่อง:';
    chips.append(label);
    list.forEach((m) => {
        const b = document.createElement('button');
        b.type = 'button';
        b.className = 'chip chip-toggle' + (m.id === info.model ? ' active' : '');
        b.textContent = m.size_bytes ? `${m.id} · ${formatSize(m.size_bytes)}` : m.id;
        b.setAttribute('aria-pressed', String(m.id === info.model));
        b.addEventListener('click', () => { input.value = m.id; input.dispatchEvent(new Event('input', { bubbles: true })); });
        chips.append(b);
    });
}

async function loadRagModels() {
    try {
        const r = await API.fetchRagModels();
        renderRagModel('embedding', r.embedding, r.local_models);
        renderRagModel('reranker', r.reranker, r.local_models);
        const warn = $('embeddingIndexWarn');
        warn.hidden = r.index_matches_embedding;
        if (!r.index_matches_embedding) {
            $('embeddingIndexWarnText').textContent =
                `ดัชนีปัจจุบันสร้างด้วย ${r.index.embedding_model} แต่ตั้งโมเดลไว้เป็น ${r.embedding.model} — ` +
                'ต้องสร้างดัชนีใหม่ (python build_index.py --force) ไม่เช่นนั้นการค้นหาจะใช้ไม่ได้';
        }
    } catch (err) {
        console.error('rag-models failed', err);
        $('embeddingModelInfo').textContent = $('rerankerModelInfo').textContent = 'โหลดข้อมูลโมเดลในเครื่องไม่สำเร็จ';
    }
}

/* ── sliders, badges, visualisers ── */
function updateSliderBadges() {
    const chunkSizeVal = parseInt($('chunkSize').value) || 500;

    // Overlap must stay smaller than the chunk size
    const maxOverlap = chunkSizeVal - 10;
    $('chunkOverlap').max = maxOverlap;
    let chunkOverlapVal = parseInt($('chunkOverlap').value) || 100;
    if (chunkOverlapVal > maxOverlap) {
        chunkOverlapVal = maxOverlap;
        $('chunkOverlap').value = maxOverlap;
    }

    $('chunkSizeBadge').textContent = `${chunkSizeVal} ตัวอักษร`;
    $('chunkOverlapBadge').textContent = `${chunkOverlapVal} ตัวอักษร`;
    $('topKRetrievalBadge').textContent = `${val('topKRetrieval')} ชิ้นข้อมูล`;
    $('relevanceThresholdBadge').textContent = `${parseFloat(val('relevanceThreshold')).toFixed(2)} คะแนน`;
    $('topKDisplayBadge').textContent = `${val('topKDisplay')} ชิ้นข้อมูล`;
    $('rerankScoreGapBadge').textContent = `${parseFloat(val('rerankScoreGap')).toFixed(2)} Gap`;

    const hybridDense = parseFloat(val('hybridDenseWeight')) || 0.7;
    const hybridBm25 = (1.0 - hybridDense).toFixed(2);
    $('hybridBm25Weight').value = hybridBm25;
    $('hybridWeightBadge').textContent = `ความหมาย ${(hybridDense * 100).toFixed(0)}% · คำสำคัญ ${(hybridBm25 * 100).toFixed(0)}%`;
    $('visualSemantic').style.width = `${(hybridDense * 100).toFixed(0)}%`;
    $('visualKeyword').style.width = `${(hybridBm25 * 100).toFixed(0)}%`;

    updateChunkOverlapVisualizer(chunkSizeVal, chunkOverlapVal);
    syncAllRanges();
}

function updateChunkOverlapVisualizer(size, overlap) {
    const total = size * 2 - overlap;
    $('visualChunkA').style.width = `${(((size - overlap) / total) * 100).toFixed(2)}%`;
    $('visualOverlap').style.width = `${((overlap / total) * 100).toFixed(2)}%`;
    $('visualChunkB').style.width = `${(((size - overlap) / total) * 100).toFixed(2)}%`;
    $('visualOverlapLabel').textContent = `ส่วนทับซ้อน: ${overlap} ตัวอักษร`;
}

function animateSliderTo(id, targetVal, duration = 450) {
    const el = $(id);
    if (!el) return Promise.resolve();
    const startVal = parseFloat(el.value) || 0;
    if (startVal === targetVal) return Promise.resolve();
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
        el.value = targetVal;
        el.dispatchEvent(new Event('input'));
        return Promise.resolve();
    }
    return new Promise((resolve) => {
        const startTime = performance.now();
        function tick(now) {
            const progress = Math.min((now - startTime) / duration, 1);
            const ease = 1 - Math.pow(1 - progress, 3);
            el.value = startVal + (targetVal - startVal) * ease;
            el.dispatchEvent(new Event('input'));   // keeps badges/visualisers reactive
            if (progress < 1) requestAnimationFrame(tick);
            else { el.value = targetVal; el.dispatchEvent(new Event('input')); resolve(); }
        }
        requestAnimationFrame(tick);
    });
}

/* ── presets ── */
let isAnimatingPresets = false;
function setPresetDesc(title, desc) {
    const panel = $('presetDescPanel');
    panel.innerHTML = '';
    const s = document.createElement('strong'); s.textContent = title;
    const d = document.createElement('span'); d.textContent = desc;
    panel.append(s, d);
}

async function applyPreset(presetId) {
    const preset = RAG_PRESETS[presetId];
    if (!preset) return;
    isAnimatingPresets = true;
    document.querySelectorAll('.preset-card').forEach((c) => c.classList.remove('active'));
    const card = document.querySelector(`.preset-card[data-preset="${presetId}"]`);
    if (card) card.classList.add('active');
    setPresetDesc(preset.name, preset.desc);
    await Promise.all(Object.entries(preset.values).map(([id, v]) => animateSliderTo(id, v)));
    isAnimatingPresets = false;
    checkCurrentPresetMatches();
}

function setCustomMode() {
    if (isAnimatingPresets) return;   // skip while a preset animates
    document.querySelectorAll('.preset-card').forEach((c) => c.classList.remove('active'));
    $('presetCardCustom').classList.add('active');
    setPresetDesc('โปรไฟล์: กำหนดเอง (Custom Mode)', 'คุณกำลังปรับแต่งพารามิเตอร์การค้นหาด้วยตัวเอง เหมาะสำหรับการทดลองเชิงลึกเฉพาะตัว');
}

function checkCurrentPresetMatches() {
    const cur = {
        chunkSize: parseInt(val('chunkSize')),
        chunkOverlap: parseInt(val('chunkOverlap')),
        topKRetrieval: parseInt(val('topKRetrieval')),
        topKDisplay: parseInt(val('topKDisplay')),
        hybridDenseWeight: parseFloat(val('hybridDenseWeight')),
        relevanceThreshold: parseFloat(val('relevanceThreshold')),
        rerankScoreGap: parseFloat(val('rerankScoreGap')),
    };
    let matched = null;
    for (const [id, preset] of Object.entries(RAG_PRESETS)) {
        const v = preset.values;
        if (cur.chunkSize === v.chunkSize && cur.chunkOverlap === v.chunkOverlap &&
            cur.topKRetrieval === v.topKRetrieval && cur.topKDisplay === v.topKDisplay &&
            Math.abs(cur.hybridDenseWeight - v.hybridDenseWeight) < 0.01 &&
            Math.abs(cur.relevanceThreshold - v.relevanceThreshold) < 0.01 &&
            Math.abs(cur.rerankScoreGap - v.rerankScoreGap) < 0.01) { matched = id; break; }
    }
    if (matched) {
        document.querySelectorAll('.preset-card').forEach((c) => c.classList.remove('active'));
        document.querySelector(`.preset-card[data-preset="${matched}"]`).classList.add('active');
        setPresetDesc(RAG_PRESETS[matched].name, RAG_PRESETS[matched].desc);
    } else {
        setCustomMode();
    }
}

document.querySelectorAll('.preset-card[data-preset]').forEach((card) => {
    card.addEventListener('click', () => applyPreset(card.dataset.preset));
});

['chunkSize', 'chunkOverlap', 'topKRetrieval', 'topKDisplay', 'hybridDenseWeight', 'relevanceThreshold', 'rerankScoreGap'].forEach((id) => {
    $(id).addEventListener('input', () => { updateSliderBadges(); setCustomMode(); });
});

// RAG wizard step switching
document.querySelectorAll('.rag-step-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
        document.querySelectorAll('.rag-step-btn').forEach((b) => { b.classList.remove('active'); b.setAttribute('aria-pressed', 'false'); });
        document.querySelectorAll('.rag-step-panel').forEach((p) => p.classList.remove('active'));
        btn.classList.add('active');
        btn.setAttribute('aria-pressed', 'true');
        const panel = $(`step-${btn.dataset.step}`);
        if (panel) panel.classList.add('active');
    });
});

/* ── provider / model dropdowns (with “+ add” entries) ── */
const formatName = (n) => n.charAt(0).toUpperCase() + n.slice(1).toLowerCase();
let lastProvider = '';
let lastModel = '';

function fillProviders(selected) {
    const sel = $('genProvider');
    sel.innerHTML = '<option value="">เลือกค่ายโมเดล...</option>';
    Object.keys(allModels).sort().forEach((p) => {
        const opt = document.createElement('option');
        opt.value = p;
        opt.textContent = formatName(p);
        sel.appendChild(opt);
    });
    const add = document.createElement('option');
    add.value = ADD_PROVIDER;
    add.textContent = '+ เพิ่มผู้ให้บริการ…';
    sel.appendChild(add);
    sel.value = selected && allModels[selected] ? selected : '';
    lastProvider = sel.value;
}

function fillModels(provider, selectedModel) {
    const sel = $('genModel');
    sel.innerHTML = '<option value="">เลือกโมเดล...</option>';
    if (provider && allModels[provider]) {
        allModels[provider].forEach((m) => {
            const opt = document.createElement('option');
            opt.value = m;
            opt.textContent = m;
            sel.appendChild(opt);
        });
    }
    const add = document.createElement('option');
    add.value = ADD_MODEL;
    add.textContent = '+ เพิ่มโมเดล…';
    sel.appendChild(add);
    sel.value = selectedModel && [...sel.options].some((o) => o.value === selectedModel) ? selectedModel : '';
    lastModel = sel.value;
    $('genModelRefresh').disabled = !provider;
}

$('genProvider').addEventListener('change', () => {
    const sel = $('genProvider');
    if (sel.value === ADD_PROVIDER) {
        sel.value = lastProvider;
        openProviderSheet({});
        return;
    }
    lastProvider = sel.value;
    fillModels(sel.value, null);
});

$('genModel').addEventListener('change', () => {
    const sel = $('genModel');
    if (sel.value === ADD_MODEL) {
        sel.value = lastModel;
        const pid = val('genProvider');
        openAddModelDialog({ providerId: pid && pid !== ADD_PROVIDER ? pid : null });
        return;
    }
    lastModel = sel.value;
});

$('genModelRefresh').addEventListener('click', async () => {
    const pid = val('genProvider');
    if (!pid) return;
    const btn = $('genModelRefresh');
    btn.disabled = true;
    btn.firstElementChild.classList.add('spin');
    try { await refreshProviderModels(pid); } catch (e) { /* toasted */ }
    finally { btn.firstElementChild.classList.remove('spin'); btn.disabled = !val('genProvider'); }
});

// provider/model added or refreshed anywhere: reload the lists and select what was just added
window.addEventListener(PROVIDERS_CHANGED, async (e) => {
    const d = e.detail || {};
    try { allModels = await API.fetchModels(); } catch (err) { return; }
    let provider = val('genProvider');
    let model = val('genModel');
    if (d.select && d.providerId) { provider = d.providerId; model = d.model || ''; }
    fillProviders(provider);
    fillModels(val('genProvider'), model);
});

/* The two device selects are the same setting (rag_device): keep them in sync */
document.querySelectorAll('.rag-device').forEach((sel) => {
    sel.addEventListener('change', () => document.querySelectorAll('.rag-device').forEach((o) => { o.value = sel.value; }));
});

/* ── saving ── */
// Each collector returns {settings} or {error}; keys match the DB settings keys exactly.
const CARD_COLLECTORS = {
    llm: () => {
        const provider = val('genProvider'), model = val('genModel');
        return { settings: { gen_provider: provider === ADD_PROVIDER ? '' : provider, gen_model: model === ADD_MODEL ? '' : model } };
    },
    embedding: () => ({ settings: { embedding_model: val('embeddingModel').trim(), rag_device: val('ragDeviceEmb') } }),
    reranker: () => ({ settings: { reranker_model: val('rerankerModel').trim(), rag_device: val('ragDeviceRer') } }),
    bm25: () => {
        const k1 = parseFloat(val('bm25K1'));
        const b = parseFloat(val('bm25B'));
        if (isNaN(k1) || k1 < 0) return { error: 'ค่า k1 ต้องไม่ติดลบ' };
        if (isNaN(b) || b < 0 || b > 1) return { error: 'ค่า b ต้องอยู่ระหว่าง 0 - 1' };
        return { settings: {
            keyword_retriever: val('keywordRetriever'),
            bm25_variant: val('bm25Variant'),
            bm25_k1: k1,
            bm25_b: b,
            keyword_tokenizer: val('keywordTokenizer')
        } };
    },
    agent: () => {
        const steps = parseInt(val('agentMaxSteps'), 10);
        const timeout = parseFloat(val('agentToolTimeout'));
        if (isNaN(steps) || steps < 0) return { error: 'จำนวนรอบสูงสุดต้องเป็น 0 (ไม่จำกัด) หรือมากกว่า' };
        if (isNaN(timeout) || timeout < 1) return { error: 'เวลาสูงสุดต่อเครื่องมือต้องอย่างน้อย 1 วินาที' };
        return { settings: { agent_max_steps: steps, agent_tool_timeout: timeout } };
    }
};

function showCardStatus(btn, ok, message) {
    let st = btn.parentElement.querySelector('.card-status');
    if (!st) {
        st = document.createElement('span');
        st.className = 'card-status';
        st.setAttribute('role', 'status');
        btn.parentElement.insertBefore(st, btn);
    }
    st.className = `card-status ${ok ? 'ok' : 'err'}`;
    st.textContent = message;
    clearTimeout(st._t);
    st._t = setTimeout(() => { st.textContent = ''; }, 4000);
}

document.querySelectorAll('.card-save-btn').forEach((btn) => {
    btn.addEventListener('click', async () => {
        const result = CARD_COLLECTORS[btn.dataset.card]();
        if (result.error) { showCardStatus(btn, false, result.error); return; }
        try {
            await API.saveSettings(result.settings);
            showCardStatus(btn, true, 'บันทึกแล้ว');
            if (btn.dataset.card === 'embedding' || btn.dataset.card === 'reranker') loadRagModels();
        } catch (err) {
            showCardStatus(btn, false, 'บันทึกไม่สำเร็จ');
        }
    });
});

$('saveBtn').addEventListener('click', async () => {
    const chunkSize = parseInt(val('chunkSize'));
    const chunkOverlap = parseInt(val('chunkOverlap'));
    const topKRetrieval = parseInt(val('topKRetrieval'));
    const topKDisplay = parseInt(val('topKDisplay'));
    const hybridDenseWeight = parseFloat(val('hybridDenseWeight'));
    const hybridBm25Weight = parseFloat(val('hybridBm25Weight'));
    const relevanceThreshold = parseFloat(val('relevanceThreshold'));
    const rerankScoreGap = parseFloat(val('rerankScoreGap'));

    const bad = (m) => toast(m, 'bad');
    if (isNaN(chunkSize) || chunkSize < 100 || chunkSize > 2000) return bad("กรุณากรอกขนาดชิ้นส่วนข้อมูล (Chunk Size) อยู่ระหว่าง 100 - 2000");
    if (isNaN(chunkOverlap) || chunkOverlap < 0 || chunkOverlap >= chunkSize) return bad("กรุณากรอกความคาบเกี่ยวข้อมูล (Chunk Overlap) ให้ถูกต้อง (ต้องน้อยกว่าขนาดชิ้นส่วนข้อมูล)");
    if (isNaN(topKRetrieval) || topKRetrieval < 1) return bad("กรุณากรอก Top-K Retrieval ให้มากกว่า 0");
    if (isNaN(topKDisplay) || topKDisplay < 1 || topKDisplay > topKRetrieval) return bad("กรุณากรอก Top-K Display ให้มีค่าไม่เกิน Top-K Retrieval");
    if (isNaN(hybridDenseWeight) || hybridDenseWeight < 0 || hybridDenseWeight > 1) return bad("กรุณากรอกสัดส่วนเชิงความหมายให้อยู่ระหว่าง 0.0 - 1.0");

    const settings = { persona_id: val('personaId') };
    for (const collect of Object.values(CARD_COLLECTORS)) {
        const r = collect();
        if (r.error) return bad(r.error);
        Object.assign(settings, r.settings);
    }
    Object.assign(settings, {
        chunk_size: chunkSize,
        chunk_overlap: chunkOverlap,
        top_k_retrieval: topKRetrieval,
        top_k_display: topKDisplay,
        hybrid_dense_weight: hybridDenseWeight,
        hybrid_bm25_weight: hybridBm25Weight,
        relevance_threshold: relevanceThreshold,
        rerank_score_gap: rerankScoreGap
    });

    try {
        await API.saveSettings(settings);
        toast('บันทึกการตั้งค่าเรียบร้อยแล้ว');
    } catch (err) {
        bad('เกิดข้อผิดพลาดในการบันทึก');
    }
});

/* ── add persona ── */
const formEl = $('addPersonaForm');
$('showAddPersonaBtn').addEventListener('click', () => { formEl.hidden = false; $('newPersonaLabel').focus(); });
$('cancelAddPersonaBtn').addEventListener('click', () => { formEl.hidden = true; });

function setPressed(btn, on) {
    btn.classList.toggle('active', on);
    btn.setAttribute('aria-pressed', String(on));
}

// language: single choice
document.querySelectorAll('.lang-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
        document.querySelectorAll('.lang-btn').forEach((b) => setPressed(b, b === btn));
        $('newPersonaLang').value = btn.dataset.lang;
    });
});

// tone: multi-select, "neutral" is exclusive
document.querySelectorAll('.tone-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
        const neutral = document.querySelector('.tone-btn[data-tone="neutral"]');
        if (btn === neutral) {
            document.querySelectorAll('.tone-btn').forEach((b) => setPressed(b, b === neutral));
            return;
        }
        setPressed(neutral, false);
        setPressed(btn, !btn.classList.contains('active'));
        if (!document.querySelector('.tone-btn.active')) setPressed(neutral, true);
    });
});

$('saveNewPersonaBtn').addEventListener('click', async () => {
    const label = val('newPersonaLabel').trim();
    const prompt = val('newPersonaPrompt').trim();
    const tone = [...document.querySelectorAll('.tone-btn.active')].map((b) => b.dataset.tone).join(',') || 'neutral';
    const language = val('newPersonaLang');
    const temperature = parseFloat(val('newPersonaTemp')) || 0.5;

    if (!label || !prompt) { toast("กรุณากรอกชื่อบทบาทและ System Prompt", 'bad'); return; }

    try {
        const res = await API.createPersona({
            label,
            description: label,   // label doubles as description so the user isn't asked twice
            system_role: prompt,
            tone,
            language,
            temperature
        });
        if (res.status === 'created') {
            await loadPersonasUI();
            $('personaId').value = res.id;
            updatePersonaDetails();
            $('newPersonaLabel').value = '';
            $('newPersonaPrompt').value = '';
            $('newPersonaLang').value = 'th';
            $('newPersonaTemp').value = '0.5';
            document.querySelectorAll('.tone-btn').forEach((b) => setPressed(b, b.dataset.tone === 'neutral'));
            document.querySelectorAll('.lang-btn').forEach((b) => setPressed(b, b.dataset.lang === 'th'));
            formEl.hidden = true;
            toast('สร้างบทบาทใหม่เรียบร้อย อย่าลืมกดบันทึกการตั้งค่าด้านล่างด้วยนะครับ');
        }
    } catch (e) {
        toast('เกิดข้อผิดพลาด: ' + e.message, 'bad');
    }
});

/* ── tabs (arrow keys move between tabs) ── */
const tabBtns = [...document.querySelectorAll('.settings-tab-btn')];
const tabPanels = document.querySelectorAll('.settings-tab-panel');
function selectTab(btn, focus = false) {
    tabBtns.forEach((b) => { const on = b === btn; b.classList.toggle('active', on); b.setAttribute('aria-selected', String(on)); b.tabIndex = on ? 0 : -1; });
    tabPanels.forEach((p) => { const on = p.id === `tab-${btn.dataset.tab}`; p.classList.toggle('active', on); p.hidden = !on; });
    if (focus) btn.focus();
}
tabBtns.forEach((btn, i) => {
    btn.addEventListener('click', () => selectTab(btn));
    btn.addEventListener('keydown', (e) => {
        const n = e.key === 'ArrowRight' ? i + 1 : e.key === 'ArrowLeft' ? i - 1 : e.key === 'Home' ? 0 : e.key === 'End' ? tabBtns.length - 1 : null;
        if (n == null) return;
        e.preventDefault();
        selectTab(tabBtns[(n + tabBtns.length) % tabBtns.length], true);
    });
});

syncAllRanges();
init();
