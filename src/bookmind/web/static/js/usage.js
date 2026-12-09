/**
 * Usage — โทเคนสะสมของทั้งแชต + Cache hit (ป้ายใต้ช่องพิมพ์ กดดูรายละเอียด)
 *
 * ตัวเลขมาจาก metadata.usage ของข้อความ AI ที่เก็บไว้ (โหลดแชตเก่า) + event `done` (รอบที่เพิ่งจบ)
 * Cache hit = input จากแคช ÷ input รวม  ·  input ใหม่ = input รวม − input จากแคช  (ตามที่ Aetox แสดง)
 */
const total = { input: 0, output: 0, cached: 0 };

const fmt = (n) => (n >= 1e6 ? (n / 1e6).toFixed(1) + 'M' : n >= 1e3 ? (n / 1e3).toFixed(1) + 'k' : String(n));
const $ = (id) => document.getElementById(id);

function render() {
    const badge = $('usageBadge');
    if (!badge) return;
    const sum = total.input + total.output;
    badge.hidden = sum === 0;
    const hit = total.input > 0 && total.cached > 0 ? Math.round((total.cached / total.input) * 100) : null;
    $('usageBadgeText').textContent = `${fmt(sum)} tok` + (hit !== null ? ` · Cache hit ${hit}%` : '');
    $('usageInput').textContent = `${fmt(total.input)} tok`;
    $('usageOutput').textContent = `${fmt(total.output)} tok`;
    $('usageCached').textContent = `${fmt(total.cached)} tok`;
    $('usageHit').textContent = hit !== null ? `${hit}%` : '—';
    $('usageFresh').textContent = `${fmt(Math.max(0, total.input - total.cached))} tok`;
}

export const Usage = {
    init() {
        const badge = $('usageBadge'), pop = $('usagePopover');
        if (!badge || !pop) return;
        const set = (open) => { pop.hidden = !open; badge.setAttribute('aria-expanded', String(open)); };
        badge.addEventListener('click', (e) => { e.stopPropagation(); set(pop.hidden); });
        document.addEventListener('click', (e) => { if (!pop.contains(e.target)) set(false); });
        pop.addEventListener('keydown', (e) => { if (e.key === 'Escape') { set(false); badge.focus(); } });
        badge.addEventListener('keydown', (e) => { if (e.key === 'Escape') set(false); });
        render();
    },
    reset() {
        total.input = total.output = total.cached = 0;
        render();
    },
    add(u) {
        if (!u) return;
        total.input += u.prompt_tokens || 0;
        total.output += u.completion_tokens || 0;
        total.cached += u.cached_tokens || 0;
        render();
    },
};
