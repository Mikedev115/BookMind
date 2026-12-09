/* Shared page shell for /settings, /providers and /admin: header with back link, title, top navigation and theme switch.
 * Usage: <header class="page-header" data-title="ตั้งค่า"></header> */
import { icon, esc } from './icons.js?v=1';

const NAV = [
    ['/admin', 'คลังเอกสาร', 'library'],
    ['/providers', 'ผู้ให้บริการ', 'server'],
    ['/settings', 'ตั้งค่า', 'sliders'],
];

const header = document.querySelector('header.page-header');
if (header) {
    const here = location.pathname.replace(/\/+$/, '') || '/';
    header.innerHTML = `
        <a href="/" class="btn btn-ghost btn-sm back-link" aria-label="กลับหน้าหลัก">${icon('chevron-left')}<span>กลับหน้าหลัก</span></a>
        <h1>${esc(header.dataset.title || '')}</h1>
        <nav class="page-nav" aria-label="เมนูหลัก">
            ${NAV.map(([href, label, ic]) => `<a class="nav-link" href="${href}" title="${label}"${href === here ? ' aria-current="page"' : ''}>${icon(ic)}<span>${label}</span></a>`).join('')}
        </nav>
        <div class="seg seg-icons" role="group" aria-label="ธีม">
            <button class="seg-btn" type="button" data-theme-set="light" aria-label="สว่าง" title="สว่าง">${icon('sun')}</button>
            <button class="seg-btn" type="button" data-theme-set="dark" aria-label="มืด" title="มืด">${icon('moon')}</button>
            <button class="seg-btn" type="button" data-theme-set="system" aria-label="ตามระบบ" title="ตามระบบ">${icon('monitor')}</button>
        </div>`;
}
