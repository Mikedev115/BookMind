/* One menu standard for every page that is not the chat: the same four destinations, in the same
 * place, with the current one marked. The page supplies the empty #appNav; this fills it.
 */
import { icon } from './icons.js?v=1';

const LINKS = [
    ['/admin', 'คลังเอกสาร', 'library'],
    ['/settings#providers', 'ผู้ให้บริการ', 'server'],
    ['/settings', 'ตั้งค่า', 'sliders'],
];

const host = document.getElementById('appNav');
if (host) {
    const path = location.pathname.replace(/\/+$/, '') || '/';
    host.innerHTML = LINKS.map(([href, label, ic]) => {
        const current = href === path ? ' aria-current="page"' : '';
        return `<a class="rail-link" href="${href}"${current}>${icon(ic)}<span>${label}</span></a>`;
    }).join('');
}
