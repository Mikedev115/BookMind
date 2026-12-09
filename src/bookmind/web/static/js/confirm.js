/* One shared confirm dialog (replaces window.confirm). Resolves true / false. */
import { esc } from './icons.js?v=1';

export function confirmDialog({ title = 'ยืนยัน', message = '', confirmText = 'ยืนยัน', cancelText = 'ยกเลิก', danger = false } = {}) {
    return new Promise((resolve) => {
        const prev = document.activeElement;
        const root = document.createElement('div');
        root.className = 'modal';
        root.innerHTML = `
            <div class="modal-card modal-sm" role="alertdialog" aria-modal="true" aria-labelledby="cfTitle" aria-describedby="cfMsg">
                <div class="modal-head"><h2 id="cfTitle">${esc(title)}</h2></div>
                <div class="modal-body"><p class="confirm-msg" id="cfMsg">${esc(message)}</p></div>
                <div class="modal-foot">
                    <span class="spacer"></span>
                    <button type="button" class="btn btn-ghost" data-cf="no">${esc(cancelText)}</button>
                    <button type="button" class="btn ${danger ? 'btn-danger-solid' : 'btn-primary'}" data-cf="yes">${esc(confirmText)}</button>
                </div>
            </div>`;
        document.body.appendChild(root);
        const done = (v) => {
            root.remove();
            if (prev && prev.focus) { try { prev.focus(); } catch (e) { /* element gone */ } }
            resolve(v);
        };
        root.addEventListener('click', (e) => {
            const b = e.target.closest('[data-cf]');
            if (b) done(b.dataset.cf === 'yes');
        });
        root.addEventListener('mousedown', (e) => { if (e.target === root) done(false); });
        root.addEventListener('keydown', (e) => {
            if (e.key === 'Escape') { e.stopPropagation(); done(false); return; }
            if (e.key === 'Tab') {   // two buttons: keep focus inside the dialog
                const f = [...root.querySelectorAll('button')];
                const i = f.indexOf(document.activeElement);
                e.preventDefault();
                f[(i + (e.shiftKey ? -1 : 1) + f.length) % f.length].focus();
            }
        });
        // destructive actions start on "cancel" so Enter can't delete by accident
        root.querySelector(danger ? '[data-cf="no"]' : '[data-cf="yes"]').focus();
    });
}
