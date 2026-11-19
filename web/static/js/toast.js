/* One shared toast (aria-live) for all pages. */
let el = null;
let timer = null;

export function toast(message, kind = 'ok') {
    if (!el) {
        el = document.createElement('div');
        el.className = 'toast';
        el.setAttribute('role', 'status');
        el.setAttribute('aria-live', 'polite');
        document.body.appendChild(el);
    }
    el.textContent = message;
    el.dataset.kind = kind === true ? 'bad' : (kind === false ? 'ok' : kind);
    // restart the transition so consecutive toasts animate
    el.classList.remove('show');
    void el.offsetWidth;
    el.classList.add('show');
    clearTimeout(timer);
    timer = setTimeout(() => el.classList.remove('show'), kind === 'bad' || kind === true ? 5000 : 3200);
}
