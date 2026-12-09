/* Inline SVG icons from the shared sprite (/static/icons.svg). Stroke style comes from .ic in theme.css. */
export const ICON_SPRITE = '/static/icons.svg';

export function icon(name, cls = '') {
    return `<svg class="ic${cls ? ' ' + cls : ''}" aria-hidden="true" focusable="false"><use href="${ICON_SPRITE}#i-${name}"></use></svg>`;
}

export function esc(s) {
    const d = document.createElement('div');
    d.textContent = s == null ? '' : String(s);
    return d.innerHTML;
}
