/* Theme bootstrap — a classic (blocking) script loaded in <head> so there is no flash.
 * mode: 'light' | 'dark' | 'system' (default). 'system' leaves data-theme unset so the
 * CSS prefers-color-scheme rules apply. Wires every [data-theme-set] button on the page. */
(function () {
    'use strict';
    var KEY = 'bookmind-theme';
    var root = document.documentElement;

    function read() {
        try {
            var v = localStorage.getItem(KEY);
            return v === 'light' || v === 'dark' ? v : 'system';
        } catch (e) { return 'system'; }
    }

    function apply(mode) {
        if (mode === 'light' || mode === 'dark') root.setAttribute('data-theme', mode);
        else root.removeAttribute('data-theme');
        var btns = document.querySelectorAll('[data-theme-set]');
        for (var i = 0; i < btns.length; i++) {
            var on = btns[i].getAttribute('data-theme-set') === mode;
            btns[i].classList.toggle('active', on);
            btns[i].setAttribute('aria-pressed', on ? 'true' : 'false');
        }
    }

    function set(mode) {
        try {
            if (mode === 'system') localStorage.removeItem(KEY);
            else localStorage.setItem(KEY, mode);
        } catch (e) { /* storage blocked: still apply for this page view */ }
        apply(mode);
    }

    apply(read());
    document.addEventListener('DOMContentLoaded', function () {
        apply(read());
        document.addEventListener('click', function (e) {
            var b = e.target.closest ? e.target.closest('[data-theme-set]') : null;
            if (b) set(b.getAttribute('data-theme-set'));
        });
    });
})();
