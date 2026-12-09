/* Theme bootstrap — a classic (blocking) script loaded in <head> so there is no flash.
 * mode: 'light' | 'dark' | 'system' (default). 'system' leaves data-theme unset so the
 * CSS prefers-color-scheme rules apply. Wires every [data-theme-set] button on the page. */
(function () {
    'use strict';
    var KEY = 'bookmind-theme';
    var FONT_KEY = 'bookmind-font-size';
    var MOTION_KEY = 'bookmind-motion';
    var root = document.documentElement;

    function supported(key, allowed, fallback) {
        try {
            var v = localStorage.getItem(key);
            return allowed.indexOf(v) >= 0 ? v : fallback;
        } catch (e) { return fallback; }
    }

    function read() { return supported(KEY, ['light', 'dark'], 'system'); }

    /* Reading size and motion: attributes on <html> so the CSS in theme.css scales text and drops movement. */
    function applyPrefs() {
        root.setAttribute('data-font-size', supported(FONT_KEY, ['s', 'm', 'l'], 'm'));
        root.setAttribute('data-motion', supported(MOTION_KEY, ['full', 'reduce'], 'full'));
    }

    window.BookMindPrefs = {
        get: function () {
            return { fontSize: supported(FONT_KEY, ['s', 'm', 'l'], 'm'), motion: supported(MOTION_KEY, ['full', 'reduce'], 'full') };
        },
        setFontSize: function (v) { try { localStorage.setItem(FONT_KEY, v); } catch (e) { /* storage blocked */ } applyPrefs(); },
        setMotion: function (v) { try { localStorage.setItem(MOTION_KEY, v); } catch (e) { /* storage blocked */ } applyPrefs(); }
    };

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

    applyPrefs();
    apply(read());
    document.addEventListener('DOMContentLoaded', function () {
        applyPrefs();
        apply(read());
        document.addEventListener('click', function (e) {
            var b = e.target.closest ? e.target.closest('[data-theme-set]') : null;
            if (b) set(b.getAttribute('data-theme-set'));
        });
    });
})();
