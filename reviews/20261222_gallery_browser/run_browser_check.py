#!/usr/bin/env python3
"""Real-browser verification of UPB Listening Gallery v3 (file://, offline).

Drives chrome-headless-shell via pyppeteer: render, JS errors, filters,
blind toggle, and <audio> metadata/playback probes. Writes screenshots +
cdp_results.json next to this script. No network: file:// only.
"""
import asyncio
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
URL = "file:///Users/gabrielemastrapasqua/Downloads/UPB_listening_gallery_v3/index.html"
SHELL_BIN = os.path.expanduser(
    "~/.cache/puppeteer/chrome-headless-shell/mac_arm-131.0.6778.204/"
    "chrome-headless-shell-mac-arm64/chrome-headless-shell"
)
PROFILE = "/tmp/upb-gallery-prof-pypp"


async def main():
    from pyppeteer import launch

    results = {"url": URL, "browser": SHELL_BIN, "checks": {}, "js_errors": [], "console": []}
    browser = await launch(
        executablePath=SHELL_BIN,
        headless=True,
        args=[
            "--no-sandbox",
            "--disable-gpu",
            "--disable-dev-shm-usage",
            "--hide-scrollbars",
            "--autoplay-policy=no-user-gesture-required",
            f"--user-data-dir={PROFILE}",
        ],
    )
    try:
        page = await browser.newPage()
        await page.setViewport({"width": 1400, "height": 900})

        def on_pageerror(err):
            results["js_errors"].append(f"pageerror: {err}")

        def on_console(msg):
            entry = f"{msg.type}: {msg.text}"
            results["console"].append(entry)
            if msg.type == "error":
                results["js_errors"].append(f"console.error: {msg.text}")

        page.on("pageerror", on_pageerror)
        page.on("console", on_console)

        t0 = time.time()
        await page.goto(URL, {"waitUntil": "networkidle0", "timeout": 60000})
        results["checks"]["goto_ms"] = round((time.time() - t0) * 1000)
        await page.waitForSelector(".card", {"timeout": 15000})

        results["checks"]["title"] = await page.title()
        base = await page.evaluate(
            """() => ({
                cards: document.querySelectorAll('.card').length,
                audios: document.querySelectorAll('audio').length,
                countText: document.getElementById('count').textContent,
                visibleCards: [...document.querySelectorAll('.card')]
                    .filter(c => c.style.display !== 'none').length,
                bodyBlind: document.body.classList.contains('blind'),
                langOptions: document.getElementById('f_lang').options.length,
                ckOptions: document.getElementById('f_ck').options.length,
            })"""
        )
        results["checks"]["base"] = base

        await page.screenshot({"path": os.path.join(HERE, "01_first_viewport.png")})

        # ---- audio: force-load every <audio>, require finite duration > 0
        audio = await page.evaluate(
            """async () => {
                const els = [...document.querySelectorAll('audio')];
                const out = [];
                function probe(el) {
                    return new Promise((resolve) => {
                        const t0 = Date.now();
                        let done = false;
                        const finish = (ev) => {
                            if (done) return; done = true;
                            resolve({
                                src: (el.currentSrc || el.src || '').split('/').pop(),
                                duration: el.duration,
                                readyState: el.readyState,
                                networkState: el.networkState,
                                error: el.error ? (el.error.code + ':' + el.error.message) : null,
                                event: ev, ms: Date.now() - t0,
                            });
                        };
                        el.addEventListener('loadedmetadata', () => finish('loadedmetadata'), {once: true});
                        el.addEventListener('canplaythrough', () => finish('canplaythrough'), {once: true});
                        el.addEventListener('error', () => finish('error'), {once: true});
                        setTimeout(() => finish('timeout'), 6000);
                        try { el.preload = 'auto'; el.load(); } catch (e) { finish('throw:' + e); }
                    });
                }
                for (const el of els) out.push(await probe(el));
                return out;
            }"""
        )
        ok = [a for a in audio if a["duration"] and a["duration"] > 0 and a["event"] in ("loadedmetadata", "canplaythrough")]
        results["checks"]["audio"] = {
            "total": len(audio),
            "with_duration": len(ok),
            "failures": [a for a in audio if a not in ok][:20],
            "sample": audio[:3],
        }

        # muted-play probe on the first 5 (proves decode/play, autoplay policy relaxed)
        play_probe = await page.evaluate(
            """async () => {
                const els = [...document.querySelectorAll('audio')].slice(0, 5);
                const out = [];
                for (const el of els) {
                    const r = {src: (el.src || '').split('/').pop()};
                    try {
                        el.muted = true;
                        await el.play();
                        await new Promise(res => setTimeout(res, 400));
                        r.playing = !el.paused;
                        r.currentTime = el.currentTime;
                        r.duration = el.duration;
                        el.pause(); el.currentTime = 0;
                    } catch (e) { r.play_error = String(e); }
                    out.push(r);
                }
                return out;
            }"""
        )
        results["checks"]["audio_play_probe"] = play_probe

        # ---- filters
        async def set_and_count(js):
            return await page.evaluate(js)

        results["checks"]["filter_it"] = await set_and_count(
            """() => { const s = document.getElementById('f_lang'); s.value = 'it';
                s.dispatchEvent(new Event('change', {bubbles: true}));
                return {countText: document.getElementById('count').textContent,
                        visible: [...document.querySelectorAll('.card')].filter(c => c.style.display !== 'none').length,
                        visibleLangs: [...new Set([...document.querySelectorAll('.card')]
                        .filter(c => c.style.display !== 'none').map(c => c.dataset.lang))]}; }"""
        )
        await page.screenshot({"path": os.path.join(HERE, "02_filtered_it.png")})

        results["checks"]["filter_quality_pass"] = await set_and_count(
            """() => { const s = document.getElementById('f_q'); s.value = 'PASS';
                s.dispatchEvent(new Event('change', {bubbles: true}));
                return {countText: document.getElementById('count').textContent,
                        visible: [...document.querySelectorAll('.card')].filter(c => c.style.display !== 'none').length}; }"""
        )

        results["checks"]["filter_search"] = await set_and_count(
            """() => { const s = document.getElementById('f_s'); s.value = 'common_voice';
                s.dispatchEvent(new Event('input', {bubbles: true}));
                return {countText: document.getElementById('count').textContent,
                        visible: [...document.querySelectorAll('.card')].filter(c => c.style.display !== 'none').length}; }"""
        )

        results["checks"]["filter_reset"] = await set_and_count(
            """() => { document.getElementById('f_lang').value = '';
                document.getElementById('f_q').value = '';
                const s = document.getElementById('f_s'); s.value = '';
                s.dispatchEvent(new Event('input', {bubbles: true}));
                document.getElementById('f_lang').dispatchEvent(new Event('change', {bubbles: true}));
                return {countText: document.getElementById('count').textContent,
                        visible: [...document.querySelectorAll('.card')].filter(c => c.style.display !== 'none').length}; }"""
        )

        # ---- blind toggle
        await page.evaluate("() => document.getElementById('f_blind').click()")
        await asyncio.sleep(0.3)
        results["checks"]["blind_on"] = await page.evaluate(
            """() => {
                const m = document.querySelector('[data-metrics]');
                const b = document.querySelector('.badge');
                const note = document.querySelector('.hidden-note');
                const labelled = [...document.querySelectorAll('[data-blind]')].slice(0, 3)
                    .map(e => e.textContent.trim());
                return {
                    bodyBlind: document.body.classList.contains('blind'),
                    metricsDisplay: m ? getComputedStyle(m).display : null,
                    badgeDisplay: b ? getComputedStyle(b).display : null,
                    noteDisplay: note ? getComputedStyle(note).display : null,
                    labelledTexts: labelled,
                }; }"""
        )
        await page.screenshot({"path": os.path.join(HERE, "03_blind.png")})
        await page.evaluate("() => document.getElementById('f_blind').click()")
        await asyncio.sleep(0.3)
        results["checks"]["blind_off"] = await page.evaluate(
            """() => ({
                bodyBlind: document.body.classList.contains('blind'),
                metricsDisplay: getComputedStyle(document.querySelector('[data-metrics]')).display,
                labelledTexts: [...document.querySelectorAll('[data-blind]')].slice(0, 3)
                    .map(e => e.textContent.trim()),
            })"""
        )
    finally:
        await browser.close()

    out_path = os.path.join(HERE, "cdp_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(json.dumps(results, indent=2, ensure_ascii=False)[:6000])
    print(f"\nWROTE {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.get_event_loop().run_until_complete(main()))
