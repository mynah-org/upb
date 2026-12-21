#!/usr/bin/env python3
"""Independent per-filter probe: each case starts from a fresh page load."""
import asyncio
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
URL = "file:///Users/gabrielemastrapasqua/Downloads/UPB_listening_gallery_v3/index.html"
SHELL_BIN = os.path.expanduser(
    "~/.cache/puppeteer/chrome-headless-shell/mac_arm-131.0.6778.204/"
    "chrome-headless-shell-mac-arm64/chrome-headless-shell"
)

CASES = {
    "lang_ar": ("f_lang", "ar", "change"),
    "lang_it": ("f_lang", "it", "change"),
    "quality_PASS": ("f_q", "PASS", "change"),
    "quality_FAIL": ("f_q", "FAIL", "change"),
    "search_common_voice": ("f_s", "common_voice", "input"),
    "search_ipa_faka": ("f_s", "faka", "input"),
    "checkpoint_a0_ema": ("f_ck", "a0 ema", "change"),
}


async def main():
    from pyppeteer import launch

    browser = await launch(
        executablePath=SHELL_BIN,
        headless=True,
        args=["--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage",
              "--hide-scrollbars", "--user-data-dir=/tmp/upb-gallery-prof-fprobe"],
    )
    out = {}
    try:
        for name, (fid, val, ev) in CASES.items():
            page = await browser.newPage()
            await page.goto(URL, {"waitUntil": "domcontentloaded", "timeout": 60000})
            await page.waitForSelector(".card", {"timeout": 15000})
            out[name] = await page.evaluate(
                """(args) => {
                    const [fid, val, ev] = args;
                    const el = document.getElementById(fid);
                    el.value = val;
                    el.dispatchEvent(new Event(ev, {bubbles: true}));
                    const vis = [...document.querySelectorAll('.card')]
                        .filter(c => c.style.display !== 'none');
                    return {
                        set_to: val,
                        countText: document.getElementById('count').textContent,
                        visible: vis.length,
                        langs: [...new Set(vis.map(c => c.dataset.lang))].sort(),
                    };
                }""",
                [fid, val, ev],
            )
            await page.close()
    finally:
        await browser.close()
    path = os.path.join(HERE, "filter_probe.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"WROTE {path}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.get_event_loop().run_until_complete(main()))
