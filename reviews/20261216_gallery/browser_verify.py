#!/usr/bin/env python3
"""Browser-verify every player in a gallery pack via headless Chrome/CDP.

Loads pack/index.html over file:// in real Chromium, forces every <audio>
element to load metadata, and records duration/readyState/error per
player; also exercises the language/category/search filters. This proves
the players load and report real durations in a browser engine — it is
not human listening. Usage:

  browser_verify.py PACK_DIR [--chrome PATH] [--port N] [--out REPORT.json]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

DEFAULT_CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

JS_PLAYERS = """(async () => {
  const audios = [...document.querySelectorAll('audio')];
  const out = [];
  for (const a of audios) {
    a.preload = 'metadata';
    await new Promise((resolve) => {
      const done = () => resolve();
      a.addEventListener('loadedmetadata', done, {once:true});
      a.addEventListener('error', done, {once:true});
      setTimeout(done, 10000);
      a.load();
    });
    out.push({src: a.getAttribute('src'), duration: a.duration,
              readyState: a.readyState,
              error: a.error ? a.error.code : null,
              networkState: a.networkState});
  }
  return out;
})()"""

JS_FILTERS = """(() => {
  const before = document.querySelectorAll('tr.row').length;
  const sel = document.getElementById('f_lang');
  let res = {rows_before: before};
  if (sel && sel.options.length > 1) {
    sel.value = sel.options[1].value;
    sel.dispatchEvent(new Event('change'));
    res.rows_after_lang_filter = [...document.querySelectorAll('tr.row')]
      .filter(r => r.style.display !== 'none').length;
    sel.value = '';
    sel.dispatchEvent(new Event('change'));
  }
  const q = document.getElementById('f_q');
  if (q) {
    q.value = 'zzz-no-such-text-zzz';
    q.dispatchEvent(new Event('input'));
    res.rows_after_search_nomatch = [...document.querySelectorAll('tr.row')]
      .filter(r => r.style.display !== 'none').length;
  }
  return res;
})()"""


async def evaluate(ws, expr):
    import websockets
    await ws.send(json.dumps({"id": 1, "method": "Runtime.evaluate",
                              "params": {"expression": expr, "awaitPromise": True,
                                         "returnByValue": True}}))
    while True:
        msg = json.loads(await ws.recv())
        if msg.get("id") == 1:
            result = msg.get("result", {}).get("result", {})
            if "exceptionDetails" in msg.get("result", {}):
                raise RuntimeError(f"JS exception: {msg['result']['exceptionDetails']}")
            return result.get("value")


async def main_async(pack: Path, port: int):
    import websockets
    url = None
    for _ in range(50):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=2) as r:
                for entry in json.load(r):
                    if entry.get("type") == "page" and entry.get("webSocketDebuggerUrl"):
                        url = entry["webSocketDebuggerUrl"]
                        break
            if url:
                break
        except Exception:
            pass
        await asyncio.sleep(0.2)
    if not url:
        raise RuntimeError("no DevTools websocket target")
    async with websockets.connect(url, max_size=64 * 1024 * 1024) as ws:
        await ws.send(json.dumps({"id": 0, "method": "Page.enable", "params": {}}))
        await ws.send(json.dumps({"id": 2, "method": "Page.navigate",
                                  "params": {"url": (pack / "index.html").as_uri()}}))
        # drain until navigate ack
        seen = set()
        t0 = time.time()
        while time.time() - t0 < 20 and 2 not in seen:
            msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=20))
            seen.add(msg.get("id"))
        await asyncio.sleep(1.5)
        players = await evaluate(ws, JS_PLAYERS)
        filters = await evaluate(ws, JS_FILTERS)
    return players, filters


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pack", type=Path)
    ap.add_argument("--chrome", default=DEFAULT_CHROME)
    ap.add_argument("--port", type=int, default=9333)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    with tempfile.TemporaryDirectory(prefix="gallery-chrome-") as td:
        proc = subprocess.Popen(
            [args.chrome, "--headless=new", "--disable-gpu", "--no-sandbox",
             f"--remote-debugging-port={args.port}", f"--user-data-dir={td}",
             "--allow-file-access-from-files", "about:blank"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            players, filters = asyncio.run(main_async(args.pack.resolve(), args.port))
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
    bad = [p for p in players if not (isinstance(p.get("duration"), (int, float))
                                      and p["duration"] > 0) or p.get("error")]
    manifest = json.loads((args.pack / "manifest.json").read_text(encoding="utf-8"))
    expected = sum(1 for r in manifest["rows"]
                   for role in ("reference", "prompt", "generated")
                   if (r.get(role) or {}).get("player_included"))
    report = {"pack": str(args.pack), "players_found": len(players),
              "players_expected_from_manifest": expected,
              "bad_players": bad, "filters": filters,
              "verdict": "PASS" if not bad and len(players) == expected else "FAIL"}
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
