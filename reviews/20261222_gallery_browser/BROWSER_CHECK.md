# UPB Listening Gallery v3 — real-browser verification (2026-12-22)

Target: `~/Downloads/UPB_listening_gallery_v3/index.html`
(`file:///Users/gabrielemastrapasqua/Downloads/UPB_listening_gallery_v3/index.html`).
Repo copy `reviews/20261221_gallery_v3/build/UPB_listening_gallery_v3/index.html`
is byte-identical: SHA-256 `bfc208f32481d63f1812bf6edf6108f9be538aa3b145c9dc30875990ba11ad2c`
for both (`cmp` clean). The gallery was not modified; all writes are in this
directory plus throwaway Chrome profiles under `/tmp`. No network, sudo, or
installs were used; the page was loaded only over `file://`.

## Verdict

A real Chromium engine **did** run and every requested check passed —
but only **outside the Muse shell sandbox**. Inside the sandbox every
GUI/browser engine crashes before first paint (details below), which
reproduces the earlier failed attempt. The successful method was the
Puppeteer-downloaded `chrome-headless-shell` (Chrome for Testing
131.0.6778.204) executed unsandboxed (`sandbox_permissions=require_escalated`,
human-approved), driven by Pyppeteer 2.0.0. Scripts:
`run_browser_check.py`, `run_filter_probe.py`; raw results:
`cdp_results.json`, `filter_probe.json`.

## Engine inventory (this machine)

| Candidate | Present? | Version / note |
|---|---|---|
| `/opt/homebrew/bin/chromium` | broken wrapper | points to missing `/Applications/Chromium.app` |
| Google Chrome (`/Applications`) | yes | 159.0.8154.113 |
| Chrome for Testing (Puppeteer cache) | yes | 131.0.6778.204 |
| `chrome-headless-shell` (Puppeteer cache) | yes | 131.0.6778.204 — **used** |
| Firefox (`/Applications`) | yes | headless tried |
| Safari | yes (app only) | no headless CLI; not driven |
| `wkhtmltoimage` | yes | 0.12.6 (patched qt) |
| Python `playwright` / `selenium` | no | `ModuleNotFoundError` |
| Python `pyppeteer` | yes | 2.0.0 (no own browser download; used `executablePath`) |
| Node | yes | v23.11.1; no puppeteer/playwright module installed |

## What failed inside the sandbox (exact errors)

All with `--user-data-dir` under `/tmp`, `--no-sandbox --disable-gpu`:

- `chrome-headless-shell --screenshot`: `Segmentation fault: 11`, exit 139
  (`--version` alone works). No PNG written.
- Chrome for Testing 131 `--headless=new --screenshot`:
  `bootstrap_check_in org.chromium.crashpad.child_port_handshake... Permission denied (1100)`,
  `open ~/Library/Application Support/Google/Chrome for Testing/Crashpad/settings.dat: Operation not permitted (1)`,
  then `Abort trap: 6`, exit 134. No PNG.
- Google Chrome 159 `--headless=new --screenshot`: `Abort trap: 6`, exit 134. No PNG.
- Firefox `--headless --screenshot`: prints `*** You are running in headless mode.`
  then `Abort trap: 6`, exit 134. No PNG.
- `wkhtmltoimage --enable-local-file-access`: `QPainter::begin: Paint device returned engine == 0`
  cascade; produced a 0-byte PNG (deleted).

Cause: the macOS Seatbelt sandbox denies the Mach bootstrap check-in and
`~/Library` writes Chromium/Firefox need even with `--no-sandbox` (that flag
only disables the browser's own sandbox, not the outer Seatbelt). `--version`
survives because it never initialises the browser process machinery.

## What worked (outside the sandbox)

1. CLI screenshot:
   `chrome-headless-shell --no-sandbox --disable-gpu --window-size=1400,900 --virtual-time-budget=8000 --screenshot=01_first_viewport.png file://.../index.html`
   → `218662 bytes written`, exit 0 (only harmless `CVDisplayLinkCreateWithCGDisplay failed -6670` warnings).
2. Pyppeteer drive (`run_browser_check.py`): `launch(executablePath=chrome-headless-shell,
   args=[--no-sandbox, --disable-gpu, --autoplay-policy=no-user-gesture-required, --user-data-dir=/tmp/...])`,
   viewport 1400x900, `page.goto(file://...)` reached `networkidle0` in 1030 ms.

## Per-check outcomes (Chromium 131 headless-shell, file:// Downloads copy)

- **Render — PASS.** Title `UPB Listening Gallery v3`; 100 `.card` elements,
  323 `<audio>` elements, `#count` = `100 shown` on load. First viewport
  screenshot inspected visually: header, section nav, all filters + Blind
  button, first card with badges/IPA/players/metrics all render; players show
  `0:00 / 0:00` before load, as expected for `preload="none"`.
  Screenshots: `01_first_viewport.png`, `02_filtered_it.png`, `03_blind.png`
  (all opened and inspected).
- **JS errors — PASS (none).** `pageerror` and `console` listeners collected
  zero errors and zero console messages across load, audio probes, filter and
  blind interactions (`js_errors: []`, `console: []`).
- **Audio metadata — PASS, all files.** Every one of the 323 `<audio>`
  elements was force-loaded (`preload='auto'; load()`) in-page; all 323 fired
  `loadedmetadata` with finite `duration > 0` and `error = null`
  (0 failures). Durations match the printed metrics (e.g. first reference
  6.66 s, B3b variant 5.04 s).
- **Audio playback — PASS (bounded probe).** First 5 players were actually
  played muted (`--autoplay-policy=no-user-gesture-required`): all reported
  `playing=true` with `currentTime ≈ 0.35 s` after 400 ms and correct
  durations, then paused/rewound. Not a full listen-through of all 323 files
  (see residual risk).
- **Filters — PASS, each from a clean page load** (`filter_probe.json`):
  Lang `ar` → 12 shown, `it` → 9 shown (visible cards all in the chosen
  language); Quality `PASS` → 96, `FAIL` → 13 (cards carry multiple badges,
  so PASS+FAIL legitimately exceeds 100); Search `common_voice` → 24,
  `faka` → 2; Checkpoint `a0 ema` → 19. `#count` text matched the visible-card
  count in every case; reset returned to `100 shown`. The filtered-IT
  screenshot shows only the Italian card in the viewport with `9 shown`
  (section headings remain — only cards are filtered, by design).
- **Blind toggle — PASS.** Clicking `#f_blind`: `body.blind` on,
  `[data-metrics]` and `.badge` computed `display:none`, `.hidden-note`
  `display:block` ("Blind mode on: checkpoint/variant labels and metrics
  hidden."), labels swapped to `Reference` / `Variant 1` / `Variant 2` …
  Second click restored metrics (`display:block`) and original labels
  (`Human reference`, `B3b S23 @2000`, …). Before/after screenshot:
  `03_blind.png`.

## Residual risk / NOT verified

- **Other browsers NOT verified.** Google Chrome 159, Firefox, and Safari
  were only run inside the sandbox (crash, above). The pass above is
  Chromium-131-headless-shell evidence only. A Chrome/Firefox/Safari
  divergence (e.g. codec or layout) remains possible, though the page is
  plain HTML/CSS/JS with WAV files and no exotic APIs.
- **Playback was probed, not heard.** All 323 files proved metadata-loadable;
  only 5 were play-probed (muted, 400 ms, autoplay policy relaxed for the
  test). Unmuted user-gesture playback, full decode to end-of-file for all
  323, and audible quality were not exercised headlessly.
- **`canplaythrough` not waited on individually.** Each probe resolved on the
  first of `loadedmetadata`/`canplaythrough`/`error` (6 s cap); all resolved
  as `loadedmetadata`. Given local `file://` WAVs and the successful play
  probe, this is strong but not identical to a canplaythrough-per-file claim.
- **Layout coverage is desktop-only** (1400x900). Mobile/narrow viewport,
  printing, keyboard-only operation, and screen-reader behaviour not checked.
- **Sandboxed execution remains impossible** for these engines on this setup;
  re-running this check requires the same unsandboxed invocation (or running
  outside Muse's sandbox). The exact reproduction commands and errors are
  recorded above.

## Artifacts

- `01_first_viewport.png` — first viewport, unfiltered (CLI capture).
- `02_filtered_it.png` — Lang=`it`, `9 shown`.
- `03_blind.png` — blind mode on (metrics/badges hidden, Variant labels).
- `cdp_results.json` — full Pyppeteer check results.
- `filter_probe.json` — independent per-filter counts.
- `run_browser_check.py`, `run_filter_probe.py` — the drivers (re-runnable;
  must run unsandboxed, see above).
