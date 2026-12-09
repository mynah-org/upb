"""VI listening pack (CPU, copies existing wavs, no generation): H1KV-x host-voice vs Kabyle-voice pairs for the
candidate (kab+realign) and the floor (base+upb), edited texts only (the text that should carry q / zˤ).
Selection, fixed before looking at any audio or score: usable sub2x2 pairs complete in the 4 cells, split by contrast,
3 per contrast (q|k, zˤ|z) drawn with random.Random(20261204) -> 6 texts x 2 systems x 2 voices = 24 clips.
The scorer's judgement at the marked phone is shown per clip (probe > 0 = judged marked) so the ear can check it.
usage: vi_listen.py OUT_DIR"""
import html, json, random, shutil, sys
from pathlib import Path

S = Path.home() / "fable-upb-staging"; N = S / "regression/night"
OUT = Path(sys.argv[1])
if OUT.exists() and any(OUT.iterdir()):
    sys.exit(f"{OUT} not empty: refusing to overwrite")
(OUT / "wav").mkdir(parents=True, exist_ok=True)
it = json.load(open(S / "regression/reuse_h1kv/items_x.json", encoding="utf-8"))
texts = {t["text_id"]: t for t in it["texts"]}
rc = json.load(open(S / "regression/reuse_h1/realcal.json"))["cells"]
R = {}
for f in ("H1_scores", "H1KV_scores", "H1KVX_scores"):
    d = json.load(open(N / f"{f}.json", encoding="utf-8"))
    gdir = Path(d["gen"]).parent
    for r in d["records"]:
        R[(r["system"], r["condition"], r["text_id"])] = (r, gdir)
CELLS = [("kab+realign", "host", "candidate, host voice"), ("kab+realign", "hosttag_kabvoice", "candidate, Kabyle voice"),
         ("base+upb", "host", "floor, host voice"), ("base+upb", "hosttag_kabvoice", "floor, Kabyle voice")]


def usable(p):
    c = rc.get(f"{p['language']}|{p['contrast']}|medial")
    return p["contrast"] != "ħ|h" and bool(c and c.get("usable"))


cand = {}
for p in it["pairs"]:
    if p.get("sub2x2") and usable(p) and all((s, c, p["edited"]) in R for s, c, _ in CELLS):
        cand.setdefault(p["contrast"], []).append(p)
rng = random.Random(20261204)
pick = []
for k in ("q|k", "zˤ|z"):
    ps = sorted(cand.get(k, []), key=lambda p: p["pair_id"])
    pick += rng.sample(ps, min(3, len(ps)))
rows, n = [], 0
for i, p in enumerate(pick):
    t = texts[p["edited"]]
    for s, c, lab in CELLS:
        r, gdir = R[(s, c, p["edited"])]
        n += 1
        name = f"{i + 1:02d}_{p['contrast'].replace('|', '-')}_{'cand' if s.startswith('kab') else 'floor'}_{'kabvoice' if 'kab' in c else 'hostvoice'}.wav"
        shutil.copyfile(gdir / r["file"], OUT / "wav" / name)
        tg = r["targets"].get(str(p["phone_index"]), {})
        judged = None if tg.get("status") != "ok" else tg["scores"][p["contrast"]] > 0
        rows.append({"n": i + 1, "contrast": p["contrast"], "language": p["language"], "word": p["edited_word"], "ipa": t["ipa"], "cell": lab,
                     "file": f"wav/{name}", "probe_judged_marked": judged, "voice_cos": r.get("voice_cos")})
json.dump({"schema": "vi-listen/1", "selection": "seeded random 20261204, 3 per contrast, fixed before listening", "clips": rows},
          open(OUT / "index.json", "w"), ensure_ascii=False, indent=1)
H = ["<!doctype html><meta charset='utf-8'><title>Voice gate listening pack</title>",
     "<style>body{font-family:system-ui,sans-serif;margin:16px;max-width:1100px}td,th{border-bottom:1px solid #ccc;padding:4px 8px;text-align:left}"
     "audio{height:28px}</style>",
     "<h1>Voice gate listening pack (H1KV-x)</h1>",
     "<p>Host-language sentences in which one plain consonant was replaced by a Kabyle-acquired one (q for k, zˤ for z). "
     "Same text, same seed; only the voice prompt differs (host speaker vs a Kabyle speaker). Candidate = Kabyle-adapted "
     "backbone + realigned encoder; floor = original backbone + released encoder. Question for the ear: is the marked "
     "consonant audibly q / zˤ, and does that change with the voice? 'probe' = the automatic judgement at that consonant "
     "(validated on Kabyle speech only). Selection is random, not chosen by result.</p>",
     "<table><tr><th>#</th><th>contrast</th><th>lang</th><th>marked word</th><th>system / voice</th><th>audio</th><th>probe</th></tr>"]
for r in rows:
    H.append(f"<tr><td>{r['n']}</td><td>{html.escape(r['contrast'])}</td><td>{r['language']}</td><td>{html.escape(r['word'])}</td>"
             f"<td>{html.escape(r['cell'])}</td><td><audio controls preload='none' src='{r['file']}'></audio></td>"
             f"<td>{'-' if r['probe_judged_marked'] is None else ('marked' if r['probe_judged_marked'] else 'plain')}</td></tr>")
H.append("</table><h2>Texts (IPA)</h2><ol>" + "".join(f"<li>{html.escape(texts[p['edited']]['ipa'])}</li>" for p in pick) + "</ol>")
(OUT / "index.html").write_text("\n".join(H), encoding="utf-8")
print("LISTEN_DONE", n, "clips")
