"""U2 prompt scrambler (CPU). For every voice prompt used by the H1KV-x 2x2 pairs (Kabyle voices and host voices), it
writes the exact conditioning window the serving model reads (first 5.0 s, resampled to 24 kHz with pocket-tts
convert_audio, as PhonemeBatchTTS.voice_latents does) in three versions:
  intact/  the window itself (for the manipulation checks only; generation of the intact cells used the original files,
           which give the same window)
  scr/     "coarse": the speech-active interior cut into segments of random length 40-80 ms, re-ordered by a seeded
           derangement, each segment with a 2 ms raised-cosine fade in/out, butt-joined (length preserved), RMS of the
           interior matched to the original interior. Leading / trailing silence (frames below -35 dB re the loudest
           10 ms frame) stays in place, so the prompt still ends the way the original ends.
  fine/    the same with 15-25 ms segments and 1 ms fades.
What it destroys / keeps (stated, then measured by u2_manip.py): it destroys the phone sequence, words, coarticulation
and transitions longer than the segment; it keeps the long-term spectrum (timbre proxy), F0 range and voice quality,
and — at 40-80 ms — much of each phone's local spectrum (segmental accent cues). The fine level also destroys most
segment-internal cues (bursts, formant transitions) while keeping the long-term spectrum.
Seed per file: sha256(level + path). Writes regression/reuse_u2/prompts/{intact,scr,fine}/*.wav + map.json; refuses to
overwrite. usage: u2_scramble.py ITEMS_X.json OUT_DIR"""
import hashlib, json, random, sys
from pathlib import Path
import numpy as np, soundfile as sf, torch
E = Path.home() / "upb-remote-evacuation-20261129"
sys.path[:0] = [str(E / "upb-pocket-tts")]
from pocket_tts.data.audio_utils import convert_audio

SR, VOICE_SEC = 24000, 5.0
LEVELS = {"scr": (0.040, 0.080, 0.002), "fine": (0.015, 0.025, 0.001)}


def window(path):
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    w = torch.from_numpy(x.T.copy()).mean(0, keepdim=True)
    return convert_audio(w, sr, SR, 1)[..., : int(VOICE_SEC * SR)].reshape(-1).numpy().astype("float32")


def active_bounds(x):
    hop = int(0.010 * SR)
    n = len(x) // hop
    if n < 3:
        return 0, len(x)
    rms = np.sqrt(np.mean(x[: n * hop].reshape(n, hop) ** 2, 1) + 1e-12)
    on = np.where(20 * np.log10(rms / rms.max()) > -35)[0]
    return int(on[0] * hop), int(min(len(x), (on[-1] + 1) * hop))


def scramble(x, lo, hi, fade, seed):
    rng = random.Random(seed)
    a, b = active_bounds(x)
    mid = x[a:b]
    cuts, t = [0], 0
    while t < len(mid):
        t = min(len(mid), t + int(rng.uniform(lo, hi) * SR))
        cuts.append(t)
    segs = [mid[cuts[i]:cuts[i + 1]].copy() for i in range(len(cuts) - 1)]
    order = list(range(len(segs)))
    for _ in range(1000):
        rng.shuffle(order)
        if len(segs) < 2 or all(i != j for i, j in enumerate(order)):
            break
    nf = max(1, int(fade * SR))
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, nf, dtype="float32"))
    out = []
    for i in order:
        s = segs[i]
        if len(s) > 2 * nf:
            s[:nf] *= ramp
            s[-nf:] *= ramp[::-1]
        out.append(s)
    m2 = np.concatenate(out) if out else mid
    r0, r1 = np.sqrt(np.mean(mid ** 2) + 1e-12), np.sqrt(np.mean(m2 ** 2) + 1e-12)
    m2 = m2 * (r0 / r1)
    y = np.concatenate([x[:a], m2, x[b:]]).astype("float32")
    assert len(y) == len(x)
    return np.clip(y, -1, 1), {"active": [a, b], "n_segments": len(segs), "fixed_points": sum(i == j for i, j in enumerate(order))}


def main():
    items, out = Path(sys.argv[1]), Path(sys.argv[2])
    if out.exists():
        sys.exit(f"{out} exists: refusing to overwrite")
    it = json.loads(items.read_text(encoding="utf-8"))
    texts = {t["text_id"]: t for t in it["texts"]}
    kab, host = set(), set()
    for p in it["pairs"]:
        if p.get("sub2x2"):
            kab.add(p["kab_voice"])
            for k in (p["edited"], p["control"]):
                host.add(texts[k]["prompt_audio"])
    for lv in ("intact", *LEVELS):
        (out / lv).mkdir(parents=True)
    mp = {"intact": {}, "scr": {}, "fine": {}, "group": {}, "info": {}}
    for path in sorted(kab) + sorted(host - kab):
        x = window(path)
        stem = hashlib.sha256(path.encode()).hexdigest()[:12] + "_" + Path(path).stem
        f = out / "intact" / f"{stem}.wav"
        sf.write(f, x, SR, subtype="PCM_16")
        mp["intact"][path] = str(f)
        mp["group"][path] = "kab" if path in kab else "host"
        for lv, (lo, hi, fd) in LEVELS.items():
            seed = int(hashlib.sha256(f"{lv}|{path}".encode()).hexdigest()[:8], 16)
            y, info = scramble(x, lo, hi, fd, seed)
            g = out / lv / f"{stem}.wav"
            sf.write(g, y, SR, subtype="PCM_16")
            mp[lv][path] = str(g)
            mp["info"][f"{lv}|{path}"] = info
    json.dump(mp, open(out / "map.json", "w"), ensure_ascii=False, indent=1)
    print("prompts kab", len(kab), "host", len(host - kab), "files", 3 * len(mp["intact"]))
    print("U2_SCRAMBLE_DONE")


if __name__ == "__main__":
    main()
