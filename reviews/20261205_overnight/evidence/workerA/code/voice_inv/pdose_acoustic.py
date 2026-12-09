"""P-DOSE acoustic readout (CPU, numpy + STIT DSP extractors). Pre-registered: regression/voice_inv/PREREG_PDOSE.md (A1).

For every generated output and its same-seed no-edit twin (d0.00 of the same seed), on the label-independent spans of
kab_probe_score.py --tokens-out ("spans" lines), per phone span:
  centroid_hz = mean spectral centroid above 1 kHz (stit.dsp_features.balance_tracks, the recipe of the validated
                label-free ř cue), F2_hz = median LPC F2 over reliable frames (stit.dsp_features.formant_tracks).
Spans: target ð, the adjacent vowel (next phone if a vowel, else previous), the phone before and after the target,
the untreated neighbour ð, and the vowel adjacent to the neighbour. Paired change (condition - twin) per item, two-stage
cluster bootstrap (speakers, items), 2000 resamples, seed 0. Emphasis predicts a LOWER F2 / centroid at the target and
its vowel. All values are ESTIMATES (LPC and centroid are not calibrated for generated Kabyle speech): descriptive,
never a phonetic verdict on their own.
usage: pdose_acoustic.py GEN_RESULTS.json TOKENS.jsonl OUT_PREFIX"""
import collections
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path.home() / "stit-integration/src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stit.dsp_features import BALANCE_CFG, FORMANT_CFG, balance_tracks, formant_tracks  # noqa: E402
from pdose_an import FAM, stat  # noqa: E402  (FAM follows env PDOSE_BASE, default ð)

VOW = set("aeiouəɛɔɪʊɐɑæøyɨʉɯœ")


def is_vowel(p):
    return any(c in VOW for c in p)


def measures(path):
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(1).astype(np.float64)
    b = balance_tracks(x, sr, BALANCE_CFG)["centroid_hz"]
    f = formant_tracks(x, sr, FORMANT_CFG)
    return {"cen": (b[0], b[1]["hop_s"], b[1]["offset_s"]),
            "F": (f["formant_hz"][0], f["formant_hz"][1]["hop_s"], f["formant_hz"][1]["offset_s"]), "rel": f["reliable"][0]}


def span_vals(m, span, fs=0.02):
    if span is None:
        return None, None
    t0, t1 = span[0] * fs, (span[1] + 1) * fs
    c, hop, off = m["cen"]
    i = [k for k in range(len(c)) if t0 <= k * hop + off < t1 and np.isfinite(c[k])]
    cen = float(np.mean([c[k] for k in i])) if i else None
    F, hop, off = m["F"]
    j = [k for k in range(len(F)) if t0 <= k * hop + off < t1 and m["rel"][k] and np.isfinite(F[k, 1])]
    f2 = float(np.median([F[k, 1] for k in j])) if j else None
    return cen, f2


def main():
    gen_p, tok_p, pre = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    for ext in (".txt", ".json"):
        if Path(pre + ext).exists():
            sys.exit(f"{pre}{ext} exists: refusing to overwrite")
    g = json.load(open(gen_p, encoding="utf-8"))
    items = {i["filename"]: i for i in g["items"]}
    spk_of = {f: i["speaker"] for f, i in items.items()}
    files, spans = {}, {}
    for line in open(tok_p, encoding="utf-8"):
        r = json.loads(line)
        if r["rec"] == "file":
            files[(r["model"], r["filename"])] = r
        elif r["rec"] == "spans":
            spans[(r["model"], r["filename"])] = {int(k): v for k, v in r["spans"].items()}
    rec = {(r["model"], r["filename"]): r for r in g["records"]}
    vals = {}
    for (m, f), r in rec.items():
        fr, sp = files.get((m, f)), spans.get((m, f))
        if fr is None or sp is None or f not in items:
            continue
        ph = fr["phones"]
        fam = [j for j, p in enumerate(ph) if p.replace("ː", "") in FAM]
        it = items[f]
        if len(fam) != it["n_fam"]:
            continue
        jt, jn = fam[it["target_ord"]], fam[it["neighbour_ord"]]
        adj = lambda j: next((k for k in (j + 1, j - 1) if 0 <= k < len(ph) and is_vowel(ph[k])), None)
        sites = {"target": jt, "target_vowel": adj(jt), "before": jt - 1 if jt > 0 else None,
                 "after": jt + 1 if jt + 1 < len(ph) else None, "neighbour": jn, "neighbour_vowel": adj(jn)}
        mm = measures(gen_p.parent / r["file"])
        vals[(m, f)] = {k: span_vals(mm, sp.get(j)) if j is not None else (None, None) for k, j in sites.items()}
    out = {"schema": "pdose-acoustic/1", "estimates": "LPC F2 / centroid: uncalibrated ESTIMATES", "n_measured": len(vals), "conditions": {}}
    L = ["# P-DOSE acoustic estimates: paired change vs the same-seed no-edit twin (Hz); emphasis predicts lowering"]
    models = sorted({m for m, _ in rec})
    for m in models:
        if m.startswith("pd:d0.00"):
            continue
        base = "pd:d0.00:s12" if m.endswith(":s12") else "pd:d0.00:s11"
        row = {}
        for site in ("target", "target_vowel", "before", "after", "neighbour", "neighbour_vowel"):
            for qi, q in enumerate(("centroid", "F2")):
                per = {}
                for f in items:
                    a, b = vals.get((m, f)), vals.get((base, f))
                    if a and b and a[site][qi] is not None and b[site][qi] is not None:
                        per[f] = a[site][qi] - b[site][qi]
                row[f"{site}|{q}"] = stat(per, spk_of)
        out["conditions"][m] = row
        L.append(f"{m:<16} " + "  ".join(f"{k}={v['value']}{v['ci95']}" for k, v in row.items() if k.split("|")[0] in ("target", "target_vowel", "neighbour")))
    json.dump(out, open(pre + ".json", "w"), indent=1, ensure_ascii=False)
    open(pre + ".txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print("PDOSE_ACOUSTIC_DONE")


if __name__ == "__main__":
    main()
