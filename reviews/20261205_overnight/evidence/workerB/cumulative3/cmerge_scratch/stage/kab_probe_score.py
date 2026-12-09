#!/usr/bin/env python3
"""Score generated (and real reference) audio with the saved, calibrated Kabyle hidden-state probes. CPU.

Input: a results.json of p4_acquisition/generate_acquisition.py ("records": model, role, filename, language, ipa,
file relative to the results directory; "references": filename, language, ipa, audio). Every occurrence of every
probed phone (targets and twins of the calibrated pairs) is located with the LABEL-INDEPENDENT timing of
kab_probe.py --neutral-align (pair members share one recogniser token; emphatics aligned as their plain consonant),
the layer-12 centre +-1 frame state is projected on each probe the phone belongs to, and "judged marked" = probe score
> 0 (the LDA midpoint).

Phones come from stit.ctc_tail.expected_phones per IPA word (keeps ˤ; upb_iface phone_string would drop it). When
the row is a Kabyle manifest row with the same words, its kab_g2p flags are applied (flagged tokens are not scored,
as in calibration); otherwise every token is scored and the cell says flags="absent".

Cells: model x pair x phone x word position x novelty (novel = the IPA word carrying the token never occurs in the
Kabyle rows fed to the trainer, i.e. plan roles train_target + train_twin). Each cell: n tokens, n items, the rate
judged marked with an item-bootstrap 95 % interval, and the calibration status of (pair, position) and of the pooled
pair from kab_calibration_summary.json. Only a VALIDATED (pair, position) cell is printed with its rate; rejected or
untested cells are printed INCONCLUSIVE (their rate is kept in the JSON as "rate_not_for_conclusions").

usage: kab_probe_score.py RESULTS.json OUT.json [--filter FILE] [--probe-dir DIR] [--summary JSON] [--plan PLAN]
       [--manifest kab_train.jsonl --manifest kab_eval.jsonl] [--max-items N] [--tokens-out TOKENS.jsonl]
--tokens-out (added for C-MERGE 2026-12-04; default outputs unchanged): one line per scored token of every generated
record (model, role, filename, seed, tok = flat phone index, pair, phone, member, position, novelty, score, judged_marked)
for paired token-level readouts.
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np

HOME = Path.home()
K = HOME / "fable-upb-staging/regression/kab_acq"
sys.path.insert(0, str(HOME / "stit-integration/src"))
sys.path.insert(0, str(K))
from stit.ctc_tail import expected_phones, viterbi_states  # noqa: E402
from kab_probe import LAYER, NEUTRAL, OK_FLAGS, RULE_TWINS, position, to_ids  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--filter", type=Path, help="filenames to keep (JSON list or one per line)")
    ap.add_argument("--probe-dir", type=Path, default=K / "probe_L12_neutral")
    ap.add_argument("--summary", type=Path, default=K / "kab_calibration_summary.json")
    ap.add_argument("--plan", type=Path, default=HOME / "fable-upb-staging/run/kab1b/plan.json")
    ap.add_argument("--manifest", type=Path, action="append",
                    default=[HOME / "fable-upb-staging/run/kab1/kab_train.jsonl", HOME / "fable-upb-staging/run/kab1/kab_eval.jsonl"])
    ap.add_argument("--language", default="kab")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--max-items", type=int)
    ap.add_argument("--tokens-out", type=Path)
    a = ap.parse_args()
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
    torch.set_grad_enabled(False)
    torch.set_num_threads(a.threads)

    summ = json.loads(a.summary.read_text(encoding="utf-8"))
    if "neutral" not in summ.get("alignment", ""):
        raise SystemExit("calibration summary is not the label-independent (neutral) configuration")
    probes = {}
    for key, cell in summ["pairs"].items():
        want, avoid = key.split("|")
        f = a.probe_dir / f"probe_{want}_{avoid}_L{LAYER}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        probes[key] = {"want": want, "avoid": avoid, "mu": z["mu"], "sd": z["sd"], "w": z["w"], "b": float(z["b"]),
                       "sha256": hashlib.sha256(f.read_bytes()).hexdigest(), "cells": cell["cells"]}
    of_sym = collections.defaultdict(list)
    for k, p in probes.items():
        of_sym[p["want"]].append(k)
        of_sym[p["avoid"]].append(k)

    plan = json.loads(a.plan.read_text(encoding="utf-8"))
    fed = {it["filename"] for k in ("train_target", "train_twin") for it in plan["roles"][k]}
    man = {}
    for m in a.manifest:
        for line in open(m, encoding="utf-8"):
            r = json.loads(line)
            man[r["filename"]] = r
    train_words = {w for f in fed for w in man[f]["ipa"].split()}

    res = json.loads(a.results.read_text(encoding="utf-8"))
    keep = None
    if a.filter:
        t = a.filter.read_text(encoding="utf-8").strip()
        keep = set(json.loads(t)) if t.startswith("[") else set(t.split())
    jobs, seed_of = [], {}
    tokf = open(a.tokens_out, "w", encoding="utf-8") if a.tokens_out else None
    for r in res.get("references", []):
        if r.get("language", a.language) == a.language and (keep is None or r["filename"] in keep):
            jobs.append(("real_reference", "reference", r["filename"], r["ipa"], Path(r["audio"])))
    for r in res.get("records", []):
        if r.get("language", a.language) == a.language and (keep is None or r["filename"] in keep):
            jobs.append((r["model"], r["role"], r["filename"], r["ipa"], a.results.parent / r["file"]))
            seed_of[str(a.results.parent / r["file"])] = r.get("seed")
    if a.max_items:
        jobs = jobs[: a.max_items]

    ctc = next(Path(d) for d in sorted(glob.glob(str(HOME / "upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*"))) if (Path(d) / "vocab.json").exists())
    vocab = json.loads((ctc / "vocab.json").read_text(encoding="utf-8"))
    blank = int(vocab.get("<pad>", 0))
    voc = {k: int(v) for k, v in vocab.items() if not k.startswith("<") and k != "|"}
    fx = Wav2Vec2FeatureExtractor.from_pretrained(ctc)
    model = Wav2Vec2ForCTC.from_pretrained(ctc).eval()

    stats = collections.Counter()
    toks = []  # (model, pair, symbol, cls, position, novelty, item_key, judged_marked, score)
    for n, (mname, role, fname, ipa, path) in enumerate(jobs):
        words = ipa.split()
        row = man.get(fname)
        flags = row["ipa_flags"] if row is not None and row["ipa"].split() == words else None
        phones, meta = [], []
        for wi, w in enumerate(words):
            ph = expected_phones(w)
            fl = flags[wi] if flags is not None and len(flags[wi]) == len(ph) else None
            for j, p in enumerate(ph):
                phones.append(p)
                meta.append((w, position(j, len(ph)), None if fl is None else fl[j]))
        want = [j for j, p in enumerate(phones) if p.replace("ː", "") in of_sym]
        if not want:
            continue
        stats["items"] += 1
        if not path.exists():
            stats["audio_missing"] += 1
            continue
        ids, owner, _ = to_ids(phones, voc, neutral=True)
        if ids is None:
            stats["abstained_unmapped"] += 1
            continue
        x, sr = sf.read(str(path), dtype="float32", always_2d=True)
        x = x.mean(1)
        if len(x) < 0.2 * sr:
            stats["too_short"] += 1
            continue
        if sr != 16000:
            x = resample_poly(x, 16000, sr).astype("float32")
        o = model(fx(x, sampling_rate=16000, return_tensors="pt").input_values, output_hidden_states=True)
        lp = torch.log_softmax(o.logits[0].float(), -1).numpy()
        vpath = viterbi_states(lp, ids, blank)
        if vpath is None:
            stats["abstained_alignment"] += 1
            continue
        frames = {}
        for t, s in enumerate(vpath):
            if s >= 0:
                frames.setdefault(owner[s], []).append(t)
        H = o.hidden_states[LAYER][0].numpy()
        T = H.shape[0]
        for j in want:
            sym = phones[j].replace("ː", "")
            w, pos, fl = meta[j]
            if fl is not None and not (fl in OK_FLAGS or (fl == "spirant_rule" and sym in RULE_TWINS)):
                stats["flagged_not_scored"] += 1
                continue
            fr = frames.get(j)
            if not fr or not 1 <= fr[len(fr) // 2] < T - 1:
                stats["unlocated"] += 1
                continue
            c = fr[len(fr) // 2]
            v = H[c - 1:c + 2].mean(0)
            for key in of_sym[sym]:
                p = probes[key]
                s = float(((v - p["mu"]) / p["sd"]) @ p["w"] + p["b"])
                toks.append((mname, key, sym, "marked" if sym == p["want"] else "plain", pos,
                             "novel_word" if w not in train_words else "seen_word", f"{mname}|{role}|{fname}|{path.name}",
                             s > 0, s, "present" if fl is not None else "absent"))
                if tokf is not None and mname != "real_reference":
                    tokf.write(json.dumps({"model": mname, "role": role, "filename": fname, "seed": seed_of.get(str(path)), "tok": int(j),
                                           "pair": key, "phone": sym, "member": "marked" if sym == p["want"] else "plain", "position": pos,
                                           "novelty": "novel_word" if w not in train_words else "seen_word", "score": round(s, 4),
                                           "judged_marked": s > 0, "flags": "present" if fl is not None else "absent"}, ensure_ascii=False) + "\n")
            stats["tokens"] += 1
        if n % 50 == 0:
            print(n, len(jobs), dict(stats), flush=True)

    if tokf is not None:
        tokf.close()
    rng = random.Random(0)

    def boot(rows):
        by = collections.defaultdict(list)
        for t in rows:
            by[t[6]].append(t[7])
        keys = list(by)
        vals = []
        for _ in range(1000):
            s = [rng.choice(keys) for _ in keys]
            num = sum(sum(by[k]) for k in s)
            den = sum(len(by[k]) for k in s)
            vals.append(num / den)
        vals.sort()
        return [round(vals[25], 3), round(vals[974], 3)]

    cells = collections.defaultdict(list)
    for t in toks:
        for posk in (t[4], "*"):
            for nov in (t[5], "all"):
                cells[(t[0], t[1], t[2], posk, nov)].append(t)
    out_cells = {}
    for (m, key, sym, posk, nov), rows in sorted(cells.items()):
        cal = probes[key]["cells"].get(posk, {"status": "not_tested"})
        rate = round(float(np.mean([r[7] for r in rows])), 3)
        d = {"model": m, "pair": key, "phone": sym, "member": rows[0][3], "position": posk, "novelty": nov,
             "n_tokens": len(rows), "n_items": len({r[6] for r in rows}), "calibration": cal["status"],
             "calibration_auc": cal.get("auc"), "flags": sorted({r[9] for r in rows})}
        if cal["status"] == "validated":
            d.update(rate_judged_marked=rate, ci95=boot(rows))
        else:
            d.update(verdict="INCONCLUSIVE", rate_not_for_conclusions=rate)
        out_cells["|".join((m, key, sym, posk, nov))] = d
    rep = {"schema": "kab-probe-score/1", "results": str(a.results), "probe_dir": str(a.probe_dir),
           "alignment": summ["alignment"], "layer": LAYER, "novel_definition": "IPA word absent from kab1b fed rows",
           "stats": dict(stats), "probes": {k: {"sha256": p["sha256"]} for k, p in probes.items()}, "cells": out_cells}
    a.out.write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(dict(stats)))
    print(f"{'model':<18}{'pair':<7}{'phone':<6}{'pos':<8}{'novelty':<11}{'n':>5}  {'calib':<11}rate judged marked [95% CI]")
    for d in out_cells.values():
        if d["novelty"] != "all":
            continue
        val = f"{d['rate_judged_marked']:.3f} {d['ci95']}" if "rate_judged_marked" in d else "INCONCLUSIVE"
        print(f"{d['model']:<18}{d['pair']:<7}{d['phone']:<6}{d['position']:<8}{d['novelty']:<11}{d['n_tokens']:>5}  "
              f"{d['calibration']:<11}{val}")
    print("KAB_PROBE_SCORE_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
