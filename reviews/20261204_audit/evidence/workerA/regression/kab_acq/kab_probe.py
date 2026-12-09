#!/usr/bin/env python3
"""Hidden-state probe calibration for the Kabyle targets on REAL speech, before any model is involved. CPU.

Why not ssl_probe_calib.py / hidden_state_probe_runner.py unchanged (deviation, recorded in the report):
  * ssl_probe_calib.py hard-codes the Tamil pairs and segments with upb_iface.ipa.phone_string, which DROPS the
    pharyngealisation mark (phone_string("tˤ") == ["t"]): every emphatic would be scored as its plain twin;
  * the STIT runner maps phones to the recogniser vocabulary with fixed rules; the recogniser has no tˤ sˤ zˤ ðˤ
    token, so every utterance with an emphatic would ABSTAIN.
This script keeps their method and parameters: wav2vec2-xlsr-53-espeak-cv-ft hidden states, layer 12 FIXED IN
ADVANCE, centre frame +-1 (60 ms) of the recogniser-timed position, linear discriminant (same lda(), lam 1.0) fitted
on TRAINING speakers only; held-out speakers only score. Timing comes from a CTC Viterbi alignment of the EXPECTED
phones (stit.ctc_tail.viterbi_states, as the runner); emphatics are aligned as their plain counterpart (an explicit,
recorded equivalence: the recogniser decides only WHERE, never the class).

Token eligibility (kab_g2p flags): marked and plain members must be unflagged, except the rule-derived twins
t (stop: after n/l), k (stop contexts), ð (spirant d), which carry flag spirant_rule and are marked
"twin_rule_derived" in the output.

Windows:  W0 = centre +-1 frame of the consonant (PRESPECIFIED, the only one validated on held-out speakers)
          W1 = W0 concatenated with the mean of the centre +-1 frames of the preceding and following phones
               (pharyngealisation colours the neighbouring vowels). W1 is compared with W0 ONLY by speaker-grouped
               5-fold cross-validation on the training speakers; it is never scored on held-out speakers.
Recogniser cells: for every token on held-out speech, the most probable non-blank recogniser token over its aligned
frames, and the free (greedy) emission counts of ħ ʕ q χ ʁ dˤ: descriptive, UNSUPPORTED / not_tested.

Outputs (OUT_DIR): calibration.json, probe_<m>_<p>_L12.npz, tokens_<m>_<p>.jsonl (held-out, contrast-validate
format), cv_windows.json, recogniser_cells.json, features.npz (float16, for re-analysis).
usage: kab_probe.py TRAIN.jsonl EVAL.jsonl OUT_DIR [--max-train-utts 3000] [--threads 4]
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HOME = Path.home()
sys.path.insert(0, str(HOME / "stit-integration/src"))
from stit.ctc_tail import expected_phones, viterbi_states  # noqa: E402

LAYER = 12
PAIRS = [("ħ", "h"), ("ħ", "χ"), ("ʕ", "ħ"), ("ʕ", "ʁ"), ("tˤ", "t"), ("ðˤ", "ð"), ("sˤ", "s"), ("zˤ", "z"),
         ("q", "k")]
RULE_TWINS = {"t", "k", "ð"}
OK_FLAGS = {"", "q_voicing"}
ALIGN_EQUIV = {"tˤ": "t", "sˤ": "s", "zˤ": "z", "ðˤ": "ð", "rˤ": "r", "t͡s": "ts", "t͡ʃ": "tʃ", "d͡ʒ": "dʒ",
               "d͡z": ["d", "z"]}
# label-independent timing (--neutral-align): every member of every probe pair is aligned as ONE recogniser token per
# group, so the position of a token cannot depend on which member the label says it is
NEUTRAL = {"ħ": "h", "χ": "h", "ʕ": "h", "ʁ": "h", "q": "k"}
WATCH = ["ħ", "ʕ", "q", "χ", "ʁ", "dˤ", "h", "x", "ʔ", "ɣ"]


def group(speaker: str) -> str:  # same speaker split as the STIT runner
    return "A" if int(hashlib.sha256(str(speaker).encode()).hexdigest(), 16) % 2 == 0 else "B"


def position(j: int, n: int) -> str:
    return "initial" if j == 0 else "final" if j == n - 1 else "medial"


def lda(X, y, lam):  # verbatim method of ssl_probe_calib.py
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    m1, m0 = Z[y == 1].mean(0), Z[y == 0].mean(0)
    Sw = (np.cov(Z[y == 1].T) * (y == 1).sum() + np.cov(Z[y == 0].T) * (y == 0).sum()) / len(y) + lam * np.eye(Z.shape[1])
    w = np.linalg.solve(Sw, m1 - m0)
    b = -0.5 * float(w @ (m1 + m0))
    return mu, sd, w, b


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if not len(pos) or not len(neg):
        return None
    allv = np.concatenate([pos, neg])
    r = allv.argsort().argsort().astype(float) + 1
    # ties: average ranks
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r)
    r = (sums / cnt)[inv]
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def to_ids(phones, vocab, neutral=False):
    ids, owner, rules = [], [], collections.Counter()
    for j, p in enumerate(phones):
        if neutral and p.replace("ː", "") in NEUTRAL:
            ids.append(vocab[NEUTRAL[p.replace("ː", "")]])
            owner.append(j)
            rules["neutral_group_token"] += 1
            continue
        cand = None
        for q in (p, p.replace("ː", "")):
            if q in vocab:
                cand = [vocab[q]]
                rules["exact" if q == p else "unlength"] += 1
                break
            e = ALIGN_EQUIV.get(q)
            if e is not None:
                e = [e] if isinstance(e, str) else e
                if all(x in vocab for x in e):
                    cand = [vocab[x] for x in e]
                    rules["equiv_position_only"] += 1
                    break
        if cand is None:
            return None, None, {"unmapped": p}
        ids += cand
        owner += [j] * len(cand)
    return ids, owner, rules


def row_tokens(r):
    """[(phone_index, phone, flag, word, position)] for every phone of the row, phones from expected_phones per
    word; flags from ipa_flags when the per-word phone counts agree."""
    words = r["ipa"].split()
    flags = r.get("ipa_flags")
    out, k = [], 0
    for wi, w in enumerate(words):
        ph = expected_phones(w)
        fl = flags[wi] if flags and wi < len(flags) and len(flags[wi]) == len(ph) else [None] * len(ph)
        for j, p in enumerate(ph):
            out.append((k, p, fl[j], w, position(j, len(ph))))
            k += 1
    return out


def eligible(p, flag, sym):
    base = p.replace("ː", "")
    if base not in sym:
        return None
    if flag is None:
        return "noflags"
    if flag in OK_FLAGS:
        return "ok"
    if flag == "spirant_rule" and base in RULE_TWINS:
        return "twin_rule_derived"
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("train")
    ap.add_argument("eval")
    ap.add_argument("out", type=Path)
    ap.add_argument("--max-train-utts", type=int, default=3000)
    ap.add_argument("--per-symbol-target", type=int, default=500)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--neutral-align", action="store_true", help="label-independent timing (NEUTRAL groups)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
    torch.set_grad_enabled(False)
    torch.set_num_threads(a.threads)
    ctc = next(Path(d) for d in sorted(glob.glob(str(HOME / "upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*"))) if (Path(d) / "vocab.json").exists())
    vocab = json.loads((ctc / "vocab.json").read_text(encoding="utf-8"))
    inv = {int(v): k for k, v in vocab.items()}
    blank = int(vocab.get("<pad>", 0))
    voc = {k: int(v) for k, v in vocab.items() if not k.startswith("<") and k != "|"}
    fx = Wav2Vec2FeatureExtractor.from_pretrained(ctc)
    model = Wav2Vec2ForCTC.from_pretrained(ctc).eval()
    sym = {s for p in PAIRS for s in p}

    def load_rows(path, limit):
        rows = [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]
        rows = [r for r in rows if r.get("language") == "kab"]
        rows.sort(key=lambda r: hashlib.sha256(r["filename"].encode()).hexdigest())
        if limit is None:
            return rows
        have, pick = collections.Counter(), []
        for r in rows:  # greedy: keep a row while one of its probe symbols is still below the per-symbol target
            s = {t[1].replace("ː", "") for t in row_tokens(r) if eligible(t[1], t[2], sym)}
            if any(have[x] < a.per_symbol_target for x in s):
                pick.append(r)
                have.update(s)
            if len(pick) >= limit:
                break
        return pick

    stats = collections.Counter()
    emitted, expected_n = collections.Counter(), collections.Counter()
    confusion = collections.defaultdict(collections.Counter)

    def extract(rows, part):
        toks, F0, F1 = [], [], []
        for n, r in enumerate(rows):
            tk = row_tokens(r)
            phones = [t[1] for t in tk]
            want = [t for t in tk if eligible(t[1], t[2], sym)]
            if not want:
                continue
            ids, owner, rules = to_ids(phones, voc, a.neutral_align)
            stats[part + "_utts"] += 1
            if ids is None:
                stats[part + "_abstained_unmapped"] += 1
                continue
            stats.update({f"{part}_map_{k}": v for k, v in rules.items()})
            x, sr = sf.read(r["audio"], dtype="float32", always_2d=True)
            x = x.mean(1)
            if sr != 16000:
                x = resample_poly(x, 16000, sr).astype("float32")
            o = model(fx(x, sampling_rate=16000, return_tensors="pt").input_values, output_hidden_states=True)
            lp = torch.log_softmax(o.logits[0].float(), -1).numpy()
            path = viterbi_states(lp, ids, blank)
            if path is None:
                stats[part + "_abstained_alignment"] += 1
                continue
            frames = {}
            for t, s in enumerate(path):
                if s >= 0:
                    frames.setdefault(owner[s], []).append(t)
            H = o.hidden_states[LAYER][0].numpy()
            T = H.shape[0]
            centre = {j: f[len(f) // 2] for j, f in frames.items()}
            if part == "eval":
                g = lp.argmax(-1)
                dec = [inv[i] for k2, i in enumerate(g) if i != blank and (k2 == 0 or g[k2 - 1] != i)]
                emitted.update(d for d in dec if d in WATCH)
                expected_n.update(p.replace("ː", "") for p in phones if p.replace("ː", "") in sym | {"ʁ", "χ"})
            for j, p, fl, w, pos in want:
                c = centre.get(j)
                if c is None or not 1 <= c < T - 1:
                    stats[part + "_unlocated"] += 1
                    continue
                v0 = H[c - 1:c + 2].mean(0)
                nb = [centre[k] for k in (j - 1, j + 1) if k in centre and 1 <= centre[k] < T - 1]
                vn = np.mean([H[k - 1:k + 2].mean(0) for k in nb], 0) if nb else v0
                if part == "eval":
                    fr = frames[j]
                    nbk = lp[fr][:, [i for i in range(lp.shape[1]) if i != blank]].mean(0).argmax()
                    labels = [i for i in range(lp.shape[1]) if i != blank]
                    confusion[p.replace("ː", "")][inv[labels[nbk]]] += 1
                toks.append({"symbol": p.replace("ː", ""), "speaker": r["speaker"], "item": r["filename"], "word": w,
                             "context": pos, "eligibility": eligible(p, fl, sym)})
                F0.append(v0.astype(np.float32))
                F1.append(np.concatenate([v0, vn]).astype(np.float32))
            if n % 100 == 0:
                print(part, n, len(rows), len(toks), dict(stats), flush=True)
        return toks, np.stack(F0), np.stack(F1)

    tr_rows, ev_rows = load_rows(a.train, a.max_train_utts), load_rows(a.eval, None)
    print("rows", len(tr_rows), len(ev_rows), flush=True)
    A, A0, A1 = extract(tr_rows, "train")
    B, B0, B1 = extract(ev_rows, "eval")
    np.savez_compressed(a.out / "features.npz", A0=A0.astype(np.float16), A1=A1.astype(np.float16),
                        B0=B0.astype(np.float16), B1=B1.astype(np.float16))
    (a.out / "token_meta.json").write_text(json.dumps({"train": A, "eval": B}, ensure_ascii=False))
    res = {"schema": "upb-ssl-probe-calibration/1", "recogniser": ctc.parent.parent.name, "layer": LAYER,
           "layer_selected_on": "prespecified (12, as the Tamil probes)", "window": "W0: centre +-1 frame",
           "alignment": "neutral (pair members share one token: " + json.dumps(NEUTRAL, ensure_ascii=False) + "; emphatics as plain)" if a.neutral_align else "expected labels (emphatics as plain)",
           "train_utts": len(tr_rows), "eval_utts": len(ev_rows), "stats": dict(stats), "pairs": {}}
    cv = {"note": "speaker-grouped 5-fold CV on TRAINING speakers only; W1 never scored on held-out speakers",
          "pairs": {}}
    for want, avoid in PAIRS:
        ia = [i for i, t in enumerate(A) if t["symbol"] in (want, avoid)]
        ib = [i for i, t in enumerate(B) if t["symbol"] in (want, avoid)]
        ya = np.array([A[i]["symbol"] == want for i in ia])
        yb = np.array([B[i]["symbol"] == want for i in ib])
        key = f"{want}|{avoid}"
        cell = {"n_train": [int(ya.sum()), int((~ya).sum())], "n_eval": [int(yb.sum()), int((~yb).sum())],
                "train_speakers": len({A[i]["speaker"] for i in ia}), "eval_speakers": len({B[i]["speaker"] for i in ib}),
                "plain_rule_derived": avoid in RULE_TWINS, "auc": {}}
        if min(cell["n_train"]) < 20 or min(cell["n_eval"]) < 8:
            cell["status"] = "INCONCLUSIVE: too few tokens"
            res["pairs"][key] = cell
            print(key, cell, flush=True)
            continue
        Xa, Xb = A0[ia], B0[ib]
        mu, sd, w, b = lda(Xa, ya, 1.0)
        sa, sb = ((Xa - mu) / sd) @ w + b, ((Xb - mu) / sd) @ w + b
        cell["auc"]["L12"] = {"train": round(auc(sa[ya], sa[~ya]), 3), "heldout": round(auc(sb[yb], sb[~yb]), 3)}
        np.savez(a.out / f"probe_{want}_{avoid}_L{LAYER}.npz", mu=mu, sd=sd, w=w, b=b)
        sha = hashlib.sha256((a.out / f"probe_{want}_{avoid}_L{LAYER}.npz").read_bytes()).hexdigest()
        with open(a.out / f"tokens_{want}_{avoid}.jsonl", "w", encoding="utf-8") as fo:
            for k, i in enumerate(ib):
                t = B[i]
                fo.write(json.dumps({"cls": "marked" if t["symbol"] == want else "plain", "value": round(float(sb[k]), 5),
                                     "word": t["word"], "context": t["context"], "corpus": group(t["speaker"]),
                                     "speaker": t["speaker"], "item": t["item"], "pair": key, "layer": LAYER,
                                     "symbol": t["symbol"], "eligibility": t["eligibility"], "probe_sha256": sha},
                                    ensure_ascii=False) + "\n")
        res["pairs"][key] = cell
        # speaker-grouped CV on training speakers: W0 vs W1
        spk = np.array([A[i]["speaker"] for i in ia])
        fold = np.array([int(hashlib.sha256(s.encode()).hexdigest(), 16) % 5 for s in spk])
        c2 = {}
        for name, X in (("W0", A0[ia]), ("W1", A1[ia])):
            sc = np.zeros(len(ia))
            okf = True
            for f in range(5):
                tr_, te_ = fold != f, fold == f
                if ya[tr_].sum() < 5 or (~ya[tr_]).sum() < 5 or te_.sum() == 0:
                    okf = False
                    break
                m_, s_, w_, b_ = lda(X[tr_], ya[tr_], 1.0)
                sc[te_] = ((X[te_] - m_) / s_) @ w_ + b_
            c2[name] = round(auc(sc[ya], sc[~ya]), 3) if okf else None
        cv["pairs"][key] = c2
        print(key, cell, "cv", c2, flush=True)
    (a.out / "calibration.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (a.out / "cv_windows.json").write_text(json.dumps(cv, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    rec = {"status": "UNSUPPORTED / not_tested (descriptive; no STIT calibration cell)",
           "vocabulary_has": {s: (s in voc) for s in ["ħ", "ʕ", "ˤ", "tˤ", "sˤ", "zˤ", "ðˤ", "dˤ", "q", "χ", "ʁ", "ɢ"]},
           "eval_free_decode_emissions": dict(emitted), "eval_expected_label_tokens": dict(expected_n),
           "argmax_nonblank_over_token_frames": {k: dict(v.most_common(6)) | {"_n": sum(v.values())}
                                                 for k, v in confusion.items()}}
    (a.out / "recogniser_cells.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(rec, ensure_ascii=False))
    print("KAB_PROBE_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
