#!/usr/bin/env python3
"""Is the BASE of a marked segment linearly recoverable inside the trained encoder, layer by layer, on real sentences
in the target language? CPU probe of trained hybrid checkpoints (one in memory at a time). It replaces the question
the front-normalisation probe asked with the right quantity (readout section 33.1): a cosine to the base falls by
construction when the marking grows; what matters is whether base identity stays linearly SEPARABLE, where it stops
being so, and whether a seed that lost the base on audio differs there.

Input: a panel (JSONL rows with `ipa`; every sentence is featurised with --language, so the language modulation and
the context blocks see what they see in a generation) and checkpoints. Tokens are labelled by the segmenter: the
base = the segment without stress, length and the probed modifier; marked = it carries the modifier (default
pharyngealised, the character ˤ, modifier row 22).
Per checkpoint and layer (front, front_norm, lang_film, ctx0, ctx1, out):
  plain_cv        accuracy of a linear reader of the base (discriminant analysis, EQUAL class priors) on PLAIN tokens,
                  cross-validated over sentences; `plain_cv_of_base` gives it for the base of each marked segment —
                  the reader's ceiling for THAT base: a marked segment cannot be read better than its plain base
  base_recovered  per marked segment: share of its tokens that the classifier trained on PLAIN tokens reads as its
                  base — as it is ("raw") and after removing the modifier direction ("projected": the mean
                  difference marked - plain over the OTHER marked segments, so a held-out pair is not used for its
                  own direction); the main other reading is given
  parallelogram   for each marked segment X: || mean(Xmarked) - (mean(X) + D) || / ||D||, D = that mean difference
                  over the other pairs, and cos(mean(Xmarked) - mean(X), D)
  sweep (out)     base_recovered raw with the modifier vector scaled by s (s = 1 is the trained encoder)
It says nothing about audio: the backbone is not run. usage:
  encoder_context_probe.py OUT.json PANEL.jsonl[,PANEL.jsonl] NAME=CHECKPOINT.pt [...] [--language kab] [--weights raw|ema]"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
from upbn import phonetics_v2 as v2  # noqa: E402
from upbn import schema_v3 as v3  # noqa: E402

MOD_CHAR, MOD_NAME = "ˤ", "pharyngealized"
LAYERS = ("front", "front_norm", "lang_film", "ctx0", "ctx1", "out")
SWEEP = (0.0, 0.5, 0.75, 1.0, 1.25, 1.5)
MIN_TOKENS = 15


def labels_of(text: str, cfg):
    """[(base, marked)] per segment, in the segmenter's order (base = no stress, no length, no probed modifier)."""
    out = []
    for t in v2.segment_utterance(text, cfg):
        key = v2.base_segment_key(t.text).replace("ː", "")
        out.append((key.replace(MOD_CHAR, ""), MOD_CHAR in key))
    return out


@torch.no_grad()
def layers(enc, pack) -> dict:
    """The encoder's forward pass with every stage kept (the same operations as UPBEncoder.forward)."""
    m = pack["seg_mask"].unsqueeze(-1).to(pack["features"].dtype)
    out = {"front": enc.front(pack) * m}
    out["front_norm"] = enc.front_norm(out["front"]) * m
    h = enc.lang_film(out["front_norm"], pack["lang_ids"]) * m
    out["lang_film"] = h
    for i, blk in enumerate(enc.ctx_blocks):
        h = blk(h, m)
        out[f"ctx{i}"] = h
    o = enc.out_proj(enc.out_norm(h))
    out["out"] = o / o.norm(dim=-1, keepdim=True).clamp_min(1e-6) * enc.out_gain * m
    return out


def ridge_fit(X: torch.Tensor, y: torch.Tensor, n_classes: int, lam: float = 1e-2):
    """A linear reader with EQUAL class priors: linear discriminant analysis with one shrunk covariance for every
    class (-> class means, inverse covariance). A least-squares reader carries the class frequencies: the first
    version of this probe never read a rare base (plain z, 24 tokens of about 4,000) — also for a token identical
    to it — and reported that as a loss of the base. Pure tensor code (tested apart)."""
    X = X.double()
    mus = torch.stack([X[y == k].mean(0) for k in range(n_classes)])
    R = X - mus[y]
    S = R.T @ R / max(len(y) - n_classes, 1)
    S = S + lam * (S.diagonal().mean() + 1e-12) * torch.eye(S.shape[0], dtype=torch.float64)
    P = torch.linalg.inv(S)
    return mus, P


def ridge_predict(model, X: torch.Tensor) -> torch.Tensor:
    mus, P = model
    A = X.double() @ P @ mus.T                                 # x' S^-1 mu_k
    c = 0.5 * ((mus @ P) * mus).sum(1)                         # mu_k' S^-1 mu_k / 2
    return (A - c[None, :]).argmax(1)


def project_out(X: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    u = u.double() / u.double().norm().clamp_min(1e-12)
    return X.double() - (X.double() @ u)[:, None] * u[None, :]


def direction(reps: dict, marked: list, leave_out: str):
    """Mean of mean(Xmarked) - mean(X) over the marked segments other than `leave_out`; None if there is none."""
    ds = [reps[(b, True)].double().mean(0) - reps[(b, False)].double().mean(0) for b in marked if b != leave_out and (b, False) in reps]
    return torch.stack(ds).mean(0) if ds else None


def analyse(X: torch.Tensor, base: list, marked_flag: list, sent: list) -> dict:
    """One layer: X (N x d) with the tokens' base, marked flag and sentence index."""
    plain = [i for i in range(len(base)) if not marked_flag[i]]
    counts = {}
    for i in plain:
        counts[base[i]] = counts.get(base[i], 0) + 1
    classes = sorted(b for b, n in counts.items() if n >= MIN_TOKENS)
    cid = {b: k for k, b in enumerate(classes)}
    tr = [i for i in plain if base[i] in cid]
    y = torch.tensor([cid[base[i]] for i in tr])
    folds = 5
    hit, by_class = 0, {}
    for f in range(folds):                                   # cross-validation over SENTENCES: tokens of one sentence share context
        a = [k for k, i in enumerate(tr) if sent[i] % folds != f]; b = [k for k, i in enumerate(tr) if sent[i] % folds == f]
        if not a or not b or len(set(y[a].tolist())) < len(classes):
            continue
        mod = ridge_fit(X[tr][a], y[a], len(classes))
        ok = ridge_predict(mod, X[tr][b]) == y[b]
        hit += int(ok.sum())
        for k, o in zip(y[b].tolist(), ok.tolist()):
            c = by_class.setdefault(classes[k], [0, 0]); c[0] += int(o); c[1] += 1
    model = ridge_fit(X[tr], y, len(classes))
    reps = {}
    for i in range(len(base)):
        reps.setdefault((base[i], marked_flag[i]), []).append(i)
    reps = {k: X[v] for k, v in reps.items()}
    marked = sorted(b for (b, mk) in reps if mk and len(reps[(b, True)]) >= 5)
    res = {"classes": len(classes), "plain_tokens": len(tr), "plain_cv": round(hit / max(len(tr), 1), 4), "base_recovered": {}, "parallelogram": {}}
    for b in marked:
        Xm = reps[(b, True)]
        entry = {"tokens": len(Xm), "base_is_a_class": b in cid, "plain_tokens_of_base": counts.get(b, 0),
                 "plain_cv_of_base": round(by_class[b][0] / by_class[b][1], 4) if b in by_class and by_class[b][1] else None}    # the reader's own ceiling for THIS base
        if b in cid:
            pred = ridge_predict(model, Xm)
            entry["raw"] = round(float((pred == cid[b]).double().mean()), 4)
            other = [classes[int(k)] for k in pred[pred != cid[b]]]
            entry["main_other"] = max(set(other), key=other.count) if other else None
            d = direction(reps, marked, b)
            if d is not None:
                mp = ridge_fit(project_out(X[tr], d), y, len(classes))
                entry["projected"] = round(float((ridge_predict(mp, project_out(Xm, d)) == cid[b]).double().mean()), 4)
        res["base_recovered"][b + MOD_CHAR] = entry
        d = direction(reps, marked, b)
        if d is not None and (b, False) in reps:
            own = Xm.double().mean(0) - reps[(b, False)].double().mean(0)
            res["parallelogram"][b + MOD_CHAR] = {"error": round(float((own - d).norm() / d.norm().clamp_min(1e-12)), 4),
                                                 "cos": round(float(torch.nn.functional.cosine_similarity(own[None], d[None]).item()), 4),
                                                 "norm_ratio": round(float(own.norm() / d.norm().clamp_min(1e-12)), 4)}
    return res, model, cid


def run_encoder(enc, texts, language):
    pack = enc.featurize_texts(texts, [language] * len(texts))
    return layers(enc, pack), pack


def gather(stage: torch.Tensor, pack, labs):
    X, base, mk, sent = [], [], [], []
    for b, ls in enumerate(labs):
        for i, (bs, m) in enumerate(ls):
            X.append(stage[b, i]); base.append(bs); mk.append(m); sent.append(b)
    return torch.stack(X), base, mk, sent


def probe(enc, texts, language):
    row = v3.MODIFIER_NAMES.index(MOD_NAME)
    labs = [labels_of(t, enc.cfg.segmenter) for t in texts]
    st, pack = run_encoder(enc, texts, language)
    assert all(int(pack["seg_mask"][b].sum()) == len(ls) for b, ls in enumerate(labs)), "labels and features disagree on the segmentation"
    res = {"layers": {}, "sweep_out": {}}
    out_model = None
    for name in LAYERS:
        X, base, mk, sent = gather(st[name], pack, labs)
        r, model, cid = analyse(X, base, mk, sent)
        res["layers"][name] = r
        if name == "out":
            out_model = (model, cid)
    trained = enc.modifier.data[row].clone()
    for s in SWEEP:
        enc.modifier.data[row] = trained * s
        st_s, _ = run_encoder(enc, texts, language)
        X, base, mk, _ = gather(st_s["out"], pack, labs)
        model, cid = out_model
        rec = {}
        for b in sorted({bs for bs, m in zip(base, mk) if m and bs in cid}):
            idx = [i for i in range(len(base)) if mk[i] and base[i] == b]
            if len(idx) >= 5:
                rec[b + MOD_CHAR] = round(float((ridge_predict(model, X[idx]) == cid[b]).double().mean()), 4)
        res["sweep_out"][f"{s:g}"] = rec
    enc.modifier.data[row] = trained
    return res


def main(argv):
    language, weights = "kab", "raw"
    for opt in ("--language", "--weights"):
        if opt in argv:
            i = argv.index(opt)
            if opt == "--language":
                language = argv[i + 1]
            else:
                weights = argv[i + 1]
            argv = argv[:i] + argv[i + 2:]
    if len(argv) < 3 or weights not in ("raw", "ema"):
        print(__doc__, file=sys.stderr); return 2
    if os.path.exists(argv[0]):
        print(f"{argv[0]} exists", file=sys.stderr); return 6
    from upbn.acquire3 import fresh_encoder
    texts = []
    for p in argv[1].split(","):
        texts += [json.loads(x)["ipa"] for x in open(p, encoding="utf-8") if x.strip()]
    res = {"schema": "upb-encoder-context-probe/2", "panels": [os.path.basename(p) for p in argv[1].split(",")], "sentences": len(texts), "language": language, "weights": weights,
           "scope": "encoder only, real sentences, target language; a linear readout of the base; nothing acoustic", "checkpoints": {}}
    for item in argv[2:]:
        name, path = item.split("=", 1)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck["cpe_config"].get("arm") != "hybrid_v3":
            res["checkpoints"][name] = {"skipped": "not a hybrid_v3 encoder"}; continue
        state = dict(ck["cpe"])
        if weights == "ema":
            for k, t in (ck.get("ema") or {}).items():
                g, n = k.split(".", 1)
                if g == "cpe":
                    state[n] = t.detach().cpu().to(state[n].dtype)
        enc = fresh_encoder(ck["cpe_config"], state).eval()
        lang = language if language in enc.cfg.languages else None
        r = probe(enc, texts, lang)
        r["language_used"] = lang
        r["step"] = ck.get("step")
        res["checkpoints"][name] = r
        del ck, enc
        for layer in LAYERS:
            L = r["layers"][layer]
            cells = "  ".join(f"{k} {v.get('raw', float('nan')):.2f}/{v.get('projected', float('nan')):.2f} (plain {v.get('plain_cv_of_base') if v.get('plain_cv_of_base') is not None else float('nan'):.2f})" for k, v in L["base_recovered"].items())
            print(f"{name:14} {layer:10} plain {L['plain_cv']:.3f} | base recovered raw/projected (its plain base, cross-validated): {cells}")
        print(f"{name:14} sweep(out)  " + "  ".join(f"s={s}: " + ",".join(f"{k} {v:.2f}" for k, v in rec.items()) for s, rec in r["sweep_out"].items()))
    tmp = argv[0] + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    os.replace(tmp, argv[0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
