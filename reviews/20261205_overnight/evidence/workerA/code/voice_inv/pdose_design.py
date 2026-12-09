"""P-DOSE design for v0_gen.py --design pdose (GPU generation only). Pre-registered: regression/voice_inv/PREREG_PDOSE.md.

Called by v0_gen.py after it has loaded the backbone (Mixed23 + K1 delta), the U3-ho encoder and the V0 items, so the
system is exactly V0's. Each condition sets an explicit list of (segment index, feature index, value) edits on the
encoder's feature pack of ONE utterance (or, for the literal condition, changes the text); nothing else changes.
"""
import hashlib
import json
import os
import random
import time
import zlib

import numpy as np
import soundfile as sf
import torch

DOSES = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25]
# irrelevant-feature candidates: segmental features unrelated to emphasis / backing (no place / backness / velarized /
# retracted / lowered / pharyngealized); the one whose first-layer weight column norm is closest to `pharyngealized`
# is used, with its value scaled so the first-layer input change has exactly the same L2 norm as a dose-1 edit.
IRR_CANDIDATES = ["aspirated", "breathy", "creaky", "nasalized", "ejective", "palatalized", "labialized", "prenasalized",
                  "lateral_release", "unreleased", "devoiced"]
# priority order (budget cut drops later conditions entirely, never part of the items of an earlier one)
PRIORITY = [("d1.00", 11), ("d0.00", 11), ("sham", 11), ("irr", 11), ("d0.50", 11), ("other", 11), ("vowel", 11),
            ("literal", 11), ("far", 11), ("d0.25", 11), ("d0.75", 11), ("d1.25", 11), ("d0.00", 12), ("d1.00", 12)]
LITERAL_MAX = int(os.environ.get("PDOSE_LITERAL_MAX", "40"))  # literal = determinism check when the packs are equal
# replication hook (PLAN_PDOSE_REPLICATION.md R-ZH): env PDOSE_BASE = plain base symbol (default ð = P-DOSE, unchanged);
# PDOSE_TARGET_POS = the validated positions of that probe pair (default "medial,final"; zˤ|z: "initial,medial")
BASE_SYM = os.environ.get("PDOSE_BASE", "ð")
TPOS = tuple(os.environ.get("PDOSE_TARGET_POS", "medial,final").split(","))
# R-RETRO hooks: PDOSE_MARKED = the marked symbol of the literal condition (default base + ˤ); PDOSE_LANG = record language
# (default kab); PDOSE_EDIT = "move:FROM1|FROM2>TO" = a two-column place edit (dose s: the FROM column that is 1 at the
# target -> 1 - s, TO -> s; site controls = the dose-1 move at the site; irrelevant feature norm-matched to the move).
# Unset PDOSE_EDIT = the single `pharyngealized` column of P-DOSE (unchanged).
MARKED = os.environ.get("PDOSE_MARKED", BASE_SYM + "ˤ")
REC_LANG = os.environ.get("PDOSE_LANG", "kab")
EDIT = os.environ.get("PDOSE_EDIT", "")


def _pos(tok):
    return "initial" if tok.word_initial else "final" if tok.word_final else "medial"


def plan_item(it, toks, feats, base, PH, FI):
    """Pick target / neighbour / control sites from the segment list and the unedited features of one utterance."""
    fam = [i for i, t in enumerate(toks) if base(t.text) in (BASE_SYM, MARKED)]
    plain = [i for i in fam if base(toks[i].text) == BASE_SYM]
    if len(plain) < 2:
        return None, f"fewer than 2 plain {BASE_SYM}"
    tgt = next((i for i in plain if _pos(toks[i]) in TPOS), None)
    if tgt is None:
        return None, f"no plain {BASE_SYM} in {' / '.join(TPOS)} position"
    others = [i for i in plain if i != tgt]
    # neighbour: nearest other plain base symbol, preferring the validated probe positions
    others.sort(key=lambda i: (_pos(toks[i]) not in TPOS, abs(i - tgt), i))
    nb = others[0]
    isv = lambda i: feats[i, FI["is_vowel"]] > .5
    isc = lambda i: feats[i, FI["is_consonant"]] > .5
    vow = next((i for i in (tgt + 1, tgt - 1) if 0 <= i < len(toks) and isv(i)), None)
    if vow is None:
        vs = [i for i in range(len(toks)) if isv(i)]
        vow = min(vs, key=lambda i: (abs(i - tgt), i)) if vs else None
    cons = [i for i in range(len(toks)) if isc(i) and i not in fam and feats[i, PH] < .5]
    far = max(cons, key=lambda i: (abs(i - tgt), i)) if cons else None
    same = [i for i in cons if _pos(toks[i]) == _pos(toks[tgt])]
    rng = random.Random(zlib.crc32(("sham|" + it["filename"]).encode()))
    sham_pool = same if same else cons
    sham = rng.choice(sham_pool) if sham_pool else None
    return {"target_seg": tgt, "target_ord": fam.index(tgt), "target_pos": _pos(toks[tgt]),
            "neighbour_seg": nb, "neighbour_ord": fam.index(nb), "neighbour_pos": _pos(toks[nb]),
            "distance_segments": abs(nb - tgt), "vowel_seg": vow, "far_seg": far,
            "far_distance": None if far is None else abs(far - tgt), "sham_seg": sham,
            "sham_position_matched": bool(same), "n_fam": len(fam), "n_plain": len(plain),
            "n_marked_in_utt": len(fam) - len(plain), "n_segments": len(toks)}, None


def literal_text(ipa, toks, tgt, EN, cpe):
    """IPA with the target segment written as ðˤ (ˤ right after the ð base), words rebuilt from their segments."""
    from neon_cpe import phonetics as PHN
    out, k = [], 0
    for w in PHN.normalize_ipa(ipa, cpe.cfg.segmenter).split():
        segs = PHN.segment_word(w, cpe.cfg.segmenter)
        for j, sg in enumerate(segs):
            if k + j == tgt:
                assert BASE_SYM in sg, sg
                segs[j] = sg.replace(BASE_SYM, MARKED, 1)
        k += len(segs)
        out.append("".join(segs))
    return " ".join(out)


def run(OUT, items, tts, cpe, orig_feat, EN, PH, FEATURE_INDEX, base, generate_with_cpe, HO, DELTA, t0, MAXR):
    dev = next(cpe.parameters()).device
    T0 = float(os.environ.get("JOB_T0", t0))
    BUDGET = float(os.environ.get("GEN_BUDGET_S", "3300"))
    only = [c for c in os.environ.get("PDOSE_ONLY", "").split(",") if c]
    maxi = int(os.environ.get("PDOSE_MAX_ITEMS", "0"))
    W = cpe.feat_mlp[0].weight.detach().float().cpu()          # [d_enc, FEATURE_DIM]
    norms = W.norm(dim=0)
    MOVE = None
    if EDIT.startswith("move:"):
        fr, to = EDIT[5:].split(">")
        MOVE = ([FEATURE_INDEX[c] for c in fr.split("|")], FEATURE_INDEX[to])
        # norm of a dose-1 move from the first FROM column (the irrelevant value is re-scaled per item to its own move)
        n_ph = float((W[:, MOVE[1]] - W[:, MOVE[0][0]]).norm())
    else:
        n_ph = float(norms[PH])
    cand = [(abs(np.log(float(norms[FEATURE_INDEX[f]]) / n_ph)), f) for f in IRR_CANDIDATES]
    irr = min(cand)[1]
    irr_val = n_ph / float(norms[FEATURE_INDEX[irr]])
    # per item: plan + feature-pack equality (literal text vs toggled at dose 1) on the unedited featurizer
    plans, skipped = [], []
    for it in items:
        toks = EN.segment_utterance(it["ipa"], cpe.cfg.segmenter)
        pk = orig_feat([it["ipa"]], languages=None, device=dev)
        f0 = pk["features"][0].float().cpu()
        pl, why = plan_item(it, toks, f0, base, PH, FEATURE_INDEX)
        if pl is None:
            skipped.append({"filename": it["filename"], "reason": why}); continue
        if MOVE is not None:
            frm = [c for c in MOVE[0] if f0[pl["target_seg"], c] > .5]
            if len(frm) != 1:
                skipped.append({"filename": it["filename"], "reason": f"target FROM columns set: {len(frm)}"}); continue
            pl["move_from"] = frm[0]
            pl["site_from"] = {str(s): [c for c in MOVE[0] if f0[s, c] > .5] for s in (pl["neighbour_seg"], pl["vowel_seg"], pl["far_seg"], pl["sham_seg"]) if s is not None}
            pl["irr_val"] = float((W[:, MOVE[1]] - W[:, frm[0]]).norm()) / float(norms[FEATURE_INDEX[irr]])
        lit = literal_text(it["ipa"], toks, pl["target_seg"], EN, cpe)
        pl_ = orig_feat([lit], languages=None, device=dev)
        tog = pk["features"].clone()
        if MOVE is None:
            tog[0, pl["target_seg"], PH] = 1.0
        else:
            tog[0, pl["target_seg"], pl["move_from"]] = 0.0; tog[0, pl["target_seg"], MOVE[1]] = 1.0
        same_shape = tuple(pl_["features"].shape) == tuple(tog.shape)
        chk = {"literal_ipa": lit, "same_length": same_shape,
               "features_equal": bool(same_shape and torch.equal(pl_["features"], tog)),
               "seg_mask_equal": bool(same_shape and torch.equal(pl_["seg_mask"], pk["seg_mask"])),
               "seg_ids_equal": bool(same_shape and torch.equal(pl_["seg_ids"], pk["seg_ids"])),
               "lang_ids_equal": bool(torch.equal(pl_["lang_ids"], pk["lang_ids"]))}
        if same_shape and not chk["features_equal"]:
            dif = (pl_["features"] - tog)[0].abs().sum(0)
            chk["differing_features"] = [k for k, v in FEATURE_INDEX.items() if float(dif[v]) > 0]
        with torch.no_grad():
            if same_shape:
                e_l = cpe.forward(pl_["features"], pl_["seg_ids"], pl_["seg_mask"], pl_["lang_ids"])
                e_t = cpe.forward(tog, pk["seg_ids"], pk["seg_mask"], pk["lang_ids"])
                chk["encoder_out_max_abs_diff"] = float((e_l - e_t).abs().max())
        pl["literal_check"] = chk
        plans.append({**it, **pl})
        if maxi and len(plans) >= maxi:
            break
    MODE = {"edits": None, "applied": 0}

    def featurize(texts, languages=None, device=None):
        pack = orig_feat(texts, languages=languages, device=device)
        if not MODE["edits"]:
            return pack
        f = pack["features"].clone()
        for (i, k, v) in MODE["edits"]:
            f[0, i, k] = float(v); MODE["applied"] += 1
        pack["features"] = f
        return pack

    cpe.featurize_texts = featurize
    KW = dict(mimi=tts.mimi, cfg=tts.cfg, temp=tts.temp, eos_threshold=tts.eos_threshold, eos_countdown=tts.eos_countdown,
              n_steps=tts.n_steps, max_frames=tts.max_frames)

    def edits_for(cond, p):
        if cond.startswith("d"):
            dz = float(cond[1:])
            if dz == 0:
                return []
            return [(p["target_seg"], PH, dz)] if MOVE is None else [(p["target_seg"], p["move_from"], 1.0 - dz), (p["target_seg"], MOVE[1], dz)]
        site = {"other": "neighbour_seg", "vowel": "vowel_seg", "far": "far_seg", "sham": "sham_seg"}.get(cond)
        if site:
            if p[site] is None:
                return None
            return [(p[site], PH, 1.0)] if MOVE is None else [(p[site], c, 0.0) for c in p["site_from"][str(p[site])]] + [(p[site], MOVE[1], 1.0)]
        if cond == "irr":
            return [(p["target_seg"], FEATURE_INDEX[irr], irr_val if MOVE is None else p["irr_val"])]
        if cond == "literal":
            return []
        raise ValueError(cond)

    records, not_done, stopped = [], [], None
    for cond, seed in PRIORITY:
        if only and cond not in only:
            continue
        name = f"pd:{cond}:s{seed}"
        if stopped:
            not_done.append({"condition": name, "n_items": len(plans), "reason": stopped}); continue
        done = 0
        for p in (plans[:LITERAL_MAX] if cond == "literal" else plans):
            if time.time() - T0 > BUDGET:
                stopped = f"generation budget {BUDGET:.0f} s reached"
                not_done.append({"condition": name, "n_items": len(plans) - done, "reason": stopped}); break
            ed = edits_for(cond, p)
            if ed is None:
                records.append({"model": name, "condition": cond, "seed": seed, "role": p["role"], "filename": p["filename"],
                                "status": "no_site"}); done += 1; continue
            ipa = p["literal_check"]["literal_ipa"] if cond == "literal" else p["ipa"]
            MODE["edits"], MODE["applied"] = ed, 0
            g = generate_with_cpe(tts.flow, cpe, ipa, tts.voice_latents(str(p["prompt_audio"])), language=None, seed=seed, **KW)
            MODE["edits"] = None
            x = np.asarray(g["waveform"], dtype="float32").reshape(-1)
            rel = f"wav/{name.replace(':', '_')}__{p['role']}__{p['filename']}.wav"
            sf.write(OUT / rel, x, tts.sr)
            records.append({"condition": f"{name}@{p['role']}", "model": name, "cond": cond, "seed": seed, "role": p["role"],
                            "filename": p["filename"], "language": REC_LANG, "speaker": p["speaker"], "ipa": ipa, "file": rel,
                            "prompt_filename": os.path.basename(str(p["prompt_audio"])), "edits": ed,
                            "edits_applied": MODE["applied"], "frames": int(g["frames"]), "hit_max_frames": bool(g["hit_max_frames"]),
                            "duration_s": len(x) / tts.sr, "wav_sha1": hashlib.sha1(x.tobytes()).hexdigest(), "status": "ok"})
            done += 1
        print("done", name, done, "/", len(plans), round(time.time() - t0), flush=True)
    refs = [{"filename": p["filename"], "language": REC_LANG, "ipa": p["ipa"], "audio": p["audio"]} for p in plans]
    keep = ("filename", "role", "speaker", "ipa", "prompt_audio", "target_seg", "target_ord", "target_pos", "neighbour_seg",
            "neighbour_ord", "neighbour_pos", "distance_segments", "vowel_seg", "far_seg", "far_distance", "sham_seg",
            "sham_position_matched", "n_fam", "n_plain", "n_marked_in_utt", "n_segments", "literal_check", "move_from", "site_from", "irr_val")
    json.dump({"status": "COMPLETE", "schema": "pdose-gen/1", "design": "pdose", "prereg": os.environ.get("PDOSE_PREREG_REL", "regression/voice_inv/PREREG_PDOSE.md"),
               "base_symbol": BASE_SYM, "marked_symbol": MARKED, "target_positions": list(TPOS), "edit": EDIT or "pharyngealized",
               "encoder": str(HO), "delta": str(DELTA), "max_per_role": MAXR, "irrelevant_feature": irr,
               "irrelevant_value": round(irr_val, 5), "first_layer_col_norms": {"pharyngealized": round(n_ph, 5),
               irr: round(float(norms[FEATURE_INDEX[irr]]), 5)}, "priority": PRIORITY, "budget_s": BUDGET,
               "stopped": stopped, "not_generated": not_done, "skipped_items": skipped, "items": [{k: p[k] for k in keep if k in p} for p in plans],
               "models": sorted({r["model"] for r in records}), "generation_s": round(time.time() - t0, 1),
               "references": refs, "records": [r for r in records if r.get("status") == "ok"],
               "no_site": [r for r in records if r.get("status") == "no_site"]},
              open(OUT / "results.json", "w"), ensure_ascii=False)
    print("DONE", len(records), "items", len(plans), "skipped", len(skipped), "stopped", stopped, round(time.time() - t0))
