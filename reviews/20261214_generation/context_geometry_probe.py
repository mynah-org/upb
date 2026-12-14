#!/usr/bin/env python3
"""Fail-closed CPU-only context geometry probe for acquired checkpoints.

This is an encoder diagnostic, not an audio, identity, or promotion
evaluator. It pairs full-utterance rows containing a singleton zˤ with a
same-segment-count z twin, checks that only ``mod_pharyngealized`` changes,
and measures context leakage plus the actual pre-context and post-encoder
geometry at modifier scales 1.0 and 1.25.

Usage: context_geometry_probe.py UPBN_ROOT CHECKPOINT.pt MANIFEST.jsonl OUT.json
       [--max-rows N] [--language LANG] [--allow-null-language]
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
import unicodedata
from collections import Counter

SCHEMA = "upb-context-geometry-probe/2"
ARM = "hybrid_v3"
SCALES = (1.0, 1.25)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ema_state(ck: dict) -> tuple[dict, dict]:
    if ck.get("schema") != "upb-native-full-checkpoint/2":
        raise ValueError(f"unexpected checkpoint schema: {ck.get('schema')!r}")
    if not ck.get("ema"):
        raise ValueError("checkpoint has no EMA state")
    raw = dict(ck.get("cpe") or {})
    ema = {key[4:]: value.detach().cpu().to(raw[key[4:]].dtype)
           for key, value in ck["ema"].items() if key.startswith("cpe.")}
    if set(ema) != set(raw):
        raise ValueError(f"EMA/CPE key mismatch: ema={len(ema)} cpe={len(raw)}")
    return ema, {"ema_keys_loaded": len(ema), "cpe_keys_total": len(raw)}


def segments(text: str, segmenter):
    from upbn import phonetics_v2 as v2
    return [tok for word in unicodedata.normalize("NFC", str(text)).split()
            for tok in v2.segment_utterance(word, segmenter)]


def replace_first_target(text: str, enc) -> tuple[str, list[int], list[str]]:
    from upbn import encoder as E
    from upbn import phonetics_v2 as v2
    out_words, original, positions = [], [], []
    offset, replaced = 0, False
    for word in unicodedata.normalize("NFC", str(text)).split():
        out = []
        for tok in v2.segment_utterance(word, enc.cfg.segmenter):
            original.append(tok.text)
            key = E._strip_stress(tok.text)[1]
            value = tok.text
            if not replaced and key == "zˤ":
                value = tok.text.replace(key, "z", 1)
                positions.append(offset)
                replaced = True
            out.append(value)
            offset += 1
        out_words.append("".join(out))
    if not replaced:
        raise ValueError("row has no exact singleton zˤ token")
    return " ".join(out_words), positions, original


def masked_h(enc, pack, target_mask=None, scale: float | None = None):
    """h = language-FiLM(front_norm(front)), immediately before ctx_blocks."""
    import torch
    import torch.nn.functional as F
    if enc.training:
        raise ValueError("encoder must be in eval mode")
    x = pack["features"]
    mask = pack["seg_mask"].unsqueeze(-1).to(x.dtype)
    if scale is None:
        front = enc.front(pack)
    else:
        if enc.arm != ARM or target_mask is None:
            raise ValueError("target-only modifier scale requires hybrid_v3 and a target mask")
        from upbn import schema_v3 as v3
        a, b = v3.LANES["modifier"]
        core = enc.additive(torch.cat([x[..., :a], x[..., b:]], dim=-1))
        gate = torch.sigmoid(enc.mod_gate(core)) * x[..., a:b]
        lane = gate.clone()
        phar = v3.FEATURE_INDEX["mod_pharyngealized"] - a
        lane[..., phar] = lane[..., phar] * float(scale)
        changed = core + enc.mod_scale * (lane @ enc.modifier)
        inter = enc.inter_out(F.gelu(enc.inter_in(x), approximate="tanh"))
        front = torch.where(target_mask.unsqueeze(-1), changed + inter, enc.front(pack))
    h = enc.front_norm(front) * mask
    return enc.lang_film(h, pack["lang_ids"]) * mask


def encode_from_h(enc, h, pack):
    import torch
    mask = pack["seg_mask"].unsqueeze(-1).to(h.dtype)
    y = h
    for block in enc.ctx_blocks:
        y = block(y, mask)
    out = enc.out_proj(enc.out_norm(y))
    e = out / out.norm(dim=-1, keepdim=True).clamp_min(1e-6) * enc.out_gain * mask
    return e, y


def angle(a, b) -> float:
    na, nb = a.double().norm(), b.double().norm()
    if float(na) <= 1e-6 or float(nb) <= 1e-6:
        raise ValueError("zero vector in geometry probe")
    ua, ub = a.double() / na, b.double() / nb
    return 2.0 * math.atan2(float((ua - ub).norm()), float((ua + ub).norm()))


def geom(base, value) -> dict:
    import torch
    nb, nv = base.double().norm(), value.double().norm()
    if float(nb) <= 1e-6 or float(nv) <= 1e-6:
        raise ValueError("zero vector in geometry probe")
    ub, uv = base.double() / nb, value.double() / nv
    delta = (value.double() - base.double()).norm()
    return {"radius_base": float(nb), "radius_value": float(nv),
            "radius_ratio": float(nv / nb), "angle_rad": angle(base, value),
            "cosine": float(torch.dot(ub, uv)), "delta_norm": float(delta),
            "rel_delta_norm": float(delta / nb),
            "proj_on_base": float(torch.dot(value.double(), ub) / nb)}


def row_probe(enc, row: dict, radius: int) -> dict:
    import torch
    from upbn import encoder as E
    from upbn import phonetics_v2 as v2
    from upbn import schema_v3 as v3
    language = row["_language"]
    plain, target, _ = replace_first_target(row["ipa"], enc)
    marked_tokens = segments(row["ipa"], enc.cfg.segmenter)
    plain_tokens = segments(plain, enc.cfg.segmenter)
    if len(plain_tokens) != len(marked_tokens) or len(target) != 1:
        raise ValueError("minimal pair is not one exact singleton target")
    packs = [enc.featurize_texts([text], [language], unknown_language="error") for text in (plain, row["ipa"])]
    if any(pack["stats"]["unknown_language_rows"] for pack in packs):
        raise ValueError("unknown language row")
    pf, mf = packs[0]["features"][0], packs[1]["features"][0]
    phar_idx = v3.FEATURE_INDEX["mod_pharyngealized"]
    for i, (pt, mt) in enumerate(zip(plain_tokens, marked_tokens)):
        if i not in target:
            if pt.text != mt.text or not torch.equal(pf[i], mf[i]):
                raise ValueError(f"non-target token changed at {i}")
        else:
            changed = (pf[i] != mf[i]).nonzero().flatten().tolist()
            if changed != [phar_idx] or float(pf[i, phar_idx]) != 0.0 or float(mf[i, phar_idx]) != 1.0:
                raise ValueError(f"target is not a pure mod_pharyngealized change at {i}: {changed}")
    target_mask = torch.zeros_like(packs[1]["seg_mask"])
    target_mask[0, target] = True
    h_plain = masked_h(enc, packs[0])
    e_plain, y_plain = encode_from_h(enc, h_plain, packs[0])
    if not torch.allclose(e_plain, enc.forward(packs[0]), atol=1e-6, rtol=0):
        raise ValueError("plain reconstruction parity failed")
    h_rows, e_rows, y_rows = {}, {}, {}
    for scale in SCALES:
        h_rows[str(scale)] = masked_h(enc, packs[1], target_mask, scale)
        e_rows[str(scale)], y_rows[str(scale)] = encode_from_h(enc, h_rows[str(scale)], packs[1])
    if not torch.allclose(e_rows["1.0"], enc.forward(packs[1]), atol=1e-6, rtol=0):
        raise ValueError("marked scale-1 reconstruction parity failed")
    for i in range(e_rows["1.0"].shape[1]):
        if i not in target and not torch.equal(h_rows["1.0"][0, i], h_rows["1.25"][0, i]):
            raise ValueError(f"scale changed non-target pre-context token {i}")
    tokens = []
    for i, tok in enumerate(marked_tokens):
        tokens.append({"index": i, "segment": tok.text, "is_target": i in target,
                       "post_delta_s1": float((e_rows["1.0"][0, i] - e_plain[0, i]).norm()),
                       "post_delta_s125": float((e_rows["1.25"][0, i] - e_plain[0, i]).norm()),
                       "post_delta_125_vs_1": float((e_rows["1.25"][0, i] - e_rows["1.0"][0, i]).norm())})
    ti = target[0]
    target_out = {"index": ti, "segment": marked_tokens[ti].text, "scales": {}}
    for scale in SCALES:
        hs, es = h_rows[str(scale)][0, ti], e_rows[str(scale)][0, ti]
        target_out["scales"][str(scale)] = {"pre": geom(h_plain[0, ti], hs),
                                             "post_ctx_pre_proj": geom(y_plain[0, ti], y_rows[str(scale)][0, ti]),
                                             "post": geom(e_plain[0, ti], es)}
    target_out["scales"]["1.25"]["pre"]["angle_to_s1"] = angle(h_rows["1.0"][0, ti], h_rows["1.25"][0, ti])
    target_out["scales"]["1.25"]["post"]["angle_to_s1"] = angle(e_rows["1.0"][0, ti], e_rows["1.25"][0, ti])
    leakage = []
    for scale in SCALES:
        for off in range(-radius, radius + 1):
            if off == 0 or not 0 <= ti + off < len(tokens):
                continue
            j = ti + off
            leakage.append({"scale": scale, "offset": off, "segment": tokens[j]["segment"],
                            "delta_from_plain": tokens[j]["post_delta_s1" if scale == 1.0 else "post_delta_s125"],
                            "delta_from_scale1": 0.0 if scale == 1.0 else tokens[j]["post_delta_125_vs_1"]})
    return {"filename": row.get("filename"), "language": language, "ipa": row["ipa"], "plain_ipa": plain,
            "target_positions": target, "target": target_out, "tokens": tokens, "neighbour_leakage": leakage,
            "featurize_stats": [p["stats"] for p in packs]}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("upbn_root")
    ap.add_argument("checkpoint")
    ap.add_argument("manifest")
    ap.add_argument("out")
    ap.add_argument("--max-rows", type=int, default=12)
    ap.add_argument("--language")
    ap.add_argument("--allow-null-language", action="store_true")
    args = ap.parse_args(argv)
    if os.path.lexists(args.out):
        raise SystemExit(f"refusing existing output: {args.out}")
    if args.max_rows <= 0:
        raise SystemExit("--max-rows must be positive")
    sys.path.insert(0, os.path.abspath(args.upbn_root))
    import torch
    from upbn import encoder as E
    from upbn import phonetics_v2 as v2
    torch.set_grad_enabled(False)
    expected_root = os.path.realpath(os.path.join(os.path.abspath(args.upbn_root), "upbn", "encoder.py"))
    if os.path.realpath(E.__file__) != expected_root:
        raise SystemExit("imported upbn is not the requested source root")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state, ema_meta = ema_state(ck)
    meta = {"checkpoint_schema": ck["schema"], "checkpoint_step": ck.get("step"),
            "arm": ck["cpe_config"].get("arm"), "languages": list(ck["cpe_config"].get("languages", [])),
            **ema_meta}
    if meta["arm"] != ARM:
        raise SystemExit(f"refusing arm {meta['arm']!r}; this probe requires {ARM}")
    enc = E.build_encoder(copy.deepcopy(ck["cpe_config"]), state).eval()
    if enc.training:
        raise SystemExit("encoder failed eval-mode assertion")
    del ck
    with open(args.manifest, encoding="utf-8") as f:
        manifest_rows = [json.loads(line) for line in f if line.strip()]
    eligible, excluded = [], Counter()
    for row in manifest_rows:
        ipa = row.get("ipa")
        if not ipa:
            excluded["missing_ipa"] += 1
            continue
        n = len([tok for tok in v2.segment_utterance(unicodedata.normalize("NFC", ipa), enc.cfg.segmenter)
                 if E._strip_stress(tok.text)[1] == "zˤ"])
        if n != 1:
            excluded["not_exactly_one_singleton_zˤ"] += 1
            continue
        language = args.language if args.language is not None else row.get("language")
        if language is None and not args.allow_null_language:
            excluded["missing_language"] += 1
            continue
        if language is not None and language not in enc.cfg.languages:
            excluded["unregistered_language"] += 1
            continue
        copied = dict(row)
        copied["_language"] = language
        eligible.append(copied)
    selected = eligible[:args.max_rows]
    if not selected:
        raise SystemExit("no eligible rows")
    radius = sum(block.dwconv.kernel_size[0] // 2 for block in enc.ctx_blocks)
    measurements = [row_probe(enc, row, radius) for row in selected]
    target = [m["target"] for m in measurements]
    neighbours = [x for m in measurements for x in m["tokens"] if not x["is_target"]]
    summary = {"rows": len(measurements), "targets": len(target), "receptive_field_radius": radius,
               "target_post_angle_s1_mean": sum(x["scales"]["1.0"]["post"]["angle_rad"] for x in target) / len(target),
               "target_post_angle_s125_mean": sum(x["scales"]["1.25"]["post"]["angle_rad"] for x in target) / len(target),
               "target_pre_angle_s1_mean": sum(x["scales"]["1.0"]["pre"]["angle_rad"] for x in target) / len(target),
               "neighbour_post_delta_s1_max": max((x["post_delta_s1"] for x in neighbours), default=None),
               "neighbour_post_delta_s125_max": max((x["post_delta_s125"] for x in neighbours), default=None)}
    body = {"schema": SCHEMA, "status": "COMPLETE", "provisional": True,
            "scope": "encoder geometry only; not an audio, identity, or promotion verdict",
            "checkpoint": args.checkpoint, "checkpoint_sha256": sha256_file(args.checkpoint),
            "manifest": args.manifest, "manifest_sha256": sha256_file(args.manifest),
            "script_sha256": sha256_file(__file__), "upbn": os.path.realpath(E.__file__),
            "upbn_sources_sha256": {name: sha256_file(os.path.join(args.upbn_root, "upbn", name))
                                    for name in ("encoder.py", "schema_v3.py", "phonetics_v2.py")},
            "weights": "ema", "language_override": args.language, "allow_null_language": args.allow_null_language,
            "max_rows": args.max_rows,
            "manifest_rows_total": len(manifest_rows), "eligible_rows_total": len(eligible),
            "selected_rows": len(selected), "excluded_by_reason": dict(excluded),
            "metadata": meta, "summary": summary, "measurements": measurements}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + f".tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(body, f, ensure_ascii=False, indent=1)
        f.flush(); os.fsync(f.fileno())
    try:
        os.link(tmp, args.out)
    except FileExistsError:
        os.unlink(tmp)
        raise SystemExit(f"refusing output created concurrently: {args.out}")
    os.unlink(tmp)
    print(json.dumps({"status": body["status"], "rows": len(measurements), "summary": summary}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
