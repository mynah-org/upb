#!/usr/bin/env python3
"""Real-checkpoint compatibility of the new tools, encoder side only. CPU, worker only, read-only on the checkpoint.

For one checkpoint and a list of texts: builds the encoder exactly as the evaluator would (its `upbn`, the
checkpoint's own configuration and raw weights), then
  null         a null intervention and a non-selecting one give bit-identical encoder outputs
  specs        every given specification valid for the arm installs, selects the expected number of tokens, gives
               finite outputs, and (front site) leaves `front` bit-identical at unselected tokens while changing it
               at selected ones
  eos_head     which weight sets hold the EOS head and with which shapes (input of derive_eos_ckpt.py)
A specification that touches no token of the given texts FAILS (it was not exercised): give panels that hold both
members of the pair.
usage: ckpt_compat.py UPBN_ROOT CHECKPOINT.pt TEXTS.jsonl[,TEXTS.jsonl...] OUT.json SPEC.json [SPEC.json ...]   (TEXTS: rows with ipa, language)"""
import copy
import json
import os
import sys


def main(argv):
    root, ck_p, texts_p, out_p, spec_ps = argv[0], argv[1], argv[2], argv[3], argv[4:]
    if os.path.exists(out_p):
        print(f"{out_p} exists", file=sys.stderr); return 6
    sys.path.insert(0, root)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    import torch
    import intervene as iv
    import upbn.encoder as E
    torch.set_grad_enabled(False)
    ck = torch.load(ck_p, map_location="cpu", weights_only=False)
    rows = [r for p in texts_p.split(",") for r in [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()][:30]]      # several panels: up to 30 rows of each
    texts = [r["ipa"] for r in rows]
    build = lambda: E.build_encoder(copy.deepcopy(ck["cpe_config"]), ck["cpe"]).eval()       # noqa: E731
    ref_enc = build()
    known = set(ref_enc.cfg.languages)
    langs = [r["language"] if r["language"] in known else None for r in rows]
    enc_out = lambda enc: [enc.encode_texts([t], languages=[lg])[0] for t, lg in zip(texts, langs)]   # noqa: E731  one text per call, as the evaluator
    ref = enc_out(ref_enc)
    body = {"schema": "upb-ckpt-compat/1", "checkpoint": ck_p, "arm": ref_enc.arm, "texts": len(texts), "upbn": os.path.realpath(E.__file__), "checks": []}
    add = lambda name, ok, detail: body["checks"].append({"name": name, "ok": bool(ok), "detail": detail})   # noqa: E731
    arm = ref_enc.arm
    import hashlib
    want = (ck.get("config") or {}).get("sources") or {}
    got = {n: hashlib.sha256(open(os.path.join(root, n), "rb").read()).hexdigest() for n in ("upbn/encoder.py", "upbn/schema_v3.py", "upbn/phonetics_v2.py")}
    add("upbn_sources_equal_training_record", bool(want) and all(want.get(n) == h for n, h in got.items()), {n: [h[:12], str(want.get(n))[:12]] for n, h in got.items()})
    if arm != "atomic_fixed":
        for label, spec in (("null", {"schema": iv.SCHEMA, "name": "null", "arms": [arm], "select": {"segments": []}}),
                            ("non_selecting", {"schema": iv.SCHEMA, "name": "absent", "arms": [arm], "select": {"segments": ["ʘ"]},
                                               **({"interaction_scale": 0} if arm == "hybrid_v3_shuffled" else    # the shuffled arm refuses feature-named operations
                                                  {"features": {("mod_pharyngealized" if arm != "flat_v2" else "pharyngealized"): 1}})})):
            enc = build(); iv.install(enc, iv.validate(spec), [])
            add(f"{label}_bit_identical", all(torch.equal(a, b) for a, b in zip(enc_out(enc), ref)), None)
    for sp in spec_ps:
        spec = iv.validate(json.load(open(sp, encoding="utf-8")))
        name = os.path.basename(sp)
        if arm not in spec["arms"]:
            add(f"{name}: skipped (arm)", True, spec["arms"]); continue
        enc, log = build(), []
        iv.install(enc, spec, log)
        out = enc_out(enc)
        sel = sum(e.get("selected", 0) for e in log)                         # output-site entries carry "patched" instead
        changed = sum(not torch.equal(a, b) for a, b in zip(out, ref))
        finite = all(bool(torch.isfinite(o).all()) for o in out)
        local = None
        if "out_patch" not in spec and "language" not in spec and not iv.is_null(spec):
            local = True
            for t, lg in zip(texts, langs):
                p1, p0 = enc.featurize_texts([t], [lg]), ref_enc.featurize_texts([t], [lg])
                d = (enc.front(p1) != ref_enc.front(p0)).any(-1)
                local = local and bool((d & ~p1["iv_mask"]).sum() == 0)
        patched = sum(e.get("patched", 0) for e in log)
        identity_spec = name.startswith("active_identity")                       # factors 1 / dose 0: must change nothing
        if "language" in spec:
            expect_change = any(lg != spec["language"] for lg in langs)
        elif "out_patch" in spec:
            expect_change = patched > 0 and spec["out_patch"]["alpha"] != 0.0
        else:
            expect_change = not iv.is_null(spec) and sel > 0 and not identity_spec
        touched = sel > 0 or patched > 0 or "language" in spec
        add(name, finite and (local is not False) and (changed > 0) == expect_change and (touched or iv.is_null(spec)),
            {"tokens_selected": sel, "positions_patched": patched, "texts_changed": changed, "expected_change": expect_change, "finite": finite, "front_local": local})
    head = {}
    for group, kw in (("model", "flow_lm.out_eos.weight"), ("ema", "model.flow_lm.out_eos.weight")):
        st = ck.get(group) or {}
        head[group] = {"present": kw in st, "weight_shape": list(st[kw].shape) if kw in st else None, "bias_shape": list(st[kw.replace("weight", "bias")].shape) if kw in st else None, "dtype": str(st[kw].dtype) if kw in st else None}
    body["eos_head"] = head
    add("eos_head_in_raw_weights", head["model"]["present"], head)
    body["status"] = "COMPLETE" if all(c["ok"] for c in body["checks"]) else "FAILED"
    with open(out_p + ".tmp", "w", encoding="utf-8") as f:
        json.dump(body, f, ensure_ascii=False, indent=1); f.flush(); os.fsync(f.fileno())
    os.replace(out_p + ".tmp", out_p)
    for c in body["checks"]:
        print("PASS" if c["ok"] else "FAIL", c["name"], json.dumps(c["detail"], ensure_ascii=False)[:200])
    return 0 if body["status"] == "COMPLETE" else 4


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
