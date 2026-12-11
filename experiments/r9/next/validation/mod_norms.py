#!/usr/bin/env python3
"""Sizes of the three paths a modifier can take in the hybrid encoder's `front`, on a real checkpoint (CPU, worker
only, read-only). For each pair MARKED|PLAIN and each extra modifier feature named with --also, on the isolated
segments (each featurised as a one-segment text: word-initial AND word-final, recorded in the output):

  core            |additive(x without the modifier lane)| of the plain member
  lane            mod_scale * gate(core)[f] * |modifier[f]|   for the pair's modifier feature f, gate value beside it
  interaction     |inter(marked) - inter(plain)|: what the interaction term adds when the feature is switched on
  also            the same lane size for each --also feature put on the PLAIN member (a "wrong modifier" control is
                  only a control if its lane contribution is not gated to nothing on this core)
The causal table is read with these: a random-vector control is norm-matched to `lane` only; if `interaction` is
of the same size or larger, feature removal and lane removal are different interventions in size, not only in path.
usage: mod_norms.py UPBN_ROOT CHECKPOINT.pt OUT.json MARKED|PLAIN [...] [--also mod_labialized ...] [--language kab]"""
import copy
import json
import os
import sys


def measure(enc, v3, torch, marked: str, plain: str, also: list[str], language):
    a, b = v3.LANES["modifier"]
    pm, pp = enc.featurize_texts([marked], [language]), enc.featurize_texts([plain], [language])
    if int(pm["lengths"][0]) != 1 or int(pp["lengths"][0]) != 1:
        return {"marked": marked, "plain": plain, "problem": "a member is not ONE segment for the encoder"}
    xm, xp = pm["features"][0, 0], pp["features"][0, 0]
    diff = [v3.FEATURE_NAMES[i] for i in range(len(xm)) if float(xm[i]) != float(xp[i])]
    out = {"marked": marked, "plain": plain, "features_that_differ": diff}
    lane_diff = [f for f in diff if a <= v3.FEATURE_INDEX[f] < b]
    if len(diff) != 1 or len(lane_diff) != 1:
        out["problem"] = "the pair does not differ by exactly one modifier-lane feature"
        return out
    core_in = lambda x: torch.cat([x[:a], x[b:]], dim=-1)                       # noqa: E731
    core = enc.additive(core_in(xp))
    gate = torch.sigmoid(enc.mod_gate(core))
    inter = lambda x: enc.inter_out(torch.nn.functional.gelu(enc.inter_in(x), approximate="tanh"))   # noqa: E731
    wrong = [g for g in also if g not in v3.FEATURE_INDEX or not a <= v3.FEATURE_INDEX[g] < b]
    if wrong:
        out["problem"] = f"--also features that are not modifier-lane features: {wrong}"
        return out
    size = lambda f: float(enc.mod_scale.abs() * gate[v3.FEATURE_INDEX[f] - a] * enc.modifier[v3.FEATURE_INDEX[f] - a].norm())   # noqa: E731  a size: the scale's sign is reported apart
    f = lane_diff[0]
    out.update({"feature": f, "mod_scale": float(enc.mod_scale), "word_position_bits": "word-initial and word-final (a one-segment text)", "core": float(core.norm()), "gate": float(gate[v3.FEATURE_INDEX[f] - a]), "lane": size(f),
                "interaction": float((inter(xm) - inter(xp)).norm()), "interaction_plain": float(inter(xp).norm()),
                "front_marked_minus_plain": float((enc.front(pm)[0, 0] - enc.front(pp)[0, 0]).norm()),
                "also": {g: {"gate": float(gate[v3.FEATURE_INDEX[g] - a]), "lane": size(g)} for g in also}})
    out["lane_to_interaction"] = out["lane"] / out["interaction"] if out["interaction"] else None
    return out


def main(argv):
    a, also, language = list(argv), [], None
    pos = []
    while a:
        x = a.pop(0)
        if x == "--also":
            also.append(a.pop(0))
        elif x == "--language":
            language = a.pop(0)
        else:
            pos.append(x)
    root, ck_p, out_p, pairs = pos[0], pos[1], pos[2], [p.split("|") for p in pos[3:]]
    if os.path.exists(out_p):
        print(f"{out_p} exists", file=sys.stderr); return 6
    sys.path.insert(0, root)
    import torch
    import upbn.encoder as E
    from upbn import schema_v3 as v3
    torch.set_grad_enabled(False)
    ck = torch.load(ck_p, map_location="cpu", weights_only=False)
    enc = E.build_encoder(copy.deepcopy(ck["cpe_config"]), ck["cpe"]).eval()
    if enc.arm != "hybrid_v3":
        print(f"arm {enc.arm}: the three paths exist in hybrid_v3 only", file=sys.stderr); return 4
    if language is not None and language not in enc.cfg.languages:
        print(f"language {language!r} is not registered in the encoder ({enc.cfg.languages}): give one of them, or none for the null profile", file=sys.stderr); return 4
    rows = [measure(enc, v3, torch, m, p, also, language) for m, p in pairs]
    body = {"schema": "upb-mod-norms/1", "checkpoint": ck_p, "arm": enc.arm, "language": language, "pairs": rows,
            "status": "FAILED" if any("problem" in r for r in rows) or not rows else "COMPLETE"}
    with open(out_p + ".tmp", "w", encoding="utf-8") as f:
        json.dump(body, f, ensure_ascii=False, indent=1)
    os.replace(out_p + ".tmp", out_p)
    print(json.dumps(body, ensure_ascii=False))
    return 0 if body["status"] == "COMPLETE" else 4


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
