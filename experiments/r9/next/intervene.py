#!/usr/bin/env python3
"""Declared inference-time interventions on the phonetic encoder, run through the PINNED evaluator file unchanged.

Why a launcher: the evaluator and the checkpoints are hash-pinned. This file never edits them. It imports the `upbn`
package from the evaluator's own import root, wraps `upbn.encoder.build_encoder` so that the encoder the evaluator
builds carries ONE declared intervention, and then executes the evaluator file with `runpy` (same process, same
arguments). The evaluator's contract checks hash the source FILES, which are untouched, so they still pass: for that
reason a run made here is never a standard readout. It is made unusable as one on purpose: the launcher refuses an
existing output directory, writes the marker `INTERVENED.json` BEFORE the evaluator starts (a run killed half-way is
still recognisable), and when the evaluator has finished replaces `results.json` by `results.intervened.json`, whose
schema is `upb-native-eval-intervened/1` and which embeds the intervention record (the specification, its sha256, this
file's sha256, and how many tokens were selected in every text the encoder was given). A consumer of standard
readouts finds no `results.json` and fails closed; `standard_readout_guard` is the check such consumers call.
Residual window, stated: the evaluator writes its `results.json` as its last action; a process KILLED (not an
exception: those are caught and the file is quarantined) between that write and the rename leaves a standard-looking
file next to the marker. Hence: an intervened run is only ever written under a directory tree that no standard
consumer reads, and the launcher's own verdict (`intervention.json`, status COMPLETE) is what a queue entry checks.
The evaluator's internal parity probe compares two paths through the SAME (intervened) encoder; the proof that the
launcher adds nothing is the separate null run compared with a clean run (validation/iv_compare.py parity).

Design decision (2026-12-11, external design review asked for a sibling evaluator instead): kept as a launcher,
because a 560-line copy of the evaluator would need the same bit-parity proof and could drift from the pinned file,
while this path executes the pinned generation loop literally. What the review objected to is answered by the
marker, the distinct schema and the null-parity gate; the evaluator's own contract block is kept and is explicitly
re-labelled `evaluator_contract_of_unintervened_sources`.

An intervention changes the `front` of the encoder (the per-segment vector before layer norm, language FiLM and the
context blocks) at the selected tokens only: everywhere else the value of the original `front` is used unchanged, so
an intervention that selects nothing, and the null intervention, are bit-identical to no intervention (the gate
`iv_parity.py` checks that on a real run). `front` is upstream of the context blocks and of the backbone: an effect
here shows that the information is necessary / sufficient AT THIS SITE, not how the backbone uses it.

Specification (JSON, schema upb-intervention/1):
  name      free label
  arms      list of encoder arms the specification is valid for (the run is refused on another arm)
  select    {"segments": [...], "match": "exact" | "ignore_length"} or {"all": true}; segments are stress-free keys;
            "ignore_length" also selects the geminate of a listed segment
  features  {feature name: value} written into the selected tokens' feature vectors (names of the arm's schema:
            schema v3 for the hybrid arms, schema v2 for the flat arm), e.g. {"mod_pharyngealized": 0}
  modifier_scale     hybrid only: factor on the selected tokens' WHOLE modifier-lane contribution (every modifier of
                     the token: on a geminate emphatic that is length as well as pharyngealisation)
  modifier_feature_scale  hybrid only: {modifier feature: factor}: factor on the gated contribution of ONE modifier
                     in the modifier lane, the feature left as it is everywhere else (the interaction term still
                     reads it). {"mod_pharyngealized": 0} is "the explicit modifier lane of this modifier removed";
                     `features` {"mod_pharyngealized": 0} is "the feature removed wherever it is read"
  interaction_scale  hybrid only: factor on the selected tokens' interaction residual
  gate               hybrid only: a number in [0, 1] replacing the selected tokens' modifier gate
  random_vector      hybrid only: {"seed": n, "norm_like_feature": NAME}: adds to the selected tokens a fixed random
                     direction, orthogonal to the modifier vector of NAME, with the norm that modifier's gated
                     contribution HAS on that token when its feature is 1, whatever the feature's actual value there
                     (so it can be added to a plain token: the control for "any perturbation of the size of the
                     modifier", next to the injection of the modifier itself)
  out_patch          second site, the encoder OUTPUT (after layer norm, language FiLM, context blocks and the final
                     normalisation): {"substitute": {segment: segment}, "positions": "target" | "neighbours",
                     "radius": r, "alpha": a}. The text is re-encoded with the substitution (e.g. zˤ -> z) and the
                     output vectors are moved towards that alternative by spherical interpolation (alpha 1 = replaced)
                     at the substituted tokens ("target") or at the tokens within r of them, the substituted ones
                     excluded ("neighbours"). The selection of out_patch is the keys of `substitute`.
  language           the language tag given to the encoder for every text (a registered language, or null), instead
                     of the row's own: for cross-language accessibility cells
`features` is applied first; the component operations act on the vector computed from the edited features.
The atomic arm has no features: it is refused (use a derived checkpoint).

usage: intervene.py SPEC.json EVALUATOR.py [evaluator arguments, must include --out, --cpe-root (explicit, also when it is the evaluator's default), --pocket-root, --phoneme-root]"""
from __future__ import annotations

import hashlib
import json
import math
import unicodedata
import os
import sys

SCHEMA = "upb-intervention/1"
HYBRID = ("hybrid_v3", "hybrid_v3_shuffled")
KEYS = {"schema", "name", "arms", "select", "features", "modifier_scale", "modifier_feature_scale", "interaction_scale", "gate", "random_vector", "out_patch", "language", "note"}
STRESS_MARKS = ("ˈ", "ˌ")
RESULT_SCHEMA = "upb-native-eval-intervened/1"
MARKER = "INTERVENED.json"


class SpecError(ValueError):
    pass


def validate(spec: dict) -> dict:
    """-> the normalised specification; SpecError on anything not understood (nothing is ignored silently)."""
    if not isinstance(spec, dict) or spec.get("schema") != SCHEMA:
        raise SpecError(f"not a {SCHEMA} specification")
    unknown = sorted(set(spec) - KEYS)
    if unknown:
        raise SpecError(f"unknown keys {unknown}")
    if not spec.get("name") or not isinstance(spec["name"], str):
        raise SpecError("name is required")
    arms = spec.get("arms")
    if not isinstance(arms, list) or not arms or any(a not in HYBRID + ("flat_v2",) for a in arms):
        raise SpecError("arms must list hybrid_v3 / hybrid_v3_shuffled / flat_v2")
    sel = spec.get("select")
    if not isinstance(sel, dict):
        raise SpecError("select is required")
    if sel.get("all") is True:
        if set(sel) != {"all"}:
            raise SpecError("select.all excludes other selectors")
        sel = {"all": True}
    else:
        segs, match = sel.get("segments"), sel.get("match", "exact")
        if set(sel) - {"segments", "match"} or not isinstance(segs, list) or any(not isinstance(s, str) or not s or any(m in s for m in STRESS_MARKS) for s in segs):
            raise SpecError("select.segments must be a list of stress-free segment keys (an empty list selects nothing: the null intervention)")
        if match not in ("exact", "ignore_length"):
            raise SpecError("select.match must be exact or ignore_length")
        segs = [unicodedata.normalize("NFC", x) for x in segs]
        if match == "ignore_length" and any("ː" in x for x in segs):
            raise SpecError("with match ignore_length list the singleton: a key with a length mark would never match its singleton")
        sel = {"segments": segs, "match": match}
    feats = spec.get("features") or {}
    if not isinstance(feats, dict) or any(not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) for v in feats.values()):
        raise SpecError("features must map feature names to finite numbers")
    out = {"schema": SCHEMA, "name": spec["name"], "arms": list(arms), "select": sel, "features": {k: float(v) for k, v in sorted(feats.items())}}
    for k in ("modifier_scale", "interaction_scale", "gate"):
        v = spec.get(k)
        if v is None:
            continue
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
            raise SpecError(f"{k} must be a finite number")
        if k == "gate" and not 0.0 <= v <= 1.0:
            raise SpecError("gate must be in [0, 1]")
        if "flat_v2" in arms:
            raise SpecError(f"{k} exists in the hybrid arms only")
        out[k] = float(v)
    mfs = spec.get("modifier_feature_scale")
    if mfs is not None:
        if "flat_v2" in arms or not isinstance(mfs, dict) or not mfs or any(not isinstance(k, str) or not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) for k, v in mfs.items()):
            raise SpecError("modifier_feature_scale must map modifier features to finite numbers and exists in the hybrid arms only")
        out["modifier_feature_scale"] = {k: float(v) for k, v in sorted(mfs.items())}
    rv = spec.get("random_vector")
    if rv is not None:
        if "flat_v2" in arms or not isinstance(rv, dict) or set(rv) != {"seed", "norm_like_feature"} or not isinstance(rv["seed"], int) \
                or isinstance(rv["seed"], bool) or not isinstance(rv["norm_like_feature"], str):
            raise SpecError("random_vector must be {seed: int, norm_like_feature: name} and exists in the hybrid arms only")
        out["random_vector"] = {"seed": rv["seed"], "norm_like_feature": rv["norm_like_feature"]}
    op = spec.get("out_patch")
    if op is not None:
        sub = op.get("substitute") if isinstance(op, dict) else None
        if not isinstance(op, dict) or set(op) - {"substitute", "positions", "radius", "alpha"} or not isinstance(sub, dict) or not sub \
                or any(not isinstance(k, str) or not isinstance(v, str) or not k or not v or k == v or "ː" in k or "ː" in v or any(m in k + v for m in STRESS_MARKS) for k, v in sub.items()):
            raise SpecError("out_patch.substitute must map segments to different segments, without length marks (the geminate of a key is substituted with it)")
        pos, radius, alpha = op.get("positions", "target"), op.get("radius", 0), op.get("alpha", 1.0)
        if pos not in ("target", "neighbours") or not isinstance(radius, int) or isinstance(radius, bool) or radius < 0 or (pos == "neighbours") != (radius > 0):
            raise SpecError("out_patch.positions is target (radius 0) or neighbours (radius >= 1)")
        if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not math.isfinite(alpha) or not 0.0 <= alpha <= 1.5:
            raise SpecError("out_patch.alpha must be in [0, 1.5]")
        out["out_patch"] = {"substitute": dict(sorted(sub.items())), "positions": pos, "radius": radius, "alpha": float(alpha)}
    if "language" in spec:
        if spec["language"] is not None and (not isinstance(spec["language"], str) or not spec["language"]):
            raise SpecError("language must be a language name or null")
        out["language"] = spec["language"]
    return out


def spec_sha(spec: dict) -> str:
    return hashlib.sha256(json.dumps(spec, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def is_null(spec: dict) -> bool:
    """True when the specification cannot change any vector (no operation, or nothing selectable)."""
    if "out_patch" in spec or "language" in spec:
        return False
    no_op = not spec["features"] and all(k not in spec for k in ("modifier_scale", "modifier_feature_scale", "interaction_scale", "gate", "random_vector"))
    return no_op or spec["select"] == {"segments": [], "match": spec["select"].get("match", "exact")}


def selected(key: str, select: dict) -> bool:
    """Is the stress-free segment key selected?"""
    if select.get("all"):
        return True
    if key in select["segments"]:
        return True
    return select["match"] == "ignore_length" and key.replace("ː", "") in select["segments"]


def token_mask(texts: list[str], segment, strip, select: dict) -> list[list[bool]]:
    """Per text, per segment token: selected or not. `segment(text)` -> tokens with `.text`; `strip(seg)` -> (marks, key)."""
    return [[selected(strip(tok.text)[1], select) for tok in segment(t)] for t in texts]


def substitute_text(text: str, substitute: dict, segment_word, strip) -> str:
    """The text with every SEGMENT whose stress-free key (length mark aside) is a key of `substitute` replaced by its
    image, stress and length kept; other segments are untouched even when they contain a key as a substring (the z of
    zˤ or d͡z is not a z). `segment_word(word)` -> segment texts of one word; `strip(segment)` -> (marks, key)."""
    words = []
    for w in str(text).split():
        out = []
        for seg in segment_word(w):
            base = strip(seg)[1].replace("ː", "")
            out.append(seg.replace(base, substitute[base], 1) if base in substitute and base in seg else seg)
        words.append("".join(out))
    return " ".join(words)


def patch_positions(target: list[bool], positions: str, radius: int) -> list[bool]:
    """Positions to patch in one text: the targets themselves, or the non-target tokens within `radius` of one."""
    if positions == "target":
        return list(target)
    hit = [i for i, t in enumerate(target) if t]
    return [not t and any(abs(i - j) <= radius for j in hit) for i, t in enumerate(target)]


def check_substitution(keys: list[str], alt_keys: list[str], substitute: dict) -> list[bool]:
    """-> per token: was it substituted. ValueError unless the alternative text has the same tokens except that every
    token whose key (length mark aside) is a key of `substitute` became its image, and no other token changed."""
    if len(keys) != len(alt_keys):
        raise ValueError(f"substitution changed the number of segments ({len(keys)} -> {len(alt_keys)})")
    out = []
    for k, a in zip(keys, alt_keys):
        base = k.replace("ː", "")
        if base in substitute:
            if a != k.replace(base, substitute[base], 1):
                raise ValueError(f"segment {k!r} became {a!r}, expected the image of {base!r}")
            out.append(True)
        else:
            if a != k:
                raise ValueError(f"segment {k!r} was changed to {a!r} by the substitution")
            out.append(False)
    return out


def feature_columns(spec: dict, index: dict) -> list[tuple[int, float]]:
    missing = sorted(set(spec["features"]) - set(index))
    if missing:
        raise SpecError(f"features not in the arm's schema: {missing}")
    return [(index[k], v) for k, v in spec["features"].items()]


def install(enc, spec: dict, log: list) -> None:
    """Make `enc` (a built UPBEncoder) apply `spec`. `log` receives one entry per featurised text."""
    import torch
    import torch.nn.functional as F
    from upbn import encoder as E
    from upbn import phonetics_v2 as v2
    from upbn import schema_v3 as v3

    if enc.arm not in spec["arms"]:
        raise SpecError(f"the specification is for {spec['arms']}, the checkpoint's encoder is {enc.arm}")
    hybrid = enc.arm in HYBRID
    named = [k for k in ("features", "modifier_feature_scale", "random_vector") if spec.get(k)]
    if enc.arm == "hybrid_v3_shuffled" and named:
        raise SpecError(f"{named} name features of the SELECTED segment, but in the shuffled arm that segment carries another segment's vector: "
                        "only whole-lane, interaction, gate, output-site and language operations are defined there")
    cols = feature_columns(spec, v3.FEATURE_INDEX if hybrid else v2.FEATURE_INDEX)
    comp = {k: spec[k] for k in ("modifier_scale", "interaction_scale", "gate") if k in spec}
    mfs_cols = []
    for name, factor in (spec.get("modifier_feature_scale") or {}).items():
        a0, b0 = v3.LANES["modifier"]
        if name not in v3.FEATURE_INDEX or not a0 <= v3.FEATURE_INDEX[name] < b0:
            raise SpecError(f"modifier_feature_scale: {name!r} is not a modifier-lane feature")
        mfs_cols.append((v3.FEATURE_INDEX[name] - a0, factor))
    front_null = not cols and not comp and not mfs_cols and "random_vector" not in spec
    featurize, front, forward = enc.featurize_texts, enc.front, enc.forward
    keys_of = lambda t: [E._strip_stress(tok.text)[1] for tok in v2.segment_utterance(t, enc.cfg.segmenter)]   # noqa: E731
    rv_dir = rv_col = None
    if "random_vector" in spec:
        name = spec["random_vector"]["norm_like_feature"]
        a0, b0 = v3.LANES["modifier"]
        if name not in v3.FEATURE_INDEX or not a0 <= v3.FEATURE_INDEX[name] < b0:
            raise SpecError(f"random_vector.norm_like_feature {name!r} is not a modifier-lane feature")
        rv_col = v3.FEATURE_INDEX[name] - a0
        gen = torch.Generator().manual_seed(int(spec["random_vector"]["seed"]))       # its own generator: the run's random stream is untouched
        m = enc.modifier.detach()[rv_col].float().cpu()
        r = torch.randn(m.shape, generator=gen)
        r = r - (r @ m) / (m @ m).clamp_min(1e-12) * m
        rv_dir = r / r.norm()                                   # moved to the encoder's device and dtype at use: the evaluator moves the encoder AFTER it is built
    if "language" in spec and spec["language"] is not None and spec["language"] not in enc.cfg.languages:
        raise SpecError(f"language {spec['language']!r} is not registered in the encoder ({enc.cfg.languages})")

    def featurize_iv(texts, languages=None, device=None, unknown_language="error"):
        if "language" in spec:
            languages = [spec["language"]] * len(texts)
        pack = featurize(texts, languages, device=device, unknown_language=unknown_language)
        pack["iv_texts"], pack["iv_languages"], pack["iv_unknown_language"] = list(texts), languages, unknown_language
        rows = token_mask(list(texts), lambda t: v2.segment_utterance(t, enc.cfg.segmenter), E._strip_stress, spec["select"])
        mask = torch.zeros_like(pack["seg_mask"])
        for b, row in enumerate(rows):
            if len(row) != int(pack["lengths"][b]):
                raise RuntimeError("segmentation of the intervention differs from the encoder's")
            for i, hit in enumerate(row):
                mask[b, i] = bool(hit)
            log.append({"text_sha256": hashlib.sha256(texts[b].encode()).hexdigest(), "segments": len(row), "selected": int(sum(row))})
        pack["iv_mask"] = mask & pack["seg_mask"]
        return pack

    def front_iv(pack):
        base = front(pack)
        mask = pack.get("iv_mask")
        if mask is None:
            raise RuntimeError("front called on a pack that did not come from the intervened featurize_texts")
        if front_null or not bool(mask.any()):
            return base
        x = pack["features"].clone()
        for col, val in cols:
            x[..., col] = torch.where(mask, torch.full_like(x[..., col], val), x[..., col])
        if not hybrid:
            new = front({**pack, "features": x})
        else:
            a, b = v3.LANES["modifier"]
            core = enc.additive(torch.cat([x[..., :a], x[..., b:]], dim=-1))
            g = torch.sigmoid(enc.mod_gate(core))
            if "gate" in comp:
                g = torch.full_like(g, comp["gate"])
            lane = g * x[..., a:b]
            if mfs_cols:
                w = torch.ones(lane.shape[-1], device=lane.device, dtype=lane.dtype)
                for col, factor in mfs_cols:
                    w[col] = factor
                lane = lane * w
            mod = enc.mod_scale * (lane @ enc.modifier)
            inter = enc.inter_out(F.gelu(enc.inter_in(x), approximate="tanh"))
            new = core + comp.get("modifier_scale", 1.0) * mod + comp.get("interaction_scale", 1.0) * inter
            if rv_dir is not None:
                size = (enc.mod_scale * g[..., rv_col:rv_col + 1] * enc.modifier[rv_col]).norm(dim=-1, keepdim=True)
                new = new + size * rv_dir.to(device=new.device, dtype=new.dtype)
        return torch.where(mask.unsqueeze(-1), new.to(base.dtype), base)

    def forward_iv(pack):
        out = forward(pack)
        op = spec.get("out_patch")
        if op is None:
            return out
        texts = pack.get("iv_texts")
        if texts is None:
            raise RuntimeError("forward called on a pack that did not come from the intervened featurize_texts")
        seg_word = lambda w: [tok.text for tok in v2.segment_utterance(w, enc.cfg.segmenter)]      # noqa: E731
        alt_texts = [substitute_text(t, op["substitute"], seg_word, E._strip_stress) for t in texts]
        pos = torch.zeros_like(pack["seg_mask"])
        for b, (t, at) in enumerate(zip(texts, alt_texts)):
            sub = check_substitution(keys_of(t), keys_of(at), op["substitute"])
            hits = patch_positions(sub, op["positions"], op["radius"])
            for i, hit in enumerate(hits):
                pos[b, i] = bool(hit)
            log.append({"text_sha256": hashlib.sha256(t.encode()).hexdigest(), "segments": len(hits), "patched": int(sum(hits)), "substituted": int(sum(sub))})
        if not bool(pos.any()):
            return out
        alt_pack = featurize(alt_texts, pack["iv_languages"], device=pack["features"].device, unknown_language=pack["iv_unknown_language"])
        alt_pack["iv_mask"] = torch.zeros_like(alt_pack["seg_mask"])                     # the alternative is encoded without front operations
        alt = forward(alt_pack)
        mixed = slerp(out, alt, op["alpha"], pos)
        return torch.where(pos.unsqueeze(-1), mixed.to(out.dtype), out)

    def slerp(x, y, a, where):
        """Spherical interpolation from x (a = 0) to y (a = 1), norms interpolated linearly. Exact at a = 0 and 1.
        Nearly parallel vectors are interpolated linearly; nearly opposite vectors have no defined path: refused
        (only the positions in `where` are checked)."""
        if a == 0.0:
            return x
        if a == 1.0:
            return y
        nx, ny = x.norm(dim=-1, keepdim=True).clamp_min(1e-6), y.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        cos = ((x / nx) * (y / ny)).sum(-1, keepdim=True).clamp(-1.0, 1.0)
        if bool((cos[where] < -0.999).any()):
            raise RuntimeError("out_patch: an output vector and its alternative are opposite; no interpolation path")
        th = torch.acos(cos)
        near = th < 1e-3
        sn = torch.sin(th).clamp_min(1e-6)
        d = torch.where(near, (1 - a) * (x / nx) + a * (y / ny), torch.sin((1 - a) * th) / sn * (x / nx) + torch.sin(a * th) / sn * (y / ny))
        return d * ((1 - a) * nx + a * ny)

    if enc.training:
        raise RuntimeError("interventions are defined for an encoder in evaluation mode")
    enc.featurize_texts, enc.front, enc.forward = featurize_iv, front_iv, forward_iv


QUARANTINE = "evaluator_output.unlabelled.json"


def quarantine(res: str, dest: str) -> None:
    """Move the evaluator's own result out of its standard name AND out of its standard schema: the kept file wraps
    the original (with its sha256) under another schema, so a tool pointed at it cannot read it as a readout. An
    unreadable result is kept byte for byte under a name that is not JSON."""
    raw = open(res, "rb").read()
    try:
        body = {"schema": "upb-quarantined-evaluator-output/1", "sha256_of_original": hashlib.sha256(raw).hexdigest(), "original": json.loads(raw.decode("utf-8"))}
    except ValueError:
        os.replace(res, dest + ".unreadable")
        return
    with open(dest + ".tmp", "w", encoding="utf-8") as f:
        json.dump(body, f, ensure_ascii=False); f.flush(); os.fsync(f.fileno())
    os.replace(dest + ".tmp", dest)
    os.remove(res)


def run_refusals(spec: dict, rest: list[str]) -> list[str]:
    """Evaluator options an intervened run cannot be read under."""
    r = []
    if "--base-text-control" in rest:
        r.append("--base-text-control generates through the parent's text path, which no intervention reaches, and its records carry no EOS trace")
    modes = [rest[i + 1] for i, a in enumerate(rest[:-1]) if a == "--lang-mode"] + [a.split("=", 1)[1] for a in rest if a.startswith("--lang-mode=")]
    if "language" in spec and len(modes) != 1:
        r.append(f"a language override needs exactly one --lang-mode (got {modes}): every mode would generate the same audio under another label")
    return r


def standard_readout_guard(directory: str) -> None:
    """For consumers of STANDARD readouts: raise if the directory was written by an intervened run."""
    names = (MARKER, "results.intervened.json", "EOS_DUMP.json", "eos_dump.json", QUARANTINE)
    found = [n for n in names if os.path.exists(os.path.join(directory, n))]
    if found:
        raise RuntimeError(f"{directory} holds an intervened or head-silenced run ({found}): not a standard readout")


def upbn_root(evaluator: str, cpe_root: str, phoneme_root: str, pocket_root: str) -> str | None:
    """The directory the evaluator will import `upbn` from. It inserts, each at the front of sys.path and in this
    order: its own directory, --cpe-root, --phoneme-root, --pocket-root; so the LAST inserted that holds the package
    wins (standard readouts: the copy next to the evaluator; revision-5 atomic readouts: the import root)."""
    for d in (pocket_root, phoneme_root, cpe_root, os.path.dirname(os.path.realpath(evaluator))):
        if os.path.isfile(os.path.join(d, "upbn", "encoder.py")):
            return os.path.abspath(d)
    return None


def _arg(argv: list[str], name: str) -> str:
    """The value of an option the launcher must agree with the evaluator on: given exactly once, as two arguments
    (argparse would take the LAST of several and accepts --name=value; neither form is accepted here)."""
    if any(a.startswith(name + "=") for a in argv) or argv.count(name) > 1:
        raise SystemExit(f"{name} must be given once, as `{name} VALUE`")
    if name not in argv or argv.index(name) + 1 >= len(argv):
        raise SystemExit(f"the evaluator arguments must include {name}")
    return argv[argv.index(name) + 1]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__, file=sys.stderr)
        return 2
    spec = validate(json.load(open(argv[0], encoding="utf-8")))
    evaluator, rest = os.path.abspath(argv[1]), argv[2:]
    out, root = _arg(rest, "--out"), os.path.abspath(_arg(rest, "--cpe-root"))
    refused = run_refusals(spec, rest)
    if refused:
        print("REFUSED: " + "; ".join(refused), file=sys.stderr)
        return 5
    if os.path.exists(out):
        print(f"{out} exists: an intervened run never reuses a directory", file=sys.stderr)
        return 6
    root = upbn_root(evaluator, root, os.path.abspath(_arg(rest, "--phoneme-root")), os.path.abspath(_arg(rest, "--pocket-root")))
    if root is None:
        print("no `upbn` package on the evaluator's import path", file=sys.stderr)
        return 4
    os.makedirs(out)
    with open(os.path.join(out, MARKER), "w", encoding="utf-8") as f:
        json.dump({"schema": "upb-intervention-marker/1", "specification": spec, "specification_sha256": spec_sha(spec)}, f, ensure_ascii=False, indent=1)
        f.flush(); os.fsync(f.fileno())
    sys.path.insert(0, root)
    import upbn.encoder as E
    if os.path.realpath(E.__file__) != os.path.realpath(os.path.join(root, "upbn", "encoder.py")):
        print(f"`upbn` was imported from {E.__file__}, the evaluator would import {root}", file=sys.stderr)
        return 4
    log, built, build = [], [], E.build_encoder

    def build_iv(cfg_json, state=None):
        if state is None:
            raise RuntimeError("the intervention is installed on an encoder built WITH its weights (the evaluator's call); build_encoder was called without a state")
        enc = build(cfg_json, state).eval()
        install(enc, spec, log)
        built.append(enc.arm)
        return enc

    E.build_encoder = build_iv
    import runpy
    sys.argv = [evaluator] + rest
    rc, crash = 0, None
    try:
        runpy.run_path(evaluator, run_name="__main__")
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    except BaseException as e:                              # any other failure: the output is still quarantined below, then the error is re-raised
        rc, crash = 1, e
    res = os.path.join(out, "results.json")
    moved = os.path.join(out, "results.intervened.json")
    by_text: dict[str, dict] = {}
    for e in log:
        row = by_text.setdefault(e["text_sha256"], {"segments": e["segments"], "selected": 0, "patched": 0, "calls": 0})
        if "selected" in e:
            row["selected"] = e["selected"]; row["calls"] += 1
        else:
            row["patched"] = e["patched"]; row["substituted"] = e["substituted"]
    evaluated = None
    if os.path.exists(res):
        try:
            evaluated = json.load(open(res, encoding="utf-8"))
        except ValueError:
            evaluated = None
    ok = rc == 0 and crash is None and len(built) == 1 and isinstance(evaluated, dict) and evaluated.get("status") == "COMPLETE"
    body = {"schema": "upb-intervention-run/1", "status": "COMPLETE" if ok else "FAILED",
            "evaluator_rc": rc, "specification": spec, "specification_sha256": spec_sha(spec), "null": is_null(spec),
            "launcher_sha256": sha256_file(os.path.abspath(__file__)), "evaluator": evaluator, "evaluator_sha256": sha256_file(evaluator),
            "encoders_built": built, "texts": by_text, "tokens_selected_total": sum(e.get("selected", 0) for e in log),
            "tokens_selected_unique_texts": sum(r["selected"] for r in by_text.values()), "featurize_calls": sum(1 for e in log if "selected" in e),
            "language_override": "language" in spec, "effective_language": spec.get("language"),
            "texts_with_patched_positions": sum(1 for r in by_text.values() if r.get("patched"))}
    def write(path, obj):
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1); f.flush(); os.fsync(f.fileno())
        os.replace(path + ".tmp", path)

    if os.path.exists(res):                              # first: no standard-named result stays in the directory, whatever happens next
        quarantine(res, os.path.join(out, QUARANTINE))  # kept as evidence, under another name AND another schema
    write(os.path.join(out, "intervention.json"), body)
    if isinstance(evaluated, dict) and ok:
        evaluated["evaluator_schema"] = evaluated.get("schema")
        evaluated["schema"] = RESULT_SCHEMA
        evaluated["intervention"] = {k: body[k] for k in ("specification", "specification_sha256", "null", "launcher_sha256", "evaluator_sha256", "texts", "language_override", "effective_language", "tokens_selected_unique_texts")}
        if "contract" in evaluated:
            evaluated["evaluator_contract_of_unintervened_sources"] = evaluated.pop("contract")
        write(moved, evaluated)
    print(json.dumps({k: body[k] for k in ("status", "evaluator_rc", "specification_sha256", "null", "encoders_built", "tokens_selected_total")}))
    if crash is not None:
        raise crash
    return rc if rc else (0 if body["status"] == "COMPLETE" else 4)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
