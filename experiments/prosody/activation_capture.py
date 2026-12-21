#!/usr/bin/env python3
"""Activation CAPTURE runner (smoke-labelled): backbone-internal activations on matched host/mod pairs.

Problem (Probe P2 / Neon Q6): the encoder output retains the base segment after modifier projection
while the downstream behaviour collapses to the base. ``activation_analysis.py`` measures geometry
over *saved* captures; nothing captured backbone-internal activations. This runner is the capture
half of that pair: on matched minimal-pair texts (host vs host+modifier) it records hooked
activations for ONE checkpoint, so ``activation_analysis.compare`` / ``contrast_alignment`` can be
run parent-vs-child over the saved ``.npz`` files. Analysis stays in ``activation_analysis.py``;
causal patching is a separate preregistered step (reusing the ``intervene.py`` marker pattern,
``experiments/r9/next/intervene.py``) and is NOT implemented here.

What is captured exactly
------------------------
Per panel pair (host row, mod row -- see ``select_pairs``), per generated AR step, row 0 (the
conditional CFG row) only:

* ``encoder_output`` -- the encoder text embedding ``t_emb`` returned by
  ``cpe.encode_texts([ipa])`` (the matrix fed into the prefix), rows = IPA segments. Captured
  directly from the loop variable, no hook.
* ``transformer.layers.<last>`` (default) -- output of the last backbone block discovered at
  runtime, newest position (``out[0, -1]``), one row per AR step. Backbone blocks were verified
  in repo code as ``flow_lm.transformer.layers[i]``
  (``upbn/objective3.py`` ``_backbone_z``: ``fl.out_norm(fl.transformer(x, ...))``;
  ``upbn/train_repa.py`` hooks ``transformer.layers[...]`` the same way). No layer name is assumed:
  names come from ``flow_lm.named_modules()`` at runtime and are listed in ``instrument.json``.
* ``z_pre_eos`` -- the guided conditioning vector ``z`` (CFG-blended when cfg != 1) that feeds
  ``flow_net`` and ``out_eos`` in the pinned loop
  (``scripts/eval_upb_native.py`` generate: ``z = z_uncond + cfg*(z_cond - z_uncond)``,
  ``out_eos(z)``), one row per AR step. ``z_cond`` (row 0, pre-blend) is available on request.
* ``flow_net`` family at FLOW timesteps -- see below.

Flow timesteps ``t`` -- precise meaning in this implementation
---------------------------------------------------------------
The backbone/encoder/``z`` above are computed BEFORE ``flow_net`` and do not depend on flow
time ``t`` at all, so they are stored ONCE per condition at the sentinel ``@t0.00`` (pre-flow).
Only ``flow_net`` internals depend on ``t``. ``flow_net``'s call signature is verified in repo
code: ``flow_net(z, s, t, x)`` with training calls ``flow_net(z_sel, t, t, x_t)``,
``x_t = t*target + (1-t)*noise`` (``upbn/objective3.py`` ``flow_diag_frames``). The decode
helpers themselves (``lsd_decode`` / ``ot_decode`` / ...) live in the external ``pocket_tts``
package and are NOT in this repo; the pinned evaluator always generates with ``n_steps=1``
(``scripts/eval_upb_native.py``: ``n_steps=1`` in the serving load and the effective config), so
the real decode exposes a single ``flow_net`` call per frame whose ``(s, t)`` this runner cannot
verify from repo code. Therefore:

* REAL phase: hooks on matched ``flow_net`` submodules fire during the actual decode; the
  ``flow_net`` pre-hook parses the realised ``t`` argument. Captures are keyed by that realised
  ``t`` (``@t-1.00`` if unparseable). With ``n_steps=1`` expect a single realised ``t`` per frame.
* PROBE phase (the ``--timesteps`` grid, default ``0.1,0.5,0.9``): after each frame's real
  decode, ``flow_net(z, t, t, x_t)`` is evaluated once per requested ``t`` with
  ``x_t = t*latent + (1-t)*noise`` along the path actually traversed this frame (``latent`` =
  the frame's decoded latent, ``noise`` = the exact draw the decode consumed). This mirrors the
  training-form call above. The probe output is discarded, draws no RNG, and cannot affect
  generation; it is an OBSERVATIONAL probe of ``flow_net`` response at ``t``, not a generation
  step boundary. Backbone activations are NOT re-captured per ``t`` (they are ``t``-independent;
  identical copies under several ``t`` keys would be misleading).

If a real-phase and probe-phase capture collide on ``(layer, t)``, the probe capture is written
under ``<layer>@t<tt>`` and the real one under ``<layer>_real@t<tt>``.

Attention routing (Neon F7 / SUPERVISED_TRACK section 27 D3)
------------------------------------------------------------
True attention weights ARE hookable from repo-visible code, so no substitute (output-norm
proxy) is needed. Three in-repo tools wrap scaled-dot-product attention and recompute
softmax(q.k) side-band without changing its output: ``scripts/audit_generated_text_attention.py``
(wraps ``torch.nn.functional.scaled_dot_product_attention``, recomputes probabilities, gates on
single-query decode steps, groups events by ``len(flow_lm.transformer.layers)`` per frame),
``scripts/guided_per_head_attention.py`` (same wrap, per-head weights), and
``experiments/r9/eos/eos_factorial_gen.py`` ``install_attention_capture`` (wraps the pocket
attention module's ``F`` namespace; newest-query weights via ``q[0,:,-1:] @ k[0].T`` with the
call's mask). This runner follows the eos_factorial form -- the one proven in this same
evaluator loop -- with the audit script's torch-functional wrap as fallback, and records in
``instrument.json`` (``routing_status`` / ``routing_events`` / ``routing_errors``) which wrap
was actually installed and whether it saw any calls. Conditioning is prefix self-attention:
the layout is ``[bos_before_voice, voice, text, bos, audio...]``
(``upbn/train.py`` ``assemble``; header of ``upbn/objective3.py``), right-aligned by the
evaluator, so text segment ``j`` sits at absolute sequence position
``n_bos_before_voice + n_voice + j`` and the target position is that offset plus
``target_seg_idx`` (first host/mod-differing IPA segment; last segment if the IPAs are
identical). Per backbone layer (SDPA call order within each ``transformer`` call, mapped to
``transformer.layers.<k>`` only when the call count matches the discovered block count --
otherwise ``attn_call_<k>`` and the mismatch is recorded) and per AR frame, the head-mean
newest-query weight row over absolute positions ``0..P-1`` is summarised into six columns
``ROUTING_COLUMNS``: ``cursor_com`` (centre of mass, sum(i*w_i)/sum(w_i)), ``entropy``
(-sum p ln p), ``final_mass`` (mass on the last attended position ``P-1``),
``target_mass`` (mass on the target position), ``target_value_norm`` (mean over heads of
||v[head, target]||_2 -- ``v`` is an argument of the wrapped call), ``n_positions`` (= P).
Only summaries are stored, never full weights. The pure helpers (``cursor_com``, ``entropy``,
``final_mass``, ``target_mass``, ``target_value_norm``, ``head_mean_weights``,
``routing_row``/``summarize_routing``) are shape-validated and unit-tested with hand-computed
fixtures. How section 26/27 analyses consume the signatures (diagnostic readings, not causal
verdicts): cursor-STALL = ``cursor_com`` plateaus (or ``final_mass`` stays high) while frames
advance -- attention parked without progress; cursor-SKIP = ``cursor_com`` jumps over the
target span with ``target_mass`` never peaking in-window -- the target was stepped past;
clean-PARK = ``cursor_com`` advances steadily through the text span, ``target_mass`` peaks
while the cursor is at the target, and ``final_mass`` rises only late. UNVERIFIED until the
worker smoke: that the deployed ``pocket_tts`` routes attention through ``att_mod.F`` (or the
torch functional) attribute lookup, that q/k/v are 4-D ``[batch, heads, positions, dim]`` as
every in-repo wrapper assumes, that there is exactly one SDPA call per transformer block, and
the deployed head count (read from q at runtime, never assumed -- the default-16 fallback in
``guided_per_head_attention.py`` is that script's guess, not copied here). If the wrap sees
zero events the instrument says so; routing keys are then simply absent and the activation
captures stand on their own.

Single-row mode (``--mode single``)
-----------------------------------
Pair mode needs a matched host/mod partner. Sections 26/27 D3 also capture single PV items --
failing cap items vs clean controls with no partner -- so ``--mode single`` captures panel
rows unpaired: ``--items`` names row filenames (pair bases are refused as unknown filenames),
or every panel row is taken in panel order, truncated by ``--limit N`` (single mode only;
``--limit`` with ``--mode pair`` is a CLI error, and the factory refuses pairs +
single_rows together). Generation, parity handling, hooks, flow probes and routing are
identical to pair mode; each row is written immediately as
``<filename>__capture_single.npz`` with keys ``<layer>@t<tt>__single`` and
``<layer>@attn__single`` and ``tokens_hash`` = sha256 over ``"single\\n"`` + the row's own IPA
segments (``single_tokens_hash``) -- identical for the same row in any checkpoint, so
cross-checkpoint comparison via ``activation_analysis.compare`` /
``assert_capture_alignment`` works unchanged. The routing target segment is the row's last
IPA segment (``single_target_index``; no partner exists to define a differing segment).
Per-row status (written / refused_file_exists) is recorded in ``capture_failures.jsonl`` and
in ``instrument.json`` (``single_files``). What single-row captures can and cannot support:
NO contrast-delta alignment (``contrast_alignment`` needs host+mod in one capture) and no
host/mod causal reading; they DO support per-checkpoint layer-activation and
routing-cursor/entropy/final-mass/target-mass comparisons for the same row across
checkpoints -- the PV500 cap-vs-control D3 use: capture the failing cap item and its clean
control as separate single rows, then compare cursor stall/skip/park signatures checkpoint
by checkpoint.

npz schema (one file per pair: ``<base>__capture.npz``; single mode: one file per row)
-------------------------------------------------------
``{<layer>@t<tt>__host | <layer>@t<tt>__mod: float32 (tokens, dim) matrix, tokens_hash: str}``
where ``<tt>`` is ``%.2f``. ``tokens_hash`` is the sha256 over the ordered pair of IPA segment
lists (host segments, then mod segments; ``tokens_hash(host_tokens, mod_tokens)``) -- identical
across checkpoints run on the same panel (the ``activation_analysis`` alignment convention), while
generated-frame count differences across checkpoints surface as per-layer ``shape_mismatch``
there. Layers whose host/mod token counts differ (e.g. different generated lengths) are skipped
for that pair and recorded in ``capture_failures.jsonl``; a pair with no aligned layer writes no
``.npz`` and is recorded there instead. Analysis entry points:
``activation_analysis.load_capture`` reads these files unchanged (covered by tests).

Pair selection (``select_pairs``) uses only conventions that exist in real manifests:
``pair_id`` + ``challenge.partner_filename`` (``experiments/prosody/challenge_generator.py``),
``intervention`` + ``original_filename`` with ``kind: base|single_segment``
(``experiments/build_upb_controllability_manifest.py``, filenames ``__base`` /
``__replace_<old>_with_<new>``), and the bare filename suffix convention ``__base`` / ``__replace*``
(``tests/test_eval_upb_native_contract.py``). Host/mod labelling: intervention kind, resp. suffix,
resp. sorted filename for ``pair_id`` (a labelling convention, applied identically to every
checkpoint so contrast signs stay comparable). Pairs must match on language, IPA segment count,
boundary metadata (when present), speaker/prompt (when present on both; missing prompt is flagged
``prompt_unverified``, never silently assumed matched). Anything else fails closed.

Limits
------
* OBSERVATIONAL ONLY. Captures show where host/mod activations differ; they prove nothing causal.
  Patching (substituting activations and re-generating) is a separate preregistered tool reusing
  the ``intervene.py`` marker pattern; it is not in this file.
* Row 0 (conditional) only; the CFG unconditional row is not captured.
* Generic hook extraction takes ``out[0, -1]`` (3-D) / ``out[0]`` (2-D): correct for transformer
  blocks in this loop, a documented approximation for arbitrary user-matched modules.
* GPU PATH IS SMOKE-VALIDATED ONLY. This file was developed and pure-tested on the development
  machine; no GPU/worker execution has run it. The coordinator runs ONE smoke entry first and
  reads its output files (exit code 0 is not a pass). In particular the realised-``t`` parsing,
  ``flow_net`` submodule names and probe-call argument types depend on the external ``pocket_tts``
  package as deployed on the worker and must be confirmed from ``instrument.json`` /
  ``capture_failures.jsonl`` of that smoke.

usage: activation_capture.py --checkpoint CKPT --panel PANEL.jsonl --out-dir DIR
       --model-dir DIR --pocket-root DIR --phoneme-root DIR
       [--items ITEMS.json|inline] [--mode pair|single] [--limit N] [--timesteps 0.1,0.5,0.9] [--layers PATTERN ...]
       [--evaluator ...] [--cpe-root DIR] [--cfg 2.0] [--seed 11] [--weights raw|ema] ...
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
try:
    from experiments.r9.eos import eos_factorial_gen as _eos_factorial

    CAPTURE = _eos_factorial.CAPTURE
except Exception:  # standalone deployed copy without the repo layout: prompt capture stays local
    CAPTURE = {"on": None, "prompt": None}

try:
    import numpy as np
except Exception:  # numpy is optional at import time (activation_analysis style)
    np = None

SCHEMA = "upb-activation-capture/1"
CONDITIONS = ("host", "mod")                       # pair-mode conditions
VALID_CONDITIONS = CONDITIONS + ("single",)        # + single-row mode condition
PRE_FLOW_T = 0.0        # sentinel tt for pre-flow (t-independent) captures
UNKNOWN_T = -1.0        # sentinel tt when the realised flow t could not be parsed
CAPTURE_CFG_SENTINEL = 9101.0
PSEUDO_LAYERS = ("encoder_output", "z_pre_eos", "z_cond")
ROUTING_COLUMNS = ("cursor_com", "entropy", "final_mass", "target_mass",
                   "target_value_norm", "n_positions")
TOKENS_HASH_KEYS = ("tokens_hash", "tokens_sha256", "tokens_digest")  # mirror activation_analysis

FIELD_DESCRIPTIONS = {
    "<layer>@t<tt>__<condition>": "float32 (tokens, dim) activations; tt=%.2f flow t "
                                  "(0.00 = pre-flow t-independent; -1.00 = realised t unparseable); "
                                  "condition host|mod",
    "tokens_hash": "sha256 over ordered (host IPA segments, mod IPA segments); identical across "
                   "checkpoints on the same panel",
    "encoder_output": "cpe.encode_texts text embedding rows (IPA segments), pre-flow",
    "z_pre_eos": "guided conditioning z fed to flow_net/out_eos, one row per AR step, pre-flow",
    "z_cond": "conditional-row z before CFG blend (only when requested via --layers), pre-flow",
    "flow_net (probe)": "flow_net output/internal activations at requested --timesteps along the "
                        "generated noise->latent path; observational probe, output discarded",
    "flow_net (real)": "activations during the actual decode at the realised (s, t); with "
                       "n_steps=1 a single call per frame",
    "<layer>@attn__<condition>": "float32 (frames, 6) attention-routing summaries, columns "
                                "ROUTING_COLUMNS = [cursor_com, entropy, final_mass, target_mass, "
                                "target_value_norm, n_positions]; head-mean newest-query weights, "
                                "pre-flow (see module docstring 'Attention routing')",
    "target_seg_idx": "first IPA segment index where host/mod differ (last segment if identical); "
                      "target sequence position = n_bos_before_voice + n_voice + target_seg_idx",
    "mode": "pair (default) | single; --limit is single-mode only",
    "<layer>@t<tt>__single / <layer>@attn__single": "single-row captures: same matrices as pair "
                      "mode under the single condition; tokens_hash = single_tokens_hash(row)",
    "single_target_idx": "single-mode routing target segment = last IPA segment index",
}


def _require_np() -> None:
    if np is None:
        raise ImportError("activation_capture requires numpy for capture I/O; "
                          "the module imports without it but no capture can be written")


# ----------------------------------------------------------------------------- pure helpers

def parse_timesteps(spec) -> tuple:
    """Validate a --timesteps value (comma string or sequence) -> sorted tuple of floats (pure).

    Each t must be finite and in [0, 1] (the -1 UNKNOWN_T sentinel is reserved and refused),
    with no duplicates and no two values rounding to the same %.2f key fragment."""
    if isinstance(spec, (str, bytes)):
        parts = [x.strip() for x in str(spec).split(",") if x.strip()]
        values = []
        for p in parts:
            try:
                values.append(float(p))
            except ValueError as exc:
                raise ValueError(f"timestep {p!r} is not a number") from exc
    elif isinstance(spec, (list, tuple)):
        values = list(spec)
    else:
        raise ValueError(f"timesteps must be a comma string or a sequence, got {type(spec).__name__}")
    if not values:
        raise ValueError("no timesteps given")
    out = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"timestep {v!r} is not a number")
        f = float(v)
        if not math.isfinite(f) or f < 0.0 or f > 1.0:
            raise ValueError(f"timestep {f!r} must be finite and in [0, 1] "
                             f"({UNKNOWN_T} is the reserved unknown-t sentinel)")
        out.append(f)
    if len(set(out)) != len(out):
        raise ValueError(f"duplicate timesteps in {out}")
    keys = [f"{f:.2f}" for f in out]
    if len(set(keys)) != len(keys):
        raise ValueError(f"timesteps {out} collide under the %.2f capture-key format {keys}")
    return tuple(sorted(out))


def validate_layer_patterns(patterns) -> tuple:
    """Validate --layers patterns (None / one string / sequence of fnmatch strings) (pure)."""
    if patterns is None:
        return ()
    if isinstance(patterns, (str, bytes)):
        patterns = [patterns]
    pats = list(patterns)
    if any(not isinstance(p, str) or not p.strip() for p in pats):
        raise ValueError("layer patterns must be non-empty fnmatch strings")
    pats = [p.strip() for p in pats]
    if len(set(pats)) != len(pats):
        raise ValueError(f"duplicate layer patterns in {pats}")
    return tuple(pats)


def capture_key(layer, t, condition) -> str:
    """Canonical capture key ``<layer>@t<tt>__<condition>`` (pure).

    ``layer`` must not contain ``@`` or ``__`` (they are key delimiters); ``condition`` must be
    ``host``, ``mod`` or ``single`` (single-row mode); ``t`` must be finite, ``UNKNOWN_T`` (-1)
    or in [0, 1]."""
    if not isinstance(layer, str) or not layer or "@" in layer or "__" in layer:
        raise ValueError(f"layer name {layer!r} must be a non-empty string without '@' or '__'")
    if condition not in VALID_CONDITIONS:
        raise ValueError(f"condition must be one of {VALID_CONDITIONS}, got {condition!r}")
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(float(t)):
        raise ValueError(f"t must be a finite number, got {t!r}")
    f = float(t)
    if f != UNKNOWN_T and not (0.0 <= f <= 1.0):
        raise ValueError(f"t must be UNKNOWN_T ({UNKNOWN_T}) or in [0, 1], got {f!r}")
    return f"{layer}@t{f:.2f}__{condition}"


def parse_capture_key(key) -> tuple:
    """Inverse of ``capture_key`` -> (layer, t_float, condition) (pure)."""
    if not isinstance(key, str) or "@t" not in key or "__" not in key:
        raise ValueError(f"capture key {key!r} does not match <layer>@t<tt>__<condition>")
    layer, rest = key.split("@t", 1)
    tt, condition = rest.rsplit("__", 1)
    if condition not in VALID_CONDITIONS:
        raise ValueError(f"capture key {key!r}: condition {condition!r} not in {VALID_CONDITIONS}")
    try:
        t = float(tt)
    except ValueError as exc:
        raise ValueError(f"capture key {key!r}: tt {tt!r} is not a number") from exc
    capture_key(layer, t, condition)  # re-validate layer/t shape
    return layer, t, condition


def tokens_hash(host_tokens, mod_tokens) -> str:
    """sha256 over the ordered (host, mod) token sequences (pure).

    Order-sensitive by design: swapping host/mod changes the hash, so a flipped labelling across
    checkpoints is caught as an alignment mismatch instead of silently comparing sign-flipped
    contrast deltas."""
    def _check(seq, label):
        if isinstance(seq, (str, bytes)) or not isinstance(seq, (list, tuple)) or not seq:
            raise ValueError(f"{label} tokens must be a non-empty sequence of strings")
        if any(not isinstance(x, str) or not x for x in seq):
            raise ValueError(f"{label} tokens must be non-empty strings")
        return list(seq)

    h = _check(host_tokens, "host")
    m = _check(mod_tokens, "mod")
    payload = "\n".join(h) + "\n--mod--\n" + "\n".join(m)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def pair_tokens_hash(host_row: dict, mod_row: dict) -> str:
    """``tokens_hash`` over the pair rows' IPA segment lists (``ipa.split()``) (pure)."""
    return tokens_hash(str(host_row["ipa"]).split(), str(mod_row["ipa"]).split())


def cpe_symbols(cpe, ipa) -> list:
    """CPE symbol list for one IPA string under the live encoder config.

    Anchored prefill geometry (Track C v2) lives in CPE symbol coordinates:
    the encoder segments each whitespace word into phonetic symbols
    (``upbn.encoder._segment_tokens`` over ``phonetics_v2.normalize_ipa``),
    so symbol indices -- not ``ipa.split()`` word indices -- address prefill
    positions. Raises ValueError on any unavailability; callers fail closed."""
    try:
        from upbn import encoder as _enc
        from upbn import phonetics_v2 as _v2
    except Exception as exc:
        raise ValueError(f"upbn encoder unavailable for CPE segmentation: {exc}") from exc
    cfg_obj = getattr(cpe, "cfg", None)
    seg_cfg = getattr(cfg_obj, "segmenter", None)
    if seg_cfg is None:
        raise ValueError("encoder config has no segmenter; cannot segment CPE symbols")
    text = str(ipa)
    # Deployed-rev path first: phonetics_v2.segment_utterance (used by the
    # pinned evaluator's deployed featurize_texts); the newer
    # encoder._segment_tokens wrapper yields identical symbol texts via the
    # shared segment_word segmentation.
    seg_utt = getattr(_v2, "segment_utterance", None)
    if callable(seg_utt):
        toks = seg_utt(text, seg_cfg)
        return [str(getattr(t, "text", t)) for t in toks]
    seg_tokens = getattr(_enc, "_segment_tokens", None)
    if callable(seg_tokens):
        pb = bool(getattr(cfg_obj, "phonetic_word_boundaries", False))
        toks = seg_tokens(_v2.normalize_ipa(text, seg_cfg), seg_cfg, pb)
        return [str(getattr(t, "text", t)) for t in toks]
    raise ValueError("encoder exposes no CPE segmentation entry point")


def pair_write_skip_reason(phase, a_rows, b_rows):
    """Pure pair-writer skip decision (Track C v2 F2): prefill sequence matrices
    legitimately differ in row count between host/mod (insertion pairs), and
    their per-side geometry was already asserted at harvest, so they are never
    skipped for count mismatch. Legacy phases keep the equality rule.
    Returns a skip-reason string, or None to write both sides."""
    if phase == "prefill":
        return None
    if a_rows != b_rows:
        return f"host/mod token counts differ: {a_rows} vs {b_rows}"
    return None


def _pair_problems(host: dict, mod: dict) -> list:
    """Matched-pair refusal reasons between two candidate rows (pure; empty list = matched)."""
    problems = []
    for label, row in (("host", host), ("mod", mod)):
        if not isinstance(row.get("ipa"), str) or not str(row["ipa"]).strip():
            problems.append(f"{label} {row.get('filename')!r} has no non-empty ipa")
    if problems:
        return problems
    if len(str(host["ipa"]).split()) != len(str(mod["ipa"]).split()):
        problems.append(f"IPA segment count mismatch: host {str(host['ipa']).split()} "
                        f"vs mod {str(mod['ipa']).split()}")
    for field in ("language",):
        if not host.get(field) or not mod.get(field):
            problems.append(f"{field} missing on host or mod (evaluator contract needs it on both)")
        elif str(host[field]) != str(mod[field]):
            problems.append(f"{field} mismatch: {host[field]!r} vs {mod[field]!r}")
    for field in ("speaker", "prompt_audio", "boundary_events", "boundary_known"):
        in_h, in_m = field in host, field in mod
        if in_h != in_m:
            problems.append(f"{field} present on one side only (typed/matched mismatch)")
        elif in_h and host.get(field) != mod.get(field):
            problems.append(f"{field} mismatch: {host.get(field)!r} vs {mod.get(field)!r}")
    return problems


def select_pairs(rows) -> tuple:
    """Group panel rows into matched (host, mod) pairs -> (pairs, unpaired_filenames) (pure).

    Conventions (in precedence order; a row consumed by an earlier convention is unavailable to
    later ones): (1) top-level ``pair_id`` with optional symmetric
    ``challenge.partner_filename``; (2) ``intervention`` dict + ``original_filename`` with
    ``intervention.kind == "base"`` marking the host; (3) filename suffixes ``__base`` (host) /
    ``__replace*`` (mod). Each pair is validated by ``_pair_problems``; groups with != 1 host or
    != 1 mod (but > 1 row involved) are refused. Single-row groups are reported as unpaired.
    Each pair dict: {base, source, host, mod, prompt_unverified}."""
    rows = list(rows)
    seen = set()
    for row in rows:
        fn = row.get("filename") if isinstance(row, dict) else None
        if not isinstance(fn, str) or not fn:
            raise ValueError("every panel row needs a non-empty filename")
        if fn in seen:
            raise ValueError(f"duplicate panel filename {fn!r}")
        seen.add(fn)

    available = {r["filename"]: r for r in rows}
    pairs: list[dict] = []

    def _emit(base, source, host, mod):
        problems = _pair_problems(host, mod)
        if problems:
            raise ValueError(f"pair {base!r} ({source}) is not matched: {problems}")
        pairs.append({"base": str(base), "source": source, "host": host, "mod": mod,
                      "prompt_unverified": not (host.get("prompt_audio") and mod.get("prompt_audio"))})

    def _groups(keyfn):
        groups: dict = {}
        for fn, row in list(available.items()):
            key = keyfn(row)
            if key is not None:
                groups.setdefault(key, []).append(row)
        return groups

    # (1) pair_id (challenge_generator panels)
    for pid, members in sorted(_groups(lambda r: str(r["pair_id"]) if r.get("pair_id") else None).items()):
        if len(members) == 1:
            continue  # unpaired (reported at the end)
        if len(members) != 2:
            raise ValueError(f"pair_id {pid!r} has {len(members)} rows, expected exactly 2")
        a, b = members
        for x, y in ((a, b), (b, a)):
            ch = x.get("challenge") if isinstance(x.get("challenge"), dict) else {}
            partner = ch.get("partner_filename")
            if partner is not None and partner != y["filename"]:
                raise ValueError(f"pair_id {pid!r}: asymmetric partner_filename "
                                 f"({x['filename']!r} -> {partner!r}, expected {y['filename']!r})")
        host, mod = sorted(members, key=lambda r: r["filename"])
        _emit(pid, "pair_id", host, mod)
        for m in members:
            available.pop(m["filename"], None)

    # (2) intervention + original_filename (controllability manifests)
    def _iv_key(row):
        iv = row.get("intervention")
        if isinstance(iv, dict) and row.get("original_filename"):
            return str(row["original_filename"])
        return None

    for base, members in sorted(_groups(_iv_key).items()):
        if len(members) == 1:
            continue
        hosts = [m for m in members if (m.get("intervention") or {}).get("kind") == "base"]
        mods = [m for m in members if (m.get("intervention") or {}).get("kind") != "base"]
        if len(hosts) != 1 or len(mods) != 1 or len(members) != 2:
            raise ValueError(f"intervention group {base!r} has {len(hosts)} base / {len(mods)} edited "
                             f"rows out of {len(members)}, expected exactly 1 + 1")
        _emit(base, "intervention", hosts[0], mods[0])
        for m in members:
            available.pop(m["filename"], None)

    # (3) filename suffixes __base / __replace*
    def _suffix(row):
        fn = row["filename"]
        if fn.endswith("__base"):
            return ("host", fn[:-len("__base")])
        if "__replace" in fn:
            return ("mod", fn.split("__replace", 1)[0])
        return None

    suffix_groups: dict = {}
    for fn, row in list(available.items()):
        s = _suffix(row)
        if s is not None:
            suffix_groups.setdefault(s[1], []).append((s[0], row))
    for base, members in sorted(suffix_groups.items()):
        if len(members) == 1:
            continue
        hosts = [r for k, r in members if k == "host"]
        mods = [r for k, r in members if k == "mod"]
        if len(hosts) != 1 or len(mods) != 1 or len(members) != 2:
            raise ValueError(f"filename-suffix group {base!r} has {len(hosts)} __base / {len(mods)} "
                             f"__replace rows out of {len(members)}, expected exactly 1 + 1")
        _emit(base, "filename_suffix", hosts[0], mods[0])
        for _k, r in members:
            available.pop(r["filename"], None)

    pairs.sort(key=lambda p: p["base"])
    return pairs, sorted(available)


def load_items(value) -> list:
    """--items: a JSON file path, or an inline JSON list, of filenames or pair bases (pure)."""
    text = str(value).strip()
    data = json.loads(text) if text[:1] in ("[", "{") else json.loads(Path(text).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("items")
    if not isinstance(data, list) or not all(isinstance(x, str) and x for x in data):
        raise ValueError("--items must be a JSON list of non-empty strings")
    return list(data)


def select_pairs_for_items(pairs, items) -> list:
    """Restrict pairs to those named by --items (filename of either side, or pair base) (pure)."""
    if items is None:
        return list(pairs)
    if len(set(items)) != len(items):
        raise ValueError(f"duplicate entries in --items: {items}")
    wanted_bases = set()
    for it in items:
        matches = [p for p in pairs if it == p["base"]
                   or it in (p["host"]["filename"], p["mod"]["filename"])]
        if not matches:
            raise ValueError(f"--items entry {it!r} matches no pair (neither a pair base nor a "
                             f"host/mod filename); known bases: {[p['base'] for p in pairs]}")
        wanted_bases.update(p["base"] for p in matches)
    return [p for p in pairs if p["base"] in wanted_bases]


def _row_segments(row, label="single row"):
    if not isinstance(row, dict):
        raise ValueError(f"{label} must be a panel-row dict")
    ipa = row.get("ipa")
    if not isinstance(ipa, str) or not ipa.strip():
        raise ValueError(f"{label} {row.get('filename')!r} needs a non-empty ipa")
    return ipa.split()


def single_tokens_hash(row) -> str:
    """Tokens hash for a single-row capture: sha256 over ``"single\\n"`` + the row's own IPA
    segments (pure). The same row yields the identical hash in every checkpoint, which is what
    cross-checkpoint alignment keys on; the ``single`` prefix keeps it disjoint from pair-mode
    hashes over the same segment list."""
    toks = _row_segments(row)
    return hashlib.sha256(("single\n" + "\n".join(toks)).encode("utf-8")).hexdigest()


def single_target_index(row) -> int:
    """Routing target segment for single-row mode: the row's last IPA segment index (pure).

    There is no contrast partner to define a differing segment; the final text segment is the
    documented target (its mass column complements final_mass, which tracks the growing last
    attended position)."""
    return len(_row_segments(row)) - 1


def select_single_rows(rows, items=None, limit=None) -> list:
    """Validate + select panel rows for single-row mode -> rows in selection order (pure).

    Every row needs a unique non-empty ``filename``, a non-empty ``ipa`` and a ``language``
    (the evaluator contract reads it). ``items`` (filenames; pair bases are refused as unknown
    filenames) preserves --items order; ``limit`` (int >= 1) truncates the selection. An empty
    selection refuses."""
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError(f"--limit must be an int >= 1, got {limit!r}")
    rows = list(rows)
    by_filename = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("every panel row must be a dict")
        fn = row.get("filename")
        if not isinstance(fn, str) or not fn:
            raise ValueError("every panel row needs a non-empty filename")
        if fn in by_filename:
            raise ValueError(f"duplicate panel filename {fn!r}")
        _row_segments(row, label="single-mode row")
        if not row.get("language"):
            raise ValueError(f"single-mode row {fn!r} needs a language (evaluator contract)")
        by_filename[fn] = row
    if items is None:
        selected = list(rows)
    else:
        if len(set(items)) != len(items):
            raise ValueError(f"duplicate entries in --items: {items}")
        missing = [x for x in items if x not in by_filename]
        if missing:
            raise ValueError(f"--items entries are not panel filenames (single mode takes "
                             f"filenames, not pair bases): {missing}")
        selected = [by_filename[x] for x in items]
    if limit is not None:
        selected = selected[:limit]
    if not selected:
        raise ValueError("no rows selected for single mode")
    return selected


def resolve_layer_patterns(flow_names, cpe_names, patterns, *, has_flow_net: bool) -> list:
    """Resolve --layers patterns against modules DISCOVERED at runtime -> sorted labels (pure).

    Candidates: pseudo-layers ``encoder_output`` / ``z_pre_eos`` / ``z_cond`` (captured directly,
    no hook), ``flow_net`` when the attribute exists, every ``flow_lm.named_modules()`` name, and
    every ``cpe.named_modules()`` name prefixed ``encoder.``. Default (no patterns): pseudo
    ``encoder_output`` + ``z_pre_eos``, the LAST ``transformer.layers.<N>``, and ``flow_net``;
    fail closed (listing the discovered names) when the last backbone block or ``flow_net`` is
    not discoverable. Explicit patterns must each match >= 1 candidate, and the resolved set must
    be non-empty -- otherwise ValueError listing all candidates."""
    patterns = validate_layer_patterns(patterns)
    flow_names = [str(x) for x in flow_names]
    cpe_names = [str(x) for x in cpe_names]
    candidates = list(PSEUDO_LAYERS)
    if has_flow_net:
        candidates.append("flow_net")
    candidates += flow_names
    candidates += [f"encoder.{n}" for n in cpe_names if n]
    listing = ", ".join(sorted(set(candidates)))

    def _last_block(names):
        best = None
        for n in names:
            parts = n.split(".")
            if len(parts) >= 3 and parts[0] == "transformer" and parts[1] == "layers" and parts[2].isdigit():
                # the block module itself is transformer.layers.<N>; deeper names share the prefix
                cand = ".".join(parts[:3])
                if best is None or int(parts[2]) > int(best.split(".")[2]):
                    best = cand
        return best

    if not patterns:
        resolved = ["encoder_output", "z_pre_eos"]
        last = _last_block(flow_names)
        if last is None:
            raise ValueError("default layer set needs the last backbone block "
                             f"(transformer.layers.<N>) but none was discovered; discovered: {listing}")
        resolved.append(last)
        if not has_flow_net:
            raise ValueError("default layer set needs flow_net but the model has no flow_net "
                             f"attribute; discovered: {listing}")
        resolved.append("flow_net")
        return sorted(set(resolved))

    resolved = set()
    for pat in patterns:
        hits = [c for c in candidates if fnmatch.fnmatchcase(c, pat)]
        if not hits:
            raise ValueError(f"layer pattern {pat!r} matched no discovered module; "
                             f"discovered: {listing}")
        resolved.update(hits)
    if not resolved:
        raise ValueError(f"layer patterns {list(patterns)} resolved to nothing; discovered: {listing}")
    return sorted(resolved)


def write_capture(path, matrices: dict, tokens_hash_value: str, extra_arrays: dict | None = None) -> None:
    """Write one capture .npz {<layer>@t<tt>__<condition> / <layer>@attn__<condition>: float32
    matrix, tokens_hash} (pure+numpy).

    Fail closed: every key must parse via ``validate_capture_key``; every matrix must be 2-D,
    finite, >= 1 token x >= 1 dim; an existing output file is refused (never overwritten)."""
    _require_np()
    path = Path(path)
    if not isinstance(tokens_hash_value, str) or not tokens_hash_value:
        raise ValueError("tokens_hash must be a non-empty string")
    if not matrices:
        raise ValueError("capture has no matrices")
    payload = {}
    for key, mat in matrices.items():
        validate_capture_key(key)
        arr = np.asarray(mat)
        if arr.dtype.kind not in "fibu":
            raise ValueError(f"{key}: dtype {arr.dtype} is not a real numeric dtype")
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
            raise ValueError(f"{key}: must be 2-D (tokens, dim) with >= 1 token/dim, got {list(arr.shape)}")
        out = np.array(arr, dtype=np.float32, copy=True)
        if not np.all(np.isfinite(out)):
            raise ValueError(f"{key}: non-finite values are refused")
        payload[key] = out
    if extra_arrays:
        for key, arr in extra_arrays.items():
            if key in payload or key == "tokens_hash":
                raise ValueError(f"extra array key {key!r} collides with a matrix key")
            a = np.asarray(arr)
            if a.dtype.kind == "f" and bool(np.all(a == np.round(a))):
                a = a.astype(np.int64)  # device-derived scalar lengths arrive as float
            if a.dtype.kind not in "fiubUS":
                raise ValueError(f"extra {key}: unsupported dtype {a.dtype}")
            payload[key] = a
    payload["tokens_hash"] = np.asarray(tokens_hash_value)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing capture: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    try:
        np.savez_compressed(tmp, **payload)
        tmp.replace(path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _stored_tokens_hash(capture) -> str | None:
    """Stored tokens-identity string of a capture mapping (mirrors activation_analysis)."""
    _require_np()
    for key in TOKENS_HASH_KEYS:
        if key not in capture:
            continue
        arr = np.asarray(capture[key])
        if arr.ndim == 0:
            value = arr.item()
        elif arr.size == 1:
            value = arr.reshape(-1)[0]
        else:
            continue
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        return str(value)
    return None


def assert_capture_alignment(cap_a, cap_b) -> dict:
    """Assert two captures (mappings name->array) are token-aligned for cross-checkpoint analysis.

    Requires a stored tokens hash on BOTH sides and equality, plus equal token counts on every
    common 2-D matrix key. Returns {tokens_hash, n_common_layers, checked_keys} (pure+numpy)."""
    _require_np()
    hash_a, hash_b = _stored_tokens_hash(cap_a), _stored_tokens_hash(cap_b)
    if hash_a is None or hash_b is None:
        raise ValueError(f"tokens hash missing on {'A' if hash_a is None else 'B'} side "
                         f"(a={hash_a!r}, b={hash_b!r}); refusing unverified alignment")
    if hash_a != hash_b:
        raise ValueError(f"tokens hash mismatch (a={hash_a!r}, b={hash_b!r}): captures are not "
                         "token-aligned (different host/mod IPA token sequences)")
    checked = []
    for key in sorted(set(cap_a) & set(cap_b)):
        a, b = np.asarray(cap_a[key]), np.asarray(cap_b[key])
        if a.ndim == 2 and b.ndim == 2:
            if a.shape[0] != b.shape[0]:
                raise ValueError(f"token count mismatch on {key!r}: {a.shape[0]} vs {b.shape[0]}")
            checked.append(key)
    return {"tokens_hash": hash_a, "n_common_layers": len(checked), "checked_keys": checked}


# ----------------------------------------------------------------------------- routing helpers (pure)

def _float_list(seq, label):
    if isinstance(seq, (str, bytes)) or not isinstance(seq, (list, tuple)) or not seq:
        raise ValueError(f"{label} must be a non-empty sequence of numbers")
    out = []
    for x in seq:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise ValueError(f"{label} entries must be numbers, got {x!r}")
        f = float(x)
        if not math.isfinite(f):
            raise ValueError(f"{label} entries must be finite, got {x!r}")
        out.append(f)
    return out


def _weights(w, label="weights"):
    vals = _float_list(w, label)
    if any(v < 0.0 for v in vals):
        raise ValueError(f"{label} must be non-negative")
    return vals


def _weights_total(vals, label="weights"):
    total = sum(vals)
    if total <= 0.0:
        raise ValueError(f"{label} sum to zero; routing summaries are undefined")
    return total


def cursor_com(w) -> float:
    """Centre of mass over positions 0..n-1: sum(i*w_i)/sum(w_i) (pure)."""
    vals = _weights(w)
    return sum(i * v for i, v in enumerate(vals)) / _weights_total(vals)


def entropy(w) -> float:
    """Shannon entropy (nats) of the normalised weights; 0*log(0) := 0 (pure)."""
    vals = _weights(w)
    total = _weights_total(vals)
    return -sum((v / total) * math.log(v / total) for v in vals if v > 0.0)


def final_mass(w) -> float:
    """Normalised mass on the final (last) attended position (pure)."""
    vals = _weights(w)
    return vals[-1] / _weights_total(vals)


def target_mass(w, lo, hi=None) -> float:
    """Normalised mass on positions [lo, hi] inclusive; hi=None means the single index lo (pure)."""
    vals = _weights(w)
    if isinstance(lo, bool) or not isinstance(lo, int):
        raise ValueError(f"target index lo must be an int, got {lo!r}")
    if hi is None:
        hi = lo
    if isinstance(hi, bool) or not isinstance(hi, int):
        raise ValueError(f"target index hi must be an int, got {hi!r}")
    if not (0 <= lo <= hi < len(vals)):
        raise ValueError(f"target range [{lo}, {hi}] outside {len(vals)} positions")
    return sum(vals[lo:hi + 1]) / _weights_total(vals)


def target_value_norm(vectors) -> float:
    """Mean over heads of ||value vector||_2 at the target position (pure).

    ``vectors`` is a non-empty sequence of per-head value vectors (signed components allowed)."""
    if isinstance(vectors, (str, bytes)) or not isinstance(vectors, (list, tuple)) or not vectors:
        raise ValueError("value vectors must be a non-empty sequence of numeric vectors")
    norms = []
    for vec in vectors:
        vals = _float_list(vec, "value vector")
        norms.append(math.sqrt(sum(x * x for x in vals)))
    return sum(norms) / len(norms)


def head_mean_weights(W) -> list:
    """Element-wise mean over head rows (heads, positions) -> one weights row (pure).

    Every head row must be a non-negative finite row of the same length; ragged input refuses."""
    if isinstance(W, (str, bytes)) or not isinstance(W, (list, tuple)) or not W:
        raise ValueError("head weights must be a non-empty (heads, positions) sequence")
    rows = [_weights(r, "head row") for r in W]
    n = len(rows[0])
    if any(len(r) != n for r in rows):
        raise ValueError(f"ragged head rows: lengths {[len(r) for r in rows]}")
    return [sum(r[j] for r in rows) / len(rows) for j in range(n)]


def newest_query_rows(probs_nested):
    """Strip singleton query dims from nested newest-query softmax weights.

    The side-band recomputation forms q(...,1,d) @ k(...,d,T) -> (...,1,T);
    routing summaries consume (heads, positions). Pure list surgery with
    shape validation: singleton dims are removed only while they wrap the
    whole row list, never data rows themselves."""
    rows = probs_nested
    if isinstance(rows, (str, bytes)) or not isinstance(rows, (list, tuple)) or not rows:
        raise ValueError("probs must be a non-empty nested sequence")
    while (isinstance(rows[0], (list, tuple)) and len(rows[0]) == 1
           and isinstance(rows[0][0], (list, tuple))):
        rows = [r[0] for r in rows]
    return rows


def routing_row(W, value_vectors=None, target_index=None) -> tuple:
    """One frame's routing summaries from (heads, positions) weights -> ROUTING_COLUMNS tuple (pure).

    ``target_index`` is an absolute sequence position; None (or value_vectors=None) writes 0.0
    in the corresponding column -- the caller must not pass an out-of-range target silently
    (it refuses via ``target_mass`` instead): pass None explicitly when no target is defined."""
    mean = head_mean_weights(W)
    total = _weights_total(mean, "head-mean weights")
    com = sum(i * v for i, v in enumerate(mean)) / total
    ent = -sum((v / total) * math.log(v / total) for v in mean if v > 0.0)
    tm = 0.0 if target_index is None else target_mass(mean, target_index)
    vn = 0.0 if value_vectors is None else target_value_norm(value_vectors)
    return (com, ent, mean[-1] / total, tm, vn, float(len(mean)))


def summarize_frame(W, value_vectors=None, target_index=None) -> dict:
    """``routing_row`` as a dict keyed by ROUTING_COLUMNS (pure)."""
    return dict(zip(ROUTING_COLUMNS, routing_row(W, value_vectors=value_vectors,
                                                 target_index=target_index)))


def summarize_routing(frames, target_index=None) -> list:
    """Summarise a sequence of per-frame (heads, positions) weights -> list of dicts (pure).

    Frame position counts may grow (autoregressive); ``target_index`` is one absolute position
    applied to every frame and must be in range for each -- frames where it is not yet attended
    refuse via ``target_mass`` (callers pass None instead when undefined)."""
    if isinstance(frames, (str, bytes)) or not isinstance(frames, (list, tuple)) or not frames:
        raise ValueError("frames must be a non-empty sequence of (heads, positions) weights")
    return [summarize_frame(W, target_index=target_index) for W in frames]


def first_diff_index(host_tokens, mod_tokens):
    """First index where two equal-length token sequences differ, or None if identical (pure)."""
    for label, seq in (("host", host_tokens), ("mod", mod_tokens)):
        if isinstance(seq, (str, bytes)) or not isinstance(seq, (list, tuple)) or not seq \
                or any(not isinstance(x, str) or not x for x in seq):
            raise ValueError(f"{label} tokens must be a non-empty sequence of non-empty strings")
    if len(host_tokens) != len(mod_tokens):
        raise ValueError(f"host/mod token count mismatch: {len(host_tokens)} vs {len(mod_tokens)}")
    for i, (a, b) in enumerate(zip(host_tokens, mod_tokens)):
        if a != b:
            return i
    return None


def routing_key(layer, condition) -> str:
    """Canonical routing capture key ``<layer>@attn__<condition>`` (pure)."""
    if not isinstance(layer, str) or not layer or "@" in layer or "__" in layer:
        raise ValueError(f"layer name {layer!r} must be a non-empty string without '@' or '__'")
    if condition not in VALID_CONDITIONS:
        raise ValueError(f"condition must be one of {VALID_CONDITIONS}, got {condition!r}")
    return f"{layer}@attn__{condition}"


def parse_routing_key(key) -> tuple:
    """Inverse of ``routing_key`` -> (layer, condition) (pure)."""
    if not isinstance(key, str) or "@attn__" not in key:
        raise ValueError(f"routing key {key!r} does not match <layer>@attn__<condition>")
    layer, condition = key.rsplit("@attn__", 1)
    routing_key(layer, condition)  # re-validate layer/condition shape
    return layer, condition


def validate_capture_key(key):
    """Dispatch key validation: routing keys via ``parse_routing_key``, else ``parse_capture_key``."""
    if isinstance(key, str) and "@attn__" in key:
        return parse_routing_key(key)
    return parse_capture_key(key)


# ----------------------------------------------------------------------------- generation loop

def _safe_name(base) -> str:
    safe = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in Path(str(base)).name)
    return safe.strip(".") or "pair"


def make_generate_capture(out_dir, pairs, *, timesteps, layer_patterns=(), cfg_real=2.0,
                          resolution_sink=None, mode="pair", single_rows=(), prefill_capture=False):
    """Factory with the pinned evaluator's generate signature (plus boundary kwargs), adapted from
    cfg_tomography.make_generate_diag / eos_factorial_gen.make_generate.

    The evaluator parity probe (cfg=2.0, max_frames<=60, called directly by the evaluator) always
    runs as a plain coupled generation with hooks inert and no probe calls, so parity is served
    bit-identically. Real rows arrive with cfg=CAPTURE_CFG_SENTINEL (passed through the evaluator's
    own --cfg list by main()); the real CFG value is cfg_real. Pair mode (default): captures are
    buffered per (pair base, seed) and the combined host+mod .npz is written when the second
    condition lands; layers whose host/mod token counts differ are skipped and recorded in
    ``capture_failures.jsonl``. Single mode: each selected row is written immediately as its own
    ``__single`` capture (no partner, no buffering; see module docstring). ``resolution_sink``
    (a dict owned by main) receives the discovered module names and resolved layer set for
    instrument.json. Mixing modes (pairs with single_rows, or vice versa) refuses at
    construction, before any generation."""
    if mode not in ("pair", "single"):
        raise ValueError(f"mode must be 'pair' or 'single', got {mode!r}")
    pairs = list(pairs or [])
    single_rows = list(single_rows or [])
    if mode == "pair" and single_rows:
        raise ValueError("refusing to mix modes: pair mode was given single_rows")
    if mode == "single" and pairs:
        raise ValueError("refusing to mix modes: single mode was given pairs")
    if mode == "pair" and not pairs:
        raise ValueError("pair mode needs at least one pair")
    if mode == "single" and not single_rows:
        raise ValueError("single mode needs at least one row")
    out_dir = Path(out_dir)
    timesteps = parse_timesteps(timesteps)
    pair_by_filename = {}
    single_by_filename = {}
    if mode == "pair":
        for p in pairs:
            pair_by_filename[p["host"]["filename"]] = (p, "host")
            pair_by_filename[p["mod"]["filename"]] = (p, "mod")
        entry_rows = [(fn, (p["host"] if c == "host" else p["mod"]))
                      for fn, (p, c) in pair_by_filename.items()]
    else:
        single_by_filename = {r["filename"]: r for r in single_rows}
        entry_rows = [(r["filename"], r) for r in single_rows]
    by_ipa, ambiguous = {}, set()
    for fn, row in entry_rows:
        ip = str(row.get("ipa", ""))
        if ip in by_ipa and by_ipa[ip] != fn:
            ambiguous.add(ip)
        else:
            by_ipa[ip] = fn
    for ip in ambiguous:
        by_ipa.pop(ip, None)
    # routing target segment per pair: first host/mod-differing IPA segment (last if identical);
    # absolute sequence position = n_bos_before_voice + n_voice + this index (set per call)
    pair_target_seg = {}
    for p in pairs:
        host_toks = str(p["host"]["ipa"]).split()
        idx = first_diff_index(host_toks, str(p["mod"]["ipa"]).split())
        pair_target_seg[p["base"]] = len(host_toks) - 1 if idx is None else idx
    single_target_seg = ({r["filename"]: single_target_index(r) for r in single_rows}
                         if mode == "single" else {})

    state = {"resolved": False, "labels": None, "handles": [], "sink": None, "phase": None,
             "pending_t": UNKNOWN_T, "in_transformer": False, "attn_frame": [],
             "target_pos": None, "attn_wanted": None, "prefill_sink": None, "prefill_meta": None}
    pending: dict = {}

    def _record_failure(record):
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "capture_failures.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def generate(flow_lm, cpe, ipa, voice_latents, *, language, mimi, cfg, temp, eos_threshold,
                 eos_countdown, max_frames, seed, n_steps=1, boundary_events=None, boundary_known=None):
        import numpy as np
        import torch
        import torch.nn.functional as Fn
        from functools import partial
        from pocket_tts.models import flow_lm as F
        from pocket_tts.modules.stateful_module import increment_steps, init_states

        if (boundary_events is None) != (boundary_known is None):
            raise ValueError("boundary_events and boundary_known must be supplied together")
        decode = {"lsd": F.lsd_decode, "flow_matching": F.ot_decode, "drifting": F.drifting_decode,
                  "pointwise": F.pointwise_decode}[flow_lm.flow_type]
        dev, dtype = flow_lm.bos_emb.device, flow_lm.bos_emb.dtype
        torch.manual_seed(int(seed))
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))

        # ---- resolve layers by discovery on the first call (parity probe included): fail closed
        if not state["resolved"]:
            flow_names = [n for n, _m in flow_lm.named_modules()]
            cpe_names = [n for n, _m in cpe.named_modules()] if hasattr(cpe, "named_modules") else []
            has_flow_net = hasattr(flow_lm, "flow_net")
            labels = resolve_layer_patterns(flow_names, cpe_names, layer_patterns,
                                            has_flow_net=has_flow_net)
            modules = dict(flow_lm.named_modules())
            cpe_modules = dict(cpe.named_modules()) if hasattr(cpe, "named_modules") else {}

            def _extract(out):
                if isinstance(out, (tuple, list)):
                    if not out:
                        return None
                    out = out[0]
                if not torch.is_tensor(out):
                    return None
                if out.ndim == 0:
                    return None
                if out.ndim == 3:
                    row = out[0, -1]
                elif out.ndim == 2:
                    row = out[0]
                elif out.ndim == 1:
                    row = out
                else:
                    row = out[0].reshape(-1)
                return row.detach().float().cpu()

            def _hook(label):
                def _fn(_mod, _inputs, out):
                    sink = state["sink"]
                    if sink is None or label == "flow_net" and state["phase"] == "probe":
                        return  # inert during parity; flow_net probe output taken from the return value
                    if prefill_capture and state["phase"] == "pre" and state["prefill_sink"] is not None:
                        o = out[0] if isinstance(out, (tuple, list)) and out else out
                        if torch.is_tensor(o) and o.ndim == 3 and o.shape[1] > 1:
                            # full prefill sequence, real-cfg batch row 0 (rows are cfg pair)
                            state["prefill_sink"].setdefault(label, []).append(
                                o[0].detach().float().cpu())
                    row = _extract(out)
                    if row is not None:
                        # pre-flow captures are t-independent: always PRE_FLOW_T (never a stale
                        # pending_t left over from the previous frame's flow calls)
                        t_val = PRE_FLOW_T if state["phase"] == "pre" else state["pending_t"]
                        sink.setdefault((label, state["phase"], t_val), []).append(row)
                return _fn

            def _pre_hook(_mod, args):
                t_val = UNKNOWN_T
                if len(args) >= 3:
                    raw = args[2]
                    try:
                        t_val = float(raw.item()) if hasattr(raw, "item") else float(raw)
                        if not math.isfinite(t_val) or not (-1.0 <= t_val <= 1.0):
                            t_val = UNKNOWN_T
                    except (TypeError, ValueError):
                        t_val = UNKNOWN_T
                state["pending_t"] = t_val

            for label in labels:
                if label in PSEUDO_LAYERS:
                    continue
                if label == "flow_net":
                    mod = modules.get("flow_net") or getattr(flow_lm, "flow_net", None)
                    if mod is not None and isinstance(mod, torch.nn.Module):
                        state["handles"].append(mod.register_forward_pre_hook(_pre_hook))
                        state["handles"].append(mod.register_forward_hook(_hook("flow_net")))
                    continue
                if label.startswith("encoder."):
                    mod = cpe_modules.get(label[len("encoder."):])
                else:
                    mod = modules.get(label)
                if mod is None:
                    raise RuntimeError(f"resolved layer {label!r} vanished before hooking; "
                                       f"discovered flow modules: {sorted(modules)}")
                state["handles"].append(mod.register_forward_hook(_hook(label)))

            # ---- attention routing capture (F7): SDPA side-band recomputation, eos_factorial form
            def _routing_row_from_qkv(q, k, v, attn_mask):
                if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
                    raise ValueError(f"expected 4-D q/k/v, got {q.ndim}/{k.ndim}/{v.ndim}")
                with torch.no_grad():
                    s = (q[0, :, -1:].float() @ k[0].float().transpose(-1, -2)) / (q.shape[-1] ** 0.5)
                    if attn_mask is not None:
                        s = s.masked_fill(~attn_mask[0, :, -1:].to(torch.bool), float("-inf"))
                    probs = s.softmax(-1)
                head_rows = newest_query_rows(probs.cpu().tolist())
                tpos = state["target_pos"]
                if tpos is not None and 0 <= tpos < v.shape[2]:
                    vecs = v[0, :, tpos].float().cpu().tolist()
                    return routing_row(head_rows, value_vectors=vecs, target_index=tpos)
                return routing_row(head_rows)

            def _maybe_capture(q, k, v, attn_mask):
                if state["sink"] is None or not state["in_transformer"]:
                    return
                try:
                    row = _routing_row_from_qkv(q, k, v, attn_mask)
                except Exception as exc:
                    if resolution_sink is not None:
                        resolution_sink["routing_errors"] = resolution_sink.get("routing_errors", 0) + 1
                        if "routing_error_sample" not in resolution_sink:
                            resolution_sink["routing_error_sample"] = (
                                f"{type(exc).__name__}: {exc} "
                                f"(q{getattr(q, 'shape', None)} k{getattr(k, 'shape', None)} "
                                f"v{getattr(v, 'shape', None)} mask{getattr(attn_mask, 'shape', None)})")
                    return
                state["attn_frame"].append(row)
                if resolution_sink is not None:
                    resolution_sink["routing_events"] = resolution_sink.get("routing_events", 0) + 1

            def _install_routing():
                try:
                    import pocket_tts.modules.attention as att_mod

                    real_f = att_mod.F
                    if not hasattr(real_f, "scaled_dot_product_attention"):
                        raise AttributeError("pocket attention F namespace has no "
                                             "scaled_dot_product_attention")

                    class _Proxy:
                        def __getattr__(self, name):
                            return getattr(real_f, name)

                        @staticmethod
                        def scaled_dot_product_attention(q, k, v, attn_mask=None, **kw):
                            _maybe_capture(q, k, v, attn_mask)
                            return real_f.scaled_dot_product_attention(q, k, v, attn_mask, **kw)

                    att_mod.F = _Proxy()
                    return "wrapped_pocket_att_mod_F"
                except Exception as exc_pocket:
                    try:
                        import torch.nn.functional as _fn

                        _orig = _fn.scaled_dot_product_attention

                        def _wrapped(q, k, v, attn_mask=None, **kw):
                            _maybe_capture(q, k, v, attn_mask)
                            return _orig(q, k, v, attn_mask, **kw)

                        _fn.scaled_dot_product_attention = _wrapped
                        return f"wrapped_torch_functional (pocket att_mod wrap failed: {exc_pocket!r})"
                    except Exception as exc_torch:
                        return f"unavailable: pocket att_mod: {exc_pocket!r}; torch fallback: {exc_torch!r}"

            block_labels = sorted(
                (n for n in flow_names
                 if len(n.split(".")) == 3 and n.split(".")[0] == "transformer"
                 and n.split(".")[1] == "layers" and n.split(".")[2].isdigit()),
                key=lambda n: int(n.split(".")[2]))
            state["attn_wanted"] = None if not layer_patterns else \
                {l for l in labels if l in block_labels}
            transformer_mod = modules.get("transformer")

            def _attn_pre(_mod, _args):
                state["in_transformer"] = True
                state["attn_frame"] = []

            def _attn_post(_mod, _inputs, _out):
                state["in_transformer"] = False
                frame, state["attn_frame"] = state["attn_frame"], []
                sink = state["sink"]
                if sink is None or not frame:
                    return
                if block_labels and len(frame) == len(block_labels):
                    mode, call_labels = "by_block_count", block_labels
                else:
                    mode = f"call_order_mismatch(calls={len(frame)}, blocks={len(block_labels)})"
                    call_labels = [f"attn_call_{i}" for i in range(len(frame))]
                if resolution_sink is not None:
                    resolution_sink["routing_label_mode"] = mode
                wanted = state["attn_wanted"]
                for lab, row in zip(call_labels, frame):
                    if wanted is not None and lab not in wanted:
                        continue
                    sink.setdefault((lab, "attn", PRE_FLOW_T), []).append(
                        torch.tensor([float(x) for x in row], dtype=torch.float32))

            routing_status = _install_routing()
            if isinstance(transformer_mod, torch.nn.Module):
                state["handles"].append(transformer_mod.register_forward_pre_hook(_attn_pre))
                state["handles"].append(transformer_mod.register_forward_hook(_attn_post))
            else:
                routing_status += "; transformer module not found for call bracketing"
            state["labels"] = labels
            state["resolved"] = True
            if resolution_sink is not None:
                resolution_sink.update({"discovered_flow_modules": sorted(modules),
                                        "discovered_cpe_modules": sorted(cpe_modules),
                                        "layers_resolved": labels,
                                        "has_flow_net": bool(has_flow_net),
                                        "routing_status": routing_status,
                                        "routing_block_labels": block_labels,
                                        "routing_events": resolution_sink.get("routing_events", 0),
                                        "routing_errors": resolution_sink.get("routing_errors", 0)})
        labels = state["labels"]

        is_parity = float(cfg) == 2.0 and int(max_frames) <= 60
        record = not is_parity
        if record and float(cfg) != CAPTURE_CFG_SENTINEL:
            raise RuntimeError(f"activation_capture: unexpected cfg {cfg!r}; real rows must arrive "
                               f"via the CAPTURE_CFG_SENTINEL ({CAPTURE_CFG_SENTINEL}) through the "
                               f"evaluator --cfg list, parity via cfg=2.0")
        c_eff = 2.0 if is_parity else float(cfg_real)

        pair = condition = None
        single_row = None
        name = None
        if record:
            # identify the panel row by its (unique) IPA, as in cfg_tomography's by_ipa fallback;
            # ambiguous IPAs were dropped from by_ipa above and fail closed here
            name = by_ipa.get(str(ipa))
            if mode == "single":
                if name is None or name not in single_by_filename:
                    raise RuntimeError("activation_capture: cannot identify the panel row for this "
                                       f"generation (ipa={ipa!r}); refusing an unlabelled capture")
                single_row = single_by_filename[name]
            elif name is None or name not in pair_by_filename:
                raise RuntimeError("activation_capture: cannot identify the panel row for this "
                                   f"generation (ipa={ipa!r}); refusing an unlabelled capture")
            else:
                pair, condition = pair_by_filename[name]

        sink: dict = {}
        state["sink"] = sink if record else None
        prefill_local: dict = {}
        state["prefill_sink"] = prefill_local if (record and prefill_capture) else None
        state["prefill_meta"] = None
        state["phase"] = "pre"
        try:
            with torch.no_grad():
                if boundary_events is None:
                    emb, lens = cpe.encode_texts([ipa], languages=[language])
                else:
                    try:
                        emb, lens = cpe.encode_texts([ipa], languages=[language],
                                                     boundary_events=[boundary_events],
                                                     boundary_known=[boundary_known])
                    except TypeError as exc:
                        raise RuntimeError("encoder does not accept boundary events; "
                                           "this generate cannot reproduce the pinned evaluator") from exc
                n_seg = int(lens[0])
                t_emb = emb[0, :n_seg].to(dev, dtype)
                if record and "encoder_output" in labels:
                    sink.setdefault(("encoder_output", "pre", PRE_FLOW_T), []).append(
                        t_emb.detach().float().cpu())
                v_emb = Fn.linear(voice_latents[None].to(dev, flow_lm.speaker_proj_weight.dtype),
                                  flow_lm.speaker_proj_weight)[0]
                n_b, n_v = int(flow_lm.bos_before_voice[0].shape[0]), int(v_emb.shape[0])
                if record and prefill_capture:
                    try:
                        symbols = cpe_symbols(cpe, ipa)
                    except Exception:
                        symbols = None  # harvest refuses below, with reason
                    state["prefill_meta"] = {"offset": n_b + n_v, "n_seg": n_seg,
                                             "segments": symbols}
                if record and pair is not None:
                    state["target_pos"] = n_b + n_v + int(pair_target_seg[pair["base"]])
                elif record and single_row is not None:
                    state["target_pos"] = n_b + n_v + int(single_target_seg[single_row["filename"]])
                row_cond = torch.cat([flow_lm.bos_before_voice[0], v_emb, t_emb], dim=0)
                use_cfg = c_eff != 1.0
                rows = [row_cond, flow_lm.bos_before_voice[0]] if use_cfg else [row_cond]
                width = max(r.shape[0] for r in rows)
                pads = [width - r.shape[0] for r in rows]
                R = len(rows)
                prefix = torch.zeros(R, width, row_cond.shape[-1], device=dev, dtype=dtype)
                for b, r in enumerate(rows):
                    prefix[b, width - r.shape[0]:] = r
                state_t = init_states(flow_lm, R, width + int(max_frames) + 2)
                pad_t = torch.tensor(pads, device=dev, dtype=torch.long)
                for s in state_t.values():
                    if isinstance(s, dict) and "pad" in s:
                        s["pad"].copy_(pad_t)
                x_lat = flow_lm.bos_emb.view(1, 1, -1).expand(R, 1, -1)
                first, countdown, kept, ended, trace = True, -1, [], False, []
                for _step in range(int(max_frames)):
                    inp = flow_lm.input_linear(x_lat)
                    if first:
                        inp = torch.cat([prefix, inp], dim=1)
                        first = False
                    state["phase"] = "pre"
                    out = flow_lm.out_norm(flow_lm.transformer(inp, state_t))
                    if flow_lm.z_proj is not None:
                        out = flow_lm.z_proj(out)
                    increment_steps(flow_lm, state_t, increment=inp.shape[1])
                    z_all = out[:, -1].float()
                    z_cond = z_all[0:1]
                    z = (z_all[1:2] + c_eff * (z_all[0:1] - z_all[1:2])) if use_cfg else z_cond
                    if record:
                        if "z_pre_eos" in labels:
                            sink.setdefault(("z_pre_eos", "pre", PRE_FLOW_T), []).append(
                                z[0].detach().cpu())
                        if "z_cond" in labels:
                            sink.setdefault(("z_cond", "pre", PRE_FLOW_T), []).append(
                                z_cond[0].detach().cpu())
                    noise = (temp ** 0.5) * torch.randn(1, flow_lm.ldim, device=dev, dtype=z.dtype)
                    state["phase"] = "real"
                    state["pending_t"] = UNKNOWN_T
                    latent = decode(partial(flow_lm.flow_net, z), noise, n_steps)
                    if record and "flow_net" in labels:
                        # observational probe along the generated path; draws no RNG, output discarded
                        state["phase"] = "probe"
                        lat_f = latent.detach().float()
                        noise_f = noise.detach().float()
                        for t_val in timesteps:
                            x_t = (t_val * lat_f + (1.0 - t_val) * noise_f).to(dtype=z.dtype)
                            t_ten = torch.tensor(float(t_val), device=dev, dtype=z.dtype)
                            probe_out = flow_lm.flow_net(z, t_ten, t_ten, x_t)
                            if torch.is_tensor(probe_out):
                                row = probe_out[0].detach().float().cpu() if probe_out.ndim >= 1 else None
                                if row is not None:
                                    sink.setdefault(("flow_net", "probe", float(t_val)), []).append(row)
                        state["phase"] = "real"
                    eos_val = float(flow_lm.out_eos(z).squeeze().item())
                    trace.append(round(eos_val, 3))
                    if eos_val > eos_threshold and countdown < 0:
                        countdown = int(eos_countdown)
                    if countdown > 0:
                        countdown -= 1
                    if countdown == 0:
                        ended = True
                        break
                    kept.append(latent[0].detach().cpu())
                    x_lat = latent[:, None, :].to(dtype).expand(R, 1, -1).contiguous()
                if kept:
                    lat_norm = torch.stack(kept, dim=0)
                    lat_raw = lat_norm * flow_lm.emb_std.detach().cpu() + flow_lm.emb_mean.detach().cpu()
                else:
                    lat_norm = torch.zeros(0, flow_lm.ldim)
                    lat_raw = torch.zeros(0, flow_lm.ldim)
                if int(lat_raw.shape[0]) > 0:
                    ratio = int(round(mimi.encoder_frame_rate / mimi.frame_rate))
                    mstate = init_states(mimi, 1, (lat_raw.shape[0] + 2) * ratio)
                    audio = mimi.decode_from_latent(lat_raw[None].to(dev, dtype), mstate)
                    wav = audio[0, 0].detach().float().cpu().numpy().copy()
                else:
                    wav = np.zeros(0, dtype=np.float32)
        finally:
            state["sink"] = None
            state["phase"] = None
            state["in_transformer"] = False
            state["attn_frame"] = []
            state["target_pos"] = None

        if record and (pair is not None or single_row is not None):
            def _stack(rows_list):
                if not rows_list:
                    return None
                if len(rows_list) == 1 and rows_list[0].ndim == 2:
                    return rows_list[0].float().numpy()
                return torch.stack(rows_list).float().numpy()

            mats = {}
            for (label, phase, t_val), rows_list in sorted(sink.items()):
                arr = _stack(rows_list)
                if arr is None:
                    continue
                key_label = label
                if phase == "real":
                    key_label = label  # collision with probe resolved at write time below
                mats[(key_label, phase, float(t_val))] = arr
            # Track C v2 prefill extension (opt-in): full prefill sequence per
            # layer + segment/offset metadata. Fail-closed per item: exactly
            # one seq>1 prefill forward per layer and offset+nseg+1 == seq len
            # (the +1 is the first latent input appended after the prefix);
            # otherwise prefill keys are excluded and the failure recorded.
            prefill_extras = {}
            if prefill_capture:
                meta = state.get("prefill_meta")
                reason = None
                if meta is None:
                    reason = "prefill_meta missing"
                elif meta.get("segments") is None:
                    reason = "CPE symbols unavailable from live encoder config"
                elif len(meta["segments"]) != meta["n_seg"]:
                    reason = (f"CPE symbol count {len(meta['segments'])} != live n_seg "
                              f"{meta['n_seg']} (encoder config mismatch)")
                seqs = {}
                if reason is None:
                    for label, lst in sorted(prefill_local.items()):
                        if len(lst) != 1:
                            reason = f"layer {label!r}: {len(lst)} prefill-shaped forwards, expected 1"
                            break
                        arr = lst[0].float().numpy()
                        if arr.shape[0] != meta["offset"] + meta["n_seg"] + 1:
                            reason = (f"layer {label!r}: prefill seq {arr.shape[0]} != offset "
                                      f"{meta['offset']} + n_seg {meta['n_seg']} + 1")
                            break
                        seqs[label] = arr
                    if reason is None and not seqs:
                        reason = "no prefill-shaped forward captured on any tapped layer"
                if reason is None:
                    for label, arr in seqs.items():
                        mats[(label, "prefill", PRE_FLOW_T)] = arr
                    cond_suffix = condition if mode == "pair" else "single"
                    prefill_extras = {
                        f"prefill_offset__{cond_suffix}": np.asarray(meta["offset"], dtype=np.int64),
                        f"segments__{cond_suffix}": np.asarray(meta["segments"]),
                    }
                else:
                    _record_failure({"mode": mode, "filename": (single_row or {}).get("filename") or (pair or {}).get("base"),
                                     "seed": int(seed), "status": "prefill_capture_refused",
                                     "reason": reason,
                                     "note": "prefill forwards/seq/meta inconsistent; legacy keys only written"})
            if mode == "single":
                payload = {}
                probe_keys_s = {(l, t) for (l, ph, t) in mats if ph == "probe"}
                for (label, phase, t_val), arr in sorted(mats.items()):
                    if phase == "attn":
                        payload[routing_key(label, "single")] = arr
                    elif phase == "prefill":
                        payload[capture_key(f"{label}_prefill", t_val, "single")] = arr
                    else:
                        wl = f"{label}_real" if phase == "real" and \
                            (label, t_val) in probe_keys_s else label
                        payload[capture_key(wl, t_val, "single")] = arr
                out_path = out_dir / f"{_safe_name(single_row['filename'])}__capture_single.npz"
                try:
                    write_capture(out_path, payload, single_tokens_hash(single_row),
                                  extra_arrays=prefill_extras or None)
                    status = "written"
                except FileExistsError:
                    status = "refused_file_exists"
                _record_failure({"mode": "single", "filename": single_row["filename"],
                                 "seed": int(seed), "status": status, "file": str(out_path),
                                 "n_layers": len(payload),
                                 "note": "no contrast partner in single mode; see module docstring"})
                if resolution_sink is not None:
                    resolution_sink.setdefault("single_files", []).append(
                        {"filename": single_row["filename"], "seed": int(seed), "status": status,
                         "file": str(out_path), "n_layers_written": len(payload)})
            else:
                buf_key = (pair["base"], int(seed))
                pending.setdefault(buf_key, {})[condition] = (mats, prefill_extras)
                if set(pending[buf_key]) == set(CONDITIONS):
                    both = pending.pop(buf_key)
                    host_m, host_extra = both["host"]
                    mod_m, mod_extra = both["mod"]
                    payload, skipped = {}, []
                    probe_keys = {(l, t) for (l, ph, t) in host_m if ph == "probe"} | \
                                 {(l, t) for (l, ph, t) in mod_m if ph == "probe"}
                    for (label, phase, t_val) in sorted(set(host_m) | set(mod_m)):
                        if (label, phase, t_val) not in host_m or (label, phase, t_val) not in mod_m:
                            skipped.append({"layer": label, "phase": phase, "t": t_val,
                                            "reason": "present on one condition only"})
                            continue
                        a_arr, b_arr = host_m[(label, phase, t_val)], mod_m[(label, phase, t_val)]
                        skip_reason = pair_write_skip_reason(phase, int(a_arr.shape[0]), int(b_arr.shape[0]))
                        if skip_reason is not None:
                            skipped.append({"layer": label, "phase": phase, "t": t_val,
                                            "reason": skip_reason})
                            continue
                        if phase == "attn":
                            payload[routing_key(label, "host")] = a_arr
                            payload[routing_key(label, "mod")] = b_arr
                            continue
                        if phase == "prefill":
                            payload[capture_key(f"{label}_prefill", t_val, "host")] = a_arr
                            payload[capture_key(f"{label}_prefill", t_val, "mod")] = b_arr
                            continue
                        write_label = label
                        if phase == "real" and (label, t_val) in probe_keys:
                            write_label = f"{label}_real"
                        payload[capture_key(write_label, t_val, "host")] = a_arr
                        payload[capture_key(write_label, t_val, "mod")] = b_arr
                    out_path = out_dir / f"{_safe_name(pair['base'])}__capture.npz"
                    if payload:
                        merged_extra = {**host_extra, **mod_extra} or None
                        write_capture(out_path, payload, pair_tokens_hash(pair["host"], pair["mod"]),
                                      extra_arrays=merged_extra)
                        status = "written"
                    else:
                        status = "refused_no_aligned_layers"
                    _record_failure({"base": pair["base"], "seed": int(seed), "status": status,
                                     "file": str(out_path), "skipped_layers": skipped,
                                     "note": "skipped layers are absent from the .npz; see module docstring"})
                    if resolution_sink is not None:
                        resolution_sink.setdefault("capture_files", []).append(
                            {"base": pair["base"], "seed": int(seed), "status": status,
                             "file": str(out_path), "n_layers_written": len(payload) // 2,
                             "n_layers_skipped": len(skipped)})

        return {"latents_raw": lat_raw, "waveform": wav, "frames": int(lat_raw.shape[0]),
                "hit_max_frames": not ended, "segment_length": n_seg,
                "eos_trace": trace,
                "mode": "parity" if is_parity else "capture",
                "capture_mode": mode, "filename": name,
                "condition": condition, "pair_base": (pair or {}).get("base")}

    return generate


# ----------------------------------------------------------------------------- CLI

def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--panel", type=Path, required=True,
                    help="manifest .jsonl with filename/ipa/language/audio rows (host/mod pairs inside)")
    ap.add_argument("--mode", choices=("pair", "single"), default="pair",
                    help="pair (default): matched host/mod pairs; single: unpaired rows "
                         "(PV cap items vs controls, no contrast partner)")
    ap.add_argument("--limit", type=int, default=None,
                    help="single mode only: cap the number of selected rows (panel/--items order)")
    ap.add_argument("--items", default=None,
                    help="JSON file (or inline JSON list); pair mode: pair bases or host/mod "
                         "filenames (default: every pair); single mode: row filenames "
                         "(default: every panel row)")
    ap.add_argument("--out-dir", type=Path, required=True,
                    help="per-pair .npz files + instrument.json go here; evaluator outputs go to "
                         "<out-dir>/evaluator")
    ap.add_argument("--timesteps", default="0.1,0.5,0.9",
                    help="flow-probe timesteps for flow_net captures (comma floats in [0,1])")
    ap.add_argument("--layers", action="append", default=None, metavar="PATTERN",
                    help="fnmatch pattern(s) over modules discovered at runtime (repeatable); "
                         "default: encoder_output + z_pre_eos + last transformer block + flow_net")
    ap.add_argument("--cfg", type=float, default=2.0, help="real CFG for capture generations")
    ap.add_argument("--evaluator", type=Path, default=Path(__file__).resolve().parents[2] / "scripts" / "eval_upb_native.py",
                    help="pinned evaluator module to monkeypatch (never edited)")
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--pocket-root", type=Path, required=True)
    ap.add_argument("--phoneme-root", type=Path, required=True)
    ap.add_argument("--cpe-root", type=Path, default=None)
    ap.add_argument("--temp", type=float, default=0.3)
    ap.add_argument("--prefill-capture", action="store_true",
                    help="opt-in Track C v2: also store full prefill-sequence block outputs "
                         "(<layer>_prefill@t0.00__<condition>) + segments/offset extras per item")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--eos-threshold", type=float, default=-1.0)
    ap.add_argument("--eos-countdown", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=240)
    ap.add_argument("--voice-sec", type=float, default=5.0)
    ap.add_argument("--lang-mode", choices=("true", "null"), default="true")
    ap.add_argument("--weights", choices=("raw", "ema"), default="raw")
    ap.add_argument("--unknown-language", choices=("error", "null"), default="error")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    # ---- validation BEFORE any output is written (fail closed, exit nonzero, no side effects)
    try:
        timesteps = parse_timesteps(args.timesteps)
        layer_patterns = validate_layer_patterns(args.layers)
    except ValueError as exc:
        ap.error(str(exc))
    if not math.isfinite(float(args.cfg)) or float(args.cfg) <= 0 or float(args.cfg) == CAPTURE_CFG_SENTINEL:
        ap.error(f"--cfg must be finite, > 0 and != the sentinel {CAPTURE_CFG_SENTINEL:g}")
    if args.seed < 0:
        ap.error("--seed must be >= 0")
    if args.eos_countdown < 1:
        ap.error("--eos-countdown must be >= 1")
    if args.max_frames < 1:
        ap.error("--max-frames must be >= 1")
    if args.mode == "pair" and args.limit is not None:
        ap.error("--limit is only valid with --mode single (refusing to mix modes)")
    if args.limit is not None and args.limit < 1:
        ap.error("--limit must be >= 1")
    items = None
    if args.items is not None:
        try:
            items = load_items(args.items)
        except (ValueError, OSError, json.JSONDecodeError) as exc:
            ap.error(f"--items: {exc}")
    try:
        panel_text = Path(args.panel).read_text(encoding="utf-8")
    except OSError as exc:
        raise SystemExit(f"activation_capture: cannot read panel {args.panel}: {exc}") from exc
    selected_pairs, unpaired, selected_single = [], [], []
    try:
        panel_rows = [json.loads(x) for x in panel_text.splitlines() if x.strip()]
        if args.mode == "single":
            selected_single = select_single_rows(panel_rows, items, limit=args.limit)
        else:
            all_pairs, unpaired = select_pairs(panel_rows)
            selected_pairs = select_pairs_for_items(all_pairs, items)
    except (ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(f"activation_capture: panel selection failed: {exc}") from exc
    if args.mode == "single" and not selected_single:
        raise SystemExit("activation_capture: no rows selected for single mode; "
                         "refusing to write an empty capture run")
    if args.mode == "pair" and not selected_pairs:
        raise SystemExit("activation_capture: no host/mod pairs selected "
                         f"(unpaired filenames: {unpaired}); refusing to write an empty capture run")

    out_dir, evaluator = Path(args.out_dir), Path(args.evaluator).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_out = out_dir / "evaluator"
    if args.mode == "single":
        selected_rows = list(selected_single)
    else:
        selected_rows = []
        for p in selected_pairs:
            selected_rows += [p["host"], p["mod"]]
    filtered = out_dir / "panel_items.jsonl"
    filtered.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected_rows),
                        encoding="utf-8")

    resolution_sink: dict = {}
    instrument = {
        "schema": SCHEMA, "status": "SMOKE_ONLY_DIAGNOSTIC",
        "note": "GPU path smoke-validated only (coordinator runs one smoke entry first); "
                "observational captures, no patching; see module docstring for exact t semantics",
        "script": str(Path(__file__).resolve()), "script_sha256": _sha256(Path(__file__)),
        "evaluator": str(evaluator), "evaluator_sha256": _sha256(evaluator),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "panel": str(Path(args.panel).resolve()), "panel_sha256": _sha256(Path(args.panel)),
        "pairs": [{"base": p["base"], "source": p["source"],
                   "host_filename": p["host"]["filename"], "mod_filename": p["mod"]["filename"],
                   "host_ipa": p["host"].get("ipa"), "mod_ipa": p["mod"].get("ipa"),
                   "tokens_hash": pair_tokens_hash(p["host"], p["mod"]),
                   "target_seg_idx": (lambda _idx, _n: (_n - 1) if _idx is None else _idx)(
                       first_diff_index(str(p["host"]["ipa"]).split(),
                                        str(p["mod"]["ipa"]).split()),
                       len(str(p["host"]["ipa"]).split())),
                   "prompt_unverified": p["prompt_unverified"]} for p in selected_pairs],
        "mode": args.mode, "limit": args.limit,
        "single_rows": [{"filename": r["filename"], "ipa": r.get("ipa"),
                         "tokens_hash": single_tokens_hash(r),
                         "target_seg_idx": single_target_index(r)} for r in selected_single],
        "unpaired_filenames": unpaired,
        "timesteps_probe": list(timesteps), "layers_requested": list(layer_patterns),
        "cfg_real": float(args.cfg), "cfg_sentinel": CAPTURE_CFG_SENTINEL, "seed": int(args.seed),
        "fields": FIELD_DESCRIPTIONS,
        "evaluator_outputs": str(eval_out),
        "note_parity": "evaluator parity probe (cfg=2.0, max_frames<=60) runs coupled with hooks "
                       "inert and no probe calls; the evaluator --cfg value is the sentinel, "
                       "intercepted by the monkeypatched generate",
    }
    instrument_path = out_dir / "instrument.json"
    instrument_path.write_text(json.dumps(instrument, indent=1, ensure_ascii=False) + "\n",
                               encoding="utf-8")

    spec = importlib.util.spec_from_file_location("eval_upb_native", evaluator)
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    sys.path.insert(0, str(evaluator.parent))
    sys.path.insert(0, str(args.cpe_root or getattr(ev, "DEFAULT_CPE_ROOT", "")))
    sys.path.insert(0, str(args.phoneme_root))
    sys.path.insert(0, str(args.pocket_root))
    from hybrid.tts.phonemes import batch as serving

    original = serving.PhonemeBatchTTS.voice_latents

    def voice_latents(self, path, *a, **k):
        CAPTURE["prompt"] = str(Path(path).resolve())
        return original(self, path, *a, **k)

    serving.PhonemeBatchTTS.voice_latents = voice_latents
    ev.generate = make_generate_capture(out_dir, selected_pairs, timesteps=timesteps,
                                        layer_patterns=layer_patterns, cfg_real=float(args.cfg),
                                        resolution_sink=resolution_sink, mode=args.mode,
                                        single_rows=selected_single,
                                        prefill_capture=bool(args.prefill_capture))

    ev_argv = [str(evaluator), "--checkpoint", str(args.checkpoint), "--model-dir", str(args.model_dir),
               "--pocket-root", str(args.pocket_root), "--phoneme-root", str(args.phoneme_root),
               "--manifest", str(filtered), "--out", str(eval_out),
               "--seed", str(args.seed), "--lang-mode", args.lang_mode, "--temp", str(args.temp),
               "--eos-threshold", str(args.eos_threshold), "--eos-countdown", str(args.eos_countdown),
               "--max-frames", str(args.max_frames), "--voice-sec", str(args.voice_sec),
               "--weights", args.weights, "--unknown-language", args.unknown_language,
               "--device", args.device, "--cfg", f"{CAPTURE_CFG_SENTINEL:g}"]
    if args.cpe_root is not None:
        ev_argv += ["--cpe-root", str(args.cpe_root)]
    sys.argv = ev_argv
    try:
        code = int(ev.main() or 0)
    except SystemExit:
        instrument.update(resolution_sink)
        instrument_path.write_text(json.dumps(instrument, indent=1, ensure_ascii=False) + "\n",
                                   encoding="utf-8")
        raise
    instrument.update(resolution_sink)
    instrument_path.write_text(json.dumps(instrument, indent=1, ensure_ascii=False) + "\n",
                               encoding="utf-8")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
