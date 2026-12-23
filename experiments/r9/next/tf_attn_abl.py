#!/usr/bin/env python3
"""Teacher-forced EOS counterfactual (SUPERVISED_TRACK sec.64).

Wrapper around the pinned free-running evaluator, mirroring eos_dump.py:
the evaluator's own generate loop runs unchanged except that a forward
hook on flow.input_linear feeds the reference utterance's GT latent
(Mimi-encoded, normalized (raw-emb_mean)/emb_std) from step 1 onward
instead of the model-produced latent. EOS is silenced (--eos-threshold
>= 1e8 required) so the full trajectory runs; exact logits are recorded
by an out_eos hook and cross-verified against the evaluator's rounded
eos_trace (fail-closed). Injection stops at GT end (tail free-runs).

TF v3 (SUPERVISED_TRACK sec.64c, Neon-paired differential): --trim-frac
{1.0,0.5} slices pre-encoded GT latents at round(frac*Tend_frames)
(Tend = midpoint of labelled [end_min,end_max], audio clock, FPS=12.5;
a request beyond the encoded GT is clipped to the encoded length and
recorded) and --silence-continue S appends S Mimi-encoded digital-silence latent
frames (encoded once per run, normalized identically) after the trim
instead of a free tail. Primary endpoint per judged item: uncensored
firing (any exact logit > -1) in the 12 logits after the last
GT-influenced logit, plus paired delta-logit at silence-relative
k in {3,6,12}. Flags default off: absent, behaviour is v1/v2.

Arming: voice_latents is wrapped; call 1 is the evaluator's generation
-parity probe (hook disarmed). Each later call arms the GT of the
manifest row whose prompt_audio was passed. The pinned evaluator calls
generate once per row for cfg=2/seed=11/lang=true; anything else is a
recorded refusal. Outputs under --tf-out: tf_traces.jsonl (exact logits
per item), TF_RECEIPT.json (classification + provenance).

D4 head scan (--attn, derived from tf_eos.py with additive changes
only): with --attn, the pocket attention module's functional
namespace (pocket_tts.modules.attention.F) is wrapped exactly as in
eos_factorial_gen.install_attention_capture, except the FULL
newest-query softmax weights per head ([heads, kv] float32, one entry
per SDPA call, in call order) are recorded instead of the head mean.
The SDPA call itself forwards its inputs unchanged and returns the
real result, and capture is disarmed during the generation-parity
probe (voice call 1) and while no item is armed, so capture cannot
perturb generation. Absent --attn, no capture is installed and
behaviour is tf_eos's. Per item, flushed when the next item arms
(bounded memory) and at run end, to {--tf-out}/{--attn-out}/
item_{i:05d}.npz (i = arm order): weights float32
[n_calls, heads, kv_max] zero-padded to the item's max kv, kv_len
int64 [n_calls], and lengths (alias of kv_len). Trace rows and the
receipt gain additive attn_calls fields only when --attn is given;
the legacy tf_eos_sha256 keys hash this file (tf_attn.py). Smoke
order per D4_DESIGN_NOTE: BASE identity vs the tf_eos BASE cell
first (capture-installed call counts > 0, EOS logits identical),
then RATE_SLOW / TRUNC_ONLY. Gates are unchanged.

D4 causal ablation (--ablate, this fork only): `--ablate L:H,...`
(--ablate-width W, default 10) zeroes, via an additive SDPA mask,
attention from generation queries to the last W prefix positions
(the terminal phoneme region) for the named (layer, head) pairs
only. Layer identity follows call order inside the armed generation
window (24 generation calls per step, verified on capture data);
non-generation calls (batch != 2 or heads != 16) never increment
the counter and are never masked. Absent --ablate the proxy is the
plain capture forwarder. Ablation without --attn arms a dummy
capture list (no recording, no saving) so traces stay comparable;
the receipt gains an additive "ablate" field only when given.
"""
import contextlib
import hashlib
import json
import os
import sys

SILENCED = 1e8


def _arg(argv, name):
    if any(a.startswith(name + "=") for a in argv) or argv.count(name) > 1:
        raise SystemExit(f"{name} must be given once, as `{name} VALUE`")
    if name not in argv or argv.index(name) + 1 >= len(argv):
        raise SystemExit(f"the evaluator arguments must include {name}")
    return argv[argv.index(name) + 1]


def _own(argv, name):
    """Own wrapper argument, given as `--tf-name VALUE` inside rest."""
    return _arg(argv, name)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


FPS = 12.5  # must equal eos_replay.FPS (asserted in the receipt section)
TRIM_FRACS = (0.5, 1.0)
SILENCE_KS = (3, 6, 12)
SILENCE_WINDOW = 12


def parse_tf_v3_flags(rest):
    """(trim_frac|None, silence_n) from own `--trim-frac/--silence-continue`.

    Fail-closed refusals (SystemExit): `=`-form spellings (they would
    escape the exact-token checks and leak into the evaluator argv),
    non-canonical values (frac must be exactly "1.0"/"0.5", silence
    exactly "0"/"25" per sec.64c, --trim-content-end exactly "0"/"1"),
    silence without a frac trim, and both trims together. Duplicates
    and missing values are refused by _arg.
    """
    for flag in ("--trim-frac", "--silence-continue", "--trim-content-end"):
        if any(a.startswith(flag + "=") for a in rest):
            raise SystemExit(f"{flag}=VALUE form is refused; use `{flag} VALUE`")
    has_frac = "--trim-frac" in rest
    trim_content_end = False
    if "--trim-content-end" in rest:
        val = _arg(rest, "--trim-content-end")
        if val not in ("0", "1"):
            raise SystemExit(
                f"--trim-content-end must be exactly 0 or 1, got {val!r}")
        trim_content_end = val == "1"
    if has_frac and trim_content_end:
        raise SystemExit("--trim-frac and --trim-content-end are mutually exclusive")
    frac = None
    if has_frac:
        raw = _arg(rest, "--trim-frac")
        if raw not in ("1.0", "0.5"):
            raise SystemExit(f"--trim-frac must be exactly 1.0 or 0.5, got {raw!r}")
        frac = float(raw)
    sil = 0
    if "--silence-continue" in rest:
        raw = _arg(rest, "--silence-continue")
        if raw not in ("0", "25"):
            raise SystemExit(
                f"--silence-continue must be exactly 0 or 25 (sec.64c), got {raw!r}")
        sil = int(raw)
        if sil > 0 and frac is None:
            raise SystemExit("--silence-continue requires --trim-frac (TF v3)")
    return frac, sil


def trim_length(frac, end_min, end_max, fps=FPS):
    """GT latent frames kept: round(frac * Tend_frames), audio clock."""
    tend = 0.5 * (float(end_min) + float(end_max)) * fps
    return int(round(frac * tend))


def clip_trim(requested, available):
    """Effective trim actually fed: min(requested, encoded GT frames).

    A labelled Tend beyond the encoded audio (smoke pt11v3f10: 6/34
    judged items, overshoot 3-81 frames) cannot be sliced further
    than the audio that exists; silence then starts at the physical
    audio end. The requested length is recorded per item and clipped
    items leave the paired primary denominator (sec.64c amended).
    """
    return min(int(requested), int(available))


def silence_endpoint(logits, trim_len, silence_len=0,
                     window=SILENCE_WINDOW, ks=SILENCE_KS):
    """Uncensored firing + silence-relative logits for one item.

    Index convention (pinned by the hook): exact[0] is the boundary
    step (no injection); GT frame i is injected at step i+1, so its
    logit is exact[i+1]. The last GT-influenced logit index is therefore
    trim_len, and silence-relative logit k (1-based) is exact[trim_len+k].
    Only silence-fed steps count: the window spans at most silence_len
    logits and k is reported only for k <= silence_len (free-tail steps
    are never labelled silence-relative). window_censored records a
    window that did not fill (run ended or silence shorter than the
    window); a censored window reports window_fired=None (unknown,
    excluded from paired denominators) — loop-end and partial windows
    never count as firing.
    """
    out = {"window_fired": None, "window_censored": None}
    for k in ks:
        out[f"logit_silence_k{k}"] = None
    if trim_len is None:
        return out
    seg = logits[trim_len + 1:trim_len + 1 + min(window, silence_len)]
    out["window_censored"] = len(seg) < window
    out["window_fired"] = (None if out["window_censored"]
                           else any(v > -1.0 for v in seg))
    for k in ks:
        idx = trim_len + k
        if k <= silence_len and idx < len(logits):
            out[f"logit_silence_k{k}"] = float(logits[idx])
    return out


STRETCH_KINDS = ("freeze", "silence", "freeze-trunc", "delete", "delete-abs",
                 "trunc", "rate-slow")


def parse_tf_stretch_flags(rest):
    """(kind, frames) from own `--stretch-kind/--stretch-frames` (sec.66).

    Canonical spellings only; `=` forms refused; kind!=0 requires the
    frames matrix (freeze/silence/freeze-trunc: 25 (sec.66) or 50
    (sec.71 dose); trunc: exactly 25 (sec.71b); delete/delete-abs/
    rate-slow: exactly 0) and refuses
    combination with any v3 trim flag (a stretch run implies its own
    Tend trim + trailing silence-25).
    Absent = ("0", 0), i.e. no stretch (v1/v3 behaviour unchanged).
    """
    for flag in ("--stretch-kind", "--stretch-frames"):
        if any(a.startswith(flag + "=") for a in rest):
            raise SystemExit(f"{flag}=VALUE form is refused; use `{flag} VALUE`")
    kind = "0"
    if "--stretch-kind" in rest:
        kind = _arg(rest, "--stretch-kind")
        if kind not in ("0",) + STRETCH_KINDS:
            raise SystemExit(f"--stretch-kind must be one of 0/{'/'.join(STRETCH_KINDS)}, got {kind!r}")
    frames = 0
    if "--stretch-frames" in rest:
        raw = _arg(rest, "--stretch-frames")
        if raw not in ("0", "25", "50"):
            raise SystemExit(f"--stretch-frames must be exactly 0, 25 or 50, got {raw!r}")
        frames = int(raw)
    if kind == "0" and frames != 0:
        raise SystemExit("--stretch-frames without a stretch kind is refused")
    if kind in ("freeze", "silence", "freeze-trunc") and frames not in (25, 50):
        raise SystemExit(f"--stretch-kind {kind} requires --stretch-frames 25 or 50")
    if kind == "trunc" and frames != 25:
        raise SystemExit("--stretch-kind trunc requires --stretch-frames 25")
    if kind in ("delete", "delete-abs", "rate-slow") and frames != 0:
        raise SystemExit(f"--stretch-kind {kind} requires --stretch-frames 0")
    if kind != "0":
        if "--trim-frac" in rest or "--silence-continue" in rest:
            raise SystemExit("--stretch-kind cannot combine with --trim-frac/--silence-continue")
        if "--trim-content-end" in rest and _arg(rest, "--trim-content-end") == "1":
            raise SystemExit("--stretch-kind cannot combine with --trim-content-end 1")
    return kind, frames


def parse_attn_flags(rest):
    """(attn_on, attn_out) from own `--attn` / `--attn-out NAME` (D4).

    `--attn` is a bare flag (no value); `--attn-out` takes one value
    (default "attn", a subdirectory name under --tf-out, or an
    absolute path). Fail-closed refusals (SystemExit): `=`-form
    spellings, duplicates, `--attn-out` without `--attn`, an empty
    value, and `..` path components. Absent = (False, "attn"), i.e.
    no capture installed and tf_eos behaviour unchanged.
    """
    for flag in ("--attn", "--attn-out"):
        if any(a.startswith(flag + "=") for a in rest):
            raise SystemExit(f"{flag}=VALUE form is refused; use `{flag} VALUE`"
                             if flag == "--attn-out" else
                             f"{flag} takes no value; give it bare")
    if rest.count("--attn") > 1:
        raise SystemExit("--attn must be given at most once")
    attn_on = "--attn" in rest
    attn_out = "attn"
    if "--attn-out" in rest:
        if not attn_on:
            raise SystemExit("--attn-out requires --attn (D4)")
        attn_out = _arg(rest, "--attn-out")
        if not attn_out or ".." in attn_out.replace("\\", "/").split("/"):
            raise SystemExit(
                f"--attn-out must be a non-empty name without '..', got {attn_out!r}")
    return attn_on, attn_out


def strip_own_flags(rest):
    """rest minus this wrapper's own flags (bare --attn; valued flags and
    their values). Pure; the evaluator must never see own flags."""
    valued = ("--tf-out", "--items", "--trim-content-end",
              "--trim-frac", "--silence-continue",
              "--stretch-kind", "--stretch-frames", "--attn-out",
              "--ablate", "--ablate-width")
    out = []
    skip = False
    for a in rest:
        if skip:
            skip = False
            continue
        if a == "--attn":
            continue
        if a in valued:
            skip = True
            continue
        out.append(a)
    return out


def parse_ablate_flags(rest):
    """(spec, width) from `--ablate L:H,...` / `--ablate-width W` (D4 causal).

    spec: {layer: {heads}} or None when --ablate absent. Fail-closed
    refusals mirror parse_attn_flags: `=` forms, duplicates,
    --ablate-width without --ablate, malformed/out-of-range terms
    (layers 0..23, heads 0..15 for this 24-layer/16-head model;
    width 1..64)."""
    for flag in ("--ablate", "--ablate-width"):
        if any(a.startswith(flag + "=") for a in rest):
            raise SystemExit(f"{flag}=VALUE form is refused; use `{flag} VALUE`")
    if rest.count("--ablate") > 1:
        raise SystemExit("--ablate must be given at most once")
    if rest.count("--ablate-width") > 1:
        raise SystemExit("--ablate-width must be given at most once")
    if "--ablate" not in rest:
        if "--ablate-width" in rest:
            raise SystemExit("--ablate-width requires --ablate (D4 causal)")
        return None, 10
    raw = _arg(rest, "--ablate")
    spec = {}
    for term in raw.split(","):
        term = term.strip()
        parts = term.split(":")
        if len(parts) != 2:
            raise SystemExit(f"--ablate term must be L:H, got {term!r}")
        try:
            layer, head = int(parts[0]), int(parts[1])
        except ValueError:
            raise SystemExit(f"--ablate term must be integer L:H, got {term!r}")
        if not (0 <= layer <= 23 and 0 <= head <= 15):
            raise SystemExit(f"--ablate L:H out of range (0..23:0..15): {term!r}")
        spec.setdefault(layer, set()).add(head)
    if not spec:
        raise SystemExit("--ablate spec is empty")
    width = 10
    if "--ablate-width" in rest:
        try:
            width = int(_arg(rest, "--ablate-width"))
        except ValueError:
            raise SystemExit("--ablate-width must be an integer")
        if not (1 <= width <= 64):
            raise SystemExit(f"--ablate-width out of range (1..64): {width}")
    return spec, width


def _ablation_mask(q, k, attn_mask, spec, st, cap_id):
    """Additive SDPA mask with terminal-prefix positions zeroed for the
    (layer, head) pairs in spec, or None when this call is not ablated.

    Layer identity: generation calls are (batch=2, heads=16); they arrive
    24 per step in layer order inside one armed item (verified on capture
    data). st tracks {cap_id, n, kv0}: reset when the capture list object
    changes (new item); kv0 = kv length of the first generation call
    (the prefix length). Non-generation shapes return None and never
    increment. Fail-closed (RuntimeError) on unbroadcastable masks or a
    prefix shorter than the ablation width."""
    if q.ndim != 4 or q.shape[0] != 2 or q.shape[1] != 16:
        return None
    if st["cap_id"] != cap_id:
        st["cap_id"] = cap_id
        st["n"] = 0
        st["kv0"] = int(k.shape[-2])
    layer = st["n"] % 24
    st["n"] += 1
    heads = spec["layers_heads"].get(layer)
    if not heads:
        return None
    import torch
    kv0 = st["kv0"]
    w = spec["width"]
    if kv0 <= w:
        raise RuntimeError(f"ablation width {w} >= prefix length {kv0}")
    B, H, Qlen = q.shape[0], q.shape[1], q.shape[2]
    KV = int(k.shape[2])
    if attn_mask is None:
        m = torch.zeros(B, H, Qlen, KV, device=q.device, dtype=torch.float32)
    else:
        mm = attn_mask
        if mm.ndim == 2:
            mm = mm.reshape(1, 1, *mm.shape)
        elif mm.ndim == 3:
            if mm.shape[0] == B:
                mm = mm.unsqueeze(1)
            elif mm.shape[0] == H:
                mm = mm.unsqueeze(0)
            else:
                raise RuntimeError(f"ablation: 3D attn_mask batch/head mismatch {tuple(mm.shape)} vs {(B, H)}")
        elif mm.ndim != 4:
            raise RuntimeError(f"ablation: attn_mask ndim {mm.ndim} unsupported")
        if mm.dtype == torch.bool:
            mm = torch.where(mm, 0.0, float("-inf")).to(torch.float32)
        m = torch.broadcast_to(mm.to(torch.float32), (B, H, Qlen, KV)).clone()
    for h in heads:
        m[:, h, :, kv0 - w:kv0] = float("-inf")
    return m


def make_attention_proxy(capture_list_getter, real_F, ablate=None, record=True):
    """Proxy for a torch.nn.functional-like namespace (pure factory).

    Mirrors eos_factorial_gen.install_attention_capture: every
    attribute forwards to `real_F`, and scaled_dot_product_attention
    forwards its inputs unchanged and returns the real result. When
    `capture_list_getter()` returns a list (armed), the FULL
    newest-query softmax weights per batch row and head
    ([batch, heads, kv]; production CFG calls arrive batch=2 —
    row 0 conditional, row 1 unconditional) are appended to it first
    -- recomputed exactly as the factorial capture does (scores
    q.K/sqrt(d), bool mask masked to -inf, additive float mask
    added), minus its head mean. When the getter returns None
    (disarmed: parity probe / no item armed), nothing is recorded
    and the call is a pure forward. Torch is imported lazily only on
    the armed path (for no_grad), so importing this module and the
    disarmed forward needs no torch. Fail-closed: while armed, SDPA
    tensors with ndim != 4, mismatched batch across q/k/v, or an
    attn_mask with ndim outside {2, 3, 4}, raise RuntimeError (as
    eos_hook does) before the real call.

    Ablation (this fork): when ablate={"layers_heads": {L: {H}}, "width": W}
    is given, generation calls (batch=2, heads=16) for a named layer get a
    merged additive mask (see _ablation_mask) instead of the untouched
    forward; record=False skips appending weights (ablation-only runs arm
    a dummy list so generation-time masking applies without saving).
    """
    _st = {"cap_id": None, "n": 0, "kv0": None}

    class _Proxy:
        def __getattr__(self, name):
            return getattr(real_F, name)

        @staticmethod
        def scaled_dot_product_attention(q, k, v, attn_mask=None, **kw):
            cap = capture_list_getter()
            if cap is not None:
                for _name, _t in (("query", q), ("key", k), ("value", v)):
                    if _t.ndim != 4:
                        raise RuntimeError(
                            f"unexpected SDPA {_name} shape: {tuple(_t.shape)} "
                            f"(expected ndim 4)")
                if not (q.shape[0] == k.shape[0] == v.shape[0]):
                    raise RuntimeError(
                        f"unexpected SDPA batch mismatch: q{tuple(q.shape)} "
                        f"k{tuple(k.shape)} v{tuple(v.shape)}")
                try:
                    import torch
                    _ctx = torch.no_grad()
                except Exception:
                    torch = None
                    _ctx = contextlib.nullcontext()
                with _ctx:
                    s = (q[:, :, -1:].float() @ k.float().transpose(-1, -2)) / (
                        q.shape[-1] ** 0.5)
                    if attn_mask is not None:
                        if attn_mask.ndim == 4:
                            m = attn_mask[:, :, -1:]
                        elif attn_mask.ndim == 3:
                            m = attn_mask[:, -1:]
                        elif attn_mask.ndim == 2:
                            m = attn_mask[-1:]
                        else:
                            raise RuntimeError(
                                f"unexpected SDPA attn_mask ndim {attn_mask.ndim} "
                                f"shape {tuple(attn_mask.shape)}")
                        _is_bool = (attn_mask.dtype == torch.bool
                                    if torch is not None else
                                    str(attn_mask.dtype) in ("torch.bool", "bool"))
                        if _is_bool:
                            s = s.masked_fill(~m, float("-inf"))
                        else:
                            s = s + m.to(s.dtype)
                    if record:
                        cap.append(s.softmax(-1)[:, :, 0, :].detach().cpu())
                if ablate is not None:
                    merged = _ablation_mask(q, k, attn_mask, ablate, _st, id(cap))
                    if merged is not None:
                        return real_F.scaled_dot_product_attention(q, k, v, merged, **kw)
            return real_F.scaled_dot_product_attention(q, k, v, attn_mask, **kw)

    return _Proxy()


def install_attention_capture(att_mod, capture_list_getter, ablate=None, record=True):
    """Wrap `att_mod.F` with make_attention_proxy (factorial pattern)."""
    att_mod.F = make_attention_proxy(capture_list_getter, att_mod.F,
                                     ablate=ablate, record=record)


class StretchTailRefusal(ValueError):
    """Tail-short refusal for freeze-trunc/delete-abs/trunc plans: the
    manipulation is undefined for this (short) item. Unlike other plan
    refusals this is an expected panel condition, handled by feeding
    the BASE stream and marking the item unapplied (paired denominators
    already restrict to applied items)."""


def stretch_plan(kind, frames, tend_requested, gt_len_full, end_min, end_max):
    """Pure plan for one judged item (sec.66). Returns dict with tend_eff
    (clipped Tend_GT frames), ins (insert/delete point), insert_len,
    delete_len, manip_tend (last manipulated-stream GT index)."""
    if kind == "0":
        if int(frames) != 0:
            raise ValueError("kind 0 requires frames 0")
        return {"kind": "0", "ins": None, "insert_len": 0, "delete_len": 0,
                "tend_eff": None, "manip_tend": None}
    if kind not in ("freeze", "silence", "freeze-trunc", "delete", "delete-abs",
                    "trunc", "rate-slow"):
        raise ValueError(f"unknown stretch kind {kind!r}")
    if kind in ("delete", "delete-abs", "rate-slow"):
        if int(frames) != 0:
            raise ValueError(f"{kind} requires frames 0")
    elif kind == "trunc":
        if int(frames) != 25:
            raise ValueError("trunc requires frames 25")
    elif int(frames) not in (25, 50):
        raise ValueError(f"{kind} requires frames 25 or 50")
    tend_eff = clip_trim(tend_requested, gt_len_full)
    if tend_eff <= 0:
        raise ValueError(f"stretch plan degenerate: tend_eff={tend_eff}")
    if kind == "rate-slow":
        # sec.71b: uniform 1.25x warp, duplicate every 4th frame; no ins
        return {"kind": kind, "ins": None, "insert_len": 0, "delete_len": 0,
                "tend_eff": tend_eff,
                "manip_tend": tend_eff + tend_eff // 4}
    if kind == "trunc":
        # sec.71b: cut last K=25 speech frames, no insertion (paired with
        # freeze-trunc: same missing content, Tend_manip = Tend_orig - K)
        if tend_eff <= 25:
            raise StretchTailRefusal(
                f"trunc needs tend_eff > 25: tend_eff={tend_eff}")
        return {"kind": kind, "ins": None, "insert_len": 0, "delete_len": 0,
                "trunc_len": 25, "tend_eff": tend_eff,
                "manip_tend": tend_eff - 25}
    ins = clip_trim(trim_length(0.5, end_min, end_max), tend_eff)
    if ins <= 0 or ins >= tend_eff:
        raise ValueError(f"stretch plan degenerate: tend_eff={tend_eff} ins={ins}")
    if kind == "delete":
        d = int(round(0.25 * tend_eff))
        if d <= 0 or ins + d >= tend_eff:
            raise ValueError(f"delete plan degenerate: tend_eff={tend_eff} ins={ins} D={d}")
        return {"kind": kind, "ins": ins, "insert_len": 0, "delete_len": d,
                "tend_eff": tend_eff, "manip_tend": tend_eff - d}
    if kind == "delete-abs":
        # sec.71: fixed absolute deletion D=25 frames at the midpoint
        d = 25
        if ins + d >= tend_eff:
            raise StretchTailRefusal(
                f"delete-abs needs ins+25 < tend_eff: tend_eff={tend_eff} ins={ins}")
        return {"kind": kind, "ins": ins, "insert_len": 0, "delete_len": d,
                "tend_eff": tend_eff, "manip_tend": tend_eff - d}
    k = int(frames)
    if kind == "freeze-trunc" and tend_eff - ins <= k:
        raise StretchTailRefusal(
            f"freeze-trunc needs tail after insert: tend_eff={tend_eff} ins={ins} K={k}")
    manip = tend_eff if kind == "freeze-trunc" else tend_eff + k
    return {"kind": kind, "ins": ins, "insert_len": k, "delete_len": 0,
            "tend_eff": tend_eff, "manip_tend": manip}


def stretch_stream(gt, plan, silence_frames=None):
    """Assemble the manipulated GT stream (without trailing silence)
    for a plan from stretch_plan. `gt` is the full encoded GT latent;
    frames after tend_eff are never read. silence_frames: (K, C) tensor
    required iff kind == silence (caller supplies encoded silence)."""
    import torch
    ins = plan["ins"]
    tend_eff = plan["tend_eff"]
    kind = plan.get("kind")
    if kind in ("freeze", "silence", "freeze-trunc"):
        k = plan["insert_len"]
        if kind == "freeze":
            block = gt[ins - 1:ins].repeat(k, 1)
        elif kind == "silence":
            if silence_frames is None or int(silence_frames.shape[0]) != k:
                raise ValueError("silence kind needs silence_frames of length K")
            block = silence_frames
        else:  # freeze-trunc
            block = gt[ins - 1:ins].repeat(k, 1)
        tail_end = tend_eff - k if kind == "freeze-trunc" else tend_eff
        return torch.cat([gt[:ins], block, gt[ins:tail_end]], 0)
    if kind in ("delete", "delete-abs"):
        d = plan["delete_len"]
        return torch.cat([gt[:ins], gt[ins + d:tend_eff]], 0)
    if kind == "trunc":
        return gt[:plan["manip_tend"]]
    if kind == "rate-slow":
        # duplicate every 4th frame (indices 3,7,11,...): 1.25x duration;
        # count of duplicates = tend_eff//4, so len == plan manip_tend
        idx = []
        for i in range(tend_eff):
            idx.append(i)
            if i % 4 == 3:
                idx.append(i)
        return gt[torch.tensor(idx, dtype=torch.long)]
    raise ValueError(f"unknown stretch kind {kind!r}")


def stretch_endpoint(logits, manip_tend, tend_eff, ins, insert_len,
                     silence_len=25):
    """j_fire + clock offsets + manip-window firing (sec.66).

    j_fire: first index with logit > -1 (strict); None = censored
    (never fires in the recorded run). d_orig/d_manip are offsets of
    j_fire from the original/manipulated Tend clocks (last-GT index
    convention as in silence_endpoint). Window fields reuse
    silence_endpoint at manip_tend.
    """
    j = next((i for i, v in enumerate(logits) if v > -1.0), None)
    out = {"j_fire": j,
           "d_orig": (j - (tend_eff + 1)) if j is not None and tend_eff is not None else None,
           "d_manip": (j - (manip_tend + 1)) if j is not None and manip_tend is not None else None,
           "fire_during_insert": None}
    if ins is not None and insert_len:
        seg = logits[ins + 1:ins + insert_len + 1]
        if any(v > -1.0 for v in seg):
            out["fire_during_insert"] = True
        elif len(seg) >= insert_len:
            out["fire_during_insert"] = False
        # else: insert segment censored by run length -> None (unknown)
    if manip_tend is not None:
        ep = silence_endpoint(logits, manip_tend, silence_len)
        out["window_fired"] = ep["window_fired"]
        out["window_censored"] = ep["window_censored"]
        out["logit_silence_k3"] = ep["logit_silence_k3"]
        out["logit_silence_k6"] = ep["logit_silence_k6"]
        out["logit_silence_k12"] = ep["logit_silence_k12"]
    else:
        out.update({"window_fired": None, "window_censored": None,
                    "logit_silence_k3": None, "logit_silence_k6": None,
                    "logit_silence_k12": None})
    return out


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__, file=sys.stderr)
        return 2
    evaluator, rest = os.path.realpath(argv[0]), argv[1:]
    out = _own(rest, "--tf-out")
    items_path = _own(rest, "--items")
    trim_content_end = ("--trim-content-end" in rest
                        and _arg(rest, "--trim-content-end") == "1")
    trim_frac, silence_n = parse_tf_v3_flags(rest)
    stretch_kind, stretch_frames = parse_tf_stretch_flags(rest)
    attn_enabled, attn_out = parse_attn_flags(rest)
    ablate_spec, ablate_width = parse_ablate_flags(rest)
    ablate = None
    if ablate_spec is not None:
        ablate = {"layers_heads": ablate_spec, "width": ablate_width}
    proxy_on = attn_enabled or ablate is not None
    attn_dir = os.path.join(out, attn_out)
    if float(_arg(rest, "--eos-threshold")) < SILENCED:
        print(f"--eos-threshold must be >= {SILENCED:g} (head silenced)", file=sys.stderr)
        return 4
    if any(a.startswith(("--cfg=", "--seed=", "--lang-mode=")) for a in rest) \
            or rest.count("--cfg") != 1 or rest.count("--seed") != 1 or rest.count("--lang-mode") != 1:
        print("a TF run is made for exactly ONE guidance value, ONE seed and ONE "
              "language mode, all given explicitly", file=sys.stderr)
        return 4
    if "--base-text-control" in rest:
        print("--base-text-control is not supported in a TF run", file=sys.stderr)
        return 4
    if _arg(rest, "--cfg") != "2" or _arg(rest, "--seed") != "11" or _arg(rest, "--lang-mode") != "true":
        print("TF sec.64 is preregistered for --cfg 2 --seed 11 --lang-mode true only",
              file=sys.stderr)
        return 4
    if os.path.exists(out):
        print(f"{out} exists", file=sys.stderr)
        return 6
    manifest_path = _arg(rest, "--manifest")
    rows = [json.loads(l) for l in open(manifest_path) if l.strip()]
    # Replicate the pinned evaluator's assign_prompts exactly: rows without
    # prompt_audio get a deterministic same-speaker mate; unpromptable rows
    # are skipped by the evaluator and must not enter the FIFO queues.
    def _select_prompt(row):
        audio = os.path.realpath(str(row["audio"]))
        prompt = row.get("prompt_audio")
        if not prompt:
            return None, "no_prompt_audio"
        if os.path.realpath(str(prompt)) == audio:
            return None, "prompt_is_target_recording"
        split = row.get("split") or {}
        if row.get("self_prompt") and split:
            ps, ts = split.get("prompt_s"), split.get("target_start_s")
            if ps is None or ts is None or float(ts) < float(ps):
                return None, "self_prompt_overlaps_target"
            return str(prompt), "self_split"
        if row.get("prompt_ipa") is not None and \
                str(row["prompt_ipa"]).strip() == str(row["ipa"]).strip():
            return None, "prompt_shares_target_text"
        return str(prompt), "explicit_independent"

    _by_spk = {}
    for r in rows:
        _by_spk.setdefault((str(r["language"]), str(r["speaker"])), []).append(r)
    _kept = []
    for r in rows:
        prompt, policy = _select_prompt(r)
        if prompt is None and policy == "no_prompt_audio":
            audio = os.path.realpath(str(r["audio"]))
            mates = sorted(
                (m for m in _by_spk[(str(r["language"]), str(r["speaker"]))]
                 if os.path.realpath(str(m["audio"])) != audio
                 and str(m["ipa"]).strip() != str(r["ipa"]).strip()),
                key=lambda m: m["filename"])
            if mates:
                digest = int(hashlib.sha256(
                    str(r["filename"]).encode()).hexdigest(), 16)
                prompt, policy = str(mates[digest % len(mates)]["audio"]), "speaker_mate"
        if prompt is None:
            continue
        _kept.append({**r, "prompt_audio": prompt, "prompt_policy": policy})
    rows = _kept
    items = {}
    for l in open(items_path):
        if l.strip():
            r = json.loads(l)
            items[r["id"].split("|")[1]] = r
    by_prompt = {}
    for r in rows:
        by_prompt.setdefault(str(r["prompt_audio"]), []).append(r)
    # Replicate the pinned evaluator's choose_rows order exactly (group by
    # language sorted, sha256(filename) order, duration window, per-language
    # cap): generation order is NOT manifest order (smoke r2 caught this
    # fail-closed). The armed-vs-trace filename check remains as the net.
    def _opt(name, default):
        return _arg(rest, name) if name in rest else default
    _langs = set()
    _lang_arg = _opt("--languages", "")
    if _lang_arg:
        _langs = {s for s in _lang_arg.split(",") if s}
    _per_lang = int(_opt("--per-language", "0"))
    _min_s = float(_opt("--min-seconds", "1.5"))
    _max_s = float(_opt("--max-seconds", "14.0"))
    _by_lang = {}
    for r in rows:
        if _langs and str(r["language"]) not in _langs:
            continue
        d = r.get("duration")
        if d is not None and not (_min_s <= float(d) <= _max_s):
            continue
        _by_lang.setdefault(str(r["language"]), []).append(r)
    ordered = []
    for lang in sorted(_by_lang):
        o = sorted(_by_lang[lang],
                   key=lambda r: hashlib.sha256(str(r["filename"]).encode()).hexdigest())
        ordered.extend(o[:_per_lang] if _per_lang else o)
    prompt_fifo = {}
    for r in ordered:
        prompt_fifo.setdefault(str(r["prompt_audio"]), []).append(r)
    os.makedirs(out)
    with open(os.path.join(out, "TF_MARKER.json"), "w", encoding="utf-8") as f:
        json.dump({"schema": "upb-tf-eos-marker/1", "evaluator_args": rest,
                   "ordered_filenames": [r["filename"] for r in ordered],
                   "trim_content_end": trim_content_end,
                   "trim_frac": trim_frac, "silence_continue": silence_n,
                   "stretch_kind": stretch_kind, "stretch_frames": stretch_frames,
                   "tf_eos_sha256": sha256_file(os.path.realpath(__file__)),
                   "evaluator_sha256": sha256_file(evaluator),
                   "items_sha256": sha256_file(items_path),
                   "manifest_sha256": sha256_file(manifest_path),
                   **({"attn": attn_enabled, "attn_out": attn_out,
                       "tf_attn_sha256": sha256_file(os.path.realpath(__file__))}
                      if attn_enabled else {}),
                   **({"ablate": {"spec": sorted(f"{l}:{h}" for l in ablate_spec
                                                  for h in ablate_spec[l]),
                                   "width": ablate_width,
                                   "mode": "terminal_prefix_mask"}}
                      if ablate is not None else {})}, f,
                  ensure_ascii=False, indent=1)
        f.flush()
        os.fsync(f.fileno())
    for p in (os.path.dirname(evaluator), _arg(rest, "--cpe-root"),
              _arg(rest, "--phoneme-root"), _arg(rest, "--pocket-root")):
        sys.path.insert(0, os.path.abspath(p))
    import numpy as np
    import torch
    import torch.nn.functional as Fn
    from hybrid.tts.phonemes import batch as serving

    state = {"armed": None, "step": 0, "voice_calls": 0, "logits": [],
             "arms": [], "refusals": [], "attn_current": None,
             "attn_counts": []}
    if proxy_on:
        import pocket_tts.modules.attention as _att_mod
        install_attention_capture(_att_mod, lambda: state["attn_current"],
                                  ablate=ablate, record=attn_enabled)

    def _save_attn_item(idx, calls):
        """Flush one item's captured calls to attn/item_{idx:05d}.npz.

        Per-call arrays (w{00000}.., float32 [batch, heads, kv]) plus
        call_shapes int64 [n_calls, 3] and kv_len alias. Heterogeneous
        shapes are expected: prompt-encoding calls (batch=1, fewer
        heads, long kv) interleave with generation calls (batch=2 CFG)
        in the armed window; analysis filters by call shape. Fails
        closed only on ndim != 3 captured tensors."""
        os.makedirs(attn_dir, exist_ok=True)
        arrays = []
        for _t in calls or []:
            arr = (_t.detach().cpu().numpy()
                   if hasattr(_t, "detach") else np.asarray(_t))
            if arr.ndim != 3:
                raise RuntimeError(
                    f"attn item {idx}: captured shape {tuple(arr.shape)} != [batch, heads, kv]")
            arrays.append(arr.astype(np.float32, copy=False))
        payload = {f"w{j:05d}": a for j, a in enumerate(arrays)}
        payload["call_shapes"] = np.array(
            [[a.shape[0], a.shape[1], a.shape[2]] for a in arrays],
            dtype=np.int64).reshape(len(arrays), 3)
        payload["kv_len"] = payload["call_shapes"][:, 2] if arrays else np.empty((0,), dtype=np.int64)
        payload["lengths"] = payload["kv_len"]
        np.savez(os.path.join(attn_dir, f"item_{idx:05d}.npz"), **payload)

    load = serving.PhonemeBatchTTS.load

    def load_tf(*a, **k):
        tts = load(*a, **k)
        fl = tts.flow

        def eos_hook(_m, inputs, output):
            z = inputs[0].detach().float().cpu()
            if z.ndim != 2 or z.shape[0] != 1 or output.numel() != 1:
                raise RuntimeError(f"unexpected EOS head call: {tuple(z.shape)}")
            state["logits"].append(float(output.detach().float().reshape(-1)[0]))

        fl.out_eos.register_forward_hook(eos_hook)

        def il_hook(module, inputs, output):
            if state["armed"] is None:
                return None
            gt = state["armed"]["gt"]
            k = state["step"]
            state["step"] += 1
            if k == 0 or k - 1 >= len(gt):
                return None
            R = inputs[0].shape[0]
            g = gt[k - 1].to(module.weight.dtype)
            x = g.view(1, 1, -1).expand(R, 1, -1).contiguous()
            return Fn.linear(x, module.weight, module.bias)

        fl.input_linear.register_forward_hook(il_hook)
        orig_vl = tts.voice_latents

        def encode_gt(audio_path):
            from pocket_tts.data.audio import audio_read
            from pocket_tts.data.audio_utils import convert_audio
            try:
                wav, sr = audio_read(audio_path)
            except Exception:
                import soundfile as sf
                x, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
                wav = torch.from_numpy(x.T.copy())
            wav = wav.mean(0, keepdim=True) if wav.dim() == 2 else wav[None]
            wav = convert_audio(wav, sr, tts.sr, 1)
            return _normalize(wav)

        def _normalize(wav_1ch):
            with torch.no_grad():
                raw = tts.mimi.encode_to_latent(wav_1ch[None].to(fl.bos_emb.device).float())[0]
            if raw.shape[-1] != fl.ldim:
                raise RuntimeError(f"GT latent dim {raw.shape[-1]} != ldim {fl.ldim}")
            return (raw.float() - fl.emb_mean.float()) / fl.emb_std.float()

        _silence_cache = {}

        def silence_latents(n):
            """First n normalized latents of digital silence (once/run).

            n<=37 uses the historical 3 s source (sec.64-71 cells
            unchanged); larger n (sec.71b trunc trailing 50) uses a
            separate 6 s source so existing cells stay bit-identical.
            """
            if n > 37:
                if "lat_long" not in _silence_cache:
                    from pocket_tts.data.audio_utils import convert_audio
                    wav = convert_audio(torch.zeros(1, int(tts.sr * 6)), tts.sr, tts.sr, 1)
                    _silence_cache["lat_long"] = _normalize(wav)
                lat = _silence_cache["lat_long"]
            else:
                if "lat" not in _silence_cache:
                    from pocket_tts.data.audio_utils import convert_audio
                    wav = convert_audio(torch.zeros(1, int(tts.sr * 3)), tts.sr, tts.sr, 1)
                    _silence_cache["lat"] = _normalize(wav)
                lat = _silence_cache["lat"]
            if n > lat.shape[0]:
                raise RuntimeError(
                    f"encoded silence has {lat.shape[0]} frames < requested {n}")
            return lat[:n]

        def vl_wrap(path):
            state["voice_calls"] += 1
            out_v = orig_vl(path)
            if state["voice_calls"] == 1:
                return out_v  # generation-parity probe: disarmed
            if attn_enabled and state["attn_current"] is not None:
                # previous item's generation is done: flush + disarm
                # before any GT encoding for the next item runs
                _prev = len(state["arms"]) - 1
                _save_attn_item(_prev, state["attn_current"])
                state["attn_counts"][_prev] = len(state["attn_current"])
                state["attn_current"] = None
            queue = prompt_fifo.get(str(path), [])
            if not queue:
                state["refusals"].append(
                    {"prompt": str(path), "candidates": 0})
                raise RuntimeError(f"prompt {path} has no queued manifest row")
            row = queue.pop(0)
            stem = os.path.splitext(os.path.basename(str(row["audio"])))[0]
            if stem not in row["filename"]:
                state["refusals"].append(
                    {"prompt": str(path), "filename": row["filename"],
                     "audio_stem": stem, "reason": "audio stem not in filename"})
                raise RuntimeError(
                    f"GT audio stem {stem} not in filename {row['filename']}")
            gt = encode_gt(row["audio"])
            gt_len_full = int(gt.shape[0])
            trim_len_val = None
            trim_requested = None
            sil_len = 0
            it = items.get(row["filename"])
            stretch_info = {"stretch_kind": stretch_kind,
                            "stretch_frames": stretch_frames, "ins": None,
                            "insert_len": 0, "delete_len": 0, "manip_tend": None,
                            "tend_eff": None, "stretch_applied": False,
                            "tail_refused": False}
            if stretch_kind != "0":
                if it is not None and it.get("end_min") is not None \
                        and it.get("end_max") is not None:
                    n_req = trim_length(1.0, it["end_min"], it["end_max"])
                    if n_req <= 0:
                        raise RuntimeError(
                            f"trim length {n_req} for {row['filename']}")
                    try:
                        plan = stretch_plan(stretch_kind, stretch_frames, n_req,
                                            gt_len_full, it["end_min"], it["end_max"])
                    except StretchTailRefusal:
                        # short item: freeze-trunc undefined -> feed the BASE
                        # stream (Tend trim + sil25), mark unapplied; the
                        # paired readout denominator excludes it by design.
                        trim_requested = n_req
                        trim_len_val = clip_trim(n_req, gt_len_full)
                        gt = torch.cat([gt[:trim_len_val], silence_latents(25)], 0)
                        sil_len = 25
                        stretch_info["tail_refused"] = True
                        stretch_info["tend_eff"] = trim_len_val
                        stretch_info["ins"] = clip_trim(
                            trim_length(0.5, it["end_min"], it["end_max"]),
                            trim_len_val)
                    except ValueError as e:
                        raise RuntimeError(f"stretch plan refused for {row['filename']}: {e}")
                    else:
                        sil_block = (silence_latents(stretch_frames)
                                     if stretch_kind == "silence" else None)
                        stream = stretch_stream(gt, plan, sil_block)
                        # sec.71b trunc: trailing silence >= K+25 so the
                        # original Tend stays observable past manip end
                        trail = 50 if stretch_kind == "trunc" else 25
                        gt = torch.cat([stream, silence_latents(trail)], 0)
                        sil_len = trail
                        trim_requested = n_req
                        trim_len_val = plan["manip_tend"]
                        stretch_info.update(plan)
                        stretch_info["stretch_applied"] = True
            elif trim_frac is not None:
                if it is not None and it.get("end_min") is not None \
                        and it.get("end_max") is not None:
                    n_req = trim_length(trim_frac, it["end_min"], it["end_max"])
                    if n_req <= 0:
                        raise RuntimeError(
                            f"trim length {n_req} for {row['filename']}")
                    trim_requested = n_req
                    trim_len_val = clip_trim(n_req, gt_len_full)
                    gt = gt[:trim_len_val]
                    if silence_n > 0:
                        gt = torch.cat([gt, silence_latents(silence_n)], 0)
                        sil_len = silence_n
            elif trim_content_end:
                if it is not None and it.get("end_max") is not None:
                    n_req = int(round(float(it["end_max"]) * FPS))
                    if n_req <= 0:
                        raise RuntimeError(
                            f"trim length {n_req} for {row['filename']}")
                    trim_requested = n_req
                    trim_len_val = clip_trim(n_req, gt_len_full)
                    gt = gt[:trim_len_val]
            state["armed"] = {"filename": row["filename"], "gt": gt,
                              "logit_start": len(state["logits"])}
            if proxy_on:
                state["attn_current"] = []
                state["attn_counts"].append(0)
            state["step"] = 0
            state["arms"].append({"filename": row["filename"],
                                  "gt_len": (trim_len_val if trim_len_val is not None
                                             else gt_len_full),
                                  "gt_len_full": gt_len_full,
                                  "trim_len": trim_len_val,
                                  "trim_requested": trim_requested,
                                  "silence_len": sil_len,
                                  "trim_frac": trim_frac,
                                  "speech_found": (it.get("speech_found")
                                                   if it else None),
                                  **stretch_info,
                                  "logit_start": len(state["logits"])})
            return out_v

        tts.voice_latents = vl_wrap
        state["tts"] = tts
        return tts

    serving.PhonemeBatchTTS.load = staticmethod(load_tf)
    import runpy
    ev_rest = strip_own_flags(rest)
    sys.argv = [evaluator] + ev_rest
    rc, crash = 0, None
    try:
        runpy.run_path(evaluator, run_name="__main__")
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    except BaseException as e:
        rc, crash = 1, e
    ev_out = _arg(rest, "--out")
    receipt = {"schema": "upb-tf-eos/1", "evaluator_rc": rc,
               "crash": repr(crash) if crash else None,
               "voice_calls": state["voice_calls"],
               "trim_frac": trim_frac, "silence_continue": silence_n,
               "stretch_kind": stretch_kind, "stretch_frames": stretch_frames,
               "tf_eos_sha256": sha256_file(os.path.realpath(__file__)),
               "refusals": state["refusals"], "n_logits": len(state["logits"])}
    attn_flush_failed = False
    if attn_enabled and state["attn_current"] is not None and state["arms"]:
        _last = len(state["arms"]) - 1
        try:
            _save_attn_item(_last, state["attn_current"])
            state["attn_counts"][_last] = len(state["attn_current"])
        except Exception as _e:
            receipt["attn_error"] = repr(_e)
            attn_flush_failed = True
        state["attn_current"] = None
    if attn_enabled:
        receipt["attn"] = True
        receipt["attn_out"] = attn_out
        receipt["attn_calls_total"] = int(sum(state["attn_counts"]))
        receipt["tf_attn_sha256"] = sha256_file(os.path.realpath(__file__))
    if ablate is not None:
        receipt["ablate"] = {
            "spec": sorted(f"{l}:{h}" for l in ablate_spec for h in ablate_spec[l]),
            "width": ablate_width, "mode": "terminal_prefix_mask"}
    ok = (rc == 0 and crash is None and not attn_flush_failed
          and not state["refusals"]
          and os.path.exists(os.path.join(ev_out, "eos_traces.jsonl"))
          and os.path.exists(os.path.join(ev_out, "results.json")))
    if ok:
        traces = [json.loads(l) for l in open(os.path.join(ev_out, "eos_traces.jsonl"))]
        arms = state["arms"]
        if len(arms) != len(traces):
            receipt["error"] = f"arms {len(arms)} != traces {len(traces)}"
            ok = False
    if ok:
        receipt["n_trimmed"] = sum(1 for a in state["arms"]
                                    if a.get("trim_len") is not None)
        receipt["n_silenced"] = sum(1 for a in state["arms"]
                                     if a.get("silence_len", 0) > 0)
        # legacy field: v3 trim paths only (for stretch runs trim_len is
        # manip_tend, so this comparison would mis-measure clipping;
        # use n_stretch_clipped there)
        receipt["n_trim_clipped"] = sum(
            1 for a in state["arms"]
            if a.get("stretch_kind", "0") == "0"
            and a.get("trim_requested") is not None
            and a.get("trim_len") is not None
            and a["trim_requested"] > a["trim_len"])
        if trim_frac is not None and receipt["n_trimmed"] == 0:
            receipt["error"] = "trim-frac run trimmed no item (no judged items?)"
            ok = False
        if silence_n > 0 and receipt["n_silenced"] == 0:
            receipt["error"] = "silence-continue run fed silence to no item"
            ok = False
        receipt["n_stretched"] = sum(1 for a in state["arms"]
                                      if a.get("stretch_applied"))
        receipt["n_stretch_unapplied"] = sum(
            1 for a in state["arms"] if not a.get("stretch_applied")) \
            if stretch_kind != "0" else 0
        receipt["n_stretch_tail_refused"] = sum(
            1 for a in state["arms"] if a.get("tail_refused")) \
            if stretch_kind != "0" else 0
        receipt["n_stretch_clipped"] = sum(
            1 for a in state["arms"]
            if a.get("stretch_applied")
            and a.get("trim_requested") is not None
            and a.get("tend_eff") is not None
            and a["trim_requested"] > a["tend_eff"])
        if stretch_kind != "0" and receipt["n_stretched"] == 0:
            receipt["error"] = "stretch run manipulated no item (no judged items?)"
            ok = False
    if ok:
        import eos_replay as er
        if er.FPS != FPS:
            receipt["error"] = f"eos_replay FPS {er.FPS} != tf_eos FPS {FPS}"
            ok = False
        bounds = {}
        trows = []
        for i, (arm, tr) in enumerate(zip(state["arms"], traces)):
            if arm["filename"] != tr["filename"]:
                receipt["error"] = (f"armed/trace filename mismatch at item {i}: "
                                    f"{arm['filename']} != {tr['filename']}")
                ok = False
                break
            lo = arm["logit_start"]
            hi = (state["arms"][i + 1]["logit_start"] if i + 1 < len(state["arms"])
                  else len(state["logits"]))
            exact = state["logits"][lo:hi]
            ref = tr["eos"]
            if len(exact) != len(ref) or any(
                    round(a, 3) != b for a, b in zip(exact, ref)):
                receipt["error"] = (f"hook/trace mismatch at item {i} "
                                    f"{arm['filename']}")
                ok = False
                break
            it = items.get(arm["filename"])
            frames, fired, _ = er.stop_frame(exact, -1.0, countdown=1)
            if it is None or it.get("end_min") is None or it.get("end_max") is None:
                cls = "unjudged"
            else:
                cls = er.classify(frames, fired, it["end_min"], it["end_max"])
            if arm.get("stretch_applied"):
                ep = stretch_endpoint(exact, arm.get("manip_tend"),
                                      arm.get("tend_eff"), arm.get("ins"),
                                      arm.get("insert_len", 0),
                                      arm.get("silence_len", 0))
            else:
                ep = silence_endpoint(exact, arm.get("trim_len"),
                                      arm.get("silence_len", 0))
            trows.append({"filename": arm["filename"], "cls": cls,
                          "stop_frame": int(frames) if fired else None,
                          "fired": bool(fired), "gt_len": arm["gt_len"],
                          "gt_len_full": arm.get("gt_len_full"),
                          "trim_len": arm.get("trim_len"),
                          "trim_requested": arm.get("trim_requested"),
                          "silence_len": arm.get("silence_len", 0),
                          "trim_frac": arm.get("trim_frac"),
                          "speech_found": arm.get("speech_found"),
                          "stretch_kind": arm.get("stretch_kind"),
                          "stretch_frames": arm.get("stretch_frames"),
                          "stretch_applied": bool(arm.get("stretch_applied")),
                          "tail_refused": bool(arm.get("tail_refused")),
                          "ins": arm.get("ins"),
                          "insert_len": arm.get("insert_len", 0),
                          "delete_len": arm.get("delete_len", 0),
                          "trunc_len": arm.get("trunc_len"),
                          "manip_tend": arm.get("manip_tend"),
                          "tend_eff": arm.get("tend_eff"),
                          "j_fire": ep.get("j_fire"),
                          "d_orig": ep.get("d_orig"),
                          "d_manip": ep.get("d_manip"),
                          "fire_during_insert": ep.get("fire_during_insert"),
                          "window_fired": ep["window_fired"],
                          "window_censored": ep["window_censored"],
                          "logit_silence_k3": ep["logit_silence_k3"],
                          "logit_silence_k6": ep["logit_silence_k6"],
                          "logit_silence_k12": ep["logit_silence_k12"],
                          "logits_exact": [float(v) for v in exact],
                          "n_frames_run": len(exact),
                          "tend_frames": (0.5 * (it["end_min"] + it["end_max"]) * er.FPS
                                          if it and it.get("end_min") is not None
                                          and it.get("end_max") is not None else None),
                          **({"attn_calls": int(state["attn_counts"][i]),
                              "attn_file": f"item_{i:05d}.npz"}
                             if attn_enabled else {})})
        if attn_enabled and ok and (
                len(state["attn_counts"]) != len(trows)
                or any(int(c) == 0 for c in state["attn_counts"])):
            receipt["error"] = ("attn capture produced zero calls for an "
                                f"item (counts={state['attn_counts']})")
            ok = False
        if ok:
            from collections import Counter
            receipt["cls_counts"] = dict(Counter(r["cls"] for r in trows))
            receipt["n_items"] = len(trows)
            with open(os.path.join(out, "tf_traces.jsonl"), "w") as f:
                for r in trows:
                    f.write(json.dumps(r) + "\n")
            bounds = {r["filename"]: r for r in trows if r["tend_frames"] is not None}
            receipt["cap_stratum"] = sum(1 for r in trows if r["n_frames_run"] >= 375)
    receipt["status"] = "COMPLETE" if ok and "error" not in receipt else "FAILED"
    with open(os.path.join(out, "TF_RECEIPT.json"), "w") as f:
        json.dump(receipt, f, indent=1)
    print(json.dumps({"status": receipt["status"], "evaluator_rc": rc,
                      "cls_counts": receipt.get("cls_counts"),
                      "error": receipt.get("error")}))
    return 0 if receipt["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
