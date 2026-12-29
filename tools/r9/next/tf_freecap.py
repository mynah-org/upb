#!/usr/bin/env python3
"""Free-running probe capture for variant-(a) evaluation (2026-12-25):
derived from tf_probe.py; --free-capture records residual layers +
z_pre_eos + generated-latent Z per evaluator generation (no GT
injection, no arming; item boundaries at voice_latents calls after the
parity probe). Otherwise identical fail-closed plumbing.

M1 progress-probe TF capture (BD_PREREG, 2026-12-24): tf_attn.py with
additive --probe residual-stream capture (layers --probe-layers, per-step
hidden vectors + z_pre_eos, disarmed outside armed TF generation), donor
GT modes --suffix-swap / --target-mismatch, and rate-fast stretch.
Absent --probe, behaviour is tf_attn's. Original tf_attn docstring follows.

Teacher-forced EOS counterfactual (SUPERVISED_TRACK sec.64).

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
                 "trunc", "rate-slow", "rate-fast")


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
    if kind in ("delete", "delete-abs", "rate-slow", "rate-fast") and frames != 0:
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


def parse_probe_flags(rest):
    """(probe_on, layers, suffix_swap, target_mismatch) from own flags.

    --probe bare; --probe-layers VALUE comma-separated layer indices
    (0..23, unique); --suffix-swap / --target-mismatch bare donor-GT
    modes (mutually exclusive, require --probe). Fail-closed refusals
    mirror parse_attn_flags. Absent = (False, default layers, False,
    False): no capture, tf_attn behaviour unchanged.
    """
    for flag in ("--probe", "--suffix-swap", "--target-mismatch", "--free-capture"):
        if any(a.startswith(flag + "=") for a in rest):
            raise SystemExit(f"{flag} takes no value; give it bare")
    for flag in ("--probe", "--suffix-swap", "--target-mismatch", "--free-capture"):
        if rest.count(flag) > 1:
            raise SystemExit(f"{flag} must be given at most once")
    probe_on = "--probe" in rest
    layers = (4, 8, 12, 16, 20, 23)
    if "--probe-layers" in rest:
        if not probe_on:
            raise SystemExit("--probe-layers requires --probe (M1)")
        raw = _arg(rest, "--probe-layers")
        try:
            vals = [int(v) for v in raw.split(",") if v.strip() != ""]
        except ValueError:
            raise SystemExit(f"--probe-layers not an int list: {raw!r}")
        if not vals or len(set(vals)) != len(vals) or any(v < 0 or v > 23 for v in vals):
            raise SystemExit(f"--probe-layers must be unique ints in 0..23, got {raw!r}")
        layers = tuple(sorted(vals))
    suffix_swap = "--suffix-swap" in rest
    target_mismatch = "--target-mismatch" in rest
    if suffix_swap and target_mismatch:
        raise SystemExit("--suffix-swap and --target-mismatch are mutually exclusive")
    if (suffix_swap or target_mismatch) and not probe_on:
        raise SystemExit("donor GT modes require --probe (M1)")
    free_capture = "--free-capture" in rest
    if free_capture and not probe_on:
        raise SystemExit("--free-capture requires --probe")
    if free_capture and (suffix_swap or target_mismatch):
        raise SystemExit("--free-capture is mutually exclusive with donor GT modes")
    return probe_on, layers, suffix_swap, target_mismatch, free_capture


def make_attention_proxy(capture_list_getter, real_F):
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
    """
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
                if k.shape[1] != q.shape[1]:
                    # GQA broadcast: SDPA accepts grouped k/v heads; the
                    # capture recompute must expand them to query heads
                    # (found by test_attn_proxy_fidelity.py, 2026-12-28).
                    if q.shape[1] % k.shape[1] or v.shape[1] != k.shape[1]:
                        raise RuntimeError(
                            f"unexpected SDPA head mismatch: q{tuple(q.shape)} "
                            f"k{tuple(k.shape)} v{tuple(v.shape)}")
                    _rep = q.shape[1] // k.shape[1]
                    k_cap = k.repeat_interleave(_rep, dim=1)
                else:
                    k_cap = k
                try:
                    import torch
                    _ctx = torch.no_grad()
                except Exception:
                    torch = None
                    _ctx = contextlib.nullcontext()
                with _ctx:
                    s = (q[:, :, -1:].float() @ k_cap.float().transpose(-1, -2)) / (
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
                    cap.append(s.softmax(-1)[:, :, 0, :].detach().cpu())
            return real_F.scaled_dot_product_attention(q, k, v, attn_mask, **kw)

    return _Proxy()


def install_attention_capture(att_mod, capture_list_getter):
    """Wrap `att_mod.F` with make_attention_proxy (factorial pattern)."""
    att_mod.F = make_attention_proxy(capture_list_getter, att_mod.F)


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
                    "trunc", "rate-slow", "rate-fast"):
        raise ValueError(f"unknown stretch kind {kind!r}")
    if kind in ("delete", "delete-abs", "rate-slow", "rate-fast"):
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
    if kind == "rate-fast":
        # 0.8x warp: drop every 5th frame; manip_tend = kept count
        return {"kind": kind, "ins": None, "insert_len": 0, "delete_len": 0,
                "tend_eff": tend_eff,
                "manip_tend": tend_eff - tend_eff // 5}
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
    if kind == "rate-fast":
        idx = [i for i in range(tend_eff) if i % 5 != 4]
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
    probe_enabled, probe_layers, suffix_swap, target_mismatch, free_capture = \
        parse_probe_flags(rest)
    if (suffix_swap or target_mismatch or free_capture) and (stretch_kind != "0"
                                              or trim_frac is not None
                                              or trim_content_end):
        print("donor GT modes cannot combine with stretch/trim flags",
              file=sys.stderr)
        return 4
    attn_dir = os.path.join(out, attn_out)
    probe_dir = os.path.join(out, "probe")
    if not free_capture and float(_arg(rest, "--eos-threshold")) < SILENCED:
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
                      if attn_enabled else {})}, f,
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
             "attn_counts": [], "attn_free_counts": [],
             "probe_current": None, "probe_z": None,
             "probe_Z": None,
             "probe_counts": []}
    if attn_enabled:
        import pocket_tts.modules.attention as _att_mod
        install_attention_capture(_att_mod, lambda: state["attn_current"])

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

    def _save_probe_item(idx, per_layer, zlist, zgen=None):
        """Flush one item's residual capture to probe/item_{idx:05d}.npz:
        L{L} float16 [steps, batch, d] per captured layer + z_pre_eos
        float16 [steps, d], each with its il_hook step tags (L{L}_steps,
        z_steps). Step-tagged (smoke: z had one extra call vs layers);
        analysis intersects on tags. Fail-closed only on 0 steps."""
        os.makedirs(probe_dir, exist_ok=True)
        payload = {}
        n0 = None
        for L in probe_layers:
            tagged = per_layer.get(L, [])
            if not tagged:
                raise RuntimeError(f"probe item {idx}: layer {L} captured 0 steps")
            tagged = sorted(tagged, key=lambda kv: kv[0])
            a = np.stack([t.detach().cpu().numpy() for _s, t in tagged]).astype(np.float16)
            payload[f"L{L}"] = a
            payload[f"L{L}_steps"] = np.array([s for s, _t in tagged], dtype=np.int64)
            n0 = a.shape[0] if n0 is None else n0
        zt = sorted(zlist or [], key=lambda kv: kv[0])
        if zt:
            payload["z_pre_eos"] = np.stack(
                [t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)
                 for _s, t in zt]).astype(np.float16)
            payload["z_steps"] = np.array([s for s, _t in zt], dtype=np.int64)
        else:
            payload["z_pre_eos"] = np.zeros((0, 0), dtype=np.float16)
            payload["z_steps"] = np.zeros((0,), dtype=np.int64)
        if zgen:
            _zt = sorted(zgen, key=lambda kv: kv[0])
            payload["Z"] = np.stack(
                [t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)
                 for _s, t in _zt]).astype(np.float16)
            payload["Z_steps"] = np.array([s for s, _t in _zt], dtype=np.int64)
        payload["layers"] = np.array(probe_layers, dtype=np.int64)
        np.savez(os.path.join(probe_dir, f"item_{idx:05d}.npz"), **payload)
        return int(n0 or 0)

    load = serving.PhonemeBatchTTS.load

    def load_tf(*a, **k):
        tts = load(*a, **k)
        fl = tts.flow

        def eos_hook(_m, inputs, output):
            z = inputs[0].detach().float().cpu()
            if z.ndim != 2 or z.shape[0] != 1 or output.numel() != 1:
                raise RuntimeError(f"unexpected EOS head call: {tuple(z.shape)}")
            state["logits"].append(float(output.detach().float().reshape(-1)[0]))
            if probe_enabled and state["probe_z"] is not None:
                state["probe_z"].append((state["step"] - 1, z[0]))

        fl.out_eos.register_forward_hook(eos_hook)

        def il_hook(module, inputs, output):
            if free_capture and state["probe_current"] is not None:
                state["step"] += 1
                x = inputs[0].detach()
                if x.ndim == 3 and x.shape[1] == 1 and state["probe_Z"] is not None:
                    state["probe_Z"].append(
                        (state["step"] - 1, x[:, 0, :].float().cpu()))
                return None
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
        if probe_enabled:
            _layers = fl.transformer.layers
            for _L in probe_layers:
                def _mk(L):
                    def _hook(_m, _inp, out):
                        if state["probe_current"] is None:
                            return None
                        x = out.detach()
                        if x.ndim != 3 or x.shape[1] != 1:
                            return None  # generation steps only (seq==1)
                        state["probe_current"][L].append(
                            (state["step"] - 1, x[:, 0, :].float().cpu()))
                        return None
                    return _hook
                _layers[_L].register_forward_hook(_mk(_L))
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
            if probe_enabled and state["probe_current"] is not None:
                _prev = (len(state["probe_counts"]) if free_capture
                         else len(state["arms"]) - 1)
                _n = _save_probe_item(_prev, state["probe_current"],
                                      state["probe_z"],
                                      state.get("probe_Z"))
                state["probe_counts"].append(_n)
                state["probe_current"] = None
                state["probe_z"] = None
                state["probe_Z"] = None
            if free_capture:
                # Attn arming mirrors the probe flush above: the previous
                # free item's calls are saved at this boundary and a fresh
                # list is armed for the item about to generate. (Before
                # this fix the free branch returned before the TF attn
                # code below, so --attn captured zero calls in free mode
                # while still reporting attn=true: silent no-op.)
                if attn_enabled and state["attn_current"] is not None:
                    _prev_a = len(state["attn_free_counts"])
                    _save_attn_item(_prev_a, state["attn_current"])
                    state["attn_free_counts"].append(len(state["attn_current"]))
                    state["attn_current"] = None
                state["probe_current"] = {L: [] for L in probe_layers}
                state["probe_z"] = []
                state["probe_Z"] = []
                state["step"] = 0
                if attn_enabled:
                    state["attn_current"] = []
                return out_v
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
            donor_filename = None
            if suffix_swap or target_mismatch:
                _mates = sorted(
                    (m for m in _by_spk.get((str(row["language"]),
                                             str(row["speaker"])), [])
                     if m["filename"] != row["filename"]),
                    key=lambda m: m["filename"])
                if not _mates:
                    raise RuntimeError(
                        f"donor GT mode: no same-speaker mate for {row['filename']}")
                _donor = _mates[0]
                donor_filename = _donor["filename"]
                gt_donor = encode_gt(_donor["audio"])
                if target_mismatch:
                    gt = gt_donor
                else:
                    _cut = int(0.7 * gt.shape[0])
                    _ntail = gt.shape[0] - _cut
                    _idx = [(_cut + _i) % gt_donor.shape[0]
                            for _i in range(_ntail)]
                    _tail = gt_donor[torch.tensor(_idx, dtype=torch.long)]
                    gt = torch.cat([gt[:_cut], _tail], 0)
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
            if attn_enabled:
                state["attn_current"] = []
                state["attn_counts"].append(0)
            if probe_enabled:
                state["probe_current"] = {L: [] for L in probe_layers}
                state["probe_z"] = []
            state["step"] = 0
            state["arms"].append({"filename": row["filename"],
                                  "donor_filename": donor_filename,
                                  "probe_mode": ("suffix_swap" if suffix_swap else
                                                 "target_mismatch" if target_mismatch else None),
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
    ev_rest = []
    skip = False
    for a in rest:
        if skip:
            skip = False
            continue
        if a in ("--attn", "--probe", "--suffix-swap", "--target-mismatch", "--free-capture"):
            continue
        if a in ("--tf-out", "--items", "--trim-content-end",
                 "--trim-frac", "--silence-continue",
                 "--stretch-kind", "--stretch-frames", "--attn-out",
                 "--probe-layers"):
            skip = True
            continue
        ev_rest.append(a)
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
    if attn_enabled and free_capture and state["attn_current"] is not None:
        _last_a = len(state["attn_free_counts"])
        try:
            _save_attn_item(_last_a, state["attn_current"])
            state["attn_free_counts"].append(len(state["attn_current"]))
        except Exception as _e:
            receipt["attn_error"] = repr(_e)
            attn_flush_failed = True
        state["attn_current"] = None
    if attn_enabled and state["attn_current"] is not None and state["arms"]:
        _last = len(state["arms"]) - 1
        try:
            _save_attn_item(_last, state["attn_current"])
            state["attn_counts"][_last] = len(state["attn_current"])
        except Exception as _e:
            receipt["attn_error"] = repr(_e)
            attn_flush_failed = True
        state["attn_current"] = None
    probe_flush_failed = False
    if probe_enabled and state["probe_current"] is not None and (state["arms"] or free_capture):
        _last = (len(state["probe_counts"]) if free_capture
                 else len(state["arms"]) - 1)
        try:
            _n = _save_probe_item(_last, state["probe_current"], state["probe_z"],
                                  state.get("probe_Z"))
            state["probe_counts"].append(_n)
        except Exception as _e:
            receipt["probe_error"] = repr(_e)
            probe_flush_failed = True
        state["probe_current"] = None
        state["probe_z"] = None
    if probe_enabled:
        receipt["probe"] = True
        receipt["probe_layers"] = list(probe_layers)
        receipt["probe_mode"] = ("suffix_swap" if suffix_swap else
                                 "target_mismatch" if target_mismatch else None)
        receipt["probe_steps_total"] = int(sum(state["probe_counts"]))
        receipt["free_capture"] = bool(free_capture)
        receipt["tf_probe_sha256"] = sha256_file(os.path.realpath(__file__))
    if attn_enabled:
        receipt["attn"] = True
        receipt["attn_out"] = attn_out
        receipt["attn_calls_total"] = int(sum(state["attn_counts"])
                                          + sum(state["attn_free_counts"]))
        receipt["attn_free_items"] = int(len(state["attn_free_counts"]))
        receipt["tf_attn_sha256"] = sha256_file(os.path.realpath(__file__))
    ok = (rc == 0 and crash is None and not attn_flush_failed
          and not probe_flush_failed
          and not state["refusals"]
          and os.path.exists(os.path.join(ev_out, "eos_traces.jsonl"))
          and os.path.exists(os.path.join(ev_out, "results.json")))
    if ok:
        traces = [json.loads(l) for l in open(os.path.join(ev_out, "eos_traces.jsonl"))]
        arms = state["arms"]
        if free_capture:
            if len(state["probe_counts"]) != len(traces):
                receipt["error"] = (f"free probe items {len(state['probe_counts'])} "
                                    f"!= traces {len(traces)}")
                ok = False
            else:
                receipt["n_free_items"] = len(traces)
                receipt["free_steps_total"] = int(sum(state["probe_counts"]))
            if attn_enabled:
                if len(state["attn_free_counts"]) != len(traces):
                    receipt["error"] = (f"free attn items {len(state['attn_free_counts'])} "
                                        f"!= traces {len(traces)}")
                    ok = False
                elif sum(state["attn_free_counts"]) == 0:
                    receipt["error"] = ("attn armed but captured zero calls in "
                                        "free-capture mode (arming regression)")
                    ok = False
        elif len(arms) != len(traces):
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
    if ok and not free_capture:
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
