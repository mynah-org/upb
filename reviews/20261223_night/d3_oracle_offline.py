"""D3 offline oracle: EOS-suppression counterfactual on head-silenced dumps.

For each dump item: replay the natural stop (eos_replay.stop_frame on the
exact dumped logits, threshold -1.0, countdown 1 -- the served rule), decode
the at-stop slice, and score completeness with the locked D2 threshold
(stit.ctc_tail.verify p_complete >= tau). Items whose at-stop slice is
measured incomplete ("premature") are re-decoded at stop+delta frames for
delta in {5,10,20,40} (and at the frame cap) and re-scored. The first delta
reaching completeness is the recovery point; aggregates give R_oracle per
delta, clean-recovery rates, extension harm on already-complete items, and
per-item Type1/Type2/Type3/Type4 labels (ROADMAP D3; see D3_DESIGN_NOTE.md
for the mapping rules and their heuristic parts).

Offline equivalence: the dump trajectory was generated with the EOS head
silenced (threshold 1e9) and generation never feeds the EOS logit back, so
the stored frames after the natural stop are exactly the frames a
suppression-until-(stop+delta) run would generate -- in CONDITION space.
The dump's stored z is the head input (the CFG-combined transformer output
feeding out_eos and flow_net; eos_dump.py hook), not the decoded latent:
slices are turned into wav by replaying the per-frame flow decode
(decode_fn(flow_net(z_t), noise_t)) and then the evaluator's whole-sequence
Mimi decode. The noise draws are replayed with the item seed, interleaved
exactly as in generation, on CPU: the CUDA randn stream of the original
GPU generation is NOT reproduced by a CPU stream, so suffix latents are
fresh draws from the same conditional, not the realised frames. See the
design note for every break condition this creates.

Refuses to run unless the D2 lock JSON has lock.status == LOCKED.
usage: cpu.sh d3_oracle_offline.py EOSDUMP_DIR PANEL_ITEMS_JSONL \
           MODEL_SNAPSHOT STIT_SRC LOCK_JSON OUT_JSON \
           [--deltas 5,10,20,40] [--threads 3] [--max-items N] \
           [--parent-model-dir P] [--checkpoint C] \
           [--pocket-root P] [--phoneme-root P]
MODEL_SNAPSHOT is the lv60 snapshot (vocab.json + weights), as in
freerun_decomp71b.py / d2_calib_battery.py. Decode dependencies (parent
model dir, checkpoint, pocket/phoneme roots) default to the values the
dump itself recorded (contract in evaluator_output.head_silenced.json,
arguments in EOS_DUMP.json); the flags override them.
"""
import hashlib
import json
import os
import statistics
import sys
from collections import Counter
from functools import partial

FPS = 12.5
SR16K = 16000
STOP_THRESHOLD = -1.0
STOP_COUNTDOWN = 1
DEFAULT_DELTAS = (5, 10, 20, 40)
# Heuristic clean/garble cuts (design note, branch rules): a recovered slice
# counts clean only with found speech and at most this trailing silence;
# a never-complete item is garble-suspect when its cap-slice prefix fit is
# worse than this bound. Raw quantities are stored per item so either cut
# can be remapped downstream without a rerun.
CLEAN_TAIL_MAX_S = 0.8
GARBLE_FIT_FULL_MAX = -0.5


# ---------------------------------------------------------------- pure helpers

def parse_deltas(text):
    """'5,10,20,40' -> sorted unique positive ints (pure)."""
    vals = sorted({int(x) for x in str(text).split(",") if x.strip()})
    if not vals or any(v <= 0 for v in vals):
        raise ValueError(f"bad --deltas {text!r}")
    return vals


def slice_frames(stop, delta, cap):
    """Frame count of the stop+delta slice, capped at the trajectory (pure)."""
    return max(0, min(int(stop) + int(delta), int(cap)))


def is_complete(score, tau):
    """Locked rule: measured p_complete >= tau (pure; abstain never complete)."""
    return score is not None and tau is not None and score >= tau


def clean_complete(score, tau, bounds, slice_s):
    """Complete AND clean tail (pure): found speech, tail silence bounded."""
    if not is_complete(score, tau):
        return False
    if not bounds or not bounds.get("speech_found"):
        return False
    tail = bounds.get("tail_silence_s")
    return tail is not None and tail <= CLEAN_TAIL_MAX_S


def first_recovery(scores_by_delta, tau, deltas):
    """First delta whose slice is complete; None when never (pure).
    scores_by_delta: {delta(int) -> score|None}."""
    for d in deltas:
        if is_complete(scores_by_delta.get(d), tau):
            return d
    return None


def classify_item(*, fired, stop, cap, offset_frames, p_at_stop, p_by_delta,
                  p_cap, clean_by_delta, cap_clean, at_stop_speech_found,
                  cap_fit_full, tau, deltas):
    """ROADMAP D3 type label for one item (pure; raw inputs always stored).

    NEVER_FIRED        rule never fired inside the trajectory (frame cap)
    EMPTY_STOP         fired at frame 0 (no frame kept)
    COMPLETE_AT_STOP   at-stop slice measured complete (Type4 subtype when
                       offset_frames < 0: stopped ahead of the GT clock)
    ABSTAIN_AT_STOP    at-stop slice unmeasured: premature status unknown
    TYPE1_RECOVERABLE  premature, complete at some delta (garble-tail flag
                       appended when the recovering slice is not clean)
    TYPE1_CAP_ONLY     premature, complete only at the frame cap
    TYPE2_UNRECOVERABLE premature, never complete, no garble evidence
    TYPE3_GARBLE_SUSPECT premature, never complete, garble evidence
                       (no speech at stop, or cap prefix fit below cut)
    """
    if not fired:
        return "NEVER_FIRED"
    if stop == 0:
        return "EMPTY_STOP"
    if p_at_stop is None:
        return "ABSTAIN_AT_STOP"
    if is_complete(p_at_stop, tau):
        return "COMPLETE_AT_STOP"
    rec = first_recovery(p_by_delta, tau, deltas)
    if rec is not None:
        return "TYPE1_RECOVERABLE" if clean_by_delta.get(rec) \
            else "TYPE1_RECOVERABLE_GARBLE_TAIL"
    if is_complete(p_cap, tau):
        return "TYPE1_CAP_ONLY" if cap_clean else "TYPE1_CAP_ONLY_GARBLE_TAIL"
    if (not at_stop_speech_found) or \
            (cap_fit_full is not None and cap_fit_full < GARBLE_FIT_FULL_MAX):
        return "TYPE3_GARBLE_SUSPECT"
    return "TYPE2_UNRECOVERABLE"


def aggregate(items, deltas, tau):
    """R_oracle / harm aggregates over per-item rows (pure).

    Denominators: premature = fired, non-empty stop, at-stop slice measured
    incomplete (the Type1/Type2/Type3 strata). Abstain-at-stop and empty-stop
    items are reported apart and never enter R_oracle. Recovery at delta is
    cumulative (complete at any delta' <= delta). Clean recovery additionally
    requires the recovering slice to pass clean_complete. Harm: among
    COMPLETE_AT_STOP items, the fraction incomplete at the largest-delta
    slice (extension garble), when that slice was scored.
    """
    prem, complete_stop, empty_rec = [], [], []
    type_counts = Counter()
    for it in items:
        t = it.get("type")
        type_counts[t] += 1
        if it.get("invalid"):
            continue
        if t == "COMPLETE_AT_STOP":
            complete_stop.append(it)
        elif t == "EMPTY_STOP":
            empty_rec.append(it)
        elif t and (t.startswith("TYPE1") or t.startswith("TYPE2")
                    or t.startswith("TYPE3")):
            prem.append(it)

    def cum(rows, delta, clean):
        n = 0
        for it in rows:
            rec = it.get("recovered_clean_at_delta" if clean
                         else "recovered_at_delta")
            if rec is not None and rec <= delta:
                n += 1
        return n

    n_prem = len(prem)
    r_oracle, r_clean = {}, {}
    for d in deltas:
        r_oracle[str(d)] = (cum(prem, d, False) / n_prem) if n_prem else None
        r_clean[str(d)] = (cum(prem, d, True) / n_prem) if n_prem else None
    cap_only = sum(1 for it in prem if it.get("type", "").startswith("TYPE1_CAP_ONLY"))
    r_cap = ((cum(prem, deltas[-1], False) + cap_only) / n_prem) if n_prem else None
    dmax = str(max(deltas)) if deltas else None
    harm_n = sum(1 for it in complete_stop
                 if it.get("slices", {}).get(dmax) is not None)
    harm = sum(1 for it in complete_stop
               if it.get("slices", {}).get(dmax) is not None
               and not is_complete(it["slices"][dmax].get("p_complete"), tau))
    tails = [it["slices"][dmax]["tail_silence_s"] for it in complete_stop
             if it.get("slices", {}).get(dmax, {}).get("tail_silence_s") is not None]
    return {
        "n_items": len(items),
        "n_invalid": sum(1 for it in items if it.get("invalid")),
        "type_counts": dict(type_counts),
        "n_premature_measured": n_prem,
        "n_complete_at_stop": len(complete_stop),
        "n_complete_at_stop_fast": sum(
            1 for it in complete_stop
            if it.get("offset_frames") is not None and it["offset_frames"] < 0),
        "n_empty_stop": len(empty_rec),
        "empty_stop_recovered_by_max_delta": sum(
            1 for it in empty_rec if it.get("recovered_at_delta") is not None),
        "R_oracle_by_delta": r_oracle,
        "R_oracle_clean_by_delta": r_clean,
        "R_oracle_incl_cap_only": r_cap,
        "recovered_at_delta_counts": dict(Counter(
            str(it.get("recovered_at_delta")) for it in prem)),
        "harm": {
            "n_complete_at_stop_scored_at_max_delta": harm_n,
            "n_became_incomplete_at_max_delta": harm,
            "rate": (harm / harm_n) if harm_n else None,
            "median_tail_silence_s_at_max_delta": (
                statistics.median(tails) if tails else None),
        },
    }


def panel_key(row):
    """Filename key of a panel-items row (pure): filename field, else the
    middle field of a pipe id (freerun_decomp71b.items_gt convention)."""
    fn = row.get("filename")
    if fn:
        return str(fn)
    parts = str(row.get("id") or "").split("|")
    return parts[1] if len(parts) >= 3 else None


def load_panel_items(path):
    """filename -> row (None tend tolerated; first occurrence wins). Pure-ish IO."""
    out = {}
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        k = panel_key(r)
        if k and k not in out:
            out[k] = r
    return out


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_args(argv):
    """Positional EOSDUMP ITEMS MODEL STIT LOCK OUT plus options (d2 style)."""
    opts = {"threads": 3, "deltas": list(DEFAULT_DELTAS), "max_items": 0,
            "parent_model_dir": None, "checkpoint": None,
            "pocket_root": None, "phoneme_root": None}
    positional = []
    i = 1
    while i < len(argv):
        a = argv[i]
        if a == "--threads":
            opts["threads"] = int(argv[i + 1]); i += 2
        elif a == "--deltas":
            opts["deltas"] = parse_deltas(argv[i + 1]); i += 2
        elif a == "--max-items":
            opts["max_items"] = int(argv[i + 1]); i += 2
        elif a == "--parent-model-dir":
            opts["parent_model_dir"] = argv[i + 1]; i += 2
        elif a == "--checkpoint":
            opts["checkpoint"] = argv[i + 1]; i += 2
        elif a == "--pocket-root":
            opts["pocket_root"] = argv[i + 1]; i += 2
        elif a == "--phoneme-root":
            opts["phoneme_root"] = argv[i + 1]; i += 2
        else:
            positional.append(a); i += 1
    if len(positional) != 6:
        raise SystemExit(
            "usage: d3_oracle_offline.py EOSDUMP_DIR PANEL_ITEMS_JSONL "
            "MODEL_SNAPSHOT STIT_SRC LOCK_JSON OUT_JSON [--deltas 5,10,20,40] "
            "[--threads 3] [--max-items N] [--parent-model-dir P] "
            "[--checkpoint C] [--pocket-root P] [--phoneme-root P]")
    return positional, opts


def _write_out(path, payload):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1, ensure_ascii=False)


def _arg_value(args_list, name):
    """Value after `--name` in a recorded argument list, else None."""
    if name in args_list:
        i = args_list.index(name)
        if i + 1 < len(args_list):
            return args_list[i + 1]
    return None


def resolve_decode_deps(dump_dir, opts):
    """Decode dependencies from the dump's own records (pure-ish IO).

    Returns (deps dict, recorded generation config). The dump marker
    EOS_DUMP.json holds the evaluator arguments (roots, checkpoint);
    evaluator_output.head_silenced.json holds the contract (parent model
    dir + sha, checkpoint path + sha + weights choice) and the effective
    config (temp, n_steps). Flag overrides win. Missing pieces stay None
    here and fail closed in preflight.
    """
    deps = {"parent_model_dir": opts["parent_model_dir"],
            "checkpoint": opts["checkpoint"],
            "pocket_root": opts["pocket_root"],
            "phoneme_root": opts["phoneme_root"]}
    gen = {"temp": 0.3, "n_steps": 1, "weights": "raw",
           "gen_source": "defaults(temp=0.3,n_steps=1)"}
    marker = os.path.join(dump_dir, "EOS_DUMP.json")
    if os.path.exists(marker):
        try:
            args_list = json.load(open(marker, encoding="utf-8")).get("arguments") or []
        except Exception:
            args_list = []
        deps["parent_model_dir"] = deps["parent_model_dir"] or _arg_value(args_list, "--model-dir")
        deps["checkpoint"] = deps["checkpoint"] or _arg_value(args_list, "--checkpoint")
        deps["pocket_root"] = deps["pocket_root"] or _arg_value(args_list, "--pocket-root")
        deps["phoneme_root"] = deps["phoneme_root"] or _arg_value(args_list, "--phoneme-root")
        deps["weights"] = _arg_value(args_list, "--weights")
    ev = os.path.join(dump_dir, "evaluator_output.head_silenced.json")
    if os.path.exists(ev):
        try:
            res = json.load(open(ev, encoding="utf-8"))
        except Exception:
            res = {}
        contract = res.get("contract") or {}
        parent = contract.get("parent_model") or {}
        ckpt = contract.get("checkpoint") or {}
        deps["parent_model_dir"] = deps["parent_model_dir"] or parent.get("dir")
        deps["checkpoint"] = deps["checkpoint"] or ckpt.get("path")
        deps["parent_model_sha256"] = parent.get("model_sha256")
        deps["checkpoint_sha256"] = ckpt.get("sha256")
        eff = res.get("effective_config") or {}
        if eff.get("temp") is not None:
            gen["temp"] = float(eff["temp"])
        if eff.get("n_steps") is not None:
            gen["n_steps"] = int(eff["n_steps"])
        if ckpt.get("weights"):
            gen["weights"] = str(ckpt["weights"])
        gen["gen_source"] = "evaluator_output.head_silenced.json effective_config"
    if deps.get("weights") in ("ema", "raw"):
        gen["weights"] = deps["weights"]
    return deps, gen


def trace_key(rec):
    return (str(rec.get("condition")), str(rec.get("filename")),
            int(rec.get("seed") or 0))


def load_traces(dump_dir):
    """eos_traces.jsonl keyed by (condition, filename, seed); {} if absent."""
    path = os.path.join(dump_dir, "eos_traces.jsonl")
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            out[trace_key(r)] = [float(v) for v in r.get("eos") or []]
    return out


def verify_logits(logits, trace, decimals=3):
    """split_log idea per item: recorded logits must round to the trace.

    Returns None when verified, else a short reason string (pure)."""
    if trace is None:
        return "missing_eos_trace"
    if len(trace) > len(logits):
        return "trace_longer_than_dump"
    for i, (a, b) in enumerate(zip(logits, trace)):
        if round(float(a), decimals) != round(float(b), decimals):
            return f"logit_trace_mismatch@{i}"
    return None


def main(argv):
    ((dump_dir, items_path, model_dir, stit_src, lock_path, out_path),
     opts) = _parse_args(argv)
    deltas = opts["deltas"]
    reasons = Counter()
    deps, gen = resolve_decode_deps(dump_dir, opts)
    meta = {"eosdump_dir": dump_dir, "panel_items": items_path,
            "model_snapshot": model_dir, "stit_src": stit_src,
            "lock_json": lock_path, "deltas": deltas,
            "stop_rule": {"threshold": STOP_THRESHOLD,
                          "countdown": STOP_COUNTDOWN, "fps": FPS},
            "generation": gen,
            "decode_deps": {k: deps.get(k) for k in
                            ("parent_model_dir", "checkpoint", "pocket_root",
                             "phoneme_root", "parent_model_sha256",
                             "checkpoint_sha256")},
            "clean_tail_max_s": CLEAN_TAIL_MAX_S,
            "garble_fit_full_max": GARBLE_FIT_FULL_MAX,
            "noise_policy": "per-item torch.manual_seed(item seed), then "
                            "interleaved randn*sqrt(temp) + flow decode on "
                            "CPU (CUDA stream of the GPU generation is not "
                            "reproduced; suffixes are fresh draws)"}

    def fail_precondition(why):
        reasons["failed_precondition"] += 1
        _write_out(out_path, {"status": "FAILED_PRECONDITION", "meta": meta,
                              "reasons": dict(reasons),
                              "precondition_failure": why, "items": [],
                              "aggregate": None})
        print(json.dumps({"status": "FAILED_PRECONDITION", "reason": why,
                          "reasons": dict(reasons)}))
        return 2

    # ---- preflight (fail closed) ----
    for key, p in (("eosdump_missing", dump_dir),
                   ("panel_items_missing", items_path),
                   ("model_missing", model_dir),
                   ("vocab_missing", os.path.join(model_dir, "vocab.json")),
                   ("stit_missing", stit_src),
                   ("lock_missing", lock_path)):
        if not p or not os.path.exists(p):
            return fail_precondition(f"{key}:{p}")
    if not os.path.exists(os.path.join(dump_dir, "dump_index.jsonl")):
        return fail_precondition("dump_index_missing")
    if not os.path.exists(os.path.join(dump_dir, "eos_traces.jsonl")):
        return fail_precondition("eos_traces_missing")
    dump_status_path = os.path.join(dump_dir, "eos_dump.json")
    if os.path.exists(dump_status_path):
        try:
            ds = json.load(open(dump_status_path, encoding="utf-8")).get("status")
        except Exception:
            ds = None
        if ds != "COMPLETE":
            return fail_precondition(f"eos_dump_status:{ds}")
    else:
        return fail_precondition("eos_dump_json_missing")
    # D2 lock gate: refuse unless LOCKED with a numeric threshold.
    try:
        lock_doc = json.load(open(lock_path, encoding="utf-8"))
    except Exception as exc:
        return fail_precondition(f"lock_unreadable:{type(exc).__name__}")
    lock = lock_doc.get("lock") or {}
    tau = lock.get("threshold_p_complete")
    if lock.get("status") != "LOCKED" or tau is None:
        return fail_precondition(
            f"lock_not_locked:status={lock.get('status')},tau={tau}")
    tau = float(tau)
    meta["lock"] = {"status": lock.get("status"), "tau": tau,
                    "recall": lock.get("recall"),
                    "false_complete": lock.get("false_complete"),
                    "lock_sha256": sha256_file(lock_path)}
    # Decode dependencies must resolve before any scoring.
    parent_dir = deps.get("parent_model_dir")
    ckpt_path = deps.get("checkpoint")
    if not parent_dir or not os.path.isdir(parent_dir):
        return fail_precondition(f"parent_model_dir_missing:{parent_dir}")
    for name in ("model.yaml", "model.safetensors", "tokenizer.json"):
        if not os.path.exists(os.path.join(parent_dir, name)):
            return fail_precondition(f"parent_model_file_missing:{name}")
    if not ckpt_path or not os.path.exists(ckpt_path):
        return fail_precondition(f"checkpoint_missing:{ckpt_path}")
    if deps.get("pocket_root") and not os.path.isdir(deps["pocket_root"]):
        return fail_precondition(f"pocket_root_missing:{deps['pocket_root']}")
    if deps.get("phoneme_root") and not os.path.isdir(deps["phoneme_root"]):
        return fail_precondition(f"phoneme_root_missing:{deps['phoneme_root']}")
    if deps.get("checkpoint_sha256"):
        got = sha256_file(ckpt_path)
        meta["decode_deps"]["checkpoint_sha256_file"] = got
        if got != deps["checkpoint_sha256"]:
            return fail_precondition("checkpoint_sha256_mismatch")
    if deps.get("parent_model_sha256"):
        got = sha256_file(os.path.join(parent_dir, "model.safetensors"))
        meta["decode_deps"]["parent_model_sha256_file"] = got
        if got != deps["parent_model_sha256"]:
            return fail_precondition("parent_model_sha256_mismatch")

    # ---- heavy imports inside main (module stays torch-free) ----
    try:
        sys.path.insert(0, os.path.abspath(stit_src))
        if deps.get("pocket_root"):
            sys.path.insert(0, os.path.abspath(deps["pocket_root"]))
        if deps.get("phoneme_root"):
            sys.path.insert(0, os.path.abspath(deps["phoneme_root"]))
        _next = os.environ.get("UPB_NEXT_DIR") or os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..", "..", "experiments", "r9", "next")
        sys.path.insert(0, os.path.abspath(_next))
        import eos_replay as er
        from stit.ctc_tail import expected_phones, map_phones, verify
        from stit.speech_bounds import measure as bounds_measure
        import numpy as np
        import torch
        from scipy.signal import resample_poly
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
    except Exception as exc:
        return fail_precondition(f"import_failed:{type(exc).__name__}:{exc}")
    assert abs(er.FPS - FPS) < 1e-9
    torch.set_grad_enabled(False)
    torch.set_num_threads(opts["threads"])

    # lv60 completeness stack (same as freerun_decomp71b / d2).
    vocab = {k: int(v) for k, v in
             json.load(open(os.path.join(model_dir, "vocab.json"))).items()}
    blank = int(vocab.get("<pad>", 0))
    fx = Wav2Vec2FeatureExtractor.from_pretrained(model_dir)
    ctc_model = Wav2Vec2ForCTC.from_pretrained(model_dir).eval()

    # ---- decode stack: parent pocket model + checkpoint flow overlay ----
    try:
        from hybrid.tts.phonemes import batch as serving
        from pocket_tts.models import flow_lm as F
        from pocket_tts.modules.stateful_module import init_states
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model_state = dict(ck["model"])
        if gen["weights"] == "ema":
            if not ck.get("ema"):
                return fail_precondition("checkpoint_has_no_ema")
            for k, v in ck["ema"].items():
                group, name = k.split(".", 1)
                if group != "model":
                    continue
                if name not in model_state:
                    return fail_precondition(f"ema_tensor_missing:{k}")
                model_state[name] = v.detach().cpu().to(model_state[name].dtype)
        flow_state = {k.removeprefix("flow_lm."): v for k, v in model_state.items()
                      if k.startswith("flow_lm.")}
        if not flow_state:
            return fail_precondition("checkpoint_has_no_flow_tensors")
        n_bins = int(flow_state["conditioner.embed.weight"].shape[0]) - 1
        tts = serving.PhonemeBatchTTS.load(
            parent_dir, device="cpu",
            tokenizer=str(os.path.join(parent_dir, "tokenizer.json")),
            n_bins=n_bins, temp=gen["temp"], cfg=2.0, n_steps=gen["n_steps"],
            max_frames=375)
        tts.flow.load_state_dict(flow_state, strict=True)
        decode_fn = {"lsd": F.lsd_decode, "flow_matching": F.ot_decode,
                     "drifting": F.drifting_decode,
                     "pointwise": F.pointwise_decode}[tts.flow.flow_type]
        ratio = int(tts.ratio)
        dtype = tts.flow.bos_emb.dtype
    except SystemExit:
        raise
    except Exception as exc:
        return fail_precondition(f"decode_stack_failed:{type(exc).__name__}:{exc}")

    def flow_latents(z_np, seed):
        """Normalised latents [T,ldim] for condition rows z_np (evidence path).

        Noise interleaving mirrors generation exactly on this device:
        manual_seed(seed); per frame randn*sqrt(temp) then flow decode."""
        torch.manual_seed(int(seed))
        out = []
        for t in range(z_np.shape[0]):
            z = torch.from_numpy(z_np[t]).to(dtype).view(1, -1)
            noise = (gen["temp"] ** 0.5) * torch.randn(1, tts.flow.ldim, dtype=z.dtype)
            out.append(decode_fn(partial(tts.flow.flow_net, z), noise,
                                 gen["n_steps"])[0].detach().float().cpu())
        if not out:
            return torch.zeros(0, tts.flow.ldim)
        return torch.stack(out, dim=0)

    def mimi_decode(lat_raw):
        """Whole-sequence Mimi decode of lat_raw [N,ldim], evaluator form."""
        if lat_raw.shape[0] == 0:
            return np.zeros(0, dtype=np.float32)
        mstate = init_states(tts.mimi, 1, (lat_raw.shape[0] + 2) * ratio)
        audio = tts.mimi.decode_from_latent(lat_raw[None].to(dtype), mstate)
        return audio[0, 0].detach().float().cpu().numpy().copy()

    def to16k(x24):
        if len(x24) == 0:
            return np.zeros(0, dtype=np.float32)
        return resample_poly(x24, SR16K, int(tts.sr)).astype("float32") \
            if int(tts.sr) != SR16K else x24.astype("float32")

    # ---- dump index, traces, panel items ----
    index_rows = [json.loads(x) for x in
                  open(os.path.join(dump_dir, "dump_index.jsonl"),
                       encoding="utf-8") if x.strip()]
    if opts["max_items"] and opts["max_items"] > 0:
        index_rows = index_rows[:opts["max_items"]]
    traces = load_traces(dump_dir)
    panel = load_panel_items(items_path)
    meta["n_index_rows"] = len(index_rows)

    # ---- z-semantics probe on the first readable dump (fail closed) ----
    eos_in = getattr(getattr(tts.flow, "out_eos", None), "in_features", None)
    meta["flow"] = {"ldim": int(tts.flow.ldim), "out_eos_in_features": eos_in,
                    "flow_type": str(tts.flow.flow_type),
                    "mimi_frame_rate": float(tts.mimi.frame_rate),
                    "sample_rate": int(tts.sr)}
    probe_z = None
    for r in index_rows:
        p = os.path.join(dump_dir, r.get("file") or "")
        if os.path.exists(p):
            try:
                probe_z = np.load(p)["z"]
                break
            except Exception:
                continue
    if probe_z is None or probe_z.ndim != 2:
        return fail_precondition("no_readable_dump_npz_for_probe")
    zw = int(probe_z.shape[1])
    if eos_in is not None and zw == int(eos_in):
        z_semantics = "condition"      # head input: flow-net conditioning
    elif zw == int(tts.flow.ldim) and (eos_in is None or zw != int(eos_in)):
        z_semantics = "latent_raw_assumed"   # mimi-ready latents (unverified)
    else:
        return fail_precondition(
            f"z_width_unrecognised:{zw} (ldim={tts.flow.ldim},eos_in={eos_in})")
    meta["z_semantics"] = z_semantics
    meta["z_width"] = zw
    try:
        z0 = torch.from_numpy(probe_z[:2].astype("float32")).to(dtype)
        if z_semantics == "condition":
            lat0 = flow_latents(probe_z[:2], int(index_rows[0].get("seed") or 11))
            lat_raw0 = lat0 * tts.flow.emb_std.detach().cpu() \
                + tts.flow.emb_mean.detach().cpu()
        else:
            lat_raw0 = z0.float()
        _ = mimi_decode(lat_raw0)
        _ = ctc_model(**fx(np.zeros(SR16K // 2, dtype="float32"),
                           sampling_rate=SR16K, return_tensors="pt"))
    except Exception as exc:
        return fail_precondition(f"decode_probe_failed:{type(exc).__name__}:{exc}")

    def score_slice(x16, ids, n_phones):
        """(p_complete|None, evidence, reason|None, bounds) for one slice."""
        bounds = bounds_measure(x16, SR16K)
        speech_end = bounds.get("speech_end_s_est")
        tail = None
        if bounds.get("speech_found") and speech_end is not None and len(x16):
            tail = round(len(x16) / SR16K - float(speech_end), 3)
        binfo = {"speech_found": bool(bounds.get("speech_found")),
                 "speech_start_s": bounds.get("speech_start_s_est"),
                 "speech_end_s": speech_end,
                 "tail_silence_s": tail,
                 "effective_speech_s": bounds.get("effective_speech_s_est")}
        if not bounds.get("speech_found") or speech_end is None or len(x16) == 0:
            return None, {}, "no_speech", binfo
        inp = fx(x16, sampling_rate=SR16K, return_tensors="pt")
        with torch.no_grad():
            out = ctc_model(**inp)
        lp = torch.log_softmax(out.logits[0].float(), dim=-1).numpy()
        try:
            r = verify(lp, ids, blank, n_phones=n_phones)
        except Exception as exc:
            return None, {}, f"verify_error:{type(exc).__name__}", binfo
        ev = {k: r.get(k) for k in
              ("margin_raw", "margin_per_phone", "fit", "fit_full",
               "expected_missing", "k_hat", "L", "T", "tail_fit")}
        if r.get("status") != "MEASURED":
            return None, ev, f"verify_abstain:{r.get('reason') or r.get('status')}", binfo
        return float(r["p_complete"]), ev, None, binfo

    # ---- per-item loop (every failure counted, no silent skips) ----
    items_out = []
    for r in index_rows:
        fn = str(r.get("filename"))
        row = {"filename": fn, "condition": r.get("condition"),
               "seed": r.get("seed"), "language": r.get("language"),
               "speaker": r.get("speaker"), "invalid": False,
               "reasons": [], "slices": {}}

        def invalidate(why):
            row["invalid"] = True
            row["reasons"].append(why)
            reasons[why.split(":")[0].split("@")[0]] += 1
            items_out.append(row)

        npz_path = os.path.join(dump_dir, r.get("file") or "")
        if not os.path.exists(npz_path):
            invalidate("missing_npz")
            continue
        try:
            d = np.load(npz_path)
            z_np = np.asarray(d["z"], dtype="float32")
            logits = [float(v) for v in d["logit"]]
        except Exception as exc:
            invalidate(f"npz_read_error:{type(exc).__name__}")
            continue
        cap = len(logits)
        if z_np.ndim != 2 or z_np.shape[0] != cap or cap == 0 \
                or int(r.get("frames") or cap) != cap \
                or not np.isfinite(z_np).all() \
                or not np.isfinite(np.asarray(logits)).all():
            invalidate("bad_dump_npz")
            continue
        if int(z_np.shape[1]) != zw:
            invalidate("z_width_inconsistent")
            continue
        why = verify_logits(logits, traces.get(trace_key(r)))
        if why is not None:
            invalidate(why)
            continue
        stop, fired, _amb = er.stop_frame(logits, STOP_THRESHOLD,
                                          countdown=STOP_COUNTDOWN)
        prow = panel.get(fn) or {}
        tend = (float(prow["end_min"]) * FPS
                if prow.get("end_min") is not None else None)
        ipa = str(r.get("ipa") or prow.get("ipa") or "")
        row.update({"cap_frames": cap, "stop_frame": int(stop),
                    "fired": bool(fired), "tend_frames": tend,
                    "offset_frames": (stop - tend) if tend is not None else None,
                    "ipa_source": "dump_index" if r.get("ipa") else
                                  ("panel_items" if prow.get("ipa") else "missing")})
        if fn not in panel:
            row["reasons"].append("panel_item_missing")
            reasons["panel_item_missing"] += 1
        phones = [p for w in ipa.split() for p in expected_phones(w)]
        mapped = map_phones(phones, vocab) if phones else None
        ref_ok = bool(phones and mapped and not mapped["unmapped"]
                      and not mapped.get("dropped") and not mapped.get("collapsed")
                      and mapped["ids"])
        ids = [int(v) for v in mapped["ids"]] if ref_ok else []
        n_phones = len(phones)
        row["n_phones"] = n_phones
        # Latents once per item (full cap), then standalone slice decodes.
        try:
            if z_semantics == "condition":
                lat_norm = flow_latents(z_np, int(r.get("seed") or 11))
                lat_raw = lat_norm * tts.flow.emb_std.detach().cpu() \
                    + tts.flow.emb_mean.detach().cpu()
            else:
                lat_raw = torch.from_numpy(z_np).float()
        except Exception as exc:
            invalidate(f"flow_decode_error:{type(exc).__name__}")
            continue
        cache = {}

        def slice_entry(n_frames):
            if n_frames in cache:
                return cache[n_frames]
            if not ref_ok:
                ent = {"frames": n_frames, "p_complete": None,
                       "complete": False, "clean": False,
                       "reason": "abstain_mapping", "speech_found": None,
                       "speech_end_s": None, "tail_silence_s": None,
                       "fit_full": None, "expected_missing": None}
            else:
                try:
                    x16 = to16k(mimi_decode(lat_raw[:n_frames]))
                    p, ev, why_s, binfo = score_slice(x16, ids, n_phones)
                except Exception as exc:
                    p, ev, why_s = None, {}, f"decode_error:{type(exc).__name__}"
                    binfo = {"speech_found": False, "speech_start_s": None,
                             "speech_end_s": None, "tail_silence_s": None,
                             "effective_speech_s": None}
                ent = {"frames": n_frames, "p_complete": p,
                       "complete": is_complete(p, tau),
                       "clean": clean_complete(p, tau, binfo,
                                               n_frames / FPS),
                       "reason": why_s,
                       "speech_found": binfo.get("speech_found"),
                       "speech_start_s": binfo.get("speech_start_s"),
                       "speech_end_s": binfo.get("speech_end_s"),
                       "tail_silence_s": binfo.get("tail_silence_s"),
                       "fit_full": ev.get("fit_full"),
                       "fit": ev.get("fit"),
                       "expected_missing": ev.get("expected_missing"),
                       "k_hat": ev.get("k_hat")}
                if why_s:
                    reasons[f"slice:{why_s.split(':')[0]}"] += 1
            cache[n_frames] = ent
            return ent

        stop_slice = slice_entry(int(stop))
        row["slices"]["0"] = stop_slice
        p0 = stop_slice["p_complete"]
        premature = bool(fired and stop > 0 and p0 is not None
                         and not is_complete(p0, tau))
        complete_stop = bool(fired and p0 is not None and is_complete(p0, tau))
        empty_stop = bool(fired and stop == 0)
        if premature or empty_stop:
            for dlt in deltas:
                row["slices"][str(dlt)] = slice_entry(
                    slice_frames(stop, dlt, cap))
        if complete_stop and deltas:
            row["slices"][str(max(deltas))] = slice_entry(
                slice_frames(stop, max(deltas), cap))
        cap_slice = slice_entry(cap)
        row["slices"]["cap"] = cap_slice
        p_by_delta = {dlt: row["slices"][str(dlt)]["p_complete"]
                      for dlt in deltas if str(dlt) in row["slices"]}
        clean_by_delta = {dlt: bool(row["slices"][str(dlt)]["clean"])
                          for dlt in deltas if str(dlt) in row["slices"]}
        rec = first_recovery(p_by_delta, tau, deltas)
        rec_clean = first_recovery(
            {dlt: (p_by_delta[dlt] if clean_by_delta.get(dlt) else None)
             for dlt in p_by_delta}, tau, deltas)
        row["recovered_at_delta"] = rec
        row["recovered_clean_at_delta"] = rec_clean
        row["type"] = classify_item(
            fired=bool(fired), stop=int(stop), cap=cap,
            offset_frames=row["offset_frames"], p_at_stop=p0,
            p_by_delta=p_by_delta, p_cap=cap_slice["p_complete"],
            clean_by_delta=clean_by_delta,
            cap_clean=bool(cap_slice["clean"]),
            at_stop_speech_found=bool(stop_slice.get("speech_found")),
            cap_fit_full=cap_slice.get("fit_full"),
            tau=tau, deltas=deltas)
        items_out.append(row)

    agg = aggregate(items_out, deltas, tau)
    payload = {"status": "COMPLETE" if agg["n_invalid"] == 0
               else "COMPLETE_WITH_ITEM_FAILURES",
               "meta": meta, "reasons": dict(reasons), "items": items_out,
               "aggregate": agg}
    _write_out(out_path, payload)
    print(json.dumps({"status": payload["status"], "tau": tau,
                      "n": agg["n_items"], "n_invalid": agg["n_invalid"],
                      "type_counts": agg["type_counts"],
                      "R_oracle": agg["R_oracle_by_delta"],
                      "R_oracle_clean": agg["R_oracle_clean_by_delta"],
                      "reasons": dict(reasons)}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
