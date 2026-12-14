#!/usr/bin/env python3
"""Fail-closed free-running evaluator for full UPB-native checkpoints.

Replaces the two historical runners (`run_upb_native_freerun.sh`, CPE-only overlay on the
English parent; `run_upb_native_joint_freerun.sh`, runtime-patched evaluator without a
prompt contract).  One full training checkpoint is the single source of truth: backbone
tensors, encoder tensors, encoder configuration, feature schema and language mapping are
all read from it.  Nothing is taken from a side file that could disagree with it.

Contract (any violation stops the run with status CONTRACT_VIOLATION and rc 2):

* parent identity: the base model and tokenizer hashes equal those recorded at training;
* backbone identity: after loading, every live backbone tensor equals the checkpoint
  tensor, and (for step > 0) the live backbone differs from the parent;
* encoder identity: strict load from the checkpoint's own `cpe` + `cpe_config`;
* feature schema: the imported featurizer's dimension and version match the checkpoint,
  and the imported sources equal the hashes recorded by the training run when available;
* language mapping: a requested language missing from the checkpoint mapping is an error
  unless `--unknown-language null` is given (then it is generated as null and counted);
* prompt contract: the voice prompt is never the target recording and never shares its
  text; rows without an admissible prompt are skipped and counted, not silently replaced;
* generation parity: the local generation loop (which also records the EOS trace) must
  reproduce the reference serving bridge on a probe row.

Outputs `results.json` (records compatible with `score_recognition.py` through
`prepare_recognition_input.py`), `eval_manifest.jsonl`, `eos_traces.jsonl` and `wav/`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from functools import partial
from pathlib import Path

SCHEMA = "upb-native-eval/2"
DEFAULT_CPE_ROOT = ("/home/gabriele/fable-upb-staging/cross-audit/audit/neon/neon-experiments-fixed/"
                    "exp2_contextual_factorized_encoder")


class ContractViolation(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True, help="full training checkpoint (.pt)")
    ap.add_argument("--model-dir", type=Path, required=True, help="immutable parent model directory")
    ap.add_argument("--pocket-root", type=Path, required=True)
    ap.add_argument("--phoneme-root", type=Path, required=True)
    ap.add_argument("--cpe-root", type=Path, default=Path(os.environ.get("UPB_CPE_ROOT", DEFAULT_CPE_ROOT)))
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--languages", default="", help="comma-separated; empty = all languages in the manifest")
    ap.add_argument("--per-language", type=int, default=0, help="rows per language (0 = all)")
    ap.add_argument("--min-seconds", type=float, default=1.5)
    ap.add_argument("--max-seconds", type=float, default=14.0)
    ap.add_argument("--cfg", type=float, action="append", default=None)
    ap.add_argument("--seed", type=int, action="append", default=None)
    ap.add_argument("--lang-mode", action="append", default=None, choices=("true", "null"))
    ap.add_argument("--unknown-language", choices=("error", "null"), default="error")
    ap.add_argument("--base-text-control", action="store_true",
                    help="also generate rows that carry an orthographic `text` with the unmodified parent")
    ap.add_argument("--temp", type=float, default=0.3)
    ap.add_argument("--eos-threshold", type=float, default=-1.0)
    ap.add_argument("--eos-countdown", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=240)
    ap.add_argument("--voice-sec", type=float, default=5.0)
    ap.add_argument("--weights", choices=("raw", "ema"), default="raw",
                    help="which weights of a revision-2 checkpoint to evaluate")
    ap.add_argument("--expect-arm", default="")
    ap.add_argument("--expect-step", type=int, default=-1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", action="store_true",
                    help="reuse the generations journalled by an interrupted run of the same evaluation (same "
                         "evaluator, checkpoint, manifest and decoding options); every generation is seeded on its "
                         "own, so a reused one equals a regenerated one")
    ap.add_argument("--yield-heartbeat", type=Path, action="append", default=[],
                    help="queue-worker heartbeat file(s) of lanes this evaluation gives way to")
    ap.add_argument("--yield-pattern", default="", help="regex on the heartbeat entry id that pauses this run")
    ap.add_argument("--yield-max-s", type=float, default=10800.0, help="total pause budget; then run regardless")
    return ap.parse_args()


# ----------------------------------------------------------------------------- pure parts (unit tested on CPU)

def select_prompt(row: dict) -> tuple[str | None, str]:
    """The row's own admissible prompt, or (None, reason). Never the target recording."""
    audio = os.path.realpath(str(row["audio"]))
    prompt = row.get("prompt_audio")
    if not prompt:
        return None, "no_prompt_audio"
    if os.path.realpath(str(prompt)) == audio:
        return None, "prompt_is_target_recording"
    split = row.get("split") or {}
    if row.get("self_prompt") and split:
        # same source recording, cut into a leading prompt and a later target: must not overlap in time
        ps, ts = split.get("prompt_s"), split.get("target_start_s")
        if ps is None or ts is None or float(ts) < float(ps):
            return None, "self_prompt_overlaps_target"
        return str(prompt), "self_split"
    if row.get("prompt_ipa") is not None and str(row["prompt_ipa"]).strip() == str(row["ipa"]).strip():
        return None, "prompt_shares_target_text"
    return str(prompt), "explicit_independent"


def assign_prompts(rows: list[dict], pool: list[dict] | None = None) -> tuple[list[dict], dict]:
    """Rows with a prompt that is a different recording with different text; the rest are counted by reason.

    Rows without an own prompt get a same-speaker mate whose recording and text both differ
    (two derived rows of one recording, e.g. an intervention pair, are never mates).
    """
    by_spk: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in (rows if pool is None else pool):
        by_spk[(str(r["language"]), str(r["speaker"]))].append(r)
    kept, skipped = [], defaultdict(int)
    for r in rows:
        prompt, policy = select_prompt(r)
        if prompt is None and policy == "no_prompt_audio":
            audio = os.path.realpath(str(r["audio"]))
            mates = sorted((m for m in by_spk[(str(r["language"]), str(r["speaker"]))]
                            if os.path.realpath(str(m["audio"])) != audio
                            and str(m["ipa"]).strip() != str(r["ipa"]).strip()),
                           key=lambda m: m["filename"])
            if mates:
                digest = int(hashlib.sha256(str(r["filename"]).encode()).hexdigest(), 16)
                prompt, policy = str(mates[digest % len(mates)]["audio"]), "speaker_mate"
            else:
                policy = "no_independent_mate"
        if prompt is None:
            skipped[policy] += 1
            continue
        kept.append({**r, "prompt_audio": prompt, "prompt_policy": policy})
    return kept, dict(skipped)


def choose_rows(rows: list[dict], languages: set[str], per_language: int, min_s: float, max_s: float) -> list[dict]:
    out = []
    by_lang: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if languages and str(r["language"]) not in languages:
            continue
        d = r.get("duration")
        if d is not None and not (min_s <= float(d) <= max_s):
            continue
        by_lang[str(r["language"])].append(r)
    for lang in sorted(by_lang):
        ordered = sorted(by_lang[lang], key=lambda r: hashlib.sha256(str(r["filename"]).encode()).hexdigest())
        out.extend(ordered[:per_language] if per_language else ordered)
    return out


def summarise(records: list[dict]) -> dict:
    import statistics
    table = {}
    for cond in sorted({r["condition"] for r in records}):
        sub = [r for r in records if r["condition"] == cond]
        ratios = [r["duration_ratio"] for r in sub if r.get("duration_ratio") is not None]
        table[cond] = {
            "n": len(sub),
            "cap_rate": sum(r["hit_max_frames"] for r in sub) / len(sub),
            "empty_rate": sum(r["frames"] == 0 for r in sub) / len(sub),
            "short_rate": sum((r.get("duration_ratio") or 1.0) < 0.5 for r in sub) / len(sub),
            "long_rate": sum((r.get("duration_ratio") or 1.0) > 1.6 for r in sub) / len(sub),
            "median_frames": statistics.median(r["frames"] for r in sub),
            "median_duration_ratio": statistics.median(ratios) if ratios else None,
            "by_language": {
                lang: {
                    "n": len(ls),
                    "cap_rate": sum(r["hit_max_frames"] for r in ls) / len(ls),
                    "empty_rate": sum(r["frames"] == 0 for r in ls) / len(ls),
                    "median_duration_ratio": statistics.median(
                        [r["duration_ratio"] for r in ls if r.get("duration_ratio") is not None] or [float("nan")]),
                }
                for lang in sorted({r["language"] for r in sub})
                for ls in [[r for r in sub if r["language"] == lang]]
            },
        }
    return table


# ----------------------------------------------------------------------------- torch parts

def compare_states(live: dict, reference: dict) -> dict:
    """Exact tensor comparison of two state dicts with identical keys."""
    import torch
    if set(live) != set(reference):
        missing = sorted(set(reference) - set(live))[:5]
        extra = sorted(set(live) - set(reference))[:5]
        raise ContractViolation(f"state key mismatch: missing={missing} unexpected={extra}")
    differ, num, den = 0, 0.0, 0.0
    for k in live:
        a = live[k].detach().float().cpu()
        b = reference[k].detach().float().cpu()
        if a.shape != b.shape:
            raise ContractViolation(f"shape mismatch at {k}: {tuple(a.shape)} vs {tuple(b.shape)}")
        if not torch.equal(a, b):
            differ += 1
            num += float((a - b).square().sum())
        den += float(b.square().sum())
    return {"tensors": len(live), "tensors_differing": differ, "relative_l2": (num / den) ** 0.5 if den else 0.0}


def state_digest(state: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode())
        h.update(state[k].detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def journal_fingerprint(args, evaluator_sha: str, manifest_sha: str) -> dict:
    """What must be equal for a journalled generation to be reusable (the per-record key adds condition, row, seed)."""
    st = Path(args.checkpoint).stat()
    return {"schema": SCHEMA, "evaluator_sha256": evaluator_sha, "manifest_sha256": manifest_sha,
            "checkpoint": str(Path(args.checkpoint).resolve()), "checkpoint_bytes": st.st_size,
            "checkpoint_mtime_ns": st.st_mtime_ns, "weights": args.weights, "temp": args.temp,
            "eos_threshold": args.eos_threshold, "eos_countdown": args.eos_countdown,
            "max_frames": args.max_frames, "voice_sec": args.voice_sec, "unknown_language": args.unknown_language}


def load_journal(path: Path, fingerprint: dict, out: Path):
    """-> ({(condition, filename, seed): entry}, sessions). Fail closed: a journal written under another
    fingerprint is refused; an entry whose audio is missing or altered, or a torn last line, is dropped."""
    if not path.exists():
        return {}, 0
    done, sessions, head = {}, 0, None
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if i == 0:
            head = e.get("fingerprint")
            if head != fingerprint:
                diff = sorted(k for k in set(head or {}) | set(fingerprint) if (head or {}).get(k) != fingerprint.get(k))
                raise SystemExit(f"the partial run in {path} was made under different settings ({diff}): not resumable")
        elif "session" in e:
            sessions += 1
        elif "record" in e:
            wav = out / e["record"]["wav_file"]
            if wav.exists() and sha256_file(wav) == e.get("wav_sha256"):
                done[(e["record"]["condition"], e["record"]["filename"], int(e["record"]["seed"]))] = e
    if head is None:
        raise SystemExit(f"{path} has no fingerprint line: not resumable")
    return done, sessions


def lane_busy(heartbeats, pattern: str) -> bool:
    """True while a listed queue-worker heartbeat is fresh, RUNNING and on an entry matching `pattern`."""
    import re
    for hb in heartbeats:
        try:
            j = json.loads(Path(hb).read_text())
            fresh = time.time() - Path(hb).stat().st_mtime < 600
        except (OSError, json.JSONDecodeError):
            continue
        if fresh and j.get("state") == "RUNNING" and re.search(pattern, str(j.get("entry", ""))):
            return True
    return False


def featurize_for_generation(cpe, ipa: str, language: str | None, boundary_events=None, boundary_known=None):
    """Call both legacy and native encoders without widening the legacy API."""
    if (boundary_events is None) != (boundary_known is None):
        raise ValueError("boundary_events and boundary_known must be supplied together")
    if boundary_events is None:
        return cpe.featurize_texts([ipa], languages=[language])
    return cpe.featurize_texts([ipa], languages=[language], boundary_events=[boundary_events],
                               boundary_known=[boundary_known])


def encode_for_generation(cpe, ipa: str, language: str | None, boundary_events=None, boundary_known=None):
    """Use the legacy encoder API unless typed metadata is actually present."""
    if (boundary_events is None) != (boundary_known is None):
        raise ValueError("boundary_events and boundary_known must be supplied together")
    if boundary_events is None:
        return cpe.encode_texts([ipa], languages=[language])
    return cpe.encode_texts([ipa], languages=[language], boundary_events=[boundary_events],
                            boundary_known=[boundary_known])


def validate_typed_panel(cpe, rows: list[dict]) -> None:
    """Validate all typed rows before the first prompt encoding or generation."""
    boundary_types = {"minor", "major", "question", "exclamation"}
    any_event = False
    for row in rows:
        name = row.get("filename")
        ipa_value = row.get("ipa")
        ipa = "" if ipa_value is None else str(ipa_value)
        events = row.get("boundary_events")
        known = row.get("boundary_known")
        if not ipa.strip():
            raise ContractViolation(f"typed row {name} has empty IPA")
        if not isinstance(events, list):
            raise ContractViolation(f"typed row {name} has no boundary_events list")
        if len(events) != len(ipa.split()):
            raise ContractViolation(f"typed row {name} boundary_events length does not match IPA words")
        if not isinstance(known, list) or len(known) != len(events) or any(not isinstance(x, bool) for x in known):
            raise ContractViolation(f"typed row {name} boundary_known length/type mismatch")
        if any(event is not None and not is_known for event, is_known in zip(events, known)):
            raise ContractViolation(f"typed row {name} has an event marked unknown")
        if any(event is not None and event not in boundary_types for event in events):
            raise ContractViolation(f"typed row {name} has an unknown boundary event")
        any_event = any_event or any(event is not None for event in events)
        try:
            featurize_for_generation(cpe, ipa, None, events, known)
        except (TypeError, ValueError, IndexError) as exc:
            raise ContractViolation(f"typed row {name} boundary contract invalid: {exc}") from exc
    if not any_event:
        raise ContractViolation("typed panel has no non-null boundary event")


def generate(flow_lm, cpe, ipa, voice_latents, *, language, mimi, cfg, temp, eos_threshold, eos_countdown,
             max_frames, seed, n_steps=1, boundary_events=None, boundary_known=None):
    """Same prefix layout, guidance, noise draw and EOS rule as the serving bridge, plus the EOS logit trace."""
    import numpy as np
    import torch
    import torch.nn.functional as Fn
    from pocket_tts.models import flow_lm as F
    from pocket_tts.modules.stateful_module import increment_steps, init_states

    decode = {"lsd": F.lsd_decode, "flow_matching": F.ot_decode, "drifting": F.drifting_decode,
              "pointwise": F.pointwise_decode}[flow_lm.flow_type]
    dev, dtype = flow_lm.bos_emb.device, flow_lm.bos_emb.dtype
    torch.manual_seed(int(seed))
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))
    with torch.no_grad():
        emb, lens = encode_for_generation(cpe, ipa, language, boundary_events, boundary_known)
        n_seg = int(lens[0])
        t_emb = emb[0, :n_seg].to(dev, dtype)
        v_emb = Fn.linear(voice_latents[None].to(dev, flow_lm.speaker_proj_weight.dtype), flow_lm.speaker_proj_weight)[0]
        row_cond = torch.cat([flow_lm.bos_before_voice[0], v_emb, t_emb], dim=0)
        use_cfg = cfg != 1.0
        rows = [row_cond, flow_lm.bos_before_voice[0]] if use_cfg else [row_cond]
        width = max(r.shape[0] for r in rows)
        pads = [width - r.shape[0] for r in rows]
        R = len(rows)
        prefix = torch.zeros(R, width, row_cond.shape[-1], device=dev, dtype=dtype)
        for b, r in enumerate(rows):
            prefix[b, width - r.shape[0]:] = r
        state = init_states(flow_lm, R, width + max_frames + 2)
        pad_t = torch.tensor(pads, device=dev, dtype=torch.long)
        for s in state.values():
            if isinstance(s, dict) and "pad" in s:
                s["pad"].copy_(pad_t)
        x_lat = flow_lm.bos_emb.view(1, 1, -1).expand(R, 1, -1)
        first, countdown, kept, ended, trace = True, -1, [], False, []
        for _ in range(max_frames):
            inp = flow_lm.input_linear(x_lat)
            if first:
                inp = torch.cat([prefix, inp], dim=1)
                first = False
            out = flow_lm.out_norm(flow_lm.transformer(inp, state))
            if flow_lm.z_proj is not None:
                out = flow_lm.z_proj(out)
            increment_steps(flow_lm, state, increment=inp.shape[1])
            z_all = out[:, -1].float()
            z = (z_all[1:2] + cfg * (z_all[0:1] - z_all[1:2])) if use_cfg else z_all[0:1]
            noise = (temp ** 0.5) * torch.randn(1, flow_lm.ldim, device=dev, dtype=z.dtype)
            latent = decode(partial(flow_lm.flow_net, z), noise, n_steps)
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
            ratio = int(round(mimi.encoder_frame_rate / mimi.frame_rate))
            mstate = init_states(mimi, 1, (lat_raw.shape[0] + 2) * ratio)
            audio = mimi.decode_from_latent(lat_raw[None].to(dev, dtype), mstate)
            wav = audio[0, 0].detach().float().cpu().numpy().copy()
        else:
            lat_raw = torch.zeros(0, flow_lm.ldim)
            wav = np.zeros(0, dtype=np.float32)
    return {"latents_raw": lat_raw, "waveform": wav, "frames": int(lat_raw.shape[0]), "hit_max_frames": not ended,
            "segment_length": n_seg, "eos_trace": trace}


def main() -> int:
    args = parse_args()
    cfgs = args.cfg or [1.0, 2.0]
    seeds = args.seed or [11, 29]
    lang_modes = args.lang_mode or ["true"]
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "results.json").exists():
        raise SystemExit(f"refusing to overwrite an existing result: {args.out / 'results.json'}")
    (args.out / "wav").mkdir(exist_ok=True)
    contract: dict = {"schema": SCHEMA, "checks": {}}
    journal_path = args.out / "records.partial.jsonl"
    if journal_path.exists() and not args.resume:
        raise SystemExit(f"a partial run exists ({journal_path}); pass --resume to continue it or use a new --out")

    def fail(msg: str) -> None:
        contract["violation"] = msg
        (args.out / "results.json").write_text(json.dumps(
            {"status": "CONTRACT_VIOLATION", "contract": contract}, ensure_ascii=False, indent=2) + "\n")
        print(f"CONTRACT_VIOLATION: {msg}", file=sys.stderr)
        raise SystemExit(2)

    import numpy as np
    import soundfile as sf
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parent))   # the `upbn` package is deployed next to this file
    sys.path.insert(0, str(args.cpe_root))
    sys.path.insert(0, str(args.phoneme_root))
    sys.path.insert(0, str(args.pocket_root))
    from hybrid.tts.phonemes import batch as serving
    import neon_cpe.encoder as enc_mod
    import neon_cpe.phonetics as phon_mod
    import neon_cpe.serving_bridge as bridge_mod
    from neon_cpe.encoder import CPEConfig, ContextualPhoneticEncoder

    sources = {Path(m.__file__).name: sha256_file(Path(m.__file__)) for m in (enc_mod, phon_mod, bridge_mod)}
    sources["hybrid/tts/phonemes/batch.py"] = sha256_file(Path(serving.__file__))
    sources["eval_upb_native.py"] = sha256_file(Path(__file__))
    contract["sources"] = sources

    ck_sha = sha256_file(args.checkpoint)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if not str(ck.get("schema", "")).startswith("upb-native-full-checkpoint/"):
        fail(f"not a full UPB-native checkpoint: schema={ck.get('schema')!r}")
    step, tcfg = int(ck["step"]), ck["config"]
    contract["checkpoint"] = {"path": str(args.checkpoint.resolve()), "sha256": ck_sha, "step": step,
                              "schema": ck["schema"], "arm": ck["cpe_config"]["arm"], "parent": ck.get("parent"),
                              "training": {k: tcfg.get(k) for k in (
                                  "lr_backbone", "lr_encoder", "batch_size", "steps", "seed", "feature_version",
                                  "languages", "train_rows", "text_dropout", "voice_dropout", "recipe")}}
    if args.expect_arm and ck["cpe_config"]["arm"] != args.expect_arm:
        fail(f"arm {ck['cpe_config']['arm']!r} != expected {args.expect_arm!r}")
    if args.expect_step >= 0 and step != args.expect_step:
        fail(f"step {step} != expected {args.expect_step}")

    # parent identity
    model_sha = sha256_file(args.model_dir / "model.safetensors")
    tok_sha = sha256_file(args.model_dir / "tokenizer.json")
    contract["parent_model"] = {"dir": str(args.model_dir), "model_sha256": model_sha, "tokenizer_sha256": tok_sha}
    if model_sha != tcfg.get("model_sha256"):
        fail(f"parent model hash {model_sha} != training record {tcfg.get('model_sha256')}")
    if tok_sha != tcfg.get("tokenizer_sha256"):
        fail(f"tokenizer hash {tok_sha} != training record {tcfg.get('tokenizer_sha256')}")
    contract["checks"]["parent_identity"] = "PASS"

    # training-time source identity, when the run recorded it
    recorded = args.checkpoint.resolve().parent.parent / "import_source_hashes.txt"
    if recorded.exists():
        text = recorded.read_text()
        for name in ("encoder.py", "phonetics.py"):
            lines = [ln for ln in text.splitlines() if ln.strip().endswith("/neon_cpe/" + name)]
            if lines and sources[name] not in lines[0]:
                fail(f"imported {name} ({sources[name][:12]}) differs from the training-time source ({lines[0][:12]})")
        contract["checks"]["training_source_identity"] = "PASS"
    else:
        contract["checks"]["training_source_identity"] = "NOT_RECORDED"

    # which weights: revision-2 checkpoints carry an EMA of the trainable tensors next to the raw ones
    model_state, cpe_state = dict(ck["model"]), dict(ck["cpe"])
    if args.weights == "ema":
        if not ck.get("ema"):
            fail("--weights ema requested but the checkpoint has no EMA state")
        for k, v in ck["ema"].items():
            group, name = k.split(".", 1)
            target = model_state if group == "model" else cpe_state
            if name not in target:
                fail(f"EMA tensor {k} has no counterpart in the checkpoint")
            target[name] = v.detach().cpu().to(target[name].dtype)
    contract["checkpoint"]["weights"] = args.weights

    # encoder + feature schema, from the checkpoint only
    native = ck["cpe_config"].get("encoder_schema") == "upbn/1"
    if native:
        import upbn.encoder as upbn_enc
        import upbn.phonetics_v2 as upbn_v2
        import upbn.schema_v3 as upbn_v3
        for name, mod in (("upbn/encoder.py", upbn_enc), ("upbn/schema_v3.py", upbn_v3), ("upbn/phonetics_v2.py", upbn_v2)):
            sources[name] = sha256_file(Path(mod.__file__))
            want = (tcfg.get("sources") or {}).get(name)
            if want and want != sources[name]:
                fail(f"{name} ({sources[name][:12]}) differs from the training-time source ({want[:12]})")
        contract["checks"]["training_source_identity"] = "PASS" if tcfg.get("sources") else "NOT_RECORDED"
        cpe = upbn_enc.build_encoder(ck["cpe_config"], cpe_state).to(args.device).eval()
        cpe_cfg = cpe.cfg
        feature_version = int(tcfg.get("feature_version", 0))
        feature_dim = int(upbn_v3.feature_dim(cpe_cfg.boundary_mode) if cpe_cfg.arm.startswith("hybrid_v3") else upbn_v2.FEATURE_DIM)
    else:
        cpe_cfg = CPEConfig.from_json(ck["cpe_config"])
        if int(cpe_cfg.segmenter.feature_version) != int(tcfg.get("feature_version", cpe_cfg.segmenter.feature_version)):
            fail("feature_version of the encoder config disagrees with the training config")
        feat_w = cpe_state.get("feat_mlp.0.weight")
        if feat_w is not None and int(feat_w.shape[1]) != int(phon_mod.FEATURE_DIM):
            fail(f"feature dimension {int(feat_w.shape[1])} in the checkpoint != featurizer {phon_mod.FEATURE_DIM}")
        cpe = ContextualPhoneticEncoder(cpe_cfg)
        cpe.load_state_dict(cpe_state, strict=True)
        cpe = cpe.to(args.device).eval()
        feature_version, feature_dim = int(cpe_cfg.segmenter.feature_version), int(phon_mod.FEATURE_DIM)
    contract["encoder"] = {"arm": cpe_cfg.arm, "schema": ck["cpe_config"].get("encoder_schema", "neon_cpe"),
                           "languages": list(cpe_cfg.languages), "feature_version": feature_version,
                           "feature_dim": feature_dim, "atomic_vocab": len(cpe_cfg.atomic_vocab),
                           "parameters": cpe.count_parameters(), "state_digest": state_digest(cpe_state)}
    contract["boundary"] = {"mode": getattr(cpe_cfg, "boundary_mode", "none"),
                             "receipt_sha256": tcfg.get("boundary_receipt_sha256"),
                             "events_in_panel": 0}
    contract["checks"]["encoder_identity"] = "PASS"

    flow_state = {k.removeprefix("flow_lm."): v for k, v in model_state.items() if k.startswith("flow_lm.")}
    other = sorted({k.split(".")[0] for k in model_state if not k.startswith("flow_lm.")})
    if not flow_state:
        fail("the checkpoint holds no backbone tensors")
    n_bins = int(flow_state["conditioner.embed.weight"].shape[0]) - 1

    tts = serving.PhonemeBatchTTS.load(
        args.model_dir, device=args.device, tokenizer=str(args.model_dir / "tokenizer.json"), n_bins=n_bins,
        temp=args.temp, cfg=2.0, eos_threshold=args.eos_threshold, eos_countdown=args.eos_countdown, n_steps=1,
        max_frames=args.max_frames, voice_sec=args.voice_sec)
    base_state = {k: v.detach().float().cpu().clone() for k, v in tts.flow.state_dict().items()}

    # rows and prompts
    raw = [json.loads(x) for x in args.manifest.read_text(encoding="utf-8").splitlines() if x.strip()]
    langs = {x.strip() for x in args.languages.split(",") if x.strip()}
    chosen = choose_rows(raw, langs, args.per_language, args.min_seconds, args.max_seconds)
    rows, skipped = assign_prompts(chosen, pool=raw)   # mates come from the whole manifest, not only the panel
    for r in rows:
        if os.path.realpath(r["prompt_audio"]) == os.path.realpath(str(r["audio"])):
            fail(f"prompt equals target recording for {r['filename']}")
        if not Path(r["prompt_audio"]).exists():
            fail(f"missing prompt audio for {r['filename']}")
    if not rows:
        fail(f"no admissible rows (skipped: {skipped})")
    contract["rows"] = {"manifest": str(args.manifest), "manifest_sha256": sha256_file(args.manifest),
                        "in_manifest": len(raw), "chosen": len(chosen), "admissible": len(rows), "skipped": skipped,
                        "by_language": {lg: sum(r["language"] == lg for r in rows)
                                        for lg in sorted({r["language"] for r in rows})},
                        "prompt_policies": {p: sum(r["prompt_policy"] == p for r in rows)
                                            for p in sorted({r["prompt_policy"] for r in rows})}}
    contract["checks"]["prompt_contract"] = "PASS"
    (args.out / "eval_manifest.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    known = set(cpe_cfg.languages)
    unknown = sorted({str(r["language"]) for r in rows} - known)
    contract["language_mapping"] = {"known": sorted(known), "unknown_in_panel": unknown,
                                    "policy": args.unknown_language}
    if unknown and "true" in lang_modes and args.unknown_language == "error":
        fail(f"languages {unknown} are not in the checkpoint mapping {sorted(known)}; pass --unknown-language null "
             f"to generate them with the null language")

    # Validate every typed row before loading prompts or generating any audio.
    # This keeps a malformed late row from consuming partial GPU time and then
    # failing inside the generation loop.
    boundary_mode = getattr(cpe_cfg, "boundary_mode", "none")
    if boundary_mode == "typed":
        try:
            validate_typed_panel(cpe, rows)
        except ContractViolation as exc:
            fail(str(exc))

    records, traces = [], []
    started = time.time()

    # journal of finished generations: lets a killed run continue without regenerating (see --resume)
    fingerprint = journal_fingerprint(args, sha256_file(Path(__file__)), sha256_file(args.manifest))
    done, sessions = load_journal(journal_path, fingerprint, args.out) if args.resume else ({}, 0)
    if not journal_path.exists():
        journal_path.write_text(json.dumps({"fingerprint": fingerprint}) + "\n")
    with journal_path.open("a") as jf:
        jf.write(json.dumps({"session": sessions + 1, "at": time.time(), "reusable": len(done)}) + "\n")
    reused = 0
    paused = {"s": 0.0}

    def give_way():
        """Pause between rows while a lane with priority runs a matching entry (bounded; never changes outputs)."""
        while args.yield_pattern and paused["s"] < args.yield_max_s and lane_busy(args.yield_heartbeat,
                                                                                    args.yield_pattern):
            time.sleep(30)
            paused["s"] += 30

    def reuse(cond, row, seed):
        nonlocal reused
        hit = done.get((cond, row["filename"], int(seed)))
        if hit is None:
            return False
        records.append(hit["record"])
        if hit.get("trace") is not None:
            traces.append(hit["trace"])
        reused += 1
        return True

    def emit(cond, row, seed, out, extra):
        rel = f"wav/{cond}__{row['filename']}__s{seed}.wav"
        tmp = args.out / (rel + ".tmp.wav")
        sf.write(tmp, np.asarray(out["waveform"], dtype="float32"), tts.sr)
        os.replace(tmp, args.out / rel)
        dur = float(len(out["waveform"]) / tts.sr)
        ref = row.get("duration")
        records.append({"condition": cond, "filename": row["filename"], "language": row["language"],
                        "speaker": str(row["speaker"]), "ipa": row["ipa"], "seed": int(seed), "wav_file": rel,
                        "frames": out["frames"], "duration_s": dur,
                        "duration_ratio": (dur / float(ref)) if ref else None,
                        "hit_max_frames": bool(out["hit_max_frames"]), "prompt_policy": row["prompt_policy"], **extra})
        trace = None
        if "eos_trace" in out:
            trace = {"condition": cond, "filename": row["filename"], "seed": int(seed), "eos": out["eos_trace"]}
            traces.append(trace)
        with journal_path.open("a") as jf:
            jf.write(json.dumps({"record": records[-1], "trace": trace,
                                 "wav_sha256": sha256_file(args.out / rel)}, ensure_ascii=False) + "\n")
            jf.flush()
            os.fsync(jf.fileno())

    # optional control: the unmodified parent reading orthographic text (must run before the overlay)
    if args.base_text_control:
        for row in rows:
            if not row.get("text"):
                continue
            give_way()
            v_lat = tts.voice_latents(row["prompt_audio"])
            for c in cfgs:
                tts.cfg = c
                for seed in seeds:
                    if reuse(f"parent_text_cfg{c:g}", row, seed):
                        continue
                    w = tts.generate([(row["text"], v_lat)], seed=int(seed))[0]
                    frames = int(round(len(w) / tts.samples_per_frame))
                    emit(f"parent_text_cfg{c:g}", row, seed,
                         {"waveform": w, "frames": frames, "hit_max_frames": frames >= args.max_frames}, {})

    # backbone overlay and identity
    tts.flow.load_state_dict(flow_state, strict=True)
    live = {k: v for k, v in tts.flow.state_dict().items()}
    vs_ck = compare_states(live, flow_state)
    vs_base = compare_states(live, base_state)
    contract["backbone"] = {"tensors": vs_ck["tensors"], "differing_from_checkpoint": vs_ck["tensors_differing"],
                            "differing_from_parent": vs_base["tensors_differing"],
                            "relative_l2_from_parent": vs_base["relative_l2"],
                            "checkpoint_digest": state_digest(flow_state), "non_backbone_prefixes": other}
    if vs_ck["tensors_differing"]:
        fail(f"{vs_ck['tensors_differing']} live backbone tensors differ from the checkpoint")
    if step > 0 and vs_base["tensors_differing"] == 0:
        fail("the checkpoint backbone is identical to the parent at step > 0")
    contract["checks"]["backbone_identity"] = "PASS"
    del base_state

    # generation parity against the reference bridge
    if boundary_mode == "typed":
        probe = next((r for r in rows if any(x is not None for x in (r.get("boundary_events") or []))), None)
        if probe is None:
            fail("typed checkpoint has no panel row exercising a boundary event")
    else:
        probe = rows[0]
    v_probe = tts.voice_latents(probe["prompt_audio"])
    kw = dict(mimi=tts.mimi, temp=args.temp, eos_threshold=args.eos_threshold, eos_countdown=args.eos_countdown,
              max_frames=min(args.max_frames, 60), seed=seeds[0])
    mine = generate(tts.flow, cpe, probe["ipa"], v_probe, language=None, cfg=2.0,
                    boundary_events=probe.get("boundary_events") if native and boundary_mode == "typed" else None,
                    boundary_known=probe.get("boundary_known") if native and boundary_mode == "typed" else None,
                    **kw)
    bridge_kw = dict(kw)
    if native and boundary_mode == "typed":
        bridge_kw["boundary_events"] = probe.get("boundary_events")
        bridge_kw["boundary_known"] = probe.get("boundary_known")
    ref = bridge_mod.generate_with_cpe(tts.flow, cpe, probe["ipa"], v_probe, language=None, cfg=2.0, **bridge_kw)
    same_len = mine["frames"] == ref["frames"]
    diff = float((mine["latents_raw"] - ref["latents_raw"]).abs().max()) if same_len and mine["frames"] else 0.0
    contract["generation_parity"] = {"frames": [mine["frames"], ref["frames"]], "max_abs_latent_diff": diff}
    if not same_len or diff > 1e-4:
        fail(f"generation loop does not reproduce the serving bridge: {contract['generation_parity']}")
    contract["checks"]["generation_parity"] = "PASS"

    null_fallback = 0
    for row in rows:
        give_way()
        v_lat = tts.voice_latents(row["prompt_audio"])
        if native and boundary_mode == "typed":
            pack = cpe.featurize_texts([row["ipa"]], languages=[None],
                                       boundary_events=[row.get("boundary_events")],
                                       boundary_known=[row.get("boundary_known")])
        elif native:
            pack = cpe.featurize_texts([row["ipa"]], languages=[None])
        else:
            pack = cpe.featurize_texts([row["ipa"]], languages=[None])
        contract["boundary"]["events_in_panel"] += int((pack.get("stats") or {}).get("boundary_events", 0)) if native else 0
        n_seg = int(pack["lengths"][0])
        unk_atomic = (int(pack["stats"]["atomic_unknown"]) if native
                      else int((pack["seg_ids"][0, :n_seg] == 0).sum()))
        zero_feat = int((pack["features"][0, :n_seg].abs().sum(-1) == 0).sum())
        for mode in lang_modes:
            lang = None
            if mode == "true":
                if str(row["language"]) in known:
                    lang = str(row["language"])
                else:
                    null_fallback += 1
            for c in cfgs:
                for seed in seeds:
                    if reuse(f"upb_{mode}_cfg{c:g}", row, seed):
                        continue
                    out = generate(tts.flow, cpe, row["ipa"], v_lat, language=lang, mimi=tts.mimi, cfg=c,
                                   temp=args.temp, eos_threshold=args.eos_threshold,
                                   eos_countdown=args.eos_countdown, max_frames=args.max_frames, seed=seed,
                                   boundary_events=row.get("boundary_events") if native and boundary_mode == "typed" else None,
                                   boundary_known=row.get("boundary_known") if native and boundary_mode == "typed" else None)
                    emit(f"upb_{mode}_cfg{c:g}", row, seed, out,
                         {"requested_lang": lang, "segments": n_seg, "unknown_atomic_segments": unk_atomic,
                          "atomic_fallback_base": int(pack["stats"]["atomic_fallback_base"]) if native else None,
                          "zero_feature_segments": zero_feat})
    contract["language_mapping"]["true_mode_null_fallback_rows"] = null_fallback

    (args.out / "eos_traces.jsonl").write_text("".join(json.dumps(t) + "\n" for t in traces))
    result = {
        "status": "COMPLETE", "schema": SCHEMA, "experiment": "upb_native_full_checkpoint_free_running",
        "arm": cpe_cfg.arm, "checkpoint_step": step, "contract": contract,
        "effective_config": {"cfg": cfgs, "seeds": seeds, "lang_modes": lang_modes, "temp": args.temp,
                             "eos_threshold": args.eos_threshold, "eos_countdown": args.eos_countdown,
                             "max_frames": args.max_frames, "voice_sec": args.voice_sec, "n_steps": 1},
        "resume": {"sessions": sessions + 1, "reused": reused, "generated": len(records) - reused,
                   "paused_s": paused["s"]},
        "summary": summarise(records), "elapsed_s": time.time() - started, "records": records,
    }
    (args.out / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "COMPLETE", "arm": cpe_cfg.arm, "step": step, "checks": contract["checks"],
                      "backbone": contract["backbone"], "rows": contract["rows"],
                      "summary": {k: {x: v[x] for x in ("n", "cap_rate", "empty_rate", "short_rate", "long_rate",
                                                         "median_duration_ratio")}
                                  for k, v in result["summary"].items()}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
