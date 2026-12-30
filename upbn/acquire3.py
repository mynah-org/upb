#!/usr/bin/env python3
"""Incremental donor admission, recipe revision 3 (corrected trainer; `acquire.py` is the unchanged revision 2).

Same task, data handling, checkpoint schema and resume contract as `acquire.py`. Differences, all from the
verification of 2026-12-10 (`reviews/20261210_neon_training_review/VERIFICATION.md`):

  loss weight      the learned loss weight of the flow objective is replaced by the constant reference
                   (log-variance 0.0, see objective3.py): not optimised, not clipped, not averaged.
  telemetry        unweighted flow_diag / flow_distill / EOS / twin / anchor terms, gradient norm per parameter
                   group before clipping, and how often each clipped group was clipped.
  contrast pass    true and twin text share every random draw (encoder dropouts, voice dropout decision, noise,
                   flow time); the configured --voice-dropout applies to it; the margin uses the instantaneous
                   flow_diag error only (no gradient through the self-distillation term); optional restriction to
                   the frames the edit moves most (--twin-frame-frac).
  replay draws     no row is drawn for an objective that is switched off (the invariance term of revision 2 is
                   not part of this trainer).
  scope            --selective-modules / --freeze-modules name backbone modules besides transformer layers, so
                   the flow head, the input projection and the voice projection can be isolated.
  retention        optional function-space anchor of the replay rows to the frozen parent (--anchor-z-weight,
                   --anchor-eos-weight, --anchor-vel-weight); optional noise on the teacher-forced audio history
                   (--history-noise). Section 28 (ANCHOR-EOS): --anchor-eos-weight alone (z weight 0) matches the
                   child's EOS logits to the frozen parent's on replay rows, same dropout draws. r8:
                   --anchor-vel-weight matches the parent's instantaneous flow velocity on replay rows (same
                   interpolant point; exact at the fork), and --anchor-vel-null-prob additionally anchors the
                   velocity of a random subset of replay rows with the text dropped (the unconditional branch
                   cfg serving combines). The z/EOS anchors and the guided combination itself still have no
                   unconditional pass (only per-row text/voice dropout in the one conditioned pass, plus the
                   r8 null-velocity pass), so the serving-time guided combination is not anchored; this limit
                   is recorded in the run config.
  dev losses       evaluated with the fixed weight and reported per term, so they are comparable across runs.

Symmetric twins need no code: list both directions in --twin-pairs (q:k,k:q,...).
Every option that changes the objective is off by default; a revision-3 arm differs from its control in one flag.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import numpy as np
import os
import random
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from upbn import objective3 as O  # noqa: E402
from upbn import phonetics_v2 as v2  # noqa: E402
from upbn import schema_v3 as v3  # noqa: E402
from upbn import train as T  # noqa: E402
from upbn.acquire import parse_layers, twin_text  # noqa: E402
from upbn.encoder import build_encoder  # noqa: E402

MODULES = {"flow_net": ("flow_net",), "input_linear": ("input_linear",), "out_norm": ("out_norm",), "out_eos": ("out_eos",),
           "speaker_proj": ("speaker_proj_weight",), "bos": ("bos_emb", "bos_before_voice")}
# arguments that define the experiment: a resume must carry the same values as the checkpoint it continues
ANCHOR_VEL_KEYS = ("anchor_vel_weight", "anchor_vel_null_prob")   # r8: absent from pre-r8 checkpoints, where both were off (0.0)
GUIDED_DEFAULTS = {"guided_eos_weight": 0.0, "guided_cfg": 2.0}   # D3 (2026-12-28): absent from older checkpoints, where the pass was off
C2_DEFAULTS = {"progress_weight": 0.0, "ending_weight": 0.0, "lr_progress_heads": 1e-3}   # C2 (2026-12-29): absent where the heads were off
ABSORBER_DEFAULTS = {"absorber_eos": False}   # absorber EOS (2026-12-30): absent from older checkpoints, where Dirac EOS was used
RESUME_LOCKED = ("parent_weights", "donor_language", "init_language_from", "replay_languages", "exclude_donor_segments",
                 "max_donor_rows", "max_replay_rows", "max_dev_rows", "replay_stratified", "scope", "selective_layers", "selective_modules",
                 "freeze_modules", "steps", "batch_size", "donor_share", "contrast_batch", "twin_pairs", "twin_weight",
                 "twin_margin", "twin_frame_frac", "anchor_z_weight", "anchor_eos_weight", "anchor_vel_weight",
                 "anchor_vel_null_prob", "history_noise",
                 "flow_batch_multiplier", "text_dropout", "voice_dropout", "donor_voice_dropout", "lr_backbone",
                 "lr_encoder", "lr_min_ratio", "warmup", "weight_decay", "clip", "ema_decay", "eos_weight", "guided_eos_weight",
                 "guided_cfg", "progress_weight", "ending_weight", "lr_progress_heads", "absorber_eos", "eval_every",
                 "seed", "eval_seed", "max_seconds", "prompt_seconds", "allow_existing_language")


def parse(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--parent-weights", choices=("raw", "ema"), default="ema")
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--pocket-root", type=Path, required=True)
    p.add_argument("--donor-manifest", type=Path, required=True)
    p.add_argument("--donor-dev-manifest", type=Path, required=True)
    p.add_argument("--donor-language", required=True)
    p.add_argument("--allow-existing-language", action="store_true",
                   help="continue from a parent that already has the donor language (consolidation stage); "
                        "without it such a parent is refused")
    p.add_argument("--init-language-from", default="")
    p.add_argument("--replay-manifest", type=Path, required=True)
    p.add_argument("--replay-dev-manifest", type=Path, required=True)
    p.add_argument("--replay-languages", default="en,it,hi,xh,yo,sw,cs")
    p.add_argument("--exclude-donor-segments", default="")
    p.add_argument("--atomic-add-donor-segments", action="store_true",
                   help="atomic encoder only: give every segment of the donor rows USED for training (after --exclude-donor-segments and the row cap) "
                        "its own vocabulary row, copied from <unk>; an excluded (held-out) segment stays <unk>")
    p.add_argument("--max-donor-rows", type=int, default=0)
    p.add_argument("--max-replay-rows", type=int, default=0)
    p.add_argument("--max-dev-rows", type=int, default=0, help="0 = the full dev sets (200 donor rows, all replay rows); "
                   "a small number only for preflights on the CPU")
    p.add_argument("--replay-stratified", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scope", choices=("encoder", "selective", "joint"), required=True)
    p.add_argument("--selective-layers", default="", help="transformer layers trained in the selective scope")
    p.add_argument("--selective-modules", default="out_eos",
                   help=f"backbone modules trained in the selective scope, from {sorted(MODULES)}")
    p.add_argument("--freeze-modules", default="", help=f"modules kept frozen in the joint scope, from {sorted(MODULES)}")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--donor-share", type=float, default=0.5)
    p.add_argument("--contrast-batch", type=int, default=4)
    p.add_argument("--twin-pairs", default="q:k,ħ:h,ðˤ:ð,zˤ:z,tˤ:t,sˤ:s,rˤ:r")
    p.add_argument("--twin-weight", type=float, default=0.0)
    p.add_argument("--twin-margin", type=float, default=0.05)
    p.add_argument("--twin-frame-frac", type=float, default=0.0, help="0 = every frame; else the top share per row")
    p.add_argument("--twin-detach", action="store_true",
                   help="revision 6: the twin text's error is a constant of the hinge (it cannot be met by degrading the plain twin)")
    p.add_argument("--twin-keep-weight", type=float, default=0.0,
                   help="revision 6: weight of the local anchor of the twin text's conditioning vectors to the stage-start model")
    p.add_argument("--retain-pairs", default="",
                   help="revision 6: PLAIN:ACQUIRED pairs of capabilities acquired before this stage (z:zˤ,...); rows holding the plain "
                        "segment are read with it replaced and anchored to the stage-start model")
    p.add_argument("--retain-weight", type=float, default=0.0)
    p.add_argument("--retain-frame-frac", type=float, default=0.25)
    p.add_argument("--anchor-z-weight", type=float, default=0.0,
                   help="weight of the parent anchor on the conditioning vector z, replay rows (0 = off); section-28 runs leave it 0 unless stated")
    p.add_argument("--anchor-eos-weight", type=float, default=0.0,
                   help="section 28 ANCHOR-EOS: weight lambda of EOS-logit matching to the frozen parent on replay rows, same dropout draws (0 = off); "
                        "conditioned pass only -- no unconditional/CFG pass exists in training, so the serving guided combination is not anchored")
    p.add_argument("--anchor-vel-weight", type=float, default=0.0,
                   help="r8: weight of instantaneous-velocity matching to the frozen parent on replay rows, at the same interpolant point "
                        "for student and teacher (0 = off, bit-identical to the pre-r8 objective); applies to replay rows only, like the other anchors")
    p.add_argument("--anchor-vel-null-prob", type=float, default=0.0,
                   help="r8: share of anchor (replay) rows that additionally get a keep_text=False velocity pass against the frozen parent, "
                        "anchoring the unconditional branch cfg serving combines (0 = off; needs --anchor-vel-weight > 0; effective weight "
                        "scales with the drawn fraction, expected p x --anchor-vel-weight at any replay row count); EOS/z anchors stay conditioned-only")
    p.add_argument("--history-noise", type=float, default=0.0, help="std of noise on the teacher-forced history (normalised latents)")
    p.add_argument("--flow-batch-multiplier", type=int, default=1)
    p.add_argument("--text-dropout", type=float, default=0.2)
    p.add_argument("--voice-dropout", type=float, default=0.2)
    p.add_argument("--donor-voice-dropout", type=float, default=-1.0,
                   help="voice dropout of donor rows, in the main batch, in the contrast pass and in the retention pass; "
                        "negative = same as --voice-dropout (replay rows always use --voice-dropout)")
    p.add_argument("--lr-backbone", type=float, default=1e-5)
    p.add_argument("--lr-encoder", type=float, default=2e-4)
    p.add_argument("--lr-min-ratio", type=float, default=1.0)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--eos-weight", type=float, default=0.1)
    p.add_argument("--guided-eos-weight", type=float, default=0.0,
                   help="D3 (2026-12-28): weight of BCE on the serving guided EOS logit out_eos(z_null + cfg*(z_cond-z_null)); "
                        "0 = off (bit-identical to the pre-D3 objective). The unconditional pass runs under RNG restore. The "
                        "controlled arm pairs this with --eos-weight 0, i.e. EOS supervision moves entirely onto the guided logit.")
    p.add_argument("--absorber-eos", action="store_true", help="absorber EOS placement: positives on every post-speech frame (needs per-row end_frame; default off = Dirac terminal slot)")
    p.add_argument("--guided-cfg", type=float, default=2.0,
                   help="CFG scale of the guided-EOS combination; serving default is 2.0")
    p.add_argument("--progress-weight", type=float, default=0.0,
                   help="C2 (2026-12-29): weight of masked MSE on the remaining-content head over z (labels from the "
                        "alignment label builder, carried per pool row as progress_remaining); 0 = off (bit-identical).")
    p.add_argument("--ending-weight", type=float, default=0.0,
                   help="C2: weight of masked BCE on the acoustic-completion head over z (row field acoustic_done); 0 = off.")
    p.add_argument("--lr-progress-heads", type=float, default=1e-3,
                   help="C2: learning rate for the fresh progress/ending heads (they start from random init on a "
                        "converged backbone, so they do not share the backbone lr); resume-locked.")
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--save-every", default="250,500,1000")
    p.add_argument("--seed", type=int, default=20261209)
    p.add_argument("--eval-seed", type=int, default=424242)
    p.add_argument("--max-seconds", type=float, default=20.0)
    p.add_argument("--prompt-seconds", type=float, default=5.0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--stop-at", type=int, default=0)
    p.add_argument("--no-initial-save", action="store_true")
    p.add_argument("--recipe", default="acq3")
    return p.parse_args(argv)


def module_list(spec: str) -> list[str]:
    names = [x.strip() for x in spec.split(",") if x.strip()]
    bad = [n for n in names if n not in MODULES]
    if bad:
        raise SystemExit(f"unknown modules {bad}; known: {sorted(MODULES)}")
    return names


def module_params(fl, name: str) -> list[torch.nn.Parameter]:
    out: list[torch.nn.Parameter] = []
    for attr in MODULES[name]:
        obj = getattr(fl, attr, None)
        if obj is None:
            continue                                           # optional tensors (e.g. bos_before_voice) may be absent
        out += [obj] if isinstance(obj, torch.nn.Parameter) else list(obj.parameters())
    if not out:
        raise SystemExit(f"module {name!r} has no parameters in this model")
    return out


def set_scope(model, scope: str, layers: list[int], selective: list[str], frozen: list[str]) -> list[torch.nn.Parameter]:
    """Mark the trainable backbone parameters for a scope and return them. The loss-weight module of the flow
    objective must already be fixed (it then has no parameters and can never be selected)."""
    for p in model.parameters():
        p.requires_grad_(False)
    fl = model.flow_lm
    if scope == "joint":
        for p in model.parameters():
            p.requires_grad_(True)
        fl.conditioner.embed.weight.requires_grad_(False)       # bypassed by the encoder
        for name in frozen:
            for p in module_params(fl, name):
                p.requires_grad_(False)
    elif scope == "selective":
        for i in layers:
            for p in fl.transformer.layers[i].parameters():
                p.requires_grad_(True)
        for name in selective:
            for p in module_params(fl, name):
                p.requires_grad_(True)
    return [p for p in model.parameters() if p.requires_grad]


class ClipStats:
    """Share of steps on which a group's gradient norm exceeded the clip, since the last report."""

    def __init__(self, clip: float):
        self.clip, self.n, self.hit, self.peak = clip, {}, {}, {}

    def add(self, group: str, norm: float) -> None:
        self.n[group] = self.n.get(group, 0) + 1
        self.hit[group] = self.hit.get(group, 0) + (norm > self.clip)
        self.peak[group] = max(self.peak.get(group, 0.0), norm)

    def report(self) -> dict:
        out = {g: {"steps": self.n[g], "clipped_share": self.hit[g] / self.n[g], "max_norm": self.peak[g]} for g in self.n}
        self.n, self.hit, self.peak = {}, {}, {}
        return out

    def state(self) -> dict:
        return {"n": dict(self.n), "hit": dict(self.hit), "peak": dict(self.peak)}

    def load(self, state: dict | None) -> None:
        if state:
            self.n, self.hit, self.peak = dict(state["n"]), dict(state["hit"]), dict(state["peak"])


def write_json(path: Path, obj) -> None:
    """Atomic: a reader (peer sync, queue, a restart after a power cut) never sees a half-written file."""
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as f:
        f.write(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n")
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)
    sync_dir(path.parent)


def sync_dir(path: Path) -> None:
    """Make a rename durable: after a power cut the directory entry must be there, not only the file's blocks."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def read_jsonl(path: Path) -> tuple[list[dict], list[str]]:
    """Records of a JSONL log and the lines that are not complete JSON. Only the LAST line may be torn (a power cut
    during an append); a malformed line anywhere else is corruption and stops the run."""
    lines = path.read_text().splitlines() if path.exists() else []
    recs, torn = [], []
    for i, line in enumerate(lines):
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise SystemExit(f"{path}: line {i + 1} is not JSON and is not the last line")
            torn.append(line)
    return recs, torn


def truncate_log(path: Path, step: int) -> int:
    """Drop the records of a JSONL log beyond `step` (a run that died after its last checkpoint left them); the
    removed lines are kept next to the log. Returns the number of lines removed."""
    if not path.exists():
        return 0
    recs, torn = read_jsonl(path)                              # a torn last line (power cut during the append) goes aside too
    lines = path.read_text().splitlines()[:len(recs)]          # the original text of the complete records
    keep = [x for x, r in zip(lines, recs) if int(r.get("step", 0)) <= step]
    drop = [x for x, r in zip(lines, recs) if int(r.get("step", 0)) > step] + torn
    if drop:
        with path.with_name(f"{path.name}.after_step_{step:06d}").open("a") as f:
            f.write("\n".join(drop) + "\n")
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("w") as f:
            f.write("".join(x + "\n" for x in keep))
            f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    return len(drop)


@torch.no_grad()
def eval_terms(model, enc, items, batch_size, device, seed, eos_weight=0.1) -> dict:
    """Dev terms with the fixed loss weight; no generator used by the training is advanced."""
    if not items:
        return {"rows": 0}
    state, flow_rng = O.rng_snapshot(device), T.flow_rng_state(model)
    torch.manual_seed(seed)
    model.eval(); enc.eval()
    keys = ("total", "flow", "eos", "flow_diag", "flow_distill")
    sums, n = dict.fromkeys(keys, 0.0), 0
    for i in range(0, len(items), batch_size):
        chunk = items[i:i + batch_size]
        _, m = O.native_loss3(model, enc, T.collate(chunk, device), assemble=T.assemble, fbm=4, eos_weight=eos_weight)
        for k in keys:
            sums[k] += m[k] * len(chunk)                       # eval mode: every term is computed; None would be a bug
        n += len(chunk)
    model.train(); enc.train()
    O.rng_restore(state)
    T.set_flow_rng_state(model, flow_rng)
    return {k: v / n for k, v in sums.items()} | {"rows": n}


def atomic_extension_problems(flag: bool, resume: bool, stored_config: dict | None, vocab_keys: set, donor_keys: list[str], excluded: set, base_key) -> list[str]:
    """Consistency of the atomic vocabulary extension (revision 5) for a run about to train. `vocab_keys`: the student's
    vocabulary after loading (and, on a fresh run, after extending). On a resume the checkpoint decides the vocabulary:
    the option must be given exactly when the run being continued extended it, every donor segment used now must have
    its row, no excluded segment may have one, and the recorded rows must be donor segments of this run."""
    stored = (stored_config or {}).get("atomic_segments_added")
    problems = []
    if resume and bool(stored) != bool(flag):
        problems.append("--atomic-add-donor-segments must be given exactly when the run being continued extended the vocabulary")
    if not flag:
        return problems
    missing = [k for k in donor_keys if k not in vocab_keys]
    if missing:
        problems.append(f"donor segments without a vocabulary row: {missing[:5]}")
    held = sorted(k for k in vocab_keys if base_key(k).replace("ː", "") in excluded)
    if held:
        problems.append(f"an excluded segment has a vocabulary row: {held[:5]}")
    if resume and stored and not set(stored) <= set(donor_keys):
        problems.append("the rows added by the run being continued are not donor segments of this command (other donor rows or exclusions)")
    return problems


CONTRAST_HISTORY = "noised_with_history_noise"       # revision 4: the margin pass sees the same kind of history as the main pass


def contrast_history_problem(stored_config: dict | None, a) -> str | None:
    """Revision 3 and revision 4 take the same options with another meaning when history noise and the margin pass are
    both on (clean history in the margin before, noised since). A run with both can only continue a checkpoint whose
    configuration says its margin pass was noised; anything else would change the objective in the middle of a run."""
    if a.history_noise > 0 and a.twin_weight > 0 and a.donor_share > 0 and (stored_config or {}).get("contrast_history") != CONTRAST_HISTORY:
        return ("--resume: the run being continued was written by a revision whose margin pass used the clean history; "
                "with --history-noise and the margin pass on, this revision would change the objective mid-run")
    return None


REVISION6 = ("twin_detach", "twin_keep_weight", "retain_pairs", "retain_weight")


def revision6_on(cfg) -> list[str]:
    """Names of the revision-6 terms that are switched on in a stored configuration or an argument namespace."""
    get = cfg.get if isinstance(cfg, dict) else (lambda k, d=None: getattr(cfg, k, d))
    return [k for k in REVISION6 if get(k) not in (None, False, 0, 0.0, "")]


def revision6_resume_problem(stored_config: dict | None, a) -> str | None:
    """Revision-6 terms are not part of the resume contract. Both directions are refused: asking for them on a
    resume, and resuming a checkpoint that was trained with them (it would silently continue as revision 5, with
    the repulsive gradient back and the anchors gone: independent review 2026-12-12)."""
    if revision6_on(a):
        return f"--resume with revision-6 terms {revision6_on(a)}: not part of the resume contract (run them in one piece)"
    if stored_config is not None and revision6_on(stored_config):
        return f"--resume: the checkpoint was trained with revision-6 terms {revision6_on(stored_config)}; it cannot be continued"
    return None


def parse_pairs(spec: str, what: str) -> dict:
    """FROM:TO pairs of one option; malformed, repeated or self-mapping entries are refused."""
    out: dict = {}
    for x in (y.strip() for y in spec.split(",")):
        if not x:
            continue
        parts = x.split(":")
        if len(parts) != 2 or not parts[0] or not parts[1] or parts[0] == parts[1] or parts[0] in out:
            raise SystemExit(f"{what}: malformed, repeated or self-mapping pair {x!r}")
        out[parts[0]] = parts[1]
    if not out:
        raise SystemExit(f"{what}: no pair given")
    return out


def locked_options(a) -> dict:
    """The experiment-defining options exactly as given on the command line (the stored `config` replaces some of
    them by derived values, e.g. the parsed twin pairs: comparing against those refused every resume, 2026-12-10)."""
    return {k: getattr(a, k) for k in RESUME_LOCKED}


def options_diff(stored: dict | None, a) -> dict:
    """{option: (stored, given)} for every locked option that differs; a checkpoint without the record cannot be
    validated and is reported as such."""
    if not stored:
        return {"options": ("not recorded in the checkpoint", "cannot validate the resume")}
    now = locked_options(a)
    # pre-r8 checkpoints have no r8 keys: they were off there, so a missing key reads as 0.0 (resume with the r8
    # velocity anchor on is still refused, as (0.0, given) differs)
    def _stored(k):
        if k in stored:
            return stored[k]
        if k in GUIDED_DEFAULTS:
            return GUIDED_DEFAULTS[k]
        if k in C2_DEFAULTS:
            return C2_DEFAULTS[k]
        if k in ABSORBER_DEFAULTS:
            return ABSORBER_DEFAULTS[k]
        return 0.0 if k in ANCHOR_VEL_KEYS else None
    return {k: (_stored(k), now[k]) for k in RESUME_LOCKED if _stored(k) != now[k]}


def fresh_encoder(cfg_json: dict, state: dict | None = None):
    """Encoder built on a private copy of the checkpoint's configuration. `add_language` appends to the language
    list of the configuration it was built from; without the copy the student's new language leaked into the
    parent checkpoint's configuration and the anchor teacher (stored without that language) could not be loaded
    (GPU smoke of 2026-12-10)."""
    return build_encoder(copy.deepcopy(cfg_json), state)


def main(argv=None) -> int:
    a = parse(argv)
    device = torch.device(a.device)
    if a.history_noise < 0:
        raise SystemExit("--history-noise must be >= 0")
    if not math.isfinite(a.guided_eos_weight) or a.guided_eos_weight < 0:
        raise SystemExit("--guided-eos-weight must be finite and >= 0 (0 = off)")
    if not math.isfinite(a.guided_cfg) or a.guided_cfg <= 0:
        raise SystemExit("--guided-cfg must be finite and > 0")
    if not math.isfinite(a.progress_weight) or a.progress_weight < 0:
        raise SystemExit("--progress-weight must be finite and >= 0 (0 = off)")
    if not math.isfinite(a.ending_weight) or a.ending_weight < 0:
        raise SystemExit("--ending-weight must be finite and >= 0 (0 = off)")
    if a.absorber_eos and a.guided_eos_weight > 0:
        raise SystemExit("--absorber-eos v1 forbids --guided-eos-weight > 0 (guided pass stays Dirac by design)")
    if not math.isfinite(a.lr_progress_heads) or a.lr_progress_heads <= 0:
        raise SystemExit("--lr-progress-heads must be finite and > 0")
    if not a.resume and a.out.exists() and any(a.out.iterdir()):
        # a finished run, or the partial output of a run that died: a fresh start there would append to its logs and
        # keep its checkpoints next to the new ones. Continue it with --resume or use a new directory.
        raise SystemExit(f"refusing to start a fresh run in a non-empty directory: {a.out}")
    a.out.mkdir(parents=True, exist_ok=True)
    if Path(os.path.realpath(a.out)).is_relative_to(Path(os.path.realpath(a.parent.parent))):
        raise SystemExit("the output directory must not be inside the parent's run directory")
    selective, frozen = module_list(a.selective_modules), module_list(a.freeze_modules)
    if a.scope != "selective" and (a.selective_layers or a.selective_modules != "out_eos"):
        raise SystemExit("--selective-layers / --selective-modules need --scope selective")
    if a.scope != "joint" and frozen:
        raise SystemExit("--freeze-modules needs --scope joint")
    if not (math.isfinite(a.anchor_z_weight) and math.isfinite(a.anchor_eos_weight)
            and math.isfinite(a.anchor_vel_weight) and math.isfinite(a.anchor_vel_null_prob)) \
            or a.anchor_z_weight < 0 or a.anchor_eos_weight < 0 or a.anchor_vel_weight < 0:
        raise SystemExit("--anchor-z-weight, --anchor-eos-weight, --anchor-vel-weight and --anchor-vel-null-prob "
                         "must be finite, the weights >= 0 (0 = off)")
    if not 0.0 <= a.anchor_vel_null_prob <= 1.0:
        raise SystemExit("--anchor-vel-null-prob must be in [0, 1] (share of anchor rows anchored with the text dropped)")
    if a.anchor_vel_null_prob > 0 and a.anchor_vel_weight == 0:
        raise SystemExit("--anchor-vel-null-prob needs --anchor-vel-weight > 0 (it only adds an unconditional pass to the velocity anchor)")
    use_anchor = a.anchor_z_weight > 0 or a.anchor_eos_weight > 0 or a.anchor_vel_weight > 0
    if use_anchor and not 0.0 <= a.donor_share <= 1.0:
        raise SystemExit("--donor-share must be in [0, 1] when the anchor is on (anchor rows are the replay rows)")
    if use_anchor and int(round(a.batch_size * a.donor_share)) >= a.batch_size:
        raise SystemExit("the anchor acts on replay rows: --donor-share leaves none in the batch")
    if a.twin_keep_weight < 0 or a.retain_weight < 0:
        raise SystemExit("--twin-keep-weight and --retain-weight must be >= 0")
    if (a.retain_weight > 0) != bool(a.retain_pairs.strip()):
        raise SystemExit("--retain-weight and --retain-pairs go together")
    if (a.twin_detach or a.twin_keep_weight > 0) and not (a.twin_weight > 0 and a.donor_share > 0):
        raise SystemExit("--twin-detach / --twin-keep-weight act in the margin pass: it is off (--twin-weight, --donor-share)")
    if a.retain_weight > 0 and not a.donor_share > 0:
        raise SystemExit("--retain-weight acts on donor rows: --donor-share leaves none")
    if not 0.0 <= a.retain_frame_frac <= 1.0 or not 0.0 <= a.twin_frame_frac <= 1.0:
        raise SystemExit("--retain-frame-frac and --twin-frame-frac must be in [0, 1]")
    if a.retain_weight > 0:
        marked = set(parse_pairs(a.twin_pairs, "--twin-pairs")) if a.twin_pairs.strip() else set()
        wrong = sorted(set(parse_pairs(a.retain_pairs, "--retain-pairs")) & marked)
        if wrong:                                              # --twin-pairs is MARKED:PLAIN, --retain-pairs is PLAIN:ACQUIRED
            raise SystemExit(f"--retain-pairs is PLAIN:ACQUIRED; {wrong} are marked segments of --twin-pairs (direction reversed?)")
    if a.resume and revision6_on(a):
        raise SystemExit(revision6_resume_problem(None, a))
    use_teacher = use_anchor or a.twin_keep_weight > 0 or a.retain_weight > 0
    last_step = min(a.steps, a.stop_at) if a.stop_at else a.steps
    save_steps = {int(x) for x in a.save_every.split(",") if x.strip()} | {last_step}
    random.seed(a.seed); torch.manual_seed(a.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(a.seed)

    sys.path.insert(0, str(T.CPE_ROOT / "bin")); sys.path.insert(0, str(T.CPE_ROOT))
    from train_cpe_distill import assign_independent_prompts, cache_audio_rows, read_manifest

    def weights_of(ck: dict, which: str) -> tuple[dict, dict]:
        model_state, cpe_state = dict(ck["model"]), dict(ck["cpe"])
        if which == "ema":
            if not ck.get("ema"):
                raise SystemExit("--parent-weights ema: the parent has no EMA")
            for k, t in ck["ema"].items():
                group, name = k.split(".", 1)
                tgt = model_state if group == "model" else cpe_state
                tgt[name] = t.detach().cpu().to(tgt[name].dtype)
        return model_state, cpe_state

    src = a.resume or a.parent
    ck = torch.load(src, map_location="cpu", weights_only=False)
    if ck.get("schema") != T.CHECKPOINT_SCHEMA:
        raise SystemExit(f"{src} is not a {T.CHECKPOINT_SCHEMA} checkpoint")
    parent_sha = T.sha256(a.parent)
    if a.resume:
        was = ck.get("parent") or {}
        if was.get("sha256") != parent_sha or was.get("weights") != a.parent_weights:
            raise SystemExit(f"--resume: --parent / --parent-weights differ from the run being continued "
                             f"({was.get('path')}, {was.get('weights')})")
        r6 = revision6_resume_problem(ck["config"], a)
        if r6:
            raise SystemExit(r6)
        diff = options_diff(ck["config"].get("options"), a)
        if diff:
            raise SystemExit(f"--resume: options differ from the run being continued (stored, given): {diff}")
        if contrast_history_problem(ck["config"], a):
            raise SystemExit(contrast_history_problem(ck["config"], a))
        if int(ck["step"]) > last_step:
            raise SystemExit(f"--resume: the checkpoint is at step {ck['step']}, beyond the last step {last_step}")
    model, mimi = T.make_model(a.model_dir, a.pocket_root, a.batch_size, device)
    model_sha, tok_sha = T.sha256(a.model_dir / "model.safetensors"), T.sha256(a.model_dir / "tokenizer.json")
    if model_sha != ck["config"]["model_sha256"]:
        raise SystemExit("the base model is not the parent checkpoint's base model")
    model_state, cpe_state = weights_of(ck, "raw" if a.resume else a.parent_weights)
    model.load_state_dict(model_state, strict=True)
    flow_weight = O.fix_flow_weight(model)                      # after the load: stored values become inert buffers
    enc = fresh_encoder(ck["cpe_config"], cpe_state).to(device)
    seg_cfg = enc.cfg.segmenter

    donor_raw = [r for r in read_manifest(a.donor_manifest, 0, []) if str(r.get("language")) == a.donor_language]
    donor_dev_raw = [r for r in read_manifest(a.donor_dev_manifest, 0, []) if str(r.get("language")) == a.donor_language]
    excl = {v2.base_segment_key(v2.normalize_ipa(s.strip(), seg_cfg)) for s in a.exclude_donor_segments.split(",") if s.strip()}
    removed = 0
    if excl:
        keep_rows = [r for r in donor_raw if not any(v2.base_segment_key(t.text).replace("ː", "") in excl
                                                    for t in v2.segment_utterance(r["ipa"], seg_cfg))]
        removed, donor_raw = len(donor_raw) - len(keep_rows), keep_rows
    order_key = lambda r: hashlib.sha256(str(r["filename"]).encode()).hexdigest()  # noqa: E731
    if a.max_donor_rows:
        donor_raw = sorted(donor_raw, key=order_key)[:a.max_donor_rows]
    replay_langs = {x.strip() for x in a.replay_languages.split(",") if x.strip()}
    replay_raw = T.filtered(read_manifest(a.replay_manifest, 0, []), replay_langs)
    if a.max_replay_rows and a.replay_stratified:
        quota = a.max_replay_rows // max(len({str(r["language"]) for r in replay_raw}), 1)
        seen: dict[str, int] = {}
        kept = []
        for r in sorted(replay_raw, key=order_key):
            if seen.get(str(r["language"]), 0) < quota:
                seen[str(r["language"])] = seen.get(str(r["language"]), 0) + 1
                kept.append(r)
        replay_raw = kept
    elif a.max_replay_rows:
        replay_raw = sorted(replay_raw, key=order_key)[:a.max_replay_rows]
    replay_dev_raw = T.filtered(read_manifest(a.replay_dev_manifest, 0, []), replay_langs)
    if {str(r["speaker"]) for r in donor_raw} & {str(r["speaker"]) for r in donor_dev_raw}:
        raise RuntimeError("donor train / dev speaker overlap")
    dev_words = {w for r in donor_dev_raw for w in r["ipa"].split()}
    donor_raw, d1 = assign_independent_prompts(donor_raw, donor_raw, a.seed)
    donor_dev_raw, d2 = assign_independent_prompts(donor_dev_raw, donor_dev_raw, a.seed + 1)
    replay_raw, d3 = assign_independent_prompts(replay_raw, replay_raw, a.seed + 2)
    replay_dev_raw, d4 = assign_independent_prompts(replay_dev_raw, replay_dev_raw, a.seed + 3)
    for r in donor_raw + donor_dev_raw + replay_raw + replay_dev_raw:
        if os.path.realpath(str(r["prompt_audio"])) == os.path.realpath(str(r["audio"])):
            raise RuntimeError(f"prompt equals target recording: {r['filename']}")

    init = [x.strip() for x in a.init_language_from.split(",") if x.strip()]
    profile = v3.profile_from_rows(a.donor_language, [r["ipa"] for r in donor_raw])
    language_known = a.donor_language in enc.cfg.languages      # before anything is added
    if not a.resume:
        if language_known and not a.allow_existing_language:
            raise SystemExit(f"{a.donor_language} is already a language of the parent (--allow-existing-language to continue it)")
        if not language_known:
            enc.add_language(a.donor_language, init_from=init or None, profile=profile)
    # revision 5 (ledger OWN-28): the atomic control of the composition stage. Without it every new donor segment is the
    # one <unk> row and a seen segment cannot be told from a held-out one. Resume: the checkpoint's vocabulary already
    # holds the rows (nothing is added twice).
    atomic_added = None
    donor_keys = enc.atomic_keys_of([r["ipa"] for r in donor_raw]) if enc.arm == "atomic_fixed" else []
    if a.atomic_add_donor_segments:
        if enc.arm != "atomic_fixed":
            raise SystemExit("--atomic-add-donor-segments is for a parent with the atomic encoder")
        if a.donor_share <= 0:
            raise SystemExit("--atomic-add-donor-segments needs donor rows (a replay-only run would add rows that are never trained)")
        if a.resume:
            atomic_added = ck["config"].get("atomic_segments_added")
        else:
            atomic_added = enc.add_segments(donor_keys)
            if not atomic_added:
                raise SystemExit("--atomic-add-donor-segments: the parent's vocabulary already holds every donor segment; nothing to add")
    if enc.arm == "atomic_fixed":
        bad = atomic_extension_problems(a.atomic_add_donor_segments, bool(a.resume), ck["config"] if a.resume else None, set(enc.seg_to_id), donor_keys, excl, v2.base_segment_key)
        if bad:
            raise SystemExit("atomic vocabulary: " + "; ".join(bad))

    teacher = None
    if use_teacher:
        pck = ck if not a.resume else torch.load(a.parent, map_location="cpu", weights_only=False)
        t_model_state, t_cpe_state = weights_of(pck, a.parent_weights)
        t_model = copy.deepcopy(model)
        t_model.load_state_dict(t_model_state, strict=True)
        t_enc = fresh_encoder(pck["cpe_config"], t_cpe_state).to(device)
        if a.donor_language not in t_enc.cfg.languages:
            t_enc.add_language(a.donor_language, init_from=init or None, profile=profile)
        if a.atomic_add_donor_segments:                        # same ids as the student; rows = the parent's <unk>: the teacher's function is the parent's
            t_enc.add_segments([k for k in enc.cfg.atomic_vocab if k not in t_enc.seg_to_id])
        if list(t_enc.cfg.atomic_vocab) != list(enc.cfg.atomic_vocab):      # always: a teacher with other ids would be read with the student's
            raise SystemExit("anchor teacher and student disagree on the atomic vocabulary")
        if list(t_enc.cfg.languages) != list(enc.cfg.languages):
            raise SystemExit("anchor teacher and student disagree on the language list")
        for p in list(t_model.parameters()) + list(t_enc.parameters()):
            p.requires_grad_(False)
        assert not any(p.requires_grad for p in list(t_model.parameters()) + list(t_enc.parameters())), \
            "the anchor teacher must stay frozen (requires_grad False on model and encoder throughout)"
        # train mode (NOT eval) on purpose: frozen means requires_grad False plus the no_grad teacher passes in
        # native_loss3; train mode lets the teacher take the student's dropout draws (enc_rng/body_rng restores),
        # which is what makes the anchor exactly zero at the fork. eval() would disable teacher dropout and
        # silently break that identity.
        t_model.train(); t_enc.train()
        teacher = {"model": t_model, "enc": t_enc, "z_weight": a.anchor_z_weight, "eos_weight": a.anchor_eos_weight,
                   "vel_weight": a.anchor_vel_weight, "vel_null_prob": a.anchor_vel_null_prob}
        del pck

    from pocket_tts.data.audio_utils import convert_audio
    from functools import partial
    cache = partial(cache_audio_rows, mimi=mimi, tokenizer=model.flow_lm.conditioner.tokenizer, convert_audio=convert_audio,
                    device=device, max_s=a.max_seconds, prompt_s=a.prompt_seconds)
    donor, _ = cache(donor_raw)
    donor_dev, _ = cache(donor_dev_raw[:a.max_dev_rows or 200])
    replay, _ = cache(replay_raw)
    replay_dev, _ = cache(replay_dev_raw[:a.max_dev_rows] if a.max_dev_rows else replay_dev_raw)
    pairs = dict(x.split(":") for x in a.twin_pairs.split(",") if x.strip())
    feat = {"segments": 0, "unknown_symbol": 0, "atomic_unknown": 0, "atomic_fallback_base": 0, "unknown_language_rows": 0}

    def pack_of(ipa: str, lang: str | None) -> dict:
        pk = enc.featurize_texts([ipa], [lang], device=torch.device("cpu"), unknown_language="error")
        n = int(pk["lengths"][0])
        for k in feat:
            feat[k] += pk["stats"][k]
        return {"features": pk["features"][0, :n], "seg_ids": pk["seg_ids"][0, :n], "lang_id": int(pk["lang_ids"][0])}

    for it in donor + donor_dev + replay + replay_dev:
        it["pack"] = pack_of(it["ipa"], it.get("language"))
    if a.absorber_eos:
        # end_frame per TRAIN row from the exact cache audio path (convert + trim_edges
        # as in cache_audio_rows), 20 ms energy detector; fail closed on any miss.
        from train_cpe_distill import trim_edges

        def _end_frame(row):
            import soundfile as _sf
            import numpy as np
            _x, _sr = _sf.read(str(row["audio"]), dtype="float32", always_2d=True)
            _wav = trim_edges(convert_audio(torch.from_numpy(_x.T.copy()).mean(0, keepdim=True), _sr, 24000, 1).clamp(-1, 1), 24000)
            _mono = _wav[0].float().cpu().numpy()
            _hop = 480  # 20 ms @ 24 kHz
            _n = int(_mono.shape[0]) // _hop
            if _n == 0:
                return None
            _seg = _mono[: _n * _hop].reshape(_n, _hop)
            _rms = np.sqrt(((_seg.astype(np.float64)) ** 2).mean(axis=1))
            _thr = max(8e-4, 0.015 * float(_rms.max()))
            _act = np.nonzero(_rms > _thr)[0]
            if len(_act) == 0:
                return None
            _end_s = float(_act[-1] + 1) * _hop / 24000.0
            _nn = int(row["latents"].shape[0])
            return max(1, min(_nn, int(math.ceil(_end_s * 12.5 - 1e-9))))

        _miss = 0
        for _it in donor + replay:
            _ef = _end_frame(_it)
            if _ef is None:
                _miss += 1
            else:
                _it["end_frame"] = _ef
        if _miss:
            raise SystemExit(f"--absorber-eos: end_frame coverage gate failed: {_miss} train rows without a detector end (fail-closed)")
        _ks = [int(_it["latents"].shape[0]) - int(_it["end_frame"]) + 1 for _it in donor + replay]
        print(f"absorber_eos: end_frame coverage {len(_ks)}/{len(_ks)} rows; "
              f"K median {int(np.median(_ks))}, K==1 {float(np.mean([k == 1 for k in _ks])):.3f}, K>=3 {float(np.mean([k >= 3 for k in _ks])):.3f}", flush=True)
    contrast_rows = []
    for i, it in enumerate(donor):
        text, n = twin_text(it["ipa"], pairs, seg_cfg)
        if n:
            it["twin_pack"] = pack_of(text, it.get("language"))
            assert it["twin_pack"]["features"].shape[0] == it["pack"]["features"].shape[0], "twin changed the segment count"
            contrast_rows.append(i)
    retain_rows = []
    if a.retain_weight > 0:
        retain_pairs = parse_pairs(a.retain_pairs, "--retain-pairs")
        for i, it in enumerate(donor):
            text, n = twin_text(it["ipa"], retain_pairs, seg_cfg)
            if n:
                it["retain_pack"] = pack_of(text, it.get("language"))
                if it["retain_pack"]["features"].shape[0] != it["pack"]["features"].shape[0]:
                    raise ValueError("the retention edit changed the segment count")
                retain_rows.append(i)
        if len(retain_rows) < a.contrast_batch:
            raise RuntimeError("not enough donor rows carry the plain counterpart of a retained segment")
    use_contrast = a.twin_weight > 0 and a.donor_share > 0
    if use_contrast and len(contrast_rows) < a.contrast_batch:
        raise RuntimeError("not enough donor rows carry a target phone")

    for p in mimi.parameters():
        p.requires_grad_(False)
    layers_trained = parse_layers(a.selective_layers) if a.scope == "selective" else []
    backbone = set_scope(model, a.scope, layers_trained, selective, frozen)
    encoder_params = list(enc.parameters())
    groups = [{"params": encoder_params, "lr": a.lr_encoder, "weight_decay": 0.0, "name": "upb_encoder"}]
    if backbone:
        groups.insert(0, {"params": backbone, "lr": a.lr_backbone, "weight_decay": a.weight_decay, "name": "backbone"})
    # C2 progress heads (trainer-side diagnostics on z; excluded from EMA and from the
    # checkpointed model state dict — saved under their own payload key in save()).
    progress_heads = None
    if a.progress_weight > 0 or a.ending_weight > 0:
        if not 0.0 <= a.text_dropout < 1.0:
            raise SystemExit("C2 coverage gate: text_dropout >= 1.0 would leave zero keep_text rows to supervise")
        _nd = int(round(a.batch_size * a.donor_share))
        _pools = (donor if _nd > 0 else []) + (replay if a.batch_size - _nd > 0 else [])
        for _flag, _key, _w in (("--progress-weight", "progress_remaining", a.progress_weight),
                                ("--ending-weight", "acoustic_done", a.ending_weight)):
            if _w > 0 and not any(it.get(_key) and len(it[_key]) > 0 for it in _pools):
                raise SystemExit(f"C2 coverage gate: {_flag} > 0 but no sampled donor/replay row carries "
                                 f"non-empty {_key} labels; refusing a silent no-op head")
        _zd = model.flow_lm.out_eos.in_features
        progress_heads = {}
        if a.progress_weight > 0:
            progress_heads["progress"] = torch.nn.Linear(_zd, 1).to(device)
        if a.ending_weight > 0:
            progress_heads["ending"] = torch.nn.Linear(_zd, 1).to(device)
        groups.append({"params": [p for h in progress_heads.values() for p in h.parameters()],
                       "lr": a.lr_progress_heads, "weight_decay": 0.0, "name": "progress_heads"})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95))
    named = {f"model.{k}": p for k, p in model.named_parameters() if p.requires_grad}
    named.update({f"cpe.{k}": p for k, p in enc.named_parameters()})
    assert not any(".flow.w_s_t." in k for k in named), "the loss weight must not be trainable"
    ema = T.EMA(named, a.ema_decay) if a.ema_decay > 0 else None

    step = 0
    sampler = {"donor": [[], 0, 0], "replay": [[], 0, 0], "contrast": [[], 0, 0]}
    if a.resume:
        if progress_heads is not None and not ck.get("progress_heads"):
            raise SystemExit("resume: C2 weights > 0 but the checkpoint carries no progress_heads (config mismatch)")
        if progress_heads is None and ck.get("progress_heads"):
            raise SystemExit("resume: checkpoint carries progress_heads but C2 weights are 0 (config mismatch)")
        if progress_heads is not None:
            if set(ck["progress_heads"].keys()) != set(progress_heads.keys()):
                raise SystemExit("resume: checkpoint progress_heads keys "
                                 f"{sorted(ck['progress_heads'].keys())} != requested {sorted(progress_heads.keys())} (config mismatch)")
            for _k, _h in progress_heads.items():
                _h.load_state_dict(ck["progress_heads"][_k], strict=True)
        opt.load_state_dict(ck["optimizer"])
        step, sampler = int(ck["step"]), ck["acq_sampler"]
        random.setstate(ck["rng_python"]); torch.set_rng_state(ck["rng_cpu"])
        if device.type == "cuda" and ck.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all(ck["rng_cuda"])
        T.set_flow_rng_state(model, ck.get("rng_flow"))
        if ema is not None and ck.get("ema"):
            ema.shadow = {k: t.to(device).float() for k, t in ck["ema"].items()}
    if a.resume:                                              # the run keeps the provenance of its fork
        parent = dict(ck["parent"])
        resumed_from = {"path": str(a.resume), "sha256": T.sha256(a.resume), "step": int(ck["step"])}
    else:
        parent = {"path": str(a.parent), "sha256": parent_sha, "step": int(ck["step"]), "weights": a.parent_weights,
                  "mode": "donor_admission_fork" if not language_known else "continuation_known_language",
                  "arm": ck["cpe_config"]["arm"]}
        resumed_from = None
    clip_state = ck.get("clip_stats") if a.resume else None
    parent_cfg = ck["config"]
    del ck

    n_donor = int(round(a.batch_size * a.donor_share))
    contrast_vd = a.voice_dropout if a.donor_voice_dropout < 0 else a.donor_voice_dropout
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
    if a.resume:
        prev = json.loads((a.out / "config.json").read_text()) if (a.out / "config.json").exists() else {}
        config["resumes"] = list(prev.get("resumes", [])) + [resumed_from]
        removed_lines = {n: truncate_log(a.out / n, step) for n in ("train_telemetry.jsonl", "progress.jsonl")}
        config["resumes"][-1]["log_lines_beyond_checkpoint_set_aside"] = removed_lines
    config.update({
        "options": locked_options(a), "parent": parent, "model_sha256": model_sha, "tokenizer_sha256": tok_sha, "contract_revision": 2,
        "recipe_revision": O.RECIPE_REVISION, "contrast_history": CONTRAST_HISTORY, "flow_weight": flow_weight, "donor_voice_dropout_effective": contrast_vd,
        "feature_version": parent_cfg.get("feature_version"), "kind": "donor_admission",
        "sources": {f"upbn/{n}": T.sha256(HERE / n) for n in ("acquire3.py", "objective3.py", "acquire.py", "train.py",
                                                             "encoder.py", "schema_v3.py", "phonetics_v2.py")},
        **({"atomic_segments_added": atomic_added, "atomic_vocab_size": len(enc.cfg.atomic_vocab)} if atomic_added else {}),
        "donor_rows": len(donor), "donor_seconds": float(sum(float(r.get("duration") or 0) for r in donor)),
        "donor_speakers": len({str(r["speaker"]) for r in donor}), "donor_rows_removed_excluded": removed,
        "excluded_segments": sorted(excl), "contrast_rows": len(contrast_rows), "replay_rows": len(replay),
        "donor_dev_rows": len(donor_dev), "replay_dev_rows": len(replay_dev),
        "donor_dev_words_seen_in_train": sum(w in {x for r in donor_raw for x in r["ipa"].split()} for w in dev_words) / max(len(dev_words), 1),
        "dropped_prompt": [d1, d2, d3, d4], "donor_rows_per_step": n_donor, "replay_rows_per_step": a.batch_size - n_donor,
        "replay_rows_by_language": {lg: sum(str(r.get("language")) == lg for r in replay)
                                    for lg in sorted({str(r.get("language")) for r in replay})},
        "layers_trained": layers_trained, "modules_trained": selective if a.scope == "selective" else None,
        "modules_frozen": frozen, "trainable_backbone_parameters": sum(p.numel() for p in backbone),
        "trainable_by_group": {g: sum(p.numel() for k, p in named.items() if O.group_of(k) == g)
                               for g in sorted({O.group_of(k) for k in named})},
        "trainable_encoder_parameters": sum(p.numel() for p in encoder_params), "featurization": feat,
        "languages": list(enc.cfg.languages), "twin_pairs": pairs,
        **({"retain_pairs_parsed": retain_pairs, "retain_rows": len(retain_rows)} if a.retain_weight > 0 else {}),
        **({"c2_label_coverage": {
            "donor_progress_rows": sum(1 for it in donor if it.get("progress_remaining")),
            "donor_ending_rows": sum(1 for it in donor if it.get("acoustic_done")),
            "donor_rows": len(donor),
            "replay_progress_rows": sum(1 for it in replay if it.get("progress_remaining")),
            "replay_ending_rows": sum(1 for it in replay if it.get("acoustic_done")),
            "replay_rows": len(replay)}}
           if progress_heads else {}),
        **({"anchor_eos_pass": "conditioned_pass_only",
            "anchor_cfg_limitation": "no unconditional/CFG pass exists in this trainer for the z/EOS anchors; the "
                                     "serving-time guided combination (cfg) itself is not anchored (section 28)"} if use_anchor else {}),
        **({"anchor_vel_pass": "instantaneous velocity matching to the frozen parent on replay rows at the same "
                               "interpolant point (r8)",
             **({"anchor_vel_null_pass": "keep_text=False velocity matching on a random subset of anchor rows "
                                         "(the unconditional branch cfg serving combines); z/EOS anchors remain "
                                         "conditioned-pass only"} if a.anchor_vel_null_prob > 0 else {})}
            if a.anchor_vel_weight > 0 else {}),
        "manifests_sha256": {str(p): T.sha256(p) for p in (a.donor_manifest, a.donor_dev_manifest, a.replay_manifest, a.replay_dev_manifest)},
    })
    write_json(a.out / "config.json", config)
    t0 = time.time()

    clip_stats = ClipStats(a.clip)

    def draw(name: str, pool: list[int], n: int) -> list[int]:
        st = sampler.setdefault(name, [[], 0, 0])
        out: list[int] = []
        while len(out) < n:
            if st[1] >= len(st[0]):
                st[0] = list(pool); random.shuffle(st[0]); st[1] = 0; st[2] += 1
            take = st[0][st[1]:st[1] + n - len(out)]
            st[1] += len(take)
            out.extend(take)
        return out

    def save(step_now: int) -> None:
        path = a.out / f"checkpoint_{step_now:06d}.pt"
        if path.exists():
            return
        payload = {"schema": T.CHECKPOINT_SCHEMA, "step": step_now, "model": model.state_dict(), "cpe": enc.state_dict(),
                   "cpe_config": enc.cfg.to_json(), "ema": ema.shadow if ema is not None else None,
                   "optimizer": opt.state_dict(), "acq_sampler": sampler, "sampler_order": [], "sampler_pos": 0,
                   "completed_passes": sampler["donor"][2], "rng_python": random.getstate(), "rng_cpu": torch.get_rng_state(),
                   "rng_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                   "rng_flow": T.flow_rng_state(model), "config": config, "clip_stats": clip_stats.state(),
                   "parent": parent, "exposure_rows": step_now * a.batch_size}
        if progress_heads is not None:      # C2 heads live outside the model state dict (serving never sees them)
            payload["progress_heads"] = {k: h.state_dict() for k, h in progress_heads.items()}
        tmp = path.with_name(path.name + ".tmp")
        torch.save(payload, tmp)
        with tmp.open("rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp, path)
        sync_dir(path.parent)
        write_json(a.out / f"checkpoint_{step_now:06d}.json",
                   {"step": step_now, "full": str(path), "full_sha256": T.sha256(path), "parent": parent})

    def evaluate(step_now: int) -> dict:
        done = next((h for h in history if h["step"] == step_now), None)
        if done is not None:
            return done                                        # already in progress.jsonl (resume): never twice
        rec = {"step": step_now,
               "donor_dev": eval_terms(model, enc, donor_dev, a.batch_size, device, a.eval_seed, a.eos_weight),
               "replay_dev": eval_terms(model, enc, replay_dev, a.batch_size, device, a.eval_seed + 1, a.eos_weight)}
        with (a.out / "progress.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        history.append(rec)
        return rec

    history = []
    if a.resume and (a.out / "progress.jsonl").exists():      # the evaluations of the run so far
        history = read_jsonl(a.out / "progress.jsonl")[0]      # truncate_log has already set a torn line aside
    if step == 0 and not a.resume:
        evaluate(0)
        torch.manual_seed(a.seed + 1)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(a.seed + 1)
        if not a.no_initial_save:
            save(0)     # AFTER the seeding: the step-0 checkpoint must hold the generator state the first step starts
                        # from. Saved before it, a resume from step 0 drew other numbers than the straight run
                        # (second review 2026-12-10; the evaluation restores every generator it uses)
    elif step % a.eval_every == 0 or step == last_step:
        evaluate(step)                                         # a run that died between its checkpoint and its evaluation
    model.train(); enc.train()
    by_name = {g["name"]: g for g in opt.param_groups}
    donor_idx, replay_idx = list(range(len(donor))), list(range(len(replay)))
    replay_by_lang: dict[str, list[int]] = {}
    for i, it in enumerate(replay):
        replay_by_lang.setdefault(str(it.get("language")), []).append(i)
    replay_langs_sorted = sorted(replay_by_lang)
    clip_stats.load(clip_state)
    # anchor rows are marked BY POSITION in the mixed main batch: rows[:n_donor] are donor rows and rows[n_donor:]
    # are replay rows (the batch is built donor-first below), so the replay tail is the anchor set for every
    # anchor term (z, EOS, velocity). There is no per-row flag in the manifests; a row is an anchor row iff it
    # was drawn from the replay pool into this position.
    anchor_rows = torch.arange(a.batch_size) >= n_donor          # the replay rows of the main batch
    vd_rows = None
    if contrast_vd != a.voice_dropout:
        vd_rows = torch.where(anchor_rows, torch.tensor(a.voice_dropout), torch.tensor(contrast_vd))
    anchor_calibration = None
    if use_anchor and step == 0 and not a.resume and replay:     # section 28: the step-0 calibration record (audit only; lambda is never tuned here)
        chunk = replay[:a.batch_size]                            # deterministic first replay rows: no sampler draw is consumed
        st, fr = O.rng_snapshot(device), T.flow_rng_state(model)
        with torch.no_grad():                                    # audit only: never pin an autograd graph for the whole run
            _cm_loss, cm = O.native_loss3(model, enc, T.collate(chunk, device), assemble=T.assemble, text_dropout=a.text_dropout,
                                          voice_dropout=a.voice_dropout, fbm=a.flow_batch_multiplier, eos_weight=a.eos_weight,
                                          history_noise=a.history_noise, guided_weight=a.guided_eos_weight, guided_cfg=a.guided_cfg,
                                          anchor={**teacher, "rows": torch.ones(len(chunk), dtype=torch.bool)})
        del _cm_loss
        O.rng_restore(st); T.set_flow_rng_state(model, fr)       # the training (and flow) streams continue untouched
        anchor_calibration = {"step": 0, "anchor_z": cm.get("anchor_z"), "anchor_eos": cm.get("anchor_eos"),
                              "anchor_vel": cm.get("anchor_vel"), "anchor_vel_ratio": cm.get("anchor_vel_ratio"),
                              "anchor_vel_weighted_ratio": cm.get("anchor_vel_weighted_ratio"),
                              "anchor_vel_null": cm.get("anchor_vel_null"),
                              "eos": cm["eos"], "eos_guided": cm.get("eos_guided"), "eos_null": cm.get("eos_null"),
                              "guided_eos_weight": a.guided_eos_weight, "guided_cfg": a.guided_cfg,
                              "anchor_eos_ratio": cm.get("anchor_eos_ratio"),
                              "anchor_eos_weighted_ratio": cm.get("anchor_eos_weighted_ratio"),
                              "anchor_eos_weight": a.anchor_eos_weight, "anchor_z_weight": a.anchor_z_weight,
                              "anchor_vel_weight": a.anchor_vel_weight, "anchor_vel_null_prob": a.anchor_vel_null_prob,
                              "eos_weight": a.eos_weight, "rows": "first replay rows, all anchored",
                              "note": "fork-identity sanity check only: at the fork the student equals the parent, "
                                      "so the anchor terms are ~0 by construction and this record cannot calibrate "
                                      "lambda. Lambda is set before the arm from the drifted-checkpoint measurement "
                                      "(section 28 addendum): lambda * anchor_eos_ratio (the recorded "
                                      "anchor_eos_weighted_ratio) ~0.1-0.3 at the B3@500 drift scale"}
        write_json(a.out / "anchor_calibration.json", anchor_calibration)   # separate file: train_telemetry.jsonl stays one schema per step

    def draw_replay(n: int) -> list[int]:
        if not a.replay_stratified:
            return draw("replay", replay_idx, n)
        out: list[int] = []
        for li in draw("replay_languages", list(range(len(replay_langs_sorted))), n):
            out.extend(draw(f"replay:{replay_langs_sorted[li]}", replay_by_lang[replay_langs_sorted[li]], 1))
        return out

    while step < last_step:
        step += 1
        if "backbone" in by_name:
            by_name["backbone"]["lr"] = a.lr_backbone * T.lr_factor(step, a.steps, a.warmup, a.lr_min_ratio)
        if "progress_heads" in by_name:
            by_name["progress_heads"]["lr"] = a.lr_progress_heads * T.lr_factor(step, a.steps, a.warmup, a.lr_min_ratio)
        by_name["upb_encoder"]["lr"] = a.lr_encoder * T.lr_factor(step, a.steps, a.warmup, a.lr_min_ratio)
        opt.zero_grad(set_to_none=True)
        rows = [donor[i] for i in draw("donor", donor_idx, n_donor)] + [replay[i] for i in draw_replay(a.batch_size - n_donor)]
        loss, m = O.native_loss3(model, enc, T.collate(rows, device), assemble=T.assemble, text_dropout=a.text_dropout,
                                 voice_dropout=a.voice_dropout, fbm=a.flow_batch_multiplier, eos_weight=a.eos_weight,
                                 history_noise=a.history_noise, voice_dropout_rows=vd_rows,
                                 guided_weight=a.guided_eos_weight, guided_cfg=a.guided_cfg,
                                 absorber_eos=a.absorber_eos,
                                 progress_heads=progress_heads, progress_weight=a.progress_weight,
                                 ending_weight=a.ending_weight,
                                 anchor=({**teacher, "rows": anchor_rows} if use_anchor else None))
        rec = dict(m)
        r6_terms: dict = {}
        if use_contrast:
            crow = [donor[i] for i in draw("contrast", contrast_rows, a.contrast_batch)]
            cb = T.collate(crow, device)
            twin_pack = T.collate([{**it, "pack": it["twin_pack"]} for it in crow], device)["pack"]
            twin, cs = O.contrast_terms3(model, enc, cb, twin_pack, assemble=T.assemble, margin=a.twin_margin,
                                         voice_dropout=contrast_vd, frame_frac=a.twin_frame_frac, history_noise=a.history_noise,
                                         **({"detach_twin": a.twin_detach, "keep": teacher if a.twin_keep_weight > 0 else None, "terms": r6_terms}
                                            if (a.twin_detach or a.twin_keep_weight > 0) else {}))
            loss = loss + a.twin_weight * twin
            if a.twin_keep_weight > 0:
                loss = loss + a.twin_keep_weight * r6_terms.pop("keep")
            rec.update(cs)
        if a.retain_weight > 0:
            rrow = [donor[i] for i in draw("retain", retain_rows, a.contrast_batch)]
            rb = T.collate(rrow, device)
            edit_pack = T.collate([{**it, "pack": it["retain_pack"]} for it in rrow], device)["pack"]
            ret, rs = O.retain_terms(model, enc, rb, edit_pack, teacher, assemble=T.assemble, voice_dropout=contrast_vd,
                                     frame_frac=a.retain_frame_frac, history_noise=a.history_noise)
            loss = loss + a.retain_weight * ret
            rec.update(rs)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        loss.backward()
        logging = step % 50 == 0 or step <= 10                # by global step: a resume logs what a straight run logs
        by_group = O.grad_report(named) if logging else None      # before clipping
        gn_b = float(torch.nn.utils.clip_grad_norm_(backbone, a.clip)) if backbone else 0.0
        gn_e = float(torch.nn.utils.clip_grad_norm_(encoder_params, a.clip))
        gn_h = float(torch.nn.utils.clip_grad_norm_(
            [p for h in progress_heads.values() for p in h.parameters()], a.clip)) if progress_heads else 0.0
        if backbone:
            clip_stats.add("backbone", gn_b)
        clip_stats.add("upb_encoder", gn_e)
        if progress_heads:
            clip_stats.add("progress_heads", gn_h)
        opt.step()
        if ema is not None:
            ema.update(step)
        if logging:
            rec.update({"step": step, "loss": float(loss.detach()), "grad_norm_backbone": gn_b, "grad_norm_encoder": gn_e,
                        **({"grad_norm_progress_heads": gn_h} if progress_heads else {}),
                        "grad_norm_by_group": by_group, "clipping": clip_stats.report(),
                        "elapsed_s": time.time() - t0, "donor_passes": sampler["donor"][2],
                        **({"retain_passes": sampler["retain"][2]} if "retain" in sampler else {}),
                        "replay_passes": {k: v[2] for k, v in sampler.items() if k.startswith("replay")}})
            with (a.out / "train_telemetry.jsonl").open("a") as f:
                f.write(json.dumps(rec) + "\n")
        if step in save_steps:
            save(step)
        if step % a.eval_every == 0 or step == last_step:
            evaluate(step)

    result = {"schema": "upb-native-acquisition-result/3", "status": "COMPLETE" if step == a.steps else "STOPPED",
              "steps": step, "scope": a.scope, "elapsed_s": time.time() - t0, "parent": parent, "history": history,
              "config": config, "last_checkpoint": str(a.out / f"checkpoint_{step:06d}.pt"),
              **({"anchor_eos_calibration": anchor_calibration} if anchor_calibration is not None else {})}
    write_json(a.out / "results.json", result)
    print(json.dumps({"status": result["status"], "scope": a.scope, "steps": step, "last": history[-1] if history else None}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
