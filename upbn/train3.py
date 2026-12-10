#!/usr/bin/env python3
"""Parent / joint training, recipe revision 3: `train.py` run unchanged with the corrected objective around it.

`train.py` (revision 2) is imported and its `main` is called; this wrapper replaces three of its module-level names
for the duration of the run, the pattern `train_repa.py` already uses:

  make_model    the learned loss weight of the flow objective is replaced by the constant reference before any
                state is loaded (objective3.fix_flow_weight): it has no parameters, so the unchanged trainer cannot
                put it in the optimiser, in the clipped group or in the EMA;
  native_loss   objective3.native_loss3 (same total; terms reported separately; optional --history-noise);
  clipping      torch.nn.utils.clip_grad_norm_ is observed, not changed: gradient norm per parameter group before
                clipping and the share of clipped steps go to <out>/train_terms.jsonl every 50 steps, together
                with the unweighted flow_diag / flow_distill / EOS terms.

A fixed loss weight changes the optimisation recipe (loss scale seen by the optimiser, composition of the clipped
norm), not only the logs: a revision-3 parent is a new recipe, to be compared with a revision-2 parent as such.
Extra option, removed from the command line before `train.py` parses it: --history-noise STD.
<out>/revision3.json records the revision, the reference weight and the source hashes."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from upbn import objective3 as O  # noqa: E402
from upbn import train as T  # noqa: E402

STATE: dict = {"calls": 0, "terms": None, "model": None, "enc_params": None, "clip": {}, "out": None, "noise": 0.0}


def pop_option(argv: list[str], name: str, default: float) -> float:
    if name in argv:
        i = argv.index(name)
        value = float(argv[i + 1])
        del argv[i:i + 2]
        return value
    return default


def main() -> int:
    # NOT VALIDATED (implementation audit 2026-12-10, D-06; never run on a GPU): with --init-from a revision-2
    # checkpoint the base trainer copies the stored loss-weight tensors back into the EMA; on --resume the step
    # labels of train_terms.jsonl restart; with --accum > 1 only the last micro-batch is logged; the group norms are
    # taken after clipping. No stage of the corrected campaign uses this wrapper. It refuses to run until these are
    # fixed, tested through train.main and smoked.
    raise SystemExit("train3.py is not validated (reviews/20261210_neon_r3_audit, D-06): it must not be used yet")
    argv = sys.argv
    STATE["noise"] = pop_option(argv, "--history-noise", 0.0)
    STATE["out"] = Path(argv[argv.index("--out") + 1])
    original_make, original_clip = T.make_model, torch.nn.utils.clip_grad_norm_

    def make_model(model_dir, pocket_root, batch_size, device):
        model, mimi = original_make(model_dir, pocket_root, batch_size, device)
        info = O.fix_flow_weight(model)
        STATE["model"] = model
        STATE["out"].mkdir(parents=True, exist_ok=True)
        (STATE["out"] / "revision3.json").write_text(json.dumps({
            "recipe_revision": O.RECIPE_REVISION, "flow_weight": info, "history_noise": STATE["noise"],
            "sources": {f"upbn/{n}": T.sha256(HERE / n) for n in ("train3.py", "objective3.py", "train.py", "encoder.py")}},
            indent=2) + "\n")
        return model, mimi

    def native_loss(model, enc, batch, *, text_dropout=0.0, voice_dropout=0.0, fbm=1, eos_weight=0.1, force_null=False):
        total, m = O.native_loss3(model, enc, batch, assemble=T.assemble, text_dropout=text_dropout,
                                  voice_dropout=voice_dropout, fbm=fbm, eos_weight=eos_weight, force_null=force_null,
                                  history_noise=STATE["noise"])
        if model.training:
            STATE["terms"], STATE["enc_params"] = m, {f"cpe.{k}": p for k, p in enc.named_parameters()}
        return total, m

    def clip_grad_norm_(parameters, max_norm, *args, **kw):
        params = list(parameters)
        norm = original_clip(params, max_norm, *args, **kw)
        ids = {id(p) for p in params}
        is_backbone = STATE["model"] is not None and any(id(p) in ids for p in STATE["model"].parameters())
        group = "backbone" if is_backbone else "upb_encoder"
        c = STATE["clip"].setdefault(group, [0, 0])
        c[0] += 1; c[1] += float(norm) > max_norm
        if is_backbone:
            STATE["calls"] += 1
        elif STATE["calls"] % 50 == 0 or STATE["calls"] <= 10:          # the encoder group is clipped last in a step
            named = {f"model.{k}": p for k, p in STATE["model"].named_parameters()} | (STATE["enc_params"] or {})
            # norms after clipping; the pre-clip total of each clipped group is in train.py's own telemetry
            rec = {"step": STATE["calls"], "terms": STATE["terms"], "grad_norm_by_group_after_clip": O.grad_report(named),
                   "clipping": {g: {"steps": n, "clipped_share": h / n} for g, (n, h) in STATE["clip"].items()}}
            STATE["clip"] = {}
            with (STATE["out"] / "train_terms.jsonl").open("a") as f:
                f.write(json.dumps(rec) + "\n")
        return norm

    T.make_model, T.native_loss, torch.nn.utils.clip_grad_norm_ = make_model, native_loss, clip_grad_norm_
    try:
        return T.main()
    finally:
        T.make_model, torch.nn.utils.clip_grad_norm_ = original_make, original_clip


if __name__ == "__main__":
    raise SystemExit(main())
