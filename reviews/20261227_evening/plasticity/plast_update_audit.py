#!/usr/bin/env python3
"""CPU-only auditor for PLAST DE->ES arms: per-module update norms vs the parent checkpoint.

Given the parent checkpoint (DEACQ-S{11,23} checkpoint_000500, --parent-weights ema) and one or
more arm checkpoints (acquire3 saves at steps 100/250/500), computes per-module ||theta_arm -
theta_parent||_2, update-to-weight ratio ||delta||/||theta_parent||, and a trainable-coverage
check against the arm's --scope specification (frozen tensors must be bit-identical to the
parent; trainable tensors that did not move are reported).

Memory: one checkpoint at a time. Each file is loaded with mmap (torch >= 2.1 zip checkpoints)
and its state dicts are released before the next load; the parent reference norms are the only
resident tensors besides the current arm. Run on a worker via $STAGE/cpu.sh, or anywhere CPU-only.

Scope classification replicates upbn/acquire3.py:set_scope (lines 183-203) by NAME, without
building the model: every backbone tensor starts frozen; joint unfreezes all except
conditioner.embed.weight and --freeze-modules; selective unfreezes the listed transformer
layers plus --selective-modules (default out_eos); encoder unfreezes nothing in the backbone.
The UPB encoder (checkpoint key "cpe") is trainable in every scope (acquire3.py:641-644).

Usage (LAN, on a worker):
  python3 plast_update_audit.py --parent PARENT.ckpt --parent-weights ema \
      --arm L3-S11-500=PATH:scope=selective:layers=0,13-23:modules=out_eos \
      --arm L4-S11-500=PATH:scope=joint --out plast_update_audit.json

Self-test (no checkpoint, no GPU):
  python3 plast_update_audit.py --selftest
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

# Backbone module short names -> flow_lm attribute prefixes (acquire3.py MODULES, line 60-61).
MODULE_PREFIX = {
    "flow_net": "flow_lm.flow_net",
    "input_linear": "flow_lm.input_linear",
    "out_norm": "flow_lm.out_norm",
    "out_eos": "flow_lm.out_eos",
    "speaker_proj": "flow_lm.speaker_proj_weight",
    "bos": "flow_lm.bos",  # matches bos_emb and bos_before_voice
}
BYPASSED = "flow_lm.conditioner.embed.weight"  # always frozen (acquire3.py:192; train.py:497)


def parse_layers(spec: str) -> list[int]:
    """Same grammar as upbn/acquire.py:parse_layers: '0,13-23' -> [0,13,...,23]."""
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return sorted(out)


def is_trainable(name: str, scope: str, layers: list[int], modules: list[str], frozen: list[str]) -> bool:
    """Backbone-tensor trainability under acquire3.set_scope, by checkpoint key name."""
    if scope == "encoder":
        return False
    if scope == "joint":
        if name == BYPASSED:
            return False
        return not any(name.startswith(MODULE_PREFIX[m]) for m in frozen if m in MODULE_PREFIX)
    if scope == "selective":
        if name.startswith("flow_lm.transformer.layers."):
            try:
                idx = int(name.split(".")[3])
            except (IndexError, ValueError):
                return False
            return idx in layers
        return any(name.startswith(MODULE_PREFIX[m]) for m in modules if m in MODULE_PREFIX)
    raise ValueError(f"unknown scope {scope!r}")


def module_of_model_key(name: str) -> str:
    """Coarse per-module group for aggregation (mirrors objective3.group_of, objective3.py:516-527)."""
    if name.startswith("flow_lm.transformer.layers."):
        return "layer_%02d" % int(name.split(".")[3])
    for key, grp in (("flow_lm.flow_net", "flow_net"), ("flow_lm.out_eos", "out_eos"),
                     ("flow_lm.input_linear", "input_linear"), ("flow_lm.out_norm", "out_norm"),
                     ("flow_lm.speaker_proj_weight", "speaker_proj"), ("flow_lm.bos_emb", "bos"),
                     ("flow_lm.bos_before_voice", "bos"), ("flow_lm.z_proj", "z_proj"),
                     ("flow_lm.conditioner.", "conditioner"), ("flow.", "flow_objective")):
        if name.startswith(key):
            return grp
    return "other_backbone"


def module_of_cpe_key(name: str) -> str:
    head = name.split(".")[0]
    if head == "ctx_blocks" and len(name.split(".")) > 1:
        return f"ctx_blocks.{name.split('.')[1]}"
    if head == "lang_film":
        return "lang_film." + (name.split(".")[1] if len(name.split(".")) > 1 else "")
    return head


def load_checkpoint(path: Path) -> dict:
    """Load one checkpoint on CPU. mmap keeps tensors lazily paged where supported."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except (TypeError, RuntimeError):
        return torch.load(path, map_location="cpu", weights_only=False)


def weights_of(ck: dict, which: str) -> tuple[dict, dict]:
    """(model_state, cpe_state) with EMA overlay if requested; mirrors acquire3.weights_of (460-469)."""
    model_state, cpe_state = dict(ck["model"]), dict(ck["cpe"])
    if which == "ema":
        if not ck.get("ema"):
            raise SystemExit("--parent-weights ema: checkpoint has no EMA")
        for k, t in ck["ema"].items():
            group, name = k.split(".", 1)
            tgt = model_state if group == "model" else cpe_state
            tgt[name] = t.detach().cpu().to(tgt[name].dtype)
    return model_state, cpe_state


def _sqnorm(t: torch.Tensor) -> float:
    return float(t.detach().float().square().sum())


def compare_state(parent: dict, arm: dict, *, source: str, scope: str, layers, modules, frozen) -> dict:
    """Per-key and per-module update norms of arm vs parent for one state dict (model or cpe)."""
    per_module: dict[str, dict] = {}
    frozen_moved: list[str] = []
    shape_mismatch: list[str] = []
    trainable_still: list[str] = []
    missing, extra = [], []
    total_sq = parent_sq = 0.0
    trainable_sq = 0.0
    for name, p_tensor in parent.items():
        grp = module_of_model_key(name) if source == "model" else module_of_cpe_key(name)
        agg = per_module.setdefault(grp, {"delta_sq": 0.0, "parent_sq": 0.0, "n_tensors": 0,
                                          "n_params": 0, "max_abs_delta": 0.0})
        agg["n_tensors"] += 1
        agg["n_params"] += int(p_tensor.numel())
        psq = _sqnorm(p_tensor)
        agg["parent_sq"] += psq
        parent_sq += psq
        if name not in arm:
            missing.append(name)
            continue
        a_tensor = arm[name]
        if a_tensor.shape != p_tensor.shape:
            # Expected for lang_film.w after add_language (acquire3.py:544, encoder.py:257-284):
            # the arm carries one extra row (the donor language). Compare the shared prefix rows
            # and record the mismatch instead of failing; the new row's update vs its init is
            # not recoverable from the parent checkpoint alone.
            shape_mismatch.append(f"{name}: arm {tuple(a_tensor.shape)} vs parent {tuple(p_tensor.shape)}")
            if a_tensor.dim() == p_tensor.dim() and a_tensor.shape[1:] == p_tensor.shape[1:]:
                n = min(a_tensor.shape[0], p_tensor.shape[0])
                sl_p = p_tensor[:n].float()
                sl_a = a_tensor[:n].float()
                dsq0 = _sqnorm(sl_a - sl_p)
                agg["delta_sq"] += dsq0
                total_sq += dsq0
                agg["max_abs_delta"] = max(agg["max_abs_delta"], float((sl_a - sl_p).abs().max()))
            continue
        dsq = _sqnorm(a_tensor.float() - p_tensor.float())
        agg["delta_sq"] += dsq
        total_sq += dsq
        agg["max_abs_delta"] = max(agg["max_abs_delta"], float((a_tensor.float() - p_tensor.float()).abs().max()))
        if source == "model":
            trainable = is_trainable(name, scope, layers, modules, frozen)
        else:
            trainable = True  # encoder trains under every scope (acquire3.py:641-644)
        if trainable:
            trainable_sq += dsq
            if dsq == 0.0:
                trainable_still.append(name)
        elif dsq != 0.0:
            frozen_moved.append(name)
    for name in arm:
        if name not in parent:
            extra.append(name)
    modules_out = {}
    for grp, agg in sorted(per_module.items()):
        modules_out[grp] = {
            "delta_norm": math.sqrt(agg["delta_sq"]),
            "parent_norm": math.sqrt(agg["parent_sq"]),
            "update_to_weight": math.sqrt(agg["delta_sq"]) / math.sqrt(agg["parent_sq"]) if agg["parent_sq"] > 0 else None,
            "n_tensors": agg["n_tensors"], "n_params": agg["n_params"],
            "max_abs_delta": agg["max_abs_delta"],
        }
    return {
        "total_delta_norm": math.sqrt(total_sq),
        "trainable_delta_norm": math.sqrt(trainable_sq),
        "parent_norm": math.sqrt(parent_sq),
        "update_to_weight": math.sqrt(total_sq) / math.sqrt(parent_sq) if parent_sq > 0 else None,
        "modules": modules_out,
        "frozen_but_moved": frozen_moved,
        "shape_mismatch": shape_mismatch,
        "trainable_but_still": trainable_still,
        "missing_in_arm": missing,
        "extra_in_arm": extra,
    }


def parse_arm_spec(spec: str) -> tuple[str, Path, dict]:
    """LABEL=PATH:scope=...:layers=...:modules=...:frozen=...  (path may not contain ':scope=')."""
    label, _, rest = spec.partition("=")
    if not label or not rest:
        raise SystemExit(f"--arm expects LABEL=PATH[:scope=..], got {spec!r}")
    marker = ":scope="
    if marker in rest:
        path_s, _, opt_s = rest.partition(marker)
        opts = {"scope": "joint"}
        for kv in ("scope=" + opt_s).split(":"):
            k, _, v = kv.partition("=")
            opts[k] = v
    else:
        path_s, opts = rest, {"scope": "joint"}
    return label, Path(path_s), {
        "scope": opts.get("scope", "joint"),
        "layers": parse_layers(opts["layers"]) if opts.get("layers") else [],
        "modules": [m.strip() for m in opts.get("modules", "out_eos").split(",") if m.strip()],
        "frozen": [m.strip() for m in opts.get("frozen", "").split(",") if m.strip()],
    }


def audit(parent_path: Path, parent_weights: str, arm_specs: list[str], arm_weights: str) -> dict:
    pck = load_checkpoint(parent_path)
    parent_model, parent_cpe = weights_of(pck, parent_weights)
    parent_step = pck.get("step")
    del pck
    arms: dict[str, dict] = {}
    for spec in arm_specs:
        label, path, scop = parse_arm_spec(spec)
        ck = load_checkpoint(path)
        arm_model, arm_cpe = weights_of(ck, arm_weights)
        step = ck.get("step")
        del ck
        arms[label] = {
            "checkpoint": str(path), "step": step, "scope_spec": {**scop, "layers": scop["layers"]},
            "model": compare_state(parent_model, arm_model, source="model", **scop),
            "cpe": compare_state(parent_cpe, arm_cpe, source="cpe", **scop),
        }
        del arm_model, arm_cpe
    return {"parent": str(parent_path), "parent_weights": parent_weights, "parent_step": parent_step,
            "arm_weights": arm_weights, "arms": arms}


def selftest() -> int:
    torch.manual_seed(0)
    parent_model = {
        "flow_lm.transformer.layers.0.self_attn.q_proj.weight": torch.randn(4, 4),
        "flow_lm.transformer.layers.5.self_attn.q_proj.weight": torch.randn(4, 4),
        "flow_lm.transformer.layers.13.mlp.fc1.weight": torch.randn(8, 4),
        "flow_lm.out_eos.weight": torch.randn(1, 4),
        "flow_lm.flow_net.weight": torch.randn(4, 4),
        "flow_lm.input_linear.weight": torch.randn(4, 4),
        "flow_lm.conditioner.embed.weight": torch.randn(10, 4),
        "flow_lm.bos_emb": torch.randn(4),
    }
    parent_cpe = {"lang_film.w": torch.zeros(3, 2), "out_proj.weight": torch.randn(4, 4)}
    arm_model = {k: v.clone() for k, v in parent_model.items()}
    arm_cpe = {k: v.clone() for k, v in parent_cpe.items()}
    # selective 0,13-23 + out_eos: these move; layer 5, flow_net, input_linear, embed stay.
    for k in ("flow_lm.transformer.layers.0.self_attn.q_proj.weight",
              "flow_lm.transformer.layers.13.mlp.fc1.weight", "flow_lm.out_eos.weight"):
        arm_model[k] = arm_model[k] + 0.01
    arm_model["flow_lm.flow_net.weight"] = arm_model["flow_lm.flow_net.weight"] + 0.01  # must be flagged
    arm_cpe["lang_film.w"] = arm_cpe["lang_film.w"] + 0.02  # new es row would live here; encoder always trains
    scop = {"scope": "selective", "layers": parse_layers("0,13-23"), "modules": ["out_eos"], "frozen": []}
    m = compare_state(parent_model, arm_model, source="model", **scop)
    c = compare_state(parent_cpe, arm_cpe, source="cpe", **scop)
    checks = [
        ("layers-parse", scop["layers"] == [0] + list(range(13, 24))),
        ("frozen-moved-flagged", m["frozen_but_moved"] == ["flow_lm.flow_net.weight"]),
        ("layer5-still-frozen-ok", "flow_lm.transformer.layers.5.self_attn.q_proj.weight" not in m["frozen_but_moved"]
                                    and m["modules"]["layer_05"]["delta_norm"] == 0.0),
        ("embed-still", m["modules"]["conditioner"]["delta_norm"] == 0.0),
        ("trainable-moved", m["modules"]["layer_00"]["delta_norm"] > 0 and m["modules"]["out_eos"]["delta_norm"] > 0),
        ("update-to-weight", m["modules"]["layer_00"]["update_to_weight"] is not None
                             and abs(m["modules"]["layer_00"]["update_to_weight"]
                                     - m["modules"]["layer_00"]["delta_norm"] / m["modules"]["layer_00"]["parent_norm"]) < 1e-12),
        ("encoder-always-trains", c["modules"]["lang_film.w"]["delta_norm"] > 0 and not c["frozen_but_moved"]),
        ("joint-classifies", is_trainable("flow_lm.flow_net.weight", "joint", [], [], [])
                             and not is_trainable(BYPASSED, "joint", [], [], [])
                             and not is_trainable("flow_lm.flow_net.weight", "encoder", [], [], [])),
        ("arm-spec-parse", parse_arm_spec("L3=/tmp/x.pt:scope=selective:layers=0,13-23")[2]["layers"] == [0] + list(range(13, 24))),
    ]
    failed = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(f"selftest {'PASS' if ok else 'FAIL'} {n}")
    if failed:
        print(f"selftest FAIL ({len(failed)}): {failed}")
        return 1
    print("selftest PASS all")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--selftest", action="store_true", help="tiny synthetic-tensor test; no checkpoint needed")
    p.add_argument("--parent", type=Path)
    p.add_argument("--parent-weights", choices=("raw", "ema"), default="ema")
    p.add_argument("--arm-weights", choices=("raw", "ema"), default="raw")
    p.add_argument("--arm", action="append", default=[],
                   help="LABEL=PATH:scope=encoder|selective|joint:layers=0,13-23:modules=out_eos:frozen= (repeatable)")
    p.add_argument("--out", type=Path, help="write JSON here (default: stdout)")
    a = p.parse_args(argv)
    if a.selftest:
        return selftest()
    if not a.parent or not a.arm:
        p.error("--parent and at least one --arm are required (or --selftest)")
    result = audit(a.parent, a.parent_weights, a.arm, a.arm_weights)
    text = json.dumps(result, indent=1, ensure_ascii=False)
    if a.out:
        a.out.write_text(text + "\n")
        for label, arm in result["arms"].items():
            mm, cc = arm["model"], arm["cpe"]
            print(f"{label}: step={arm['step']} backbone ||delta||={mm['total_delta_norm']:.6g} "
                  f"u/w={mm['update_to_weight']:.6g} frozen_moved={len(mm['frozen_but_moved'])} "
                  f"| encoder ||delta||={cc['total_delta_norm']:.6g} u/w={cc['update_to_weight']:.6g}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
