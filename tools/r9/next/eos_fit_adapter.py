#!/usr/bin/env python3
"""Refit of the EOS head on a native-evaluator dump with the EXISTING D1 fit tool, unchanged (EOS_PLAYBOOK section 3:
`eos_head_refit.py fit`, logistic regression towards the existing head, item-balanced). No second fitter is written:
this file only (1) presents the dump of eos_dump.py in the layout that tool reads, (2) proves that the dumped states
are what the head read (the checkpoint's own head applied to them reproduces the dumped logits), (3) applies the old
and the new head to every trajectory and hands the logits to eos_replay.screen, next to the bias-only baseline, and
(4) records what the new head is valid for (one checkpoint, one weight set, one guidance value: the head reads the
guidance-combined state). Selection uses the fit split only; the replay split is read, never selected on. An offline
replay is a screen, not a result: after a different stop the trajectory would differ (free-running confirmation next).
CPU, worker only for the run (numpy; torch only to read and write the two head files). NOT YET RUN.
usage: eos_fit_adapter.py DUMP_DIR[,DUMP_DIR...] ITEMS.jsonl HEAD_ORIG.pt OUT_DIR FIT_TOOL.py [--l2 1e-3] [--threshold -1] [--countdown 1]
  DUMP_DIR    outputs of eos_dump.py for ONE checkpoint (eos_dump.json COMPLETE, dump_index.jsonl, dump/*.npz), e.g.
              OUT/kab,OUT/preserve of run_eos_dump.sh. The L2 strength is fixed before the run (default 1e-3, the D1
              value): running the adapter again with another value and choosing by the replay split is selection on it.
              Whether the fit tool needs anything beside "zc" in its files is NOT known off the worker: first use is a dry run.
  ITEMS.jsonl one labelled item per trajectory: id = "condition|filename|seed", split fit|replay|confirm BY SPEAKER
              (split_of), language, group,
              end_min, end_max, reject (eos_replay.label_item), logits are taken from the dump
  HEAD_ORIG.pt the checkpoint's head for the dumped weight set (validation/extract_head.py)"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eos_replay as er  # noqa: E402

TOLERANCE = 2e-3          # dumped float32 logit against a float64 recomputation from the dumped state


def item_id(row: dict) -> str:
    return f"{row['condition']}|{row['filename']}|{row['seed']}"


def join(index: list[dict], items: list[dict], verify_split: bool = False) -> tuple[list[tuple[dict, dict]], list[str]]:
    """Pairs (dump row, labelled item) and the problems that forbid a fit."""
    by_id = {item_id(r): r for r in index}
    problems = []
    if len(by_id) != len(index):
        problems.append("the dump index repeats a trajectory")
    ids = [it.get("id") for it in items]
    if any(not isinstance(i, str) or not i for i in ids):
        return [], ["an item without an id"]
    if len(set(ids)) != len(ids):
        problems.append("duplicate item ids")
    missing = sorted(set(ids) - set(by_id))
    if missing:
        problems.append(f"{len(missing)} labelled items are not in the dump, e.g. {missing[:2]}")
    unlabelled = sorted(set(by_id) - set(ids))
    if unlabelled:
        problems.append(f"{len(unlabelled)} dumped trajectories have no labelled item, e.g. {unlabelled[:2]}")
    speakers = lambda split: {(str(by_id[it["id"]].get("language")), str(by_id[it["id"]].get("speaker"))) for it in items   # noqa: E731
                              if it.get("split") == split and it.get("id") in by_id and by_id[it["id"]].get("speaker") is not None}
    bad = [it.get("id") for it in items if it.get("split") not in ("fit", "replay", "confirm")]
    if bad:
        problems.append(f"{len(bad)} items without a fit / replay / confirm split")
    for split in ("fit", "replay"):
        if not any(it.get("split") == split and not it.get("reject") for it in items):
            problems.append(f"no labelled item in the {split} split")
    if speakers("fit") & (speakers("replay") | speakers("confirm")) or speakers("replay") & speakers("confirm"):
        problems.append("a speaker is in more than one split")
    for it in items:
        d = by_id.get(it.get("id"))
        if d is not None and str(d.get("language")) != str(it.get("language")):
            problems.append(f"{it['id']}: language {it.get('language')} in the items, {d.get('language')} in the dump"); break
    texts = lambda split: {by_id[it["id"]].get("ipa") for it in items if it.get("split") == split and it.get("id") in by_id}                 # noqa: E731
    shared = (texts("fit") & (texts("replay") | texts("confirm")) | texts("replay") & texts("confirm")) - {None, ""}
    if shared:
        problems.append(f"{len(shared)} texts are in both the fit and the replay split (or in the confirm split too)")
    if verify_split:
        wrong = [it["id"] for it in items if it["id"] in by_id and by_id[it["id"]].get("speaker") is not None
                 and it.get("split") != split_of(str(by_id[it["id"]].get("language")), str(by_id[it["id"]]["speaker"]))]
        if wrong:
            problems.append(f"{len(wrong)} items are not in the split their speaker gives (split_of), e.g. {wrong[:2]}")
    if any(by_id[i].get("speaker") is None for i in ids if i in by_id):
        problems.append("dump rows without a speaker: the splits cannot be shown disjoint by speaker")
    return [(by_id[it["id"]], it) for it in items if it.get("id") in by_id], problems


def split_of(language: str, speaker: str, salt: str = "upb-eos-split/1") -> str:
    """fit / replay / confirm by SPEAKER (a third each, deterministic): the confirmation is free-running on items
    whose speaker was in neither the fit nor the offline replay, although they come from the same panels."""
    import hashlib
    h = int(hashlib.sha256(f"{salt}|{language}|{speaker}".encode()).hexdigest(), 16) % 3
    return ("fit", "replay", "confirm")[h]


def apply_head(z, weight, bias: float) -> list[float]:
    """Logits of a head on dumped states (rows = frames)."""
    return [float(sum(a * b for a, b in zip(row, weight)) + bias) for row in z] if not hasattr(z, "dot") else [float(v) for v in (z.dot(weight) + bias)]


def head_consistency(recomputed: list[float], dumped: list[float], tolerance: float = TOLERANCE) -> float | None:
    """Largest absolute difference, or None when the lengths differ or a value is not finite."""
    if not recomputed or len(recomputed) != len(dumped) or any(v != v or abs(v) == float("inf") for v in list(recomputed) + list(dumped)):
        return None                                  # a non-finite value is never "consistent" (nan > tolerance is False)
    return max((abs(a - b) for a, b in zip(recomputed, dumped)), default=0.0)


def d1_label(it: dict) -> dict:
    """One item in the D1 tool's label format (as its wrapper of 2026-12-02 wrote it)."""
    ok = not it.get("reject")
    out = {"ok": ok, "end_min": it.get("end_min"), "end_max": it.get("end_max")}
    if not ok:
        out["why"] = str(it.get("reject"))
    return out


def valid_for(dump_meta: dict, head_set: str) -> dict:
    """What a head fitted on this dump may be used with. Raises when the dump does not say."""
    eff = dump_meta.get("effective_config") or {}
    ck = dump_meta.get("checkpoint") or {}
    cfgs = eff.get("cfg") if isinstance(eff.get("cfg"), list) else [eff.get("cfg")]
    if dump_meta.get("status") != "COMPLETE" or len(cfgs) != 1 or cfgs[0] is None or not ck.get("sha256") or ck.get("weights") not in ("raw", "ema"):
        raise ValueError("the dump does not record one guidance value, a checkpoint sha256 and its weight set")
    if ck["weights"] != head_set:
        raise ValueError(f"the dump was generated with the {ck['weights']} weights, the head given is the {head_set} head")
    return {"checkpoint_sha256": ck["sha256"], "weights": ck["weights"], "cfg": cfgs[0], "never_a_training_parent": True}


def main(argv: list[str]) -> int:
    a, opts = list(argv), {"--l2": "1e-3", "--threshold": "-1", "--countdown": "1", "--head-set": None}
    pos = []
    while a:
        x = a.pop(0)
        if x in opts:
            opts[x] = a.pop(0)
        else:
            pos.append(x)
    dumps = pos[0].split(",") if pos else []
    if len(pos) != 5 or opts["--head-set"] not in ("raw", "ema"):
        print(__doc__ + "\n  --head-set raw|ema is required: the weight set HEAD_ORIG.pt was extracted from", file=sys.stderr)
        return 2
    _, items_p, head_p, out, tool = pos
    if os.path.exists(out):
        print(f"{out} exists", file=sys.stderr)
        return 6
    import numpy as np
    import torch
    index, vfs = [], []
    try:
        for dump in dumps:                                   # several dumps of ONE checkpoint (e.g. donor rows, preservation panel)
            vfs.append(valid_for(json.load(open(os.path.join(dump, "eos_dump.json"), encoding="utf-8")), opts["--head-set"]))
            index += [{**json.loads(x), "dump": dump} for x in open(os.path.join(dump, "dump_index.jsonl"), encoding="utf-8") if x.strip()]
        if any(v != vfs[0] for v in vfs):
            raise ValueError("the dumps are not of one checkpoint, weight set and guidance value")
    except ValueError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 4
    vf = vfs[0]
    items = [json.loads(x) for x in open(items_p, encoding="utf-8") if x.strip()]
    pairs, problems = join(index, items, verify_split=True)
    head = torch.load(head_p, map_location="cpu", weights_only=False)
    w0, b0 = head["weight"].double().numpy().reshape(-1), float(head["bias"].reshape(-1)[0])
    worst = 0.0
    for d, it in pairs:
        f = np.load(os.path.join(d["dump"], d["file"]))
        if f["z"].ndim != 2 or f["z"].shape[1] != w0.shape[0]:
            problems.append(f"{it['id']}: saved states of shape {f['z'].shape} for a head of {w0.shape[0]} weights")
            break
        c = head_consistency(apply_head(f["z"].astype("float64"), w0, b0), [float(v) for v in f["logit"]])
        if c is None or c > TOLERANCE:
            problems.append(f"{it['id']}: the given head does not reproduce the dumped logits (max difference {c}): wrong head, weight set or state")
            break
        worst = max(worst, c)
    if problems:
        print("REFUSED: " + "; ".join(problems[:6]), file=sys.stderr)
        return 4
    os.makedirs(os.path.join(out, "d1", "dump"))
    labels, stems = {}, {}
    for n_item, (d, it) in enumerate(pairs):
        if it["split"] != "fit":
            continue
        lang, name = str(d["language"]), f"item{n_item:06d}"                  # no punctuation of ours in the fit tool's file names
        stems[name] = it["id"]
        os.makedirs(os.path.join(out, "d1", "dump", lang), exist_ok=True)
        np.savez(os.path.join(out, "d1", "dump", lang, f"{name}.v.npz"), zc=np.load(os.path.join(d["dump"], d["file"]))["z"])
        labels[f"{lang}|{name}|v"] = d1_label(it)
    lab_p = os.path.join(out, "d1", "labels_fit.json")
    json.dump({"items": labels}, open(lab_p, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(stems, open(os.path.join(out, "d1", "stems.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    new_p = os.path.join(out, "head_refit.pt")
    cmd = [sys.executable, tool, "fit", "--fit", f"{os.path.join(out, 'd1', 'dump')}:{lab_p}", "--head", head_p, "--out", new_p, "--branch", "cfg", "--cfg", "1", "--l2", opts["--l2"]]
    run = subprocess.run(cmd, capture_output=True, text=True)
    open(os.path.join(out, "fit_tool.log"), "w", encoding="utf-8").write(run.stdout + "\n--- stderr ---\n" + run.stderr)
    body = {"schema": "upb-eos-refit/1", "status": "FAILED", "fit_tool": tool, "fit_tool_rc": run.returncode, "command": cmd, "l2": opts["--l2"],
            "head_reproduces_dumped_logits_max_abs_difference": worst, "fit_items": len(labels), "valid_for": vf}
    if run.returncode != 0 and os.path.exists(new_p):
        os.replace(new_p, new_p + ".from_failed_fit")       # never leave a usable head name after a failed fit
    new = torch.load(new_p, map_location="cpu", weights_only=False) if run.returncode == 0 and os.path.exists(new_p) else None
    if new is not None:
        w1, b1 = new["weight"].double().numpy().reshape(-1), float(new["bias"].reshape(-1)[0])
        if w1.shape != w0.shape or not np.isfinite(w1).all() or not np.isfinite(b1) or not float(w1.dot(w1)) > 0:
            body["fit_problem"] = "the refitted head is not a finite, non-zero vector of the original size"
            new = None
    if new is not None:
        full, per_new = [], {}
        for d, it in pairs:
            if it["split"] == "confirm":
                continue                                    # never read offline: kept for the free-running confirmation
            f = np.load(os.path.join(d["dump"], d["file"]))
            full.append({**it, "logits": [float(v) for v in f["logit"]]})
            per_new[it["id"]] = apply_head(f["z"].astype("float64"), w1, b1)
        shifts = [-3, -2.5, -2, -1.5, -1, -0.5, 0, 0.5, 1]
        body["screen"] = er.screen(full, float(opts["--threshold"]), int(opts["--countdown"]), shifts, heads={"refit": per_new})
        body["head"] = {"cosine_to_original": float(w0.dot(w1) / ((w0.dot(w0) ** 0.5) * (w1.dot(w1) ** 0.5))), "bias_original": b0, "bias_refit": b1}
        body["status"] = "COMPLETE"
    with open(os.path.join(out, "eos_refit.json.tmp"), "w", encoding="utf-8") as f:
        json.dump(body, f, ensure_ascii=False, indent=1)
    os.replace(os.path.join(out, "eos_refit.json.tmp"), os.path.join(out, "eos_refit.json"))
    print(json.dumps({k: body.get(k) for k in ("status", "fit_tool_rc", "fit_items", "valid_for", "head")}, ensure_ascii=False))
    return 0 if body["status"] == "COMPLETE" else 4


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
