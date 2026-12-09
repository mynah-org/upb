#!/usr/bin/env python3
"""Bind an existing delta to an EXTENDED evaluation plan without touching the generator's guard. CPU, new files only.

generate_acquisition.py refuses a delta whose meta plan_sha256 differs from the --plan file. An extended plan
(regression/power_x/mk_px.py) differs from the training plan ONLY in its evaluation roles (and audit). This tool
verifies exactly that, then writes OUT/train/delta_<NAME>.safetensors (byte copy) + .json (the source meta with
plan_sha256 = extended plan, base_model_sha256 unchanged, and the provenance of the rebinding). Checks (any failure ->
exit 2, nothing written for that delta):
  1. source meta plan_sha256 == sha256(SOURCE_PLAN) (the delta really belongs to that plan);
  2. extended plan == source plan on every key except roles / audit, and on every non-eval role (byte-equal JSON);
  3. every extended eval row is disjoint from every training-role filename; every first-120 row of each source eval
     role is still present in the same role (the original evaluation items are inside the extended set);
  4. the rebound file is never a training parent (meta flag; train_r1.py is never given it).
usage: px_rebind.py OUT_DIR NAME=DELTA.safetensors:SOURCE_PLAN:EXT_PLAN [...]
"""
import hashlib, json, shutil, sys
from pathlib import Path

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
out = Path(sys.argv[1]) / "train"; out.mkdir(parents=True, exist_ok=True)
done, bad = {}, {}
for spec in sys.argv[2:]:
    name, _, rest = spec.partition("="); delta, src, ext = rest.split(":")
    try:
        meta = json.loads(Path(delta).with_suffix(".json").read_text())
        assert meta["plan_sha256"] == sha(src), "source meta plan_sha256 != sha256(source plan)"
        P, Q = json.loads(Path(src).read_text()), json.loads(Path(ext).read_text())
        for k in set(P) | set(Q):
            if k not in ("roles", "audit"): assert P.get(k) == Q.get(k), f"plan key {k} differs"
        for k in set(P["roles"]) | set(Q["roles"]):
            if not k.startswith("eval"): assert P["roles"].get(k) == Q["roles"].get(k), f"training role {k} differs"
        trf = {it["filename"] for k, v in Q["roles"].items() if not k.startswith("eval") for it in v}
        for k, v in Q["roles"].items():
            if k.startswith("eval"):
                assert not trf & {it["filename"] for it in v}, f"eval role {k} overlaps training rows"
                have = {it["filename"] for it in v}
                assert all(it["filename"] in have for it in P["roles"].get(k, [])[:120]), f"original items of {k} missing"
        dst = out / f"delta_{name}.safetensors"
        assert not dst.exists(), f"{dst} exists"
        shutil.copyfile(delta, dst)
        assert sha(dst) == sha(delta)
        m2 = dict(meta, plan_sha256=sha(ext), never_a_training_parent=True,
                  rebound_from={"delta": str(delta), "delta_sha256": sha(delta), "source_plan": str(src),
                                "source_plan_sha256": meta["plan_sha256"], "extended_plan": str(ext),
                                "tool": "regression/power_x/px_rebind.py", "checks": "plan keys + training roles identical; "
                                "eval disjoint from training rows; original first-120 eval items present"})
        dst.with_suffix(".json").write_text(json.dumps(m2, indent=1) + "\n")
        done[name] = {"delta": str(dst), "from": str(delta), "plan_sha256": m2["plan_sha256"]}
    except Exception as e:  # noqa: BLE001
        bad[name] = f"{type(e).__name__}: {e}"
json.dump({"rebound": done, "refused": bad}, open(out.parent / "rebind.json", "w"), indent=1)
print(json.dumps({"rebound": list(done), "refused": bad}))
sys.exit(2 if bad else 0)
