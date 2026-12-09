import json, sys, hashlib, collections
from pathlib import Path
import numpy as np, soundfile as sf
sys.path.insert(0, str(Path.home() / "stit-integration/examples/experimental")); import repetition_check as RC
rd, J, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
def active(x, sr):
    hop = int(.02 * sr)
    if len(x) < hop: return 0.0
    fr = x[: len(x) // hop * hop].reshape(-1, hop); db = 10 * np.log10((fr ** 2).mean(1) + 1e-10)
    return float((db > db.max() - 35).sum() * .02)
keep, drop, rows = {}, collections.Counter(), []
real = {it["filename"]: it["audio"] for L in ("ta", "kab") for it in json.load(open(rd / f"items_{L}.json"))["items"]}
for L in ("ta", "kab"):
    res = json.load(open(rd / f"teach_{L}/results.json")); per = json.load(open(rd / f"teach_{L}/per.json"))
    P = {(x["filename"], x["seed"]): x for x in per["items"]}
    for r in res["records"]:
        x, sr = sf.read(rd / f"teach_{L}" / r["file"], dtype="float64"); x = x.reshape(-1)
        y, sr2 = sf.read(real[r["filename"]], dtype="float64", always_2d=True); y = y.mean(1)
        h = P.get((r["filename"], r["seed"])) or {}; hyp, ref = h.get("hyp") or [], h.get("ref") or []
        per_ = h["edits"] / h["ref_len"] if h.get("ref_len") else None
        lo = RC.acoustic_loops(x, sr) if len(x) > .4 * sr else {}
        vrx = RC.phone_repeats(hyp, ref)["vowel_run_excess"] if hyp and ref else 0
        a_t, a_r = active(x, sr), active(y, sr2)
        why = []
        if r["frames"] <= 3 or not hyp: why.append("empty")
        if r["hit_max_frames"]: why.append("cap")
        if vrx >= 4 or ((lo.get("loop_score") or 0) >= .75 and (lo.get("stationary_share") or 0) >= .30): why.append("repetition")
        ratio = a_t / a_r if a_r else None
        if ratio is None or not (.70 <= ratio <= 1.30): why.append("duration_ratio")
        if per_ is not None and per_ >= .50: why.append("gross_per")
        rows.append({"filename": r["filename"], "language": L, "role": r["role"], "frames": r["frames"], "per": per_, "ratio": ratio,
                     "loop": lo.get("loop_score"), "stat": lo.get("stationary_share"), "vrx": vrx, "drop": why, "wav": str(rd / f"teach_{L}" / r["file"]), "dur": len(x) / sr})
        for w in why: drop[w] += 1
        if not why: keep[r["filename"]] = rows[-1]
n = len(rows); rate = len(keep) / n if n else 0
(rd / "gate.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
plan = json.load(open(J / "plan.json")); man = [json.loads(l) for l in open(J / "train.jsonl", encoding="utf-8")]
by = {r["filename"]: r for r in man}
own_prompt = {it["filename"]: it["voices"]["host"] for L in ("ta", "kab") for it in json.load(open(rd / f"items_{L}.json"))["items"]}
# pin every original row's prompt to the trainer's B30M assignment, so the added teacher rows never change the prompt pool
S_ = Path.home() / "fable-upb-staging"; E_ = Path.home() / "upb-remote-evacuation-20261129"
sys.path[:0] = [str(E_ / "upb-remote"), str(S_ / "fable-experiments")]
from upb_iface.data import assign_prompts
own0 = {r["filename"]: r["prompt_audio"] for r in man if r.get("prompt_audio")}
asg, _ = assign_prompts(man, man, 20261201)
p0 = {r["filename"]: own0.get(r["filename"], r.get("prompt_audio")) for r in asg}
new_man = [{**r, "prompt_audio": p0[r["filename"]]} if p0.get(r["filename"]) else r for r in man]; roles = dict(plan["roles"])
for role in ("train_target", "train_twin"):
    nr = []
    for r in roles[role]:
        k = keep.get(r["filename"])
        if k:
            fn = "dst__" + r["filename"]
            new_man.append({**by[r["filename"]], "filename": fn, "audio": k["wav"], "duration": round(k["dur"], 3), "sample_rate": 24000,
                            "prompt_audio": own_prompt[r["filename"]], "source": f"teacher {'B11' if r['language'] == 'ta' else 'KC'} seed 11 (weekend B30D)"})
            nr.append({**r, "filename": fn})
        else:
            nr.append(r)
    roles[role] = nr
out.mkdir(parents=True)
plan2 = {**plan, "roles": roles, "audit": {**plan["audit"], "arm": "b30d_distill", "construction_b30d": "B30M plan; kept target / twin rows -> teacher renderings (B11 for ta, KC for kab), dropped rows stay real; replay identical"}}
(out / "plan.json").write_text(json.dumps(plan2, ensure_ascii=False, indent=1) + "\n")
(out / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in new_man))
(out / "eval.jsonl").write_text("")
nm = {r["filename"]: r for r in new_man}
used = roles["train_target"] + roles["train_twin"] + roles["train_replay"]
(out / "used.jsonl").write_text("".join(json.dumps(nm[r["filename"]], ensure_ascii=False) + "\n" for r in used))
fr = lambda rs: round(sum(float(nm[r["filename"]].get("duration") or 0) for r in rs) * 12.5)
b_fr = round(sum(float(by[r["filename"]].get("duration") or 0) for role in ("train_target", "train_twin") for r in plan["roles"][role]) * 12.5)
ex = {"teacher_rows": len(keep), "rows": n, "keep_rate": round(rate, 4), "drop_reasons": dict(drop), "target_frames_b30m_real": b_fr,
      "target_frames_b30d": fr(roles["train_target"] + roles["train_twin"]), "replay_identical": roles["train_replay"] == plan["roles"]["train_replay"],
      "by_language_kept": dict(collections.Counter(r["language"] for r in keep.values())), "plan_sha256": hashlib.sha256((out / "plan.json").read_bytes()).hexdigest()}
ex["frames_rel_diff"] = round(abs(ex["target_frames_b30d"] - b_fr) / b_fr, 4)
ex["status"] = "PASS" if rate >= .90 and ex["replay_identical"] else "BLOCKED"
(out / "EXPOSURE.json").write_text(json.dumps(ex, ensure_ascii=False, indent=1) + "\n")
print(json.dumps(ex, ensure_ascii=False))
