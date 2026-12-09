"""Replay rows that respect the backbone's own training contract. Defect being fixed: for the 16 languages without speaker
ids my adapter recipe used the row's own recording both as voice prompt and as target, so the target started with the
prompt audio. The backbone was trained with prompt = START of the recording and target = the REST. Here each such row is
split at an inter-word pause (word times from the original training manifest): prompt wav = start .. pause, target wav =
pause .. end, target text = the words after the pause. Rows that cannot be split are dropped and counted. Rows of
languages with speaker ids keep their other-utterance prompt. New files only; originals untouched. CPU.
usage: mk_replay_split.py SRC_DIR(run/ta2) DST_DIR(run/ta3)"""
import json, sys, collections
from pathlib import Path
import soundfile as sf
S = Path.home() / "fable-upb-staging"; SRC, DST = Path(sys.argv[1]), Path(sys.argv[2]); DST.mkdir(parents=True, exist_ok=True)
W = S / "data/mls23split/wav"; (W / "prompt").mkdir(parents=True, exist_ok=True); (W / "target").mkdir(parents=True, exist_ok=True)
rows = {n: [json.loads(l) for l in open(SRC / f"{n}.jsonl")] for n in ("train", "eval")}
need = {r["audio"] for v in rows.values() for r in v if r.get("self_prompt")}
words = {}
for line in open(Path.home() / "frankenstein-lab/phon/pilot_xhsn/data_N/train_ipa.jsonl"):
    i = line.find('"path": "'); p = line[i + 9: line.find('"', i + 9)]
    if p in need and p not in words: words[p] = json.loads(line)["words"]
stats = collections.Counter(); out = {}
for n, v in rows.items():
    o = []
    for r in v:
        if not r.get("self_prompt"): o.append(r); stats[n + "_kept_other_utterance_prompt" if r["language"] != "ta" else n + "_tamil"] += 1; continue
        ws = [w for w in (words.get(r["audio"]) or []) if w.get("start") is not None and w.get("end") is not None]
        if len(ws) < 6: stats[n + "_dropped_no_alignment"] += 1; continue
        best = None
        for k in range(2, len(ws) - 3):
            e, s = ws[k - 1]["end"], ws[k]["start"]; gap = s - e
            if 2.0 <= e <= 5.0 and gap >= 0.06 and ws[-1]["end"] - s >= 1.5 and (best is None or gap > best[1]): best = (k, gap)
        if best is None: stats[n + "_dropped_no_pause"] += 1; continue
        k, gap = best; m = min(gap / 2, 0.1); x, sr = sf.read(r["audio"], dtype="float32", always_2d=True); x = x.mean(1)
        a, b = int((ws[k - 1]["end"] + m) * sr), int(max(0.0, ws[k]["start"] - m) * sr)
        if a < sr or len(x) - b < 1.5 * sr: stats[n + "_dropped_short"] += 1; continue
        pf, tf = W / "prompt" / (r["filename"] + ".wav"), W / "target" / (r["filename"] + ".wav"); sf.write(pf, x[:a], sr); sf.write(tf, x[b:], sr)
        o.append({**r, "audio": str(tf), "prompt_audio": str(pf), "ipa": " ".join(w["word"] for w in ws[k:]), "duration": round((len(x) - b) / sr, 3), "self_prompt": True, "split": {"source_audio": r["audio"], "prompt_s": round(a / sr, 3), "pause_s": round(gap, 3), "words_prompt": k, "words_target": len(ws) - k, "ipa_full": r["ipa"]}})
        stats[n + "_split"] += 1; stats["prompt_s_sum"] += a / sr; stats["pause_s_sum"] += gap
    out[n] = o; open(DST / f"{n}.jsonl", "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in o))
ns = stats["train_split"] + stats["eval_split"]; stats["mean_prompt_s"] = round(stats.pop("prompt_s_sum") / max(1, ns), 2); stats["mean_pause_s"] = round(stats.pop("pause_s_sum") / max(1, ns), 3)
stats["languages_train_replay"] = dict(collections.Counter(r["language"] for r in out["train"] if r["language"] != "ta"))
json.dump(stats, open(DST / "replay_split_audit.json", "w"), ensure_ascii=False, indent=1); print(json.dumps(stats, ensure_ascii=False))
