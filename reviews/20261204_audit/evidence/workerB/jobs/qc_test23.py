"""Quality-controlled evaluation prompts: keep test rows whose EFFECTIVE prompt (first 5 s as served) passes the audit."""
import json, os, sys, collections
sys.path.insert(0, "/home/gabriele/fable-upb-staging/fable-experiments/bin")
from audio_audit import read_mono, measure, effective_prompt
D = "/home/gabriele/fable-upb-staging/data"; os.makedirs(D + "/mls23qc", exist_ok=True)
rows = [json.loads(l) for l in open(D + "/mls23/test.jsonl")]
kept, stat, audit = [], collections.defaultdict(lambda: [0, 0]), []
for r in rows:
    p = r.get("prompt_audio") or r["audio"]          # self-prompt rows; reader-id rows get another utterance at run time
    x, sr, _ = read_mono(p); m = measure(effective_prompt(x, sr, 24000, 5.0), 24000)
    ok = (m.get("active_rms_dbfs") is not None and m["active_rms_dbfs"] >= -30 and m.get("snr_db", 0) >= 25 and m["speech_occupancy"] >= 0.6 and not m["clipped_fraction"] > 0.001)
    stat[r["language"]][0] += 1; stat[r["language"]][1] += ok
    audit.append({"filename": r["filename"], "language": r["language"], "self_prompt": bool(r.get("self_prompt")), "pass": bool(ok), **m})
    if ok: kept.append(r)
open(D + "/mls23qc/test.jsonl", "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept))
os.system(f"cp {D}/mls23/train.jsonl {D}/mls23qc/train.jsonl")
json.dump(audit, open(D + "/mls23qc/prompt_audit.json", "w"), ensure_ascii=False)
print(len(rows), "->", len(kept), {k: f"{v[1]}/{v[0]}" for k, v in sorted(stat.items())})
