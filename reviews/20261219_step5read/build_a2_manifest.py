import hashlib, json, sys
from pathlib import Path
panel = [json.loads(l) for l in open("/tmp/step4probe/ar500_eval_manifest.jsonl")]
man = [json.loads(l) for l in open("/tmp/step4probe/manifest_ar500.jsonl")]
pf = [r["filename"] for r in panel]
mf = [r["filename"] for r in man]
assert pf == mf, "panel/manifest filename order mismatch"
assert len(pf) == 60, len(pf)
wavdir = Path.home() / "upb-runtime/exp/nc1/SEQSTEP5A2AR-S23AR-R2-EMA/gen_ar500/wav"
rows = []
for r in man:
    wav = wavdir / ("upb_true_cfg2__" + r["filename"] + "__s11.wav")
    assert wav.exists(), wav
    r2 = dict(r); r2["audio"] = str(wav); rows.append(r2)
out = Path("/tmp/step5probe/manifest_a2ar500.jsonl")
out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
print(out, len(rows), hashlib.sha256(out.read_bytes()).hexdigest())
