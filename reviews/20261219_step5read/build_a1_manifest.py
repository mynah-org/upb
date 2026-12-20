import hashlib, json
from pathlib import Path
panel = [json.loads(l) for l in open("/tmp/step4probe/ar500_eval_manifest.jsonl")]
man = [json.loads(l) for l in open("/tmp/step4probe/manifest_ar500.jsonl")]
assert [r["filename"] for r in panel] == [r["filename"] for r in man]
assert len(man) == 60
wavdir = Path("/tmp/step5probe/a1ar500_wav")
rows = []
for r in man:
    wav = wavdir / ("upb_true_cfg2__" + r["filename"] + "__s11.wav")
    assert wav.exists(), wav
    r2 = dict(r); r2["audio"] = str(wav); rows.append(r2)
out = Path("/tmp/step5probe/manifest_a1ar500.jsonl")
out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
print(out, len(rows), hashlib.sha256(out.read_bytes()).hexdigest())
