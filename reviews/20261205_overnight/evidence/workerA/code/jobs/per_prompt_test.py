"""PER of the prompt-intervention outputs, on the raw files and on the loudness-normalised copies (same recogniser)."""
import json, sys, collections, glob
sys.path.insert(0, "/home/gabriele/fable-upb-staging/fable-experiments"); sys.path.insert(0, "/home/gabriele/fable-upb-staging/fable-experiments/bin")
from pathlib import Path
from listening_pack import load_timed, read_mono
from upb_iface.ipa import phone_string
from upb_iface.metrics import align
T = "/home/gabriele/fable-upb-staging/run/prompt_test"
timed = load_timed(Path(sorted(glob.glob("/home/gabriele/upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*"))[0]))
def per(path, ipa):
    x, sr = read_mono(path); hyp = [p for p, _ in timed(x, sr)]; ref = phone_string(ipa)
    return sum(1 for r, h in align(ref, hyp) if r != h) / max(1, len(ref))
out = []
for g, a, name in (("gen23", "audit23", None), ("gen7", "audit7", "upb7")):
    for l in open(f"{T}/{g}/index.jsonl"):
        r = json.loads(l); item, tag = r["id"].rsplit("__", 1)
        model = name or ("upb23" if r["variant"] == "upb" else "mixed23")
        out.append({"item": item, "language": r["language"], "prompt": tag, "model": model, "file": f"{g}/{r['file']}",
                    "per_raw": per(f"{T}/{g}/{r['file']}", r["ipa"]), "per_normalised": per(f"{T}/{a}/normalized/{r['file']}", r["ipa"])})
json.dump(out, open(f"{T}/per_by_prompt.json", "w"), ensure_ascii=False, indent=1)
agg = collections.defaultdict(list)
for r in out: agg[(r["model"], r["prompt"])].append(r)
for k, v in sorted(agg.items()):
    print("%-8s %s n=%d PER raw %.3f normalised %.3f" % (k[0], k[1], len(v), sum(x["per_raw"] for x in v) / len(v), sum(x["per_normalised"] for x in v) / len(v)))
lang = collections.defaultdict(list)
for r in out: lang[(r["language"], r["prompt"])].append(r["per_raw"])
print({f"{k[0]}{k[1]}": round(sum(v) / len(v), 2) for k, v in sorted(lang.items())})
