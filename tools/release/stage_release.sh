#!/usr/bin/env bash
# Assemble the files of a UPB-native release into ONE staging directory on a worker, exactly as they would be
# uploaded, and test them from there: hashes of every file, then a load and one generation in a fresh process that
# sees ONLY the staging directory and the upstream package (no research tree on its path). Nothing is uploaded.
# usage: stage_release.sh TAG          (reads releases/TAG in this checkout and $UPB_RUNTIME/releases/TAG[-samples])
set -euo pipefail
TAG=${1:?tag}; HERE=$(cd "$(dirname "$0")/../.." && pwd); . "$HERE/standalone/env.sh"
SRC="$UPB_RUNTIME/releases/$TAG"; SAMPLES="$UPB_RUNTIME/releases/$TAG-samples"; OUT="$UPB_RUNTIME/releases/$TAG-staging.$(date -u +%Y%m%dT%H%M%SZ)"
test -s "$SRC/model.safetensors"; test -s "$HERE/releases/$TAG/RELEASE.json"; test ! -e "$OUT"
mkdir -p "$OUT/$TAG/inference" "$OUT/$TAG/upbn" "$OUT/$TAG/samples"
D="$OUT/$TAG"
cp "$SRC/model.safetensors" "$SRC/cpe_config.json" "$SRC/model.yaml" "$D/"
cp "$HERE/inference/upb_tts.py" "$D/inference/"
for f in __init__.py encoder.py schema_v3.py phonetics_v2.py; do cp "$HERE/upbn/$f" "$D/upbn/"; done
cp "$HERE/releases/$TAG/MODEL_CARD.md" "$D/README.md"
cp "$HERE/releases/$TAG/RELEASE.json" "$HERE/releases/$TAG/DATA_LICENCES.md" "$D/"
[[ -f "$HERE/releases/$TAG/requirements.txt" ]] && cp "$HERE/releases/$TAG/requirements.txt" "$D/"
if [[ -s "$SAMPLES/SAMPLES.json" ]]; then       # audio, its record and the (consented) voice prompts it was made with
  mkdir -p "$D/samples/audio" "$D/samples/voices"; cp "$SAMPLES/SAMPLES.json" "$D/samples/"; cp "$SAMPLES"/audio/*.wav "$D/samples/audio/"; cp "$SAMPLES"/voices/*.wav "$D/samples/voices/"
fi
( cd "$D" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS )
# the manifest's hashes must be the staged files'
python3 - "$D" <<'PY'
import hashlib, json, sys
d = sys.argv[1]; r = json.load(open(d + "/RELEASE.json"))
for name, meta in r["inference_export"]["files"].items():
    h = hashlib.sha256(open(f"{d}/{name}", "rb").read()).hexdigest()
    assert h == meta["sha256"], f"{name}: staged {h[:12]} is not the manifest's {meta['sha256'][:12]}"
print("manifest hashes equal the staged files'")
PY
# load and generate from the staging directory alone (CPU; the path holds the staged files and the upstream package only)
if [[ -s "$D/samples/SAMPLES.json" ]]; then
  env -i HOME="$HOME" PATH="$PATH" CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 PYTHONPATH="$UPB_RUNTIME/infer-deps" "$UPB_PY" - "$D" "$UPB_FOUNDATION" <<'PY'
import hashlib, json, sys, tempfile, os
d, foundation = sys.argv[1:3]
sys.path.insert(0, d + "/inference")
import soundfile as sf, torch
from upb_tts import UPBTTS
torch.set_num_threads(8)
man = json.load(open(d + "/samples/SAMPLES.json")); item = man["items"][0]
tts = UPBTTS.load(d, foundation, device="cpu")
import upbn.encoder as E
assert os.path.realpath(E.__file__).startswith(os.path.realpath(d)), f"the encoder package was not loaded from the staging directory: {E.__file__}"
wav, info = tts.synthesize(item["ipa"], language=item["language"], voice=tts.voice(f"{d}/samples/voices/{item['voice']}"), seed=11)
t = tempfile.mktemp(suffix=".wav"); sf.write(t, wav, tts.sr, subtype="PCM_16")
h = hashlib.sha256(open(t, "rb").read()).hexdigest(); os.remove(t)
for it in man["items"]:                                          # every staged sample is the file its record names
    assert hashlib.sha256(open(f"{d}/samples/{it['file']}", "rb").read()).hexdigest() == it["sha256"], it["file"]
print(json.dumps({"staging_load": "PASS", "encoder_from": "staging", "regenerated": item["file"], "identical_to_the_published_sample": h == item["sha256"], "frames": info.get("frames")}))
assert h == item["sha256"], "the sample regenerated from the staging directory differs from the staged sample"
PY
fi
( cd "$D" && sha256sum -c --quiet SHA256SUMS ) && echo "staged: $D ($(find "$D" -type f | wc -l) files, $(du -sh "$D" | cut -f1))"
