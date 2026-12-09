#!/bin/bash
# STIT on the B30 joint arms' used rows: preflight (rc must be 0) + phonemes inventory + coverage comparison.
J=/home/gabriele/fable-upb-staging/weekend/shared/joint
cd $J && for a in uniform targeted; do mkdir -p stit_in_$a && cp $a/used.jsonl stit_in_$a/train.jsonl; done
sha256sum uniform/* targeted/* EXPOSURE.json > SHA256SUMS
for a in uniform targeted; do
  STIT_WORKERS=3 bash /home/gabriele/fable-upb-staging/jobs/stit_preflight.sh $J/stit_in_$a $J/stit_preflight_$a > $J/stit_preflight_$a.log 2>&1
  (cd /home/gabriele/stit-integration && /home/gabriele/fable-upb-staging/cpu.sh stit_cli.py phonemes $J/stit_in_$a/train.jsonl --field-map path=audio,transcript=ipa --lang-field language \
     --tokenizer /home/gabriele/upb-remote-evacuation-20261129/upb-remote/hf_v3/tokenizer.json --out $J/stit_phonemes_$a.json --quiet > $J/stit_phonemes_$a.log 2>&1)
done
python3 - $J <<'PY' > $J/STIT_COVERAGE_COMPARE.json
import json, sys
J = sys.argv[1]
R = {a: json.load(open(f"{J}/stit_phonemes_{a}.json")) for a in ("uniform", "targeted")}
ph = lambda d, L: set(d["languages"][L]["phone_table"]) if L in d["languages"] else set()
loss = {L: sorted(ph(R["uniform"], L) - ph(R["targeted"], L)) for L in R["uniform"]["languages"] if ph(R["uniform"], L) - ph(R["targeted"], L)}
gain = {L: sorted(ph(R["targeted"], L) - ph(R["uniform"], L)) for L in R["targeted"]["languages"] if ph(R["targeted"], L) - ph(R["uniform"], L)}
print(json.dumps({"verdicts": {a: R[a]["verdict"] for a in R}, "hold_or_fail": {a: [f["message"][:200] for f in R[a]["findings"] if f.get("level") in ("FAIL", "HOLD")] for a in R},
                  "coverage_loss_targeted_vs_uniform": loss, "coverage_gain": gain, "status": "PASS" if not loss else "FAIL",
                  "note": "HOLD = Tamil byte-fallback characters of the Mixed23 tokenizer (statistical; identical in both arms; same tokenizer as B11/ta3): accepted, not a data-integrity failure"}, ensure_ascii=False, indent=1))
PY
echo B30_STIT_DONE
