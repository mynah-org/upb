#!/bin/bash
# STIT preflight (rc must be 0) + phonemes inventory on an arm's used rows, and coverage comparison vs a reference arm.
# usage: stit_arm_compare.sh ARM_DIR REF_PHONEMES_JSON   (ARM_DIR has used.jsonl; writes stit_* and STIT_COVERAGE_COMPARE.json)
A=$1; REF=$2; cd $A && mkdir -p stit_in && cp used.jsonl stit_in/train.jsonl
sha256sum plan.json train.jsonl used.jsonl EXPOSURE.json > SHA256SUMS 2>/dev/null
STIT_WORKERS=3 bash /home/gabriele/fable-upb-staging/jobs/stit_preflight.sh $A/stit_in $A/stit_preflight > $A/stit_preflight.log 2>&1
(cd /home/gabriele/stit-integration && /home/gabriele/fable-upb-staging/cpu.sh stit_cli.py phonemes $A/stit_in/train.jsonl --field-map path=audio,transcript=ipa --lang-field language \
   --tokenizer /home/gabriele/upb-remote-evacuation-20261129/upb-remote/hf_v3/tokenizer.json --out $A/stit_phonemes.json --quiet > $A/stit_phonemes.log 2>&1)
python3 - $A/stit_phonemes.json $REF <<'PY' > $A/STIT_COVERAGE_COMPARE.json
import json, sys
a, r = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
ph = lambda d, L: set(d["languages"][L]["phone_table"]) if L in d["languages"] else set()
loss = {L: sorted(ph(r, L) - ph(a, L)) for L in r["languages"] if ph(r, L) - ph(a, L)}
gain = {L: sorted(ph(a, L) - ph(r, L)) for L in a["languages"] if ph(a, L) - ph(r, L)}
print(json.dumps({"verdicts": {"arm": a["verdict"], "reference": r["verdict"]}, "hold_or_fail": [f["message"][:200] for f in a["findings"] if f.get("level") in ("FAIL", "HOLD")],
                  "coverage_loss_vs_reference": loss, "coverage_gain": gain, "status": "PASS" if not loss else "FAIL", "reference": sys.argv[2]}, ensure_ascii=False, indent=1))
PY
grep "rc=" $A/stit_preflight.log; python3 -c "import json;d=json.load(open('$A/STIT_COVERAGE_COMPARE.json'));print(d['status'],d['coverage_loss_vs_reference'],d['hold_or_fail'])"
echo STIT_ARM_DONE
