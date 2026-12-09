#!/usr/bin/env bash
# CPU preflight of both arms (no GPU, outside the GPU lock, nice; mem_guard): mirrors pilot_xhsn e1_arms_prep.sh.
# Per arm: data_gate check on the exact arm config (first segment 14250 -> 15000, replay --seen-out) and verify;
# resume_check parent (the declared parent) ; e4_checks; then the OLD vs NEW replay identity (same rows, order and
# per-utterance counts = matched data order) and STIT preflight of both manifests.
# usage: prep_arms.sh ARMS_DIR [--copy-parent]   (--copy-parent: byte-identical parent copy into run/ + resume pre)
set -u
A=$(cd "$1" && pwd); COPY=${2:-}
source $HOME/mynah-s2s/repo/v2/scripts/env.sh || exit 1
MEM_GUARD_MIB=24000 mem_guard
L=$HOME/frankenstein-lab; C=$L/code-px-28a5f93; K=$C/labs/phoneme_tts; R=$L/africa_tts/repo; PY=$L/envs/f2/bin/python
N=$L/phon/pilot_xhsn/arms/N
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 HF_HOME=$L/phon/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PHONEMIZER_ESPEAK_LIBRARY=/usr/lib/aarch64-linux-gnu/libespeak-ng.so.1
(cd $N/milestones && sha256sum -c --quiet SHA256SUMS) || { echo "PARENT MILESTONES DIFFER"; exit 1; }
for a in OLD NEW; do
  D=$A/$a
  test ! -e $D/data_gate.json || { echo "$D/data_gate.json exists"; exit 1; }
  if [ "$COPY" = --copy-parent ]; then
    mkdir -p $D/run && nice -n 19 ionice -c3 cp $N/milestones/checkpoint_00014250.pt $N/milestones/optim_00014250.pt $D/run/ \
      && chmod a-w $D/run/*_00014250.pt
    (cd $D/run && grep "_00014250.pt" $N/milestones/SHA256SUMS | sha256sum -c --quiet) || { echo "PARENT COPY DIFFERS $a"; exit 1; }
  fi
  t0=$(date +%s)
  (cd $R && PYTHONPATH=$R:$K:$C nice -19 timeout 5400 $PY $K/data_gate.py check $D/smoke.yaml --start-step 14250 --steps 750 \
    --workers 8 --out $D/data_gate.json --seen-out $D/seen_replay_14250_15000.json > $D/data_gate.log 2>&1)
  echo "GATE $a rc=$? sec=$(( $(date +%s) - t0 ))"; grep -aE "^DATA_GATE (rows|exposure|PASS|FAIL)" $D/data_gate.log | cut -c1-400
  PYTHONPATH=$K $PY $K/data_gate.py verify $D/smoke.yaml $D/data_gate.json > $D/data_gate_verify.log 2>&1; echo "VERIFY $a rc=$?"
  PYTHONPATH=$K $PY $K/resume_check.py parent $N/milestones/checkpoint_00014250.pt > $D/resume_parent.log 2>&1; echo "PARENT $a rc=$?"; tail -1 $D/resume_parent.log | cut -c1-200
  if [ "$COPY" = --copy-parent ]; then
    PYTHONPATH=$K $PY $K/resume_check.py pre $D 15000 > $D/resume_pre_15000.log 2>&1; echo "PRE $a rc=$?"; tail -2 $D/resume_pre_15000.log | cut -c1-300
  fi
  (cd $R && PYTHONPATH=$R:$K:$C nice -19 timeout 2400 $PY $K/e4_checks.py $D/smoke.yaml --start-step 14250 --out $D/e4_checks.json > $D/e4_checks.log 2>&1); echo "E4CHK $a rc=$?"; tail -1 $D/e4_checks.log | cut -c1-120
done
python3 - $A <<'PY'
import json, sys
A = sys.argv[1]
a = json.load(open(f"{A}/OLD/seen_replay_14250_15000.json")); b = json.load(open(f"{A}/NEW/seen_replay_14250_15000.json"))
ka, kb = a.get("by_path", a), b.get("by_path", b)
same = sum(1 for k in set(ka) | set(kb) if ka.get(k) == kb.get(k))
print("REPLAY OLD_vs_NEW: paths", len(set(ka) | set(kb)), "same count", same, "identical", a == b)
# Exact identity is not reachable: the trainer buckets batches by audio frames + TEXT TOKENS (loader.py:397), so a
# relabel that changes token counts reorders a few batches. Matched-order criterion (PREREG amendment 1): >= 99 % of
# replayed paths with the same count and every language's replayed samples within 2 % (relative) of the twin's.
import collections
def lang(k):
    return k.split("/data/")[1].split("/")[0].split(".")[0] if "/data/" in k else "?"
ea, eb = collections.Counter(), collections.Counter()
for k, v in ka.items(): ea[lang(k)] += v
for k, v in kb.items(): eb[lang(k)] += v
dev = {L: round(eb[L] / ea[L] - 1, 4) for L in ea if ea[L] >= 100}
share = same / max(1, len(set(ka) | set(kb)))
ok = share >= 0.99 and all(abs(x) <= 0.02 for x in dev.values())
print("REPLAY_MATCHED", "PASS" if ok else "FAIL", "same-count share", round(share, 4), "exposure NEW/OLD-1", dev)
PY
for a in OLD NEW; do
  M=$(python3 -c "import json;print(json.load(open('$A/$a/PLAN.json'))['manifest_dir'])")
  $HOME/fable-upb-staging/cpu.sh $HOME/stit-integration/stit_cli.py preflight $M/train_ipa.jsonl --valid $A/$a/valid_ipa.jsonl \
    --lang-regex '/data/([a-z]{2,3})[./]' --speaker-disjoint none --workers 6 --out $A/$a/stit_preflight.json > $A/$a/stit_preflight.txt 2>&1
  echo "STIT_PREFLIGHT $a rc=$?"; grep -aE "VERDICT|FAIL|HOLD" $A/$a/stit_preflight.txt | head -5 | cut -c1-200
done
echo PREP_ARMS_DONE
