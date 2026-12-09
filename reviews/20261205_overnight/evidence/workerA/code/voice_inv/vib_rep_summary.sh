#!/bin/bash
# VI-B CC replication readouts (CPU only, worker A main lane). Pre-registered: regression/voice_inv/PREREG_VI_B_CC_REP_20261204.md.
# $1 run dir, $2 mode:
#   cc2  label root voice_inv/out_cc2 = links base K1 VD RS N15 -> out/<same>, CC -> out/CC2 (table path, REF CC = RS as in VI-B)
#        -> regression/night/VI_B_CC2.{txt,json}
#   enc  label root voice_inv/out_enc = links base -> out/base_enc, K1 -> out/K1_enc, CC -> out/CC_enc (realigned-encoder
#        path, VIB_REF=CC=K1) -> regression/night/VI_B_CC_enc.{txt,json}
# vib_summary.py reads the probe model name from each linked directory's source.json. Smoke hooks: VR_ROOT VR_OUTP VR_MAP.
set +e
S=/home/gabriele/fable-upb-staging; V=$S/regression/voice_inv; N=$S/regression/night; RUNDIR=$1; MODE=$2; mkdir -p $RUNDIR
res() { python3 -c "import json,sys;json.dump({'status':sys.argv[1],'note':sys.argv[2]},open(sys.argv[3],'w'),indent=1)" "$1" "$2" "$RUNDIR/results.json"; echo "$1: $2"; exit 0; }
case $MODE in
  cc2) ROOT=$V/out_cc2; OUTP=$N/VI_B_CC2; MAP="base:base K1:K1 VD:VD RS:RS CC:CC2 N15:N15"; export VIB_PATH="table path" VIB_EXTRA_REFS=K1,VD,RS,N15;;
  enc) ROOT=$V/out_enc; OUTP=$N/VI_B_CC_enc; MAP="base:base_enc K1:K1_enc CC:CC_enc"; export VIB_REF=CC=K1 VIB_PATH="realigned-encoder path" VIB_EXTRA_REFS=K1;;
  *) res PREFLIGHT_FAILED "unknown mode $MODE";;
esac
ROOT=${VR_ROOT:-$ROOT}; OUTP=${VR_OUTP:-$OUTP}; MAP=${VR_MAP:-$MAP}
for f in $OUTP.txt $OUTP.json $ROOT; do [ -e $f ] && res PREFLIGHT_FAILED "output exists $f"; done
missing=""; for m in $MAP; do [ -s $V/out/${m#*:}/source.json ] || missing="$missing ${m#*:}"; done
echo "missing evaluations:${missing:- none}"
mkdir -p $ROOT
for m in $MAP; do [ -s $V/out/${m#*:}/source.json ] && ln -s $V/out/${m#*:} $ROOT/${m%%:*}; done
timeout 1800 $S/cpu.sh $V/vib_summary.py $ROOT $S/regression/reuse_h1kv/items_x.json $S/regression/reuse_h1/realcal.json $OUTP > $RUNDIR/summary.log 2>&1
grep -q VIB_SUMMARY_DONE $RUNDIR/summary.log && ST=COMPLETE || ST=INCONCLUSIVE
python3 - $OUTP.json $RUNDIR/results.json $ST "$MODE" "$missing" <<'PY'
import json, os, sys
o_p, r_p, st, mode, miss = sys.argv[1:]
o = json.load(open(o_p)) if os.path.isfile(o_p) else {}
json.dump({"status": st, "mode": mode, "missing_labels": miss.split(), "readings": o.get("readings"), "arms": o.get("arms"),
           "outputs": [o_p.replace(".json", ".txt"), o_p]}, open(r_p, "w"), indent=1, ensure_ascii=False)
PY
cat $RUNDIR/results.json; echo JOB_DONE
