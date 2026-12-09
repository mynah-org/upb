#!/bin/bash
# G2PMT-READOUT (CPU; DGX2_QUEUE.tsv order 10; PREREG_MICROTRAIN.md authority; scoring per g2p_microtrain/README.md step 3).
# Waits (5-min checks, max 6 h) until the main-lane G2PMT evaluation entries are terminal, then: BASE = archived E/N seed-5
# cells (af_s5, xhsn_s5, eu_s5) + eval/BASE6 seed-6 cells (af_s6, xhsn_s6) linked into one directory; score_microtrain.py
# (delta CER margin .02, 10,000 sentence-cluster bootstrap seed 20261204, empty/gross allowance max(1, 5 %), duration ratio
# [.90, 1.10]); unequal or missing endpoints are reported, never scored as a match. usage: g2pmt_readout.sh RUN_DIR
RD=$1; G=/home/gabriele/fable-upb-staging/regression/g2p_microtrain; Q=/home/gabriele/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues/persistent_dgx2.json
mkdir -p $RD
res() { python3 -c "import json,sys;json.dump({'status':sys.argv[1],'taxonomy':{'PREFLIGHT_FAILED':'BLOCKED','SKIPPED':'BLOCKED','INCONCLUSIVE':'INCONCLUSIVE'}.get(sys.argv[1],sys.argv[1]),'note':sys.argv[2]},open(sys.argv[3],'w'),indent=1)" "$1" "$2" "$RD/results.json"; echo "$1: $2"; exit 0; }
for i in $(seq 1 72); do
  st=$(python3 -c "
import json;q={e['id']:e.get('status') for e in json.load(open('$Q'))}
ids=['G2PMT-T-OLD','G2PMT-T-NEW','G2PMT-E-OLD','G2PMT-E-NEW','G2PMT-E-BASE6-R']
print('DONE' if all(q.get(i) not in ('PENDING','RUNNING') for i in ids) else 'WAIT', *[q.get(i) for i in ids])")
  echo "$(date -u +%FT%TZ) $st"; case "$st" in DONE*) break;; esac; sleep 300
done
case "$st" in DONE*) ;; *) res INCONCLUSIVE "G2PMT jobs not terminal after 6 h: $st";; esac
echo "$st" > $RD/g2pmt_status.txt
[ -e $G/eval/READOUT.json ] && res PREFLIGHT_FAILED "output exists $G/eval/READOUT.json"
B=$G/eval/BASE; [ -e $B ] && res PREFLIGHT_FAILED "output exists $B"
mkdir -p $B; for c in af_s5 xhsn_s5 eu_s5; do ln -s /home/gabriele/frankenstein-lab/phon/pilot_xhsn/E/N/$c $B/$c; done
for c in af_s6 xhsn_s6; do [ -d $G/eval/BASE6/$c ] && ln -s $G/eval/BASE6/$c $B/$c; done
ARGS=(--arm BASE=$B); for a in OLD NEW; do [ -d $G/eval/$a ] && ARGS+=(--arm $a=$G/eval/$a); done
for a in OLD NEW BASE6; do echo "$a wavs $(find $G/eval/$a -name "*.wav" | wc -l) GEN_DONE $(ls $G/eval/$a/GEN_DONE 2>/dev/null | wc -l)"; done > $RD/gen_outputs.txt  # judged from the outputs, not the wrapper status
[ -e $G/eval/OLD/GEN_DONE ] && [ -e $G/eval/NEW/GEN_DONE ] || res INCONCLUSIVE "OLD or NEW generation outputs incomplete (no GEN_DONE): $st"
for a in OLD NEW; do grep -h "MILESTONE 16250\|BUDGET_STOP" $G/arms/$a/segments_16250.log 2>/dev/null | head -2 | sed "s/^/$a /"; ls $G/arms/$a/milestones/ 2>/dev/null | tr '\n' ' '; echo; done > $RD/endpoints.txt
timeout 3600 /home/gabriele/fable-upb-staging/cpu.sh $G/scripts/score_microtrain.py "${ARGS[@]}" --excluded $G/eval_inputs/ipa_map_NEW_EXCLUDED.json \
  --out $G/eval/READOUT.json > $RD/score.log 2>&1
[ -s $G/eval/READOUT.json ] || res INCONCLUSIVE "score_microtrain failed (score.log)"
python3 -c "
import json;r=json.load(open('$G/eval/READOUT.json'))
json.dump({'status':'COMPLETE','readout':'$G/eval/READOUT.json','verdict':r.get('verdict') or r.get('status'),'g2pmt':open('$RD/g2pmt_status.txt').read().strip()},open('$RD/results.json','w'),indent=1)"
tail -40 $RD/score.log; cat $RD/results.json; echo JOB_DONE
