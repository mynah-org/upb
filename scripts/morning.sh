#!/bin/bash
# Morning collector for the night of 2026-12-03: prints queue states and every automatic gate / score file. Read-only.
for n in 1 2; do h=dgx; [ $n = 2 ] && h=dgx2; echo "=========== worker $n"; ssh $h "python3 /tmp/st.py $n | tail -28 | cut -c1-90; echo; cd ~/fable-upb-staging/regression/night 2>/dev/null && { ls -la; for f in gate_*.json; do [ -f \$f ] && python3 -c \"
import json,sys; d=json.load(open('\$f')); print('\n##', '\$f', d['status'])
for m,r in d['models'].items(): print('  ',m, r.get('status'), r.get('pooled_paired_delta'), r.get('ci95'), 'voice', r.get('voice_cos_delta'), 'over.10', list(r.get('valid_languages_over_0.10',{})), 'target', r.get('target_deltas'))
\"; done; tail -n 40 *.txt 2>/dev/null | cut -c1-220; tail -n 3 *.log | cut -c1-200; }; tail -3 /tmp/keep_dgx$n.log | cut -c1-80"; done
ssh dgx "python3 -c \"import json;[print(j.get('status'),j['id']) for j in json.load(open('/home/gabriele/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues/persistent_dgx1b.json'))]\""
ls -la ~/source/personal/mynah-s2s/research/upb/overnight/
