#!/usr/bin/env python3
"""Recompute hit / false-alarm per cell of the H1 tag x voice 2x2 (candidate kab+realign).
Standard library only. Input: evidence/workerA/regression/night/H1_scores.json.
Assumption (checked: reproduces the summary's host-cell d = .20): a probe score > 0 means 'judged marked'."""
import json, collections, sys, os
p = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
    '~/upb-codex-review/evidence/workerA/regression/night/H1_scores.json')
recs = json.load(open(p))['records']
ids = {r['text_id'] for r in recs if r['condition'] != 'host'}
res = collections.defaultdict(list)
for r in recs:
    if r['system'] != 'kab+realign' or r['text_id'] not in ids:
        continue
    kind = r['text_id'].split('__')[0]          # ed = edited (marked requested), ctl = control (plain)
    for t in r['targets'].values():
        if t.get('status') != 'ok':
            continue
        for c, s in t['scores'].items():
            if c in ('q|k', 'zˤ|z'):
                res[(r['condition'], c, kind)].append(s > 0)
for k in sorted(res):
    v = res[k]
    print('%-20s %-6s %-4s n=%3d judged_marked=%.3f' % (k[0], k[1], k[2], len(v), sum(v) / len(v)))
