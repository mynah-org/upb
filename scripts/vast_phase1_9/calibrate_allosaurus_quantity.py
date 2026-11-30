#!/usr/bin/env python3
"""Small Allosaurus timestamp calibration against DoReCo phone spans."""
import json
from pathlib import Path
from allosaurus.app import read_recognizer

ROOT = Path('/root/upb-remote')
rows = [json.loads(x) for x in (ROOT/'datasets/doreco_quantity/metadata.jsonl').read_text().splitlines()]
chosen = []
for split, speaker in [('train','kent02'), ('test','kent03')]:
    pool = [r for r in rows if r['split'] == split and r['speaker'] == speaker]
    chosen.extend(pool[:2] + pool[-2:])
rec = read_recognizer()
out = []
for row in chosen:
    item = {'id': row['id'], 'split': row['split'], 'speaker': row['speaker'], 'targets': row['targets'], 'audio': row['audio']}
    try:
        item['prediction'] = rec.recognize(row['audio'], lang_id='eng', timestamp=True)
        item['status'] = 'OK'
    except Exception as e:
        item['status'] = 'FAIL'
        item['error'] = f'{type(e).__name__}: {e}'
    out.append(item)
(ROOT/'artifacts/phase5_allosaurus_calibration.json').write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n')
print(json.dumps(out, ensure_ascii=False, indent=2))
