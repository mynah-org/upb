#!/usr/bin/env python3
import json
from pathlib import Path
from allosaurus.app import read_recognizer
import soundfile as sf

root = Path('/root/upb-remote')
out = root / 'artifacts/phase5_quantity_eval'
records = json.loads((out/'results.json').read_text())
recognizer = read_recognizer()
for rec in records:
    path = out / f"{rec['pack']}_{rec['case']}_s{rec['seed']}.wav"
    pcm_path = out / f"{rec['pack']}_{rec['case']}_s{rec['seed']}_pcm16.wav"
    try:
        audio, sr = sf.read(path, dtype='float32')
        sf.write(pcm_path, audio, sr, subtype='PCM_16')
        rec['allosaurus_timestamp'] = recognizer.recognize(str(pcm_path), lang_id='eng', timestamp=True)
        rec['allosaurus_status'] = 'OK'
    except Exception as exc:
        rec['allosaurus_status'] = 'FAIL'
        rec['allosaurus_error'] = f'{type(exc).__name__}: {exc}'
(out/'results_allosaurus.json').write_text(json.dumps(records, ensure_ascii=False, indent=2)+'\n')
print(f'updated {len(records)} records')
