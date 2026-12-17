#!/usr/bin/env python3
"""Build the minimal recognition_input for score_recognition.py from a ta eval manifest.

Adaptations (from score_recognition.py's own code, read 2026-12-17):
- scorer reads run["references"]: each needs language, ipa, audio (floor loop, `real`);
  prepare_recognition_input.py emits exactly filename/language/speaker/ipa/audio.
- scorer reads run["records"]: each needs condition/filename/language/seed (item dict),
  ipa (reference phones) and file (audio path, `root / rec["file"]`; absolute wins).
  Raw ta manifest rows have filename/language/speaker/ipa/audio/duration/text only:
  glue adds condition="real_tamil_ta2", seed=0, file=audio (absolute), hit_max_frames=False.
  No ipa/audio/language/speaker/filename value is changed; text/duration are dropped
  (scorer never reads them). The same real audio is therefore transcribed twice by the
  scorer (once as reference/floor, once as a record) - its by_condition_language PER
  for real_tamil_ta2 must equal its real_speech_floor PER for ta (internal check).
"""
import hashlib, json, sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
rows = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
references = [{"filename": r["filename"], "language": r["language"], "speaker": r.get("speaker"),
               "ipa": r["ipa"], "audio": r["audio"]} for r in rows]
records = [{"condition": "real_tamil_ta2", "filename": r["filename"], "language": r["language"],
            "seed": 0, "ipa": r["ipa"], "file": r["audio"], "hit_max_frames": False, "frames": None}
           for r in rows]
out = {"schema": "upb-native-free-running-recognition-input/1",
       "source": str(src), "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
       "references": references, "records": records, "effective_config": None,
       "adaptation": "raw ta manifest rows -> references+records glue (see build_ta_recognition_input.py docstring); ipa/audio unchanged"}
dst.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps({"references": len(references), "records": len(records), "src_sha256": out["source_sha256"]}))
