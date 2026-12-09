#!/usr/bin/env python3
"""E2: contract-clean version of the UPB-23 training data (data/mls23 -> data/mls23clean). CPU only, new files only.

Defect fixed: every `self_prompt` row of data/mls23 (16 languages entirely, nl 175/400, pl 327/400 of train) has
prompt_audio == audio, so the trainer (train_cpe_distill.py: prompt = first 5 s of prompt_audio, target = whole file)
trained "prompt = head of the target". Here each such row is split at an inter-word pause (word times from the
corpus alignment, data_N/train_ipa.jsonl, copied for these paths to regression/enc_cond/words_mls23.jsonl):
prompt wav = start .. pause, target wav = pause .. end, transcript = the manifest's own IPA words after the pause
(the manifest IPA and the aligned words match word-for-word for all 7,596 self-prompt rows; verified, and re-checked
here: a mismatch drops the row). Split rule = regression/mk_replay_split.py (word end in [2.0, 5.0] s, gap >= 60 ms,
>= 2 prompt words, >= 3 target words, >= 1.5 s of target, widest gap wins; 0.1 s margin into the pause).
Rows with an independent same-speaker prompt (readers) are copied unchanged. Dropped rows are counted by reason.
Applied to train, dev and test (dev/test only feed the in-training dev loss and the E1/E4 evaluations).

usage: build_clean_mls23.py SRC_DIR(data/mls23) DST_DIR(data/mls23clean) WORDS_JSONL
"""
import collections
import json
import sys
from pathlib import Path

import soundfile as sf

SRC, DST, WORDS = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
if (DST / "train.jsonl").exists():
    sys.exit(f"{DST}/train.jsonl exists: refusing to overwrite")
W = DST / "wav"
(W / "prompt").mkdir(parents=True, exist_ok=True)
(W / "target").mkdir(parents=True, exist_ok=True)
words = {}
for line in open(WORDS, encoding="utf-8"):
    r = json.loads(line)
    words[r["path"]] = r["words"] or []

audit = {"rule": __doc__.split("usage:")[0].strip(), "splits": {}}
for split in ("train", "dev", "test"):
    rows = [json.loads(l) for l in open(SRC / f"{split}.jsonl", encoding="utf-8") if l.strip()]
    out, st = [], collections.defaultdict(collections.Counter)
    hours = collections.defaultdict(lambda: [0.0, 0.0])
    for r in rows:
        lg = r["language"]
        st[lg]["rows_orig"] += 1
        hours[lg][0] += float(r["duration"])
        if not (r.get("self_prompt") and r.get("prompt_audio") == r["audio"]):
            out.append(r); st[lg]["kept_independent"] += 1; hours[lg][1] += float(r["duration"]); continue
        ws = [w for w in words.get(r["audio"], []) if w.get("start") is not None and w.get("end") is not None]
        mw = r["ipa"].split()
        if len(ws) < 6:
            st[lg]["dropped_no_alignment"] += 1; continue
        if len(mw) != len(words.get(r["audio"], [])):
            st[lg]["dropped_ipa_word_mismatch"] += 1; continue
        best = None
        for k in range(2, len(ws) - 3):
            e, s = ws[k - 1]["end"], ws[k]["start"]; gap = s - e
            if 2.0 <= e <= 5.0 and gap >= 0.06 and ws[-1]["end"] - s >= 1.5 and (best is None or gap > best[1]):
                best = (k, gap)
        if best is None:
            st[lg]["dropped_no_pause"] += 1; continue
        k, gap = best
        m = min(gap / 2, 0.1)
        x, sr = sf.read(r["audio"], dtype="float32", always_2d=True); x = x.mean(1)
        a, b = int((ws[k - 1]["end"] + m) * sr), int(max(0.0, ws[k]["start"] - m) * sr)
        if a < sr or len(x) - b < 1.5 * sr or b < a:
            st[lg]["dropped_short"] += 1; continue
        pf, tf = W / "prompt" / (r["filename"] + ".wav"), W / "target" / (r["filename"] + ".wav")
        sf.write(pf, x[:a], sr); sf.write(tf, x[b:], sr)
        dur = round((len(x) - b) / sr, 3)
        out.append({**r, "audio": str(tf), "prompt_audio": str(pf), "ipa": " ".join(mw[k:]), "duration": dur,
                    "self_prompt": True,
                    "split": {"source_audio": r["audio"], "source_duration": r["duration"], "prompt_s": round(a / sr, 3),
                              "target_start_s": round(b / sr, 3), "pause_s": round(gap, 3), "words_prompt": k,
                              "words_target": len(ws) - k, "ipa_full": r["ipa"]}})
        st[lg]["split"] += 1; hours[lg][1] += dur
    (DST / f"{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    per_lang = {lg: {**dict(c), "rows_kept": c["kept_independent"] + c["split"],
                     "hours_orig": round(hours[lg][0] / 3600, 4), "hours_kept": round(hours[lg][1] / 3600, 4)}
                for lg, c in sorted(st.items())}
    tot = collections.Counter()
    for c in st.values():
        tot.update(c)
    audit["splits"][split] = {"rows_orig": len(rows), "rows_kept": len(out), "totals": dict(tot),
                              "hours_orig": round(sum(h[0] for h in hours.values()) / 3600, 3),
                              "hours_kept": round(sum(h[1] for h in hours.values()) / 3600, 3), "per_language": per_lang}
    print(split, json.dumps(audit["splits"][split]["totals"]), audit["splits"][split]["hours_orig"], "->",
          audit["splits"][split]["hours_kept"], "h", flush=True)
(DST / "clean_split_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
