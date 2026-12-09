#!/usr/bin/env python3
"""23-language manifests for a full-inventory encoder, sampled from the Mixed23 training manifest (IPA as trained).

Speaker identity exists only for MLS-style files (<reader>_<book>_<utt>): those rows get reader-disjoint splits and
another utterance of the same reader as prompt. Every other source has no speaker id: the row's own recording is
its prompt (``prompt_audio`` preset, flagged ``self_prompt``) and split disjointness is by utterance only.
"""
import collections, hashlib, json, os, re, sys
SRC = "/home/gabriele/frankenstein-lab/phon/pilot_xhsn/data_N/train_ipa.jsonl"
OUT = sys.argv[1]; N_TRAIN, N_DEV, N_TEST = int(sys.argv[2]), 24, 30
MLS = {"mls_itv": "it", "mls_dev": "de", "mls_esv": "es", "mls_frv": "fr"}
frac = lambda k: int(hashlib.sha256(k.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
by_lang = collections.defaultdict(list)
for line in open(SRC):
    r = json.loads(line); dur = float(r["duration"])
    if not 3.0 <= dur <= 12.0 or not r["transcript"].strip():
        continue
    p = r["path"].split("/phon/")[-1].split("/")
    lang = MLS.get(p[0]) or (p[2].split(".")[0] if p[1] == "data" else None)
    if lang is None:
        continue
    name = os.path.splitext(p[-1])[0]
    m = re.fullmatch(r"(\d+)_(\d+)_(\d+)", name)
    row = {"filename": f"{lang}__{name}", "audio": r["path"], "ipa": r["transcript"].strip(), "language": lang, "duration": dur,
           "speaker": f"{lang}-{m.group(1)}" if m else f"{lang}-utt-{name}"}
    if not m:
        row.update(prompt_audio=r["path"], self_prompt=True)
    by_lang[lang].append(row)
splits = {"train": [], "dev": [], "test": []}; audit = {}
for lang, rows in sorted(by_lang.items()):
    rows.sort(key=lambda r: frac(r["filename"]))
    seen, uniq = set(), []
    for r in rows:
        if r["filename"] not in seen and os.path.exists(r["audio"]):
            seen.add(r["filename"]); uniq.append(r)
        if len(uniq) >= 6 * (N_TRAIN + N_DEV + N_TEST):
            break
    known = [r for r in uniq if not r.get("self_prompt")]; anon = [r for r in uniq if r.get("self_prompt")]
    part = {"train": [], "dev": [], "test": []}
    for r in known:   # reader-disjoint by hash of the reader
        f = frac("split|" + r["speaker"]); part["test" if f < 0.15 else "dev" if f < 0.25 else "train"].append(r)
    cnt = collections.Counter(r["speaker"] for r in known)
    for k in part:    # a prompt needs a second utterance of the reader inside the same split
        c = collections.Counter(r["speaker"] for r in part[k]); part[k] = [r for r in part[k] if c[r["speaker"]] >= 2]
    need = {"train": N_TRAIN, "dev": N_DEV, "test": N_TEST}
    it = iter(anon)
    for k in ("test", "dev", "train"):
        part[k] = part[k][: need[k]]
        while len(part[k]) < need[k]:
            r = next(it, None)
            if r is None: break
            part[k].append(r)
        c = collections.Counter(r["speaker"] for r in part[k] if not r.get("self_prompt"))
        part[k] = [r for r in part[k] if r.get("self_prompt") or c[r["speaker"]] >= 2]
        splits[k] += part[k]
    audit[lang] = {k: len(v) for k, v in part.items()} | {"self_prompt_train": sum(bool(r.get("self_prompt")) for r in part["train"])}
os.makedirs(OUT, exist_ok=True)
for k, rows in splits.items():
    open(f"{OUT}/{k}.jsonl", "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
json.dump(audit, open(f"{OUT}/audit.json", "w"), indent=1)
print(len(audit), "languages", {k: len(v) for k, v in splits.items()}); print(audit)
