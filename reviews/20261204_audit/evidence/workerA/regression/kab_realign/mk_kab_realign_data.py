"""Kabyle realignment data (CPU, seconds): data/kab_realign/{train,dev,train_replay_only}.jsonl, mirroring the Tamil
B5b recipe (data/ta2_realign: ~2.2 k new-language rows + 2,300 replay rows; dev = 60 new-language eval rows + 23-language
dev rows). Differences, both on purpose: (1) replay rows follow the corrected prompt contract (prompt = start of the
recording with target = rest, or an independent recording of the same speaker): the 1,407 corrected kab1b replay rows
plus clean continuation rows from data/mls23clean/train to reach 2,300; (2) the 23-language dev rows come from
data/mls23clean/dev (clean). Kabyle rows: a deterministic hash sample of 2,300 of the 6,194 Kabyle rows fed to the
adapter (plan roles train_target + train_twin), to keep the Tamil new-language / replay balance (~50 / 50).
Kabyle dev: ~60 Kabyle evaluation rows (held-out speakers, 2 per speaker so each has an independent prompt)."""
import json, hashlib, os, collections
from pathlib import Path
S = Path.home() / "fable-upb-staging"; O = S / "data/kab_realign"
if O.exists(): raise SystemExit(f"{O} exists: refusing to overwrite")
h = lambda s: int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)
rd = lambda p: [json.loads(l) for l in open(p) if l.strip()]
plan = json.load(open(S / "run/kab1b/plan.json"))
fed = {it["filename"] for k in ("train_target", "train_twin") for it in plan["roles"][k]}
kt = {r["filename"]: r for r in rd(S / "run/kab1b/kab_train.jsonl")}
kab = sorted((kt[f] for f in fed if f in kt), key=lambda r: h(r["filename"]))
assert len(kab) == len(fed), (len(kab), len(fed))
kab_tr = kab[:2300]
spk_kab = collections.Counter(r["speaker"] for r in kab_tr)
kab_tr = [r for r in kab_tr if spk_kab[r["speaker"]] >= 2 or r.get("prompt_audio")]  # independent prompt needs a mate
rep1 = [r for r in rd(S / "run/kab1b/train.jsonl") if r["language"] != "kab"]
dev23 = rd(S / "data/mls23clean/dev.jsonl")
ke = [r for r in rd(S / "run/kab1b/kab_eval.jsonl")]
ev_files = {it["filename"] for k in ("eval_seen_word", "eval_novel_word", "eval_twin") for it in plan["roles"][k]}
cnt = collections.Counter(r["speaker"] for r in ke)
kdev = sorted((r for r in ke if cnt[r["speaker"]] >= 2), key=lambda r: h(r["speaker"] + r["filename"]))
# dev Kabyle rows: held-out speakers with >= 2 rows (independent prompt within dev). The trainer only REPORTS dev loss and
# saves the final step (no selection), so readout rows may appear here, as in the Tamil recipe (dev = Tamil eval rows).
by_spk = collections.defaultdict(list)
for r in kdev: by_spk[r["speaker"]].append(r)
pick = []
for sp in sorted(by_spk, key=h):
    if len(pick) >= 60: break
    pick += by_spk[sp][:2]
dev = pick + dev23
dev_spk = {(r["language"], r["speaker"]) for r in dev}
rep1 = [r for r in rep1 if (r["language"], r["speaker"]) not in dev_spk]
have = {r["filename"] for r in rep1}
top = sorted((r for r in rd(S / "data/mls23clean/train.jsonl") if r["filename"] not in have and (r["language"], r["speaker"]) not in dev_spk and r.get("prompt_audio")), key=lambda r: h(r["filename"]))
rep = rep1 + top[: max(0, 2300 - len(rep1))]
kab_tr = [r for r in kab_tr if (r["language"], r["speaker"]) not in dev_spk]
tr = kab_tr + rep
assert not ({r["filename"] for r in tr} & {r["filename"] for r in dev})
assert not ({(r["language"], r["speaker"]) for r in tr} & dev_spk)
assert not any(r.get("prompt_audio") == r["audio"] for r in tr + dev), "prompt == target"
assert not (ev_files & {r["filename"] for r in tr}), "KR4 readout rows leaked into realignment TRAIN data"
O.mkdir(parents=True)
for name, rows in (("train", tr), ("dev", dev), ("train_replay_only", rep)):
    open(O / f"{name}.jsonl", "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
miss = sum(not os.path.isfile(p) for r in tr + dev for p in (r["audio"], r.get("prompt_audio") or r["audio"]))
aud = {"kab_train_rows": len(kab_tr), "kab_train_speakers": len({r["speaker"] for r in kab_tr}), "replay_rows": len(rep), "replay_from_kab1b_corrected": len(rep1),
       "replay_from_mls23clean": len(rep) - len(rep1), "replay_languages": dict(collections.Counter(r["language"] for r in rep)),
       "replay_self_prompt_split": sum(bool(r.get("self_prompt")) for r in rep), "dev_kab": len(pick), "dev_23": len(dev23), "missing_audio": miss,
       "readout_rows_excluded": len(ev_files)}
json.dump(aud, open(O / "build_audit.json", "w"), indent=1); print(aud)
