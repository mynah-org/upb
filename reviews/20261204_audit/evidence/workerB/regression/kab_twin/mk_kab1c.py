#!/usr/bin/env python3
"""Build run/kab1c = run/kab1b (read-only) + h-balanced Kabyle exposure. New directory only.

Why: K1 (kab1b, 4000 steps) acquires ħ but its plain h drifts toward ħ (probe). In the fed rows h has 476 tokens vs
ħ 1,707 (1 : 3.6); Kabyle rows holding h but no ð / ðˤ are never fed (only target / twin rows reach the trainer).
Change (the ONLY one): the trainer's target pool (train_target + train_twin, sampled uniformly) gets extra entries
  - every NON-fed Kabyle training row that holds an unflagged plain h, contains no reserved novel word, is not an eval
    row and whose speaker is not an eval speaker, listed K times;
  - every FED row that holds h, listed K-1 extra times (so every h-bearing row has the same weight K).
K = smallest integer for which draw-weighted h token exposure >= 0.8 x ħ exposure in the pool, capped at 4.
Extra entries are appended to train_twin (the trainer reads filename / language / speaker / text only; duplicate
entries follow the mk_cum.py "joint" precedent) and listed in selection.json with their origin, so the kab1b roles
are recoverable. train_target, train_replay and every eval role are kab1b's verbatim; eval.jsonl / train.jsonl are
byte copies of kab1b's (train.jsonl already holds every Kabyle training row). Status PASS is kept only if the
contract checks hold (no eval filename / speaker in training, no reserved novel word in a training row, every role
filename in its manifest, no Kabyle row in replay); otherwise BLOCKED.
usage: mk_kab1c.py   (paths fixed)"""
import collections, hashlib, json, shutil, sys
from pathlib import Path

H = Path.home(); S = H / "fable-upb-staging"; SRC = S / "run/kab1b"; O = S / "run/kab1c"
sys.path.insert(0, str(H / "stit-integration/src"))
from stit.ctc_tail import expected_phones  # noqa: E402

sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
plan = json.load(open(SRC / "plan.json")); assert plan["status"] == "PASS"
tr = {}
for l in open(SRC / "train.jsonl", encoding="utf-8"):
    r = json.loads(l); tr[r["filename"]] = r
ev = {}
for l in open(SRC / "eval.jsonl", encoding="utf-8"):
    r = json.loads(l); ev[r["filename"]] = r
R = plan["roles"]
fed = [it for k in ("train_target", "train_twin") for it in R[k]]
fed_names = {it["filename"] for it in fed}
eval_names = {it["filename"] for k, v in R.items() if k.startswith("eval_") for it in v} | set(ev)
eval_spk = {r["speaker"] for r in ev.values() if r["language"] == "kab"}
novel = set(plan["novel_words"])
WATCH = ("h", "ħ", "ðˤ", "q", "zˤ", "sˤ", "ʕ", "χ")
_cache = {}


def toks(f):
    if f in _cache:
        return _cache[f]
    r = tr[f]; c = collections.Counter(); fl = r.get("ipa_flags")
    for wi, w in enumerate(r["ipa"].split()):
        ph = expected_phones(w); fw = fl[wi] if fl and wi < len(fl) and len(fl[wi]) == len(ph) else None
        for j, p in enumerate(ph):
            s = p.replace("ː", "")
            if s in WATCH and (fw is None or fw[j] in ("", "q_voicing")):
                c[s] += 1
    _cache[f] = c
    return c


cand_new = []
for f, r in tr.items():
    if r["language"] != "kab" or f in fed_names or f in eval_names:
        continue
    if r["speaker"] in eval_spk or any(w in novel for w in r["ipa"].split()) or r.get("duration", 0) > 20.0:
        continue
    if toks(f)["h"] > 0:
        cand_new.append(f)
fed_h = [it for it in fed if toks(it["filename"])["h"] > 0]


def pool(K):
    c = collections.Counter()
    for it in fed:
        c.update(toks(it["filename"]))
    for it in fed_h:
        for _ in range(K - 1):
            c.update(toks(it["filename"]))
    for f in cand_new:
        for _ in range(K):
            c.update(toks(f))
    return c, len(fed) + (K - 1) * len(fed_h) + K * len(cand_new)


c0 = collections.Counter()
for it in fed:
    c0.update(toks(it["filename"]))
KMAX = 4  # cap: no h-bearing row drawn more than 4x as often as a plain kab1b row (limits row memorisation)
K = next((k for k in range(1, KMAX + 1) if pool(k)[0]["h"] >= 0.8 * pool(k)[0]["ħ"]), KMAX)
cK, nK = pool(K)
extra, prov = [], []
for it in fed_h:
    for i in range(K - 1):
        extra.append({k: it[k] for k in ("filename", "language", "speaker", "text")})
        prov.append({"filename": it["filename"], "origin": "fed_h_duplicate", "copy": i + 1})
for f in cand_new:
    r = tr[f]
    for i in range(K):
        extra.append({"filename": f, "language": "kab", "speaker": r["speaker"], "text": r["ipa"]})
        prov.append({"filename": f, "origin": "nonfed_h_row", "copy": i + 1})

probs = []
roles_new = {**R, "train_twin": R["train_twin"] + extra}
for k, v in roles_new.items():
    if not k.startswith("train_"):
        continue
    for it in v:
        f = it["filename"]
        if f in eval_names:
            probs.append(f"{k}: eval filename {f}")
        if f not in tr:
            probs.append(f"{k}: {f} not in train manifest"); continue
        if it["language"] == "kab" and tr[f]["speaker"] in eval_spk:
            probs.append(f"{k}: eval speaker in {f}")
        if it["language"] == "kab" and any(w in novel for w in tr[f]["ipa"].split()):
            probs.append(f"{k}: novel word in {f}")
if any(it["language"] == "kab" for it in R["train_replay"] + R["eval_replay"]):
    probs.append("Kabyle row in replay")
for k, v in R.items():
    if k.startswith("eval_"):
        for it in v:
            if it["filename"] not in ev:
                probs.append(f"{k}: {it['filename']} not in eval manifest")
p = json.loads(json.dumps(plan))
p["roles"]["train_twin"] = R["train_twin"] + extra
p["problems"] = probs[:50]; p["status"] = "BLOCKED" if probs else "PASS"
p["audit"]["rows"] = {k: len(v) for k, v in sorted(p["roles"].items())}
p["audit"]["kab1c_h_balance"] = {
    "derived_from": str(SRC / "plan.json"), "derived_from_sha256": sha(SRC / "plan.json"), "K": K,
    "extra_entries": len(extra), "fed_h_rows": len(fed_h), "nonfed_h_rows_added": len(cand_new),
    "nonfed_h_speakers": len({tr[f]["speaker"] for f in cand_new}),
    "pool_entries_before_after": [len(fed), nK], "pool_tokens_before": dict(c0), "pool_tokens_after_draw_weighted": dict(cK),
    "note": "extra entries appended to train_twin (they need not hold ð / ðˤ); origin list in run/kab1c/selection.json"}
O.mkdir(exist_ok=True)
for f in ("train.jsonl", "eval.jsonl", "spec.json", "kab_train.jsonl", "kab_eval.jsonl"):
    if not (O / f).exists():
        shutil.copy2(SRC / f, O / f)
json.dump(p, open(O / "plan.json", "w"), ensure_ascii=False, indent=2)
hw = collections.Counter(w for f in cand_new for w in tr[f]["ipa"].split() if "h" in expected_phones(w))
json.dump({"K": K, "extra": prov, "nonfed_h_word_top": hw.most_common(40)}, open(O / "selection.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({"status": p["status"], "problems": probs[:10], **p["audit"]["kab1c_h_balance"]}, ensure_ascii=False, indent=1))
