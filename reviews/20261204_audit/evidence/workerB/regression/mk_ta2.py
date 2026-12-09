"""Track B2: full Tamil acquisition set (run/ta2). Steps: (1) prepare_newlang output (ta_train / ta_eval, speaker-disjoint) is
read from OUT; (2) label fix: the alveolar geminate (orthography with the alveolar-r letter doubled) is written by the G2P as
retroflex stop + r; where a word has more retroflex stops in the IPA than retroflex-stop letters, "ʈr" is rewritten "tr";
(3) replay rows from the 23-language set (processed-prompt manifests), hash-sampled and balanced; (4) train.jsonl / eval.jsonl.
usage: mk_ta2.py OUT"""
import json, sys, hashlib, collections
from pathlib import Path
S = Path.home() / "fable-upb-staging"; O = Path(sys.argv[1])
h = lambda s: int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)
def fix(r):
    tw, iw = r["text"].split(), r["ipa"].split(); n = 0
    if len(tw) != len(iw): return r, 0, True
    out = []
    for t, i in zip(tw, iw):
        extra = i.count("ʈ") + i.count("ɖ") - t.count("ட")
        while extra > 0 and "ʈr" in i: i = i.replace("ʈr", "tr", 1); extra -= 1; n += 1
        out.append(i)
    return {**r, "ipa": " ".join(out), "ipa_g2p": r["ipa"]}, n, False
stats = collections.Counter(); res = {}
for part in ("ta_train", "ta_eval"):
    rows = []
    for l in open(O / f"{part}.jsonl"):
        r, n, mis = fix(json.loads(l)); stats[part + "_rows"] += 1; stats[part + "_fixed_tokens"] += n; stats[part + "_rows_fixed"] += n > 0; stats[part + "_word_count_mismatch"] += mis; rows.append(r)
    res[part] = rows
    stats[part + "_hours"] = round(sum(r["duration"] for r in rows) / 3600, 2); stats[part + "_speakers"] = len({r["speaker"] for r in rows})
def replay(path, per_lang):
    by = collections.defaultdict(list)
    for l in open(path):
        r = json.loads(l)
        if r["duration"] <= 12: by[r["language"]].append(r)
    return [r for lg in sorted(by) for r in sorted(by[lg], key=lambda r: h(r["filename"]))[:per_lang]]
rt, re_ = replay(S / "data/mls23prompt/proc/train.jsonl", 70), replay(S / "data/mls23prompt/proc/test.jsonl", 10)
for name, rows in (("train", res["ta_train"] + rt), ("eval", res["ta_eval"] + re_), ("ta_train_fixed", res["ta_train"]), ("ta_eval_fixed", res["ta_eval"])):
    open(O / f"{name}.jsonl", "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
c = collections.Counter(ch for r in res["ta_train"] for ch in r["ipa"]); stats["train_tokens"] = {k: c[k] for k in "tdnlrɹʈɖɳɭɻ"}
stats["replay_train_rows"] = len(rt); stats["replay_eval_rows"] = len(re_); stats["replay_languages"] = len({r["language"] for r in rt})
json.dump(stats, open(O / "ta2_audit.json", "w"), ensure_ascii=False, indent=1); print(json.dumps(stats, ensure_ascii=False))
