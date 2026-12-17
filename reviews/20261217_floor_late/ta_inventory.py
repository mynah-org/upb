#!/usr/bin/env python3
"""Inventory ta eval/train manifests (read-only)."""
import collections, json, sys
from pathlib import Path

def load(p):
    rows=[json.loads(l) for l in open(p,encoding="utf-8") if l.strip()]
    return rows

def summ(label,p):
    rows=load(p)
    out={"label":label,"path":p,"n":len(rows),
         "keys_first":sorted(rows[0].keys()) if rows else [],
         "languages":dict(collections.Counter(r.get("language") for r in rows)),
         "speakers_n":len(set(r.get("speaker") for r in rows)),
         "speakers":dict(collections.Counter(r.get("speaker") for r in rows)),
         "hours_duration_field":round(sum(r.get("duration",0) or 0 for r in rows)/3600,4),
         "audio_present":sum(1 for r in rows if r.get("audio") and Path(r["audio"]).is_file()),
         "audio_missing":sum(1 for r in rows if r.get("audio") and not Path(r["audio"]).is_file()),
         "audio_missing_field":sum(1 for r in rows if not r.get("audio")),
         "dup_filenames":len(rows)-len(set(r.get("filename") for r in rows)),
         "has_ipa":sum(1 for r in rows if r.get("ipa")),
         "has_split":sum(1 for r in rows if r.get("split")),
         "has_prompt":sum(1 for r in rows if r.get("prompt_audio") or r.get("prompt")),
         }
    # key union
    keys=set()
    for r in rows: keys.update(r.keys())
    out["keys_union"]=sorted(keys)
    return out, rows

stage=sys.argv[1]
res={}
_,ta2=summ("ta2_eval", f"{stage}/run/ta2/ta_eval.jsonl"); res["ta2_eval"]=summ("ta2_eval", f"{stage}/run/ta2/ta_eval.jsonl")[0]
s3,ta3=summ("ta3_eval", f"{stage}/run/ta3/eval.jsonl"); res["ta3_eval"]=s3
st,ta3tr=summ("ta3_train", f"{stage}/run/ta3/train.jsonl"); res["ta3_train_all"]=st
ta=[r for r in ta3tr if r.get("language")=="ta"]
res["ta3_train_ta_only"]={"n":len(ta),"hours":round(sum(r.get("duration",0) or 0 for r in ta)/3600,4),
 "speakers_n":len(set(r.get("speaker") for r in ta)),"speakers":dict(collections.Counter(r.get("speaker") for r in ta)),
 "audio_present":sum(1 for r in ta if Path(r["audio"]).is_file())}
res["ta3_train_non_ta_languages"]=dict(collections.Counter(r.get("language") for r in ta3tr if r.get("language")!="ta"))

fn2=set(r["filename"] for r in ta2); fn3=set(r["filename"] for r in ta3)
res["overlap"]={"ta2_in_ta3":len(fn2&fn3),"ta2_only":len(fn2-fn3),"ta3_only":len(fn3-fn2)}
# ta3-only rows characteristics
only=[r for r in ta3 if r["filename"] in (fn3-fn2)]
res["ta3_only"]={"n":len(only),"languages":dict(collections.Counter(r.get("language") for r in only)),
 "keys_union":sorted(set().union(*[set(r) for r in only])) if only else [],
 "examples":only[:3]}
# identical audio/ipa for overlapping?
by2={r["filename"]:r for r in ta2}
diff_audio=sum(1 for r in ta3 if r["filename"] in by2 and r.get("audio")!=by2[r["filename"]].get("audio"))
diff_ipa=sum(1 for r in ta3 if r["filename"] in by2 and r.get("ipa")!=by2[r["filename"]].get("ipa"))
res["overlap_diff"]={"audio_diff":diff_audio,"ipa_diff":diff_ipa}
print(json.dumps(res,ensure_ascii=False,indent=1))
