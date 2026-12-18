import json
def load(p): return [json.loads(x) for x in open(p) if x.strip()]
r1=load("/home/gabriele/upb-runtime/readout-input-r0r5/night2/ptnasal/panel_pt_r1.jsonl")
ev=load("/tmp/ptnasal18/panel_pt_eval.jsonl")
rs={r.get("speaker") for r in r1}; es={r.get("speaker") for r in ev}
print("r1 rows",len(r1),"spk",len(rs))
print("ev rows",len(ev),"spk",len(es))
print("spk intersection", sorted(rs&es))
print("filename intersection", len({r.get("filename") for r in r1}&{r.get("filename") for r in ev}))
print("audio intersection", len({r.get("audio") for r in r1}&{r.get("audio") for r in ev}))
print("r1 keys", sorted(r1[0].keys()))
print("ev keys", sorted(ev[0].keys()))
print(open("/tmp/ptnasal18/r1_compare.json").read())
