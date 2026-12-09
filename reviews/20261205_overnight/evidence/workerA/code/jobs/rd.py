import json,sys
d=sys.argv[1]
g=json.load(open(d+"/recognition.json")); print(g["status"], g["valid_languages"])
for k,v in sorted(g["cells"].items()): print("%-24s items=%d per=%.3f frames=%.0f cap=%.2f"%(k,v["items"],v["per"],v["mean_frames"],v["hit_max_frames_rate"]))
for k,v in sorted(g["paired_deltas"].items()):
    if k.startswith("per"): print(k, round(v["mean_delta"],3), [round(x,3) for x in v["ci95"]])
p=json.load(open(d+"/preservation.json"))
for k,v in sorted(p["cells"].items()): print(k, {a:(round(x,3) if isinstance(x,float) else x) for a,x in v.items()})
