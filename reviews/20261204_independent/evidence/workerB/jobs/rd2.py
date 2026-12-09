import json,sys,collections
g=json.load(open(sys.argv[1]+"/recognition.json")); r=json.load(open(sys.argv[1]+"/results.json"))
print(r.get("holdout"), r["items"]["per_role_language"], g["status"], g["valid_languages"])
t=collections.defaultdict(dict)
for k,v in g["cells"].items():
    c,rest=k.split("@"); t[rest][c]=v
for rest in sorted(t):
    print(rest, "usable" , t[rest]["teacher"].get("contrast_usable"), "real", t[rest]["teacher"].get("contrast_real_speech_realised_rate"), " | ".join("%s want=%.2f avoid=%.2f per=%.3f fr=%.0f"%(c,v.get("target_realised_rate",-1),v.get("target_avoid_rate",-1),v["per"],v["mean_frames"]) for c,v in sorted(t[rest].items())))
