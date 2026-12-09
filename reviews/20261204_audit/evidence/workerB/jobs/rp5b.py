import json,sys
p=json.load(open(sys.argv[1]+"/fr/per.json"))
for k,v in sorted(p["by_condition_language"].items()):
    print("%-26s n=%d per=%.3f cap=%.2f focus=%s (%d tok) other=%.3f"%(k,v["utterances"],v["per"],v["hit_max_frames_rate"],None if v["focus_recall"] is None else round(v["focus_recall"],2),v["focus_tokens"],v["other_recall"]))
for k,v in p["paired_per_delta"].items(): print(k,round(v["mean_delta"],3),[round(x,3) for x in v["ci95"]])
