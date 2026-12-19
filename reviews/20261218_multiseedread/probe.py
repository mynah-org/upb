import json, collections, pathlib
base = pathlib.Path.home() / "upb-runtime/exp/nc1"
arms = {
 "S11_PV500_baseline": "SEQSTEP3TRIM2-S11PV500-EMA",
 "S23_PV500_baseline": "SEQSTEP3TRIM2-S23PV500-EMA",
 "S11_G11": "SEQSTEP3TRIM2-S11PV8G11-EMA",
 "S11_G47": "SEQSTEP3TRIM2-S11PV8G47-EMA",
 "S23_G11": "SEQSTEP3TRIM2-S23PV8G11-EMA",
 "S23_G47": "SEQSTEP3TRIM2-S23PV8G47-EMA",
}
for label, arm in arms.items():
    p = base/arm/f"{arm}_preserve"/"recognition.json"
    d = json.loads(p.read_text())
    print(f"\n== {label} {arm}")
    print("keys:", sorted(d.keys()))
    print("valid_languages:", d.get("valid_languages"))
    print("status:", d.get("status"))
    items = d.get("items",[])
    print("n_items:", len(items))
    if items:
        print("item0 keys:", sorted(items[0].keys()))
        print("item0:", {k: items[0].get(k) for k in sorted(items[0].keys())})
    print("by_condition_language keys/sample:", list(d.get("by_condition_language",{}).keys())[:3])
    bc = d.get("by_condition_language",{})
    # print first few entries compactly
    import itertools
    for k,v in itertools.islice(bc.items(),3):
        print(" bcl",k,v)
    cnt = collections.Counter((it.get("seed"), it.get("language")) for it in items)
    print("seed/lang counts sample:", sorted(cnt.items())[:12])
    # caps field guesses
    for field in ("hit_max_frames","capped","cap","hit_max"):
        if items and field in items[0]:
            print(field, collections.Counter(it.get(field) for it in items))
    # recognition_input check
    inp = base/arm/f"{arm}_preserve"/"recognition_input.json"
    try:
        di=json.loads(inp.read_text())
        print("input type", type(di), "keys" if isinstance(di,dict) else len(di), sorted(di.keys()) if isinstance(di,dict) else "")
        if isinstance(di,dict):
            for k,v in di.items():
                print(" input",k, type(v), (len(v) if hasattr(v,'__len__') else v))
    except Exception as e:
        print("input err",e)
