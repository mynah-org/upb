import json, os, sys, glob
X = os.path.expanduser("~/upb-runtime/exp/nc1"); HOME = os.path.expanduser("~")
def load(d):
    r = json.load(open(d + "/results.json")); prov = {}
    rev = None
    p = d + "/standalone_provenance.txt"
    if os.path.isfile(p):
        for line in open(p):
            a = line.split()
            if line.startswith("upbn_rev"): rev = a[1]
            elif len(a) == 2 and len(a[0]) == 64: prov[a[1]] = a[0]
    return r, prov, rev
out = []
for ema_dir in sorted(glob.glob(X + "/*-EMA/gen_*")):
    if not os.path.isfile(ema_dir + "/results.json"): continue
    arm = os.path.basename(os.path.dirname(ema_dir))[:-4]; g = os.path.basename(ema_dir)
    raw_arm = "G1-RAW" if arm == "G1" else arm
    raw_dir = f"{X}/{raw_arm}/{g}"
    row = {"pair": f"{raw_arm}/{g} vs {arm}-EMA/{g}"}
    if not os.path.isfile(raw_dir + "/results.json"):
        row["class"] = "NO RAW PARTNER HERE"; out.append(row); continue
    (re_, pe, reve), (rr, pr, revr) = load(ema_dir), load(raw_dir)
    ce, cr = re_["contract"]["checkpoint"], rr["contract"]["checkpoint"]
    problems = []
    def need(x, what):
        if x in (None, "", {}, set()):
            problems.append(f"missing on one side: {what}")
        return x
    if need(ce.get("sha256"), "checkpoint hash (EMA side)") != need(cr.get("sha256"), "checkpoint hash (raw side)"): problems.append(f"different checkpoints: raw {str(cr.get('sha256'))[:10]} step {cr.get('step')}, EMA {str(ce.get('sha256'))[:10]} step {ce.get('step')}")
    if (cr.get("weights"), ce.get("weights")) != ("raw", "ema"): problems.append(f"weights recorded: raw side {cr.get('weights')}, EMA side {ce.get('weights')}")
    if need(re_.get("effective_config"), "inference configuration") != need(rr.get("effective_config"), "inference configuration"): problems.append(f"inference configuration differs: {rr.get('effective_config')} vs {re_.get('effective_config')}")
    le = [(x["filename"], x.get("seed"), x.get("ipa"), x.get("language"), x.get("condition")) for x in re_["records"]]; lr = [(x["filename"], x.get("seed"), x.get("ipa"), x.get("language"), x.get("condition")) for x in rr["records"]]
    ke, kr = set(le), set(lr)
    if len(ke) != len(le) or len(kr) != len(lr) or not ke: problems.append("a record twice on one side, or no record")
    if ke != kr: problems.append(f"record sets differ: only raw {len(kr - ke)}, only EMA {len(ke - kr)}")
    me, mr = re_["contract"].get("rows", {}).get("manifest_sha256"), rr["contract"].get("rows", {}).get("manifest_sha256")
    if need(me, "panel hash recorded by the evaluator") != need(mr, "panel hash recorded by the evaluator"): problems.append(f"the evaluator read different panels: {str(mr)[:10]} vs {str(me)[:10]}")
    # the bytes the EVALUATOR declares it loaded (its own contract): evaluator, encoder package, serving bridge, runtime batch code
    se, sr = re_["contract"].get("sources") or {}, rr["contract"].get("sources") or {}
    if need(se, "sources declared by the evaluator") != need(sr, "sources declared by the evaluator"): problems.append(f"the sources the evaluator declares differ: {sorted(k for k in set(se) | set(sr) if se.get(k) != sr.get(k))}")
    if re_["contract"].get("parent_model") != rr["contract"].get("parent_model"): problems.append("the foundation model's hashes differ")
    bundle_e = {os.path.basename(k): v for k, v in pe.items() if "/upbn/" in k}; bundle_r = {os.path.basename(k): v for k, v in pr.items() if "/upbn/" in k}
    notes = []
    if bundle_e != bundle_r: notes.append(f"files of the bundle directory that differ but are not among the evaluator's declared sources (not loaded): {sorted(k for k in set(bundle_e) | set(bundle_r) if bundle_e.get(k) != bundle_r.get(k))} (bundle revisions {revr} / {reve})")
    fetched = bool(glob.glob(f"{X}/{raw_arm}/*{g}*fetch*")) or bool(glob.glob(f"{X}/{arm}-EMA/*{g}*fetch*"))
    row.update({"class": "FAILED" if problems else "VERIFIED", "problems": problems, "notes": notes, "checkpoint": str(ce.get("sha256"))[:12], "step": ce.get("step"), "records": len(ke), "bundle_revisions": [revr, reve],
                "declared_sources": sorted(se), "a_side_is_a_fetched_copy": fetched})
    out.append(row)
json.dump(out, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
cnt = {}
for r in out: cnt[r["class"]] = cnt.get(r["class"], 0) + 1
print(os.uname().nodename, cnt)
for r in out:
    if r["class"] != "VERIFIED": print(" ", r["class"], r["pair"], r.get("problems"))
