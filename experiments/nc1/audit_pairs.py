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
    if ce.get("sha256") != cr.get("sha256"): problems.append(f"different checkpoints: raw {str(cr.get('sha256'))[:10]} step {cr.get('step')}, EMA {str(ce.get('sha256'))[:10]} step {ce.get('step')}")
    if (cr.get("weights"), ce.get("weights")) != ("raw", "ema"): problems.append(f"weights recorded: raw side {cr.get('weights')}, EMA side {ce.get('weights')}")
    if re_.get("effective_config") != rr.get("effective_config"): problems.append(f"inference configuration differs: {rr.get('effective_config')} vs {re_.get('effective_config')}")
    ke = {(x["filename"], x.get("seed"), x.get("ipa"), x.get("language")) for x in re_["records"]}; kr = {(x["filename"], x.get("seed"), x.get("ipa"), x.get("language")) for x in rr["records"]}
    if ke != kr: problems.append(f"record sets differ: only raw {len(kr - ke)}, only EMA {len(ke - kr)}")
    pan_e = {v for k, v in pe.items() if k.endswith(".jsonl")}; pan_r = {v for k, v in pr.items() if k.endswith(".jsonl")}
    if pan_e != pan_r: problems.append(f"panel hashes differ: {sorted(x[:10] for x in pan_r)} vs {sorted(x[:10] for x in pan_e)}")
    enc_e = {os.path.basename(k): v for k, v in pe.items() if "/upbn/" in k or k.endswith("eval_upb_native.py")}; enc_r = {os.path.basename(k): v for k, v in pr.items() if "/upbn/" in k or k.endswith("eval_upb_native.py")}
    if enc_e != enc_r: problems.append(f"evaluator or encoder source bytes differ between the two sides (revisions {revr} / {reve}): {sorted(k for k in set(enc_e) | set(enc_r) if enc_e.get(k) != enc_r.get(k))}")
    row.update({"class": "FAILED" if problems else "VERIFIED", "problems": problems, "checkpoint": str(ce.get("sha256"))[:12], "step": ce.get("step"), "records": len(ke), "revisions": [revr, reve],
                "raw_written": __import__("datetime").datetime.utcfromtimestamp(os.stat(raw_dir + "/results.json").st_mtime).isoformat(timespec="seconds"), "raw_is_fetched_copy": os.path.exists(f"{X}/{raw_arm}/{g}.fetch_manifest.sha256") or bool(glob.glob(f"{X}/{raw_arm}/*{g}*fetch*"))})
    out.append(row)
json.dump(out, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
cnt = {}
for r in out: cnt[r["class"]] = cnt.get(r["class"], 0) + 1
print(os.uname().nodename, cnt)
for r in out:
    if r["class"] != "VERIFIED": print(" ", r["class"], r["pair"], r.get("problems"))
