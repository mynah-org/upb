import csv, collections, sys
F = sys.argv[1]
r = csv.DictReader(open(F, encoding="utf-8"))
print(r.fieldnames)
inv = collections.defaultdict(set); src = collections.defaultdict(set); n = collections.Counter()
for x in r:
    inv[x["ISO6393"]].add(x["InventoryID"]); src[x["ISO6393"]].add(x.get("Source")); n[x["ISO6393"]] += 1
for iso in ("eng ita spa fra deu ces rus tur nld pol por est ekk hin kor amh hau zul xho yor swh swa lug kin sna arb ary arz apc acm kab tam cmn vie tha yue kat pan mal tel ben guj urd heb gaz wol lin ibo nya lit fin swe kbd ady che ell").split():
    print(iso, len(inv.get(iso, [])), n.get(iso, 0), sorted(s for s in src.get(iso, []) if s))
