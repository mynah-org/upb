import csv, sys, collections
F = sys.argv[1]; want = set(sys.argv[2].split(","))
inv = collections.defaultdict(list)
for r in csv.DictReader(open(F, encoding="utf-8")):
    if r["ISO6393"] in want:
        inv[(r["ISO6393"], r["InventoryID"], r["Source"], r["SpecificDialect"])].append(r["Phoneme"])
for k, v in inv.items():
    print(k, " ".join(v))
