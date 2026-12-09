import json, sys, collections
d = sys.argv[1]; ms = ("teacher", "upb23_s1", "upb23_s2")
w = lambda xs, i: sum(x[i] * x[1] for x in xs) / max(1, sum(x[1] for x in xs))
res = {}
for v in ("raw", "proc"):
    g = json.load(open(f"{d}/{v}/recognition.json")); agg = collections.defaultdict(lambda: collections.defaultdict(list))
    for k, c in g["cells"].items():
        m, rest = k.split("@"); agg[rest.split("|")[1]][m].append((c["per"], c["items"], c["mean_frames"], c["hit_max_frames_rate"]))
    res[v] = agg
    for m in ms:
        A = [x for l in agg for x in agg[l][m]]; print("%-4s %-9s n=%d PER %.3f cap %.3f frames %.0f" % (v, m, sum(x[1] for x in A), w(A, 0), w(A, 3), w(A, 2)))
print("lang | teacher raw proc | s1 raw proc | cap teacher raw proc | cap s1 raw proc")
for l in sorted(res["raw"]):
    print(l, "| %.2f %.2f | %.2f %.2f | %.2f %.2f | %.2f %.2f" % (w(res["raw"][l]["teacher"], 0), w(res["proc"][l]["teacher"], 0), w(res["raw"][l]["upb23_s1"], 0), w(res["proc"][l]["upb23_s1"], 0),
          w(res["raw"][l]["teacher"], 3), w(res["proc"][l]["teacher"], 3), w(res["raw"][l]["upb23_s1"], 3), w(res["proc"][l]["upb23_s1"], 3)))
