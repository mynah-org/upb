import torch, os, sys, glob, json, collections, numpy as np
torch.set_num_threads(8); H = os.path.expanduser; sys.path.insert(0, H("~/upb"))
from upbn import encoder as E, phonetics_v2 as v2
cos = lambda u, v: float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))
PL = ["p","b","t","d","k","ɡ","f","v","s","z","ʃ","ʒ","m","n","l","r","j","w","h","ð","θ","a","e","i","o","u","ə","ɛ","ɔ","x","ʁ","ħ","ʕ","q","χ","ɾ","ŋ","c","ɟ"]
for arm in sys.argv[1:]:
    fs = sorted(glob.glob(H(f"~/upb-runtime/exp/nc1/{arm}/train/checkpoint_002000.pt")))
    if not fs: print(arm, "no checkpoint"); continue
    ck = torch.load(fs[0], map_location="cpu", weights_only=False); enc = E.build_encoder(ck["cpe_config"], ck["cpe"]).eval(); del ck
    def out(t):
        with torch.no_grad(): return enc.forward(enc.featurize_texts([t], [None], unknown_language="null"))[0, 0].double().numpy()
    P = np.stack([out(t) for t in PL]); mu = P.mean(0); U, Sg, Vt = np.linalg.svd(P - mu, full_matrices=False); k = int(np.searchsorted(np.cumsum(Sg ** 2) / (Sg ** 2).sum(), 0.95)) + 1; B = Vt[:k]
    D = {h: out(h + "ˤ") - out(h) for h in ("z", "s", "ð", "t", "r")}
    inm = {h: float(np.linalg.norm(B @ D[h]) ** 2 / np.linalg.norm(D[h]) ** 2) for h in D}
    T = np.stack([D[h] for h in ("ð", "t", "r")]); Q, _ = np.linalg.qr(T.T); span = float(np.linalg.norm(Q.T @ D["z"]) ** 2 / np.linalg.norm(D["z"]) ** 2)
    ez = out("z"); near = min(((np.linalg.norm(ez - out(q)), q) for q in PL if q != "z"))
    print("%-6s %-10s | cos(zˤ,z) %.3f | cos(Δz,Δð) %.2f (Δz,Δt) %.2f | share of Δz inside the span of the trained hosts' effects %.2f | share of each effect inside the plain-phone subspace (k=%d): %s | |Δz| / distance to the nearest plain phone (%s) %.2f" % (arm, enc.arm, cos(out("zˤ"), ez), cos(D["z"], D["ð"]), cos(D["z"], D["t"]), span, k, " ".join("%s %.2f" % (h, v) for h, v in inm.items()), near[1], np.linalg.norm(D["z"]) / near[0]))
