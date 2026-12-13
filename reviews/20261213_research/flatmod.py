import torch, os, sys, glob, numpy as np
torch.set_num_threads(8); H = os.path.expanduser; sys.path.insert(0, H("~/upb"))
from upbn import encoder as E
cos = lambda u, v: float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))
for arm in sys.argv[1:]:
    fs = sorted(glob.glob(H(f"~/upb-runtime/exp/nc1/{arm}/train/checkpoint_002000.pt")))
    if not fs: print(arm, "no checkpoint here"); continue
    ck = torch.load(fs[0], map_location="cpu", weights_only=False); enc = E.build_encoder(ck["cpe_config"], ck["cpe"]).eval(); del ck
    def out(t):
        with torch.no_grad(): return enc.forward(enc.featurize_texts([t], [None], unknown_language="null"))[0, 0].double().numpy()
    V = {t: out(t) for t in ("z", "s", "ð", "t", "r", "d", "zˤ", "sˤ", "ðˤ", "tˤ", "rˤ", "dˤ")}
    eff = {h: V[h + "ˤ"] - V[h] for h in ("z", "s", "ð", "t", "r", "d")}
    print("==", arm, enc.arm, "| cosine(emphatic, plain) per host:", " ".join("%s %.3f" % (h, cos(V[h + "ˤ"], V[h])) for h in eff), "| size of the effect (norm):", " ".join("%s %.1f" % (h, np.linalg.norm(eff[h])) for h in eff))
    print("   cosine between the effect on trained hosts and on others:", " ".join("%s~%s %.2f" % (a, b, cos(eff[a], eff[b])) for a, b in (("ð", "t"), ("ð", "r"), ("t", "r"), ("z", "ð"), ("z", "t"), ("s", "t"), ("d", "t"))))
