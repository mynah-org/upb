# Is the emphatic modifier's direction independent of the base's feature directions, or does it carry its training hosts' properties? (CPU, weights only)
import torch, os, sys, glob, numpy as np
torch.set_num_threads(8); H = os.path.expanduser; sys.path.insert(0, H("~/upb"))
from upbn import encoder as E
v3 = E.v3
def front_parts(enc, t):
    with torch.no_grad():
        p = enc.featurize_texts([t], [None], unknown_language="null"); x = p["features"]; a, b = v3.LANES["modifier"]
        core = enc.additive(torch.cat([x[..., :a], x[..., b:]], dim=-1)); g = torch.sigmoid(enc.mod_gate(core)) * x[..., a:b]
        mod = enc.mod_scale * (g @ enc.modifier)
        return core[0, 0].double().numpy(), mod[0, 0].double().numpy(), float(g[0, 0].max()), enc.forward(p)[0, 0].double().numpy()
cos = lambda u, v: float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))
for arm in sys.argv[1:]:
    fs = sorted(glob.glob(H(f"~/upb-runtime/exp/nc1/{arm}/train/checkpoint_002000.pt")))
    if not fs: print(arm, "no checkpoint here"); continue
    ck = torch.load(fs[0], map_location="cpu", weights_only=False); enc = E.build_encoder(ck["cpe_config"], ck["cpe"]).eval(); del ck
    P = {t: front_parts(enc, t) for t in ("z", "s", "ð", "θ", "d", "t", "r", "ʒ", "ʃ", "zˤ", "sˤ", "ðˤ", "tˤ", "rˤ", "a", "ɑ", "u", "i")}
    m = P["zˤ"][1]; cz = P["z"][0]
    print("==", arm, "| mod_scale %.3f | gate on z %.2f, on ð %.2f, on t %.2f | norms: core(z) %.2f modifier(zˤ) %.2f" % (float(enc.mod_scale), P["zˤ"][2], P["ðˤ"][2], P["tˤ"][2], np.linalg.norm(cz), np.linalg.norm(m)))
    W = enc.additive.weight.detach().double().numpy()                      # d x n_core_features
    coef, *_ = np.linalg.lstsq(W, m, rcond=None); fit = W @ coef
    print("   share of the modifier vector inside the span of the CORE feature directions: %.2f (cosine with its projection %.3f)" % (np.linalg.norm(fit) ** 2 / np.linalg.norm(m) ** 2, cos(fit, m)))
    dirs = {"sibilance (z - ð)": P["z"][0] - P["ð"][0], "sibilance (s - θ)": P["s"][0] - P["θ"][0], "voicing (z - s)": P["z"][0] - P["s"][0], "stop-ness (d - z)": P["d"][0] - P["z"][0],
            "place: postalveolar (ʒ - z)": P["ʒ"][0] - P["z"][0], "rhotic (r - z)": P["r"][0] - P["z"][0], "vowel backness (u - i)": P["u"][0] - P["i"][0], "vowel: back open (ɑ - a)": P["ɑ"][0] - P["a"][0], "base z itself": cz, "base ð itself": P["ð"][0], "base t itself": P["t"][0], "base r itself": P["r"][0]}
    print("   cosine of the modifier with:", " | ".join("%s %+.2f" % (k, cos(m, v)) for k, v in dirs.items()))
    # the same at the encoder OUTPUT (after normalisation, language, context): the effect of adding the modifier, on trained hosts and on the held-out one
    eff = {h: P[h + "ˤ"][3] - P[h][3] for h in ("z", "s", "ð", "t", "r")}
    print("   output-space effect of the modifier (emphatic minus plain): cosine between hosts:", " ".join("%s~%s %.2f" % (a, b, cos(eff[a], eff[b])) for a, b in (("ð", "t"), ("ð", "r"), ("t", "r"), ("z", "ð"), ("z", "t"), ("z", "r"), ("s", "t"), ("z", "s"))))
    sib_out = P["z"][3] - P["ð"][3]; voi_out = P["z"][3] - P["s"][3]
    print("   output-space effect on z projected on: sibilance (z - ð) %+.2f | voicing (z - s) %+.2f | towards ð %+.2f | towards r %+.2f" % (cos(eff["z"], sib_out), cos(eff["z"], voi_out), cos(eff["z"], P["ð"][3] - P["z"][3]), cos(eff["z"], P["r"][3] - P["z"][3])))
