import torch, os, sys
torch.set_num_threads(8); H = os.path.expanduser; sys.path.insert(0, H("~/upb"))
from upbn import encoder as E
ck = torch.load(H("~/upb-runtime/exp/nc1/PXZS1/train/checkpoint_002000.pt"), map_location="cpu", weights_only=False)
enc = E.build_encoder(ck["cpe_config"], ck["cpe"]).eval(); del ck
base = float(enc.mod_scale)
def out(t, s, raw=False):
    enc.mod_scale.data.fill_(base * s)
    with torch.no_grad():
        p = enc.featurize_texts([t], [None], unknown_language="null")
        if raw: return enc.front(p)[0, 0]
        return enc.forward(p)[0, 0]
cos = lambda a, b: float(a @ b / (a.norm() * b.norm()))
print("trained mod_scale", round(base, 3))
for tgt, plain, other in (("zˤ", "z", "dˤ"), ("sˤ", "s", "tˤ"), ("dˤ", "d", "zˤ")):
    z0 = out(plain, 1); ref = out(tgt, 1)
    print(tgt, "| scale: cos(output, plain %s) / cos(output, itself at 1) / pre-normalisation norm" % plain)
    for s in (0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 4.0):
        o = out(tgt, s); f = out(tgt, s, raw=True)
        print("   %.2f  %.3f  %.3f  %.2f | cos to %s at 1: %.3f" % (s, cos(o, z0), cos(o, ref), float(f.norm()), other, cos(o, out(other, 1))))
