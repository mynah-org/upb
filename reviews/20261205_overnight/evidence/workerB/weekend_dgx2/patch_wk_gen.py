import sys
p = sys.argv[1]
s = open(p).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, a
    s = s.replace(a, b, 1)
rep('"""U7 generation (GPU;', '"""[weekend DGX2 copy of regression/u7_redundancy/u7_gen.py; ONLY change: optional per-system six-frame EOS floor F via env\n'
    'WK_FLOOR="name:6,..." (MinEOS of release_upb/local_short_safe/prompt_guard.py / ER_FLOOR of eos_repair/er_gen.py: the EOS logit is\n'
    'pushed to -1e4 for the first k decoder steps of each utterance of that system; noise draws do not depend on it), recorded per\n'
    'record and in results.json. Everything else is unchanged.]\nU7 generation (GPU;')
rep('    effective = {k: getattr(tts, k)', '''    FLOOR = {a: int(b) for a, _, b in (x.partition(":") for x in os.environ.get("WK_FLOOR", "").split(",") if x.strip())}
    for k in FLOOR:
        assert k in [n for n, _ in systems], f"WK_FLOOR names an unknown system {k}"

    class Floor(torch.nn.Module):
        def __init__(self, inner):
            super().__init__(); self.inner, self.n, self.t = inner, 0, 0

        def forward(self, z):
            y = self.inner(z); self.t += 1
            return torch.full_like(y, -1e4) if self.t <= self.n else y
    tap = Floor(tts.flow.out_eos); tts.flow.out_eos = tap
    effective = {k: getattr(tts, k)''')
rep('''                    st = time.time()
                    wave = tts.generate(''', '''                    st = time.time()
                    tap.n, tap.t = FLOOR.get(name, 0), 0
                    wave = tts.generate(''')
rep('''"tag": None, "voice_cond": cond}''', '''"tag": None, "voice_cond": cond, "eos_floor": FLOOR.get(name, 0)}''')
rep('''"stopped": stopped, "not_generated"''', '''"eos_floor": FLOOR, "generator": "regression/weekend_dgx2/wk_gen.py (u7_gen.py + WK_FLOOR)", "stopped": stopped, "not_generated"''')
open(p, "w").write(s)
print("patched")
