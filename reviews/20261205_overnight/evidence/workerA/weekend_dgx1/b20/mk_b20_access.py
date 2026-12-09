"""Build regression/weekend_dgx1/b20/b20_access.py from regression/ta_upb.py by exact patches (each must apply once)."""
from pathlib import Path

H = Path.home() / "fable-upb-staging"
s = (H / "regression/ta_upb.py").read_text()


def sub(old, new):
    global s
    assert s.count(old) == 1, old[:70]
    s = s.replace(old, new)


sub('usage: ta_upb.py OUT DEVICE [MAX_PER_ROLE]"""',
    'usage: ta_upb.py OUT DEVICE [MAX_PER_ROLE]\n\nB20-on-A copy (b20_access.py; PREREG weekend_dgx1/b20/PREREG_B20A.md). Changes only: items from the ta3_x plan / eval manifest copied\n'
    'from worker B (weekend/b20/from_B/run_ta3_x, sha-verified), ONE backbone = Mixed23 + the B11 delta (env BACKBONE, applied in memory as\n'
    'ta_upb applies the ta2 delta), interfaces table + released upb + env ENCODERS, generation seeds from env SEEDS (default 11,12)."""')
sub('plan = json.load(open(S / "run/ta2/plan.json")); rows = read_manifest(S / "run/ta2/ta_eval_fixed.jsonl", 0, [])',
    'XF = S / "weekend/b20/from_B/run_ta3_x"; plan = json.load(open(XF / "plan.json")); rows = [r for r in read_manifest(XF / "eval.jsonl", 0, []) if r["language"] == "ta"]')
sub('MODELS = MODELS0 if len(CPES) == 1 else [("lora4000", DL / "lora/delta_004000.safetensors", ("table",) + tuple(CPES)), ("base", None, tuple(k for k in CPES if k != "upb"))]',
    'MODELS = [("b11", Path(os.environ["BACKBONE"]), ("table",) + tuple(CPES))]\nSEEDS = [int(x) for x in os.environ.get("SEEDS", "11,12").split(",")]')
sub('            for iface in ifaces:\n', '            for iface, seed in [(i, sd) for i in ifaces for sd in SEEDS]:\n')
sub('wave = tts.generate([(it["ipa"], voice)], seed=11)[0]', 'wave = tts.generate([(it["ipa"], voice)], seed=seed)[0]')
sub('n_steps=tts.n_steps, max_frames=tts.max_frames, seed=11)', 'n_steps=tts.n_steps, max_frames=tts.max_frames, seed=seed)')
sub("rel = f\"wav/{m}__{it['role']}__{it['filename']}__s11.wav\"", "rel = f\"wav/{m}__{it['role']}__{it['filename']}__s{seed}.wav\"")
sub('"speaker": it["speaker"], "ipa": it["ipa"], "seed": 11,', '"speaker": it["speaker"], "ipa": it["ipa"], "seed": seed,')
sub('"language_fallback_error": lang_err, "seeds": [11],', '"language_fallback_error": lang_err, "seeds": SEEDS, "backbone": os.environ.get("BACKBONE"), "encoders": os.environ.get("ENCODERS", ""),')
(H / "regression/weekend_dgx1/b20/b20_access.py").write_text(s)
print("OK")
