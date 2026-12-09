"""U3 feasibility (CPU, stdlib + neon_cpe segmenter): rows / tokens of each emphatic in the Kabyle realignment rows,
the full adapter pool, the dev rows and the KR4 readout items. Read-only."""
import json, collections, sys
from pathlib import Path
S = Path.home() / "fable-upb-staging"
sys.path.insert(0, str(S / "cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder"))
from neon_cpe.phonetics import SegmenterConfig, segment_utterance, base_segment_key
cfg = SegmenterConfig(stress_mode="attach", feature_version=1) if "stress_mode" in SegmenterConfig.__dataclass_fields__ else SegmenterConfig()
print("segcfg", cfg)
rd = lambda p: [json.loads(l) for l in open(p) if l.strip()]
EMPH = ["ðˤ", "zˤ", "sˤ", "tˤ", "rˤ", "dˤ", "lˤ"]
def segs(r): return [base_segment_key(t.text) for t in segment_utterance(r["ipa"], cfg)]
print("example", segs({"ipa": "θəβʁiðˤ að ç iʕawən"}))
plan = json.load(open(S / "run/kab1b/plan.json"))
fed = {it["filename"] for k in ("train_target", "train_twin") for it in plan["roles"][k]}
pools = {"realign_train_kab": [r for r in rd(S / "data/kab_realign/train.jsonl") if r["language"] == "kab"],
         "adapter_pool_kab": [r for r in rd(S / "run/kab1b/kab_train.jsonl") if r["filename"] in fed],
         "dev_kab": [r for r in rd(S / "data/kab_realign/dev.jsonl") if r["language"] == "kab"]}
for name, rows in pools.items():
    rc, tc = collections.Counter(), collections.Counter()
    anyemph = 0
    for r in rows:
        s = segs(r); present = {e for e in EMPH if e in s}
        for e in present: rc[e] += 1
        for x in s:
            if x in EMPH: tc[x] += 1
        anyemph += bool(present)
    print(name, len(rows), "rows_with:", dict(rc), "tokens:", dict(tc), "rows_with_any_emphatic", anyemph)
# --- any segment variant (gemination, other modifiers) carrying pharyngealisation
for name, rows in pools.items():
    v = collections.Counter(x for r in rows for x in segs(r) if "ˤ" in x)
    print(name, "all ˤ segment variants:", dict(v))
