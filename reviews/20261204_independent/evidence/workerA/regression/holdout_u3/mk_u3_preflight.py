"""Preflight / smoke manifests for u3_realign.sh (as kab_realign/mk_preflight_data.py): per arm, 8 Kabyle rows in
same-speaker pairs + 8 split-prompt replay rows from that arm's train; dev = 2 same-speaker Kabyle pairs that carry a
held-out segment (so the trainer's held-out dev group is not empty) + 2 pairs without + 4 replay dev rows.
Writes regression/holdout_u3/data_preflight/{ho,ne}/. CPU, seconds."""
import json, collections, sys
from pathlib import Path
S = Path.home() / "fable-upb-staging"; I = S / "regression/holdout_u3/data"; O = S / "regression/holdout_u3/data_preflight"
sys.path.insert(0, str(S / "cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder"))
from neon_cpe.phonetics import SegmenterConfig, segment_utterance, base_segment_key
if O.exists():
    raise SystemExit("exists")
cfg = SegmenterConfig()
rd = lambda p: [json.loads(l) for l in open(p)]
HELD = {"ho": lambda s: any("ðˤ" in x for x in s), "ne": lambda s: any("ˤ" in x for x in s)}


def pairs(rows, k):
    by = collections.defaultdict(list)
    for r in rows:
        by[r["speaker"]].append(r)
    out = []
    for sp in sorted(by):
        if len(by[sp]) >= 2:
            out += by[sp][:2]
        if len(out) >= k:
            break
    return out


for arm, held in HELD.items():
    tr = rd(I / arm / "train.jsonl"); dv = rd(I / arm / "dev.jsonl")
    rep = [r for r in tr if r["language"] != "kab" and r.get("self_prompt") and r.get("prompt_audio")][:8]
    t = pairs([r for r in tr if r["language"] == "kab"], 8) + rep
    kd = [r for r in dv if r["language"] == "kab"]
    has = lambda r: held({base_segment_key(x.text) for x in segment_utterance(r["ipa"], cfg)})
    # speakers whose two dev rows include a held-out one
    by = collections.defaultdict(list)
    for r in kd:
        by[r["speaker"]].append(r)
    hsp = [sp for sp in sorted(by) if len(by[sp]) >= 2 and any(has(r) for r in by[sp])][:2]
    d = [r for sp in hsp for r in by[sp][:2]]
    d += pairs([r for r in kd if r["speaker"] not in hsp], 4)
    d += [r for r in dv if r["language"] != "kab" and r.get("self_prompt") and r.get("prompt_audio")][:4]
    assert any(has(r) for r in d), "no held-out dev row"
    (O / arm).mkdir(parents=True)
    for n, rows in (("train", t), ("dev", d)):
        open(O / arm / f"{n}.jsonl", "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(arm, "train", len(t), "dev", len(d), "heldout dev rows", sum(map(has, d)))
