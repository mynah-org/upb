"""U7 realised-exposure audit (CPU, no model): replays train_r1.py's data path and batch sampler EXACTLY (same manifest
reader, same prompt assignment, same row order, same too-long rejection via soundfile headers, same RNG calls) and counts
what each arm is actually FED: marked / plain tokens (q / k by word position), seconds and frames-proxy per language,
speaker exposure, replay draws per language, prompt assignment. Schedule = the queued one: sentinel 1..S1 (rng seeded
seed + 0), then the resumed full run S1+1..S2 (train_r1 --resume reseeds rng with seed + S1).
usage: u7_sampler.py OUT.json ARM_DIR [ARM_DIR ...] [--s1 1500] [--s2 4000]"""
import collections
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import u7_common as U  # noqa: E402

sys.path.insert(0, str(U.S / "fable-experiments"))
from upb_iface.data import assign_prompts, read_manifest  # noqa: E402

SEED, BATCH, SHARE, MAXS = 20261201, 8, .5, 20.0


def arg(n, d):
    return type(d)(sys.argv[sys.argv.index(n) + 1]) if n in sys.argv else d


def prepare(arm_dir):
    import soundfile as sf
    plan = json.load(open(arm_dir / "plan.json", encoding="utf-8"))
    rows = read_manifest(arm_dir / "train.jsonl", 0, [])
    own = {r["filename"]: r["prompt_audio"] for r in rows if r.get("prompt_audio")}
    rows, _ = assign_prompts(rows, rows, SEED)
    rows = [{**r, "prompt_audio": own.get(r["filename"], r["prompt_audio"])} for r in rows]
    by = {r["filename"]: r for r in rows}
    cnt = collections.Counter()

    def cache(items):
        out = []
        for it in items:
            r = by.get(it["filename"])
            if r is None:
                cnt["no_prompt_or_missing"] += 1; continue
            if sf.info(str(r["audio"])).duration > MAXS:
                cnt["too_long"] += 1; continue
            out.append({**it, "dur": r["duration"], "prompt": r["prompt_audio"], "part": r.get("u7_part", "replay"), "_c": U.counts(it["text"])})
        return out
    roles = plan["roles"]
    tgt = cache(roles["train_target"] + roles["train_twin"])
    rep = cache(roles["train_replay"])
    return tgt, rep, dict(cnt)


def run(tgt, rep, s1, s2):
    n_t = round(BATCH * SHARE)
    fed = collections.Counter(); fed_lang = collections.defaultdict(collections.Counter); fed_part = collections.defaultdict(collections.Counter)
    spk_s, spk_n, rep_lang = collections.Counter(), collections.Counter(), collections.Counter()
    sec = collections.Counter()
    phases = [(0, s1), (s1, s2)]
    for start, end in phases:
        rng = random.Random(SEED + start)
        for step in range(start + 1, end + 1):
            items = rng.sample(tgt, n_t) + rng.sample(rep, BATCH - n_t)
            for i, it in enumerate(items):
                if i < n_t:
                    fed.update(it["_c"]); fed_lang[it["language"]].update(it["_c"]); fed_part[it["part"]].update(it["_c"])
                    spk_s[it["speaker"]] += it["dur"]; spk_n[it["speaker"]] += 1
                    sec[it["language"]] += it["dur"]
                else:
                    rep_lang[it["language"]] += 1
    tot = sum(spk_s.values())
    shares = sorted(spk_s.values(), reverse=True)
    return {"fed_tokens": {f: fed[f] for f in U.FEATS}, "fed_tokens_by_language": {lg: {f: c[f] for f in U.FEATS} for lg, c in fed_lang.items()},
            "fed_tokens_by_part": {p: {f: c[f] for f in ("q", "k", "ħ", "ʕ", "zˤ", "ðˤ", "h")} for p, c in fed_part.items()},
            "fed_target_seconds_by_language": {k: round(v) for k, v in sec.items()}, "fed_target_rows": sum(spk_n.values()),
            "speakers_fed": len(spk_s), "speaker_share_max": round(shares[0] / tot, 4), "speaker_share_top10": round(sum(shares[:10]) / tot, 4),
            "effective_speakers": round(tot ** 2 / sum(x * x for x in shares), 1), "replay_draws_by_language": dict(sorted(rep_lang.items()))}


def main():
    out = Path(sys.argv[1])
    arms = [Path(a) for a in sys.argv[2:] if not a.startswith("--") and Path(a).is_dir()]
    s1, s2 = arg("--s1", 1500), arg("--s2", 4000)
    rep_all = {"schema": "u7-realised-exposure/1", "seed": SEED, "batch": BATCH, "target_share": SHARE, "s1": s1, "s2": s2, "arms": {}}
    for a in arms:
        tgt, rp, cnt = prepare(a)
        prom = collections.Counter("same_speaker" if True else "" for _ in tgt)
        r1 = run(tgt, rp, s1, s1)
        r2 = run(tgt, rp, s1, s2)
        rep_all["arms"][a.name] = {"cached_target_rows": len(tgt), "cached_replay_rows": len(rp), "dropped": cnt,
                                   "distinct_prompts_target": len({t["prompt"] for t in tgt}),
                                   "replay_names_sha": __import__("hashlib").sha256("\n".join(r["filename"] for r in rp).encode()).hexdigest()[:16],
                                   "sentinel": r1, "full": r2}
        print(a.name, len(tgt), len(rp), cnt, "sentinel q/k/ħ/ʕ/zˤ", [r1["fed_tokens"][f] for f in ("q", "k", "ħ", "ʕ", "zˤ")],
              "full", [r2["fed_tokens"][f] for f in ("q", "k", "ħ", "ʕ", "zˤ")], "eff_spk", r2["effective_speakers"], flush=True)
    json.dump(rep_all, open(out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
