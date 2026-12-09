"""K2-clean manifests (CPU, stdlib). K2 (controllability benchmark, data/ctrl/<sub>/) prompted every row with a window of
its OWN unedited recording (self_prompt, mls23prompt/prompts/<file>.wav): the prompt audio contains the original word,
so "reversion to the original phone" could be prompt copying. Here every row gets an INDEPENDENT recording of the same
speaker as its prompt (a different source file, never the row's own recording nor any other K2 test row's recording);
the edited row and its unedited twin share the same prompt. Rows whose speaker has no identity (utterance-level
speaker ids, e.g. "en-utt-…") or no other recording are DROPPED and counted (no fallback to a self prompt).
Pool: every row of data/*/{train,dev,test,eval}.jsonl manifests (language, speaker, audio, duration), preferring
recordings >= 5 s (the prompt window); choice deterministic (sha256 of seed|source file).
The `self_prompt: true` flag is kept ONLY so that eval_cpe_heldout.py's assign_prompts uses the given prompt_audio as is
(its documented behaviour for rows that carry a prompt); `prompt_kind: independent_same_speaker` records the truth.
usage: k2c_build.py OUT_DIR SUB [SUB ...]   (SUB in data/ctrl: s_to_ʃ, l_to_r, p_to_b, b_to_p)"""
import collections, glob, hashlib, json, os, sys
from pathlib import Path
S = Path.home() / "fable-upb-staging"
out = Path(sys.argv[1]); subs = sys.argv[2:]
if out.exists():
    sys.exit(f"{out} exists: refusing to overwrite")
rd = lambda p: [json.loads(l) for l in open(p) if l.strip()]
pool = collections.defaultdict(dict)
for f in glob.glob(str(S / "data/*/*.jsonl")):
    if "/ctrl" in f or "kab" in f:
        continue
    for r in rd(f):
        sp = str(r.get("speaker", ""))
        if not sp or "-utt-" in sp or not r.get("audio"):
            continue
        pool[(r["language"], sp)].setdefault(r["audio"], float(r.get("duration") or 0))
k2_audio = {r["audio"] for sub in os.listdir(S / "data/ctrl") for r in rd(S / "data/ctrl" / sub / "test.jsonl")}
h = lambda s: hashlib.sha256(s.encode()).hexdigest()
audit = {}
out.mkdir(parents=True)
for sub in subs:
    src = S / "data/ctrl" / sub
    rows = rd(src / "test.jsonl")
    keep, drop = [], collections.Counter()
    for r in rows:
        sp = str(r["speaker"])
        if "-utt-" in sp:
            drop[f"no_speaker_identity|{r['language']}"] += 1
            continue
        cands = sorted((a for a, d in pool[(r["language"], sp)].items() if a != r["audio"] and a not in k2_audio and os.path.isfile(a)),
                       key=lambda a: (pool[(r["language"], sp)][a] < 5.0, h(f"20261204|{r['audio']}|{a}")))
        if not cands:
            drop[f"no_other_recording|{r['language']}"] += 1
            continue
        q = {k: v for k, v in r.items() if k not in ("prompt_gain_db", "prompt_window_start_s")}
        q.update(prompt_audio=cands[0], self_prompt=True, prompt_kind="independent_same_speaker", k2_original_prompt=r.get("prompt_audio"))
        keep.append(q)
    (out / sub).mkdir()
    open(out / sub / "test.jsonl", "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep))
    os.symlink(src / "train.jsonl", out / sub / "train.jsonl")  # read only for the reader-disjointness check (--allow-shared-readers)
    audit[sub] = {"rows_in": len(rows), "rows_kept": len(keep), "dropped": dict(drop), "kept_by_language": dict(collections.Counter(r["language"] for r in keep)),
                  "prompt_shorter_than_5s": sum(pool[(r["language"], str(r["speaker"]))][r["prompt_audio"]] < 5.0 for r in keep),
                  "edited_rows_kept": sum(r["filename"].endswith("__sub") for r in keep)}
json.dump(audit, open(out / "audit.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(audit, indent=1, ensure_ascii=False))
