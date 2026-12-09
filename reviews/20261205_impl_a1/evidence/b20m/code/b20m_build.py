"""B20A-mechanism data construction + exposure ledger (CPU; PREREG weekend2_dgx1/b20m/PREREG_B20M.md). Refuses to overwrite.

Arm (i)  ta     = the B20A Tamil arm, REUSED unchanged (checkpoint 1e383d95, manifest weekend/b20/data/ta_realign: 3,447 Tamil
                  rows of B11's run/ta3 train + 2,300 mls23 replay rows; trainer retained 5,657).
Arm (ii) neut   = the SAME rows / audio / prompts / order as (i); Tamil labels with the target contrast neutralised: every "ɻ"
                  in a Tamil row's ipa (and ipa_g2p) becomes "r" (ɻː -> rː). Exposure identical by construction.
Arm (iii) nor   = the Tamil rows of (i) WITHOUT any ɻ (2,555) + the same 2,300 replay rows + extra replay rows matched one-to-one
                  on trimmed frames to the removed ɻ-carrier rows (Tamil-domain dose is lower: reported, not hidden).
Arm (iv) rep    = replay only: the same 2,300 replay rows + extra replay rows matched one-to-one on trimmed frames to the Tamil
                  rows of (i) (equal retained rows and consumed frames within +-2 %, verified below).
Extra replay pool: unique rows of data/mls23/train, data/mls7d/train, data/mls4/train, run/u7_b/train, run/u7_d/train and the
non-Kabyle rows of data/kab_realign/train (Mixed23 languages only: no Arabic, Kabyle or Beja; audio present; <= 20 s), minus
every filename of the B20A manifests and of B20A dev, minus ta3_x eval speakers / files and B40 hold files / speakers. The extra
rows are chosen as loader-safe units (a self-prompted row, a row of a speaker already in the arm, or a pair of rows of one
speaker that prompt each other), sorted by mean trimmed frames; the contiguous window with the needed retained-row count whose
frame sum is closest to the needed frames is taken (the needed counts make the arm's retained rows / frames equal arm (i)'s).
Every train manifest is checked with data/eval_open/ta/tools/check_denylist.py (evaluation-only Tamil material).

Loader replica (verified against the real trainer counts of B20A: ta 5,657 and replay control 5,346 retained rows): the trainer's
OWN functions are imported from train_cpe_distill.py (read_manifest with filename de-duplication, assign_independent_prompts
seed 20261201, trim_edges with UPB_TRIM_SILENCE=0.10,0.15, the > 20 s drop); frames = ceil(trimmed samples / 1920) (Mimi 12.5 Hz
at 24 kHz; checked against encode_to_latent on 8 files); consumed = the trainer's sampler (random.Random(20261201), shuffle on
refill, pop 8 per step, 800 steps). The ledger reports, per arm: retained rows, 6,400 consumed draws, consumed frames total / by
language / Tamil, consumed ɻ-labelled tokens and consumed rows whose AUDIO carries ɻ (from the original labels).
usage: b20m_build.py OUT_ROOT"""
import collections
import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path

S = Path.home() / "fable-upb-staging"
NEON = S / "cross-audit/audit/neon/neon-experiments-fixed/exp2_contextual_factorized_encoder"
sys.path[:0] = [str(NEON / "bin"), str(NEON), str(Path.home() / "upb-remote-evacuation-20261129/upb-pocket-tts")]
os.environ["UPB_TRIM_SILENCE"] = "0.10,0.15"
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import train_cpe_distill as T  # noqa: E402  (the loader's own functions; main() is not run)
from pocket_tts.data.audio_utils import convert_audio  # noqa: E402

OUT = Path(sys.argv[1])
assert not OUT.exists(), f"refusing to overwrite {OUT}"
SEED, BATCH, STEPS, MAXS = 20261201, 8, 800, 20.0
H = lambda s: hashlib.sha256(s.encode()).hexdigest()
B20 = S / "weekend/b20/data"
TA = [json.loads(line) for line in open(B20 / "ta_realign/train.jsonl")]
CTL = [json.loads(line) for line in open(B20 / "replay_control/train.jsonl")]
DEV = [json.loads(line) for line in open(B20 / "ta_realign/dev.jsonl")]
XE = [json.loads(line) for line in open(S / "weekend/b20/from_B/run_ta3_x/eval.jsonl")]
FCACHE = {}


def frames_of(r):
    """trimmed latent frames as the trainer computes them (trim_edges after convert_audio to 24 kHz mono)."""
    a = r["audio"]
    if a not in FCACHE:
        info = sf.info(a)
        if info.duration > MAXS:
            FCACHE[a] = None
        else:
            x, sr = sf.read(a, dtype="float32", always_2d=True)
            wav = T.trim_edges(convert_audio(torch.from_numpy(x.T.copy()).mean(0, keepdim=True), sr, 24000, 1).clamp(-1, 1), 24000)
            FCACHE[a] = math.ceil(wav.shape[-1] / 1920)
    return FCACHE[a]


def loader(rows):
    """-> retained rows in trainer order (after de-dup, prompt assignment, long drop) with frames."""
    seen, ded = set(), []
    for r in rows:
        if r["filename"] in seen:
            continue
        seen.add(r["filename"]); ded.append(r)
    kept, dropped_p = T.assign_independent_prompts(ded, ded, SEED)
    out = []
    for r in kept:
        f = frames_of(r)
        if f is not None:
            out.append({**r, "_frames": f})
    return out, {"dedup_dropped": len(rows) - len(ded), "prompt_dropped": dropped_p, "long_dropped": len(kept) - len(out)}


def consumed(n):
    rng = random.Random(SEED)
    order, draws = [], []
    for _ in range(STEPS):
        if len(order) < BATCH:
            order = list(range(n)); rng.shuffle(order)
        draws += [order.pop() for _ in range(BATCH)]
    return draws


def ledger(name, rows, orig_ipa=None):
    ret, drops = loader(rows)
    dr = consumed(len(ret))
    byl = collections.Counter(); fr = 0; rr_lab = rr_audio = 0
    for i in dr:
        r = ret[i]; fr += r["_frames"]; byl[r["language"]] += r["_frames"]
        rr_lab += r["ipa"].count("ɻ")
        src = (orig_ipa or {}).get(r["filename"], r["ipa"])
        rr_audio += int("ɻ" in src and r["language"] == "ta")
    return {"arm": name, "manifest_rows": len(rows), "retained": len(ret), **drops, "draws": len(dr), "consumed_frames": fr,
            "consumed_frames_ta": byl.get("ta", 0), "consumed_frames_by_language": dict(byl.most_common()),
            "consumed_rr_label_tokens": rr_lab, "consumed_rows_with_rr_audio": rr_audio,
            "retained_frames_total": sum(r["_frames"] for r in ret)}


# ---- 0. verify the replica against the real trainer counts ------------------------------------------------------------------
L_TA = ledger("ta", TA); L_CTL = ledger("b20a_ctl", CTL)
assert L_TA["retained"] == 5657 and L_CTL["retained"] == 5346, (L_TA["retained"], L_CTL["retained"])
# frames formula check against Mimi on 8 files
sys.path.insert(0, str(Path.home() / "upb-remote-evacuation-20261129/upb-remote"))
from hybrid.tts.phonemes import batch as serving  # noqa: E402
tts = serving.PhonemeBatchTTS.load(Path.home() / "upb-remote-evacuation-20261129/upb-remote/hf_v3", device="cpu",
                                   tokenizer=str(Path.home() / "upb-remote-evacuation-20261129/upb-remote/hf_v3/tokenizer.json"), n_bins=4006)
fchk = []
for r in TA[:4] + TA[-4:]:
    x, sr = sf.read(r["audio"], dtype="float32", always_2d=True)
    wav = T.trim_edges(convert_audio(torch.from_numpy(x.T.copy()).mean(0, keepdim=True), sr, 24000, 1).clamp(-1, 1), 24000)
    with torch.no_grad():
        n = int(tts.mimi.encode_to_latent(wav[None])[0].shape[0])
    fchk.append((frames_of(r), n))
del tts
assert all(a == b for a, b in fchk), fchk
# ---- 1. pools -----------------------------------------------------------------------------------------------------------
ta_rows = [r for r in TA if r["language"] == "ta"]
rep_rows = [r for r in TA if r["language"] != "ta"]
used = {r["filename"] for r in TA + DEV}   # the historical control's extra rows stay eligible (replay, not evaluation data)
xs = {r["speaker"] for r in XE}; xf = {r["filename"] for r in XE}
_hold = [x for x in json.load(open(S / "regression/weekend2_dgx1/b10p/from_B/shared_splits_ids.json")) if x["split"] == "hold"]
xs |= {x["speaker"] for x in _hold}; xf |= {x["filename"] for x in _hold}   # B40 hold reserved (worker B shared split)
M23 = {"it", "es", "fr", "de", "en", "nl", "pt", "pl", "cs", "ru", "tr", "et", "hi", "ko", "sw", "am", "zu", "yo", "ha", "lg", "rw", "xh", "sn"}
pool, seenp = [], set()
for p in ("data/mls23/train.jsonl", "data/mls7d/train.jsonl", "data/mls4/train.jsonl", "run/u7_b/train.jsonl", "run/u7_d/train.jsonl",
          "data/kab_realign/train.jsonl"):
    for line in open(S / p):
        r = json.loads(line)
        f = r["filename"]
        if f in used or f in seenp or r.get("language") not in M23 or f in xf or r.get("speaker") in xs or not os.path.exists(r["audio"]):
            continue
        if r.get("duration", 99) > MAXS:
            continue
        seenp.add(f); pool.append({**r, "_src": p})
spk_count = collections.Counter((r["language"], r["speaker"]) for r in pool)


def matched_extra(base_rows, n_rows, frames_total, exclude):
    """Extra replay rows such that the arm (base_rows + extras) keeps n_rows more retained rows with frames_total more retained
    frames. Units the loader cannot drop: a self-prompted row (1 row), or a PAIR of rows of the same non-self-prompted speaker
    (each the other's prompt mate). Units sorted by mean frames per row (ties by sha256); the contiguous window of units with
    n_rows rows (+-1) whose frame sum is closest to frames_total is taken."""
    have = {(r["language"], r["speaker"]) for r in base_rows}
    units, by_spk = [], collections.defaultdict(list)
    for r in pool:
        if r["filename"] in exclude:
            continue
        f = frames_of(r)
        if f is None:
            continue
        r = {**r, "_frames": f}
        if r.get("self_prompt") or (r["language"], r["speaker"]) in have:
            units.append([r])
        else:
            by_spk[(r["language"], r["speaker"])].append(r)
    for k, rs in by_spk.items():
        rs.sort(key=lambda r: H(r["filename"]))
        for i in range(0, len(rs) - 1, 2):
            units.append(rs[i:i + 2])
    units.sort(key=lambda u: (sum(r["_frames"] for r in u) / len(u), H(u[0]["filename"])))
    best, j, rows_, fr_ = None, 0, 0, 0
    for i in range(len(units)):
        while j < len(units) and rows_ < n_rows:
            rows_ += len(units[j]); fr_ += sum(r["_frames"] for r in units[j]); j += 1
        if rows_ < n_rows:
            break
        if abs(rows_ - n_rows) <= 1:
            gap = abs(fr_ - frames_total)
            if best is None or gap < best[0]:
                best = (gap, i, j)
        rows_ -= len(units[i]); fr_ -= sum(r["_frames"] for r in units[i])
    if best is not None and best[0] <= .02 * frames_total:
        MODE.append("rows_and_frames")
        return [r for u in units[best[1]:best[2]] for r in u]
    # equal rows AND frames infeasible from this pool (its shortest loader-safe rows are longer than the rows they replace):
    # frames-first fallback = the shortest units until the frame target is reached (maximises the retained-row count at
    # matched frames); the row deficit is reported in the ledger, never hidden.
    MODE.append(f"frames_first (best equal-row window off by {None if best is None else round(best[0] / max(1, frames_total), 3)})")
    out, fr = [], 0
    for u in units:
        if fr >= frames_total:
            break
        out += u; fr += sum(r["_frames"] for r in u)
    return out


MODE = []


# ---- 2. arms ------------------------------------------------------------------------------------------------------------
ta_ret = {r["filename"] for r in loader(TA)[0]}
orig_ipa = {r["filename"]: r["ipa"] for r in TA}
neut = [({**r, "ipa": r["ipa"].replace("ɻ", "r"), **({"ipa_g2p": r["ipa_g2p"].replace("ɻ", "r")} if "ipa_g2p" in r else {}), "label_neutralised": "ɻ->r"}
         if r["language"] == "ta" else r) for r in TA]
assert sum("ɻ" in r["ipa"] for r in neut) == 0
ta_without = [r for r in ta_rows if "ɻ" not in r["ipa"]]
TA_RET = loader(TA)[0]
TGT_ROWS, TGT_FR = len(TA_RET), sum(r["_frames"] for r in TA_RET)


def complete(base_rows, exclude):
    ret0 = loader(base_rows)[0]
    ex = matched_extra(base_rows, TGT_ROWS - len(ret0), TGT_FR - sum(r["_frames"] for r in ret0), exclude)
    return base_rows + [{k: v for k, v in r.items() if not k.startswith("_")} for r in ex], ex


nor, ex3 = complete(ta_without + rep_rows, used)
rep, ex4 = complete(rep_rows, used | {r["filename"] for r in ex3})
LED = {"ta": L_TA, "neut": ledger("neut", neut, orig_ipa), "nor": ledger("nor", nor), "rep": ledger("rep", rep), "b20a_ctl_historical": L_CTL}
for k in ("neut", "nor", "rep"):
    LED[k]["retained_rel_diff_vs_ta"] = round((LED[k]["retained"] - L_TA["retained"]) / L_TA["retained"], 4)
    LED[k]["consumed_frames_rel_diff_vs_ta"] = round((LED[k]["consumed_frames"] - L_TA["consumed_frames"]) / L_TA["consumed_frames"], 4)
    LED[k]["matched_within_2pct"] = abs(LED[k]["retained_rel_diff_vs_ta"]) <= .02 and abs(LED[k]["consumed_frames_rel_diff_vs_ta"]) <= .02
# ---- 3. write -----------------------------------------------------------------------------------------------------------
def w(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: v for k, v in r.items() if not k.startswith("_")}, ensure_ascii=False) + "\n")


for name, rows in (("neut", neut), ("nor", nor), ("rep", rep)):
    w(OUT / name / "train.jsonl", rows)
    w(OUT / name / "dev.jsonl", DEV)
    pf = [r for r in rows if r["language"] == "ta"][:8] + [r for r in rows if r["language"] != "ta"][:8]
    pf = pf if len(pf) >= 16 else [r for r in rows if r["language"] != "ta"][:16]
    w(OUT / f"{name}_preflight" / "train.jsonl", pf)
    w(OUT / f"{name}_preflight" / "dev.jsonl", DEV[:4] + DEV[60:64])
audit = {"schema": "b20m-exposure/1", "seed": SEED, "steps": STEPS, "batch": BATCH, "frames_formula_check": fchk, "ledger": LED,
         "matching_mode": dict(zip(("nor", "rep"), MODE)),
         "pool_rows": len(pool), "eval_ta3x_overlap": {name: len({r["filename"] for r in rows} & xf) + len({r.get("speaker") for r in rows} & xs)
                                                       for name, rows in (("neut", neut), ("nor", nor), ("rep", rep))},
         "extra_sources": {"nor": dict(collections.Counter(r["_src"] for r in ex3)), "rep": dict(collections.Counter(r["_src"] for r in ex4))},
         "sha256": {name: H((OUT / name / "train.jsonl").read_text()) for name in ("neut", "nor", "rep")}}
import subprocess  # noqa: E402
CHK = S / "data/eval_open/ta/tools/check_denylist.py"
audit["eval_only_denylist"] = {name: subprocess.run([sys.executable, str(CHK), str(OUT / name / "train.jsonl")], capture_output=True, text=True).returncode
                               for name in ("neut", "nor", "rep")}
audit["eval_only_denylist_ta_reused"] = subprocess.run([sys.executable, str(CHK), str(B20 / "ta_realign/train.jsonl")], capture_output=True, text=True).returncode
(OUT / "EXPOSURE.json").write_text(json.dumps(audit, indent=1, ensure_ascii=False) + "\n")
print(json.dumps({k: {x: v.get(x) for x in ("retained", "consumed_frames", "consumed_frames_ta", "consumed_rr_label_tokens", "consumed_rows_with_rr_audio",
                                            "retained_rel_diff_vs_ta", "consumed_frames_rel_diff_vs_ta", "matched_within_2pct")} for k, v in LED.items()}, indent=1))
print("B20M_BUILD_DONE")
