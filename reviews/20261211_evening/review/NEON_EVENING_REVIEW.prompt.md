Independent review, two parts: (A) implementation of code written tonight and about to be used on lab GPUs; (B) the scientific reading of tonight's results and the design of the next control. Do not call any tool or command: everything is inlined below; answer from this text only. Be adversarial; say plainly when something is clean.

Context. A TTS backbone with a phonetic text encoder. Arms: atomic (one row per segment); flat (one linear projection of a feature vector); hybrid = additive core + gated modifier lane + small interaction term; shuffled hybrid, where cfg.shuffle_map sends a segment key to the segment whose TRUE feature vector is used (a key absent from the map keeps its true vector: the known defect NDR-01, under which every Kabyle emphatic kept its true vector in the campaign's shuffled arm). Parents are pretrained 8,000 steps on 7 languages without Kabyle; acquisition is a 1,000-step continuation on Kabyle with or without a held-out segment. Readout: a calibrated pair probe says "judged marked at the expected position" (modifier detection, NOT consonant identity) with twin false alarms on the plain twin. READOUT.md and VALIDATION.md (inlined) hold tonight's measured results; the first necessity cell read so far: removing the pharyngeal modifier feature on zˤ at inference takes the hybrid held-out arm from 0.727 to 0.073 [0.033, 0.119] (150 tokens, all scored; plain twin false alarm 0.042 untouched, 0.000 intervened; other pairs unchanged). The other cells (lane off, interaction off, norm-matched random vector added, output vector of the token / of the neighbours replaced; then injection on plain z) are running.

PART A - code (BLOCKER / HIGH / MEDIUM / LOW, file and function, concrete failing scenario, minimal fix):
1. run_parent_map.sh against run_wave2_train.sh + run_train.sh (the matched parents' wrappers, inlined): any difference in what the trainer receives other than the map (recipe arguments, manifests, language list and its ORDER, save schedule, rolling state, exposure, seed); quoting and `set -euo pipefail` traps; can it start a parent whose map does not cover the corpus; does anything write outside $G/runs/PARENT/NAME. The deployed trainer differs from the one the matched parents used only by a rolling-checkpoint option (diff read: save path only).
2. train_parent_map.py with `--stop-at 20`: does the canary end STOPPED_EARLY with the map checked in a checkpoint; any path where a 20-step run is recorded COMPLETE or where the full run is recorded COMPLETE without the declared map.
3. make_relational_entries.py: an entry that could run without release, wrong pass / fail statuses (the queue reads `status` of the result file), the guard.
4. iv_table.py: inventory intersection, the paired difference on common tokens, the bootstrap (speaker clusters, draws shared), unread accounting, a reference system with unread tokens; anything that would overstate a drop or hide destroyed tokens.
5. identity_extract.py `--model`: can it silently produce an empty or partial extraction.

PART B - science:
6. Is the relational parent (map_relational_free: every core deranged, modifiers and tones carried with the segment, relation zˤ -> ʋˤ, z -> ʋ) an informative control of the held-out zˤ result? State what each outcome would and would not license, and write the reading rules that should be fixed BEFORE its result (which arms, which panels, which comparisons, what counts as support / refutation / inconclusive). Note that a relational parent has consistent modifier mechanics in pretraining but an untrained pharyngeal row, exactly like the hybrid parent.
7. The second holdout: hybrid and flat both mark held-out sˤ at about 0.5 while only hybrid marks held-out zˤ. We hypothesise interpolation from the nearest trained emphatic (zˤ present, 131 tokens, when sˤ is held out; only sˤ, 42 tokens, when zˤ is). Is a joint holdout {zˤ, sˤ} in the hybrid AND flat arms the right next test, compared with the joint {zˤ, ðˤ} now training? What would you run instead with about 10 GPU-hours (a parent 2.2 h, an arm with readouts about 0.9 h)?
8. The atomic arm: new rows start as copies of <unk> and stay at cosine 0.99 after 1,000 steps; held-out zˤ read through <unk> scores 0.42. Is "not a floor" the right reading, and what control would give a floor?
9. Anything in READOUT.md that claims more than its evidence, or a necessity reading that the single removal cell does not support without the cells still running.
Output: numbered findings, then a short verdict: (i) may the 20-step canary run, (ii) may the 2.2-hour parent run after it, (iii) the three most valuable next experiments in order.


===== FILE: experiments/r9/next/run_parent_map.sh =====
#!/usr/bin/env bash
# Pretrain a shuffled-arm parent with a DECLARED segment map, as the matched parents were trained (the recipe selected
# from wave 1, the same pool, exposure, seed, save and evaluation schedule: v2/run_wave2_train.sh), the only
# difference being the map: the launcher train_parent_map.py replaces the trainer's own derangement in memory.
# Written 2026-12-11; first use is a canary with `--stop-at 20` (result status STOPPED_EARLY), never a parent.
# Writes only under the gap-cycle staging: $G/runs/PARENT/NAME. usage: run_parent_map.sh NAME MAP.json EXPOSURE_ROWS [trainer options...]
set -euo pipefail
NAME=${1:?}; MAP=${2:?}; EXPOSURE=${3:?}; shift 3
STAGE=/home/user/fable-upb-staging
G=$STAGE/gap_cycle_20261211; R9=$STAGE/regression/upb_native_r9; N=$G/experiments/r9/next
V2=$R9/v2; DATA=$STAGE/data/mls23clean; MODEL=$STAGE/regression/upb_native/english24l
PY=/home/user/mynah-s2s/.venv-v2/bin/python
export HF_HOME=/home/user/mynah-s2s/hf-v3
[[ "$NAME" =~ ^[A-Za-z0-9._-]+$ && "$NAME" != .* ]] || { echo "NAME must be a plain directory name" >&2; exit 2; }
RUN=$G/runs/PARENT/$NAME
SEL=$R9/runs/W1_SELECTION.json
test -s "$SEL"; test -s "$MAP"; test -s "$MAP.report.json"; test ! -e "$RUN"
read -r BATCH RECIPE < <(python3 -c "import json,sys; s=json.load(open(sys.argv[1])); print(s['batch_size'], s['recipe_args'])" "$SEL")
STEPS=$((EXPOSURE / BATCH))
SAVES=$(python3 -c "import sys; n=int(sys.argv[1]); print(','.join(str(x) for x in sorted({x for x in (2000,4000,6000,8000) if x < n} | {n//2, n})))" "$STEPS")
free=$(df --output=avail -BG "$G" | tail -1 | tr -dc 0-9)
need=$(( 5 * ($(tr ',' '\n' <<< "$SAVES" | wc -l) + 1) ))
(( free >= need + 100 )) || { echo "free-space reserve: ${free} GB free, run needs about ${need} GB + 100 GB reserve" >&2; exit 5; }
ROLL=(); grep -q '"status": "ROLLING_OK"' "$R9/runs/ROLLING-SMOKE/results.json" 2>/dev/null && ROLL=(--rolling-every 250)
POOL=$STAGE/data/r9pool7s
python3 -c "import json,sys; a=json.load(open(sys.argv[1])); sys.exit(0 if a['status']=='ADMITTED' else 1)" "$POOL/POOL_ADMISSION.json" || { echo "pool not admitted: $POOL" >&2; exit 3; }
TRAIN=$POOL/train.jsonl; DEV=$DATA/dev.jsonl
mkdir -p "$RUN"
sha256sum "$V2"/upbn/*.py "$MODEL/model.safetensors" "$MODEL/tokenizer.json" "$TRAIN" "$DEV" "$DATA/test.jsonl" "$MAP" "$MAP.report.json" "$N/train_parent_map.py" "$N/run_parent_map.sh" > "$RUN/source_hashes.sha256"
# shellcheck disable=SC2086
exec "$PY" "$N/train_parent_map.py" --map "$MAP" --trainer-root "$V2" -- --arm hybrid_v3_shuffled \
  --model-dir "$MODEL" --pocket-root /home/user/upb-remote-evacuation-20261129/upb-pocket-tts \
  --train-manifest "$TRAIN" --dev-manifest "$DEV" --host-manifest "$DATA/test.jsonl" --host-languages rw \
  --languages en,it,hi,xh,yo,sw,cs --out "$RUN/train" $RECIPE --steps "$STEPS" --save-every "$SAVES" --eval-every 500 --seed 20261209 "${ROLL[@]}" "$@"


===== FILE: experiments/r9/v2/run_wave2_train.sh =====
#!/usr/bin/env bash
# Wave-2 training with the recipe selected from wave 1, on the larger pool, at a fixed row exposure.
# usage: run_wave2_train.sh NAME ARM EXPOSURE_ROWS [trainer options...]
set -euo pipefail
NAME=${1:?}; ARM=${2:?}; EXPOSURE=${3:?}; shift 3
R9=/home/user/fable-upb-staging/regression/upb_native_r9
SEL=$R9/runs/W1_SELECTION.json
test -s "$SEL"
read -r BATCH RECIPE < <(python3 -c "import json,sys; s=json.load(open(sys.argv[1])); print(s['batch_size'], s['recipe_args'])" "$SEL")
# Time budget (measured 2026-12-09 with three lanes sharing a GPU: about 1 h per 32K row exposures): the held-out
# families (any `--holdout-segments` arm) run at HALF the requested exposure so that parents, both holdout
# families and donor admission fit the authorised window. All arms of one family keep the same exposure.
case " $* " in *" --holdout-segments "*) EXPOSURE=$((EXPOSURE / 2)); echo "holdout family: exposure $EXPOSURE rows";; esac
STEPS=$((EXPOSURE / BATCH))
# Full resumable states (measured 5.0 GB each: backbone, encoder, EMA, optimiser, RNGs incl. the flow generator,
# sampler, configuration) at init, 2K, 4K, 6K, 8K, the half step and the final step. The 250 / 500 / 1K states
# were dropped on 2026-12-09 20:40 UTC for runs started after that time (15 GB per run): no pending job reads
# them and the queued runs did not fit the 100 GB reserve. Saving does not draw from any training RNG.
SAVES=$(python3 -c "import sys; n=int(sys.argv[1]); print(','.join(str(x) for x in sorted({x for x in (2000,4000,6000,8000) if x < n} | {n//2, n})))" "$STEPS")
# Pool: sentence-disjoint from dev / test (r9pool7 itself failed that check on 2026-12-09 and is not used).
# Free-space reserve (owner 2026-12-09): a run starts only if its checkpoints fit and 100 GB stay free.
need_gb() { local free; free=$(df --output=avail -BG "$R9" | tail -1 | tr -dc 0-9); if (( free < $1 + 100 )); then
  echo "free-space reserve: ${free} GB free, run needs about $1 GB + 100 GB reserve" >&2; exit 5; fi; }
need_gb $(( 5 * ($(tr ',' '\n' <<< "$SAVES" | wc -l) + 1) ))
# Rolling recovery state every 250 steps (one file, replaced; after the power cut of 2026-12-09), used only once
# its exact-resume smoke has passed on this machine; permanent milestones are unchanged by it.
ROLL=(); grep -q '"status": "ROLLING_OK"' "$R9/runs/ROLLING-SMOKE/results.json" 2>/dev/null && ROLL=(--rolling-every 250)
POOL=${POOL_OVERRIDE:-/home/user/fable-upb-staging/data/r9pool7s}
if [[ -n "${POOL_OVERRIDE:-}" ]]; then   # fallback on the base corpus: admitted by its own historical audit
  export TRAIN_MANIFEST=$POOL/train.jsonl
  exec bash "$R9/v2/run_train.sh" "$R9/runs/$NAME" "$ARM" $RECIPE --steps "$STEPS" --save-every "$SAVES" --eval-every 500 --seed 20261209 "${ROLL[@]}" "$@"
fi
python3 -c "import json,sys; a=json.load(open(sys.argv[1])); sys.exit(0 if a['status']=='ADMITTED' else 1)" "$POOL/POOL_ADMISSION.json" \
  || { echo "pool not admitted: $POOL" >&2; exit 3; }
export TRAIN_MANIFEST=$POOL/train.jsonl
# Joint holdout: `--holdout-segments X` is applied here as a STRICT manifest filter (every row with any variant of
# X is removed; the trainer's own option keeps long / modified variants) and is not passed on.
ARGS=(); HOLD=""
while (( $# )); do
  if [[ "$1" == "--holdout-segments" ]]; then HOLD=$2; shift 2; else ARGS+=("$1"); shift; fi
done
set -- "${ARGS[@]}"
if [[ -n "$HOLD" ]]; then
  HM=$R9/panels/holdout/r9pool7s_no_$(printf '%s' "$HOLD" | od -An -tx1 | tr -d ' \n').jsonl
  python3 "$R9/v2/filter_holdout.py" "$TRAIN_MANIFEST" "$HOLD" "$HM"
  export TRAIN_MANIFEST=$HM
  mkdir -p "$R9/runs/$NAME"; cp "$HM.audit.json" "$R9/runs/$NAME/HOLDOUT.json"
fi
# shellcheck disable=SC2086
exec bash "$R9/v2/run_train.sh" "$R9/runs/$NAME" "$ARM" $RECIPE --steps "$STEPS" --save-every "$SAVES" --eval-every 500 --seed 20261209 "${ROLL[@]}" "$@"


===== FILE: experiments/r9/v2/run_train.sh =====
#!/usr/bin/env bash
# UPB-native joint training, contract revision 2. usage: run_train.sh RUN_DIR ARM [trainer options...]
# TRAIN_MANIFEST / DEV_MANIFEST / LANGS override the default 7-language mls23clean setup.
set -euo pipefail
RUN=${1:?run directory}; ARM=${2:?arm}; shift 2
STAGE=/home/user/fable-upb-staging
V2=$STAGE/regression/upb_native_r9/v2
DATA=$STAGE/data/mls23clean
MODEL=$STAGE/regression/upb_native/english24l
export HF_HOME=/home/user/mynah-s2s/hf-v3
TRAIN=${TRAIN_MANIFEST:-$DATA/train.jsonl}; DEV=${DEV_MANIFEST:-$DATA/dev.jsonl}
mkdir -p "$RUN"
case "$RUN/train" in "$STAGE"/*|/home/user/upb-remote-evacuation-20261129/worker-runtime/*) ;; *) echo "run dir outside the lab roots" >&2; exit 2;; esac
sha256sum "$V2"/upbn/*.py "$MODEL/model.safetensors" "$MODEL/tokenizer.json" "$TRAIN" "$DEV" "$DATA/test.jsonl" > "$RUN/source_hashes.sha256"
exec /home/user/mynah-s2s/.venv-v2/bin/python "$V2/upbn/train.py" --arm "$ARM" \
  --model-dir "$MODEL" --pocket-root /home/user/upb-remote-evacuation-20261129/upb-pocket-tts \
  --train-manifest "$TRAIN" --dev-manifest "$DEV" --host-manifest "$DATA/test.jsonl" --host-languages rw \
  --languages "${LANGS:-en,it,hi,xh,yo,sw,cs}" --out "$RUN/train" "$@"


===== FILE: experiments/r9/next/train_parent_map.py =====
#!/usr/bin/env python3
"""Pretrain a shuffled-arm parent with a DECLARED segment map (relational_shuffle.py) instead of the map the parent
trainer derives from its own corpus. The trainer file is not modified and not copied: this launcher replaces
`upbn.phonetics_v2.build_feature_derangement` in memory and then runs the trainer as the main module, so the recipe,
the data path and the checkpoint format are the matched parents' own.

Fail-closed rules: the arm must be hybrid_v3_shuffled; a fresh start only (--resume and --init-from rebuild the
encoder from the checkpoint, where the map already is: resume the run with the trainer itself); every segment key
of the training corpus must be in the map; the map must be the one its report describes (status COMPLETE, same
sha256); the output directory must not exist. A marker PARENT_MAP.json is written before the trainer starts and the
declared map is compared with the map inside the first checkpoint afterwards (check_checkpoint, CPU).
usage: train_parent_map.py --map MAP.json --trainer-root DIR [--check-only CHECKPOINT] -- <parent trainer arguments>
       (DIR holds the `upbn` package the matched parents were trained with)"""
import hashlib
import json
import os
import re
import runpy
import sys

SCHEMA = "upb-parent-map/1"


def sha(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def load_map(path: str) -> tuple[dict, dict]:
    mapping = json.load(open(path, encoding="utf-8"))
    rep = json.load(open(path + ".report.json", encoding="utf-8"))
    if rep.get("status") != "COMPLETE" or rep.get("schema") != "upb-shuffle-map/3":
        raise SystemExit(f"{path}: the map's report is not a COMPLETE upb-shuffle-map/3")
    if not isinstance(mapping, dict) or not mapping or not all(isinstance(k, str) and isinstance(v, str) and v for k, v in mapping.items()):
        raise SystemExit(f"{path}: not a segment map")
    if rep.get("map_sha256") != sha(path):
        raise SystemExit(f"{path}: not the file its report describes (sha256)")
    if rep.get("segments") != len(mapping):
        raise SystemExit(f"{path}: {len(mapping)} entries, its report describes {rep.get('segments')}")
    return mapping, rep


def trainer_args(argv: list[str]) -> dict:
    """The trainer options this launcher must understand (both --opt value and --opt=value)."""
    out, i = {}, 0
    while i < len(argv):
        x = argv[i]
        if x.startswith("--"):
            k, eq, v = x.partition("=")
            if eq:
                out[k] = v
            elif i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                out[k] = argv[i + 1]; i += 1
            else:
                out[k] = True
        i += 1
    return out


def refusals(targs: dict, out_exists) -> list[str]:
    r = []
    if targs.get("--arm") != "hybrid_v3_shuffled":
        r.append(f"--arm is {targs.get('--arm')!r}: a declared map only makes sense for hybrid_v3_shuffled")
    if any(k.startswith(("--res", "--init")) for k in targs):          # the trainer's parser accepts abbreviations
        r.append("--resume / --init-from take the map from the checkpoint: run the trainer itself")
    if not isinstance(targs.get("--out"), str) or not targs["--out"]:
        r.append("no --out")
    elif out_exists(targs["--out"]):
        r.append(f"output directory {targs['--out']} exists")
    return r


def declared_derangement(mapping: dict, log: dict):
    """Replacement for build_feature_derangement(segments, seed): the declared map, restricted to nothing (the
    encoder looks keys up with .get, and acquisition segments must stay in the map). Refuses a corpus key that is
    not covered: that key would keep its true vector, which is the defect this control exists to remove."""
    def build(segments, seed):
        missing = sorted(set(segments) - set(mapping))
        log["calls"] = log.get("calls", 0) + 1
        log["corpus_keys"] = len(set(segments))
        log["trainer_seed_ignored"] = seed
        if missing:
            raise SystemExit(f"declared map does not cover {len(missing)} corpus segments, e.g. {missing[:10]}")
        return dict(mapping)
    return build


def check_checkpoint(ckpt_config: dict, mapping: dict) -> list[str]:
    p = []
    if ckpt_config.get("arm") != "hybrid_v3_shuffled":
        p.append(f"checkpoint arm {ckpt_config.get('arm')!r}")
    got = ckpt_config.get("shuffle_map")
    if got != mapping:
        n = len(set((got or {}).items()) ^ set(mapping.items()))
        p.append(f"the checkpoint's map differs from the declared one ({n} differing entries, {len(got or {})} against {len(mapping)})")
    return p


def main(argv: list[str]) -> int:
    if "--" not in argv:
        print(__doc__, file=sys.stderr)
        return 2
    own, rest = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    opts = trainer_args(own)
    if not isinstance(opts.get("--map"), str) or not isinstance(opts.get("--trainer-root"), str):
        print(__doc__, file=sys.stderr)
        return 2
    mapping, rep = load_map(opts["--map"])
    if isinstance(opts.get("--check-only"), str):
        import torch
        ck = torch.load(opts["--check-only"], map_location="cpu", weights_only=False)
        p = check_checkpoint(ck["cpe_config"], mapping)
        print(json.dumps({"status": "FAILED" if p else "COMPLETE", "problems": p, "map_sha256": sha(opts["--map"])}))
        return 4 if p else 0
    targs = trainer_args(rest)
    r = refusals(targs, os.path.exists)
    if r:
        print("REFUSED: " + "; ".join(r), file=sys.stderr)
        return 5
    root = os.path.abspath(opts["--trainer-root"])
    trainer = os.path.join(root, "upbn", "train.py")
    if not os.path.isfile(trainer):
        print(f"REFUSED: no upbn/train.py under {root}", file=sys.stderr)
        return 5
    sys.path.insert(0, root)
    from upbn import phonetics_v2 as v2
    if os.path.dirname(os.path.abspath(v2.__file__)) != os.path.join(root, "upbn"):
        print(f"REFUSED: upbn imported from {v2.__file__}, not from {root}", file=sys.stderr)
        return 5
    log: dict = {}
    v2.build_feature_derangement = declared_derangement(mapping, log)
    out = targs["--out"]
    os.makedirs(out)
    marker = {"schema": SCHEMA, "map": os.path.abspath(opts["--map"]), "map_sha256": sha(opts["--map"]), "map_mode": rep["mode"], "map_seed": rep["seed_used"],
              "map_entries": len(mapping), "trainer": trainer, "trainer_sha256": sha(trainer), "phonetics_sha256": sha(v2.__file__), "argv": rest, "status": "STARTED"}
    with open(os.path.join(out, "PARENT_MAP.json"), "w", encoding="utf-8") as f:
        json.dump(marker, f, ensure_ascii=False, indent=1)
    sys.argv = [trainer] + rest
    try:
        runpy.run_path(trainer, run_name="__main__")
        rc = 0
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        if rc:
            print(e.code, file=sys.stderr)
    except BaseException as e:                                          # the marker must not stay at STARTED after a crash
        marker.update(status="TRAINER_CRASHED", error=repr(e)[:500], derangement=log)
        with open(os.path.join(out, "PARENT_MAP.json"), "w", encoding="utf-8") as f:
            json.dump(marker, f, ensure_ascii=False, indent=1)
        raise
    marker.update(status="COMPLETE" if rc == 0 else "TRAINER_EXIT_%d" % rc, derangement=log)
    if rc == 0 and log.get("calls") != 1:
        marker["status"] = "FAILED_MAP_NOT_USED"                      # the trainer never asked for the map: the run is NOT this control
        rc = 4
    if rc == 0:                                                        # the map the run really trained with, read back from its last checkpoint
        cks = sorted((n for n in os.listdir(out) if re.fullmatch(r"checkpoint_\d+\.pt", n)), key=lambda n: int(n[11:-3]))
        try:                                                           # the trainer's own record: it exits 0 also when stopped early
            res = json.load(open(os.path.join(out, "results.json"), encoding="utf-8"))
        except (OSError, ValueError):
            res = {}
        marker["trainer_status"] = res.get("status")
        if res.get("status") != "COMPLETE":
            marker["status"] = "STOPPED_EARLY" if res.get("status") == "STOPPED" else "FAILED_NO_TRAINER_RESULT"    # a short run is a test, never a parent
            rc = rc if res.get("status") == "STOPPED" else 4
        if os.path.basename(str(res.get("last_checkpoint") or "")) in cks:
            cks = [os.path.basename(res["last_checkpoint"])]
        if not cks:
            marker["status"], rc = "FAILED_NO_CHECKPOINT", 4
        else:
            import torch
            probs = check_checkpoint(torch.load(os.path.join(out, cks[-1]), map_location="cpu", weights_only=False)["cpe_config"], mapping)
            marker["checkpoint_checked"], marker["checkpoint_problems"] = cks[-1], probs
            if probs:
                marker["status"], rc = "FAILED_MAP_NOT_IN_CHECKPOINT", 4
    with open(os.path.join(out, "PARENT_MAP.json"), "w", encoding="utf-8") as f:
        json.dump(marker, f, ensure_ascii=False, indent=1)
    return rc


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))


===== FILE: experiments/r9/next/make_relational_entries.py =====
#!/usr/bin/env python3
"""Queue entries of the relational shuffled parent on worker 2 (written 2026-12-11 evening; nothing is added to a
queue by this file). The parent is trained as the matched parents were (run_parent_map.sh), with the declared map
`map_relational_free.json` of the CPU preparation: every segment's CORE is another segment's, modifiers and tones
are carried with the segment, so "plain + modifier" relations survive while true phonetic content does not.

  R10u-RELP-CANARY   20 steps through the launcher (never a parent): the launcher, the map inside the checkpoint,
                     the configuration against the matched shuffled parent's. HELD.
  R10u-RELP-TRAIN    the parent (8,000 steps, about 2.2 GPU-hours). HELD; released by hand only after the canary's
                     directory and the necessity table have been read.
Both go through the budget guard at the authorised ceiling and write only under the gap-cycle staging.
Acquisition arms on this parent are NOT generated here: they are a ledger stage of their own.
usage: make_relational_entries.py OUT.json"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("day", HERE.parent / "night" / "make_day_entries.py")
day = importlib.util.module_from_spec(spec); spec.loader.exec_module(day)
R9, QDIR, n1 = day.R9, day.QDIR, day.n1
G = "/home/user/fable-upb-staging/gap_cycle_20261211"
MAP = f"{G}/runs/PREP_FROM_W1/map_relational_free.json"
OWNER = "OWNER: prepared entry, release by hand after the canary and the necessity table have been read"
H = ("Relational shuffled parent (2026-12-11 evening): corrected control of the held-out result. The shuffled arm of the campaign left every emphatic "
     "with its true vector (ledger NDR-01); this parent uses a declared map that deranges every core and keeps modifier relations. ")


def entries():
    L = n1.Lane("w2", f"{QDIR}/campaign_20261209_dgx2r9z.json", f"{R9}/peer/runs/QUEUE-SNAPSHOT/campaign_20261209_dgx1r9x.json", " --worker w2")
    out = []
    for name, est, extra, passes, timeout, what in (
            ("CANARY", 0.1, " --stop-at 20", ["STOPPED_EARLY"], 1800, "Canary: 20 steps, never a parent; first execution of the launcher."),
            ("TRAIN", 2.4, "", ["COMPLETE"], 14400, "The parent: 64,000 row exposures, the matched parents' recipe, seed and schedule.")):
        run = "W2-REL1" + ("-CANARY" if name == "CANARY" else "")
        o = f"{G}/runs/PARENT/{run}"
        out.append({"id": f"R10u-RELP-{name}", "status": "HELD", "held_reason": OWNER, "depends": [] if name == "CANARY" else ["R10u-RELP-CANARY"], "allow_dependency_status": ["PASS"],
                    "pass_statuses": passes, "fail_statuses": ["FAILED", "TRAINER_CRASHED", "FAILED_MAP_NOT_USED", "FAILED_NO_TRAINER_RESULT", "FAILED_NO_CHECKPOINT", "FAILED_MAP_NOT_IN_CHECKPOINT", "STARTED"],
                    "timeout_s": timeout, "result_file": f"{o}/train/PARENT_MAP.json",
                    "preflight": f"set -e; test -s {MAP}; test -s {MAP}.report.json; test ! -e {o}; test -s {G}/experiments/r9/next/run_parent_map.sh",
                    "command": day.guard(L, f"RELP-{name}", est) + f"bash {G}/experiments/r9/next/run_parent_map.sh {run} {MAP} 64000{extra}", "hypothesis": H + what})
    return out


if __name__ == "__main__":
    json.dump(entries(), open(sys.argv[1], "w"), ensure_ascii=False, indent=1)
    print(len(entries()), "entries (all HELD)")


===== FILE: experiments/r9/next/iv_table.py =====
#!/usr/bin/env python3
"""Table of intervened panel readouts against one reference system (pure reading of token exports; CPU).

Every system was generated on the SAME panel rows, prompts, seed and guidance and scored by one scorer, so systems are
compared token by token. Inventory: the tokens of the pair that the probe scored on the REAL recordings in the
reference system's export, restricted to those every other export also holds as a reference token with the same
member. Unit of resampling: the SPEAKER (cluster bootstrap, same draws for every statistic of a member).

Per system and member (marked, plain), all on the inventory:
  rate          share judged marked among the tokens the probe scored for the system
  scored        scored / inventory; `unread` = inventory tokens with no system score (a destroyed token is unread or
                "not marked": the rate alone cannot tell them from a plain twin, so both are printed)
  bounds        the rate with every unread token counted as not marked, and as marked
  vs reference  paired difference of the rate on the tokens both systems scored, with its interval, and the change
                of the unread count

The rate is "judged marked at the expected position" under the intervention: modifier detection, not consonant
identity (ledger NDR-02, NFR-14). An interval containing zero is not evidence of equivalence.
usage: iv_table.py PANEL.jsonl OUT.json PAIR REFERENCE=TOKENS.jsonl NAME=TOKENS.jsonl [...]"""
import importlib.util
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

_spec = importlib.util.spec_from_file_location("xz2_contrasts", Path(__file__).resolve().parents[1] / "acq" / "xz" / "xz2_contrasts.py")
X = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(X)


def load(path, pair):
    """-> (reference inventory {(filename, j): member}, system scores {(filename, j): float}); as xz2_contrasts.load,
    for a named export file."""
    marked, plain = pair.split("|")
    msyms, psyms = {marked, marked + "ː"}, {plain, plain + "ː"}
    inv, got = {}, {}
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        t = json.loads(line)
        if t.get("rec") != "token" or t.get("status") != "ok" or pair not in (t.get("scores") or {}):
            continue
        key, sym = (t["filename"], t["j"]), str(t["sym"])
        if sym not in msyms | psyms:
            continue
        sc = float(t["scores"][pair])
        if sc != sc:
            raise ValueError(f"{path}: NaN score for {key}")
        if t.get("role") == "reference":
            inv[key] = "marked" if sym in msyms else "plain"
        elif key in got:
            raise ValueError(f"{path}: two system records for token {key}")
        else:
            got[key] = sc
    return inv, got


def table(systems, inv, speaker, reference):
    """systems: {name: {key: score}}; inv: {key: member}; speaker: {filename: speaker}."""
    out = {"reference": reference, "members": {}}
    for member in ("marked", "plain"):
        keys = [k for k, v in inv.items() if v == member and k[0] in speaker]
        by_spk = defaultdict(list)
        for k in keys:
            by_spk[speaker[k[0]]].append(k)
        block = {"inventory": len(keys), "speakers": len(by_spk), "systems": {}}
        out["members"][member] = block
        if not keys:
            continue
        draws = X.resamples(by_spk, f"iv|{member}")
        ref = systems[reference]
        for name, got in systems.items():
            scored = [k for k in keys if k in got]
            r = X.rate(keys, got)
            row = {"rate": None if r is None else round(r, 4), "ci95": X.ci(X.boot(draws, lambda ks, g=got: X.rate(ks, g))),
                   "scored": len(scored), "unread": len(keys) - len(scored),
                   "rate_if_unread_not_marked": round(X.rate(keys, got, False), 4), "rate_if_unread_marked": round(X.rate(keys, got, True), 4)}
            if name != reference:
                common = [k for k in keys if k in got and k in ref]
                cset = set(common)

                def d(ks, g=got, c=cset):
                    ks = [k for k in ks if k in c]
                    return None if not ks else X.rate(ks, g) - X.rate(ks, ref)
                row["vs_reference"] = {"common_tokens": len(common), "diff": None if not common else round(d(common), 4), "ci95": X.ci(X.boot(draws, d)),
                                       "unread_change": row["unread"] - (len(keys) - sum(k in ref for k in keys))}
            block["systems"][name] = row
    return out


def main(argv):
    if len(argv) < 5:
        print(__doc__, file=sys.stderr); return 2
    panel, out_p, pair = argv[:3]
    if os.path.exists(out_p):
        print(f"{out_p} exists", file=sys.stderr); return 6
    speaker = {r["filename"]: r["speaker"] for r in (json.loads(x) for x in open(panel, encoding="utf-8") if x.strip())}
    systems, inv, order = {}, None, []
    for spec in argv[3:]:
        name, path = spec.split("=", 1)
        if name in systems:
            print(f"system {name} given twice", file=sys.stderr); return 2
        i, got = load(path, pair)
        inv = i if inv is None else {k: v for k, v in inv.items() if i.get(k) == v}
        systems[name] = got; order.append(name)
    res = {"schema": "upb-iv-table/1", "pair": pair, "panel": panel, "draws": X.DRAWS, "unit": "speaker",
           "reading": "judged marked at the expected position under the intervention; not consonant identity", **table(systems, inv, speaker, order[0])}
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    for member, b in res["members"].items():
        print(f"\n== {pair} {member}: {b['inventory']} tokens, {b['speakers']} speakers")
        for name, r in b["systems"].items():
            v = r.get("vs_reference")
            print(f"  {name:34} rate {X.fmt(r['rate'])} {r['ci95']}  scored {r['scored']}/{b['inventory']} unread {r['unread']}  bounds [{r['rate_if_unread_not_marked']:.3f}, {r['rate_if_unread_marked']:.3f}]"
                  + (f"  vs {res['reference']}: {X.fmt(v['diff'])} {v['ci95']} (n {v['common_tokens']}, unread {v['unread_change']:+d})" if v else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))


===== FILE: experiments/r9/acq/xz/xz2_contrasts.py =====
#!/usr/bin/env python3
"""Direct matched contrasts on the replacement held-out panel (pure reading of the token exports; CPU).

Every system was generated on the SAME panel rows with the same prompts, seed and guidance and scored by one scorer,
so systems are compared token by token. Unit of resampling: the SPEAKER (cluster bootstrap, 4,000 draws, fixed seed).
Inventory: the tokens of the pair that the probe scored on the REAL recordings (a token the probe cannot score on
real speech is in no rate). A token of the inventory that a system's export does not score (flagged, unlocated, file
abstained) is `missing`: rates are given on scored tokens, with coverage, and with the conservative bound (missing
marked token = miss; missing plain token = false alarm).

Reported per subset of rows (all; rows outside the standard readout's 200; those whose speaker is not in the 200):
  absolute     recall on the marked member, false alarm on the plain twin, for every system
  parent       held-out arm minus parent and seen arm minus parent, per encoder (paired)
  recovered    (held-out - parent) / (seen - parent) per encoder: the fraction of the supervised gain obtained without
               the target segment; CI from the same resamples; undefined draws (denominator <= 0.05) are counted
  direct       held-out arm of encoder A minus held-out arm of encoder B (paired), and the difference of their
               parent-relative gains (the parents differ)
usage: xz2_contrasts.py PANEL.jsonl KAB_EVAL.jsonl OUT.json PAIR ENCODER=PARENT_DIR,SEEN_DIR,HELDOUT_DIR [...]"""
import hashlib
import json
import random
import sys
from collections import defaultdict

DRAWS, SEED = 4000, 20261211


def load(d, pair):
    """-> (reference inventory {(file, j): member}, system judgments {(file, j): bool})"""
    marked, plain = pair.split("|")
    msyms, psyms = {marked, marked + "ː"}, {plain, plain + "ː"}
    inv, got, other = {}, {}, set()
    for line in open(f"{d}/kab_tokens.jsonl", encoding="utf-8"):
        if not line.strip():
            continue
        t = json.loads(line)
        if t.get("rec") != "token" or t.get("status") != "ok" or pair not in (t.get("scores") or {}):
            continue
        key = (t["filename"], t["j"])
        sym = str(t["sym"])
        if sym not in msyms | psyms:
            other.add(sym)                              # a symbol outside the pair's two members (and their geminates): never pooled
            continue
        sc = float(t["scores"][pair])
        if sc != sc:
            raise ValueError(f"{d}: NaN score for {key}")
        if t.get("role") == "reference":
            inv[key] = "marked" if sym in msyms else "plain"
        else:
            if key in got:
                raise ValueError(f"{d}: two system records for token {key}")
            got[key] = sc
    if other:
        print(f"NOTE {d}: symbols outside the pair left out: {sorted(other)}", file=sys.stderr)
    return inv, got


def ci(vals):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return None

    def q(p):                                            # linear interpolation
        x = p * (len(vals) - 1); i = int(x); j = min(i + 1, len(vals) - 1)
        return vals[i] + (vals[j] - vals[i]) * (x - i)
    return [round(q(0.025), 3), round(q(0.975), 3)]


def rate(keys, got, missing_as=None):
    xs = [(got[k] > 0) if k in got else missing_as for k in keys]
    xs = [x for x in xs if x is not None]
    return (sum(xs) / len(xs)) if xs else None


def resamples(spk_keys, tag):
    """ONE list of speaker resamples per (subset, member), seeded by its own name: every statistic of the subset reads
    the same draws, and adding a system or changing the argument order changes no interval."""
    spk = sorted(spk_keys)
    rng = random.Random(f"{SEED}|{tag}|{len(spk)}")
    return [[k for s in (rng.choice(spk) for _ in spk) for k in spk_keys[s]] for _ in range(DRAWS)]


def boot(draws, fn):
    return [fn(keys) for keys in draws]


def auc(keys_marked, keys_plain, got):
    """Threshold-free separation of the two members by the probe score (Mann-Whitney); None without both."""
    a, b = [got[k] for k in keys_marked if k in got], [got[k] for k in keys_plain if k in got]
    if not a or not b:
        return None
    return sum((x > y) + 0.5 * (x == y) for x in a for y in b) / (len(a) * len(b))


def analyse(systems, inv, speaker, rows, pair, tag="all"):
    res = {"absolute": {}, "parent": {}, "recovered": {}, "direct": {}}
    keys = {m: [k for k, v in inv.items() if v == m and k[0] in rows] for m in ("marked", "plain")}
    by_spk = {m: defaultdict(list) for m in keys}
    for m in keys:
        for k in keys[m]:
            by_spk[m][speaker[k[0]]].append(k)
    res["inventory"] = {"marked_tokens": len(keys["marked"]), "plain_tokens": len(keys["plain"]), "rows": len({k[0] for m in keys for k in keys[m]}), "speakers": len(by_spk["marked"]),
                        "plain_speakers": len(by_spk["plain"])}
    if not keys["marked"] or not keys["plain"]:
        return res
    D = {m: resamples(by_spk[m], f"{tag}|{m}") for m in keys}
    allspk = defaultdict(list)
    for m in keys:
        for s_, ks in by_spk[m].items():
            allspk[s_] += ks
    DJ = resamples(allspk, f"{tag}|joint")                 # joint draws (both members) for recall - false alarm and the AUC
    mset = set(keys["marked"])
    disc = lambda ks, g: (lambda r, f: None if r is None or f is None else r - f)(rate([k for k in ks if k in mset and k in g], g), rate([k for k in ks if k not in mset and k in g], g))  # noqa: E731
    for name, got in systems.items():
        o = {}
        for m, label, worst in (("marked", "recall", False), ("plain", "false_alarm", True)):
            sc = [k for k in keys[m] if k in got]
            o[label] = {"rate": rate(sc, got), "ci95": ci(boot(D[m], lambda ks: rate([k for k in ks if k in got], got))), "scored": len(sc), "inventory": len(keys[m]),
                        "missing_conservative": rate(keys[m], got, worst)}
        both = keys["marked"] + keys["plain"]
        o["discrimination"] = {"recall_minus_fa": disc(both, got), "ci95": ci(boot(DJ, lambda ks: disc(ks, got))),
                               "auc": auc(keys["marked"], keys["plain"], got), "auc_ci95": ci(boot(DJ, lambda ks: auc([k for k in ks if k in mset], [k for k in ks if k not in mset], got)))}
        res["absolute"][name] = o

    def diff(a, b, m):
        ga, gb = systems[a], systems[b]
        common = lambda ks: [k for k in ks if k in ga and k in gb]                       # noqa: E731
        d = lambda ks: (lambda c: (rate(c, ga) - rate(c, gb)) if c else None)(common(ks))  # noqa: E731
        ks = keys[m]                                                                      # two-sided bounds: every missing token of A at its worst and of B at its best, and the reverse
        bounds = [rate(ks, ga, False) - rate(ks, gb, True), rate(ks, ga, True) - rate(ks, gb, False)] if ks else None
        dr = boot(D[m], d)
        return {"diff": d(ks), "ci95": ci(dr), "undefined_draws": sum(x is None for x in dr), "common_tokens": len(common(ks)), "missing_first": sum(k not in ga for k in ks),
                "missing_second": sum(k not in gb for k in ks), "missing_bounds": bounds}
    encs = sorted({n.split(":")[0] for n in systems})
    for e in encs:
        pe, a4, xz = f"{e}:parent", f"{e}:seen", f"{e}:heldout"
        res["parent"][e] = {"heldout_minus_parent": {"recall": diff(xz, pe, "marked"), "false_alarm": diff(xz, pe, "plain")},
                            "seen_minus_parent": {"recall": diff(a4, pe, "marked"), "false_alarm": diff(a4, pe, "plain")},
                            "heldout_minus_seen": {"recall": diff(xz, a4, "marked"), "false_alarm": diff(xz, a4, "plain")}}
        g = {n: systems[n] for n in (pe, a4, xz)}

        def frac(ks):
            c = [k for k in ks if all(k in g[n] for n in g)]
            if not c:
                return None
            den = rate(c, g[a4]) - rate(c, g[pe])
            return (rate(c, g[xz]) - rate(c, g[pe])) / den if den > 0.05 else None
        draws = boot(D["marked"], frac)
        res["recovered"][e] = {"fraction": frac(keys["marked"]), "ci95": ci(draws), "undefined_draws": sum(d is None for d in draws),
                               "common_tokens": len([k for k in keys["marked"] if all(k in g[n] for n in g)])}
    for i, a in enumerate(encs):
        for b in encs[i + 1:]:
            xa, xb, pa, pb = (systems[f"{a}:heldout"], systems[f"{b}:heldout"], systems[f"{a}:parent"], systems[f"{b}:parent"])

            def did(ks, m="marked"):
                c = [k for k in ks if k in xa and k in xb and k in pa and k in pb]
                return ((rate(c, xa) - rate(c, pa)) - (rate(c, xb) - rate(c, pb))) if c else None
            res["direct"][f"{a} - {b}"] = {"heldout_recall": diff(f"{a}:heldout", f"{b}:heldout", "marked"), "heldout_false_alarm": diff(f"{a}:heldout", f"{b}:heldout", "plain"),
                                           "seen_recall": diff(f"{a}:seen", f"{b}:seen", "marked"),
                                           "parent_relative_gain_difference": {"diff": did(keys["marked"]), "ci95": ci(boot(D["marked"], did))},
                                           "heldout_discrimination": (lambda dd: {"diff": dd(keys["marked"] + keys["plain"]), "ci95": ci(boot(DJ, dd))})(
                                               lambda ks: (lambda x, y: None if x is None or y is None else x - y)(disc(ks, xa), disc(ks, xb)))}
    return res


def fmt(x):
    return "   n/a" if x is None else f"{x:+.3f}" if isinstance(x, float) else str(x)


def main(argv):
    panel, kab_eval, out, pair = argv[:4]          # kab_eval: the manifest, or a standard readout's kab/results.json (its recorded rows are then used)
    rows = [json.loads(x) for x in open(panel, encoding="utf-8") if x.strip()]
    speaker = {r["filename"]: r["speaker"] for r in rows}
    if kab_eval.endswith("results.json"):
        std = json.load(open(kab_eval, encoding="utf-8"))["records"]
    else:
        allrows = [json.loads(x) for x in open(kab_eval, encoding="utf-8") if x.strip()]
        std = sorted(allrows, key=lambda r: hashlib.sha256(str(r["filename"]).encode()).hexdigest())[:200]
    std_files, std_spk = {r["filename"] for r in std}, {r["speaker"] for r in std}
    marked = pair.split("|")[0]
    emph = lambda ipa: "ˤ" in str(ipa).replace(marked, "")                                  # noqa: E731  another pharyngealised segment than the target
    subsets = {"all": set(speaker), "outside_standard_200": {f for f in speaker if f not in std_files},
               "outside_standard_200_and_new_speaker": {f for f in speaker if f not in std_files and speaker[f] not in std_spk},
               "no_other_emphatic_in_sentence": {r["filename"] for r in rows if not emph(r["ipa"])},
               "prompt_without_any_emphatic": {r["filename"] for r in rows if "ˤ" not in str(r.get("prompt_ipa", "ˤ"))}}
    systems, inv, dropped = {}, None, {}
    for spec in argv[4:]:
        enc, dirs = spec.split("=", 1)
        for role, d in zip(("parent", "seen", "heldout"), dirs.split(",")):
            i, got = load(d, pair)
            if inv is not None and i != inv:
                print(f"NOTE: the reference inventory of {enc}:{role} differs from the first system's ({len(i)} vs {len(inv)} tokens): the common part is used", file=sys.stderr)
                dropped[f"{enc}:{role}"] = sorted(str(k) for k in set(inv) ^ set(i))[:50]
                inv = {k: v for k, v in inv.items() if i.get(k) == v}
            elif inv is None:
                inv = i
            systems[f"{enc}:{role}"] = got
    res = {"schema": "upb-xz2-contrasts/2", "pair": pair, "draws": DRAWS, "unit": "speaker", "reference_inventory_differences": dropped, "subsets": {}}
    for name, sub in subsets.items():
        r = res["subsets"][name] = analyse(systems, inv, speaker, sub, pair, name)
        print(f"\n===== {name}: {r['inventory']}")
        if not r["absolute"]:
            continue
        for s, o in r["absolute"].items():
            rc, fa = o["recall"], o["false_alarm"]
            print(f"  {s:18} recall {fmt(rc['rate'])} {rc['ci95']} scored {rc['scored']}/{rc['inventory']} (missing = miss: {fmt(rc['missing_conservative'])})   "
                  f"twin FA {fmt(fa['rate'])} {fa['ci95']} scored {fa['scored']}/{fa['inventory']} (missing = FA: {fmt(fa['missing_conservative'])})   recall-FA {fmt(o['discrimination']['recall_minus_fa'])} {o['discrimination']['ci95']} AUC {fmt(o['discrimination']['auc'])} {o['discrimination']['auc_ci95']}")
        for e, o in r["parent"].items():
            for k, v in o.items():
                print(f"  {e:8} {k:22} recall {fmt(v['recall']['diff'])} {v['recall']['ci95']} (n {v['recall']['common_tokens']}; bounds with missing tokens {v['recall']['missing_bounds']})   "
                      f"FA {fmt(v['false_alarm']['diff'])} {v['false_alarm']['ci95']}")
            f = r["recovered"][e]
            print(f"  {e:8} fraction of the supervised gain recovered without the segment: {fmt(f['fraction'])} {f['ci95']} (undefined draws {f['undefined_draws']}/{DRAWS})")
        for k, v in r["direct"].items():
            print(f"  DIRECT {k:16} held-out recall {fmt(v['heldout_recall']['diff'])} {v['heldout_recall']['ci95']} (bounds with missing tokens {v['heldout_recall']['missing_bounds']})  "
                  f"held-out FA {fmt(v['heldout_false_alarm']['diff'])} {v['heldout_false_alarm']['ci95']}  seen recall {fmt(v['seen_recall']['diff'])} {v['seen_recall']['ci95']}  "
                  f"gain over own parent, difference {fmt(v['parent_relative_gain_difference']['diff'])} {v['parent_relative_gain_difference']['ci95']}  held-out (recall-FA) difference {fmt(v['heldout_discrimination']['diff'])} {v['heldout_discrimination']['ci95']}")
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))


===== FILE: experiments/r9/next/identity_extract.py =====
#!/usr/bin/env python3
"""Recogniser-side features for identity.py, from a probe token export and the audio it was made from. CPU, worker only
(loads the phone recogniser). NOT YET RUN: written off the worker on 2026-12-11; needs a smoke on real recordings.

For every file the export aligned, the recogniser runs once; for every probed token that the probe scored or tried to
score: the inter-spike window (identity.window, centres = middle of each phone's exported span), the maximum
posterior of every recogniser symbol in the window (every symbol whose maximum is at least `--floor`, default 0.001,
is written: a missing symbol is below the floor, so a class score read from the file is exact to the floor times the
class size, whatever the classes are), the maximum non-blank mass, the
op of the unconstrained greedy decoding at that phone (identity.align against the expected symbols, the pair members
as their shared symbol, exactly as the probe aligns them) and the local error around it.
usage: identity_extract.py TOKENS.jsonl AUDIO_ROOT OUT.jsonl [--condition original] [--floor 0.001] [--model NAME]
  --model NAME keeps only the files of that model: a probe export holds the real references AND a system, whose audio
  live in different directories (first run on a worker, 2026-12-11: half the files were "missing").
  AUDIO_ROOT/<file> must exist for every `file` of the export (generated wav directory, or a directory of links to
  the real / copy-synthesised recordings). Refuses to overwrite."""
from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

HOME = Path.home()
K = HOME / "fable-upb-staging/regression/kab_acq"


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__, file=sys.stderr)
        return 2
    tokens_p, root, out_p = argv[0], Path(argv[1]), argv[2]
    opts = {"--condition": "original", "--floor": "0.001", "--model": None}
    for i in range(3, len(argv), 2):
        if argv[i] not in opts or i + 1 >= len(argv):
            print(f"unknown option {argv[i]}", file=sys.stderr)
            return 2
        opts[argv[i]] = argv[i + 1]
    if os.path.exists(out_p):
        print(f"{out_p} exists", file=sys.stderr)
        return 6
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, str(K))
    import identity as idn
    import numpy as np
    import soundfile as sf
    import torch
    from kab_probe import to_ids
    from scipy.signal import resample_poly
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
    torch.set_grad_enabled(False)
    torch.set_num_threads(3)
    ctc = next(Path(d) for d in sorted(glob.glob(str(HOME / "upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*"))) if (Path(d) / "vocab.json").exists())
    vocab = json.loads((ctc / "vocab.json").read_text(encoding="utf-8"))
    blank = int(vocab.get("<pad>", 0))
    voc = {k: int(v) for k, v in vocab.items() if not k.startswith("<") and k != "|"}
    sym = {v: k for k, v in voc.items()}
    fx = Wav2Vec2FeatureExtractor.from_pretrained(ctc)
    model = Wav2Vec2ForCTC.from_pretrained(ctc).eval()

    files, spans, toks = {}, {}, {}
    for line in open(tokens_p, encoding="utf-8"):
        r = json.loads(line)
        key = (r.get("model"), r.get("role"), r.get("filename"), r.get("file"))
        if opts["--model"] is not None and key[0] != opts["--model"]:
            continue
        if r["rec"] == "file":
            files[key] = r
        elif r["rec"] == "spans":
            spans[key] = {int(j): v for j, v in r["spans"].items()}
        elif r["rec"] == "token":
            toks.setdefault(key, []).append(r)
    if not files:
        print(f"no file record{' of model ' + opts['--model'] if opts['--model'] else ''} in {tokens_p}", file=sys.stderr)
        return 4
    floor, n_out, missing = float(opts["--floor"]), 0, []
    with open(out_p + ".tmp", "w", encoding="utf-8") as f:
        for key, frec in files.items():
            base = {"model": key[0], "role": key[1], "filename": key[2], "file": key[3], "condition": opts["--condition"]}
            for t in toks.get(key, []):
                rec = {**base, "j": t["j"], "sym": t["sym"], "position": t.get("position"), "probe_status": t.get("status"), "scores": t.get("scores"),
                       "max_post": None, "decode_op": None, "decode_symbol": None, "word_error": None}
                t["_rec"] = rec
            path = root / key[3]
            if frec.get("status") == "ok" and key in spans and not path.exists():
                missing.append(str(key[3]))
            if frec.get("status") == "ok" and key in spans and path.exists():
                x, sr = sf.read(str(path), dtype="float32", always_2d=True)
                x = x.mean(1)
                if sr != 16000:
                    x = resample_poly(x, 16000, sr).astype("float32")
                post = torch.softmax(model(fx(x, sampling_rate=16000, return_tensors="pt").input_values).logits[0].float(), -1).numpy()
                phones = frec["phones"]
                ids, owner, _ = to_ids(phones, voc, neutral=True)
                centres = [None] * len(phones)
                for j, (lo, hi) in spans[key].items():
                    centres[j] = (lo + hi) // 2
                best, hyp = post.argmax(-1), []
                for a, b in zip(best, [-1] + list(best[:-1])):
                    if a != blank and a != b and int(a) in sym:
                        hyp.append(sym[int(a)])
                ref = [sym[i] for i in ids]
                ops = idn.align(ref, hyp)
                first = {}
                for pos, j in enumerate(owner):
                    first.setdefault(j, pos)
                for t in toks.get(key, []):
                    j, rec = t["j"], t["_rec"]
                    w = idn.window(centres, j, post.shape[0])
                    if w is not None:
                        seg = post[w[0]:w[1] + 1]
                        mx = seg.max(0)
                        order = [int(i) for i in np.argsort(-mx) if int(i) != blank and int(i) in sym and float(mx[int(i)]) >= floor]
                        rec["max_post"] = {sym[i]: round(float(mx[i]), 5) for i in order}
                        rec["max_post_floor"] = floor
                        rec["nonblank_max"] = round(float((1.0 - seg[:, blank]).max()), 5)
                        rec["window"] = [int(w[0]), int(w[1])]
                    if j in first:
                        rec["decode_op"], rec["decode_symbol"] = ops[first[j]]
                        rec["word_error"] = round(idn.local_error(ops, first[j]), 4)
            for t in toks.get(key, []):
                f.write(json.dumps(t["_rec"], ensure_ascii=False) + "\n")
                n_out += 1
        f.flush(); os.fsync(f.fileno())
    os.replace(out_p + ".tmp", out_p)
    print(json.dumps({"files": len(files), "tokens": n_out, "out": out_p, "aligned_files_without_audio": len(missing), "first_missing": missing[:3]}))
    return 4 if missing else 0                                # a wrong AUDIO_ROOT must not look like a finished extraction


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))


===== FILE: tests/test_iv_table.py =====
"""iv_table.py: rates under an intervention, coverage and paired differences on synthetic token exports (pure)."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("iv_table", ROOT / "experiments" / "r9" / "next" / "iv_table.py")
T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)
PAIR = "zˤ|z"


def export(path, system):
    """20 marked tokens and 10 plain ones on real speech; `system` gives the score of each token or None (unread)."""
    rows = []
    for i in range(30):
        sym = "zˤ" if i < 20 else "z"
        base = {"rec": "token", "filename": f"f{i}", "j": 0, "sym": sym, "status": "ok"}
        rows.append({**base, "model": "real_reference", "role": "reference", "scores": {PAIR: 5.0 if sym == "zˤ" else -5.0}})
        s = system(i, sym)
        rows.append({**base, "model": "S", "role": "x", **({"scores": {PAIR: s}} if s is not None else {"status": "flagged", "scores": {}})})
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def run(tmp_path, **systems):
    panel = tmp_path / "panel.jsonl"
    panel.write_text("".join(json.dumps({"filename": f"f{i}", "speaker": f"s{i % 15}"}) + "\n" for i in range(30)))
    args = []
    for name, fn in systems.items():
        export(tmp_path / f"{name}.jsonl", fn)
        args.append(f"{name}={tmp_path / (name + '.jsonl')}")
    out = tmp_path / "out.json"
    assert T.main([str(panel), str(out), PAIR] + args) == 0
    return json.loads(out.read_text())


def test_a_removal_that_unmarks_every_token_reads_as_the_full_drop_with_no_unread_token(tmp_path):
    r = run(tmp_path, untouched=lambda i, s: 3.0 if s == "zˤ" and i < 16 else -3.0, removed=lambda i, s: -3.0)
    m = r["members"]["marked"]
    assert r["reference"] == "untouched" and m["inventory"] == 20 and m["speakers"] == 15
    assert m["systems"]["untouched"]["rate"] == 0.8 and m["systems"]["removed"]["rate"] == 0.0
    v = m["systems"]["removed"]["vs_reference"]
    assert v["common_tokens"] == 20 and v["diff"] == -0.8 and v["ci95"][1] < 0 and v["unread_change"] == 0
    assert r["members"]["plain"]["systems"]["removed"]["rate"] == 0.0


def test_unread_tokens_are_counted_and_bound_the_rate_on_both_sides(tmp_path):
    """A destroyed token the probe cannot score is not a 'not marked' token: it is reported, and the bounds show it."""
    r = run(tmp_path, untouched=lambda i, s: 3.0, garbled=lambda i, s: None if i < 10 else 3.0)
    g = r["members"]["marked"]["systems"]["garbled"]
    assert g["scored"] == 10 and g["unread"] == 10 and g["rate"] == 1.0
    assert g["rate_if_unread_not_marked"] == 0.5 and g["rate_if_unread_marked"] == 1.0
    assert g["vs_reference"]["common_tokens"] == 10 and g["vs_reference"]["diff"] == 0.0 and g["vs_reference"]["unread_change"] == 10


def test_a_panel_with_only_plain_tokens_gives_the_plain_member_alone(tmp_path):
    panel = tmp_path / "panel.jsonl"
    panel.write_text("".join(json.dumps({"filename": f"f{i}", "speaker": f"s{i}"}) + "\n" for i in range(20, 30)))
    export(tmp_path / "a.jsonl", lambda i, s: -1.0)
    export(tmp_path / "b.jsonl", lambda i, s: 1.0 if i % 2 else -1.0)
    out = tmp_path / "o.json"
    assert T.main([str(panel), str(out), PAIR, f"null={tmp_path / 'a.jsonl'}", f"inject={tmp_path / 'b.jsonl'}"]) == 0
    r = json.loads(out.read_text())
    assert r["members"]["marked"]["inventory"] == 0 and r["members"]["plain"]["inventory"] == 10
    assert r["members"]["plain"]["systems"]["inject"]["vs_reference"]["diff"] == 0.5
    assert T.main([str(panel), str(out), PAIR, f"null={tmp_path / 'a.jsonl'}"]) in (2, 6)        # refuses to overwrite / too few systems


===== FILE: reviews/20261211_evening/READOUT.md =====
# Readout of the autonomous day queue of 2026-12-11 (read 20:10-20:40 UTC, both workers)

Sources: `results/w1/` (worker 1 `summaries/day_20261211/`), `results/w2/` (reuse tables produced tonight from
existing panel outputs), `results/budget_20261211T2012Z.json`. Nothing was re-run. Rates are "judged marked at the
expected position" by the pinned pair probe: modifier detection, NOT consonant identity (ledger NDR-02).
Intervals: 95 % bootstrap over speakers/sentences as written by the day tools; a paired difference is over common
tokens. Coverage was complete unless stated (missing-token bounds equal the point estimate).

## Queue and budget state
- Worker 1 lane `dgx1r9x`: 254 entries, 223 PASS, 13 FAILED, 18 HELD. Worker 2 lane `dgx2r9z`: 116 entries, 101 PASS,
  8 FAILED, 7 HELD. **No entry failed after 05:46 UTC**: every FAILED entry is one already recorded (R10p-XZ-*,
  R10n-C6ZA-* evaluations: OWN-39 / OWN-40; R10c-FLAT-A4K-TRAIN; R9-R3-RESUME-SMOKE-B). The HELD entries are the
  older superseded ones. Both queues ran to their end (last finish 15:14 UTC worker 1, 14:53 UTC worker 2).
- Budget guard, both lanes, prefix R10: **44.82 of 60 GPU-hours used, 15.18 remaining** (worker 1 23.87 h over 200
  entries, worker 2 20.45 h over 100, 0.5 h peer margin).
- Disk free: worker 1 226 GB, worker 2 414 GB (reserve 100 GB).

## 1. Held-out zˤ: replication over three acquisition seeds
Panel: 150 marked tokens (122 speakers), 24 plain-twin tokens (22 speakers); scored 150/150 and 24/24 in every arm
except the atomic seen arm (149/150, 23/24). Seeds 2 and 3 of each encoder continue the SAME parent as seed 1 (and,
for the shuffled arm, the same map): the three seeds measure acquisition noise, not parent-to-parent variance.

| arm (zˤ held out) | seed | recall | twin false alarm | recall − FA |
|---|---|---|---|---|
| hybrid | 1 | 0.727 [0.656, 0.795] | 0.042 [0.000, 0.136] | 0.685 [0.566, 0.780] |
| hybrid | 2 | 0.707 [0.634, 0.776] | 0.000 | 0.707 [0.633, 0.779] |
| hybrid | 3 | 0.813 [0.752, 0.872] | 0.083 [0.000, 0.227] | 0.730 [0.588, 0.840] |
| flat | 1 | 0.200 [0.140, 0.264] | 0.042 | 0.158 [0.033, 0.252] |
| flat | 2 | 0.087 [0.044, 0.138] | 0.000 | 0.087 [0.041, 0.138] |
| flat | 3 | 0.180 [0.124, 0.240] | 0.042 | 0.138 [0.032, 0.223] |
| shuffled (NDR-01) | 1 | 0.220 [0.155, 0.288] | 0.000 | 0.220 [0.154, 0.289] |
| shuffled (NDR-01) | 2 | 0.453 [0.370, 0.537] | 0.042 | 0.412 [0.300, 0.516] |
| shuffled (NDR-01) | 3 | 0.500 [0.421, 0.580] | 0.042 | 0.458 [0.336, 0.561] |
| atomic (`<unk>` row) | 1 | 0.420 [0.338, 0.503] | 0.042 | 0.378 [0.253, 0.483] |
| atomic, analogical row | 1 | 0.273 [0.203, 0.350] | 0.083 | 0.190 [0.042, 0.313] |

Seen arms (zˤ in training), recall / FA: hybrid 0.947 / 0.333, 0.840 / 0.042, 0.907 / 0.042; flat 0.767, 0.620,
0.873 (FA 0); shuffled 0.773, 0.793, 0.920; atomic 0.403 (FA 0). Parents: hybrid 0.253 / 0.208, flat 0.347 / 0.292,
shuffled 0.227 / 0.250, atomic 0.320 / 0.167 (recall − FA not different from zero in any parent).

Paired differences of held-out (recall − FA), same seed: hybrid − flat +0.527 [0.387, 0.669], +0.620
[0.535, 0.703], +0.592 [0.472, 0.691]; hybrid − shuffled +0.465 [0.339, 0.570], +0.295 [0.185, 0.412], +0.272
[0.141, 0.381]; hybrid − atomic (seed 1 atomic) +0.307 [0.146, 0.464], +0.328 [0.208, 0.471], +0.352
[0.220, 0.468]. Fraction of the supervised gain recovered without the segment: hybrid 0.68, 0.77, 0.86; flat
negative on all three seeds (held-out below the flat parent's recall).

Reading:
- **MEASURED, replicated over 3 acquisition seeds of one parent**: with zˤ absent from acquisition, the hybrid arm
  marks it at 0.71-0.81 with a twin false alarm of 0.00-0.08; flat stays at 0.09-0.20. The decision rule written
  before the results ("3 of 3 hybrid held-out seeds above flat and atomic") is met.
- **Shuffled arm, under NDR-01**: the map leaves every emphatic with its TRUE vector, so this arm is not a
  no-structure control for zˤ. Its held-out rate moves from 0.22 to 0.45-0.50 across seeds: acquisition noise in
  this arm is as large as its distance from flat, and no single-factor reading of hybrid − shuffled is licensed.
  What can be said: an arm whose emphatics keep true vectors on a deranged parent reaches an intermediate rate.
- **Atomic arm**: the plain `<unk>` row scores 0.42 on held-out zˤ, above its own SEEN arm (0.40) and above the
  analogical row (0.27). An untrained row cannot carry the segment; this is either probe behaviour on a degraded
  token or drift of the `<unk>` row during acquisition. No statement about an "atomic floor" before `unk_drift`
  (ledger NR5-04).
- Seed 1 of the hybrid SEEN arm has a twin false alarm of 0.33 (8 of 24), seeds 2-3 have 0.04: the seen arm's
  specificity is seed-dependent on 24 plain tokens.
- Not shown, unchanged: consonant identity, mechanism (necessity / sufficiency are tonight's interventions),
  parent-to-parent variance, absence of exposure in the base model.

## 2. Second held-out segment sˤ (one seed per encoder)
Panel: 57 marked tokens (53 speakers), 45 plain-twin tokens (24 speakers), all scored (flat parent 44/45 plain).

| arm | parent R / FA | seen R / FA | held-out R / FA | held-out recall − FA |
|---|---|---|---|---|
| hybrid | 0.140 / 0.133 | 0.684 / 0.133 | 0.509 [0.370, 0.648] / 0.044 | 0.464 [0.314, 0.604] |
| flat | 0.316 / 0.227 | 0.491 / 0.089 | 0.456 [0.333, 0.593] / 0.089 | 0.367 [0.202, 0.524] |
| shuffled (NDR-01) | 0.158 / 0.133 | 0.509 / 0.044 | 0.474 [0.345, 0.597] / 0.089 | 0.385 [0.233, 0.521] |

Paired held-out (recall − FA): hybrid − flat +0.097 [−0.063, 0.272]; hybrid − shuffled +0.080 [−0.147, 0.306].
Hybrid seen − flat seen recall +0.193 [0.036, 0.339].

Reading:
- The hybrid arm again marks a segment it never saw (0.51 against a parent at 0.14, false alarm 0.04).
- **The hybrid advantage over flat is NOT replicated on sˤ**: flat and shuffled reach about the same held-out rate.
  The interval contains zero and is wide (57 tokens): this is neither a difference nor an equivalence.
- By the rule written before the results, the composition claim does not generalise from this evidence: it stays
  "zˤ, one parent". The joint and uvular holdouts (XJH, XQH) gain priority.
- HYPOTHESIS for the asymmetry (not tested): when sˤ is held out, acquisition still contains zˤ (131 tokens), the
  nearest emphatic (same place and manner, voicing differs), and any encoder with a shared pharyngeal dimension can
  interpolate; when zˤ is held out, the only sibilant emphatic left is sˤ (42 tokens). The joint holdout
  (zˤ and ðˤ excluded) and the uvular holdout separate "nearest-neighbour interpolation" from "modifier applied to
  an unseen base".

## 3. Cross-voice reuse panels of the hybrid arms (worker 2; tables built tonight)
The day table tool listed only `FLAT-R10*` panels, so the two hybrid panels had been generated and scored but not
tabulated; `results/w2/reuse_HYBRID-*.txt` are produced by the same `reuse_table.py` on the existing outputs.
Hybrid zˤ-held-out arm: Kabyle text and voice q|k 0.63 / 0.00 (38:17 tokens), zˤ|z 0.73 / 0.06 (11:16); Kabyle text
under a host voice (host id) q|k 0.42, zˤ|z 0.91 / 0.19; frame caps rise from 5 to 17 of 100. Host text, edited
minus control twin: q|k +0.16 [0.03, 0.28] under the host voice and +0.33 [0.17, 0.50] under the Kabyle voice;
zˤ|z +0.10 [−0.10, 0.30] and +0.25 [0.06, 0.50].
Reading: **INCONCLUSIVE**, as for the flat arms (NDR-08): 11-38 tokens per cell, the probe's validity under a voice
change is not bounded on real speech, and the donor-voice cell must be read first. The pattern is the same as in the
flat arms (lower q under host voices); no statement on voice independence.

## 4. Stopping at threshold −3 (hybrid zˤ-held-out arm; exploratory)
Frame caps, served rule → threshold −3: Kabyle 8/200 → 2/200; host 34/168 → 12/168; Kabyle voice 0/89 → 0/89;
preservation 51/188 → 16/188. Of the 51 served caps on the preservation set, 35 now stop; no item is cut
(truncation check, 8 languages, all calibrated); mean phone-error change −0.001. Kabyle pair cells on common
sentences: q|k unchanged (0.764 / 0.000), ħ|h recall unchanged with one more twin false alarm (1 of 13), zˤ|z
−0.053 [−0.167, 0.000] (19 tokens), sˤ|s −0.111 [−0.333, 0.000] (9 tokens).
Reading: a lower threshold removes about two thirds of the caps without measured truncation; the emphatic cells are
too small to exclude a small recall cost. It is a decoding setting, not a repaired head: the D1-style refit remains
the candidate fix.

## 5. Listening laboratory and report
`R10r-LAB-GEN-hybrid-seen`, `-hybrid-parent`, `R10r-LAB-BUILD`: PASS; pack `listen_v1` rebuilt (52 cases, 416 cells:
350 with audio, 66 missing), served on the lab network. Token classes on the pack's cases: hybrid held-out marked
and flat not 81; both 24; neither 36; flat only 4. The report HTML was rebuilt by the day job with all eleven
systems of the zˤ panel and the three of the sˤ panel.

## Not available from the day queue
- No relational shuffled control (prepared, not run); no identity readout; no necessity / sufficiency table.
- Flat cross-voice reuse entries `R10n-REUSE-FLAT-*` remain HELD (superseded by the `R10p-REUSE-*` runs, PASS).


===== FILE: reviews/20261211_evening/VALIDATION.md =====
# First execution of the code of 2026-12-11 on a worker (evening of 2026-12-11)

Worker 1, staging `~/fable-upb-staging/gap_cycle_20261211` (one staging = one revision; failed stagings are kept
beside it as `gap_cycle_20261211.failed_rev*`). Evidence copied here: `validation_cpu/`, `validation_gpu/`, `prep/`.
Ledger findings HW-01 … HW-08. The ledger has no registered evidence id for these runs, so the findings they close
are PATCHED there, with what ran in the note.

## CPU validation (`run_validation_cpu.sh`, 18 steps)

| run | revision | result | what failed |
|---|---|---|---|
| 1 | `86ad941` | FAILED (11 of 18 steps) | two tensor tests contradicted guards added after they were written (HW-01); the compatibility check crashed on the hybrid and shuffled arms (HW-02); the shuffled parent was named by its path on the other worker, six steps (HW-03); the flat check's texts held no sˤ (HW-04); the identity extractor took the references' files too (HW-05) |
| 2 | `55f4de0` | FAILED (1 step) | identity extractor (HW-05) |
| 3 | `7e7b822` | **COMPLETE** | — |

None of the failures was in the intervention arithmetic. What run 3 establishes, on real checkpoints:
- 267 unit tests pass on the worker, the tensor suite included (null intervention bit-identical in three arms,
  locality at the front, component scales, refusals).
- The `upbn` sources beside the evaluator are the ones the training run recorded (three file hashes equal).
- Hybrid held-out checkpoint: null and non-selecting specifications bit-identical; the two identity specifications
  (factors 1, dose 0) change nothing on 34 selected tokens; each of the 19 active specifications selects tokens,
  changes the encoder output of the texts that hold them, stays finite and leaves unselected tokens' front
  bit-identical. Flat checkpoint: both flat specifications likewise.
- The shuffled parent's map equals the acquisition arm's, byte for byte. Audit on the Kabyle inventories: for zˤ|z the
  marked member keeps its true vector, the plain member has another segment's (z → ʁ): the minimal pair does not
  survive (NDR-01 as measured, `validation_cpu/shuffle_audit_*.json`).
- Derivation tools: a head with bias + 1 is written as given, every other entry of the checkpoint equal; the
  derived shuffled parent with the consistent map likewise.
- Identity extractor: 146 files, 738 tokens, none missing. Format and coverage only — identity is NOT calibrated.

## GPU smokes (queue entries `R10v-GAP-*`, 8 rows, hybrid held-out checkpoint; all PASS, content read)

| entry | result |
|---|---|
| BASE | pinned evaluator alone, contract checks PASS, 8 records |
| PARITY | null, front recomputed with factors 1, output site with dose 0: each **bit-identical** to BASE (audio hash, EOS traces, frames), 8 of 8 records |
| CAUSAL | seven interventions: the 4 recordings that hold zˤ change, the 4 that do not are bit-identical, in every one; checkpoint unchanged |
| EOSDUMP | head-silenced dump contains the served traces of 8 of 8 records and replays to the served stops (all 8 stopped before the cap) |

Limits, unchanged from the runbook: 8 rows; the flat arm, the gate and interaction operations and the language
override ran on CPU with real checkpoints, not on GPU; the quarantine path was not provoked on a real run.

## CPU preparation (`run_prep_cpu.sh`, 18 steps, COMPLETE)

- **Exposure (second audit)**: zˤ — parents' corpus 0 hits in 11,412 rows; kept donor rows 6 sequences `z ʕ` in 3
  rows of 8,894. Joint holdout {zˤ, ðˤ} — 24 `ð ʕ` and 2 `z ʕ` in 13 rows of 6,251. These are a plain consonant
  followed by the pharyngeal consonant, not another spelling of the emphatic (no ẓ / ḍ in those rows' orthography):
  a coarticulation limit shared by every arm. **q — 13 rows of the parents' corpus hold q: the uvular holdout is not
  a held-out segment for the parents and its stage (XQH) is not released** (HW-08). The base model's own
  pretraining data is not audited in any case.
- **Atomic `<unk>` row**: the 26 rows the atomic arm added for Kabyle start as copies of `<unk>` (cosine 0.996-0.999
  with it in the parent) and are still at 0.991-0.997 after 1,000 steps; `<unk>` itself moved 0.41 (three times the
  median move of the 229 shared rows). So in the atomic held-out arm zˤ is read through a row that is nearly the
  trained emphatics' rows: its 0.42 is "a generic new Kabyle segment", not a no-information floor, and the atomic
  SEEN arm (0.40) barely separates its rows in 1,000 steps.
- **Sizes on the hybrid held-out arm** (zˤ against z): core 3.51, gated modifier lane 5.28 (gate 0.88, scale 0.78),
  interaction term 0.05 on the marked segment: the lane's contribution is about 110 times the interaction term's.
  An untrained modifier (labialised) gives the same lane size (5.38): size alone says nothing about training.
- Plain-twin panel: 104 rows, 118 plain z tokens, 89 speakers, no emphatic in the sentence (51 prompts hold one).
- Relational shuffled maps (two seeds) and full maps (two seeds): COMPLETE, no identity unit, no token with a true
  vector; relational keeps the modifier lane true on every token. Unshared-modifier map and derived parent: COMPLETE.

## Released after this validation
Worker 1: canaries of the causal table and of the EOS dump, then the necessity / sufficiency chain. Worker 2: joint
holdout XJH through its ledger gate (the hybrid parent copied there and verified, HW-06).


===== FILE: reviews/20261211_evening/prep/map_relational_free.json.report.json =====
{
 "decomposed_keys": 113,
 "deranged_units": 75,
 "identity_keys": [],
 "identity_units": [],
 "inventories": [
  "/home/user/fable-upb-staging/gap_cycle_20261211/runs/PREP/inventory_parent.json",
  "/home/user/fable-upb-staging/gap_cycle_20261211/runs/PREP/inventory_kab_train.json",
  "/home/user/fable-upb-staging/gap_cycle_20261211/runs/PREP/inventory_kab_eval.json"
 ],
 "map_sha256": "b098e0742b63b1acee2bae93c9b6806259ee4ddec978f50e987091f821c52c21",
 "mode": "relational",
 "modifier_features_in_pretraining": {
  "mod_aspirated": {
   "mapped_tokens": 3752,
   "true_tokens": 3752
  },
  "mod_breathy": {
   "mapped_tokens": 102,
   "true_tokens": 102
  },
  "mod_centralized": {
   "mapped_tokens": 13380,
   "true_tokens": 13380
  },
  "mod_click_nasal": {
   "mapped_tokens": 109,
   "true_tokens": 109
  },
  "mod_dental_diacritic": {
   "mapped_tokens": 7,
   "true_tokens": 7
  },
  "mod_devoiced": {
   "mapped_tokens": 631,
   "true_tokens": 631
  },
  "mod_ejective": {
   "mapped_tokens": 73,
   "true_tokens": 73
  },
  "mod_long": {
   "mapped_tokens": 41058,
   "true_tokens": 41058
  },
  "mod_nasalized": {
   "mapped_tokens": 6992,
   "true_tokens": 6992
  },
  "mod_raised": {
   "mapped_tokens": 1078,
   "true_tokens": 1078
  },
  "mod_syllabic": {
   "mapped_tokens": 558,
   "true_tokens": 558
  },
  "mod_voiced_diacritic": {
   "mapped_tokens": 22,
   "true_tokens": 22
  },
  "tone_end_1": {
   "mapped_tokens": 14161,
   "true_tokens": 14161
  },
  "tone_end_5": {
   "mapped_tokens": 16470,
   "true_tokens": 16470
  },
  "tone_start_1": {
   "mapped_tokens": 14161,
   "true_tokens": 14161
  },
  "tone_start_5": {
   "mapped_tokens": 16470,
   "true_tokens": 16470
  }
 },
 "new_collisions": [],
 "pair_bases_core_distance": {
  "bases": [
   "r",
   "s",
   "t",
   "z",
   "ð"
  ],
  "mapped": 8.0,
  "stretch": 0.176,
  "true": 6.8
 },
 "pairs": [
  {
   "core_true_after": false,
   "image_marked": "ʋˤ",
   "image_plain": "ʋ",
   "marked": "zˤ",
   "marked_keeps_its_modifier": true,
   "plain": "z",
   "plain_free_of_it": true,
   "relation_kept": true,
   "same_core_after": true
  },
  {
   "core_true_after": false,
   "image_marked": "jˤ",
   "image_plain": "j",
   "marked": "sˤ",
   "marked_keeps_its_modifier": true,
   "plain": "s",
   "plain_free_of_it": true,
   "relation_kept": true,
   "same_core_after": true
  },
  {
   "core_true_after": false,
   "image_marked": "θˤ",
   "image_plain": "θ",
   "marked": "tˤ",
   "marked_keeps_its_modifier": true,
   "plain": "t",
   "plain_free_of_it": true,
   "relation_kept": true,
   "same_core_after": true
  },
  {
   "core_true_after": false,
   "image_marked": "qˤ",
   "image_plain": "q",
   "marked": "ðˤ",
   "marked_keeps_its_modifier": true,
   "plain": "ð",
   "plain_free_of_it": true,
   "relation_kept": true,
   "same_core_after": true
  },
  {
   "core_true_after": false,
   "image_marked": "ʝˤ",
   "image_plain": "ʝ",
   "marked": "rˤ",
   "marked_keeps_its_modifier": true,
   "plain": "r",
   "plain_free_of_it": true,
   "relation_kept": true,
   "same_core_after": true
  }
 ],
 "problems": [],
 "schema": "upb-shuffle-map/3",
 "seed_requested": 20261211,
 "seed_used": 20261211,
 "seeds_refused": [],
 "segments": 186,
 "segments_true_vector": [],
 "status": "COMPLETE",
 "stratified": true,
 "token_share_modifier_lane_true": 1.0,
 "token_share_true_core": 0.0,
 "token_share_true_vector": 0.0,
 "units_truth_does_not_distinguish": []
}

===== FILE: reviews/20261211_afternoon/TONIGHT_PLAN.md =====
# Evening of 2026-12-11: what to read, validate and run, in order

Written on the Mac, off the LAN, before any of today's worker results was read. Nothing below is queued, staged or
installed. Every queue entry mentioned is generated HELD (`experiments/r9/next/make_tonight_entries.py OUT_DIR`).
Budget: ceiling 60 GPU-hours, 33.8 consumed at 09:35 UTC; today's autonomous queue was estimated at about 15.5 h.
**If that estimate holds, about 10-11 h remain: read the budget guard first.** The core of this plan needs about 6.65 h. One GPU job per worker; no gate is
bypassed to keep a GPU busy.

## 0. First five minutes

1. Reload the ledger (`reviews/20261210_neon_r3_audit/AUDIT_LEDGER.md`, 346 findings after the third review round; the workers still hold the
   260-finding one). 2. `date -u` on each worker, both queues (`qstat`), `budget_guard.py`, disk (≥ 100 GB reserve).
3. Nothing else is started before part 1 is read.

## 1. Today's autonomous results (read, do not re-run)

| what | where | read with |
|---|---|---|
| Replication of the composition result: hybrid seen / held-out, seeds 2 and 3 (REPH); shuffled and flat controls (REPS) | `summaries/day_20261211/day_final.json`, `zx2_contrasts_all.*` | recall AND twin false alarm per seed, paired differences on common tokens, coverage and missing-token bounds; **the shuffled arms with `NDR01_SHUFFLED_CONTROL.md` open** (seeds 2 and 3 share one parent and one map: acquisition noise only) |
| Second held-out segment sˤ (XSH, XSF) | `sx2_contrasts_all.*` | 42 medial tokens: a same-neighbourhood replication, not generality (ledger NRA-06) |
| Analogical atomic control (0.27), atomic arms | `runs/XZ2/ATOM-*` | with `unk_drift` (part 3) before any sentence about the atomic floor (NR5-04) |
| Cross-voice reuse panels of the hybrid arms | `runs/REUSE/HYBRID-*` | donor cell first; a smaller gap from a worse donor cell is not independence; no verdict without probe drift and speaker similarity (NDR-08) |
| EOS at threshold −3 | `R10-HYBRID-XZ/eval_eosthr_m3` | caps, and truncation by `eos/truncation_check.py`; exploratory |
| Listening laboratory entries, reference retrieval | `R10r-LAB-*` | did they finish; pack `listen_v1` |

Decision after part 1 (recall − twin false alarm per seed, false alarm reported beside it; "above" = the paired
interval against the same seed's control excludes zero):
- **3 of 3 hybrid held-out seeds above flat and atomic** → parts 2-4 as written.
- **mixed** → report the variance; run part 2, 4a and 4a-bis only; hold the training stages for a decision.
- **not replicated** → the composition line stops; 4c (EOS) is independent and can still run.
- **sˤ holdout (XSH) fails while zˤ replicates** → the claim narrows to one segment; XJH / XQH gain priority.
- **the analogical atomic control reaches the hybrid level on a seed** → learned rows carry the offset: the hybrid
  advantage is not capacity to compose; read `unk_drift` before anything else.

## 2. Validation of the package completed this morning (unchanged: `../20261211_gap_cycle/VALIDATION_RUNBOOK.md`)

`stage.sh dgx` (now also copies the five new pure test files) → `run_validation_cpu.sh` → the four HELD smokes
`R10v-GAP-BASE / PARITY / CAUSAL / EOSDUMP` (0.85 GPU-h; the causal smoke now runs seven interventions and requires
every touched recording to change). Findings LIR-*, NFR-*, OWN-45, NP2-* move to VERIFIED only with these results.

## 3. Validation of what was written this afternoon (CPU only, after part 2's CPU step)

`run_prep_cpu.sh` on the worker (output `gap_cycle_20261211/runs/PREP`, about 20 CPU-minutes). It runs the new pure
tests there and produces the inputs of part 4. **Paths to confirm before running** (the script fails by name if one
is missing): the parents' training manifest (read from `W2-HYBRID/train/config.json`), the atomic parent and arm
checkpoints (`ATOMP`, `ATOMA`), the existing head-fit tool for part 4c.

| step | what a failure means |
|---|---|
| `unshared_map`, `unshared_parent` | no five unused modifiers, or a tensor differs in the derived parent: the UNSH stage cannot run |
| `map_relational_*`, `map_full_*` (two seeds each, real inventory) | REFUSED is a finding to read (which segments, which check), not a tool failure; the first inventory given is the pretraining corpus |
| `expo_zx`, `expo_zx_dx`, `expo_q` | hits in the PARENTS' corpus, or under another spelling / in the orthography anywhere, forbid a READY holdout |
| `panel_twin_z`, `panel_q` | too few rows or speakers: the holdout gate says INCONCLUSIVE |
| `mod_norms`, `unk_drift_raw` | reading aids: lane against interaction path size; drift of the atomic `<unk>` row |

Not validated by this step, by construction: the shell wrappers `run_iv_panel.sh`, `run_eos_dump.sh` (first GPU use
is their test: run ONE entry of each and read its directory before releasing the rest), `train_parent_map.py`
(only its pure parts are tested; its first use is a 20-step run with `--stop-at`), `eos_fit_adapter.py` with the
real fit tool.

## 4. New experiments (all HELD; release in this order; estimates as the budget guard counts them)

Order changed after the focused final review (`NEON_FOCUSED_FINAL.md`): necessity, then sufficiency, then the two
holdouts and the EOS dumps; the unshared-modifier stage is optional and last. Core: about 6.65 GPU-h with part 2.

### 4a. Necessity: minimal causal table — 0.9 h, worker 1, after `R10v-GAP-CAUSAL` passed
Six interventions on the hybrid zˤ-held-out arm, whole held-out panel: feature removed; the modifier's lane
contribution removed (feature still read by the interaction term); interaction term off; a norm-matched random
vector ADDED to the token with its modifier intact; the token's output vector replaced by plain z's; the
neighbours' output vectors replaced.
- **Necessity supported** when ALL hold: feature removal brings the marked rate to the plain twin's false-alarm
  level AND the unread rate does not rise (a destroyed token also scores "not marked"); the added random vector
  leaves the marked rate near the untouched arm's (the drop is not fragility to any perturbation of that size).
- **Where it sits** (reported, not a pass / fail): lane removal against interaction removal (feature removal wipes
  both); target against neighbours at the output (if replacing the neighbours also collapses the rate, context is
  co-necessary).
- **Refuted** (stop every training stage and every new parent): the marked rate stays well above the false-alarm
  level after feature removal — the segment is read from context, not from the modifier.
- Rates are "judged marked at the expected position" under the intervention; identity is NOT calibrated, so no
  statement about which consonant is produced. Minimal necessity does not license "composition": it licenses 4a-bis.

### 4a-bis. Sufficiency on the plain-z panel — 0.6 h, worker 1
Untouched panel through the launcher (null), the modifier injected on plain z, the same with the interaction term
off, a norm-matched random vector on plain z.
- **Supported**: injection raises the "judged marked" rate on plain z well above the untouched panel and above the
  random vector. **Not supported**: injection ≈ random vector ≈ untouched.
- With and without the interaction term: which path carries it (read with `mod_norms`).

### 4d. Holdouts that test something else — worker 2 trains, worker 1 reads the panels
- **XJH (1.35 h)**: zˤ and ðˤ held out together. Read recall AND z false alarm on the zˤ panel against the single
  holdout's three seeds (one seed here: inside their spread = no evidence of a drop). Scope: with ðˤ gone no VOICED
  OBSTRUENT emphatic is trained (sˤ, tˤ voiceless, rˤ a sonorant), so a drop means "needs a voiced-obstruent
  emphatic neighbour", which is wider than "interpolates from ðˤ".
- **XQH (1.75 h)**: q held out (uvular place and stop manner both trained elsewhere; no modifier involved). First
  the parent and the seen arm on the q panel: if the seen arm does not separate q from k there, INCONCLUSIVE; if the
  PARENT already realises q there, a held-out arm near the parent is not a floor. Then: held-out above the parent
  with a low k false alarm → the factorised core composes too; at the parent's level → what composes is the
  modifier lane only.
Both need their exposure audit (part 3). The trainer's exclusion strips length, so geminates of a held-out segment
are excluded with it (read in `acquire3.py`).

### 4c. EOS head refit — 1.2 h of dumps on worker 1 (after `R10v-GAP-EOSDUMP`), then CPU
Dumps of `R10-HYBRID-XZ` and `R10-FLAT-A4K` (Kabyle rows + preservation panel, up to 60 items per language, head
silenced). Items are split into fit / replay / confirm BY SPEAKER (`eos_fit_adapter.split_of`); labels by the D1
rule (needs the recogniser's alignments of the dumped audio: CPU); fit with the EXISTING tool through the adapter
(both dump directories in one call; L2 fixed at the D1 value before the run; first use is a dry run of the fit tool's
file format); offline screen on the replay split against the bias-only baseline.
- **Acceptance of the screen** (not of the fix): late + never falls by at least three quarters on the replay split,
  early + empty ≤ 2 % overall, and the refit beats the bias shift. Per language: ≤ 5 % early with at least 20 replay
  items, otherwise that language is INCONCLUSIVE.
- **Before a refitted head is called a fix**: free-running on the CONFIRM speakers only (a manifest of those rows,
  to be queued after the screen is read; about 0.6 h per arm): caps down by three quarters and better than the bias
  shift; `truncation_check.py` clean on Kabyle and on every preservation language with enough items; Kabyle recall
  and twin false alarm (the zˤ panel included) unchanged on paired common tokens; parent-language content preserved;
  every non-head tensor proved equal and the head used only with the weight set and guidance it was fitted for.
- **Failure reading**: no separation in the state → the cue is not in the backbone state after continuation:
  trimmed-target parents (RV-07) are the next question, not the head.

### 4b. OPTIONAL, LAST: unshared-modifier stage (UNSH) — 2.4 h
The pharyngeal modifier row is at its random initialisation in the hybrid PARENT too (the parents have no
emphatic) and zˤ is absent from the held-out arm's training, so no gradient reaches that row except through the
other emphatics: once 4a shows necessity, a floor here is nearly implied; and an untrained random row can garble
the token, which the pair probe cannot tell from a plain z. Release only if budget remains after everything above,
and then read it with the unread rate and against the hybrid arm's other emphatics. The relational parent is the
more informative use of the same hours.

### 4e. Overnight conditional branches (each needs an owner decision; none is in the generated entries)

| condition | branch | cost |
|---|---|---|
| 4a and 4a-bis support, budget extended | **relational parent** (`train_parent_map.py`; first a 20-step run with `--stop-at`, then `--check-only` on its first checkpoint) on worker 2, then seen + held-out arms; two maps before a relational result is read; the full parent only if the relational one is near the hybrid | 3.5 h + 2.2 h per map; full parent +5.5 h |
| the hybrid parent's 4,000-step checkpoint exists | held-out arm from it (0.6 h); if it reproduces the result, the three-way comparison at 4,000 steps | 0.6 h, then about 6 h |
| 4a shows the interaction term carrying or blocking the segment | acquisition with the interaction modules frozen, against the same seed (needs a trainer option: new revision) | 1.0 h |
| 4c's screen passes | derived checkpoints + free-running confirmation of two arms on the confirm speakers | 1.2 h |
| part 1's cross-voice cells still show a donor-host gap AND real host-condition recordings of the contrast exist | measure probe drift and speaker similarity first (CPU); only then a timbre-perturbed donor arm | CPU, then 1.5-2 h |

Generated entries: about 6.65 GPU-h core (with part 2), 1.5 h of later causal cells, 2.4 h optional.
If less remains: 2 → 4a → 4a-bis → 4c dumps → XJH → XQH.

## What is NOT to be claimed tonight, whatever the numbers

- That the realised held-out segment is a voiced alveolar fricative (identity not calibrated).
- That "features must be phonetically true" or the contrary (no relational parent exists).
- Equivalence or absence of an effect from an interval that contains zero.
- Cross-voice independence from a smaller donor-host gap.
- That any of this afternoon's tools is VERIFIED before its worker evidence exists.


===== END OF INPUT. Files inlined above, in order: experiments/r9/next/run_parent_map.sh; experiments/r9/v2/run_wave2_train.sh; experiments/r9/v2/run_train.sh; experiments/r9/next/train_parent_map.py; experiments/r9/next/make_relational_entries.py; experiments/r9/next/iv_table.py; experiments/r9/acq/xz/xz2_contrasts.py; experiments/r9/next/identity_extract.py; tests/test_iv_table.py; reviews/20261211_evening/READOUT.md; reviews/20261211_evening/VALIDATION.md; reviews/20261211_evening/prep/map_relational_free.json.report.json; reviews/20261211_afternoon/TONIGHT_PLAN.md =====
First line of your answer: state whether you can see this END OF INPUT marker and the file count (13).