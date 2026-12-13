#!/usr/bin/env bash
# One queue step of the cycle of 2026-12-12 (docs/NEXT_CYCLE.md, "Cycle NC1"), through the standalone launchers only.
# usage: run.sh STEP RESULT.json ARGS...
#   smoke   ARM PARENT [acquire3 options]        6-step bounded smoke of a recipe (no gate), then its weights are removed
#   train   ARM PARENT [acquire3 options]        gated training: a fresh gate of stage $UPB_GATE_STAGE (default NC1) from the installed ledger
#   read    ARM CHECKPOINT PANEL_NAME PANEL.jsonl [REV]   generation + probe scoring (REV: upbn revision of the evaluator
#                                                bundle; default = this commit, for arms trained from this checkout)
#   gen     ARM CHECKPOINT PANEL_NAME PANEL.jsonl [REV]   generation only (machine 2: scoring is done on machine 1)
#   score   ARM PANEL_NAME                       probe scoring of a generation directory already under ARM
#   retain  ARM                                  snapshot + removal of the full checkpoint, generated audio to FLAC
#   chimera ARM BACKBONE_CKPT ENCODER_CKPT       diagnostic file ARM/chimera.pt (experiments/r9/next/derive_chimera.py)
#   modscale ARM CKPT ROW SCALE                  diagnostic file ARM/chimera.pt with one modifier vector scaled
#   merge   ARM PARENT A_CKPT B_CKPT LAMBDA    diagnostic file ARM/chimera.pt = P + LAMBDA*((A-P)+(B-P)) (derive_merge.py)
#   preserve ARM CHECKPOINT [REV]                generation of the parent-language preservation panel (campaign's
#                                                panel_test8, 12 rows per language, seeds 11 and 29) into ARM/gen_pv
#   infer-parity ARM RELEASE_DIR EVAL_GEN_DIR    standalone loader (inference/upb_tts.py, PyPI pocket-tts under
#                                                $UPB_RUNTIME/infer-deps) against an evaluator generation; timing, memory, bfloat16
#   matched ARM ITEMS_GEN_DIR MIXED23_DIR G0_RELEASE_DIR RELEASE_DIR   the release candidate (standalone loader), Mixed23
#                                                and generation 0 on the same items, prompts and seeds (tools/release/matched_panel.py)
#   gen-lang ARM CHECKPOINT PANEL_NAME PANEL.jsonl LANGS [REV]   generation of a panel of the named languages (seeds 11 and 29) into ARM/gen_PANEL_NAME
#   cleanup ARM                                  remove the weight files under ARM (their names and sizes are recorded)
# Weights: the generation steps (read, gen, preserve, gen-lang) evaluate the RAW weights unless UPB_GEN_WEIGHTS=ema is
# set; an EMA generation goes into an arm directory of its own, named *-EMA (ARM names the output directory, the
# checkpoint is given by path), so raw and EMA files of one checkpoint never share a directory. Each side refuses
# the other: UPB_GEN_WEIGHTS=ema with another arm name, an arm named *-EMA without it, any other step with it.
# Everything is written under $UPB_RUNTIME/exp/nc1/ARM. RESULT.json gets status COMPLETE or FAILED.
set -uo pipefail
STEP=${1:?}; RES=${2:?}; shift 2
S=$(cd "$(dirname "$0")/../../standalone" && pwd)
. "$S/env.sh" || exit 2
X="$UPB_RUNTIME/exp/nc1"; mkdir -p "$X" "$(dirname "$RES")"; LOG="${RES%.json}.log"; CFG=2
R9ROOT=$(dirname "$(dirname "$UPB_LEDGER")")
step() {
  set -e
  [[ "${1:-}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || { echo "ARM must be a plain name (letters, digits, . _ -), got '${1:-}'" >&2; return 2; }
  W=(); WEXP=raw
  case "$STEP" in read|gen|preserve|gen-lang)
      if [[ "${UPB_GEN_WEIGHTS:-}" == ema && "$1" == *-EMA ]]; then W=(--weights ema); WEXP=ema
      elif [[ -n "${UPB_GEN_WEIGHTS:-}" || "$1" == *-[Ee][Mm][Aa] ]]; then echo "weights: UPB_GEN_WEIGHTS=ema and an arm named *-EMA go together (got '${UPB_GEN_WEIGHTS:-}', arm '$1')" >&2; return 2; fi ;;
    *) if [[ -n "${UPB_GEN_WEIGHTS:-}" ]]; then echo "UPB_GEN_WEIGHTS applies to the generation steps only, not to $STEP" >&2; return 2; fi ;;
  esac
  # the evaluator records the weights it used: a generation directory is accepted only with the expected record
  # (also one found already complete, which the read / gen steps do not generate again)
  recorded() { "$UPB_PY" -c "import json,sys; w=json.load(open(sys.argv[1]))['contract']['checkpoint'].get('weights'); sys.exit(0 if w==sys.argv[2] else 'weights: %s records %r, this step expects %r' % (sys.argv[1], w, sys.argv[2]))" "$1/results.json" "$WEXP"; }
  case "$STEP" in
    smoke)  ARM=$1; PARENT=$2; shift 2; D="$X/_smoke/$ARM.$(date -u +%Y%m%dT%H%M%SZ)"
            UPB_STAGE_ESTIMATE_H=0.05 bash "$S/run_train.sh" "$D" "$PARENT" "$@" --steps 6 --eval-every 3 --warmup 2 --max-donor-rows 200 --max-replay-rows 70
            test -s "$D/train/checkpoint_000006.pt"; "$UPB_PY" "$S/validation/cleanup.py" "$D" "$D/cleanup.json" ;;
    train)  ARM=$1; PARENT=$2; shift 2; D="$X/$ARM"; mkdir -p "$D"; STAGE=${UPB_GATE_STAGE:-NC1}; G="$D/gate_$STAGE.$(date -u +%Y%m%dT%H%M%SZ).json"
            "$UPB_PY" "$UPB_REPO/experiments/r9/v3/audit_ledger.py" gate "$UPB_LEDGER" "$STAGE" "$G" --evidence-root "$R9ROOT" ${UPB_GATE_WORKER:+--worker "$UPB_GATE_WORKER"} > /dev/null
            UPB_STAGE_ESTIMATE_H=${UPB_STAGE_ESTIMATE_H:-0.35} UPB_GATE_RESULT="$G" UPB_GATE_STAGE="$STAGE" bash "$S/run_train.sh" "$D" "$PARENT" "$@"
            "$UPB_PY" -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get('status')=='COMPLETE' else 1)" "$D/train/results.json" ;;
    read|gen) ARM=$1; CK=$2; PN=$3; PAN=$4; REV=${5:-$(upb_commit)}; D="$X/$ARM/gen_$PN"
            if [[ ! -s "$D/results.json" ]]; then [[ -e "$D" ]] && mv "$D" "$D.failed_$(date -u +%Y%m%dT%H%M%SZ)"
              UPB_STAGE_ESTIMATE_H=${UPB_STAGE_ESTIMATE_H:-0.2} UPB_EVAL_UPBN_REV=$REV bash "$S/run_generate.sh" "$D" "$CK" "$PAN" "$CFG" ${W[@]+"${W[@]}"}; fi
            recorded "$D"
            [[ "$STEP" == gen ]] || bash "$S/run_score.sh" "$D" "$ARM" "$CFG" ;;
    score)  ARM=$1; PN=$2; bash "$S/run_score.sh" "$X/$ARM/gen_$PN" "$ARM" "$CFG" ;;
    retain) ARM=$1; D="$X/$ARM"
            CUDA_VISIBLE_DEVICES="" "$UPB_PY" "$S/retain.py" "$D/train" "$UPB_RUNTIME/queues/standalone.json" "$UPB_CAMPAIGN_QUEUE" --remove-full
            for g in "$D"/gen_*; do      # finished generations only (a directory set aside as .failed_* keeps its files); an `if`, so the loop's status is not a skipped directory's
              if [[ -d "$g" && "$g" != *.failed_* && "$g" != *.partial_* && -s "$g/results.json" && ! -e "$g/flac_manifest.json" ]]; then "$UPB_PY" "$S/audio_to_flac.py" "$g" --remove-wav; fi
            done ;;
    chimera) ARM=$1; BB=$2; ENC=$3; mkdir -p "$X/$ARM"    # diagnostic: backbone of one arm, encoder of another (CPU)
            CUDA_VISIBLE_DEVICES="" nice -n 10 "$UPB_PY" "$UPB_REPO/experiments/r9/next/derive_chimera.py" "$BB" "$ENC" "$X/$ARM/chimera.pt" ;;
    modscale) ARM=$1; CK=$2; ROW=$3; SC=$4; mkdir -p "$X/$ARM"   # diagnostic: one modifier vector scaled (CPU)
            CUDA_VISIBLE_DEVICES="" nice -n 10 "$UPB_PY" "$UPB_REPO/experiments/r9/next/derive_modscale.py" "$CK" "$X/$ARM/chimera.pt" "$ROW" "$SC" ;;
    merge)  ARM=$1; P=$2; A=$3; B=$4; LAM=$5; mkdir -p "$X/$ARM"    # diagnostic weight merge of two arms of one parent (CPU)
            CUDA_VISIBLE_DEVICES="" nice -n 10 "$UPB_PY" "$UPB_REPO/experiments/r9/next/derive_merge.py" "$P" "$A" "$B" "$X/$ARM/chimera.pt" "$LAM" ;;
    preserve) ARM=$1; CK=$2; REV=${3:-$(upb_commit)}; D="$X/$ARM/gen_pv"; PAN="$UPB_STAGE/regression/upb_native_r9/panels/panel_test8.jsonl"
            echo "c1d64f18d8aa467136f327792eed9003918a483620f54eb8af8b0e417e0f3711  $PAN" | sha256sum -c --quiet
            UPB_STAGE_ESTIMATE_H=${UPB_STAGE_ESTIMATE_H:-0.15} UPB_EVAL_UPBN_REV=$REV bash "$S/run_generate.sh" "$D" "$CK" "$PAN" "$CFG" --languages= --per-language 12 --seed 29 --min-seconds 1.5 --max-seconds 14 ${W[@]+"${W[@]}"}; recorded "$D" ;;
    infer-parity) ARM=$1; REL=$2; GEN=$3; D="$X/$ARM"; mkdir -p "$D"; . "$UPB_REPO/standalone/guards.sh"
            UPB_STAGE_ESTIMATE_H=0.1 upb_guard_budget "$D/guards" || exit 4
            test -d "$UPB_RUNTIME/infer-deps/pocket_tts"; test ! -e "$D/parity.json"
            PYTHONPATH="$UPB_RUNTIME/infer-deps" "$UPB_PY" "$UPB_REPO/inference/parity_check.py" "$REL" "$UPB_FOUNDATION" "$GEN" "$D/parity.json" ;;
    matched) ARM=$1; ITEMS=$2; M23=$3; G0=$4; REL=$5; D="$X/$ARM"; mkdir -p "$D"; . "$UPB_REPO/standalone/guards.sh"
            UPB_STAGE_ESTIMATE_H=${UPB_STAGE_ESTIMATE_H:-0.4} upb_guard_budget "$D/guards" || exit 4
            PYTHONPATH="$UPB_RUNTIME/infer-deps" "$UPB_PY" "$UPB_REPO/tools/release/matched_panel.py" "$ITEMS" "$M23" "$G0" "$REL" "$UPB_FOUNDATION" "$D/gen" \
              --phoneme-root "$UPB_PHONEME_ROOT" --pocket-deps "$UPB_RUNTIME/infer-deps" ;;
    gen-lang) ARM=$1; CK=$2; PN=$3; PAN=$4; LANGS=$5; REV=${6:-$(upb_commit)}; D="$X/$ARM/gen_$PN"      # a panel of other languages (supervised track): generation only
            UPB_STAGE_ESTIMATE_H=${UPB_STAGE_ESTIMATE_H:-0.15} UPB_EVAL_UPBN_REV=$REV bash "$S/run_generate.sh" "$D" "$CK" "$PAN" "$CFG" --languages "$LANGS" --seed 29 --min-seconds 1.5 --max-seconds 14 ${W[@]+"${W[@]}"}; recorded "$D" ;;
    export-parity) ARM=$1; ANCHOR=$2; EXPORT=$3; PAN=$4; D="$X/$ARM"; mkdir -p "$D"   # the inference export must generate what the anchor's EMA generates
            head -n 12 "$PAN" > "$D/panel12.jsonl"
            UPB_STAGE_ESTIMATE_H=0.05 UPB_EVAL_UPBN_REV=16ceef2 bash "$S/run_generate.sh" "$D/gen_anchor_ema" "$ANCHOR" "$D/panel12.jsonl" "$CFG" --weights ema
            UPB_STAGE_ESTIMATE_H=0.05 UPB_EVAL_UPBN_REV=16ceef2 bash "$S/run_generate.sh" "$D/gen_export" "$EXPORT" "$D/panel12.jsonl" "$CFG"
            "$UPB_PY" "$S/validation/compare_audio.py" "$D/gen_export" "$D/gen_anchor_ema" "$D/parity.json" --require-identical ;;
    cleanup) ARM=$1; "$UPB_PY" "$S/validation/cleanup.py" "$X/$ARM" "$X/$ARM/cleanup.json" ;;
    *) echo "unknown step $STEP" >&2; return 2 ;;
  esac
}
( step "$@" ) > "$LOG" 2>&1; rc=$?
python3 - "$RES" "$rc" "$LOG" "$STEP" "$(upb_commit)" "$*" "${UPB_GEN_WEIGHTS:-}" <<'PY'
import json, sys
res, rc, log, step, commit, args, gw = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6], sys.argv[7]
json.dump({"status": "COMPLETE" if rc == 0 else "FAILED", "step": step, "args": args, "gen_weights_requested": gw or None, "rc": rc, "commit": commit, "log": log, "log_tail": open(log, errors="ignore").read()[-1500:]}, open(res, "w"), indent=1, ensure_ascii=False)
PY
exit $rc
