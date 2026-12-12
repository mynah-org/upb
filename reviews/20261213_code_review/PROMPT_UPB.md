You are an independent code reviewer (role: Neon, high effort). Find BUGS in the code below: wrong results, silent failure paths, off-by-one and denominator errors, race conditions, unsafe shell, fail-open guards, statistics that do not compute what their docstring says, tests that would pass with a wrong implementation. Do not praise; do not restate what the code does. For each finding give: severity (HIGH / MEDIUM / LOW), file and line or function, the concrete failing input or scenario, and the minimal fix. Separate findings you verified by reasoning through the code from suspicions. Finish with the three findings you would fix first. The code was written today and has run at most a few times.

CONTEXT: research tooling for a phoneme-conditioned TTS project. Shell launchers run on lab machines through a job queue; a budget guard and a ledger gate must fail closed. Scoring scripts decide scientific verdicts, so denominators and missing data matter.

=== FILE: experiments/nc1/run.sh ===
     1	#!/usr/bin/env bash
     2	# One queue step of the cycle of 2026-12-12 (docs/NEXT_CYCLE.md, "Cycle NC1"), through the standalone launchers only.
     3	# usage: run.sh STEP RESULT.json ARGS...
     4	#   smoke   ARM PARENT [acquire3 options]        6-step bounded smoke of a recipe (no gate), then its weights are removed
     5	#   train   ARM PARENT [acquire3 options]        gated training: a fresh gate of stage $UPB_GATE_STAGE (default NC1) from the installed ledger
     6	#   read    ARM CHECKPOINT PANEL_NAME PANEL.jsonl [REV]   generation + probe scoring (REV: upbn revision of the evaluator
     7	#                                                bundle; default = this commit, for arms trained from this checkout)
     8	#   gen     ARM CHECKPOINT PANEL_NAME PANEL.jsonl [REV]   generation only (machine 2: scoring is done on machine 1)
     9	#   score   ARM PANEL_NAME                       probe scoring of a generation directory already under ARM
    10	#   retain  ARM                                  snapshot + removal of the full checkpoint, generated audio to FLAC
    11	#   chimera ARM BACKBONE_CKPT ENCODER_CKPT       diagnostic file ARM/chimera.pt (experiments/r9/next/derive_chimera.py)
    12	#   modscale ARM CKPT ROW SCALE                  diagnostic file ARM/chimera.pt with one modifier vector scaled
    13	#   merge   ARM PARENT A_CKPT B_CKPT LAMBDA    diagnostic file ARM/chimera.pt = P + LAMBDA*((A-P)+(B-P)) (derive_merge.py)
    14	#   preserve ARM CHECKPOINT [REV]                generation of the parent-language preservation panel (campaign's
    15	#                                                panel_test8, 12 rows per language, seeds 11 and 29) into ARM/gen_pv
    16	#   infer-parity ARM RELEASE_DIR EVAL_GEN_DIR    standalone loader (inference/upb_tts.py, PyPI pocket-tts under
    17	#                                                $UPB_RUNTIME/infer-deps) against an evaluator generation; timing, memory, bfloat16
    18	#   matched ARM ITEMS_GEN_DIR MIXED23_DIR G0_RELEASE_DIR RELEASE_DIR   the release candidate (standalone loader), Mixed23
    19	#                                                and generation 0 on the same items, prompts and seeds (tools/release/matched_panel.py)
    20	#   gen-lang ARM CHECKPOINT PANEL_NAME PANEL.jsonl LANGS   generation of a panel of the named languages (seeds 11 and 29) into ARM/gen_PANEL_NAME
    21	#   cleanup ARM                                  remove the weight files under ARM (their names and sizes are recorded)
    22	# Everything is written under $UPB_RUNTIME/exp/nc1/ARM. RESULT.json gets status COMPLETE or FAILED.
    23	set -uo pipefail
    24	STEP=${1:?}; RES=${2:?}; shift 2
    25	S=$(cd "$(dirname "$0")/../../standalone" && pwd)
    26	. "$S/env.sh" || exit 2
    27	X="$UPB_RUNTIME/exp/nc1"; mkdir -p "$X" "$(dirname "$RES")"; LOG="${RES%.json}.log"; CFG=2
    28	R9ROOT=$(dirname "$(dirname "$UPB_LEDGER")")
    29	step() {
    30	  set -e
    31	  case "$STEP" in
    32	    smoke)  ARM=$1; PARENT=$2; shift 2; D="$X/_smoke/$ARM.$(date -u +%Y%m%dT%H%M%SZ)"
    33	            UPB_STAGE_ESTIMATE_H=0.05 bash "$S/run_train.sh" "$D" "$PARENT" "$@" --steps 6 --eval-every 3 --warmup 2 --max-donor-rows 200 --max-replay-rows 70
    34	            test -s "$D/train/checkpoint_000006.pt"; "$UPB_PY" "$S/validation/cleanup.py" "$D" "$D/cleanup.json" ;;
    35	    train)  ARM=$1; PARENT=$2; shift 2; D="$X/$ARM"; mkdir -p "$D"; STAGE=${UPB_GATE_STAGE:-NC1}; G="$D/gate_$STAGE.$(date -u +%Y%m%dT%H%M%SZ).json"
    36	            "$UPB_PY" "$UPB_REPO/experiments/r9/v3/audit_ledger.py" gate "$UPB_LEDGER" "$STAGE" "$G" --evidence-root "$R9ROOT" ${UPB_GATE_WORKER:+--worker "$UPB_GATE_WORKER"} > /dev/null
    37	            UPB_STAGE_ESTIMATE_H=${UPB_STAGE_ESTIMATE_H:-0.35} UPB_GATE_RESULT="$G" bash "$S/run_train.sh" "$D" "$PARENT" "$@"
    38	            "$UPB_PY" -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get('status')=='COMPLETE' else 1)" "$D/train/results.json" ;;
    39	    read|gen) ARM=$1; CK=$2; PN=$3; PAN=$4; REV=${5:-$(upb_commit)}; D="$X/$ARM/gen_$PN"
    40	            if [[ ! -s "$D/results.json" ]]; then [[ -e "$D" ]] && mv "$D" "$D.failed_$(date -u +%Y%m%dT%H%M%SZ)"
    41	              UPB_STAGE_ESTIMATE_H=${UPB_STAGE_ESTIMATE_H:-0.2} UPB_EVAL_UPBN_REV=$REV bash "$S/run_generate.sh" "$D" "$CK" "$PAN" "$CFG"; fi
    42	            [[ "$STEP" == gen ]] || bash "$S/run_score.sh" "$D" "$ARM" "$CFG" ;;
    43	    score)  ARM=$1; PN=$2; bash "$S/run_score.sh" "$X/$ARM/gen_$PN" "$ARM" "$CFG" ;;
    44	    retain) ARM=$1; D="$X/$ARM"
    45	            CUDA_VISIBLE_DEVICES="" "$UPB_PY" "$S/retain.py" "$D/train" "$UPB_RUNTIME/queues/standalone.json" "$UPB_CAMPAIGN_QUEUE" --remove-full
    46	            for g in "$D"/gen_*; do [[ -d "$g" && ! -e "$g/flac_manifest.json" ]] && "$UPB_PY" "$S/audio_to_flac.py" "$g" --remove-wav; done ;;
    47	    chimera) ARM=$1; BB=$2; ENC=$3; mkdir -p "$X/$ARM"    # diagnostic: backbone of one arm, encoder of another (CPU)
    48	            CUDA_VISIBLE_DEVICES="" nice -n 10 "$UPB_PY" "$UPB_REPO/experiments/r9/next/derive_chimera.py" "$BB" "$ENC" "$X/$ARM/chimera.pt" ;;
    49	    modscale) ARM=$1; CK=$2; ROW=$3; SC=$4; mkdir -p "$X/$ARM"   # diagnostic: one modifier vector scaled (CPU)
    50	            CUDA_VISIBLE_DEVICES="" nice -n 10 "$UPB_PY" "$UPB_REPO/experiments/r9/next/derive_modscale.py" "$CK" "$X/$ARM/chimera.pt" "$ROW" "$SC" ;;
    51	    merge)  ARM=$1; P=$2; A=$3; B=$4; LAM=$5; mkdir -p "$X/$ARM"    # diagnostic weight merge of two arms of one parent (CPU)
    52	            CUDA_VISIBLE_DEVICES="" nice -n 10 "$UPB_PY" "$UPB_REPO/experiments/r9/next/derive_merge.py" "$P" "$A" "$B" "$X/$ARM/chimera.pt" "$LAM" ;;
    53	    preserve) ARM=$1; CK=$2; REV=${3:-$(upb_commit)}; D="$X/$ARM/gen_pv"; PAN="$UPB_STAGE/regression/upb_native_r9/panels/panel_test8.jsonl"
    54	            echo "c1d64f18d8aa467136f327792eed9003918a483620f54eb8af8b0e417e0f3711  $PAN" | sha256sum -c --quiet
    55	            UPB_STAGE_ESTIMATE_H=${UPB_STAGE_ESTIMATE_H:-0.15} UPB_EVAL_UPBN_REV=$REV bash "$S/run_generate.sh" "$D" "$CK" "$PAN" "$CFG" --languages= --per-language 12 --seed 29 --min-seconds 1.5 --max-seconds 14 ;;
    56	    infer-parity) ARM=$1; REL=$2; GEN=$3; D="$X/$ARM"; mkdir -p "$D"; . "$UPB_REPO/standalone/guards.sh"
    57	            UPB_STAGE_ESTIMATE_H=0.1 upb_guard_budget "$D/guards" || exit 4
    58	            test -d "$UPB_RUNTIME/infer-deps/pocket_tts"; test ! -e "$D/parity.json"
    59	            PYTHONPATH="$UPB_RUNTIME/infer-deps" "$UPB_PY" "$UPB_REPO/inference/parity_check.py" "$REL" "$UPB_FOUNDATION" "$GEN" "$D/parity.json" ;;
    60	    matched) ARM=$1; ITEMS=$2; M23=$3; G0=$4; REL=$5; D="$X/$ARM"; mkdir -p "$D"; . "$UPB_REPO/standalone/guards.sh"
    61	            UPB_STAGE_ESTIMATE_H=${UPB_STAGE_ESTIMATE_H:-0.4} upb_guard_budget "$D/guards" || exit 4
    62	            PYTHONPATH="$UPB_RUNTIME/infer-deps" "$UPB_PY" "$UPB_REPO/tools/release/matched_panel.py" "$ITEMS" "$M23" "$G0" "$REL" "$UPB_FOUNDATION" "$D/gen" \
    63	              --phoneme-root "$UPB_PHONEME_ROOT" --pocket-deps "$UPB_RUNTIME/infer-deps" ;;
    64	    gen-lang) ARM=$1; CK=$2; PN=$3; PAN=$4; LANGS=$5; D="$X/$ARM/gen_$PN"      # a panel of other languages (supervised track): generation only
    65	            UPB_STAGE_ESTIMATE_H=${UPB_STAGE_ESTIMATE_H:-0.15} UPB_EVAL_UPBN_REV=$(upb_commit) bash "$S/run_generate.sh" "$D" "$CK" "$PAN" "$CFG" --languages "$LANGS" --seed 29 --min-seconds 1.5 --max-seconds 14 ;;
    66	    export-parity) ARM=$1; ANCHOR=$2; EXPORT=$3; PAN=$4; D="$X/$ARM"; mkdir -p "$D"   # the inference export must generate what the anchor's EMA generates
    67	            head -n 12 "$PAN" > "$D/panel12.jsonl"
    68	            UPB_STAGE_ESTIMATE_H=0.05 UPB_EVAL_UPBN_REV=16ceef2 bash "$S/run_generate.sh" "$D/gen_anchor_ema" "$ANCHOR" "$D/panel12.jsonl" "$CFG" --weights ema
    69	            UPB_STAGE_ESTIMATE_H=0.05 UPB_EVAL_UPBN_REV=16ceef2 bash "$S/run_generate.sh" "$D/gen_export" "$EXPORT" "$D/panel12.jsonl" "$CFG"
    70	            "$UPB_PY" "$S/validation/compare_audio.py" "$D/gen_export" "$D/gen_anchor_ema" "$D/parity.json" --require-identical ;;
    71	    cleanup) ARM=$1; "$UPB_PY" "$S/validation/cleanup.py" "$X/$ARM" "$X/$ARM/cleanup.json" ;;
    72	    *) echo "unknown step $STEP" >&2; return 2 ;;
    73	  esac
    74	}
    75	( step "$@" ) > "$LOG" 2>&1; rc=$?
    76	python3 - "$RES" "$rc" "$LOG" "$STEP" "$(upb_commit)" "$*" <<'PY'
    77	import json, sys
    78	res, rc, log, step, commit, args = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6]
    79	json.dump({"status": "COMPLETE" if rc == 0 else "FAILED", "step": step, "args": args, "rc": rc, "commit": commit, "log": log, "log_tail": open(log, errors="ignore").read()[-1500:]}, open(res, "w"), indent=1, ensure_ascii=False)
    80	PY
    81	exit $rc

=== FILE: experiments/nc1/analyze.sh ===
     1	#!/usr/bin/env bash
     2	# CPU analysis of cycle NC1 arms on machine 1 (scoring exists already for arms read there; arms generated on machine 2
     3	# are scored here first). For each ARM and panel: probe scoring if missing, recogniser decode at the probed tokens,
     4	# then the joint tables (greedy decode and calibrated rules) against the existing references.
     5	# usage: analyze.sh OUT_TAG ARM [ARM...]        (run inside tmux; CPU only)
     6	set -uo pipefail
     7	TAG=${1:?}; shift
     8	S=$(cd "$(dirname "$0")/../../standalone" && pwd); . "$S/env.sh" || exit 2
     9	X="$UPB_RUNTIME/exp/nc1"; N="$UPB_REPO/experiments/r9/next"; I="$HOME/fable-upb-staging/gap_cycle_20261211/runs/IDENTITY"; O="$X/tables"; mkdir -p "$O"
    10	# scoring and decoding of one generation; up to UPB_ANALYZE_JOBS (default 3) run side by side (each uses 6 threads:
    11	# one at a time left most of the machine idle and made a 12-generation analysis take over an hour)
    12	one() { local ARM=$1 PN=$2 G="$X/$1/gen_$2"
    13	  [[ -s "$G/results.json" ]] || return 0
    14	  [[ -s "${G}_tokens.jsonl" ]] || bash "$S/run_score.sh" "$G" "$ARM" 2 || { echo "scoring failed: $ARM $PN"; return 0; }
    15	  local W; W=$(dirname "$(find "$G" -name '*.wav' -o -name '*.flac' | head -1)")
    16	  [[ -s "$X/$ARM/id_$PN.jsonl" ]] || "$HOME/fable-upb-staging/cpu.sh" "$N/identity_extract.py" "${G}_tokens.jsonl" "$W" "$X/$ARM/id_$PN.jsonl" --condition generated --model "$ARM" > "$X/$ARM/id_$PN.log" 2>&1 || echo "decode failed: $ARM $PN"
    17	}
    18	for ARM in "$@"; do for PN in zx sx hx qx; do
    19	  while (( $(jobs -rp | wc -l) >= ${UPB_ANALYZE_JOBS:-3} )); do wait -n; done
    20	  one "$ARM" "$PN" &
    21	done; done
    22	wait
    23	T=$(date -u +%Y%m%dT%H%M%SZ)
    24	sys() { local pn=$1 out=""; shift; for ARM in "$@"; do [[ -s "$X/$ARM/id_$pn.jsonl" ]] && out="$out $ARM=$X/$ARM/id_$pn.jsonl"; done; echo "$out"; }
    25	echo "== zˤ panel: greedy joint"; python3 "$N/joint_table.py" "$O/${TAG}_zx_$T.json" 'zˤ|z,ħ|h|ħ,ðˤ|ð,tˤ|t' real=$I/real.jsonl parent=$I/gen_HYBRID-PE.jsonl seen-s1=$I/gen_HYBRID-A4K.jsonl $(sys zx "$@")
    26	echo "== zˤ panel: calibrated z, one against the rest"; python3 "$N/identity_calib.py" apply "$O/${TAG}_zx_cal_$T.json" "$X/calib2/z_rest.json" zˤ,z real=$I/real.jsonl parent=$I/gen_HYBRID-PE.jsonl seen-s1=$I/gen_HYBRID-A4K.jsonl $(sys zx "$@") --one-vs-rest
    27	echo "== sˤ panel: greedy joint"; python3 "$N/joint_table.py" "$O/${TAG}_sx_$T.json" 'sˤ|s,ħ|h|ħ' real=$I/sx_real.jsonl parent=$I/sx_HYBRID-PE.jsonl seen-s1=$I/sx_HYBRID-A4K.jsonl $(sys sx "$@")
    28	ls "$X/panels/hx_files.txt" > /dev/null 2>&1 || python3 -c "
    29	import json,sys
    30	for x in open(sys.argv[1], encoding='utf-8'):
    31	    if x.strip(): print(json.loads(x)['filename'])" "$X/panels/kab_hx.jsonl" > "$X/panels/hx_files.txt"
    32	echo "== ħ sub-panel: greedy joint (references restricted to the sub-panel's files)"; python3 "$N/joint_table.py" "$O/${TAG}_hx_$T.json" 'ħ|h|ħ,q|k|q,zˤ|z,ðˤ|ð' real=$I/qx_real.jsonl parent=$I/qx_HYBRID-PE.jsonl seen-s1=$I/qx_HYBRID-A4K.jsonl $(sys hx "$@") --only-files "$X/panels/hx_files.txt"
    33	echo "== ħ sub-panel: calibrated q, one against the rest"; python3 "$N/identity_calib.py" apply "$O/${TAG}_hx_qk_$T.json" "$X/calib2/q_rest.json" q,k real=$I/qx_real.jsonl parent=$I/qx_HYBRID-PE.jsonl seen-s1=$I/qx_HYBRID-A4K.jsonl $(sys hx "$@") --one-vs-rest --only-files "$X/panels/hx_files.txt"
    34	if [[ -n "$(sys qx "$@")" ]]; then      # the FULL q panel, for the arms that have it (plain k: 73 tokens; plain h: 31)
    35	  echo "== q panel (full): greedy joint"; python3 "$N/joint_table.py" "$O/${TAG}_qx_$T.json" 'q|k|q,ħ|h|ħ' real=$I/qx_real.jsonl parent=$I/qx_HYBRID-PE.jsonl seen-s1=$I/qx_HYBRID-A4K.jsonl $(sys qx "$@")
    36	  echo "== q panel (full): calibrated q, one against the rest"; python3 "$N/identity_calib.py" apply "$O/${TAG}_qx_qk_$T.json" "$X/calib2/q_rest.json" q,k real=$I/qx_real.jsonl parent=$I/qx_HYBRID-PE.jsonl seen-s1=$I/qx_HYBRID-A4K.jsonl $(sys qx "$@") --one-vs-rest
    37	fi
    38	echo "== frames at the cap / items, per generation"
    39	for ARM in "$@"; do for PN in zx sx hx qx; do R="$X/$ARM/gen_$PN/results.json"; [[ -s "$R" ]] && python3 - "$R" "$ARM" "$PN" <<'PY'
    40	import json, sys
    41	d = json.load(open(sys.argv[1])); rec = d.get("records") or []
    42	cap = [r for r in rec if r.get("hit_max_frames") or r.get("capped") or r.get("frames") == d.get("max_frames", 240)]
    43	print(f"{sys.argv[2]:16} {sys.argv[3]}: items {len(rec)} at the cap {len(cap)}  keys {sorted(rec[0].keys())[:14] if rec else None}")
    44	PY
    45	done; done
    46	date -u > "$O/${TAG}_DONE_$T"

=== FILE: experiments/nc1/collect.sh ===
     1	#!/usr/bin/env bash
     2	# Machine 1: fetch the finished generations of the arms made on machine 2 (ARM/gen_* with results.json), then run the
     3	# CPU analysis of every listed arm. usage: collect.sh OUT_TAG ARM [ARM...]   (run inside tmux)
     4	set -uo pipefail
     5	TAG=${1:?}; shift
     6	S=$(cd "$(dirname "$0")/../../standalone" && pwd); . "$S/env.sh" || exit 2
     7	X="$UPB_RUNTIME/exp/nc1"
     8	for ARM in "$@"; do
     9	  for PN in zx sx hx qx; do
    10	    [[ -s "$X/$ARM/gen_$PN/results.json" ]] && continue
    11	    if ssh -o BatchMode=yes "$UPB_PEER_SSH" "test -s ~/upb-runtime/exp/nc1/$ARM/gen_$PN/results.json" 2>/dev/null; then
    12	      mkdir -p "$X/$ARM"
    13	      ssh -o BatchMode=yes "$UPB_PEER_SSH" "cd ~/upb-runtime/exp/nc1/$ARM && tar cf - gen_$PN" | tar xf - -C "$X/$ARM" && echo "fetched $ARM gen_$PN"
    14	    fi
    15	  done
    16	done
    17	exec bash "$(dirname "$0")/analyze.sh" "$TAG" "$@"

=== FILE: experiments/nc1/preserve_score.sh ===
     1	#!/usr/bin/env bash
     2	# Machine 1, CPU: parent-language preservation of cycle arms. For each ARM: fetch ARM/gen_pv from the peer if it was
     3	# generated there, then the campaign's recognition stage unchanged (prepare_recognition_input.py + score_recognition.py,
     4	# read from the campaign tree, hashes recorded; device cpu), then one table: phone error rate per language beside the
     5	# real-speech floor and the generations at the frame cap. References: any "NAME=DIR" argument (a directory holding
     6	# recognition.json and recognition_input.json, e.g. the parent's campaign readout).
     7	# usage: preserve_score.sh ARM|NAME=DIR|NAME@GEN_DIR ...        (run inside tmux)
     8	set -uo pipefail
     9	S=$(cd "$(dirname "$0")/../../standalone" && pwd); . "$S/env.sh" || exit 2
    10	X="$UPB_RUNTIME/exp/nc1"; PREP="$UPB_STAGE/regression/upb_native/prepare_recognition_input.py"; SCORE="$UPB_STAGE/fable-experiments/bin/score_recognition.py"
    11	CTC=$(ls -d "$HOME"/upb-remote-evacuation-20261129/upb-remote/hf_models/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/* | head -1); test -d "$CTC" || exit 2
    12	DIRS=()
    13	for ARG in "$@"; do
    14	  if [[ "$ARG" == *=* ]]; then DIRS+=("$ARG"); continue; fi
    15	  if [[ "$ARG" == *@* ]]; then ARM=${ARG%%@*}; G=${ARG#*@}; O="$(dirname "$G")/${ARM}_preserve"      # NAME@GEN_DIR: any generation in the evaluator's layout
    16	  else ARM=$ARG; G="$X/$ARM/gen_pv"; O="$X/$ARM/preserve"; fi
    17	  if [[ "$ARG" != *@* && ! -s "$G/results.json" ]] && ssh -o BatchMode=yes "$UPB_PEER_SSH" "test -s ~/upb-runtime/exp/nc1/$ARM/gen_pv/results.json" 2>/dev/null; then
    18	    mkdir -p "$X/$ARM"; ssh -o BatchMode=yes "$UPB_PEER_SSH" "cd ~/upb-runtime/exp/nc1/$ARM && tar cf - gen_pv" | tar xf - -C "$X/$ARM" && echo "fetched $ARM gen_pv"
    19	  fi
    20	  [[ -s "$G/results.json" ]] || { echo "no preservation generation for $ARM"; continue; }
    21	  if [[ ! -s "$O/recognition.json" ]]; then
    22	    mkdir -p "$O"; sha256sum "$PREP" "$SCORE" "$G/results.json" > "$O/source_hashes.sha256"
    23	    "$HOME/fable-upb-staging/cpu.sh" "$PREP" "$G/results.json" "$O/recognition_input.json" > "$O/prepare.log" 2>&1
    24	    "$HOME/fable-upb-staging/cpu.sh" "$SCORE" --results "$O/recognition_input.json" --ctc-model-dir "$CTC" --out "$O/recognition.json" --device cpu --max-real-per 0.40 --reference-condition upb_true_cfg2 > "$O/recognition.log" 2>&1 || echo "recognition failed: $ARM"
    25	  fi
    26	  [[ -s "$O/recognition.json" ]] && DIRS+=("$ARM=$O")
    27	done
    28	python3 - "${DIRS[@]}" <<'PY'
    29	import json, sys
    30	rows = {}
    31	for a in sys.argv[1:]:
    32	    name, d = a.split("=", 1)
    33	    r = json.load(open(f"{d}/recognition.json")); inp = json.load(open(f"{d}/recognition_input.json"))["records"]
    34	    cap = {}
    35	    for x in inp:
    36	        c = cap.setdefault(x["language"], [0, 0]); c[1] += 1; c[0] += bool(x.get("hit_max_frames"))
    37	    per = {}
    38	    for key, v in r["by_condition_language"].items():
    39	        per[key.split("|")[-1]] = v.get("per")
    40	    rows[name] = (per, cap, {k: v.get("per") for k, v in r["real_speech_floor"].items()})
    41	langs = sorted({l for per, _, _ in rows.values() for l in per})
    42	print(f"{'':18}" + "".join(f"{l:>16}" for l in langs) + "   (phone error rate, generations at the cap / items)")
    43	floor = next(iter(rows.values()))[2]
    44	print(f"{'real floor':18}" + "".join(f"{floor.get(l, float('nan')):>16.3f}" for l in langs))
    45	for name, (per, cap, _) in rows.items():
    46	    print(f"{name:18}" + "".join(f"{(per.get(l) if per.get(l) is not None else float('nan')):>9.3f} {cap.get(l, [0, 0])[0]:>2}/{cap.get(l, [0, 0])[1]:<3}" for l in langs)
    47	          + f"   cap total {sum(c[0] for c in cap.values())}/{sum(c[1] for c in cap.values())}")
    48	PY

=== FILE: experiments/nc1/entries.py ===
     1	#!/usr/bin/env python3
     2	"""Queue entries of cycle NC1 (JSON on stdout; add with experiments/r9/qadd.py). Ids start with SA- (budget guard).
     3	usage: entries.py SPEC.json        SPEC: [{"id": "A-TRAIN", "step": "train", "args": [...], "depends": ["..."], "gpu_h": 0.35, "timeout_s": 5400}, ...]
     4	`depends` names ids of the same spec (prefixed here) or full ids of entries already in the queue (starting with SA-)."""
     5	import json
     6	import os
     7	import shlex
     8	import sys
     9	
    10	run = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run.sh")
    11	spec = json.load(open(sys.argv[1], encoding="utf-8"))
    12	tag = spec["tag"]
    13	out = []
    14	for s in spec["entries"]:
    15	    env = "".join(f"{k}={shlex.quote(str(v))} " for k, v in (s.get("env") or {}).items())     # e.g. {"UPB_GATE_STAGE": "R6P"}
    16	    e = {"id": f"SA-{tag}-{s['id']}", "command": env + (f"UPB_STAGE_ESTIMATE_H={s['gpu_h']} " if s.get("gpu_h") else "") + f"bash {run} {s['step']} {{run_dir}}/results.json " + " ".join(shlex.quote(str(a)) for a in s["args"]),
    17	         "result_file": "{run_dir}/results.json", "pass_statuses": ["COMPLETE"], "fail_statuses": ["FAILED"], "timeout_s": s.get("timeout_s", 5400), "status": "PENDING",
    18	         "hypothesis": s.get("hypothesis", spec.get("hypothesis", ""))}
    19	    if s.get("depends"):
    20	        e["depends"] = [d if d.startswith("SA-") else f"SA-{tag}-{d}" for d in s["depends"]]
    21	        e["allow_dependency_status"] = ["PASS"]
    22	    out.append(e)
    23	print(json.dumps(out, indent=1, ensure_ascii=False))

=== FILE: experiments/nc1/verdicts.py ===
     1	#!/usr/bin/env python3
     2	"""Verdicts of an acquisition / retention cycle from its joint tables, by rules given as data (pure Python).
     3	
     4	Why a tool: the verdicts of cycle NC1 were first worked out by hand from the tables. The rules below are the ones
     5	written before the readouts (docs/NEXT_CYCLE.md); encoding them makes three mistakes impossible:
     6	- a capability whose evaluator FAILED ITS OWN CONTROL (the arm that never saw it is not "absent") gets no verdict:
     7	  every statement about it is UNSUPPORTED (fail-closed), whatever its numbers look like;
     8	- a retention or acquisition verdict needs the JOINT count (marked AND identity); a table that holds only the
     9	  marking is INCONCLUSIVE, never a success;
    10	- a deleted or unread token is never counted as marked or identified: the counts are taken from the table's own
    11	  fields and must not exceed the tokens read.
    12	
    13	Tables are the JSON files written by experiments/r9/next/joint_table.py (systems -> contrast -> counts).
    14	Plan (JSON):
    15	  {"capabilities": {
    16	     "A": {"table": "zx", "contrast": "zˤ|z", "kind": "joint", "acquired_min": 100, "spread": 18,
    17	           "absent_arm": "B", "parent": "parent"},
    18	     "B": {"table": "hx", "contrast": "ħ|h|ħ", "kind": "margin", "acquired_min": 0.60, "absent_max": 0.40,
    19	           "control_arm": "A"}},
    20	   "arms": {"A": {"has": ["A"]}, "B": {"has": ["B"]}, "AB": {"has": ["A", "B"], "retains": "A"}, ...}}
    21	usage: verdicts.py PLAN.json OUT.json NAME=TABLE.json [NAME=TABLE.json ...]"""
    22	import json
    23	import sys
    24	
    25	UNSUPPORTED, INCONCLUSIVE = "UNSUPPORTED", "INCONCLUSIVE"
    26	
    27	
    28	def counts(table: dict, arm: str, contrast: str):
    29	    """The contrast's counts for one arm, or None. Refuses counts that cannot be right (pure)."""
    30	    row = ((table.get("systems") or {}).get(arm) or {}).get(contrast)
    31	    if row is None:
    32	        return None
    33	    n, scored = row.get("target_read"), row.get("target_scored")
    34	    for k in ("marked", "marked_and_identity"):
    35	        if row.get(k) is not None and scored is not None and row[k] > scored:
    36	            raise ValueError(f"{arm} {contrast}: {k} = {row[k]} exceeds the {scored} tokens the probe scored")
    37	    if row.get("decoded_identity") is not None and n is not None and row["decoded_identity"] > n:
    38	        raise ValueError(f"{arm} {contrast}: decoded_identity exceeds the tokens read")
    39	    if row.get("marked_and_identity") is not None and row.get("marked") is not None and row["marked_and_identity"] > row["marked"]:
    40	        raise ValueError(f"{arm} {contrast}: joint count above the marked count")
    41	    return row
    42	
    43	
    44	def margin(row: dict):
    45	    """Marked recall minus the twin's false-alarm rate, or None when either denominator is empty (pure)."""
    46	    if not row or not row.get("target_scored") or not row.get("twin_scored"):
    47	        return None
    48	    return row["marked"] / row["target_scored"] - row["twin_marked"] / row["twin_scored"]
    49	
    50	
    51	def evaluator_status(cap: dict, tables: dict) -> dict:
    52	    """Is the capability's measure usable? A 'margin' capability must show its control arm (never trained on it)
    53	    BELOW the absence ceiling; a 'joint' capability must have joint counts in the table for its absent arm."""
    54	    t = tables.get(cap["table"])
    55	    if t is None:
    56	        return {"status": UNSUPPORTED, "reason": f"table {cap['table']} not given"}
    57	    if cap["kind"] == "margin":
    58	        ctrl = cap.get("control_arm")
    59	        m = margin(counts(t, ctrl, cap["contrast"])) if ctrl else None
    60	        if m is None:
    61	            return {"status": UNSUPPORTED, "reason": "no control arm measured: the measure was never shown to read 'absent'"}
    62	        if m > cap["absent_max"]:
    63	            return {"status": UNSUPPORTED, "control_arm": ctrl, "control_margin": round(m, 4),
    64	                    "reason": f"the control arm, which never trained the capability, reads {m:.2f} (ceiling for 'absent': {cap['absent_max']})"}
    65	        return {"status": "SUPPORTED", "control_arm": ctrl, "control_margin": round(m, 4)}
    66	    row = counts(t, cap.get("absent_arm"), cap["contrast"]) if cap.get("absent_arm") else None
    67	    if row is None or row.get("marked_and_identity") is None:
    68	        return {"status": UNSUPPORTED, "reason": "no joint count for the arm that never trained the capability"}
    69	    return {"status": "SUPPORTED", "absent_arm": cap["absent_arm"], "absent_level": row["marked_and_identity"]}
    70	
    71	
    72	def value(cap: dict, row: dict):
    73	    if row is None:
    74	        return None
    75	    if cap["kind"] == "margin":
    76	        return margin(row)
    77	    return row.get("marked_and_identity")          # joint only: marking alone is not a value of this capability
    78	
    79	
    80	def judge(plan: dict, tables: dict) -> dict:
    81	    out = {"schema": "upb-cycle-verdicts/1", "evaluators": {}, "arms": {}}
    82	    for name, cap in plan["capabilities"].items():
    83	        out["evaluators"][name] = evaluator_status(cap, tables)
    84	    for arm, spec in plan["arms"].items():
    85	        res = {}
    86	        for name, cap in plan["capabilities"].items():
    87	            ev = out["evaluators"][name]
    88	            t = tables.get(cap["table"])
    89	            row = counts(t, arm, cap["contrast"]) if t else None
    90	            v = value(cap, row)
    91	            entry = {"value": None if v is None else round(v, 4)}
    92	            if row is not None and cap["kind"] == "joint":
    93	                entry["marked"] = row.get("marked")
    94	            if ev["status"] != "SUPPORTED":
    95	                entry["verdict"] = UNSUPPORTED
    96	            elif v is None:
    97	                entry["verdict"] = INCONCLUSIVE
    98	                entry["reason"] = "no joint count (marking alone is not a verdict)" if row is not None else "arm not in the table"
    99	            elif cap["kind"] == "joint":
   100	                absent = ev["absent_level"]
   101	                if spec.get("retains") == name:
   102	                    entry["verdict"] = "RETAINED" if v >= cap["acquired_min"] else "FORGOTTEN" if abs(v - absent) <= cap["spread"] else "PARTIAL"
   103	                elif name in spec.get("has", ()):
   104	                    entry["verdict"] = "ACQUIRED" if v >= cap["acquired_min"] else "NOT_ACQUIRED" if abs(v - absent) <= cap["spread"] else "PARTIAL"
   105	                else:
   106	                    entry["verdict"] = "ABSENT" if v < cap["acquired_min"] and abs(v - absent) <= cap["spread"] else "PRESENT_WITHOUT_ITS_ROWS"
   107	            else:
   108	                if name in spec.get("has", ()) or spec.get("retains") == name:
   109	                    entry["verdict"] = ("RETAINED" if spec.get("retains") == name else "ACQUIRED") if v >= cap["acquired_min"] else \
   110	                        ("FORGOTTEN" if spec.get("retains") == name else "NOT_ACQUIRED") if v <= cap["absent_max"] else "PARTIAL"
   111	                else:
   112	                    entry["verdict"] = "ABSENT" if v <= cap["absent_max"] else "PRESENT_WITHOUT_ITS_ROWS"
   113	            res[name] = entry
   114	        out["arms"][arm] = res
   115	    return out
   116	
   117	
   118	def main(argv):
   119	    if len(argv) < 3:
   120	        print(__doc__, file=sys.stderr); return 2
   121	    plan = json.load(open(argv[0], encoding="utf-8"))
   122	    tables = {x.split("=", 1)[0]: json.load(open(x.split("=", 1)[1], encoding="utf-8")) for x in argv[2:]}
   123	    out = judge(plan, tables)
   124	    json.dump(out, open(argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
   125	    for name, ev in out["evaluators"].items():
   126	        print(f"evaluator of {name}: {ev['status']}" + (f" — {ev['reason']}" if ev.get("reason") else ""))
   127	    for arm, res in out["arms"].items():
   128	        print(f"{arm:10} " + "   ".join(f"{k}: {v['verdict']} ({v['value']})" for k, v in res.items()))
   129	    return 0
   130	
   131	
   132	if __name__ == "__main__":
   133	    raise SystemExit(main(sys.argv[1:]))

=== FILE: experiments/r9/next/derive_merge.py ===
     1	#!/usr/bin/env python3
     2	"""Diagnostic weight merge of two acquisition arms of the SAME parent (owner's GO of 2026-12-12 for one isolated
     3	experiment; NOT a consolidation method): merged = P + lam * ((A - P) + (B - P)), for the raw weights and for the EMA
     4	weights, where P is the parent in the weights the arms started from (`--parent-weights ema`: the parent's EMA where
     5	it has one, its raw tensor otherwise). The three sources are only read; the output is a new file marked `chimera`
     6	(diagnostic only: never continued, never released) without optimizer state.
     7	
     8	Beside the file it writes the measurements the merge is read with: per tensor and per group (encoder, each
     9	transformer layer, flow net, other) the norm of each arm's delta, of the parent, the cosine between the two deltas
    10	and the norm of the merged delta. A cosine near 1 means the two arms moved the same way (the sum then doubles a
    11	shared shift); near 0, independent directions; negative, opposed.
    12	
    13	usage: derive_merge.py PARENT_CKPT A_CKPT B_CKPT OUT.pt LAMBDA      (CPU; refuses to overwrite)"""
    14	import hashlib
    15	import json
    16	import os
    17	import re
    18	import sys
    19	
    20	import torch
    21	
    22	
    23	def sha256(path):
    24	    h = hashlib.sha256()
    25	    with open(path, "rb") as f:
    26	        for b in iter(lambda: f.read(1 << 22), b""):
    27	            h.update(b)
    28	    return h.hexdigest()
    29	
    30	
    31	def flat(ck, which):
    32	    """One name space for the two state dicts: model.<k> and cpe.<k>. which = raw | ema (EMA where present, else raw)."""
    33	    out = {f"model.{k}": v for k, v in ck["model"].items()} | {f"cpe.{k}": v for k, v in ck["cpe"].items()}
    34	    if which == "ema":
    35	        out |= {k: v for k, v in ck["ema"].items() if k in out}
    36	    return out
    37	
    38	
    39	def group(name):
    40	    if name.startswith("cpe."):
    41	        return "encoder"
    42	    m = re.search(r"\.layers\.(\d+)\.", name)
    43	    if m and "flow_lm" in name:
    44	        return f"transformer.layer{int(m.group(1)):02d}"
    45	    if name.startswith("model.flow.") or ".flow_net." in name:
    46	        return "flow_net"
    47	    return "other"
    48	
    49	
    50	def main(a):
    51	    p_path, a_path, b_path, out, lam = a[0], a[1], a[2], a[3], float(a[4])
    52	    if os.path.exists(out):
    53	        print(f"{out} exists", file=sys.stderr); return 6
    54	    P, A, B = (torch.load(x, map_location="cpu", weights_only=False) for x in (p_path, a_path, b_path))
    55	    cfg = lambda c, drop=(): json.dumps({k: v for k, v in c["cpe_config"].items() if k not in drop}, sort_keys=True, default=str)
    56	    if cfg(A) != cfg(B):
    57	        print("refused: the two arms have different encoder configurations", file=sys.stderr); return 3
    58	    pl, al = list(P["cpe_config"].get("languages") or []), list(A["cpe_config"].get("languages") or [])
    59	    pp, ap = P["cpe_config"].get("profiles") or {}, A["cpe_config"].get("profiles") or {}
    60	    if cfg(P, ("languages", "profiles")) != cfg(A, ("languages", "profiles")) or al[:len(pl)] != pl or any(ap.get(k) != v for k, v in pp.items()):
    61	        print("refused: the arms' encoder is not the parent's with languages appended", file=sys.stderr); return 3
    62	    added_languages = al[len(pl):]            # an acquisition appends its language: its FiLM row starts at zero (= null) by construction
    63	    psha = sha256(p_path)
    64	    for name, arm in (("A", A), ("B", B)):
    65	        par = arm.get("parent") or {}
    66	        if par.get("sha256") != psha or par.get("weights") != "ema":
    67	            print(f"refused: arm {name} does not record this parent with EMA weights ({par.get('sha256', '')[:12]}, {par.get('weights')})", file=sys.stderr); return 3
    68	    p = flat(P, "ema")
    69	    ref = flat(A, "raw")
    70	    grown = []
    71	    for k in list(p):                         # rows appended for the added languages: the parent's tensor is extended by zero rows
    72	        if k in ref and p[k].shape != ref[k].shape:
    73	            if not added_languages or p[k].shape[1:] != ref[k].shape[1:] or ref[k].shape[0] - p[k].shape[0] != len(added_languages):
    74	                print(f"refused: {k} has another shape in the arms ({tuple(p[k].shape)} / {tuple(ref[k].shape)})", file=sys.stderr); return 3
    75	            p[k] = torch.cat([p[k], torch.zeros(len(added_languages), *p[k].shape[1:], dtype=p[k].dtype)], dim=0)
    76	            grown.append(k)
    77	    stats, groups, kept = [], {}, []
    78	    for which in ("raw", "ema"):
    79	        fa, fb = flat(A, which), flat(B, which)
    80	        if set(fa) != set(fb) or set(fa) != set(p):
    81	            print("refused: state keys differ", file=sys.stderr); return 3
    82	        for k in fa:
    83	            if which == "ema" and not (k in A["ema"] and k in B["ema"]):
    84	                continue                                  # no EMA for this tensor in the arms: the raw merge stands
    85	            if not torch.is_floating_point(fa[k]):
    86	                if not (torch.equal(fa[k], fb[k]) and torch.equal(fa[k], p[k])):
    87	                    print(f"refused: non-float tensor {k} differs between the sources", file=sys.stderr); return 3
    88	                continue
    89	            da, db = fa[k].double() - p[k].double(), fb[k].double() - p[k].double()
    90	            merged = (p[k].double() + lam * (da + db)).to(fa[k].dtype)
    91	            if which == "raw":
    92	                (A["model"] if k.startswith("model.") else A["cpe"])[k.split(".", 1)[1]] = merged
    93	            else:
    94	                A["ema"][k] = merged
    95	            na, nb, dot = float(da.norm()), float(db.norm()), float((da * db).sum())
    96	            if na == 0.0 and nb == 0.0:
    97	                kept.append(k) if which == "raw" else None
    98	                continue
    99	            row = {"weights": which, "tensor": k, "group": group(k), "parent_norm": float(p[k].double().norm()), "delta_a": na, "delta_b": nb,
   100	                   "cosine": dot / (na * nb) if na > 0 and nb > 0 else None, "merged_delta": float((lam * (da + db)).norm())}
   101	            stats.append(row)
   102	            g = groups.setdefault((which, row["group"]), {"a2": 0.0, "b2": 0.0, "dot": 0.0, "p2": 0.0, "tensors": 0})
   103	            g["a2"] += na * na; g["b2"] += nb * nb; g["dot"] += dot; g["p2"] += row["parent_norm"] ** 2; g["tensors"] += 1
   104	    table = []
   105	    for (which, name), g in sorted(groups.items()):
   106	        na, nb = g["a2"] ** 0.5, g["b2"] ** 0.5
   107	        table.append({"weights": which, "group": name, "tensors": g["tensors"], "parent_norm": g["p2"] ** 0.5, "delta_a": na, "delta_b": nb,
   108	                      "rel_a": na / g["p2"] ** 0.5 if g["p2"] else None, "rel_b": nb / g["p2"] ** 0.5 if g["p2"] else None,
   109	                      "cosine": g["dot"] / (na * nb) if na > 0 and nb > 0 else None})
   110	    for which in ("raw", "ema"):
   111	        rows = [g for (w, _), g in groups.items() if w == which]
   112	        a2, b2, dot = sum(g["a2"] for g in rows), sum(g["b2"] for g in rows), sum(g["dot"] for g in rows)
   113	        table.append({"weights": which, "group": "ALL", "tensors": sum(g["tensors"] for g in rows), "delta_a": a2 ** 0.5, "delta_b": b2 ** 0.5,
   114	                      "cosine": dot / (a2 * b2) ** 0.5 if a2 > 0 and b2 > 0 else None})
   115	    A["optimizer"] = None
   116	    A["chimera"] = {"purpose": "diagnostic weight merge: never continue or release", "formula": "P + lam * ((A - P) + (B - P)), P = parent EMA", "lambda": lam,
   117	                    "parent": {"path": p_path, "sha256": psha}, "a": {"path": a_path, "sha256": sha256(a_path)}, "b": {"path": b_path, "sha256": sha256(b_path)}}
   118	    tmp = out + ".tmp"
   119	    torch.save(A, tmp); os.replace(tmp, out)
   120	    rep = {"schema": "upb-merge/1", "file": out, "sha256": sha256(out), **A["chimera"], "unchanged_in_both_arms": len(kept), "languages_added_by_the_arms": added_languages,
   121	           "parent_tensors_extended_by_zero_rows": grown, "groups": table, "tensors": stats}
   122	    json.dump(rep, open(out[:-3] + ".json", "w"), indent=1)
   123	    for r in table:
   124	        if r["group"] in ("ALL", "encoder", "flow_net", "other") or r["group"].endswith(("00", "11", "23")):
   125	            c = "n/a" if r["cosine"] is None else f"{r['cosine']:+.3f}"
   126	            print(f"{r['weights']:3} {r['group']:22} tensors {r['tensors']:3}  |dA| {r['delta_a']:.4f}  |dB| {r['delta_b']:.4f}  cos {c}")
   127	    return 0
   128	
   129	
   130	if __name__ == "__main__":
   131	    raise SystemExit(main(sys.argv[1:]))

=== FILE: experiments/s1/build_dose.py ===
     1	#!/usr/bin/env python3
     2	"""Track S, dose pilot: training subsets of one new language at fixed unique hours, with a reader-disjoint evaluation
     3	panel (CPU; selection by STIT's `stit.select`, pinned by PYTHONPATH = the canonical STIT's src).
     4	
     5	Source rows: a JSONL with path / duration / transcript (IPA) per recording (the phoneme line's prepared manifest);
     6	the reader id is the first field of the file name (Multilingual LibriSpeech layout). Output directory (new):
     7	  eval.jsonl        N_EVAL sentences from held-out readers (2-14 s), each with a prompt from another utterance of
     8	                    its reader; dev.jsonl: 24 more rows of the same readers (the trainer's donor dev set)
     9	  R<h>.jsonl        random subsets of <h> unique hours: `readers(h)` readers, at most CAP_S seconds each
    10	  P<h>.jsonl        coverage-selected subsets under the SAME readers, cap, duration limits and hours
    11	  REPORT.json       hashes, counts, seconds, readers, and the coverage of every subset (phones, contexts, thin
    12	                    phones): the CPU check of whether selection has headroom before any GPU run
    13	Rules enforced here, not left to the caller: no evaluation reader or text in a training subset; rows longer than
    14	the trainer's limit are removed before selection and counted; a reader with fewer than two rows is not used (a row
    15	needs another row of its reader as a voice prompt); the subsets are nested for the random arm (R1 ⊂ R3 ⊂ R10) so
    16	dose is not confounded with a different draw.
    17	usage: build_dose.py SOURCE.jsonl PATH_SUBSTRING LANG OUT_DIR [--hours 1,3,10] [--seed 20261212]"""
    18	import argparse
    19	import hashlib
    20	import json
    21	import os
    22	import random
    23	import sys
    24	
    25	from stit import select as S
    26	
    27	CAP_S, MIN_S, MAX_S, EVAL_MAX_S, N_EVAL, EVAL_READERS = 150.0, 2.0, 20.0, 14.0, 100, 16
    28	
    29	
    30	def sha(path):
    31	    return hashlib.sha256(open(path, "rb").read()).hexdigest()
    32	
    33	
    34	def main() -> int:
    35	    ap = argparse.ArgumentParser()
    36	    ap.add_argument("source"); ap.add_argument("substring"); ap.add_argument("lang"); ap.add_argument("out")
    37	    ap.add_argument("--hours", default="1,3,10"); ap.add_argument("--seed", type=int, default=20261212)
    38	    a = ap.parse_args()
    39	    if os.path.exists(a.out):
    40	        print(f"{a.out} exists", file=sys.stderr); return 6
    41	    rows, missing = [], 0
    42	    for x in open(a.source, encoding="utf-8"):
    43	        if a.substring not in x:
    44	            continue
    45	        r = json.loads(x)
    46	        p = r["path"]
    47	        if not os.path.exists(p):
    48	            missing += 1; continue
    49	        name = os.path.splitext(os.path.basename(p))[0]
    50	        rows.append({"id": name, "audio": p, "ipa": r["transcript"], "duration": float(r["duration"]), "speaker": name.split("_")[0]})
    51	    by = {}
    52	    for r in rows:
    53	        by.setdefault(r["speaker"], []).append(r)
    54	    rng = random.Random(a.seed)
    55	    readers = sorted(k for k, v in by.items() if len(v) >= 12)                # readers with enough rows to serve either side
    56	    rng.shuffle(readers)
    57	    ev_readers, tr_readers = readers[:EVAL_READERS], readers[EVAL_READERS:]
    58	    ev_pool = [r for k in ev_readers for r in by[k] if MIN_S <= r["duration"] <= EVAL_MAX_S]
    59	    rng.shuffle(ev_pool)
    60	    per = {}
    61	    ev = []
    62	    for r in ev_pool:                                                          # at most N_EVAL / readers + 2 per reader: no reader dominates
    63	        if per.get(r["speaker"], 0) < N_EVAL // EVAL_READERS + 2 and len(ev) < N_EVAL + 24:
    64	            ev.append(r); per[r["speaker"]] = per.get(r["speaker"], 0) + 1
    65	    eval_rows, dev_rows = ev[:N_EVAL], ev[N_EVAL:N_EVAL + 24]
    66	    exclude = {"speakers": ev_readers, "texts": [" ".join(r["ipa"].lower().split()) for r in ev]}
    67	    hours = [float(h) for h in a.hours.split(",")]
    68	    order = list(tr_readers)                                                   # one reader order: R1's readers are R3's first readers
    69	    subsets, report = {}, {"schema": "upb-dose-build/1", "source": a.source, "source_sha256": sha(a.source), "language": a.lang, "seed": a.seed,
    70	                           "rows_found": len(rows), "audio_missing": missing, "readers": len(by), "eval_readers": ev_readers, "training_readers_available": len(tr_readers),
    71	                           "limits": {"cap_s_per_reader": CAP_S, "min_s": MIN_S, "max_s": MAX_S, "eval_max_s": EVAL_MAX_S}, "subsets": {}}
    72	    for h in hours:
    73	        n_readers = int(round(h * 3600 / CAP_S))
    74	        if n_readers > len(order):
    75	            report["subsets"][f"{h:g}h"] = {"status": "NOT_BUILT", "reason": f"needs {n_readers} readers, {len(order)} available"}; continue
    76	        pool = [r for k in order[:n_readers] for r in by[k]]
    77	        kw = dict(speaker_cap_s=CAP_S, exclude=exclude, min_s=MIN_S, max_s=MAX_S)
    78	        # random arm: one draw PER READER (its own seed), so a reader's rows are the same at every dose and the
    79	        # subsets are nested by construction; the coverage arm gets the random arm's actual seconds as its budget
    80	        picked = []
    81	        for k in order[:n_readers]:
    82	            picked += S.random_matched(by[k], CAP_S, int(hashlib.sha256(f"{a.seed}:{k}".encode()).hexdigest(), 16) % (2 ** 31), **kw)["rows"]
    83	        rnd = {"method": "random_per_reader", "rows": picked, "removed_before_selection": S.admissible(pool, exclude, MIN_S, MAX_S)[1], "pool_rows": len(pool),
    84	               "coverage": S.describe(picked, S.admissible(pool, exclude, MIN_S, MAX_S)[0])}
    85	        cov = S.greedy(pool, sum(r["duration"] for r in picked), weights="rare", **kw)
    86	        for tag, sel in ((f"R{h:g}", rnd), (f"P{h:g}", cov)):
    87	            subsets[tag] = sel["rows"]
    88	            report["subsets"][tag] = {"method": sel["method"], "removed_before_selection": sel["removed_before_selection"], "pool_rows": sel["pool_rows"], "coverage": sel["coverage"]}
    89	    os.makedirs(a.out)
    90	
    91	    def write(name, rs, split):
    92	        mates = {}
    93	        for r in rows:
    94	            mates.setdefault(r["speaker"], []).append(r)
    95	        out = []
    96	        for r in rs:
    97	            others = sorted((m for m in mates[r["speaker"]] if m["id"] != r["id"]), key=lambda m: m["id"])
    98	            if not others:
    99	                continue
   100	            m = others[random.Random(f"{a.seed}:{r['id']}").randrange(len(others))]
   101	            out.append({"filename": f"{a.lang}__{r['id']}", "audio": r["audio"], "ipa": r["ipa"], "language": a.lang, "duration": r["duration"],
   102	                        "speaker": f"{a.lang}-{r['speaker']}", "split": split, "prompt_audio": m["audio"]})
   103	        p = os.path.join(a.out, name)
   104	        with open(p, "w", encoding="utf-8") as f:
   105	            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in out)
   106	        return {"file": name, "rows": len(out), "seconds": round(sum(x["duration"] for x in out), 1), "speakers": len({x["speaker"] for x in out}), "sha256": sha(p)}
   107	
   108	    report["files"] = [write("eval.jsonl", eval_rows, "eval"), write("dev.jsonl", dev_rows, "dev")] + [write(f"{k}.jsonl", v, "train") for k, v in subsets.items()]
   109	    tr_ids = {r["id"] for v in subsets.values() for r in v}
   110	    tr_spk = {r["speaker"] for v in subsets.values() for r in v}
   111	    report["leakage_check"] = {"eval_rows_in_training": len(tr_ids & {r["id"] for r in ev}), "eval_readers_in_training": len(tr_spk & set(ev_readers)),
   112	                               "eval_texts_in_training": len({" ".join(r["ipa"].lower().split()) for v in subsets.values() for r in v} & set(exclude["texts"]))}
   113	    nested = {f"R{hours[i]:g} within R{hours[i + 1]:g}": None for i in range(len(hours) - 1)}
   114	    for i in range(len(hours) - 1):
   115	        a_, b_ = subsets.get(f"R{hours[i]:g}"), subsets.get(f"R{hours[i + 1]:g}")
   116	        if a_ is not None and b_ is not None:
   117	            nested[f"R{hours[i]:g} within R{hours[i + 1]:g}"] = round(len({r["id"] for r in a_} & {r["id"] for r in b_}) / max(len(a_), 1), 3)
   118	    report["random_subsets_overlap"] = nested
   119	    report["status"] = "COMPLETE" if not any(report["leakage_check"].values()) else "FAILED"
   120	    json.dump(report, open(os.path.join(a.out, "REPORT.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
   121	    print(json.dumps({"status": report["status"], "files": report["files"], "leakage_check": report["leakage_check"], "overlap": nested,
   122	                      "coverage": {k: {"phones": v["coverage"]["phones"]["covered"], "missing": len(v["coverage"]["phones"]["missing"]), "thin": len(v["coverage"]["phones"]["with_fewer_than_5"]),
   123	                                       "contexts": v["coverage"]["contexts"]["covered"], "rows": v["coverage"]["rows"], "q50": v["coverage"]["duration_s"]["q50"]}
   124	                                   for k, v in report["subsets"].items() if "coverage" in v}}, ensure_ascii=False, indent=1))
   125	    return 0 if report["status"] == "COMPLETE" else 4
   126	
   127	
   128	if __name__ == "__main__":
   129	    raise SystemExit(main())

=== FILE: experiments/s1/selection_curves.py ===
     1	#!/usr/bin/env python3
     2	"""CPU comparison of STIT's selection profiles on a prepared pool (no audio is read, nothing is trained).
     3	
     4	Pool = the rows of SOURCE whose path holds SUBSTRING, minus the evaluation readers and texts recorded in the dose
     5	build's REPORT.json. For each budget: the matched random baseline (mean over seeds) and each profile, with phones
     6	and contexts by number of examples. Corpus statistics only: which of them predicts acquisition is what the trained
     7	arms are for (docs/DATA_OUTCOMES.md).
     8	usage: selection_curves.py SOURCE.jsonl SUBSTRING DOSE_REPORT.json OUT.json [--budgets-min 20,60,180] [--cap-s 150]"""
     9	import argparse
    10	import json
    11	import os
    12	
    13	from stit import select as S
    14	
    15	
    16	def main() -> int:
    17	    ap = argparse.ArgumentParser()
    18	    ap.add_argument("source"); ap.add_argument("substring"); ap.add_argument("report"); ap.add_argument("out")
    19	    ap.add_argument("--budgets-min", default="20,60,180"); ap.add_argument("--cap-s", type=float, default=150.0)
    20	    a = ap.parse_args()
    21	    rep = json.load(open(a.report, encoding="utf-8"))
    22	    rows = []
    23	    for x in open(a.source, encoding="utf-8"):
    24	        if a.substring in x:
    25	            r = json.loads(x)
    26	            name = os.path.splitext(os.path.basename(r["path"]))[0]
    27	            rows.append({"id": name, "ipa": r["transcript"], "duration": float(r["duration"]), "speaker": name.split("_")[0]})
    28	    exclude = {"speakers": rep["eval_readers"]}
    29	    budgets = [float(m) * 60 for m in a.budgets_min.split(",")]
    30	    lim = rep["limits"]
    31	    out = S.curves(rows, budgets, profiles=("breadth", "depth", "balanced", "rare_floor"), seeds=(1, 2, 3, 4, 5), speaker_cap_s=a.cap_s,
    32	                   exclude=exclude, min_s=lim["min_s"], max_s=lim["max_s"])
    33	    out.update({"source": a.source, "substring": a.substring, "eval_readers_excluded": len(rep["eval_readers"]), "speaker_cap_s": a.cap_s,
    34	                "selector": {"name": S.NAME, "version": S.VERSION}, "profiles": {k: S.PROFILES[k] for k in ("breadth", "depth", "balanced", "rare_floor")}})
    35	    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    36	    for b in out["budgets_s"]:
    37	        print(f"--- {b / 60:.0f} min")
    38	        for m, v in out["methods"].items():
    39	            r = v[str(b)]
    40	            print(f"{m:11} rows {r['rows']:>6} spk {r['speakers']:>5} phones {r['phones']:>4} ph>=20 {r['phones_at_least']['20']:>5} ctx {r['contexts']:>6} ctx>=2 {r['contexts_at_least']['2']:>6} "
    41	                  f">=5 {r['contexts_at_least']['5']:>6} >=10 {r['contexts_at_least']['10']:>6} tok {r['token_share']} med {r['median_row_s']}")
    42	    return 0
    43	
    44	
    45	if __name__ == "__main__":
    46	    raise SystemExit(main())

=== FILE: tools/release/matched_panel.py ===
     1	#!/usr/bin/env python3
     2	"""Matched comparison of the release candidate with the earlier models on ONE panel (GPU, generation only).
     3	
     4	The same items, IPA strings, voice prompts, seeds, guidance and frame cap go through three systems:
     5	  mixed23   the published Mixed23 backbone reading the IPA through its own tokenizer
     6	  g0        the published UPB generation 0: encoder `upb-23` driving the frozen Mixed23 backbone
     7	  g1        the release candidate through the STANDALONE loader (inference/upb_tts.py)
     8	Items and prompts are taken from an evaluator generation directory of the panel (its eval_manifest.jsonl and the
     9	seeds of its records). Each system gets OUT/<system>/ with results.json, eval_manifest.jsonl and wav/ in the
    10	evaluator's layout, so the campaign's recognition stage scores the three directories the same way. Wall time per
    11	system is recorded. The baselines use the pinned phoneme serving tree (--phoneme-root) as their published scripts
    12	do; g1 uses only the loader.
    13	usage: matched_panel.py ITEMS_GEN_DIR MIXED23_DIR G0_RELEASE_DIR RELEASE FOUNDATION OUT --phoneme-root DIR --pocket-deps DIR [--systems a,b] [--max-frames 240]"""
    14	import argparse
    15	import json
    16	import sys
    17	import time
    18	from pathlib import Path
    19	
    20	import numpy as np
    21	import soundfile as sf
    22	import torch
    23	
    24	
    25	def main() -> int:
    26	    ap = argparse.ArgumentParser()
    27	    for n in ("items", "mixed23", "g0_release", "release", "foundation", "out"):
    28	        ap.add_argument(n, type=Path)
    29	    ap.add_argument("--phoneme-root", type=Path, required=True); ap.add_argument("--pocket-deps", type=Path, required=True)
    30	    ap.add_argument("--systems", default="mixed23,g0,g1"); ap.add_argument("--max-frames", type=int, default=240)
    31	    ap.add_argument("--cfg", type=float, default=2.0); ap.add_argument("--limit", type=int, default=0)
    32	    a = ap.parse_args()
    33	    a.out.mkdir(parents=True, exist_ok=True)                    # a system whose results exist is kept, never regenerated
    34	    rows = [json.loads(x) for x in (a.items / "eval_manifest.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    35	    src = json.loads((a.items / "results.json").read_text())
    36	    seeds = sorted({int(r["seed"]) for r in src["records"]})
    37	    if a.limit:
    38	        rows = rows[:a.limit]
    39	    sys.path[:0] = [str(a.pocket_deps)]
    40	    import importlib.util                                       # by path: generation 0's release holds a script of the same name
    41	    _spec = importlib.util.spec_from_file_location("upb_g1_loader", str(Path(__file__).resolve().parents[2] / "inference" / "upb_tts.py"))
    42	    _loader = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_loader)
    43	    torch.set_grad_enabled(False)
    44	    report = {"schema": "upb-matched-panel/1", "items": len(rows), "seeds": seeds, "cfg": a.cfg, "max_frames": a.max_frames, "systems": {}}
    45	    kw = dict(temp=0.3, cfg=a.cfg, eos_threshold=-1.0, eos_countdown=1, n_steps=1, max_frames=a.max_frames, voice_sec=5.0)
    46	    for name in a.systems.split(","):
    47	        d = a.out / name
    48	        if (d / "results.json").exists():
    49	            print(json.dumps({name: "kept (results exist)"}), flush=True); continue
    50	        (d / "wav").mkdir(parents=True, exist_ok=True)
    51	        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    52	        if name == "g1":
    53	            tts = _loader.UPBTTS.load(a.release, a.foundation, device="cuda")
    54	            known = set(tts.languages)
    55	
    56	            def gen(row, seed):
    57	                lang = row["language"] if row["language"] in known else None
    58	                w, info = tts.synthesize(row["ipa"], tts.voice(row["prompt_audio"]), lang, cfg=a.cfg, seed=seed, max_frames=a.max_frames)
    59	                return w, info["hit_max_frames"], lang
    60	            sr = tts.sr
    61	        else:
    62	            sys.path[:0] = [str(a.phoneme_root), str(a.g0_release)]
    63	            from hybrid.tts.phonemes import batch as serving
    64	            base = serving.PhonemeBatchTTS.load(a.mixed23, device="cuda", tokenizer=str(a.mixed23 / "tokenizer.json"), n_bins=4006, **kw)
    65	            sr = base.sr
    66	            if name == "mixed23":
    67	                def gen(row, seed):
    68	                    w = base.generate([(row["ipa"], base.voice_latents(row["prompt_audio"]))], seed=seed)[0]
    69	                    return w, int(round(len(w) / base.samples_per_frame)) >= a.max_frames, row["language"]
    70	            elif name == "g0":
    71	                import safetensors.torch
    72	                from upb_encoder.encoder import CPEConfig, ContextualPhoneticEncoder
    73	                from upb_encoder.serving_bridge import generate_with_cpe
    74	                enc_dir = a.g0_release / "encoders" / "upb-23"
    75	                ccfg = CPEConfig.from_json(json.loads((enc_dir / "cpe_config.json").read_text(encoding="utf-8")))
    76	                cpe = ContextualPhoneticEncoder.from_export(ccfg, safetensors.torch.load_file(str(enc_dir / "cpe_checkpoint.safetensors"))).to("cuda").eval()
    77	                g0_langs = set(ccfg.languages)
    78	
    79	                def gen(row, seed):
    80	                    lang = row["language"] if row["language"] in g0_langs else None
    81	                    o = generate_with_cpe(base.flow, cpe, row["ipa"], base.voice_latents(row["prompt_audio"]), language=lang, mimi=base.mimi, cfg=a.cfg, temp=0.3,
    82	                                          eos_threshold=-1.0, eos_countdown=1, n_steps=1, max_frames=a.max_frames, seed=seed)
    83	                    return o["waveform"], bool(o["hit_max_frames"]), lang
    84	            else:
    85	                print(f"unknown system {name}", file=sys.stderr); return 2
    86	        records, t0, audio_s = [], time.perf_counter(), 0.0
    87	        for row in rows:
    88	            for seed in seeds:
    89	                w, capped, lang = gen(row, seed)
    90	                rel = f"wav/upb_true_cfg{a.cfg:g}__{row['filename']}__s{seed}.wav"
    91	                sf.write(d / rel, np.asarray(w, dtype="float32"), sr)
    92	                dur = len(w) / sr; audio_s += dur
    93	                records.append({"condition": f"upb_true_cfg{a.cfg:g}", "filename": row["filename"], "language": row["language"], "speaker": str(row.get("speaker")), "ipa": row["ipa"],
    94	                                "seed": seed, "wav_file": rel, "frames": int(round(dur * 12.5)), "duration_s": dur, "duration_ratio": (dur / float(row["duration"])) if row.get("duration") else None,
    95	                                "hit_max_frames": bool(capped), "prompt_policy": row.get("prompt_policy"), "requested_lang": lang, "system": name})
    96	        wall = time.perf_counter() - t0
    97	        (d / "eval_manifest.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    98	        (d / "results.json").write_text(json.dumps({"status": "COMPLETE", "system": name, "effective_config": {"cfg": [a.cfg], "seeds": seeds, "temp": 0.3, "eos_threshold": -1.0,
    99	                                        "eos_countdown": 1, "max_frames": a.max_frames, "voice_sec": 5.0, "n_steps": 1}, "records": records}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
   100	        report["systems"][name] = {"generations": len(records), "at_the_cap": sum(r["hit_max_frames"] for r in records), "audio_seconds": audio_s, "wall_seconds": wall,
   101	                                   "real_time_factor_incl_voice_encoding": wall / audio_s if audio_s else None, "peak_gpu_memory_gib": torch.cuda.max_memory_allocated() / 2 ** 30}
   102	        print(json.dumps({name: report["systems"][name]}), flush=True)
   103	        for v in ("tts", "base", "cpe"):
   104	            locals().pop(v, None)
   105	    report["status"] = "COMPLETE"
   106	    (a.out / f"matched_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json").write_text(json.dumps(report, indent=1))
   107	    return 0
   108	
   109	
   110	if __name__ == "__main__":
   111	    raise SystemExit(main())

=== FILE: inference/upb_tts.py ===
     1	#!/usr/bin/env python3
     2	"""Standalone inference for a UPB-native release (no research tree, no evaluator, no training code).
     3	
     4	Needs: torch, numpy, soundfile, pyyaml, safetensors, `pocket-tts==4.0.1` (the upstream package), this repository's
     5	`upbn` encoder package (three files: encoder.py, schema_v3.py, phonetics_v2.py) and two directories:
     6	  RELEASE     model.safetensors ("model.flow_lm.*" backbone + "cpe.*" phonetic encoder, EMA weights),
     7	              cpe_config.json, model.yaml (architecture, no paths)
     8	  FOUNDATION  the Kyutai English 24-layer Pocket TTS files (`model.safetensors`, `tokenizer.json`) from
     9	              `kyutai/pocket-tts`, languages/english_2026-09_24l: they give the Mimi codec. The backbone weights of
    10	              the foundation are replaced by the release's.
    11	Input is IPA (one string per utterance, words separated by spaces), a language code the model was trained with (or
    12	None: the null language) and a reference recording for the voice (its first 5 s).
    13	
    14	    tts = UPBTTS.load("releases/v0.2.0-preview.1", "english24l", device="cuda")
    15	    wav, info = tts.synthesize("bwɔnˈdʒorno a tˈutti", language="it", voice=tts.voice("ref.wav"))
    16	
    17	The sampling loop is the one of the reference evaluator (same prefix layout, guidance, noise draw and stop rule), so
    18	a fixed seed gives the evaluator's audio; `python inference/upb_tts.py --help` for the command line."""
    19	from __future__ import annotations
    20	
    21	import argparse
    22	import json
    23	import sys
    24	import tempfile
    25	import time
    26	from functools import partial
    27	from pathlib import Path
    28	
    29	DEFAULTS = {"cfg": 2.0, "temp": 0.3, "eos_threshold": -1.0, "eos_countdown": 1, "max_frames": 240, "voice_sec": 5.0, "seed": 11}
    30	
    31	
    32	class UPBTTS:
    33	    def __init__(self, model, encoder, languages):
    34	        self.model, self.flow, self.mimi, self.encoder, self.languages = model, model.flow_lm, model.mimi, encoder, list(languages)
    35	        self.sr = int(model.config.mimi.sample_rate) if hasattr(model, "config") else 24000
    36	
    37	    @classmethod
    38	    def load(cls, release, foundation, device: str = "cuda", dtype: str = "float32"):
    39	        import torch
    40	        import yaml
    41	        from pocket_tts import TTSModel
    42	        from safetensors.torch import load_file
    43	        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    44	        from upbn.encoder import build_encoder
    45	        release, foundation = Path(release), Path(foundation)
    46	        weights = load_file(str(release / "model.safetensors"))
    47	        flow_state = {k[len("model.flow_lm."):]: v for k, v in weights.items() if k.startswith("model.flow_lm.")}
    48	        cpe_state = {k[len("cpe."):]: v for k, v in weights.items() if k.startswith("cpe.")}
    49	        if not flow_state or not cpe_state:
    50	            raise ValueError("model.safetensors holds no backbone or no encoder tensors")
    51	        cfg = yaml.safe_load((release / "model.yaml").read_text())
    52	        cfg["weights_path"] = str(foundation / "model.safetensors")
    53	        cfg.pop("weights_path_without_voice_cloning", None)
    54	        lt = cfg["flow_lm"]["lookup_table"]
    55	        lt["tokenizer_path"], lt["tokenizer"] = str(foundation / "tokenizer.json"), "tokenizers"
    56	        lt["n_bins"] = int(flow_state["conditioner.embed.weight"].shape[0]) - 1
    57	        cfg["capitalize_first_letter"] = False
    58	        tmp = Path(tempfile.mkdtemp(prefix="upb_tts_")) / "model.yaml"
    59	        tmp.write_text(yaml.safe_dump(cfg, sort_keys=False))
    60	        model = TTSModel.load_model(config=str(tmp))
    61	        model.flow_lm.load_state_dict(flow_state, strict=True)          # every backbone tensor comes from the release
    62	        encoder = build_encoder(json.loads((release / "cpe_config.json").read_text()), cpe_state)
    63	        dev = torch.device(device)
    64	        model.to(dev).eval(); encoder.to(dev).eval()
    65	        if dtype != "float32":                                           # optional deployment precision (backbone only; codec and encoder stay float32)
    66	            model.flow_lm.to(getattr(torch, dtype))
    67	        if not getattr(model.flow_lm, "insert_bos_before_voice", False):
    68	            raise ValueError("this release needs a 24-layer Pocket TTS configuration (insert_bos_before_voice)")
    69	        return cls(model, encoder, encoder.cfg.languages)
    70	
    71	    def voice(self, path, seconds: float = DEFAULTS["voice_sec"]):
    72	        """Mimi latents of the first `seconds` of a reference recording."""
    73	        import soundfile as sf
    74	        import torch
    75	        from pocket_tts.data.audio_utils import convert_audio
    76	        x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    77	        wav = torch.from_numpy(x.T.copy()).mean(0, keepdim=True)
    78	        wav = convert_audio(wav, sr, self.sr, 1)[..., : int(seconds * self.sr)]
    79	        with torch.no_grad():
    80	            return self.mimi.encode_to_latent(wav[None].to(self.flow.bos_emb.device).float())[0]
    81	
    82	    def synthesize(self, ipa: str, voice, language: str | None = None, *, cfg: float = DEFAULTS["cfg"], temp: float = DEFAULTS["temp"],
    83	                   seed: int | None = DEFAULTS["seed"], max_frames: int = DEFAULTS["max_frames"], eos_threshold: float = DEFAULTS["eos_threshold"],
    84	                   eos_countdown: int = DEFAULTS["eos_countdown"], n_steps: int = 1):
    85	        """-> (float32 waveform at self.sr, info). `language` must be one of self.languages or None (null language)."""
    86	        import numpy as np
    87	        import torch
    88	        import torch.nn.functional as Fn
    89	        from pocket_tts.models import flow_lm as F
    90	        from pocket_tts.modules.stateful_module import increment_steps, init_states
    91	        if language is not None and language not in self.languages:
    92	            raise ValueError(f"language {language!r} is not one of {self.languages}; pass None for the null language")
    93	        fl, mimi = self.flow, self.mimi
    94	        decode = {"lsd": F.lsd_decode, "flow_matching": F.ot_decode, "drifting": F.drifting_decode, "pointwise": F.pointwise_decode}[fl.flow_type]
    95	        dev, dtype = fl.bos_emb.device, fl.bos_emb.dtype
    96	        if seed is not None:
    97	            torch.manual_seed(int(seed))
    98	            if dev.type == "cuda":
    99	                torch.cuda.manual_seed_all(int(seed))
   100	        t0 = time.perf_counter(); first_at = None
   101	        with torch.no_grad():
   102	            emb, lens = self.encoder.encode_texts([ipa], languages=[language])
   103	            n_seg = int(lens[0])
   104	            t_emb = emb[0, :n_seg].to(dev, dtype)
   105	            v_emb = Fn.linear(voice[None].to(dev, fl.speaker_proj_weight.dtype), fl.speaker_proj_weight)[0]
   106	            row_cond = torch.cat([fl.bos_before_voice[0], v_emb, t_emb], dim=0)
   107	            use_cfg = cfg != 1.0
   108	            rows = [row_cond, fl.bos_before_voice[0]] if use_cfg else [row_cond]
   109	            width = max(r.shape[0] for r in rows)
   110	            R = len(rows)
   111	            prefix = torch.zeros(R, width, row_cond.shape[-1], device=dev, dtype=dtype)
   112	            for b, r in enumerate(rows):
   113	                prefix[b, width - r.shape[0]:] = r
   114	            state = init_states(fl, R, width + max_frames + 2)
   115	            pad_t = torch.tensor([width - r.shape[0] for r in rows], device=dev, dtype=torch.long)
   116	            for s in state.values():
   117	                if isinstance(s, dict) and "pad" in s:
   118	                    s["pad"].copy_(pad_t)
   119	            x_lat = fl.bos_emb.view(1, 1, -1).expand(R, 1, -1)
   120	            first, countdown, kept, ended = True, -1, [], False
   121	            for _ in range(max_frames):
   122	                inp = fl.input_linear(x_lat)
   123	                if first:
   124	                    inp = torch.cat([prefix, inp], dim=1)
   125	                    first = False
   126	                out = fl.out_norm(fl.transformer(inp, state))
   127	                if fl.z_proj is not None:
   128	                    out = fl.z_proj(out)
   129	                increment_steps(fl, state, increment=inp.shape[1])
   130	                z_all = out[:, -1].float()
   131	                z = (z_all[1:2] + cfg * (z_all[0:1] - z_all[1:2])) if use_cfg else z_all[0:1]
   132	                noise = (temp ** 0.5) * torch.randn(1, fl.ldim, device=dev, dtype=z.dtype)
   133	                if dtype != z.dtype:                             # reduced-precision backbone: guidance in float32, heads in the backbone's type
   134	                    z, noise = z.to(dtype), noise.to(dtype)
   135	                latent = decode(partial(fl.flow_net, z), noise, n_steps)
   136	                eos_val = float(fl.out_eos(z).squeeze().item())
   137	                if eos_val > eos_threshold and countdown < 0:
   138	                    countdown = int(eos_countdown)
   139	                if countdown > 0:
   140	                    countdown -= 1
   141	                if countdown == 0:
   142	                    ended = True
   143	                    break
   144	                if first_at is None:
   145	                    first_at = time.perf_counter() - t0
   146	                kept.append(latent[0].detach().cpu())
   147	                x_lat = latent[:, None, :].to(dtype).expand(R, 1, -1).contiguous()
   148	            t_lm = time.perf_counter() - t0
   149	            if kept:
   150	                lat = torch.stack(kept, dim=0).float() * fl.emb_std.detach().float().cpu() + fl.emb_mean.detach().float().cpu()
   151	                ratio = int(round(mimi.encoder_frame_rate / mimi.frame_rate))
   152	                mstate = init_states(mimi, 1, (lat.shape[0] + 2) * ratio)
   153	                audio = mimi.decode_from_latent(lat[None].to(dev, next(mimi.parameters()).dtype), mstate)
   154	                wav = audio[0, 0].detach().float().cpu().numpy().copy()
   155	            else:
   156	                wav = np.zeros(0, dtype=np.float32)
   157	        total = time.perf_counter() - t0
   158	        dur = len(wav) / self.sr
   159	        return wav, {"frames": len(kept), "segments": n_seg, "stopped_by_eos": ended, "hit_max_frames": not ended, "duration_s": dur,
   160	                     "seconds_total": total, "seconds_backbone": t_lm, "seconds_to_first_frame": first_at,
   161	                     "real_time_factor": (total / dur) if dur else None}
   162	
   163	
   164	def main(argv=None) -> int:
   165	    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
   166	    ap.add_argument("--release", required=True); ap.add_argument("--foundation", required=True)
   167	    ap.add_argument("--ipa", required=True); ap.add_argument("--language", default=None)
   168	    ap.add_argument("--voice", required=True, help="reference recording (first 5 s are used)")
   169	    ap.add_argument("--out", required=True)
   170	    ap.add_argument("--device", default="cuda"); ap.add_argument("--dtype", default="float32", choices=("float32", "bfloat16"))
   171	    for k in ("cfg", "temp", "eos_threshold"):
   172	        ap.add_argument("--" + k.replace("_", "-"), type=float, default=DEFAULTS[k])
   173	    ap.add_argument("--seed", type=int, default=DEFAULTS["seed"]); ap.add_argument("--max-frames", type=int, default=DEFAULTS["max_frames"])
   174	    a = ap.parse_args(argv)
   175	    import soundfile as sf
   176	    tts = UPBTTS.load(a.release, a.foundation, device=a.device, dtype=a.dtype)
   177	    wav, info = tts.synthesize(a.ipa, tts.voice(a.voice), a.language, cfg=a.cfg, temp=a.temp, seed=a.seed, max_frames=a.max_frames, eos_threshold=a.eos_threshold)
   178	    sf.write(a.out, wav, tts.sr, subtype="PCM_16")
   179	    print(json.dumps({"out": a.out, "languages": tts.languages, **info}))
   180	    return 0
   181	
   182	
   183	if __name__ == "__main__":
   184	    raise SystemExit(main())

=== FILE: inference/parity_check.py ===
     1	#!/usr/bin/env python3
     2	"""Does the standalone loader generate what the reference evaluator generated, and at what cost? (GPU)
     3	
     4	For every record of an evaluator generation directory (results.json + eval_manifest.jsonl + wav/) made from the
     5	release's weights, the standalone loader synthesises the same item (same IPA, language rule, voice prompt, guidance,
     6	seed) and the 16-bit samples are compared. Then timing and memory in float32, and the same items in bfloat16 for
     7	the backbone (optional deployment precision): how many items keep the float32 frame count and stop decision, and
     8	the size of the waveform difference where the length is the same.
     9	usage: parity_check.py RELEASE FOUNDATION EVAL_GEN_DIR OUT.json [--limit N]"""
    10	import json
    11	import sys
    12	import time
    13	from pathlib import Path
    14	
    15	import numpy as np
    16	import soundfile as sf
    17	import torch
    18	
    19	sys.path.insert(0, str(Path(__file__).resolve().parent))
    20	from upb_tts import UPBTTS  # noqa: E402
    21	
    22	
    23	def pcm16(x, sr=24000):
    24	    """The 16-bit samples the evaluator's writer produces for this float waveform (same library call, read back)."""
    25	    import io
    26	    buf = io.BytesIO()
    27	    sf.write(buf, np.asarray(x, dtype="float32"), sr, format="WAV")
    28	    buf.seek(0)
    29	    return sf.read(buf, dtype="int16")[0]
    30	
    31	
    32	def main(a):
    33	    release, foundation, gen, out = a[0], a[1], Path(a[2]), a[3]
    34	    limit = int(a[a.index("--limit") + 1]) if "--limit" in a else 0
    35	    res = json.loads((gen / "results.json").read_text())
    36	    rows = {json.loads(x)["filename"]: json.loads(x) for x in (gen / "eval_manifest.jsonl").read_text().splitlines() if x.strip()}
    37	    recs = res["records"][:limit] if limit else res["records"]
    38	    eff = res["effective_config"]
    39	    rep = {"schema": "upb-inference-parity/1", "release": release, "evaluator_generation": str(gen), "items": len(recs), "torch": torch.__version__,
    40	           "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    41	    import pocket_tts
    42	    rep["pocket_tts"] = {"file": pocket_tts.__file__, "version": getattr(pocket_tts, "__version__", None)}
    43	    per = {}
    44	    for dtype in ("float32", "bfloat16"):
    45	        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    46	        t0 = time.perf_counter()
    47	        tts = UPBTTS.load(release, foundation, device="cuda", dtype=dtype)
    48	        load_s = time.perf_counter() - t0
    49	        rows_out = []
    50	        try:
    51	            probe = rows[recs[0]["filename"]]
    52	            tts.synthesize(recs[0]["ipa"], tts.voice(probe["prompt_audio"]), recs[0].get("requested_lang"), max_frames=8)
    53	        except Exception as e:                                   # a precision that does not run is a result, not a crash of the whole check
    54	            per[dtype] = {"status": "FAILED", "error": f"{type(e).__name__}: {e}"[:400]}
    55	            del tts
    56	            continue
    57	        for i, r in enumerate(recs):
    58	            row = rows[r["filename"]]
    59	            voice = tts.voice(row["prompt_audio"], seconds=float(eff.get("voice_sec", 5.0)))
    60	            wav, info = tts.synthesize(r["ipa"], voice, r.get("requested_lang"), cfg=float(r["condition"].rsplit("cfg", 1)[1]), temp=float(eff["temp"]),
    61	                                       seed=int(r["seed"]), max_frames=int(eff["max_frames"]), eos_threshold=float(eff["eos_threshold"]), eos_countdown=int(eff["eos_countdown"]))
    62	            ref, sr = sf.read(str(gen / r["wav_file"]), dtype="int16")
    63	            mine = pcm16(wav, tts.sr)
    64	            same_len = len(ref) == len(mine)
    65	            rows_out.append({"file": r["wav_file"], "frames": info["frames"], "evaluator_frames": r["frames"], "same_length": same_len,
    66	                             "identical_pcm16": bool(same_len and np.array_equal(ref, mine)),
    67	                             "max_abs_difference_pcm16": int(np.abs(ref.astype(np.int32) - mine.astype(np.int32)).max()) if same_len and len(ref) else None,
    68	                             "hit_max_frames": info["hit_max_frames"], "evaluator_hit_max_frames": r["hit_max_frames"], "duration_s": info["duration_s"],
    69	                             "seconds_total": info["seconds_total"], "seconds_to_first_frame": info["seconds_to_first_frame"], "real_time_factor": info["real_time_factor"],
    70	                             "warmup": i == 0})
    71	        timed = [x for x in rows_out if not x["warmup"] and x["real_time_factor"]]
    72	        per[dtype] = {"status": "COMPLETE", "load_seconds": load_s, "peak_gpu_memory_gib": torch.cuda.max_memory_allocated() / 2 ** 30,
    73	                      "identical_pcm16": sum(x["identical_pcm16"] for x in rows_out), "same_frame_count": sum(x["frames"] == x["evaluator_frames"] for x in rows_out),
    74	                      "same_stop_decision": sum(x["hit_max_frames"] == x["evaluator_hit_max_frames"] for x in rows_out),
    75	                      "median_real_time_factor": float(np.median([x["real_time_factor"] for x in timed])) if timed else None,
    76	                      "median_seconds_to_first_frame": float(np.median([x["seconds_to_first_frame"] for x in timed])) if timed else None,
    77	                      "audio_seconds": sum(x["duration_s"] for x in rows_out), "rows": rows_out}
    78	        del tts
    79	    rep["by_dtype"] = per
    80	    f32 = per["float32"]
    81	    rep["status"] = "COMPLETE"
    82	    rep["parity_with_evaluator"] = "PASS" if f32["identical_pcm16"] == len(recs) else ("SAME_FRAMES_NOT_IDENTICAL" if f32["same_frame_count"] == len(recs) else "FAIL")
    83	    Path(out).write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    84	    print(json.dumps({k: v for k, v in rep.items() if k != "by_dtype"} | {d: {k: v for k, v in per[d].items() if k != "rows"} for d in per}, indent=1))
    85	    return 0 if rep["parity_with_evaluator"] == "PASS" else 4
    86	
    87	
    88	if __name__ == "__main__":
    89	    raise SystemExit(main(sys.argv[1:]))

=== FILE: standalone/run_train.sh ===
     1	#!/usr/bin/env bash
     2	# Acquisition training (acquisition trainer upbn/acquire3.py as it is in THIS checkout: revision 6 since 2026-12-12,
     3	# which reproduces revision 5 bit for bit when its added options are off) with the configured paths.
     4	# The same data, receipt and options contract as the campaign's run_acq3_train.sh; code and commit are recorded.
     5	# usage: run_train.sh RUN_DIR PARENT_CHECKPOINT [acquire3 options...]     (RUN_DIR must not hold a finished run)
     6	set -euo pipefail
     7	. "$(dirname "$0")/env.sh"
     8	RUN=${1:?}; PARENT=${2:?}; shift 2
     9	. "$UPB_REPO/standalone/guards.sh"
    10	test -s "$PARENT"; upb_need_free 25
    11	# number of steps and checkpoint schedule of this call (the trainer's defaults: 1,000 steps, saves at 250, 500, 1000)
    12	STEPS=1000; HAS_SAVE=0; args=("$@")
    13	for ((i = 0; i < ${#args[@]}; i++)); do
    14	  case "${args[i]}" in --steps) STEPS=${args[i+1]} ;; --steps=*) STEPS=${args[i]#--steps=} ;; --save-every|--save-every=*) HAS_SAVE=1 ;; esac
    15	done
    16	upb_guard_gate "$RUN/guards" "$STEPS" || exit 4          # more than a bounded smoke needs a passing ledger gate
    17	upb_guard_budget "$RUN/guards" || exit 4                 # every GPU stage goes through the budget guard
    18	# bounded retention by default: ONE full checkpoint, the final one, and none at step 0, unless the caller asks for
    19	# a schedule (a long run that needs recovery points); after its evaluations the arm is reduced to a snapshot with
    20	# standalone/retain.py
    21	(( HAS_SAVE )) || set -- "$@" --save-every "$STEPS" --no-initial-save
    22	RESUME=0; for x in "$@"; do [[ "$x" == --resume || "$x" == --resume=* ]] && RESUME=1; done
    23	# without --resume a directory that already holds a result is never written again (a stopped run also writes one)
    24	if (( ! RESUME )) && [[ -e "$RUN/train/results.json" ]]; then echo "$RUN/train holds a finished or stopped run (use --resume to continue it)" >&2; exit 6; fi
    25	REPLAY=$UPB_STAGE/data/r9pool7s/train.jsonl
    26	# donor data: the Kabyle set of the campaign by default; another donor set (supervised track) through
    27	# UPB_DONOR_MANIFEST / UPB_DONOR_DEV_MANIFEST / UPB_DONOR_LANGUAGE, and then ONLY with its receipt (UPB_DONOR_RECEIPT)
    28	DONOR=${UPB_DONOR_MANIFEST:-$UPB_STAGE/run/kab1b/kab_train.jsonl}; DONOR_DEV=${UPB_DONOR_DEV_MANIFEST:-$UPB_STAGE/run/kab1b/kab_eval.jsonl}; DONOR_LANG=${UPB_DONOR_LANGUAGE:-kab}
    29	if [[ -n "${UPB_DONOR_MANIFEST:-}" ]]; then
    30	  [[ -n "${UPB_DONOR_DEV_MANIFEST:-}" && -n "${UPB_DONOR_LANGUAGE:-}" ]] || { echo "refused: UPB_DONOR_MANIFEST needs UPB_DONOR_DEV_MANIFEST and UPB_DONOR_LANGUAGE" >&2; exit 4; }
    31	  upb_guard_donor "$DONOR" "${UPB_DONOR_RECEIPT:-}" "$RUN/guards" || exit 4
    32	fi
    33	test -s "$DONOR"; test -s "$DONOR_DEV"
    34	"$UPB_PY" -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))['status']=='ADMITTED' else 1)" "$UPB_STAGE/data/r9pool7s/POOL_ADMISSION.json"
    35	mkdir -p "$RUN"
    36	H="$RUN/source_hashes.sha256"; [[ -e "$H" ]] && H="$RUN/source_hashes.resume_$(date -u +%Y%m%dT%H%M%SZ).sha256"
    37	sha256sum "$UPB_REPO"/upbn/*.py "$UPB_CPE_ROOT"/neon_cpe/*.py "$UPB_CPE_ROOT"/bin/train_cpe_distill.py "$PARENT" "$DONOR" \
    38	  "$DONOR_DEV" "$REPLAY" "$UPB_STAGE/data/mls23clean/dev.jsonl" "$UPB_FOUNDATION/model.safetensors" > "$H"
    39	{ echo "commit $(upb_commit)"; echo "clean $(upb_clean && echo yes || echo NO)"; echo "python $UPB_PY"; } > "$RUN/standalone_provenance.txt"
    40	[[ -e "$RUN/DONOR_RECEIPT.json" ]] || cp "${UPB_DONOR_RECEIPT:-$UPB_REPO/experiments/r9/v3/DONOR_RECEIPT.json}" "$RUN/DONOR_RECEIPT.json"
    41	exec "$UPB_PY" "$UPB_REPO/upbn/acquire3.py" --parent "$PARENT" --model-dir "$UPB_FOUNDATION" --pocket-root "$UPB_POCKET_ROOT" \
    42	  --donor-manifest "$DONOR" --donor-dev-manifest "$DONOR_DEV" --donor-language "$DONOR_LANG" \
    43	  --replay-manifest "$REPLAY" --replay-dev-manifest "$UPB_STAGE/data/mls23clean/dev.jsonl" --out "$RUN/train" "$@"

=== FILE: standalone/guards.sh ===
     1	# Sourced by every standalone GPU launcher AFTER env.sh. A launcher cannot run without them:
     2	#   upb_guard_budget RECORD_DIR   needs UPB_STAGE_ESTIMATE_H (GPU-hours of the stage about to start); runs
     3	#                                 standalone/budget.py; a refusal stops the launcher (exit 4)
     4	#   upb_guard_gate RECORD_DIR STEPS   a training of more than UPB_SMOKE_MAX_STEPS (10) steps needs UPB_GATE_RESULT:
     5	#                                 the output of `audit_ledger.py gate` for its stage — status COMPLETE, made from the
     6	#                                 ledger file configured as UPB_LEDGER (same sha256), with evidence checked, at most
     7	#                                 24 hours old, and for a stage whose trainer revision (pinned source list) equals
     8	#                                 this checkout's upbn files. A bounded smoke needs no gate and is recorded as such.
     9	upb_guard_budget() {
    10	  local d="$1"; mkdir -p "$d"
    11	  if [[ -z "${UPB_STAGE_ESTIMATE_H:-}" ]]; then echo "refused: UPB_STAGE_ESTIMATE_H is not set (GPU-hours of this stage, for the budget guard)" >&2; return 4; fi
    12	  "$UPB_PY" "$UPB_REPO/standalone/budget.py" "$UPB_STAGE_ESTIMATE_H" "$d/budget_guard.$(date -u +%Y%m%dT%H%M%SZ).json" > "$d/budget_guard.last.log" 2>&1 \
    13	    || { echo "refused by the budget guard (see $d/budget_guard.last.log)" >&2; tail -5 "$d/budget_guard.last.log" >&2; return 4; }
    14	}
    15	upb_guard_gate() {
    16	  local d="$1" steps="$2"; mkdir -p "$d"
    17	  if (( steps <= ${UPB_SMOKE_MAX_STEPS:-10} )); then echo "bounded smoke of $steps steps: no ledger gate required" > "$d/gate.txt"; return 0; fi
    18	  "$UPB_PY" - "${UPB_GATE_RESULT:-}" "${UPB_LEDGER:-}" "$d/gate.txt" "$UPB_REPO" <<'PY' || { echo "refused: a training of more than ${UPB_SMOKE_MAX_STEPS:-10} steps needs a passing ledger gate (UPB_GATE_RESULT, UPB_LEDGER)" >&2; return 4; }
    19	import calendar, hashlib, json, os, sys, time
    20	res, ledger, out, repo = sys.argv[1:5]
    21	try:
    22	    r = json.load(open(res)); sha = hashlib.sha256(open(ledger, "rb").read()).hexdigest()
    23	    age = time.time() - calendar.timegm(time.strptime(r["generated_at"], "%Y-%m-%dT%H:%M:%SZ"))
    24	    ok = r.get("status") == "COMPLETE" and r.get("evidence_checked") is True and r.get("ledger_sha256") == sha and 0 <= age <= 86400
    25	except Exception as exc:
    26	    print(f"gate result not usable: {type(exc).__name__}: {exc}", file=sys.stderr); sys.exit(4)
    27	if not ok:
    28	    print(f"gate result refused: status {r.get('status')}, evidence_checked {r.get('evidence_checked')}, ledger match {r.get('ledger_sha256') == sha}, age {age:.0f} s", file=sys.stderr); sys.exit(4)
    29	# the gate speaks for ONE trainer revision (the stage's, else the ledger's final one): the trainer about to run must be it
    30	try:
    31	    L = json.load(open(ledger)); stage = r.get("stage")
    32	    if stage not in (L.get("stages") or []):
    33	        raise ValueError(f"stage {stage} is not in the ledger")
    34	    rev = (L.get("stage_revision") or {}).get(stage)
    35	    listed = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(ledger))), (L["revisions"][rev] if rev else L["final_revision"])["sources_file"])
    36	    names, bad = 0, []
    37	    for line in open(listed):
    38	        h, name = line.split(None, 1); name = name.strip().lstrip("*")
    39	        if name.startswith("upbn/"):
    40	            names += 1; f = os.path.join(repo, name)
    41	            if not os.path.exists(f) or hashlib.sha256(open(f, "rb").read()).hexdigest() != h:
    42	                bad.append(name)
    43	    if not names or bad:
    44	        raise ValueError(f"the checkout's trainer is not revision {rev or 'final'} of stage {stage}: {bad or 'no trainer file listed'}")
    45	except Exception as exc:
    46	    print(f"gate result refused: {type(exc).__name__}: {exc}", file=sys.stderr); sys.exit(4)
    47	open(out, "w").write(f"ledger gate {res}: stage {stage}, trainer revision {rev or 'final'} ({names} files equal to {listed}), ledger {sha}, generated {r['generated_at']}\n")
    48	PY
    49	}
    50	
    51	# A donor set other than the default one needs its RECEIPT: a JSON file that names the manifest by sha256 and states
    52	# its source and licence (supervised track: no speech enters a shared checkpoint without a licence record).
    53	# usage: upb_guard_donor MANIFEST RECEIPT.json OUT_DIR
    54	upb_guard_donor() {
    55	  local man="$1" rec="$2" d="$3"; mkdir -p "$d"
    56	  "${UPB_PY:-python3}" - "$man" "$rec" "$d/donor_receipt.txt" <<'PY' || { echo "refused: the donor manifest has no valid receipt (UPB_DONOR_RECEIPT: manifest_sha256, source, licence)" >&2; return 4; }
    57	import hashlib, json, sys
    58	man, rec, out = sys.argv[1:4]
    59	try:
    60	    r = json.load(open(rec, encoding="utf-8")); sha = hashlib.sha256(open(man, "rb").read()).hexdigest()
    61	except Exception as exc:
    62	    print(f"donor receipt not usable: {type(exc).__name__}: {exc}", file=sys.stderr); sys.exit(4)
    63	bad = [k for k in ("source", "licence") if not str(r.get(k) or "").strip()]
    64	if r.get("manifest_sha256") != sha:
    65	    bad.append("manifest_sha256 (the receipt is for another file)")
    66	if str(r.get("licence_status", "")).upper() not in ("VERIFIED", "RECORDED"):
    67	    bad.append("licence_status (VERIFIED or RECORDED)")
    68	if bad:
    69	    print(f"donor receipt refused: {bad}", file=sys.stderr); sys.exit(4)
    70	open(out, "w").write(f"donor manifest {man} sha256 {sha}: {r['source']} | {r['licence']} | {r['licence_status']}\n")
    71	PY
    72	}
