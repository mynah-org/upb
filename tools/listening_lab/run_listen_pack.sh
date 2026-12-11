#!/usr/bin/env bash
# One command for the listening pack of the selected candidate (worker 1, CPU; needs no session from outside).
#   run_listen_pack.sh refs    human references + cases + evaluator manifest of the word list (web APIs, read-only)
#   run_listen_pack.sh build   pack = focus cases + word cases, Simple view on the candidate, Research view, archive
# Generation in between is two queue entries (run_lab_generate.sh for the candidate and the comparison model).
set -uo pipefail
R9=/home/gabriele/fable-upb-staging/regression/upb_native_r9
T=$R9/tools/listening_lab; L=$R9/listening_lab_packs/listen_v1; W=$L/words; mkdir -p "$L"
case ${1:?refs or build} in
refs)
  test ! -e "$W/done.json" || exit 6
  python3 - "$R9" "$L/prompts.json" <<'PY'
import json, sys
r9, out = sys.argv[1:3]
p = {}
for line in open(f"{r9}/runs/R10-HYBRID-A4K/eval/preserve/gen/eval_manifest.jsonl", encoding="utf-8"):
    r = json.loads(line); p.setdefault(r["language"], r["prompt_audio"])
for line in open(f"{r9}/runs/R10-HYBRID-A4K/eval/kab/eval_manifest.jsonl", encoding="utf-8"):
    r = json.loads(line); p.setdefault("kab", r["prompt_audio"])
p["*"] = p["en"]; p.setdefault("fr", p["it"]); p.setdefault("es", p["it"]); p.setdefault("ar", p["kab"])     # nearest available voice, recorded in each case
json.dump(p, open(out, "w"), indent=1)
PY
  rc=0; CUDA_VISIBLE_DEVICES="" nice -n 10 /home/gabriele/mynah-s2s/.venv-v2/bin/python "$T/words.py" "$T/packs/words_v1.jsonl" "$W" "$L/prompts.json" > "$L/words.log" 2>&1 || rc=$?
  printf '{"status": "%s", "rc": %s}\n' "$([[ $rc -eq 0 ]] && echo COMPLETE || echo FAILED)" "$rc" > "$W/done.json"; cat "$W/done.json"; exit $rc ;;
build)
  rc=0
  ( nice -n 10 python3 "$T/packs/focus_20261211.py" "$L/def" && python3 - "$L" "$W" "$R9" <<'PY'
import json, os, sys
L, W, R9 = sys.argv[1:4]
spec = json.load(open(f"{L}/def/spec_focus_20261211.json", encoding="utf-8"))
if os.path.exists(f"{W}/cases_words.jsonl"):
    spec["cases"] = [f"{W}/cases_words.jsonl"] + spec["cases"]
    for c in spec["columns"]:
        if c["label"] in ("hybrid-seen", "hybrid-parent"):
            c["readouts"]["words"] = {"gen": f"{R9}/runs/LAB/words_v1/{c['label']}"}
spec["title"] = "UPB Listening Lab: human recordings beside the current listening candidate"
json.dump(spec, open(f"{L}/def/spec_listen_v1.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
PY
    nice -n 10 python3 "$T/lab.py" build "$L/def/spec_listen_v1.json" "$L/pack" && tar -C "$L" --exclude=pack/store -czf "$L/upb_listening_lab_listen_v1.tgz.tmp" pack && mv "$L/upb_listening_lab_listen_v1.tgz.tmp" "$L/upb_listening_lab_listen_v1.tgz" ) > "$L/build.log" 2>&1 || rc=$?
  printf '{"status": "%s", "rc": %s, "built_at": "%s"}\n' "$([[ $rc -eq 0 ]] && echo COMPLETE || echo FAILED)" "$rc" "$(date -u +%FT%TZ)" > "$L/build_$(date -u +%H%M%S).json"; tail -2 "$L/build.log"; exit $rc ;;
esac
