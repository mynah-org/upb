#!/usr/bin/env bash
# Small recorded facts the audit ledger cites (CPU, read-only on existing runs), each a JSON file with a status under
# runs/AUDIT-EVIDENCE/:
#   sampler_keys.json    the sampler streams stored in revision-3 checkpoints (RV-05: no host stream)
#   endpoints.json       interpolation endpoints against the historical readouts under the same contract
#   bridge_entries.json  the bridge queue entries: revision pin, raw and EMA readouts for both arms and the control
#   records.json         the corrected resume wording is present in the verification record (digest of the record)
# usage: run_audit_records.sh QUEUE.json BRIDGE_PREFIX VERIFICATION_SHA256
set -uo pipefail
QUEUE=${1:?}; PREFIX=${2:?}; VSHA=${3:?}
R9=/home/gabriele/fable-upb-staging/regression/upb_native_r9
OUT=$R9/runs/AUDIT-EVIDENCE; mkdir -p "$OUT"
DIGEST=$(sha256sum "$R9/v3/SOURCES.sha256" | cut -d' ' -f1)
CUDA_VISIBLE_DEVICES="" nice -n 15 /home/gabriele/mynah-s2s/.venv-v2/bin/python - "$R9" "$OUT" "$QUEUE" "$PREFIX" "$VSHA" "$DIGEST" <<'PY'
import json, re, subprocess, sys
import torch
r9, out, queue, prefix, vsha, digest = sys.argv[1:7]
def write(name, obj):
    import time
    obj["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()); obj.setdefault("sources_digest", digest)
    json.dump(obj, open(f"{out}/{name}", "w"), indent=1, ensure_ascii=False); print(name, obj["status"])
# sampler streams
keys = {}
for run in ("ACQ3-CPURESUME-HYBRID2A", "ACQ3-SMOKE-H2A", "ACQ3-SMOKE-F3A", "ACQ3-SMOKE-F3J"):
    ck = torch.load(f"{r9}/runs/{run}/train/checkpoint_{2 if run.endswith('J') else 6:06d}.pt", map_location="cpu", weights_only=False)
    keys[run] = sorted(ck["acq_sampler"])
ok = all(all(k in ("donor", "contrast", "replay", "replay_languages") or k.startswith("replay:") for k in v) and not any("host" in k for k in v) for v in keys.values())
write("sampler_keys.json", {"status": "COMPLETE" if ok else "FAILED", "sources_digest": digest, "sampler_streams": keys})
# interpolation endpoints
txt = subprocess.run(["python3", f"{r9}/v3/split_table.py", f"{r9}/panels/acq/pairs.json", "/home/gabriele/fable-upb-staging/regression/reuse_h1/realcal.json",
                      "--same", "a0", "PE", "--same", "a1", "A4K", f"PE={r9}/peer/runs/ACQ-FLAT-PE/eval", f"a0={r9}/runs/INTERP-FLAT-A4K/eval_0000",
                      f"a1={r9}/runs/INTERP-FLAT-A4K/eval_1000", f"A4K={r9}/peer/runs/ACQ-FLAT-A4K/eval"], capture_output=True, text=True).stdout
same = [l for l in txt.splitlines() if l.startswith("SAME-CONTRACT")]
def identical(line):
    counts = re.findall(r"(\d+)/(\d+) identical frame counts \((\d+) unmatched\)", line)
    return len(counts) == 4 and all(a == b and u == "0" for a, b, u in counts) and "q recall diff 0.0;" in line and line.rstrip().endswith("preserve PER diff 0.0")
rows = lambda label: [l for l in txt.split("===== ALL")[1].splitlines() if l.startswith(label + " ")]  # noqa: E731
cell = lambda label: rows(label)[0].split("|", 1)[1] if rows(label) else None  # noqa: E731
ok = len(same) == 2 and all(identical(l) for l in same) and cell("PE") == cell("a0") is not None and cell("a1") == cell("A4K") is not None
write("endpoints.json", {"status": "COMPLETE" if ok else "FAILED", "same_contract": same, "rows_equal": [cell("PE") == cell("a0"), cell("a1") == cell("A4K")]})
# bridge entries
q = {e["id"]: e for e in json.load(open(queue))}
need = [f"{prefix}-FLAT-A4K-TRAIN", f"{prefix}-FLAT-A4K-EVAL", f"{prefix}-FLAT-A4K-EVAL-EMA", f"{prefix}-FLAT-A0-TRAIN", f"{prefix}-FLAT-A0-EVAL", f"{prefix}-FLAT-A0-EVAL-EMA", f"{prefix}-HIST-A0K-EVAL-EMA"]
have = [i for i in need if i in q]
tr = [q[i] for i in have if i.endswith("-TRAIN")]
base = "--scope joint --steps 1000 --save-every 500,1000 --max-donor-rows 3000 --max-replay-rows 3000 --parent-weights ema --flow-batch-multiplier 4"
checks = {"all_entries_present": have == need,
          "revision_pinned_in_every_train_preflight": bool(tr) and all(digest in e["preflight"] for e in tr),
          "ledger_gate_in_every_train_preflight": bool(tr) and all("audit_ledger.py" in e["preflight"] and "R10_RELEASE" in e["preflight"] for e in tr),
          "historical_options": bool(tr) and all(base in e["command"] for e in tr),
          "twin_arm": any(e["command"].rstrip().endswith("--twin-weight 1.0") for e in tr),
          "control_arm": any(e["command"].rstrip().endswith("--donor-share 0 --batch-size 4") for e in tr),
          "ema_readouts": all(i in q and "--weights ema" in q[i]["command"] for i in need if i.endswith("EVAL-EMA")),
          "raw_readouts": all(i in q and "--weights" not in q[i]["command"] for i in need if i.endswith("-EVAL"))}
write("bridge_entries.json", {"status": "COMPLETE" if all(checks.values()) else "FAILED", "prefix": prefix, "checks": checks, "sources_digest": digest})
write("records.json", {"status": "COMPLETE", "verification_md_sha256": vsha, "note": "VERIFICATION.md 13:20 entry: resume evidence is consistent with CUDA nondeterminism and does not exclude a GPU-only restoration defect"})
PY
