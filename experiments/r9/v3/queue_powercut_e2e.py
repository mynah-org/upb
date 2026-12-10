#!/usr/bin/env python3
"""End-to-end validation of the queue-managed recovery of a revision-3 training after a power cut (operations review
LO-10 / LO-11 / LO-21): scheduler -> launcher -> trainer, on the CPU where a straight run is bit-reproducible.

A REAL queue worker (the source under test) runs a REAL `run_acq3_train.sh` entry from an isolated queue; the power
cut is a SIGKILL of the worker and of the job's whole process group (exact ids, as after a reboot nothing survives);
then the REAL `qrecover.py` and a new worker, exactly what `power_recover.sh` does per lane. Scenarios:
  MID      cut after checkpoint 3 with later steps logged        -> recovery keeps the output (digest verified), the
                                                                    launcher continues from checkpoint 3
  TWICE    as MID, then cut AGAIN after the resumed run restarted -> a second recovery on the same directory
  NONE     cut before the first checkpoint                        -> output left in place, launcher moves it aside
  CORRUPT  as MID, then bytes appended to checkpoint 3 (a file that no longer matches its index)
                                                                 -> recovery moves the partial output aside, restart
Each recovered run must end PASS through the queue, its dependent entry must run after it, and its final checkpoint,
results, telemetry and progress must be identical to the straight reference run (payload_compare.py, whole payload).
The isolated worker takes a machine-wide lock file of its own (`--gpu-lock`), never the production one.

usage: queue_powercut_e2e.py TAG PARENT_CKPT REFERENCE_TRAIN_DIR TREE_UNDER_TEST [SCENARIO ...]
       TREE_UNDER_TEST holds scripts/queue_worker.py and experiments/r9/{qrecover.py,qlive.py}
       -> runs/ACQ3-QPOWERCUT-<TAG>-<SCENARIO>/, verdict runs/AUDIT-EVIDENCE/queue_powercut_<TAG>.json"""
import glob
import hashlib
import json
import os
import signal
import subprocess
import sys
import time

R9 = "/home/gabriele/fable-upb-staging/regression/upb_native_r9"
PY = "/home/gabriele/mynah-s2s/.venv-v2/bin/python"
OPTS = ("--device cpu --scope selective --selective-layers 0,1,23 --selective-modules flow_net,out_eos --steps 6 --save-every 3,6 --eval-every 3 "
        "--max-donor-rows 40 --max-replay-rows 35 --max-dev-rows 8 --replay-stratified --twin-weight 1.0 --twin-frame-frac 0.25 "
        "--twin-pairs q:k,k:q,ħ:h,ðˤ:ð,zˤ:z,tˤ:t,sˤ:s --anchor-z-weight 0.5 --anchor-eos-weight 0.2 --history-noise 0.15 "
        "--voice-dropout 0.5 --warmup 2 --no-initial-save")
ENV = {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "12", "MKL_NUM_THREADS": "12", "OPENBLAS_NUM_THREADS": "12", "TOKENIZERS_PARALLELISM": "false"}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def steps_logged(train):
    try:
        return max(json.loads(x)["step"] for x in open(f"{train}/train_telemetry.jsonl") if x.strip())
    except Exception:
        return 0


def resumes(train):
    try:
        return [r["step"] for r in json.load(open(f"{train}/config.json")).get("resumes", [])]
    except Exception:
        return []


class Lane:
    def __init__(self, tag, scenario, parent, tree):
        self.name = f"ACQ3-QPOWERCUT-{tag}-{scenario}"
        self.train = f"{R9}/runs/{self.name}/train"
        self.work = f"{R9}/runs/_queue_powercut/{tag}-{scenario}"
        self.tree = tree
        for d in ("runtime", "coord", "root"):
            os.makedirs(f"{self.work}/{d}", exist_ok=True)
        self.queue = f"{self.work}/queue.json"
        entry = {"id": "TRAIN", "status": "PENDING", "command": f"nice -n 15 bash {R9}/v3/run_acq3_train.sh {self.name} {parent} {OPTS}", "env": ENV, "timeout_s": 7200,
                 "result_file": f"{self.train}/results.json", "pass_statuses": ["COMPLETE"], "fail_statuses": ["FAILED"], "preflight": f"set -e; test ! -e {self.train}/results.json"}
        after = {"id": "AFTER", "status": "PENDING", "depends": ["TRAIN"], "allow_dependency_status": ["PASS"], "gpu": False, "timeout_s": 60,
                 "command": 'sh -c \'printf %s "{{\\"status\\": \\"COMPLETE\\"}}" > {run_dir}/result.json\'', "result_file": "{run_dir}/result.json", "pass_statuses": ["COMPLETE"]}
        json.dump([entry, after], open(self.queue, "w"))
        self.proc, self.log = None, open(f"{self.work}/worker.log", "a")

    def start(self):
        self.proc = subprocess.Popen([sys.executable, f"{self.tree}/scripts/queue_worker.py", "--queue", self.queue, "--runtime", f"{self.work}/runtime", "--root", f"{self.work}/root",
                                      "--coord", f"{self.work}/coord", "--worker", "qpowercut", "--commit", "test", "--poll-s", "1", "--max-runtime-s", "7200",
                                      "--gpu-lock", f"{self.work}/machine_gpu.lock"], stdout=self.log, stderr=subprocess.STDOUT)

    def statuses(self):
        return {e["id"]: e["status"] for e in json.load(open(self.queue))}

    def wait(self, cond, seconds, what):
        t0 = time.time()
        while time.time() - t0 < seconds:
            if cond():
                return True
            if self.proc.poll() is not None:
                break
            time.sleep(0.2)
        raise RuntimeError(f"{self.name}: {what} not reached (worker rc {self.proc.poll()}, statuses {self.statuses()})")

    def power_cut(self):
        """Worker and the job's whole process group die at once (exact ids), as when the machine loses power."""
        child = json.load(open(f"{self.work}/runtime/heartbeat.json")).get("child_pid")
        os.kill(self.proc.pid, signal.SIGKILL)
        if child:
            try:
                os.killpg(child, signal.SIGKILL)
            except ProcessLookupError:
                pass
        self.proc.wait()
        for _ in range(100):
            r = subprocess.run([sys.executable, f"{self.tree}/experiments/r9/qlive.py", f"{self.work}/runtime"], capture_output=True, text=True)
            if r.returncode == 0:
                return child
            time.sleep(0.2)
        raise RuntimeError(f"{self.name}: job processes still alive after the cut: {r.stdout}")

    def recover(self):
        r = subprocess.run([sys.executable, f"{self.tree}/experiments/r9/qrecover.py", self.queue, "simulated power cut", "--runtime", f"{self.work}/runtime"], capture_output=True, text=True)
        return r.returncode, (r.stdout + r.stderr).strip()

    def finish(self, seconds=3600):
        self.start()
        self.wait(lambda: all(s not in ("PENDING", "RUNNING") for s in self.statuses().values()), seconds, "end of the queue")
        os.kill(self.proc.pid, signal.SIGTERM); self.proc.wait()


def compare(ref, train):
    out = subprocess.run([PY, f"{R9}/v3/payload_compare.py", ref, train, "6"], capture_output=True, text=True, env={**os.environ, **ENV})
    try:
        return json.loads(out.stdout)
    except Exception:
        return {"identical": False, "error": (out.stdout + out.stderr)[-600:]}


def scenario(tag, name, parent, ref, tree):
    L = Lane(tag, name, parent, tree)
    if os.path.exists(f"{R9}/runs/{L.name}"):
        raise SystemExit(f"{R9}/runs/{L.name} exists")
    res = {"cuts": [], "recoveries": []}
    mid = lambda: os.path.exists(f"{L.train}/checkpoint_000003.pt") and steps_logged(L.train) >= 4 and not os.path.exists(f"{L.train}/checkpoint_000006.pt")  # noqa: E731
    L.start()
    if name == "NONE":
        L.wait(lambda: os.path.exists(f"{L.train}/config.json") and not os.path.exists(f"{L.train}/checkpoint_000003.pt"), 1800, "start of the run")
    else:
        L.wait(mid, 3600, "checkpoint 3 with a later step logged")
    res["cuts"].append({"steps_logged": steps_logged(L.train), "checkpoints": sorted(os.path.basename(x) for x in glob.glob(f"{L.train}/checkpoint_*.pt")), "child_group": L.power_cut()})
    res["status_after_cut"] = L.statuses()
    if name == "CORRUPT":
        with open(f"{L.train}/checkpoint_000003.pt", "ab") as f:
            f.write(b"torn tail")
    res["recoveries"].append(L.recover())
    if name == "TWICE":
        L.start()
        L.wait(lambda: resumes(L.train) == [3] and not os.path.exists(f"{L.train}/checkpoint_000006.pt"), 3600, "the resumed run")
        res["cuts"].append({"steps_logged": steps_logged(L.train), "resumes": resumes(L.train), "child_group": L.power_cut()})
        res["recoveries"].append(L.recover())
    L.finish()
    res.update({"final_statuses": L.statuses(), "resumed_from_step": resumes(L.train), "compare": compare(ref, L.train),
                "moved_aside_by_recovery": len(glob.glob(f"{R9}/runs/{L.name}/train_interrupted_*")),
                "moved_aside_by_launcher": len(glob.glob(f"{R9}/runs/_moved_aside/{L.name}.train.partial_*")),
                "queue_entry": {k: v for k, v in json.load(open(L.queue))[0].items() if k in ("status", "interruptions", "raw_status")},
                "sources": json.load(open(f"{L.train}/config.json")).get("sources")})
    want = {"MID": ([3], 0, 0, "continues from checkpoint_000003.pt"), "TWICE": ([3, 3], 0, 0, "continues from checkpoint_000003.pt"),
            "NONE": ([], 0, 1, "no checkpoint yet"), "CORRUPT": ([], 1, 0, "does not match its index")}[name]
    res["ok"] = (res["status_after_cut"]["TRAIN"] == "RUNNING" and all(rc == 0 and want[3] in txt for rc, txt in res["recoveries"])
                 and res["final_statuses"] == {"TRAIN": "PASS", "AFTER": "PASS"} and res["resumed_from_step"] == want[0]
                 and res["moved_aside_by_recovery"] == want[1] and res["moved_aside_by_launcher"] == want[2] and res["compare"].get("identical") is True
                 and len(res["queue_entry"]["interruptions"]) == len(res["cuts"]))
    return res


def main(argv):
    tag, parent, ref, tree = argv[:4]
    names = argv[4:] or ["MID", "TWICE", "NONE", "CORRUPT"]
    out = f"{R9}/runs/AUDIT-EVIDENCE/queue_powercut_{tag}.json"
    res = {"schema": "upb-queue-powercut/1", "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "reference": ref, "scenarios": {},
           "under_test": {p: sha(f"{tree}/{p}") for p in ("scripts/queue_worker.py", "experiments/r9/qrecover.py", "experiments/r9/qlive.py")},
           "launcher_sha256": sha(f"{R9}/v3/run_acq3_train.sh")}
    for n in names:
        try:
            res["scenarios"][n] = scenario(tag, n, parent, ref, tree)
        except Exception as exc:
            res["scenarios"][n] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        print(n, "ok" if res["scenarios"][n]["ok"] else "FAILED", flush=True)
    srcs = {json.dumps(s.get("sources"), sort_keys=True) for s in res["scenarios"].values() if s.get("sources")}
    res["sources"] = json.loads(srcs.pop()) if len(srcs) == 1 else None
    res["status"] = "COMPLETE" if names and all(s["ok"] for s in res["scenarios"].values()) and set(names) >= {"MID", "TWICE", "NONE", "CORRUPT"} else "FAILED"
    with open(out + ".tmp", "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False); f.flush(); os.fsync(f.fileno())
    os.replace(out + ".tmp", out)
    print(json.dumps({k: v for k, v in res.items() if k != "scenarios"}, indent=1))
    return 0 if res["status"] == "COMPLETE" else 4


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
