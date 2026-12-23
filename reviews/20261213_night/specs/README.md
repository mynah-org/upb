# Queue specifications for the night of 13 December

| file | worker | block | entries | estimate |
|---|---|---|---|---|
| `spec_w1_f2.json` | 1 | Track S, block F2 (`docs/SUPERVISED_TRACK.md` section 17): French curve, `FX3`, `FX3b` | 20 | 5.3 GPU-hours |
| `spec_w2_c1b.json` | 2 | Track C, block C1 amendment (`docs/NEXT_CYCLE.md`): `PXZS3`, `PXZS4` | 48 | 5.2 GPU-hours |
Queued only after the pre-registrations are pushed and their review is reconciled (`../RECONCILIATION.md`).
Queue with `python3 experiments/nc1/entries.py SPEC | python3 experiments/r9/qadd.py ~/upb-runtime/queues/standalone.json`
on the worker named, after `experiments/nc1/audit_pending_outputs.py` shows that no output directory exists.

## Queueing command with its gate (use this; added 13 December 13:46 UTC after two duplicate entries were queued)
On the worker, after copying the specification to `~/upb-runtime/exp/nc1/`:
```
cd ~/upb && X=~/upb-runtime/exp/nc1 && sed "s#\$HOME/#$HOME/#g" $X/SPEC.json > $X/SPEC_abs.json \
 && python3 experiments/nc1/entries.py $X/SPEC_abs.json > $X/entries_SPEC.json \
 && python3 - <<'PY' && python3 experiments/r9/qadd.py ~/upb-runtime/queues/standalone.json < $X/entries_SPEC.json
import json, os, shlex, sys
X = os.path.expanduser("~/upb-runtime/exp/nc1"); d = json.load(open(X + "/entries_SPEC.json"))
bad = [e["id"] for e in d if "$" in e["command"].replace("{run_dir}", "")]
miss = [a for e in d for a in shlex.split(e["command"]) if a.startswith("/home") and (a.endswith(".jsonl") or a.endswith(".pt") and "/exp/nc1/" not in a) and not os.path.exists(a)]
outs = []
for e in d:                      # the directory each generation writes: ARM/gen_<panel>, ARM/gen_pv, ARM/train
    t = shlex.split(e["command"]); i = next(k for k, x in enumerate(t) if x.endswith("/run.sh")); step, a = t[i + 1], t[i + 3:]
    outs.append(f"{X}/{a[0]}/" + {"gen": "gen_" + a[2] if len(a) > 2 else "", "read": "gen_" + a[2] if len(a) > 2 else "", "gen-lang": "gen_" + a[2] if len(a) > 2 else "", "preserve": "gen_pv", "train": "train"}.get(step, "\0"))
exist = [o for o in outs if os.path.exists(o)]
print(len(d), "literal", bad, "missing inputs", miss, "outputs that already exist", exist); sys.exit(1 if bad or miss or exist else 0)
PY
```
Then read the budget live and watch the first entry start. The files queued tonight: `spec_w1_n2c.json`, `spec_w1_r1.json`,
`spec_w1_f2c.json`, `spec_w1_n2r.json` (worker 1); `spec_w2_f2b.json`, `spec_w2_c1f.json`, `spec_w2_f2c.json`,
`spec_w2_n2r.json`, `spec_w2_c1x.json`, and `reviews/20261213_n2/specs/spec_w2_n2_a0b0.json` (worker 2).
