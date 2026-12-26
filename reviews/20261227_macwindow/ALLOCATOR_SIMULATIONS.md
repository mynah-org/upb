# Replay allocator simulations — symbolic scaling study (2026-12-27)

**SYMBOLIC SIMULATION — NOT retention evidence.** Synthetic token rows, assumed
minima, and the row-uniform EXPECTED draws model only. Nothing here measures
speech, acoustic exposure, or capability retention; the design being exercised
is `reviews/20261226_macwindow/REPLAY_DESIGN.md` §§3–5, implemented in
`experiments/prosody/replay_allocator.py` (schema `upb-replay-allocation/1`).

**Post-Neon-fix rerun (2026-12-27, SUPERSEDES numbers below).** Independent
Neon review found allocator defects (single-field context classes counting
"unknown" as a class, dilution-stall premature INFEASIBLE, duplicate rows,
stratified-config warning-only). After fixes, the same simulation script
(appendix, unchanged) reruns to `RESULTS_SHA256
4907852d23392cc90c918bc25cdf2f93682ef6ab5dc9a6be24d8502b6fb4c7b5` with
allocator pools 28/51/54/52/56 rows at L=7/15/30/50/100, log–log slope
**0.224**, still feasible at every scale; proportional/uniform still
infeasible from L=15. Smaller pools because multi-occurrence contexts now
register all classes. The tables below are the pre-fix run, kept as the
record of the defective revision; do not quote their hash. Neon also showed
the 0.380 slope is largely *constructed* by the synthetic family (29-trait
saturation, 50% independent holder rates, 81/100 languages omitted, ~78×
row repetition) — see `NEON_RECONCILIATION.md`; scalability on real manifests
remains untested (LAN audit specified there).

**Verdict in one paragraph.** Under every declared assumption below, the
allocator meets all minima at every scale tested (7–100 languages) with pools
of 29–80 rows, while proportional replay (all candidate rows) and
uniform-per-language replay are both infeasible from 15 languages upward at
the same fixed 6000-draw budget — proportional also breaches the 4000-row
cap. The allocator's log–log pool-growth slope over its five feasible points
is **0.380** (sublinear in this synthetic family); the other two strategies
have a single feasible point (L=7), so no slope exists for them — their
failure mode is infeasibility (rare-trait starvation), not larger pools.
This supports the §3.5 sharing mechanism *as modelled*; it is not evidence
about real retention.

## Declared assumptions (complete list)

| # | Assumption | Value / rule |
|---|---|---|
| 1 | Replay draws budget D | 6000 at every L (steps=1000, batch=8, donor_share=0.25; the KAEJ law) |
| 2 | Pool row cap | 4000 rows (`--max-replay-rows` KAEJ value) |
| 3 | Speaker / context minima | ≥4 distinct speakers per represented language; ≥2 context classes per critical capability |
| 4 | Segment inventory | 24 core segments (all languages) + 29 trait segments; every token validated by `exposure_audit2.keys(tok) == [tok]` (0 dropped) |
| 5 | Capabilities per language | 24 core + 3 traits sampled per language (seeded); traits shared across languages (overlap = sharing factor, table below) |
| 6 | Vulnerability classes (SIM-ASSUMED) | core: v=0.3, m=15; traits by `Random(777)`: 12 consolidated (v=0.3, m=15), 9 medium (v=1.0, m=60), 8 high (v=3.0, m=300); `min_hits` unset |
| 7 | Holder rates per row | each core segment present w.p. 0.35, each carried trait w.p. 0.50; copies 1–2; +3 random core filler tokens; tokens shuffled, chunked into 2–4-token words as the row's `ipa` |
| 8 | Speakers | 16 per language, row speaker uniform choice |
| 9 | Candidate rows/language | `round(280·exp(N(0,0.45)))` clamped [60, 900] (observed min 103, median 286, max 848; 31,764 total at L=100) |
| 10 | Row durations | uniform 1.5–7.0 s, recorded in rows; **unused** by the draws law (row-uniform sampling) — frame-share effects are out of scope |
| 11 | Context classes | no explicit context field in synthetic rows → allocator's word-position proxy (sole/initial/medial/final) |
| 12 | Universes | nested: one seeded generation (`Random(20261227)`), universe L = first L languages |
| 13 | Critical set per universe | capabilities carried by ≥1 language in that universe (core always); a capability absent from all candidate rows is excluded here (the allocator's unknown-capability refusal is covered by unit tests, not by these universes) |

Strategy definitions (all scored by the same EXPECTED formulas via
`replay_allocator.evaluate_pool`; verdict = all minima met **and** pool ≤ cap):

- **(a) proportional** — pool = every candidate row (shares ∝ candidate rows/language).
- **(b) uniform** — equal rows per language: smallest k (speaker round-robin
  row selection per language) meeting all minima, searched k=1…kmax,
  kmax = min(4000//L, smallest language's row count, 400); if no k works,
  metrics are reported at kmax (best-effort) with verdict False.
- **(c) allocator** — `replay_allocator.allocate()` (phased greedy: coverage
  phase on draws/context shortfall, speaker-repair phase, alternating).

Metrics: *violations* = unsatisfied capabilities + speaker-violating
languages; *min_ratio* = worst capability's E[draws]/m_c; *med_ratio* =
median E[draws]/m_c over capabilities.

## Universe sizes (trait sharing saturates)

| L | candidate rows | distinct traits | capabilities | Σ m_c | languages per trait |
|---|---|---|---|---|---|
| 7 | 2,379 | 15 | 39 | 1,950 | 1.40 |
| 15 | 5,029 | 23 | 47 | 3,300 | 1.96 |
| 30 | 9,901 | 28 | 52 | 3,420 | 3.21 |
| 50 | 15,049 | 29 | 53 | 3,480 | 5.17 |
| 100 | 31,764 | 29 | 53 | 3,480 | 10.34 |

Σm_c saturates at 3,480 < D=6,000 (58% of budget) because the trait inventory
is finite: past L≈50, added languages add no new critical capabilities, only
new carrier rows for existing ones. That saturation — not the allocator — is
what makes sublinear growth possible here; with an unbounded trait inventory
the same allocator would face the §3.5(5) cliff once Σm_c approaches D.

## Results

| L | strategy | pool rows | verdict | violations (caps) | min_ratio | med_ratio | langs in pool |
|---|---|---|---|---|---|---|---|
| 7 | proportional | 2,379 | True | 0 (0) | 1.3535 | 167.63 | 7 |
| 7 | uniform | 154 (k=22) | True | 0 (0) | 1.039 | 158.44 | 7 |
| 7 | allocator | 29 | True | 0 (0) | 2.069 | 151.72 | 7 |
| 15 | proportional | 5,029 | False | 4 (4) | 0.5329 | 165.20 | 15 |
| 15 | uniform | 1,695 (kmax=113) | False | 4 (4) | 0.6018 | 160.47 | 15 |
| 15 | allocator | 50 | True | 0 (0) | 1.200 | 136.00 | 12 |
| 30 | proportional | 9,901 | False | 4 (4) | 0.3192 | 23.41 | 30 |
| 30 | uniform | 3,390 (kmax=113) | False | 4 (4) | 0.3009 | 23.19 | 30 |
| 30 | allocator | 80 | True | 0 (0) | 1.000 | 30.00 | 19 |
| 50 | proportional | 15,049 | False | 4 (4) | 0.4651 | 20.65 | 50 |
| 50 | uniform | 4,000 (kmax=80) | False | 4 (4) | 0.335 | 23.40 | 50 |
| 50 | allocator | 80 | True | 0 (0) | 1.000 | 30.00 | 20 |
| 100 | proportional | 31,764 | False | 5 (5) | 0.4143 | 27.99 | 100 |
| 100 | uniform | 4,000 (kmax=40) | False | 4 (4) | 0.380 | 25.50 | 100 |
| 100 | allocator | 77 | True | 0 (0) | 1.039 | 36.36 | 19 |

Reading: at fixed D, E[draws_c] depends on holder *share*, so growing k
(uniform) or taking all rows (proportional) cannot rescue a trait carried by
few languages — its share is capped by its carriers' language share (worst
capabilities reach only 30–60% of their minima under both). The allocator
instead buys share for exactly those carriers' rows. Languages represented
in the allocator pool saturate at 19–20 of 100: coverage is bought from a
subset of carriers per trait, which is the §3.5(1) mechanism operating
inside the toy.

## Expected draws per capability (allocator, EXPECTED at D=6000)

| L | min | median | max | worst capability vs its minimum |
|---|---|---|---|---|
| 7 | 413.8 | 2,275.9 | 3,517.2 | 2.069× |
| 15 | 240.0 | 2,040.0 | 3,360.0 | 1.200× |
| 30 | 150.0 | 750.0 | 3,150.0 | 1.000× |
| 50 | 225.0 | 450.0 | 3,150.0 | 1.000× |
| 100 | 311.7 | 545.5 | 3,039.0 | 1.039× |

The worst capability sits at its minimum (ratio 1.0 at L=30/50): greedy stops
as soon as minima are met, so pools are near-minimal for the stated floors,
not padded. Medians fall with L because the same 6000 draws spread over more
satisfied capabilities while pool size stays ~constant — holders' shares,
not draws, are reallocated.

## Growth-curve fit (honest reading)

Least-squares slope of log(pool rows) on log(L) over verdict-feasible points:

- **allocator: slope 0.380** over L = 7…100 (5 points; pools 29, 50, 80, 80,
  77 — non-monotone at the top end once the trait inventory saturates at
  L=50; rows/language at L=100 is 0.77). Claim, scoped to this synthetic
  family: pool growth is sublinear (∝ L^0.38) *because* the critical-capability
  set saturates (finite trait inventory + sharing), exactly the §3.5 mechanism.
  It is a five-point fit on nested single-seed universes, not a scaling law.
- **proportional / uniform: slope n/a** — one feasible point each (L=7;
  339.86 and 22.00 rows/language there). Past L=7 they do not merely grow
  superlinearly; they become infeasible at fixed D within the cap (uniform
  at *every* k, since shares are k-independent asymptotically). No
  sub/superlinear claim is made for them beyond that.

Sensitivity not probed here: raising the high-trait count or m values would
push Σm_c toward D and eventually make the allocator itself infeasible at
fixed steps (the §3.5(5) cliff: remedies are more steps, retirement evidence,
or fewer simultaneous donors). In this family Σm_c/D peaks at 0.58.

## Methodology finding: phased greedy (fixed before these numbers)

The first simulation run used a unified one-step gain (coverage + speaker
deficits in one scalarisation). At L=15 it stalled at 40 rows / 10 languages,
infeasible, leaving capability `sˤ` (consolidated, m=15) at zero holders:
its sole carrier was `lang014`, and entering that language cost a −0.75
speaker-entry term against at most +0.8 coverage gain (best true gain over
all candidate rows was −0.073, verified by brute force in the probe).
Speakers are a §3.3 *constraint*, not an objective term, so the allocator now
runs phased greedy (coverage phase, then speaker-repair phase, alternating;
see the module docstring). Regression test:
`test_speaker_entry_does_not_block_coverage`. All numbers above are from the
phased allocator. (Tokens are synthetic; the stall mechanism — entry cost
vs low-vulnerability sole-carrier capability — is allocator logic, not data.)

## Verification (observed outputs)

Unit tests (pure, dev machine), 2026-12-27:

```
$ python3 -m pytest tests/test_replay_allocator.py -q
.................                                                        [100%]
17 passed in 0.23s
```

Cross-check (§5 acceptance (d) mechanics): on a 4-row fixture the allocator
selected a 2-row pool; `exposure_replay.py` run on that pool reproduced its
EXPECTED numbers exactly — allocator `{'a': 600.0, 'zˤ': 600.0}` =
exposure_replay `{'a': 600.0, 'zˤ': 600.0}` (exit 0 both). Determinism
(byte-identical rerun) and the fail-closed exits (2 = missing provenance /
bad config, nothing written; 1 = infeasible, report with deficits and no
pool) are covered by the test suite above.

## Reproduction

From the repository root:

```
python3 -m pytest tests/test_replay_allocator.py -q
awk '/^```python$/{f=1;next} /^```$/{if(f)exit} f' reviews/20261227_macwindow/ALLOCATOR_SIMULATIONS.md > /tmp/alloc_sim.py
python3 /tmp/alloc_sim.py
```

The third command must print `RESULTS_SHA256 924a388cc2d4b8649d619b67b37f950bb411d7b62cb24fdd82d9dcbc918f4cc0`
(the SHA-256 of the canonical results JSON the script emits). Runtime is
~1–2 minutes CPU (row-hit precomputation over 31,764 synthetic rows dominates).

## Appendix: simulation script (verbatim, as run)

```python
#!/usr/bin/env python3
"""Symbolic replay-allocation simulation (NOT retention evidence).

Generates nested synthetic language universes (first L of 100 seeded
languages), then compares three pool policies under the row-uniform
EXPECTED draws law at fixed D=6000 with cap 4000 rows, speaker_min=4,
context_min=2:
  (a) proportional  pool = every candidate row (shares proportional to
                      candidate rows per language)
  (b) uniform       smallest equal rows-per-language k (speaker round-robin
                      selection) satisfying all minima, else infeasible
  (c) allocator     experiments/prosody/replay_allocator.allocate()
All minima/vulnerabilities below are declared SIM ASSUMPTIONS. Run from
the repository root:  python3 sim.py   (prints tables + RESULTS_SHA256)
"""
import hashlib
import importlib.util
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path.cwd()
SPEC = importlib.util.spec_from_file_location(
    "replay_allocator_sim", ROOT / "experiments/prosody/replay_allocator.py")
ra = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ra)
ea = ra.load_exposure_audit2()
er = ra.load_exposure_replay()

D = 6000            # steps=1000, batch=8, donor_share=.25 (6000-draw law)
CAP = 4000          # --max-replay-rows (KAEJ)
SPEAKER_MIN, CONTEXT_MIN = 4, 2
SEED = 20261227

CORE_RAW = ["a", "e", "i", "o", "u", "ə", "b", "d", "p", "t", "k", "m", "n",
            "ŋ", "s", "z", "ʃ", "ʒ", "f", "v", "r", "l", "j", "w"]
TRAIT_RAW = ([b + "ˤ" for b in ["t", "d", "s", "z", "k", "p", "b", "f", "v",
                                "ʃ", "ʒ", "m", "n", "r", "l"]]
             + ["aˠ", "eˠ", "iˠ", "oˠ", "uˠ", "əˠ"]
             + ["q", "ħ", "x", "ɣ", "θ", "ð", "ʕ", "ʔ"])


def _valid(tok):
    return ea.keys(tok) == [tok]


CORE = [t for t in CORE_RAW if _valid(t)]
TRAITS = [t for t in TRAIT_RAW if _valid(t)]
print(f"inventory: core {len(CORE)}/{len(CORE_RAW)} valid, traits {len(TRAITS)}/{len(TRAIT_RAW)} valid; "
      f"dropped traits {[t for t in TRAIT_RAW if not _valid(t)]}")

# --- declared vulnerability classes (SIM ASSUMPTIONS, no measurement) ---
_rngv = random.Random(777)
TRAIT_CLASS = {}
for tr in TRAITS:
    r = _rngv.random()
    TRAIT_CLASS[tr] = ((0.3, 15, "consolidated") if r < 0.5 else
                       (1.0, 60, "medium") if r < 0.8 else (3.0, 300, "high"))
from collections import Counter as _C
print(f"trait classes: {dict(_C(v[2] for v in TRAIT_CLASS.values()))} (consolidated m=15, medium m=60, high m=300)")
VULN_ALL = {}
for seg in CORE:
    VULN_ALL[seg] = {"vuln": 0.3, "min_draws": 15.0, "min_hits": None,
                     "source": "SIM-ASSUMED consolidated maintenance floor (synthetic, unmeasured)"}
for tr, (v, m, label) in TRAIT_CLASS.items():
    VULN_ALL[tr] = {"vuln": v, "min_draws": float(m), "min_hits": None,
                    "source": f"SIM-ASSUMED synthetic trait class={label} (synthetic, unmeasured)"}
CAPS_ALL = sorted(VULN_ALL)

# --- nested synthetic universe: 100 languages generated once, seeded ---
rng = random.Random(SEED)
LANGS = []          # {code, traits, start, count}
rows_all = []
for li in range(100):
    code = f"lang{li:03d}"
    speakers = [f"{code}_sp{s:02d}" for s in range(16)]
    traits = rng.sample(TRAITS, 3)
    n_rows = max(60, min(900, int(round(280 * math.exp(rng.gauss(0, 0.45))))))
    start = len(rows_all)
    for j in range(n_rows):
        tokens = []
        for seg in CORE:
            if rng.random() < 0.35:
                tokens.extend([seg] * rng.randint(1, 2))
        for tr in traits:
            if rng.random() < 0.50:
                tokens.extend([tr] * rng.randint(1, 2))
        tokens.extend(rng.choice(CORE) for _ in range(3))
        rng.shuffle(tokens)
        words, i = [], 0
        while i < len(tokens):
            w = rng.randint(2, 4)
            words.append("".join(tokens[i:i + w]))
            i += w
        rows_all.append({"filename": f"{code}_r{j:04d}.wav", "audio": f"{code}_r{j:04d}.wav",
                         "language": code, "speaker": rng.choice(speakers),
                         "duration": round(rng.uniform(1.5, 7.0), 3), "ipa": " ".join(words)})
    LANGS.append({"code": code, "traits": traits, "start": start, "count": n_rows})
print(f"universe: 100 languages, {len(rows_all)} candidate rows "
      f"(rows/language min {min(x['count'] for x in LANGS)}, median {int(statistics.median([x['count'] for x in LANGS]))}, "
      f"max {max(x['count'] for x in LANGS)}); holder rates: core p=0.35/seg, carried trait p=0.50/row")

print("precomputing row hits/contexts (scan_row over all caps) ...", flush=True)
hits_all, ctx_all = ra.precompute_rows(rows_all, CAPS_ALL, ea)
print("precompute done", flush=True)


def universe(L):
    """(rows, hits, ctx, vulnerability) for the first L languages (nested)."""
    end = LANGS[L - 1]["start"] + LANGS[L - 1]["count"]
    carried = set(CORE)
    for lg in LANGS[:L]:
        carried.update(lg["traits"])
    vuln = {c: VULN_ALL[c] for c in sorted(carried)}
    rows = rows_all[:end]
    hits = [{c: k for c, k in h.items() if c in vuln} for h in hits_all[:end]]
    ctx = [{c: v for c, v in d.items() if c in vuln} for d in ctx_all[:end]]
    return rows, hits, ctx, vuln, carried


def metrics(ev, verdict):
    caps = ev["per_capability"]
    ratios = [p["expected_draws"] / p["min_draws"] for p in caps if p["min_draws"] > 0]
    eds = [p["expected_draws"] for p in caps]
    unsat_caps = sum(1 for p in caps if not p["satisfied"])
    unsat_spk = sum(1 for lp in ev["per_language"].values() if not lp["speaker_min_satisfied"])
    return {"pool_rows": ev["pool_rows"], "verdict": bool(verdict),
            "minima_met": bool(ev["feasible"]), "within_cap": ev["pool_rows"] <= CAP,
            "violations": unsat_caps + unsat_spk, "unsat_caps": unsat_caps,
            "min_ratio": round(min(ratios), 4) if ratios else None,
            "median_ratio": round(statistics.median(ratios), 4) if ratios else None,
            "min_ed": round(min(eds), 1) if eds else None,
            "median_ed": round(statistics.median(eds), 1) if eds else None,
            "max_ed": round(max(eds), 1) if eds else None,
            "langs_in_pool": len(ev["per_language"])}


def uniform_pool(rows, hits, ctx, vuln, L):
    """Smallest k rows/language (speaker round-robin) meeting all minima, else (None, ev_at_kmax)."""
    orders = []
    for lg in LANGS[:L]:
        by_spk = defaultdict(list)
        for idx in range(lg["start"], lg["start"] + lg["count"]):
            by_spk[rows[idx]["speaker"]].append(idx)
        order, ptr = [], {s: 0 for s in by_spk}
        spk_sorted = sorted(by_spk)
        while len(order) < lg["count"]:
            for s in spk_sorted:
                if ptr[s] < len(by_spk[s]):
                    order.append(by_spk[s][ptr[s]])
                    ptr[s] += 1
        orders.append(order)
    kmax = min(CAP // L, min(x["count"] for x in LANGS[:L]), 400)
    caps = sorted(vuln)
    H = {c: 0 for c in caps}
    S = {c: 0 for c in caps}
    ctxs = {c: set() for c in caps}
    spk_by_lang = defaultdict(set)

    def feasible_now(n):
        if n == 0:
            return False
        for c in caps:
            if D * H[c] / n < vuln[c]["min_draws"] - 1e-9:
                return False
            if len(ctxs[c]) < CONTEXT_MIN:
                return False
        return all(len(spk_by_lang[lg["code"]]) >= SPEAKER_MIN for lg in LANGS[:L])

    found_k = None
    for k in range(1, kmax + 1):
        for oi, order in enumerate(orders):
            idx = order[k - 1]
            for c, kk in hits[idx].items():
                H[c] += 1
                S[c] += kk
                ctxs[c].add(ctx[idx][c])
            spk_by_lang[LANGS[oi]["code"]].add(rows[idx]["speaker"])
        if feasible_now(k * L):
            found_k = k
            break
    k_use = found_k if found_k is not None else kmax
    selected = [idx for order in orders for idx in order[:k_use]]
    ev = ra.evaluate_pool(selected, rows, hits, ctx, vuln, D, SPEAKER_MIN, CONTEXT_MIN, er)
    return found_k, ev


def loglog_slope(points):
    if len(points) < 2:
        return None
    xs = [math.log(p[0]) for p in points]
    ys = [math.log(p[1]) for p in points]
    mx, my = statistics.mean(xs), statistics.mean(ys)
    den = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den else None


# --- main comparison ---
LS = [7, 15, 30, 50, 100]
results = {}
print("\nper-universe sizes (nested; carried traits saturate as L grows):")
print(f"{'L':>4} {'cand_rows':>9} {'distinct_traits':>15} {'caps':>5} {'sum_m':>7} {'langs/trait':>11}")
for L in LS:
    end = LANGS[L - 1]["start"] + LANGS[L - 1]["count"]
    carried_traits = {t for lg in LANGS[:L] for t in lg["traits"]}
    sum_m = sum(VULN_ALL[c]["min_draws"] for c in set(CORE) | carried_traits)
    print(f"{L:>4} {end:>9} {len(carried_traits):>15} {len(CORE) + len(carried_traits):>5} "
          f"{int(sum_m):>7} {3 * L / max(1, len(carried_traits)):>11.2f}")
    results[f"L{L}_universe"] = {"cand_rows": end, "distinct_traits": len(carried_traits),
                                 "sum_min_draws": int(sum_m)}

print("\nstrategy comparison (verdict = minima met AND pool within 4000-row cap):")
print(f"{'L':>4} {'strategy':<12} {'pool_rows':>9} {'verdict':>7} {'viol':>20} {'min_ratio':>9} {'med_ratio':>9} {'langs_in':>8}")
for L in LS:
    rows, hits, ctx, vuln, _carried = universe(L)
    # (a) proportional: every candidate row
    ev_a = ra.evaluate_pool(range(len(rows)), rows, hits, ctx, vuln, D, SPEAKER_MIN, CONTEXT_MIN, er)
    ma = metrics(ev_a, ev_a["feasible"] and ev_a["pool_rows"] <= CAP)
    results[f"L{L}_proportional"] = ma
    # (b) uniform per language
    found_k, ev_b = uniform_pool(rows, hits, ctx, vuln, L)
    mb = metrics(ev_b, found_k is not None)
    mb["k"] = found_k
    results[f"L{L}_uniform"] = mb
    # (c) allocator
    alloc = ra.allocate(rows, hits, ctx, vuln, D, SPEAKER_MIN, CONTEXT_MIN, CAP, er)
    mc = metrics(alloc["evaluation"], alloc["feasible"])
    mc["unknown"] = alloc["unknown_capabilities"]
    results[f"L{L}_allocator"] = mc
    for name, m in (("proportional", ma), ("uniform", mb), ("allocator", mc)):
        print(f"{L:>4} {name:<12} {m['pool_rows']:>9} {str(m['verdict']):>7} "
              f"{str(m['violations']) + ' (caps ' + str(m['unsat_caps']) + ')':>20} "
              f"{m['min_ratio']:>9} {m['median_ratio']:>9} {m['langs_in_pool']:>8}", flush=True)

print("\ngrowth fits on verdict-feasible points (log pool_rows vs log L):")
for name in ("proportional", "uniform", "allocator"):
    pts = [(L, results[f"L{L}_{name}"]["pool_rows"]) for L in LS if results[f"L{L}_{name}"]["verdict"]]
    slope = loglog_slope(pts)
    slope_s = f"{slope:.3f}" if slope is not None else "n/a (<2 feasible points)"
    per_lang = pts[-1][1] / pts[-1][0] if pts else None
    print(f"{name}: feasible L={[p[0] for p in pts]}, loglog slope={slope_s}"
          + (f", rows/language at largest feasible L={per_lang:.2f}" if per_lang else ""))

print("\nallocator expected draws per capability (EXPECTED, D=6000):")
for L in LS:
    m = results[f"L{L}_allocator"]
    print(f"L={L}: min {m['min_ed']} median {m['median_ed']} max {m['max_ed']} draws; "
          f"worst ratio {m['min_ratio']}x its minimum")

canon = json.dumps(results, sort_keys=True, ensure_ascii=False)
print(f"\nRESULTS_SHA256 {hashlib.sha256(canon.encode('utf-8')).hexdigest()}")
print("SIMJSON " + canon)
```
