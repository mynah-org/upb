# Composer LOCO residual audit — plan for the available PXZS caches (2026-12-26)

Status: Mac-only prep. Zero SSH/network used; nothing run on a worker.
Deliverables in this directory: `composer_residual_audit.py` (numpy only),
`test_composer_residual_audit.py` (synthetic, run locally — §8).

Sources read in full: `reviews/20261226_archwindow/COMPOSER_AUDIT.md`
(including the Neon High amendment), `upbn/encoder.py` `front()` (lines
184–196, 434–452), `PLAN.md` §13.6–13.7 (lines ~913–1048),
`reviews/20261226_macwindow/COMPOSITIONAL_DESIGN.md` §2.2–2.3, §6.

## 1. The reopening condition vs what PXZS caches are

Neon High's condition for reopening the dropped bilinear-encoder proposal
(`COMPOSER_AUDIT.md` amendment, verbatim substance): a real-data LOCO
residual audit on cached **multi-modifier** features (**≥3 modifiers**,
real `phonetics_v2` vectors): additive vs `mod_gate` vs `inter`-MLP
(dropout) vs regularised bilinear; bilinear reopens only if it beats
`inter`-MLP by **≥15% relative LOCO MSE without regressing additive-only
pairs**.

The caches that actually exist (`~/upb-runtime/exp/nc1/PXZS{1,2,4}/` on the
workers) do not match that specification on three counts:

| requirement | PXZS caches |
|---|---|
| ≥3 modifiers | **1 modifier**: pharyngealisation `ˤ` (U+02E4) only |
| real `phonetics_v2` feature vectors at the encoder front | **h16 probe features** of generated audio (16-D, downstream of everything) |
| additive-only *pairs* (modifier×modifier) | no pairs exist; there is one modifier |

**Verdict, stated plainly: Neon's ≥15% reopening condition is NOT
assessable from these caches, in either direction.** A result here can
neither reopen the bilinear encoder experiment nor close it. What the
caches *do* support is a narrower, still useful audit (§2–§4): does the
`ˤ` delta transfer additively across hosts **in h16 probe space**, per
seed? That question is worth answering because PLAN §13.7 predicts a
specific answer pattern (encoder identical across seeds, acoustics differ
2–4× ⇒ any h16 host-dependence should be seed-variable and
backbone-driven), and because a strongly gate-shaped h16 delta would
motivate collecting the ≥3-modifier encoder-side audit Neon actually
asked for. The decision rule in §4 is written to that ceiling and no
higher.

## 2. Estimand limits — what an h16 decomposition can and cannot say

The causal chain from IPA to an h16 vector is:

```
IPA segment ──► encoder front() ──► context blocks ──► fixed-norm renorm
            ──► backbone (flow LM) ──► waveform ──► codec 12.5 fps
            ──► probe ──► h16 (16-D) per generated token
```

Measured facts that bound every reading (PLAN §13.6/§13.7):

- The encoder front is already near-additive: leave-one-phone-out cosine
  0.992 at the front (PLAN §13.6); in block C1 the gate is 0.89 on **every**
  host and the modifier direction is cosine 0.97–1.00 across hosts, at its
  random-init norm, essentially unlearned (PLAN §13.7 point 1).
- With (near-)identical encoder inputs, generated acoustics differ 2–4×
  across seeds (PLAN §13.7 point 2). The zˤ erosion cliff is host-specific
  in acoustics but not in encoder input (PLAN §13.7 points 3–4).

Therefore, precisely:

**An h16 delta decomposition CAN say:**
1. Whether, in probe-feature space, the generated-audio effect of `ˤ`
   (modified − plain, per host) is constant across hosts (additive
   transfer), scalar-gated by host coordinates, or bilinear-shaped — per
   seed, on the hosts PXZS generated.
2. Whether that geometry is stable across seeds PXZS1/2/4. PLAN §13.7
   predicts it should **not** be (identical encoder, divergent backbone
   use); seed stability/variability of the h16 result is itself a
   diagnostic of backbone-side vs probe-side origin.
3. Which hosts are hardest to predict from the others (per-host relMSE),
   i.e. where transfer breaks in generated audio.

**It CANNOT say:**
1. **Anything direct about encoder composition.** `front()` composition
   (additive core + `mod_gate` + `inter`, `encoder.py:444-452`) is upstream
   of the backbone, codec and probe; host-dependence in h16 can be created
   or destroyed downstream. Finding gate-shaped h16 deltas does not show
   the encoder needs a gate/bilinear term; finding additive h16 deltas does
   not vindicate the encoder either (a probe can linearise).
2. **Anything about other modifiers** (ejective, aspirated, long, …) or
   about modifier×modifier interactions — only `ˤ` exists in these caches.
3. **Anything about real speech.** h16 features are of *generated* tokens;
   no real-zˤ calibration is in scope (cf. PLAN §13.6 realcal row).
4. **Anything pooled across seeds.** PXZS1/2/4 are different checkpoints;
   pooling their tokens would mix exactly the seed dispersion §13.7
   identifies as signal. The script audits per file and never pools.

Claim ceiling for any result: *marking-space transfer geometry of one
modifier in generated audio, per seed.* In the evidence classes of
`AGENTS.md`: a measured result at that ceiling; INCONCLUSIVE for the
encoder-composition question Neon posed.

## 3. Audit design (as implemented)

Reconstruction per seed file (exactly as briefed):

- **Host proxy** `p_h` = mean h16 of unmodified host tokens.
- **Host delta** `D_h` = mean h16 of modified (strength-1) host tokens − `p_h`.
- Tokens are the unit for fitting (per-token delta = modified h16 − `p_h`);
  hosts are the unit for LOCO folds.

LOCO here is **leave-one-combination-out**: the held-out host's *modified*
tokens are excluded from fitting; its *plain* tokens are used (they define
`p_h`) — this mirrors the composition question (host known, combination
unseen), cf. `COMPOSITIONAL_DESIGN.md` §3.2 LOHO semantics. It is not
leave-one-host-out in the stronger sense of hiding the host entirely;
with no plain tokens there is no baseline to predict from, and the
question would be meaningless for these caches.

Forms (all predict a delta vector for the held-out host from its proxy and
training-host deltas; prediction = `p_h + delta`):

| form | model | approximation vs the real mechanism |
|---|---|---|
| (a) additive | mean training delta | — (the transfer assumption itself) |
| (b) gated | `2·D̄·σ(α·z_h+β)` per dim, GD fit, init = (a) | miniature of `mod_gate` shape (`encoder.py:446`); real gate is `σ(W·core)` full-matrix on a 256-D core, here diagonal on standardised 16-D proxy |
| (c) inter-MLP | closed-form ridge on `[z_h, D̄]` → residual `delta−D̄`, λ=1 fixed | **linear surrogate**: real `inter` is GELU MLP 129→32→256 with dropout 0.3 (`encoder.py:448-451`); no nonlinearity, no dropout ⇒ lower bound on the family's expressivity, unfitted shrinkage. Read as "linear inter", not "the inter" |
| (d) bilinear | ridge on `outer(z_h, D̄)` → residual, λ by inner LOCO over training hosts only | **regularised full bilinear**, not fitted low-rank `U((V·core)⊙E[m])`; shrinkage limits effective rank; λ→∞ recovers (a) exactly |

Metrics per held-out host and token-weighted aggregate: **relMSE** =
SSE(predicted vs true modified tokens) / SSE(host-proxy-only vs true
modified tokens) (1.0 = predicts no modifier effect, 0 = perfect), and
mean per-token **cosine** between predicted and true delta vectors.
The script also reports, per form-fit, the chosen λ (d) / gate parameters
(b), and the list of hosts where (d) regresses against (a).

Fail-closed behaviour (loader + audit): missing segment field, missing or
ambiguous numeric-vector (h16) field, inconsistent vector dim, non-numeric
strength, no strength-1 modified tokens, or <3 usable hosts all raise
`AuditError` with the observed schema/hosts listed — the CLI exits 2 and
writes nothing. Worker's PXZS schema was **not** inspected from this Mac;
field detection is defensive by design (§6), and §5 lists the inventory
the coordinator must confirm on the worker first.

## 4. Decision rule (scoped; pre-registered here, before any worker run)

The original Neon condition (≥15% over inter-MLP, no additive-pair
regression, ≥3 modifiers, encoder vectors) is **not assessable** with
PXZS caches (§1) — with a single modifier there are no modifier pairs, so
"additive-pair regression" has no referent; it is operationalised below
as per-host additive regression on the single `(host, ˤ)` contrast. The
**scoped analogue**, assessable from these caches:

> **Host-dependent-delta reading (audit-level only)** iff, in at least
> **2 of the 3 seeds** (audited separately, §2 point 4):
> (i) aggregate relMSE (d) ≤ 0.85 × aggregate relMSE (c) — the ≥15% form,
> carried over unchanged; **and** (ii) no held-out host regresses:
> per-host relMSE (d) ≤ per-host relMSE (a) for every host in that seed;
> **and** (iii) (d) is not beaten by the gated form (b) on aggregate
> relMSE in that seed — if (b) ≤ (d), the reading is *gate-shaped*
> host-dependence, and a bilinear-specific claim fails even if (i)–(ii)
> hold.

Ceilings and follow-ups, whichever way it goes:

- If the rule fires: the conclusion is "the `ˤ` delta in generated-audio
  h16 space is host-dependent in a bilinear-shaped (or gate-shaped) way,
  stable across ≥2 seeds" — **not** a reopening of the bilinear encoder
  LAN experiment. The next step it would justify is collecting Neon's
  actual condition: a ≥3-modifier LOCO audit on real `phonetics_v2`
  vectors at the encoder front (0 GPU-h, worker CPU), where the ≥15%
  rule then applies as written. Training stays un-queued until that
  audit fires.
- If (a) is best or within noise in all seeds: scoped NEGATIVE for the
  tested form only — "no host-dependence beyond additive in h16 space
  for `ˤ` on these hosts/seeds". Consistent with PLAN §13.7 (encoder
  near-additive; any failure is backbone-side), but not evidence about
  the encoder front or other modifiers.
- If seeds disagree (rule fires in 1 of 3, additive in others): report
  per-seed, INCONCLUSIVE at audit level; seed dispersion is the finding
  (cf. §2 point 2), not a licence to pool.

No threshold here may be adjusted after seeing worker results; a changed
rule is a new pre-registration, recorded as such.

## 5. Cache inventory — questions for the coordinator on the worker

Answer/record each item (exact commands in §7) **before** running the
audit; the loader fails closed rather than guess, so surprises here are
cheap now and blocking later.

1. **Probe file schema** (`gen_*_probe.json`): top-level type (list vs
   object), row-container key if any, and the exact row keys. Specifically:
   the h16 vector field name and dim; the segment-label field name; a
   strength/dose field (present? on which rows? values?); a sentence/item
   id field; score fields (needed? no — audit uses h16 only, but record
   which score is the target-class posterior for provenance).
2. **Token files** (`gen_*_tokens.jsonl`): do they carry h16, or only
   labels/scores? If labels/scores only, they are not audit inputs.
3. **`id_*.jsonl` files**: do they carry h16/features, or only recogniser
   decode labels (as PLAN §13.6 suggests)? Only files passing the loader's
   field detection are audit inputs; record which files qualify.
4. **Panel split**: is each seed's probe data in one file, or split by
   panel (`zx`/`sx`/`hx`)? If split, the audit runs per file and hosts
   will not combine across panels (§3). Coordinator decision, recorded
   in the run provenance: either audit per panel-file, or concatenate the
   same seed's panel rows into one `{"tokens": [...]}` file first. Never
   concatenate across seeds.
5. **Census per seed**: token counts by segment, plain and modified —
   in particular whether plain twins (z, s, ð, t, r, …) were generated in
   the same caches as their emphatics (host proxies need them), and how
   many usable hosts (both sides) each seed file has. Expect ðˤ ≈27
   generated tokens/seed (PLAN §13.6); tˤ/rˤ counts unknown from here.
   If a seed file has <3 usable hosts the audit refuses that file —
   record it as a census finding, do not lower `--min-hosts` silently
   (any lowering is a re-registration, §4).
6. **Strength values present**: which strengths occur for modified
   segments? The audit uses strength exactly 1 (others counted and
   excluded, reported in `census`). If no strength field exists, all
   suffixed tokens are treated as strength 1.
7. **h16 provenance**: which probe/checkpoint produced h16, is it the
   same probe for all three seeds, and is any normalisation applied
   before export? (Affects cross-seed comparability of the *reading*,
   not the per-seed audit arithmetic.)
8. **Dim consistency**: h16 dim identical across all files/seeds?
9. **File receipts**: SHA-256 and byte size of every audit input file,
   recorded with the results JSON (§7).

## 6. Loader behaviour (defensive by construction)

`load_probe_file` accepts JSON or JSONL; top-level list, or object with a
row list under `tokens|rows|items|per_token|records|data` (or a single
list-valued key). It then detects, over the first 200 rows: segment key
(first of `segment, seg, token, tok, phone, label, ipa, text` present in
every sampled row); h-vector key (must be the unique candidate holding a
consistent-dim numeric vector in every sampled row — two different-dim
vector fields ⇒ refuse); strength key (widest-coverage of
`strength, scale, dose, mod_strength`; rows lacking it get strength
=None ⇒ label-only treatment); sentence-id key (detected and reported,
not required). Every refusal prints the observed keys. Hosts missing a
side and strength≠1 modified tokens are excluded **and counted** in the
output (`census.excluded_hosts`, `n_mod_strength_other_excluded`), never
dropped silently. If the real PXZS schema falls outside these candidates,
the refusal message says so; the fix is a reviewed loader patch, not a
worker-side workaround.

## 7. Exact worker commands (coordinator executes; CPU only, 0 GPU-h)

Preconditions per `AGENTS.md`: worker idle for the deploy path used; every
CPU Python job on a worker goes through `$STAGE/cpu.sh`; SHA-256 of the
deployed script recorded on the worker and matched to the Mac-reviewed
revision (rule 10). Run §7.1 inventory first; audit inputs are whichever
files pass it.

### 7.1 Inventory (read-only)

```bash
R=~/upb-runtime/exp/nc1
ls -la "$R/PXZS1" "$R/PXZS2" "$R/PXZS4"
sha256sum "$R"/PXZS*/gen_*_probe.json "$R"/PXZS*/gen_*_tokens.jsonl "$R"/PXZS*/id_*.jsonl 2>/dev/null
for f in "$R"/PXZS1/gen_*_probe.json; do echo "== $f"; head -c 800 "$f"; echo; done
head -2 "$R/PXZS1/gen_zx_tokens.jsonl" 2>/dev/null; head -2 "$R/PXZS1/id_zx.jsonl" 2>/dev/null
$STAGE/cpu.sh python3 - "$R" <<'EOF'
import json, sys, collections, pathlib
R = pathlib.Path(sys.argv[1])
for d in sorted(R.glob("PXZS*")):
    for f in sorted(d.glob("gen_*_probe.json")):
        try:
            payload = json.loads(f.read_text())
        except Exception:
            payload = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        rows = payload if isinstance(payload, list) else next(
            v for k, v in payload.items() if isinstance(v, list))
        keys = sorted({k for r in rows[:200] for k in r})
        vecs = {k: len(rows[0][k]) for k in rows[0]
                if isinstance(rows[0].get(k), list) and rows[0][k]
                and isinstance(rows[0][k][0], (int, float))}
        segk = next((k for k in ("segment","seg","token","tok","phone","label","ipa","text")
                     if k in rows[0]), None)
        census = collections.Counter(str(r.get(segk)) for r in rows)
        strengths = collections.Counter(
            str(r.get("strength", r.get("scale", r.get("dose")))) for r in rows)
        print(f.name, "top=", type(payload).__name__, "n=", len(rows),
              "keys=", keys, "vecfields=", vecs, "segkey=", segk)
        print("  census:", dict(sorted(census.items())))
        print("  strengths:", dict(sorted(strengths.items())))
EOF
```

Record the output verbatim with the run receipts (answers §5 Q1–Q9).
This inspected schema — not this plan's guesses — is what confirms
which files are audit inputs.

### 7.2 Deploy + run

```bash
# Mac: sha256 of the reviewed script (record), copy to the worker staging tree
shasum -a 256 reviews/20261226_night/composer_audit/composer_residual_audit.py
# Worker, after copy: must match exactly
sha256sum "$STAGE/composer_audit/composer_residual_audit.py"
# Worker run (one probe file per invocation argument-set; per-seed, never pooled).
# Adjust file list to §7.1 findings; if panel-split, see §5 Q4 decision first.
$STAGE/cpu.sh python3 "$STAGE/composer_audit/composer_residual_audit.py" \
  ~/upb-runtime/exp/nc1/PXZS1/gen_zx_probe.json \
  ~/upb-runtime/exp/nc1/PXZS2/gen_zx_probe.json \
  ~/upb-runtime/exp/nc1/PXZS4/gen_zx_probe.json \
  --json-out ~/upb-runtime/exp/nc1/PXZS/composer_loco_results.json
```

Exit 2 with `AUDIT REFUSED …` = fail-closed stop: record the message, fix
the schema understanding or loader (reviewed patch), re-run. Do not edit
thresholds to make it pass. Copy back **only** `composer_loco_results.json`
plus the §7.1 inventory output and SHA-256 receipts (no audio, weights, or
token caches leave the worker for this audit).

## 8. Synthetic validation (run on this Mac, 2026-12-26)

`python3 test_composer_residual_audit.py` → exit 0, verbatim:

```
[gate]     relMSE additive=0.3052 gated=0.0158 inter=0.2338 bilinear=0.2235
[additive] relMSE additive=0.0116 others={'b_gated': 0.0117, 'c_inter_ridge': 0.0119, 'd_bilinear': 0.0116}
ALL TESTS PASS
```

Planted gate (per-dim sigmoid on standardised host proxy, the gated
form's own family): gated 0.0158 vs additive 0.3052 — recovered, as
required; note the bilinear surrogate (0.2235) does **not** capture a
sigmoid gate well, which is exactly why §4(iii) separates gate-shaped
from bilinear-shaped readings. Pure additive: additive 0.0116, best
other 0.0116 — not beaten by >2%, as required. The test also covers
fail-closed missing-field and <3-host refusals and a loader round-trip
(strength≠1 exclusion counted). Two loader bugs were found and fixed by
this test during preparation (strength-key detection when plain rows omit
the key; per-row key absence) — recorded here because the test exists to
catch exactly that class. A separate CLI smoke run on synthetic
PXZS-shaped files (5 hosts × 30+30 tokens, gate-planted) exercised
`--json-out` end-to-end; it is a smoke test of plumbing only and its
numbers are not results.

## 9. NOT verified

- **Worker cache schemas, file names, contents, counts** — nothing on
  either worker was inspected from this Mac (zero SSH). §5 is the
  inventory to close this; §7.1 commands are unrun.
- h16 provenance for PXZS (which probe, normalisation, per-seed identity)
  — §5 Q7. PLAN §13.6/§13.7 describe probe exports and per-token files
  (`id_zx.jsonl` etc.) but do not state the h16 field's exact semantics;
  the audit's estimand (§2) assumes "16-D probe features of generated
  tokens" as briefed.
- Whether plain twins for every modified host exist in the same caches
  (host-proxy availability, §5 Q5) — if z/s plain tokens are absent, those
  hosts drop out via `excluded_hosts` and the usable-host count may fall
  below 3, in which case the audit **refuses** and the correct response
  is a census finding, not a relaxed threshold.
- Form (c)/(d) are documented surrogates (§3), not the deployed `inter`
  MLP or a fitted low-rank bilinear; no worker result from this script
  may be quoted as a measurement of `encoder.py:448`'s `inter` term.
- The gated form's gradient fit is deterministic but untested on real
  h16 scales (feature magnitudes far from synthetic N(0,1) could slow
  convergence within the fixed 400 iterations; `fit_info` in the output
  JSON records α/β per fold so a non-converged fit is visible).
- No GPU work is proposed or costed here; §7 is CPU-only.
