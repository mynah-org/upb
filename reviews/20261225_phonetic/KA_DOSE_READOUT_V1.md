# Georgian ejective screen — dose readout v1 (2026-12-26)

Instrument: frozen per-place domain-adapted probes (lab/cor v1
RT-positives; vel v2 real+RT-positives; negatives RT ASP/VOI + TTS-PT
plain), prereg v2 primary contexts (intervocalic+initial), letter-route
IPA panel `ka_panel.jsonl` (prompt≠target; single pseudo-speaker
female_dev). All doses share the same 57/100 aligned items
(alignment coverage 0.57 at every dose — readout extractor bound;
token counts identical per class across doses, paired comparison).

## Dose curve (EJ recall; ASP/VOI false-alarm rates in ka generations)

| dose | lab EJ (n=16) | lab ASP-FA | lab VOI-FA | vel EJ (n=14) | vel ASP-FA | vel VOI-FA | cor EJ* (n=30) | cor ASP-FA |
|---|---|---|---|---|---|---|---|---|
| parent (D3a) | .062 | .077 | .040 | .143 | .508 | .036 | .567 | .341 |
| D100 | .125 | .192 | .000 | .286 | .079 | .000 | .167 | .182 |
| D250 | .375 | .038 | .020 | .071 | .063 | .018 | .333 | .182 |
| D500 | .375 | .038 | .007 | .286 | .032 | .018 | .600 | .068 |
| D1000 | .625 | .077 | .000 | .500 | .016 | .000 | .733 | .182 |

*coronal exploratory (codec-tier measurer below gates).

Receipts: `readout_{parent,d100,d250,d500,d1000}_v1.json` (KAEG/ on
dgx1; copies in this directory).

## Gate reading (prereg v2 §H1, per place)

- Recall leg (≥.40): lab passes at D1000 (.625); vel passes at D1000
  (.500). D250/D500 point recalls (.375 lab) below .40; Δ-vs-parent
  point +.31 but the preregistered Δ leg is vs FS0 with
  sentence-cluster bootstrap CI-lo ≥ +.20 — not yet computable
  (FS0R generations queued 2026-12-26; ka_readout reports Wilson
  per-rate CIs only, n=14–16 tokens → Δ CIs wide regardless).
- FA legs (measurer-side, frozen at validation): RT-ASP tier lab/vel
  pass; TTS-plain FA lab .02 / vel .00 ≤ .10 ✓. Generation-domain
  ASP-FA at D1000: lab .077, vel .016 — both ≤ .10.
- Notable: parent velar ASP-FA .508 (aspiration shortcut realized in
  ka generations by the untrained parent) collapses to ≤.08 from
  D100 onward — ka training first teaches *not* to realize plain
  aspirated velars as ejectives, then ejective recall rises.
- STOP-flat: not triggered (recall rises 250→1000 at both places).

## FS0 continuation control (added 2026-12-26)

FS0 = same parent/recipe/seed with replay only (no ka donor), same
doses (`readout_fs0_d{100,250,500,1000}_v1.json`):

| dose | lab EJ donor | lab EJ FS0 | Δlab | vel EJ donor | vel EJ FS0 | Δvel | vel ASP-FA FS0 |
|---|---|---|---|---|---|---|---|
| 100 | .125 | .188 | −.063 | .286 | .214 | +.071 | .365 |
| 250 | .375 | .062 | +.312 | .071 | .071 | .000 | .349 |
| 500 | .375 | .125 | +.250 | .286 | .000 | +.286 | .413 |
| 1000 | .625 | .188 | +.437 | .500 | .071 | +.429 | .429 |

At D1000 both Δ points ≥ +.30 (preregistered point threshold met);
the CI-lo ≥ +.20 leg is NOT established: token counts are 14–16 per
place, Wilson CIs overlap, and ka_readout does not compute the
paired sentence-cluster bootstrap the prereg specifies. Velar
ASP-FA: FS0 stays at parent level (.35–.43) at every dose while
donor training suppresses it to ≤.08 — the descriptor-suppression
effect is donor-attributable, not continuation drift.

## Not yet measured (prereg legs outstanding)

- Δ-vs-FS0 CI-lo leg (paired bootstrap) — point Δ met at D1000 only.
- H2 retention/EOS/replay legs on PT+AR panels (generations queued as
  KARET/KARET2 entries; DE/ES/PV outstanding).
- H2 retention panels (DE/ES/PT/AR/PV vs parent), EOS guardrail per
  dose, replay-stop FA leg (ES/PT plain, DE aspirated).
- Manski worst-case bounds over the 43% unaligned items; single
  pseudo-speaker panel; letter-route IPA (not MIT frontend).

## Interim reading

At marking level and within this instrument's limits, 1000 steps of
Georgian donor training with verified replay produces ejective
realizations at labial and velar places that the untrained parent
does not (recall .625/.500 vs .062/.143), with false-alarm rates
staying low. This is a screen result only: it promotes nothing,
authorizes no second seed until H2 + FS0 legs are measured, and
supports no language-acquisition claim beyond the two primary places
in this panel/speaker scope.
