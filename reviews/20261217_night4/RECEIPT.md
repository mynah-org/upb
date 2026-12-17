# Night-4 receipt — 2026-12-17 (EOS repair recovery + D1 screens + tool)

## Historical EOS repair (recovered verbatim)

`reviews/20261217_eosrepair/REPORT.md`. November was three interventions;
only **D1** "improved termination sensibly": refit ONLY the linear EOS
head by logistic regression on the checkpoint's own free-running
CFG-combined states (L2 1e-3 toward original head, item-balanced,
conservative audio labels, bias shift calibrated on separate split) →
Mixed21 caps .196/.149→0, wasted seconds →0.01–0.02/item, WER/CER and
contrasts unchanged. E4 (+1 EOS pad slot) was carried into UPB-native
already. D1 was never adopted beyond Mixed21 (Mixed23 trained from
unrepaired R2 raw — genealogy preserved in report).

## Upstream audit (Kyutai Pocket-TTS)

`reviews/20261217_upstream/REPORT.md`: foundation tree on workers is
current (9c26eb08, v4.0.1) but UPB serving bypasses most fixes (#319
min-6-frames guard absent in pinned evaluator + inference, #334 prompt
pause-end bypassed). Mixed21 actually shipped #309 bucketing + #311
robustness. Single missing-upstream candidate flagged: target-end-truth
lineage (#244→#394/#397→#353) absent in UPB whole-file targets.

## D1 screens on UPB-native (this session)

| checkpoint | fit regimes | PV caps | target PER Δ | verdict |
|---|---|---|---|---|
| B3@500 v1 (PV only) | PV | 10→0 | FR +0.121 ✗ | regime failure |
| B3@500 v2 (PV+FR, hard negs) | PV+FR | 10→0 | FR +0.0035 ✓ | PASS |
| PTACQ@500 | PV+PT | 12→0 | PT +0.005 ✓ / FR(unseen) +0.13 ✗ | scope failure |
| DEACQ@500 (healthy ctrl) | PV+DE | 1→0 | DE +0.042, PV +0.037 ✗ | HARM |
| T3C2@500 | PV+FR | 5→0 | FR +0.0055 ✓ | PASS |

Selection bias is severe (PV labelled share: hi/xh 5%, yo 16% vs it 89%)
and is now reported per language by the tool. Offline replay screens
agree with free-running outcomes in all five cases.

## Official tool (eos_repair.py)

`experiments/prosody/eos_repair.py` — diagnose/fit/validate/export/pipeline
with fail-closed gates (Neon #6a fixes applied; #6b review pending at
close). Diagnose-first is mandatory: the DE control proves refit harms
healthy checkpoints. Coverage contract (covered/unvalidated languages,
held-out guardrail, duration range, two-stage export label) encoded.
Deployed symmetric (sha 3470929d… both workers); status Experimental
pending Neon #6b + worker pipeline smoke on a fresh checkpoint.

## Pocket Duplex interface

Verified independently (subagent, `reviews/20261217_duplex/REPORT.md`):
sw-KE <unk> does NOT affect any UPB historical class (external ASR path;
UPB inventories 0 unknown symbols). One latent gap: evaluator does not
surface hybrid unknown_symbol counts — hardening noted for tooling.

## Also this session

SEQ preservation screen (capability replay / encoder freeze / EOS anchor
all fail gates), dose×content attribution (FRNAS caps 7/7, PT caps 11/12,
T3 structure proven), PT anchor-transfer falsified at Stage-1 @100
(−0.006 ns), PT nasal cell INCONCLUSIVE, Tamil held (floor invalid).
Details in night-3 receipt + §§33–42 of SUPERVISED_TRACK.

## Not verified

- Neon #6b verdict on tool gates/tests (running at close).
- Full pipeline (dump→export) execution via the official tool on a fresh
  checkpoint; repeat-repair accumulation across generations.
- D1 validity beyond cfg=2 serving (valid_for enforced in export).
