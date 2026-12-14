# Prosody A0/A1 worker smoke result

Date: 2026-12-14. This is implementation and execution evidence, not a
scientific confirmation or a release result.

## Authorised block and identity

- Code revision: `506c7da` for the bounded smoke; source-gate revision:
  `3870183`.
- Receipt: `cb5688351f5a549464535974c38083724c7e593deb91730c7f40b72f20eb4d09`.
- Train manifest (both arms):
  `5c1a759f641adfcbd5c4962a42db55a2bdbedd9d220c54248b04199baf0f12de`.
- Dev manifest (both arms):
  `6dd8fb93a14d7916bd9907458589cc641839281cff11d84ade6a2be4e6b4e704`.
- The A0/A1 manifests are byte-identical; only the boundary mode differs.

## Smoke outcomes

| arm | worker | steps | queue status | train rows | effective dev rows | boundary events / known (train) | checkpoint SHA-256 |
|---|---|---:|---|---:|---:|---:|---|
| A0 | DGX | 10 | PASS | 11,412 | 142 | 0 / 0 | `b71da9d3a889c9ba00b5a50521c5bbea3e0242a5ad93fd8885801b59f9545f1b` |
| A1 | DGX2 | 10 | PASS | 11,412 | 142 | 11,807 / 97,588 | `1d9a07cbd6524a1287ea4da37a03a4cca1e19ee2716d53dbb3ea91671dd1744e` |

The seven-language row counts were identical in both configurations. A1 also
recorded 115 boundary events and 923 known positions in the effective dev
subset. No rows were dropped by the prompt, length or host filters.

At step 0, A0 and A1 dev losses matched to approximately 1e-10 (including
conditional and unconditional values), demonstrating matched initialization on
the worker path. A1's five appended boundary columns were non-zero at step 10,
so the typed lane reached the optimizer; this alone says nothing about whether
it learned useful prosody.

## A1 readout

The dependent generation-only readout passed after two preserved technical
retry records for the staging export. The final result hash is
`974fa94a066ecadd396a1d0d016a505aff7e4234589b003f74aa748203a01580`.

- evaluator contract: PASS;
- backbone, parent, encoder, prompt and training-source identity: PASS;
- generation parity: PASS, `max_abs_latent_diff=0.0`;
- typed boundary events in the panel: 5;
- panel: seven selected rows, one per language, so all acoustic summaries are
  exploratory only.

The observed duration ratios were heterogeneous across this tiny panel
(median overall ratio about 0.506); this is not evidence for or against the
prosody hypothesis. The preregistered pause, speech-rate, completeness and
phonetic non-regression measures require the full matched readout.

## Full pair status

After the smoke and source-gate PASS, the owner-authorised 8,000-step pair was
queued with explicit ledger binding and a 1.90 GPU-h estimate per arm:

- `SA-PROSODY-A0-FULL-R1-3870183` — DGX, RUNNING;
- `SA-PROSODY-A1-FULL-R1-3870183` — DGX2, RUNNING.

The earlier full-entry failures were technical gate-path failures before the
trainer started (first stale ledger selection, then the legacy source-path
resolver). They consumed no training steps and remain in the queue history.
