# G2PMT-PREFLIGHT (DGX2 weekend track, DGX2_QUEUE.tsv order 3) - 2026-12-04 ~21:25 UTC, CPU only

Verdict: PASS (both arms integrity PASS; training may start)

| check | result |
|---|---|
| arms/PREP_PASS | present (2026-12-04T20:28:12+01:00), PREP.log ends PREP_ARMS_DONE, FINALIZE_3cab5b8.log ends FINALIZE_PASS |
| manifests mixed23_data_N_v2_3cab5b8/{OLD,NEW}/SHA256SUMS | sha256sum -c OK (train_ipa, train_ipa_latents, valid_ipa) both arms, re-run now |
| arms/{OLD,NEW}/ARM_FROZEN.sha256 (PLAN.json, FRONTEND.json, valid_ipa) | OK both arms; PLAN sha OLD f767591b, NEW e324bd01 |
| parent copy run/checkpoint_00014250.pt + optim | sha256 55a375b3... / acd69887... OK both arms (vs pilot_xhsn/arms/N/milestones/SHA256SUMS) |
| data_gate (real loader) | DATA_GATE PASS + DATA_GATE_VERIFY PASS both arms |
| resume / E4 | RESUME_CHECK parent PASS, pre-15000 PASS (EMA .999, lr 2e-4, seed 42), E4CHK PASS both arms |
| matched replay | same-count share 0.9996 (19,206/19,214) >= .99; max relative exposure shift per language 0.6% (it) <= 2% |
| STIT preflight (finalized OLD and NEW) | VERDICT WARNING, no hard failure, no FAIL/HOLD; warnings: no speaker field (FLEURS/CV-style manifests, speaker separation not checkable), no validation rows for sn/xh (validation loss uninformative there; decision uses E0 eval not val loss) - accepted, same in both arms |
| label integrity | label_checks: frontend parity NEW 1.0 utt/word agreement all nine langs, segmenter_v2_unknown empty, feature_v2_collisions none, UPB feature version 2 dim 87, unk tokens in NEW 0; WARNING 118 token rows used only by NEW labels (finalized occupancy audit, as the spec says) |
| eval inputs | eval_inputs/SHA256SUMS OK; EVAL_IPA_MAP 232/232 mapped, 0 serving-parity mismatches; heldout.json PASS (speaker disjointness NOT VERIFIED: FLEURS has no speaker ids) |
| outputs pre-existence | arms/{OLD,NEW}/milestones absent; eval/ absent |
| GPU | no compute apps; no gpu.lock holder; concurrent CPU jobs run via cpu.sh (CUDA hidden, nice 15) |
