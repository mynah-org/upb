# g2p_microtrain: matched label-source micro-training (prepared 2026-12-04; NOTHING QUEUED)

Preregistration: mynah-s2s research/upb/reviews/20261204_g2p_tables/PREREG_MICROTRAIN.md (authority for the rules).
Two twin fine-tunes of Mixed23 N@14250 (2000 steps, batch 32, seed 42, 2e-4 then 5e-5) that differ only in the labels
of zu xh sn yo ha lg rw sw am: OLD = original data_N labels, NEW = v2 frontend relabel. Same rows (one exclusion list),
order, weights, latents.

Layout
- code-g2p-<commit>/   read-only snapshots of branch g2p-tables-relabel (labs/phoneme_tts, hybrid/tts/phonemes, hybrid/text)
- tools/upb_phonetics.py  UPB segmenter copy with the UP2 fix (holdout helper uses cfg.feature_version; FEATURE_DIM 87)
- scripts/  relabel_v2.py (twin manifests + outcome counts), twin_check.py, label_checks.py, mk_arms.py, prep_arms.sh,
            heldout_check.py, eval_ipa_map.py, say_ipa_override.py, score_microtrain.py, finalize.sh (the CPU chain)
- jobs/     g2pmt-T-OLD, g2pmt-T-NEW (54 min booked each), g2pmt-E-OLD, g2pmt-E-NEW (24), g2pmt-E-BASE6 (9):
            NEED total 165 <= CAP 170, budget file ~/frankenstein-lab/gpu_budget_g2pmt_dgx2.tsv. NOT QUEUED.
- eval_inputs/  frozen copies of pilot E0_inputs_v2 texts (+ ipa_map_NEW.json after finalize)
- checks/   CPU check outputs; manifests/, arms/ (final, after finalize), *_smoke_placeholder (smoke on placeholder tables)
- data_NEW/  first relabel (v7 tables) as twin data dir: superseded by manifests/ (kept, not used)

Run order
1. CPU: bash scripts/finalize.sh code-g2p-<commit with the v2 packs> [FLAGS_TOOLS_DIR] [EXCLUDE_FLAGS]  -> arms/PREP_PASS
2. GPU queue (owner/coordinator): g2pmt-T-OLD, g2pmt-T-NEW, g2pmt-E-OLD, g2pmt-E-NEW, g2pmt-E-BASE6 (any order after
   the two T jobs; BASE6 needs nothing)
3. CPU: score_microtrain.py --arm BASE=<E/N + eval/BASE6> --arm OLD=eval/OLD:OLD --arm NEW=eval/NEW:NEW
   --excluded eval_inputs/ipa_map_NEW_EXCLUDED.json --out eval/READOUT.json  (BASE: E/N seed 5 cells and BASE6 seed 6
   cells; copy-link both into one directory before scoring), plus gen_failures.py / eval_contract.py on eval/*.
