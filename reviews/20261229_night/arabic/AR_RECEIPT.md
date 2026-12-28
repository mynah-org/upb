# Arabic powered-panel readout — executed 2026-12-28 night

Panel: 32 heldout rows (pool IPA `ar_g2p_v2`, strata: emphatic 12,
pharyngeal 17, uvular 6, long-vowel 19 — overlapping; selection script
worker-side, panel sha in worker log). Generation
`SA-N28-ARZH3-D3BAR-EMA` PASS (v1 `--languages kab` failure, v2 stale-stub
skip — diagnosed and corrected; measurements below are v3).

Acoustics (`battery_v3eb_ar.json` ARZH3 arm, 32 gens seed11):
cap 0/32, terminal-silence p50 0.16 s / p90 0.20 s, no >0.5 s trails,
no duration-ratio outliers (<0.6 or >1.6). Short heldout utterances;
no EOS pathology on this panel (contrast yo battery tails).

Recognition (XLSR-53 espeak CTC greedy, `ref_floor.py`/`gen_floor.py`,
same instrument both sides; JSONs `ar_ref_floor.json`, `ar_gen_floor.json`):
- Evaluable subset: 8/32 rows measured; 24 UNEVALUABLE (expected phones
  with joint units `sˤ`, `mː`, `sː` … absent from recogniser vocab).
- Pharyngeal recall: GEN 4/6 = REF 4/6.
- Uvular (q) recall: GEN 4/6 vs REF 6/6 (2-instance deficit, n tiny).
- Emphatic + long-vowel: UNEVALUABLE on GEN and REF alike (instrument
  cannot emit the units; zipa likewise emits no ˤ tokens — checked on
  diag pack recognised_ipa, 0/10 rows). Emphatic fidelity therefore
  remains UNMEASURED by recogniser; owner listening is the evaluator.

Separation verdict (frontend vs realization): on the measurable classes
the model realizes pool-IPA targets at reference level (pharyngeal) to
slightly below (uvular, anecdotal n). Given diag-pack `used_ipa` is
byte-identical to pool IPA where checkable (24052986), the §d.1 training
convention and serving input agree for these texts — remaining owner-
heard accent differences are realization/prosody (timing/stress, cf.
S74-14 compression pattern), not frontend transcription. Arm A-vs-B
contrast on new texts still needs the gallery frontend identity (S74-13)
or an expert-vocalized variant panel; Arm D training remains gated on
R1-manifest identity (now confirmed: §d addendum in SEC_D_RECEIPT) and a
measured realization deficit larger than the uvular anecdote.
