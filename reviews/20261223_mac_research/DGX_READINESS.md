# DGX resume readiness D0–D4 (verified 2026-12-23, Mac-only)

Verified against the local tree at UPB `97215963` / STIT `113aab6`. Budget
last verified reading: **207.654/380 GPU-h** (`STATE.md`); re-read the guard
on the worker at D0 — never trust this note over the guard.
Allocation while in force: dgx1 UPB, dgx2 Pocket Duplex (owner-set; recheck
before acting). STIT pin for UPB remains `8b9631f3df872982909d914f60b2b949442844ff`
(distinct from STIT `main` latest `113aab6`); no pin bump tonight.

## Per-step readiness

| Step | Script(s) | Prereg / gate | Artifact deps | Cost | Ready? |
|---|---|---|---|---|---|
| D0 identity | hashes below; seam grep on worker | ROADMAP D0 | worker-only `kab_probe*`, `score_recognition.py`, `eos_head_refit.py` (exist only on DGX — audit in place) | CPU ~15 min | YES (checklist below) |
| D1 measurer rerun | `sweep69c.py`, `acoustic_probe69c.py`, `acoustic_leg.py` (fixed convention) | SUPERVISED_TRACK §69c (AUC>=0.80 overall, >=0.70/pair n>=30; locked-front-end gates) | real PT pool + lv60 logits cache on worker | CPU ~1 h | YES, after D0 |
| D2 Part A autopsy | `freerun_decomp71b.py` (slice-at-stop fixed), `decomp_analyze71b.py` | completeness battery recall>=.90 / false-complete<=.10 via pin `stit.ctc_tail.verify` (present at pin) | EOSDUMP-S71 artifacts on worker | CPU | YES, after D1 lock decision |
| D3 oracle EOS | building blocks: `tf_eos.py` FREEZE logic, `eos_factorial_gen.py` generation loop | ROADMAP D3 types 1–4 | frozen D3A3000 + pt failing items on worker | GPU ~5 min/entry | PARTIAL: entry assembly + 1-entry smoke not yet done |
| D4 head scan | `guided_per_head_attention.py`, `eos_factorial_gen.install_attention_capture`, `activation_capture.py` machinery | ROADMAP D4 (ABL-TERM/SHIFT-END specificity >=5x) | BASE/RATE_SLOW/TRUNC_ONLY captures on worker | light GPU + CPU | PARTIAL: machinery exists, head-scan entry + smoke not yet run |

Local tested revisions to deploy (sha256, measured on this Mac):

```
00874908d8a77fa4fb3dbd66ad3feedd046e7c033afc2005c6e32be90f45c8cd  reviews/20261223_a2acoustic/acoustic_leg.py
be531a519edea3e9e73b74fd35a6220f164cfa4ca2b85885b907824af861375f  reviews/20261223_a2acoustic/acoustic_probe69.py
85547a64f43ff2ddcaf7ef7929646d44e27e4e25e9aa9c2603804233e7f1f6f6  reviews/20261223_a2acoustic/acoustic_probe69c.py
707750fe18f2307c3f78d5a481e882796f167f2b3240caf2c275e0f982957136  reviews/20261223_a2acoustic/sweep69c.py
a4245da14160b5072c98e0a687d71546d5dbd247c69d55d9a48d2ff4bda67775  reviews/20261223_a2acoustic/freerun_decomp71b.py
948723025145cb52eb41236e78fe200953ec80f8aaa57fa03cad507c58d6c7d4  reviews/20261223_a2acoustic/decomp_analyze71b.py
f817653e9832ea16e29200ed8e7af40621e13d8a9a74812a46675696d7caaded  experiments/r9/next/tf_eos.py
c471bbe1fd022d49e3c51dd00db0122b342512ae98fb9cb01be01f024ef2212c  experiments/nc1/paired_recognition.py
d156c23a6e8348c2acbdeb8eea1f3faa6c62e86c5347668a4663bf0963baa5ce  reviews/20261223_mac_research/timing_rejoin.py
```

Notes: `tf_eos.py` local hash equals the revision already deployed on dgx1
(`f817653e…`, §71b) — dgx2 still lacks it (recorded asymmetry). The fixed
consumers implement the phone-index convention directly; they do not import
the candidate-branch `phone_frames` helper, so D1 needs no pin change.

## Ordered checklist for tonight (LAN restored)

0. **Sync (idle workers only).** Stage the files above to each worker's own
   staging tree (never edit the deployed `$R9` tree in place; never update
   a tree with a RUNNING entry). Verify sha256 on the worker against the
   table. dgx2 only if idle and safe for Pocket Duplex; otherwise defer
   and record the asymmetry in STATE. Re-read budget guard + `date -u` +
   queue state + disk >=100 GB free on dgx1 before anything else.
1. **Worker pure-test smoke.** Run the staged pure tests through
   `$STAGE/cpu.sh` (named files, incl. `tests/test_timing_rejoin.py`,
   `tests/test_acoustic_leg69.py`, `tests/test_paired_recognition_leak.py`).
   Read output files; exit 0 is not a pass.
2. **D0** (~15 min CPU): deployed STIT/consumers sha256 vs tested revisions;
   synthetic sustained-posterior probe through deployed span code; lv60
   vocab checks (NFC collisions, `<pad>`==0); grep+oracle probe of
   worker-only seam scripts; F-2 split count in stored ITEMS.jsonl;
   rescore F-4/F-5/F-6 audits from stored artifacts where denominators
   were affected (0 GPU-h). Record which bytes actually ran §69.
3. **D1** (~1 h CPU): exact §69c split first (bug attribution), then
   enriched split (n>=30/pair, speaker-disjoint by id hash), cache lv60
   logits+layers once. Gates per §69c; hierarchical lock. Also here:
   words[] coverage measurement of the current pools via `timing_rejoin`
   (P0 companion, CPU minutes).
4. **D2** (CPU): lock the completeness classifier blind on the
   COMPLETE_REAL / TRUNC_ONLY_30 / LAST2 / LAST1 / WRONG_FINAL battery
   (recall>=.90, false-complete<=.10); only then autopsy EOSDUMP-S71
   (pt omission vs pv silent-tail rates) + spot-listen worst items.
5. **D3** (GPU ~5 min/entry): assemble the oracle-suppression entry from
   the tf_eos/factorial building blocks, release ONE entry, read its
   output directory, then the matched +5/+10/+20/+40 battery. Decide
   Tier-0 guard vs exposure-bias route per ROADMAP D3 types.
6. **D4** (light GPU + CPU): head-scan entry smoke (one BASE capture),
   then BASE/RATE_SLOW/TRUNC_ONLY scan; ABL-TERM/SHIFT-END only after
   the scan gates pass.
7. **Bookkeeping**: append receipts under the dated review dirs, update
   STATE/PLAN/FINDINGS + ledger rebuild, commit (English, no attribution).
   No HF publication, no pin bump, no promotion on red gates.

## Not ready / explicitly gated

- D3/D4 entries: assembly + smoke pending (above). Do not queue blind.
- §70: still blocked on a SUPPORTED-acoustic §69c lock (SUPERVISED_TRACK).
- Tier-1 soft-DP verifier, Tier-0 tuning, P3 arms, pin bump: design-only
  until D2/D3 evidence (ROADMAP revision 2026-12-23 evening).
- Listening pack (§69c fallback): builder ready; needs DGX wavs + owner
  blind rating; run in parallel with D1.
