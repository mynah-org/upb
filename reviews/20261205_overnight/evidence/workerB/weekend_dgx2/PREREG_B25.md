# PREREG B25 - same-run merge screen (weekend DGX2, written 2026-12-04 ~22:00 UTC, before any B25 generation)

Authority: research/upb/reviews/20261204_plan_b2/out/DGX2_PLAN_REVISED.md section B25 (+ DGX2_QUEUE.tsv order 30/31).
Label RESEARCH_ONLY_EOS_LIMITED; research lineage only (never production, never CUM3 / selector input; serving defaults
and release assets untouched). New bounded comparison; it does NOT activate the Amendment 1 ladder of PREREG_CMERGE.md.

## Inputs (frozen, hashes in weekend/shared/SPLITS_SHA256SUMS and weekend/shared/b25_deltas/SHA256SUMS)
- Mixed23 hf_v3 08d0698a; B11 lora4000 a65b2fed; KC t4000 1a900715 (PX-rebind byte copies, as C-MERGE).
- Variants (wk_merge_variants.py, audits: pinned shas, base sha, keys/shapes/fp32, no out_eos):
  sum11 = B11 + KC (reproduces the historical C-MERGE delta bit for bit: sha 76faf5a6...), c75_75, c1_75,
  conflict = mean of both deltas on the top sign-conflict quartile layers, sum elsewhere, overlapping table rows averaged.
  Recheck of the ordering: the recomputed top quartile is {8,9,10,11,17,18}; the spec listed {8,9,10,11,12,18}. Layer 17
  (.4413) and 12 (.4401) differ by .0012 at the boundary. The rule (top quartile of the audit) is applied: {8,9,10,11,17,18}.
- Splits (wk_split.py): speaker -> dev iff int(sha256("cmerge_split|"+speaker),16) % 2 == 0, per language and role;
  stress keys, their speakers and families excluded; family = language + normalised sentence text; cross-split family
  aliases removed from dev (24 items). dev 48 ta (9 spk) / 72 kab (63) / 48 legacy (45, 23 languages); hold 64 / 112 / 72;
  0 speaker, family or id overlap. Word-level aliasing across different sentences: NOT VERIFIED.
- Stress (named, outside the estimand): pl__3492_2857_000019 (Polish loop positive control) and the archived F-divergent
  replay keys es__12428_12700_000001, it__12428_11418_000089, nl__123_2211_000030, pl__3492_2857_000019,
  pt__13196_13511_000004 (7 (key, seed) pairs whose B11 frame count changed with the floor in ER-F), all at seeds 11 and 12.

## Generation (one decoder, one run)
wk_gen.py (= u7_gen.py + optional six-frame floor), stock serving settings recorded in results.json (24 kHz, temp .3,
joint cfg 2, EOS -1 / countdown 1, one flow step, cap 375, raw first 5 s prompt). Arms base, ta_orig (B11), kab_orig (KC),
sum11, c75_75, c1_75, conflict on dev seed 11; the same + b11F + baseF on stress seeds 11/12. Parity first: CMERGE-gen
parity items regenerated (base, B11, KC; incl. the discrepant Tamil key) must be bitwise identical to the CMERGE-gen
u7_gen parity wavs (same generator). Parity FAIL -> readout INCONCLUSIVE (never weakened).

## Readout (CPU) and decision
Probes exactly as C-MERGE (Tamil ssl_probe_v2, usable pairs only; Kabyle probe_L12_neutral, validated positions only)
and the frozen cmerge_readout.py run once per candidate arm (the arm renamed "cmerge"), unchanged: d = hit - FA,
2000 paired item-cluster bootstrap draws, seed 0, both seeds of an item in one unit; speaker-cluster sensitivity;
complete-case and missing-as-miss/FA (all-item) results.
- Arm PASS to held-out: every measurable dev cell has delta d (arm - single specialist) lower 95 >= -.10 and FA rise upper
  95 <= .10; no conclusion change between complete-case and all-item denominators (else INCONCLUSIVE for that cell);
  point gains over Mixed23 on Kabyle q|k and Tamil ɻ|r; no confirmed candidate-only severe clip on dev or stress.
- Selection among PASS arms: best worst-cell lower 95 delta d; ties -> larger coefficient sum. Frozen before held-out.
- Arm FAIL is evidence about that arm only. Readout / coverage / parity gaps -> INCONCLUSIVE with bounded description.
- Dev cells are seed 11 on <= 48 Tamil / 72 Kabyle items: a cell with < 10 marked or < 10 plain units is not evaluable.
- Per-clip bar (spec "Per-clip bar"): triage candidate-only empty (< .2 s or empty transcript), <= 3 frames, cap,
  missing ending (last phone != reference last phone where the reference arm matched), >= 3 extra repeated units
  (recognised phone runs longer than the reference's), duration ratio vs Mixed23 same item/seed outside [.70, 1.30],
  absolute PER rise >= .20 vs Mixed23. Flagged severe/ambiguous clips go to the blind listening list; unresolved
  severity -> INCONCLUSIVE for that gate. Polish: report whether the loop signature (long duration + repeated units)
  recurs per arm at seeds 11/12 alongside B11 stock / B11+F / base+F anchors.
- Preservation: per-language replay PER deltas vs Mixed23 on the 48 dev legacy items reported (short panel: scoped,
  the frozen pooled PRESERVE gate is defined on the full kab1c_x replay manifest and is applied in B40 / hold only).
B30 entry for a (.75,.75) init needs: c75_75 with q and ɻ point gains over Mixed23, clean matched controls (parity PASS)
and no observed severe dev defect; otherwise B30 starts both arms at Mixed23.

## Clarification (2026-12-04 ~21:50 UTC, still before any B25 generation)
Dev clip criterion = the spec's "no known severe harm": an arm fails the clip gate only if the net harm (candidate-only
minus reference-only severe flags, item-cluster bootstrap) has lower 95 > +.05 in a group; an upper 95 > +.05 is reported
but does not block dev selection (the "paired upper harm <= +5 pp" bar applies to the B40 confirmation). A severe stress
signature on the candidate (cap / <= 3 frames / >= 3 extra repeats vs Mixed23) without listening -> PASS_PENDING_LISTEN
(eligible, listening listed; never reported as a clip pass). Selection prefers PASS over PASS_PENDING_LISTEN.

## Amendment (2026-12-04 ~22:10 UTC, before any B25/B30/B40 generation): stress set v2
The named stress set adds the coordinator triage continuation / re-reading keys fr__10065_10039_000443, fr__11954_7727_000042,
pl__3492_2857_000012, pl__3492_2857_000038, pl__7014_6254_000414 (seeds 11/12); splits rebuilt by the same rule (hold unchanged in
counts, dev legacy re-drawn). Per clip the triage also reports the repetition_check cues (loop >= .75, stationarity >= .30,
vowel-run excess >= 4), item1_type and continuation, all UNCALIBRATED triage signals; on stress keys an item1_type /
continuation signature on the candidate (and not on Mixed23) is an unconfirmed severe signature (PASS_PENDING_LISTEN).
Success direction for targeted replay: removing these signatures while keeping the native contrasts.
