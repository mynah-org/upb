Independent read-only review — diffing the oracle fork against the pinned original and auditing the blind pack builder for each claim.

# Independent implementation review

Static, read-only review of the three supplied files. No GPU runs, generated results, WAVs, Mimi implementation, or tests were present in the workspace, so decoder determinism and empirical bit-identity cannot be established from execution here.

Notation: **O** = `eval_upb_native_pinned.py`, **F** = `eval_oracle_fork.py`, **B** = `build_oracle_pack.py`.

## 1. PARITY — REFUTED as an unconditional claim; verified only when `eos_countdown == 1`

The subclaims mostly hold at the evaluator default, but the code does not enforce that precondition.

- **RNG per generated step: verified.** Both versions seed once before generation (F236–238 vs O228–230) and draw exactly one noise tensor per step before flow decoding (F272–273 vs O263–264). The added first-crossing check at F276–278 is scalar Python and consumes no RNG. Fork continuation after the first crossing consumes extra RNG for later steps, but does not alter already-stored detached CPU latents (F285).
- **Parity probe never sees oracle mode: verified.** Probe kwargs at F534–535 contain no `oracle_ks`; `generate()` defaults it to `()` at F225. The main rows explicitly pass `oracle_ks=oracle_ks` only at F562–565.
- **Baseline latent exclusion: verified only for `eos_countdown=1`.** In the original, first crossing with countdown 1 sets countdown to 1, decrements it to 0, and breaks before appending that latent (O267–274). If that crossing is trace index `t`, original `kept` has `t` items. The fork slices `kept[:first_cross]` at F299–300, also `t` items.
- **Counterexample for other countdowns:** with `eos_countdown=2`, the original keeps the first-crossing latent and breaks on the next step, giving `t+1` kept latents. The fork still returns only `t`, because countdown is suppressed at F278. For countdown values that never reach zero within the cap, the original can instead run to the cap while the fork truncates at `t`. There is no validation requiring countdown 1 when oracle mode is enabled (F315).
- **WAV bit-identity remains partly unverifiable:** latents are identical under countdown 1, but oracle mode consumes RNG for all remaining generation steps before its first Mimi decode, whereas the original decodes immediately after stopping (F261–300 vs O252–282). The supplied files do not establish that `decode_from_latent` is deterministic and independent of global RNG state.

## 2. TRAJECTORY IDENTITY — VERIFIED for the latent trajectory, within its stated truncation limits

- There is one flow-generation loop, seeded once at F236. The fork does not regenerate or re-seed for each K.
- Each step appends one latent to `kept` at F285.
- Oracle outputs are post-loop slices of that same list: `nk = min(base_n + K, len(kept))` and `kept[:nk]` at F302–303.
- Each slice is decoded through `_decode_lat()` at F287–295. This uses a freshly initialized Mimi state per decode at F293, but it does not generate a new flow trajectory.

Caveats: exact `first_cross + K` length applies only when a crossing exists, K is nonnegative, and the result does not exceed the cap. Repeated-decode WAV determinism is unverifiable without the Mimi implementation.

## 3. STOP SEMANTICS — Mixed: definition and oracle-off behaviour verified; general countdown/hit-max parity refuted

- **`first_cross` definition: verified.** It is assigned after appending to `trace` as `len(trace)-1` at F275–277. It is therefore the **0-based trace/iteration index**. Numerically, it also equals the number of kept latents before the crossing append, and equals baseline frames only for countdown 1. It is not the inclusive count `t+1`.
- **Oracle off: verified code-equivalent.** With `oracle_ks=()`, F278 preserves the original countdown assignment; F280–284 preserve decrement/break behaviour; F306–307 decode the unmodified `kept` list through logic equivalent to O276–282. The only record-level additions are the additive `oracle_ks: []` config field at F578 and fork provenance metadata.
- **Countdown on: suppressed entirely.** At F278, countdown is never armed in oracle mode. This is intentional suppression, but it loses all countdown semantics other than first crossing.
- **`hit_max_frames`: verified only for countdown 1.** Fork sets `ended = first_cross is not None` at F305 and returns `hit = not ended` at F308. Thus any crossing yields `hit_max_frames=False`, and no crossing yields `True`. That matches the original for countdown 1, including a crossing on the final iteration. It diverges for countdown >1 when the original countdown would expire after the cap or the kept count differs.
- **No crossing:** the loop always runs to `max_frames`; baseline frames are `len(kept)=max_frames`, `first_cross=None`, hit-max is true, and every K produces the same full-length decode (F299–304).
- **Crossing at the final iteration:** baseline has `max_frames-1` frames and hit-max false; any positive K is capped at `max_frames`.
- **K beyond cap:** output length is capped by `min(..., len(kept))` at F302, not literally `first_cross+K`.
- **Negative K is not rejected:** parsing at F315 accepts negative integers. Then F302–304 can produce a negative nominal frame count while Python slicing interprets the negative endpoint differently.

## 4. FRAME ACCOUNTING — UNVERIFIABLE as a full claim; frames/config mostly verified for nonnegative K

- **Baseline frames: verified internally.** Returned frames are the shape of the decoded latent array at F308; in oracle mode that array comes from `kept[:base_n]` at F300.
- **Oracle frames: verified for nonnegative K.** `ow["frames"]` is exactly the nonnegative slice length `nk` at F302–304, and the corresponding waveform is written from that same decode at F483–486.
- **Baseline WAV duration: verified tautologically from the written array.** `duration_s` is computed as waveform length divided by sample rate at F490, after writing that waveform at F481.
- **Oracle WAV durations: unverifiable from records.** Oracle entries contain only `wav_file` and `frames` at F486; there is no oracle `duration_s`, and no assertion relating decoded sample count to latent-frame count. Actual WAV files were not supplied.
- **`effective_config`: verified.** Oracle Ks are parsed at F315 and recorded as integers at F578.
- Negative K, discussed above, breaks the claimed frames/slice relationship.

## 5. BLINDING — REFUTED

- **Independent side randomisation: verified mechanically.** Every `emit_pair()` call creates a new base/K40 list and shuffles it at B43–44. Duplicate comparisons call `emit_pair()` again at B68–69, advancing the shared RNG. This gives independent pseudo-random orientation draws, though the same orientation can occur by chance.
- **Seed fixed and recorded: verified.** Default seed is fixed at B19, used for `random.Random(seed)` at B22, optionally overridden at B20–21, and recorded in `pack_info.json` at B83.
- **KEY not embedded in HTML: verified literally.** HTML contains pair IDs, IPA, and audio filenames at B71–79. The KEY mapping is written separately at B81.
- **Opaque naming: REFUTED — critical leak.** The supposed opaque ID is constructed as `f"{pair_id}_{side_name}"` at B49, where `side_name` is literally `"base"` or `"k40"`. That filename is copied at B54–55 and placed directly in the HTML audio `src` at B77–78. A rater can see the condition from the URL, page source, downloads, or directory listing without KEY.json. The `_main`/`_dup` tag at B46 also reveals duplicate status.
- **Missing inputs fail loudly: REFUTED.** Missing oracle records/K40 entries and missing WAV files are appended to `missing` at B38–40 and B51–53, and printed/written at B82–84. However, the builder does not raise or exit nonzero; it silently omits those pairs from the HTML and still produces the pack. If the second file is missing, the first has already been copied, leaving an orphan file (B47–56).

## Additional defects and risks

- **High — silent record collapse in pack builder:** both prevalence and oracle records are keyed only by filename at B25–28, with no condition, cfg, seed, or uniqueness assertion. Multiple records per filename silently collapse to the last one; KEY does not record which condition/seed was selected (B57–61). This can silently mismatch the prevalence and oracle runs.
- **Medium — no oracle-input validation:** neither nonnegative K nor `eos_countdown==1` is enforced at F315 or F86. This is the root of the Claim 1 and Claim 3 failures.
- **Medium — identical or capped K40 pairs are not filtered:** pack emission checks only that `"40"` exists at B36–42. It does not check `first_cross is not None` or that K40 frames exceed baseline frames, so no-crossing items can present the identical audio as both sides.
- **Medium — private files co-located with the served pack:** `KEY.json` and seed-bearing `pack_info.json` are written into the same output directory as `index.html` and WAVs at B80–83. HTML embedding is absent, but safety depends entirely on deployment excluding those siblings.
- **Medium-low — duplicates are readily identifiable:** duplicate pairs immediately follow their main pair at B66–69, in sorted-filename HTML order, and are tagged `_dup` at B46. This weakens blind intra-rater reliability.
- **Low-medium — zero duration ratio is excluded:** `(r.get("duration_ratio") or 1.0)` at B25–26 treats an exact `0.0` ratio as `1.0`, silently excluding empty/zero-duration early-stop items.
- **Low — EOS trace semantics change under oracle mode:** traces always contain the full `max_frames` trajectory at F275 and are emitted unchanged at F497–499, unlike the original stopped traces. Consumers assuming trace length corresponds to baseline frames may misread them.
- **Low — duplicate K values collapse:** repeated Ks overwrite one another in `oracle_out` at F304, while `effective_config` records the duplicated list at F578.
- **Low — probe does not test oracle reconstruction:** the parity probe at F531–543 checks only oracle-off generation against the bridge. There is no runtime assertion that the oracle baseline slice equals a normal run.
- **Low — pack count and HTML robustness:** `pack_info["pairs"]` reports eligible names rather than successfully emitted pairs at B82; IPA and filenames are inserted into HTML without escaping at B76–78.

## Final verdict

**UNSAFE-TO-USE — the blind pack filenames and HTML audio URLs literally encode `_base` and `_k40` (B49, B54, B77–78), completely defeating the blind comparison.**