Adversarial 3rd-pass review — checking rev7 exclusion against the real segmenter, call sites, and telemetry for concrete counterexamples.

The encoder hard-codes feature_version=2 while argcheck defaults to 1 — tracing whether any call site mismatches them.

Now auditing `eos_parts` for any gradient, RNG, or in-place side effects, and how consumers handle its `None` values.

Checking whether the changed torch tests actually exercise `eval_terms` or pin `eos_parts` against an independent recomputation.

`canonical` uses the v2 parser, but the hybrid encoder uses schema_v3 — checking whether their parses can disagree on the same token.

**Verdict: GO WITH FIXES** — do not pin `5aa780c` as-is. Core canonicalisation works for default-cfg natural spellings, but the blockers below remain.

## BLOCKER

1. **Unknown symbols still accepted — `upbn/argcheck.py:43-44` contradicts `:66` and earlier requirement (4).** Only unknowns with `combining()==0` are refused. `exclusion_sets("t\u0327*", CFG)` is accepted: token `ţ`, bases `[t]`, unknown cedilla (combining class 202). Also dangling tie with ≥2 bases passes `:41-42`: `t͡s͡*` accepted, canonicalises identically to `t͡s`. Fix: refuse any `p.unknown`; validate tie count/position, not just `len(bases)<2`.

2. **Doubled rule broken by intervening non-segment tokens — `upbn/argcheck.py:108-115`.** `prev` is reset by every token, including stress-only and punctuation tokens.
   - Separate-stress cfg: item `tː`, row `atˈta` with `SegmenterConfig(stress="separate", feature_version=2)` → tokens `[a,t,ˈ,t,a]` → `None`, survives. Docstring `:104` says stress is ignored; attached stress is, separate stress token is not.
   - Default cfg: item `tː`, row `at,ta` → tokens `[a,t,",",t,a]` → `None`. Space boundary works (`at ta`), comma boundary defeats it. Decide punctuation semantics, document, test; stress tokens must be skipped in the `prev` chain.

3. **Length/modifier between tie and second base splits the segment — `upbn/phonetics_v2.py:250-252` vs `upbn/argcheck.py:64-66` claim.** In `segment_word`, an attaching char sets `joining=False` unless it is itself a tie. Row `at͡ːsa` tokenises as `[a, t͡ː, s, a]`; item `t͡sː*` (core bases `(t,s)`, q `(ː,)`) → `None`, survives. Same for `t͡ʰs`. `canonical("t͡ːs")` as a string is correct; the segmenter never emits it as one token, so `row_exclusion` cannot match. Fix segmenter joining (preserve through attaching modifiers) or merge such token pairs in `row_exclusion`; either needs corpus-impact tests since the segmenter is shared/pinned.

4. **Tone identity wrong for the hybrid encoder, and duplicate-tone leak for both featural arms — `upbn/argcheck.py:26` uses v2 parse (combining tones = flags, letter tones = `tones`).**
   - Item `á*` (a+`\u0301`): core `((a,),('tone_high',),(),())`. Row `aa˥a`: core `((a,),(),(5,),())` → survives. But `schema_v3.parse` maps both to tones `[5]` (`schema_v3.py:41,107-116,239`) — identical hybrid vectors.
   - Item `a˥*` vs row `aa˥˥a`: tones `(5,)` vs `(5,5)` → survives; flat (`phonetics_v2.py:395-397`, start/end only) and hybrid (start/end, mid only if ≥3) vectors are identical.
   Fix canonical tone handling: map combining tone marks to levels (as v3 does) and collapse consecutive duplicate tones; state arm dependence (flat vs hybrid mid-tone).

5. **Revision-6 equivalence claim is false — `upbn/argcheck.py:57-58`, `tests/test_argcheck.py:111-121`.** `X*` now removes rows rev6 kept (all over-exclusion, direction is safe, but the asserted sameness is not):
   - Half-long: item `ħ`, row `aħˑa` — rev6 strips only `ː` (`acquire.py:251`) → kept; `ħ*` → removed.
   - Extra-short: row `aħ\u0306a` — rev6 kept; `ħ*` removed.
   - Second spelling: item `ðˤ`, row `aðˁa` (U+02C1) — rev6 string mismatch kept; rev7 flags equal → removed.
   - Modifier order: item `tˤʷ`, row `atʷˤa` — rev6 kept; rev7 sorted flags → removed.
   Test rows omit all four cases. Rewrite test/doc to assert the intentional superset and enumerate differences.

6. **Pin incomplete — data-preparation code not hashed.** `acquire3.py:668-669` sources include `argcheck.py` (new module: done) but not `train_cpe_distill.py`, imported at `:434` for `read_manifest`/`assign_independent_prompts`/`cache_audio_rows`. `train.py:302` pins it; `acquire3.py` must too. Manifest hashes pin data, not the code interpreting it.

## SHOULD FIX

7. **ASCII `g` in `canonical`/`token_excluded` — `upbn/argcheck.py:18-27,96-99`.** `_parse_segment` keeps bases `'g'` vs `'ɡ'` distinct (`phonetics_v2.py:100,312`). `token_excluded("g", exclusion_sets("g*",CFG))` is `False`. Plain-`g` rows are rescued because both sides pass through `segment_utterance` (`normalize_ipa`), but direct/vocab use is not, and precomposed `ğ` (U+011F, NFC hides ASCII g from `normalize_ipa`) vs row `aɡ\u0306a` survives item `ğ`. Fix: map `g→ɡ` in canonical bases after NFD.

8. **Non-default `seg_cfg` assumptions unguarded — `upbn/argcheck.py:54,68`.** With `sequential_modifiers=("ː",)`: item `t!` removes row `atːa` (tokens `[a,t,ː,a]`, `t` reads as short) — false positive; item `tː` is refused (2 tokens), so exact-long holdout is impossible. Unreachable today only because `encoder.py:69` hard-codes defaults; `exclusion_sets` should reject/handle non-default `sequential_modifiers`/`keep_punctuation`/`canonicalize_ascii_g`.

9. **Version-default traps — `canonical/token_excluded` default `version=1` (`argcheck.py:18,96`), `atomic_extension_problems` default `feature_version=1` (`acquire3.py:290`), while the trainer always uses v2 (`encoder.py:69`).** `token_excluded("ç", exclusion_sets("ç*",CFG2))` (default v1) is `False`; same for `ᵻ`, `ᵑǁ`. Call sites pass version correctly today (`acquire3.py:492,551`), but storing version in the sets dict (or making it required) removes the trap.

10. **`eval_terms` aggregate recombination is inexact — `acquire3.py:277-287`.** Per-call identity holds mathematically, but dev `eos` is row-weighted (`m[k]*len(chunk)`) while `eos_pos/eos_neg` are frame-weighted; with unequal frames/row and a short final chunk, recombining the returned dev dict does not reproduce `eos`. Document, or frame-weight `eos` in `eval_terms` (changes historical definition — note it).

11. **Missing tests / surviving mutations.**
    - `tests/test_argcheck.py`: no tone case (mutant dropping `tones` from core passes); no base-order case (mutant sorting `bases` passes: `t͡s` vs `s͡t` never distinguished); no short+half-long/short-after-half-long row (mutants dropping `q==()` or prev-quantity at `:113` pass); no three-in-a-row row (`attta`); no positive `ᵑǁ*`/`ᶢ*`/`ᵻ*` under CFG2; no separate-stress, punctuation-between, sequential-cfg, or `g`-direct case; no `as_written` round-trip (`join(as_written)` → same sets); unknown-combining and tied-punct (`t͡s͡.`) items absent, so deleting `:39-44` passes.
    - `tests/test_objective3.py:145-148`: mutant `eos_pos=eos_neg=eos` recombines exactly and passes; no independent recomputation from logits/mask, no RNG-stream or mask-unchanged assertion for `eos_parts`, no `eval_terms` test at all.
    - `tests/test_objective3.py:665,675-676`: atomic test uses v1 `SEG` and version-invariant `zˤ`; mutant dropping `seg_cfg.feature_version` at `acquire3.py:551` (or `ver` at `:492`) passes both files despite leaking `ç`/`ᵑǁ` under the real v2 cfg. No integration test exercises `acquire3` row filter/idle/resume recomputation.
    - `parse_pairs` (`acquire3.py:345-358`): zero tests — earlier list item still open.

## NOTE

12. **Canonical collapses (by design, encoder-feature identity for flat/hybrid; distinct atomic rows):** modifier attachment in tied segments (`tˤ͡s` ≡ `t͡sˤ`), modifier order (`tʷˤ` ≡ `tˤʷ`), second spellings (`ˤ/ˁ`, `ʱ/\u0324`), duplicated modifiers (`tʰʰ` ≡ `tʰ` — item also accepted), tie type (`͡/͜`/ZWJ), length position, stress type. Document arm dependence; phonetic attachment (`tˤ͡s` vs `t͡sˤ`) is arguably a different segment that atomic can distinguish.
13. **Other false-distincts (arm-dependent):** intermediate tone `a˥˩` vs `a˥˨˩` (flat-identical, hybrid-distinct via mid); prefix modifier after base (`aǁᵑa` item `ᵑǁ*` survives — segmenter attaches `ᵑ` to following vowel; natural order is prefix-before-click); doubled half-long pair `atˑtˑa` vs item `tː` survives per spec (doubled = two *short*, `argcheck.py:60`) — clarify intent. Three-in-a-row works (pair triggers at 2nd token), untested.
14. **`acquire3.py` idle check (`:493`)** recomputes `exclusion_sets(it)` per row inside `any()` — correct per-item (singleton) semantics, wasteful. Recorded `as_written` (`:673`) round-trips for tested items (`ă`, `ɡ*`), but resume locks the *raw* option string (`:54,461`), so feeding the recorded joined/sorted form back fails the lock (fail-closed). Resume recomputation is implied by locked options+manifests+checkpoint segmenter; no explicit equality check against recorded `excluded_segments`.
15. **`eos_parts` is genuinely telemetry-only** (`objective3.py:102-118`): `@no_grad`+`detach().float()`, `is_eos=~mask` is a fresh tensor so `is_eos[:,0]=False` does not mutate `mask`, no RNG ops, called after `total` (`:164` vs `:158`), returns Python float/int/`None`. Per-call identity is exact in real arithmetic, approximate in float (regrouped sums; `_eos_loss` at `:93-99` may differ in dtype). `None` pos (zero pos frames) serialises as JSON `null`; `eval_terms:280` correctly tests `is not None` (keeps `0.0`); no repo consumer sums all loss-dict values (`train.py:494` uses fixed keys). All-zero-frames batch is the only div-by-zero exposure, in doc/test only.
16. **`manifest_problem` (`argcheck.py:123-141`): no blocker found.** Missing/wrong/non-dict `by_role` fails closed via diff/damaged branches. Remaining: old-record branch trusts insertion order = role order (`:139`); `current[r][1]` raises `KeyError` on malformed caller dict (`:140`, internal caller safe); `by_role` branch ignores outer path entries (inconsistent only under tampering).

## Still missing before a pinned revision (earlier list)

- Items (1)(2) done for breve/half/long and length-vs-tie/modifier; (3) doubled implemented but see BLOCKER 2–3; (4) item validation incomplete (BLOCKER 1); (5) short-only recorded (`t!` kept, test `:98`) and non-object `by_role` refused — done; **pair-parser tests still missing**.
- New module in pinned source list: **done** (`acquire3.py:668`). **Data-prep pin: missing** (BLOCKER 6).
- EOS pos/neg split: implemented (`objective3.py:164`, `acquire3.py:279-287`), subject to NOTE 10/11.
- **Torch tests on a lab host and a 6-step GPU smoke on a worker still to be run/evidenced** — gate, per earlier (6).

**GO WITH FIXES:** fix BLOCKER 1–6, SHOULD 7–11 (or explicitly accept with documented cfg guards), then torch tests + smoke, then pin.