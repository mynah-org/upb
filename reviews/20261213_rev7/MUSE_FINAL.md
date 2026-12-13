Adversarial pass on argcheck vs segmenter — tracing token spelling, exclusions and call sites for concrete leak cases.

## Verdict: GO WITH FIXES — do not pin yet

Blocking identity defects in `canonical` (`upbn/argcheck.py:39-52`) allow excluded
segments through in encoder-equivalent spellings. Worker smoke will not catch them; several are
asserted as correct in `tests/test_argcheck.py`.

### 1/3. Excluded segment kept — `row_exclusion` returns `None`

Vectors compared modulo word-boundary/stress/state bits. Both featurizers = `flat_v2` (`phonetics_v2.segment_feature_vector(...,version=2)`) and `hybrid_v3` (`schema_v3.segment_feature_vector`):

| Item | Row text (tokens) | Expected | Actual | Why encoders agree |
|---|---|---|---|---|
| `a*` | `ma͡a` (`a`+U+0361+`a`) | segment | `None` | repeated base: v2 first vowel only; v3 first=last vowel |
| `a*` | `ma͡ɪ͡a` | segment | `None` | middle vowel ignored by both (v2 first, v3 first/last) |
| `p͡k*` | `ak͡pa` | segment | `None` | base order: doubly-articulated stops — v2 place/manner sets; v3 sets `e1=e2`=first event ∪ second place |
| `k͡p*` | `ak͡ba` | segment | `None` | second stop's voicing ignored: v2 voice=first consonant; v3 both-stops branch uses first voice + place set |
| `t͡a*` | `ma͡ta` (`a͡t`) | segment | `None` | cons/vowel order swapped: both encoders collect cons and vowels separately / union events |
| `ɫ*` | `alˠa` (also `al\u0334a`) | segment | `None` | `ɫ` carries `velarized=1` in its spec; `l`+velarized modifier gives the same v2 flag / v3 modifier+event |
| `tː` | `atːːa` | segment | `None` | repeated length mark: both encoders hold quantity as a flag set `{long}`; canonical quantity is a multiset `(ː,ː)≠(ː,)` (test at line 84 asserts the kept result) |
| `a˥˩˧˩*` | `ma˥˧˧˩a` | segment | `None` | tones `(5,1,3,1)` vs `(5,3,1)`: v2 = start/end only, v3 = start/`tones[2]`/end only; canonical keeps the full collapsed contour |

Arm-specific (both arms are reachable parents in `acquire3.py`; nothing restricts the arm):

| Item | Row | Expected | Actual | Arm |
|---|---|---|---|---|
| `pⁿ*` | `aᵑpa` | segment | `None` | hybrid_v3 only: `ⁿ` suffix and prefix `ᵑ` on a non-click are both `prenasalized` in v3; canonical (v2 parse) gives `prenasalized` vs `nasalized`. Reversed item/row also leaks |
| `p͡f*` | `at͡fa` | segment | `None` | flat_v2 only: affricate branch drops closure place, keeps release place — `p͡f==t͡f` in v2, differs in v3 `e1` |
| `a˥˩*` | `ma˥˧˩a` | segment | `None` | flat_v2 only: tone start/end; v3 mid differs |
| `a*` | `ma͡ɪa` | segment | `None` | flat_v2 only: first vowel only. Same class: `b\u0325` vs `p\u0325` (voice override), `ɚ` vs `ə˞` (rhotic spec vs flag) |

### 4. Doubled rule (`argcheck.py:192-194`)

Already allowed over-removal across filler/word boundaries, but misses:

- `ɫː` vs row `alˠlˠa` → expected `doubled`, actual `None`: two adjacent encoder-equal short `ɫ`s, but doubled check requires the exact canonical core `(ɫ,)` for `(core,(ː,))`.
- `tː` vs row `at͡ta` (or `at\u200dta`, ZWJ) → expected `doubled`, actual `None`: geminate written as one tied/ZWJ token `t͡t`; rule only recognises two tokens.
- Same mechanism: `aː` vs `ma͡aa͡a` (two `a͡a` tokens).

### 2. `unreadable` / `_is_filler`

No segmenter-emittable counterexample found. Tie+length/tone/modifier, tie+stress, tie+prefix-modifier, tie+punctuation, ZWJ sequences, tone-on-punctuation, modifier-only and pending-flushed tokens (ᵑᶢ/stress in attach or separate mode) all yield a dangling-tie, no-base, unknown or punctuation token → row dropped. `_is_filler` (lines 55–59) can only skip pure stress/punctuation tokens (flags ⊆ stress ∪ `{_punct}`, no bases/tones/unknowns) — no segment hides there. The leaks above are all *readable* tokens misclassified by identity, not malformed ones.

### 5. `acquire3.py` call sites

- **Idle check (497–502): wrong acceptance.** Item `tː`, sole donor row `at.˥ta` (tokens `a,t,.˥,t,a`): `.˥` is unreadable and skipped from `us`, making the two `t`s adjacent → per-item `row_exclusion` returns `"doubled"` → idle passes. No clean long/geminate token exists; the row is removed anyway, but the guard's stated purpose ("an unreadable row is no evidence") is defeated.
- **Removal counts (504):** total `removed` is correct; the split is a priority partition (`segment` > `doubled` > `unreadable`), so the row above counts as `doubled`, not `unreadable`, and segment+unreadable rows count only as segment. Telemetry only; kept rows unaffected.
- **Resume (`same_exclusion`, 481–491):** no wrong acceptance found — the raw-string `options_diff` lock (454) precedes it, so canonical-equal respellings are refused (safe false refusal), and manifest hashes are role-locked.
- **Vocabulary check (290–309, 559):** inherits the canonical misses. With exclusion `a*` and atomic flag on, kept row `ma͡a` puts key `a͡a` in `donor_keys`; `token_excluded("a͡a")` is `False`, so `held=[]`, `add_segments` adds the row, run proceeds. Same for `k͡p` under `p͡k*`, `tːː` under `tː`. Minor: `atomic_extension_problems` early-returns when the flag is off (299–300), so a fresh atomic run never checks a pre-existing held row in the parent vocabulary.

Over-removal only (acceptable, brief): canonical merges `ᵑǀ` with `ǀ\u0303` though v3 distinguishes `click_nasal`/`prenasalized` from `nasalized`; merges tone letters/marks though v2 distinguishes them; strips stress though encoders carry stress bits.

### Required fixes

1. **Replace canonical-string identity with an encoder-equality predicate** in `exclusion_sets` storage, `token_excluded`, `row_exclusion`, `same_exclusion`: a token matches an item iff its featurization (word-boundary, stress and state bits removed) equals the item's under flat_v2 **or** hybrid_v3 — or restrict `exclusion_sets`/`acquire3` to one named arm and key by that arm's vector. Do not hand-enumerate spellings; the classes above (repeated/middle bases, base order, affricate closure, tone middle positions, repeated quantity, `ɫ`/`lˠ`, `ᵑ`/`ⁿ`, voicing override, rhotic spec) are exactly vector equality. Update the tests asserting the contrary (`tːː` kept, base-order kept).
2. **Doubled rule under the same predicate:** two adjacent tokens matching the item's short form, plus an explicit decision on one-token tied/ZWJ geminates (`t͡t`) — exclude them under the stated "a geminate must not leak" rationale.
3. **Doubled adjacency only across filler, never across unreadable tokens;** idle evidence must come from a row that is not unreadable for that item.
4. **Vocabulary:** `token_excluded` uses fix 1; apply the held-row check on the atomic arm regardless of the add flag, or explicitly refuse/document the flag-off case.
5. Minor: report overlapping removal reasons (or label the priority partition) in config counts.