# Ka panel enlargement procedure — 50–80 evaluable EJ tokens per place (2026-12-26, Mac-only prep)

Status: PROCEDURE ONLY. No SSH/network/worker command was run for this
document; every worker command in §5 is written for execution on a DGX
worker and labelled NOT RUN. Local sources read in full:
`reviews/20261225_phonetic/{ka_readout.py,ka_panel_build.py,ka_donor_prep.py,KA_DOSE_READOUT_V1.md,PREREG_V2.md,receipt_v1.json,readout_parent_v1.json}`,
`reviews/20261226_macwindow/{ka_manski_bounds.py,COMPOSITIONAL_DESIGN.md,REPLAY_DESIGN.md §7}`.
Companion estimator: `ka_paired_bootstrap.py` (same directory; synthetic
tests pass locally — see §6).

Path correction recorded once: the task brief named
`experiments/r9/next/ka_readout.py`; that file does not exist. The actual
readout is `reviews/20261225_phonetic/ka_readout.py` (usage line 10:
`ka_readout.py RT_TOK REAL_TOK TTSPT_TOK EV_DIR OUT.json`). All references
below are to the actual file.

## 1. Current panel receipt (measured, local files)

Legacy panel `ka_panel.jsonl` on the worker (`~/upb-runtime/staging-ka1/`,
built by `ka_panel_build.py` from `ka_dev.jsonl`): 100 items, single
pseudo-speaker `female_dev`, prompt≠target rotation offset 37
(`KA_DOSE_READOUT_V1.md:6-9`; `KA_CHAIN_RECOVERY_NOTE.md:42-45`).
Readout receipt `readout_parent_v1.json` (identical token counts at every
dose — paired aligned set, extractor bound):

| quantity | lab | vel | cor (exploratory) |
|---|---|---|---|
| aligned items | 57/100, coverage 0.57 (all places) | — | — |
| EJ tokens (evaluated n) | 16 | 14 | 30 |
| ASP tokens | 26 | 63 | 44 |
| VOI tokens | 151 | 55 | 99 |

Densities per panel item: lab EJ 0.160, vel EJ 0.140, cor EJ 0.300
(per aligned item: 0.281 / 0.246 / 0.526). These 14–16-token counts are
why the registered CI-lo leg is currently unmeasurable in practice
(Wilson half-width ≈ .25; REPLAY_DESIGN §7.1: true .45 → P(≤5/14)=33.7%
false fail at point gates).

## 2. Target and arithmetic

Target (REPLAY_DESIGN §7.1, binding): **≥50–80 alignment-covered EJ
tokens per place** (lab and vel gated; cor reported exploratory).
"Evaluable/coverage-covered" here means tokens in the readout's scored
set — primary contexts (intervocalic + initial, `ka_readout.py:21,177-180`)
inside aligned items — i.e. the `n` in readout receipts. Enlargement
must therefore buy *aligned primary-context* tokens, not raw IPA tokens.

Proportional scaling at legacy densities (coverage held at 0.57):

| target (per place) | lab needs (total items) | vel needs (total items) | binding total | new items beyond legacy 100 |
|---|---|---|---|---|
| 50 EJ | 313 | 358 | 358 | +258 |
| 80 EJ | 500 | 572 | 572 | +472 |

Pool ceiling: `ka_dev.jsonl` has 389 rows total (dev+test official splits,
`ka_donor_prep.py:3,118`); legacy panel already uses 100, leaving 289.
Proportional use of all 389 rows yields only ≈62 lab / ≈54 vel EJ tokens
— inside [50,80] at the low end, short of 80. **Conclusion: proportional
sampling cannot reach 80/place; density-enriched selection (§3) is
required, and even then 80/place is a census question, not a promise** —
it is reachable only if the 389-row dev pool's primary-context EJ yield
(× coverage 0.57) clears 80 at both places. If the worker census (§3)
shows it cannot, the panel is built to the achievable maximum (≥50/place
required to proceed; <50 at either gated place = recorded blocker, no
training queued — COMPOSITIONAL_DESIGN §3 power prerequisite).

General formula (worker recomputes with census densities, not these):
`items_needed(place) = target / (primary_EJ_per_item × coverage)`,
with coverage re-measured after rescore (0.57 is an extractor property
measured on the legacy panel/doses; assume it transfers, verify it).

FA legs scale automatically: lab ASP density 0.26/item already gives
≈93 ASP tokens at 358 items (target ≥50 ASP for a usable FA CI);
vel ASP (0.63/item) and all VOI cells are ample at any enlarged size.

## 3. Enlargement procedure (build order binding)

1. **Census before selection.** Count, per `ka_dev.jsonl` row, primary-
   context tokens by (place × cls) replicating `ka_readout.py` context
   logic exactly (it is the scored-set definition; any drift silently
   changes the estimand). Snippet in §5.1 (syntax-checked and smoke-run
   locally on synthetic manifests only; needs worker data to mean
   anything).
2. **Legacy anchor frozen.** The legacy 100 `ka_panel.jsonl` rows stay
   byte-identical and first in the enlarged panel (REPLAY_DESIGN §7.1:
   "legacy 57-item panel kept as historical anchor" — the 100-item panel
   with its 57 aligned items is the anchor; old readouts stay comparable).
   Do NOT re-run `ka_panel_build.py` on a merged legacy+new source: its
   rotation (`pool[(index+37) % len(pool)]`, `ka_panel_build.py:40`) would
   reassign legacy prompts and break pairing. Instead: select NEW rows
   only → run the builder on the new-rows source alone → concatenate
   legacy panel rows + new rotated rows (§5.2).
3. **Greedy density selection (new rows).** Rank candidate rows by
   marginal utility — serves an under-target gated place (lab EJ /
   vel EJ present in primary context), then raw EJ yield, then ASP yield —
   deterministic tie-break `sha256(filename)`; add rows until projected
   aligned EJ (raw primary count × 0.57) ≥80 at both places or the pool
   exhausts. Prefer many sentences carrying ≥1 target token over few
   dense rows: the bootstrap clusters are sentences, so cluster count,
   not just token count, buys CI width.
4. **Stratification recorded, not assumed.** Selection receipt must report
   per-place token projections, ctx split (intervocalic/initial),
   following-vowel spread {ɑ ɛ i ɔ u}, gender/pseudo-speaker counts, and
   duration range. No stratum is silently dropped to hit a token target.

## 4. Constraints discoverable from manifest fields

Manifest fields (written by `ka_donor_prep.py:86-98`, prompt fields added
by `ka_panel_build.py:45-47`): `filename, language, ipa, text, audio,
prompt_audio, prompt_source_filename, speaker, gender, duration, split,
route`.

- **Speaker diversity — hard ceiling, stated plainly.** FLEURS ka_ge has
  **no speaker_id**; `speaker` is only `"{gender}_{split}"`
  (`female_dev`, `male_dev`, `female_tr`, … — a PROVISIONAL
  pseudo-speaker, `ka_donor_prep.py:7-9,93`). Consequences: (a) the
  finest diversity available in `ka_dev.jsonl` is two gender pseudo-
  speakers in the dev stratum; (b) speaker-disjointness between panel
  and donor **cannot be verified from metadata** (receipt limitation,
  `receipt_v1.json` manifest.limitations[0]) — gender+split disjointness
  is the strongest checkable proxy and must be labelled as such;
  (c) the legacy panel is `female_dev`-only, so the default enlargement
  stratum is `female_dev`-only (preserves the anchor). Adding `male_dev`
  rows is possible as a separately labelled stratum, but it creates a
  second pseudo-speaker claim, changes the estimand's speaker scope, and
  needs a preregistration note before queueing — it is not a silent
  filler. True voice-independence remains the PREREG_V2 PT-host-prompt
  leg (separate generations), untouched by enlargement.
- **Prompt ≠ target rotation.** Every panel row's `prompt_audio` must be
  a different recording than `audio` (evaluator contract excludes
  prompt==target rows; `ka_panel_build.py:42-44` enforces via realpath
  equality and skips violators — enlarged build must report
  `n_skipped_same_recording == 0` in its receipt). Rotation pool = same
  pseudo-speaker rows only (offset 37 deterministic). Prompt duration /
  rate confounds are not further controllable from manifest fields.
- **Split disjointness vs `ka_donor.jsonl`.** Donor = official train
  split only (461 rows); dev pool = dev+test only (389 rows)
  (`ka_donor_prep.py:3` — "Official FLEURS splits only"). Enlarged-panel
  rows come exclusively from `ka_dev.jsonl`; worker asserts
  `filenames(panel_big) ∩ filenames(ka_donor) = ∅` and
  `filenames(panel_big) ⊆ filenames(ka_dev)` before generation (§5.3).
  Note the honest limit above: row/split disjointness is exact;
  speaker disjointness is unverifiable (no speaker_id).
- **Inherited exclusions.** qʼ (ყ) rows excluded entirely at utterance
  level, unmapped-character rows excluded, duration ∈ [2,20] s
  (`ka_donor_prep.py:61-84`) — enlarged rows inherit all three because
  they come from the already-filtered `ka_dev.jsonl`. IPA stays the
  deterministic letter route (`route: letter_route_mkhedruli_v1_NOT_MIT`),
  never relabelled MIT-frontend output.
- **Context diversity.** Primary contexts only are scored; selection
  (§3.3) stratifies intervocalic vs initial and following vowel via the
  census counts. Held-out-context cells (word-final, pre-consonantal)
  are a separate design (COMPOSITIONAL_DESIGN §3.3 CTX arm) — this
  enlargement does not create them.

## 5. Worker commands (NOT RUN — execution checklist for the coordinator)

Worker root below: `~/upb-runtime/staging-ka1/` (both DGXs, symmetric
deployment per AGENTS.md rule 11; deploy scripts by SHA-256, record
receipts). Paths for the three frozen probe token files and the
generation entry argv live in the worker queue entries — verify them
there (`qshow`-equivalent), do not guess them from this document.

### 5.1 Census + new-row selection (CPU, no GPU)

Write this script to the worker as `ka_census_select.py` (syntax-checked
and smoke-run locally on synthetic manifests; logic mirrors
`ka_readout.py` context rules), then run it:

```python
import hashlib, json, sys
from collections import Counter
from pathlib import Path
DEV, LEGACY_PANEL, DONOR, OUT_SRC, OUT_RECEIPT = sys.argv[1:6]
COV = 0.57; TARGET = 80; ONLY_SPEAKERS = {"female_dev"}
PLACE_OF = {"pʼ": "lab", "pʰ": "lab", "b": "lab", "tʼ": "cor", "tʰ": "cor",
            "d": "cor", "kʼ": "vel", "kʰ": "vel", "ɡ": "vel"}
CLS_OF = {"pʼ": "EJ", "tʼ": "EJ", "kʼ": "EJ", "pʰ": "ASP", "tʰ": "ASP",
          "kʰ": "ASP", "b": "VOI", "d": "VOI", "ɡ": "VOI"}
VOW = {"ɑ", "ɛ", "i", "ɔ", "u"}
def load(p): return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
def primary_counts(row):
    toks = (row.get("ipa") or "").split(); c = Counter()
    for idx, tok in enumerate(toks):
        if tok not in PLACE_OF: continue
        prev_t = toks[idx-1] if idx > 0 else "|"
        next_t = toks[idx+1] if idx+1 < len(toks) else "|"
        ctx = ("intervocalic" if prev_t in VOW and next_t in VOW
               else "initial" if prev_t == "|" and next_t in VOW else "other")
        if ctx in ("intervocalic", "initial"): c[(PLACE_OF[tok], CLS_OF[tok])] += 1
    return c
dev = load(DEV)
legacy_files = {r["filename"] for r in load(LEGACY_PANEL)}
donor_files = {r["filename"] for r in load(DONOR)}
assert not legacy_files & donor_files, "legacy panel overlaps donor!"
pool = [r for r in dev if r["filename"] not in legacy_files
        and r.get("speaker") in ONLY_SPEAKERS and r["filename"] not in donor_files]
legacy_counts = Counter()
for r in dev:
    if r["filename"] in legacy_files: legacy_counts.update(primary_counts(r))
def utility(row):
    c = primary_counts(row)
    return (min(c[("lab","EJ")],1) + min(c[("vel","EJ")],1),
            c[("lab","EJ")] + c[("vel","EJ")], c[("lab","ASP")])
pool.sort(key=lambda r: (tuple(-x for x in utility(r)),
                         hashlib.sha256(r["filename"].encode()).hexdigest()))
selected, cum = [], Counter(legacy_counts)
for r in pool:
    if COV*cum[("lab","EJ")] >= TARGET and COV*cum[("vel","EJ")] >= TARGET: break
    selected.append(r); cum.update(primary_counts(r))
out = sorted(selected, key=lambda r: r["filename"])
with open(OUT_SRC, "w", encoding="utf-8") as fh:
    for r in out: fh.write(json.dumps(r, ensure_ascii=False) + "\n")
receipt = {"legacy_items": len(legacy_files), "new_items": len(out),
  "projected_aligned_EJ_at_cov_0.57": {p: round(COV*cum[(p,"EJ")],1) for p in ("lab","vel","cor")},
  "raw_primary_EJ_in_selected_union": {p: cum[(p,"EJ")] for p in ("lab","vel","cor")},
  "speakers_new": dict(Counter(r.get("speaker") for r in out)),
  "note": "projection assumes tokens survive alignment at legacy item coverage; verified after rescore"}
Path(OUT_RECEIPT).write_text(json.dumps(receipt, indent=1), encoding="utf-8")
print(json.dumps(receipt, indent=1))
```

```
python3 ka_census_select.py \
  ~/upb-runtime/staging-ka1/ka_dev.jsonl \
  ~/upb-runtime/staging-ka1/ka_panel.jsonl \
  ~/upb-runtime/staging-ka1/ka_donor.jsonl \
  ~/upb-runtime/staging-ka1/ka_dev_big_new.jsonl \
  ~/upb-runtime/staging-ka1/ka_panel_big_selection_receipt.json
```

Exit condition: receipt shows projected aligned EJ ≥50 at lab AND vel
(≥80 target); otherwise record the blocker and stop (§2).

### 5.2 Build enlarged panel (CPU)

```
python3 reviews/20261225_phonetic/ka_panel_build.py \
  ~/upb-runtime/staging-ka1/ka_dev_big_new.jsonl \
  ~/upb-runtime/staging-ka1/ka_panel_big_new.jsonl \
  ~/upb-runtime/staging-ka1/ka_panel_big_new.receipt.json 37
cat ~/upb-runtime/staging-ka1/ka_panel.jsonl \
    ~/upb-runtime/staging-ka1/ka_panel_big_new.jsonl \
  > ~/upb-runtime/staging-ka1/ka_panel_big.jsonl
```

Builder argv is from `ka_panel_build.py:11`
(`KA_DEV_JSONL OUT_JSONL RECEIPT_JSON [OFFSET]`). Receipt must show
`n_skipped_same_recording == 0`.

### 5.3 Disjointness + anchor asserts (CPU, fail closed)

```
python3 - <<'EOF'   # on worker; aborts unless all three hold
import json
load = lambda p: {json.loads(l)["filename"] for l in open(p) if l.strip()}
big = load("ka_panel_big.jsonl"); leg = load("ka_panel.jsonl")
don = load("ka_donor.jsonl");     dev = load("ka_dev.jsonl")
assert leg <= big, "legacy anchor rows missing from enlarged panel"
assert not big & don, "panel/donor filename overlap"
assert big <= dev, "panel row outside ka_dev pool"
print("OK", len(big), "items; legacy anchor intact; donor-disjoint")
EOF
```

### 5.4 Generations on the enlarged panel (GPU, queue-governed)

Existing `KAEG/*` wavs cover the legacy 100 items only — new items need
new audio, so each checkpoint (parent, donor 100/250/500/1000, matched
FS0) is re-generated on `ka_panel_big.jsonl` (fractions of a GPU-h per
REPLAY_DESIGN §7.1). Mechanism: clone the existing KAEG/KAEGFS0 queue
entries with the panel path swapped to `ka_panel_big.jsonl` (exact
generation argv is in those worker entries — read and record it; one
entry first per AGENTS.md wrapper rule; budget guard COMPLETE before
queueing). This document deliberately does not invent a generation argv.

### 5.5 Required readout retrofit BEFORE rescore (CPU code change, reviewed)

Current `ka_readout.py` writes aggregate JSON only (`ka_readout.py:191-204`)
— it cannot feed the registered bootstrap. LAN prerequisite: patch the
scored-token loop (`ka_readout.py:172-189`) to additionally append one
JSONL row per scored token with the COMPOSITIONAL_DESIGN §6 fields,
mapped from variables already in scope there (`fn`/stem → item_id/
sentence_id, tok → segment, ctx → ctx, next vowel → following_vowel,
s/thr → score/thr, frames → frames), plus one `{aligned: false, reason}`
row per trace/item that never reaches `n_aligned` (the `continue` exits
at lines 143–183 need reason capture). Independent review required
before authoritative use (AGENTS.md rule 7: substantive evaluator change).
Save the patched script under a new name/path; never overwrite the
receipt-producing original without a versioned receipt trail.

### 5.6 Rescore + bootstrap (exact argv known locally)

Rescore (argv `ka_readout.py:10` — `RT_TOK REAL_TOK TTSPT_TOK EV_DIR OUT.json`;
the three token-file paths are the frozen probe inputs recorded in the
worker KAEG readout entries):

```
python3 ka_readout.py RT_TOK REAL_TOK TTSPT_TOK EV_DIR_BIG_PARENT OUT_PARENT_BIG.json
python3 ka_readout.py RT_TOK REAL_TOK TTSPT_TOK EV_DIR_BIG_FS0D1000 OUT_FS0D1000_BIG.json
# ... likewise donor doses 100/250/500/1000 (EV_DIR per checkpoint/arm)
```

Then the registered paired leg (this directory's tool), FS0 as control:

```
python3 reviews/20261226_night/ka_paired_bootstrap.py \
  FS0_PER_TOKEN_DUMP.jsonl DOSE_PER_TOKEN_DUMP.jsonl \
  --out verdict_d1000_big.json --reps 10000 --seed 23
```

Acceptance reading after rescore: measured coverage (expect ≈0.57,
record actual), evaluable EJ n per gated place ≥50 (target 80), Manski
s=1 bounds beside every rate, overall verdict from the JSON (exit 0 ≠
gates pass; without `--measurer` the verdict cannot PASS — supply the
frozen measurer-validation numbers from the probe receipts to close the
FA/AUC legs).

## 6. Local verification vs NOT verified

Verified locally (this Mac, synthetic only): `ka_paired_bootstrap.py`
+ `test_ka_paired_bootstrap.py` — planted effect recovered (delta CI
excludes 0), Manski mirror of the recorded 43%-unaligned condition
(±.001), mismatched dumps rejected fail-closed; census snippet compiles
and its filters behave on synthetic manifests (quoted in the session
record / test output).

NOT verified (explicit): no worker file was read — `ka_dev.jsonl` row
contents, the legacy panel's exact 100-row selection rule and receipt
path, token-file paths, generation argv, and queue entry ids are all
worker-side facts this document tells the coordinator to read, not
assumed values. The 80/place reachability, enlarged-panel coverage,
projection accuracy (×0.57), and any bootstrap number on real dumps are
unmeasured until §5 runs. Speaker diversity beyond the two gender
pseudo-speakers is impossible from FLEURS ka metadata (§4) — any
"speakers" wording in downstream claims must carry that ceiling.

