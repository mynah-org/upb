# Reconciliation — oracle fork/pack independent review (2026-12-24)

Reviewer: OpenCode Muse Ember 1.1 free (`opencode/muse-ember-1.1-free#max`),
read-only wrapper on exported copy, workspace-hash verified unchanged.
Full report: `OUT.md`. Verdict: **UNSAFE-TO-USE** (pack blinding defeated).

## Confirmed defects and dispositions

- **CRITICAL blinding leak (pack filenames `_base`/`_k40`, `_main`/`_dup`
  tags; KEY co-located)**: CONFIRMED by direct inspection of the delivered
  pack. FIXED locally same day without touching audio bytes:
  `../reblind_oracle_pack.py` renamed all 58 wavs to opaque hash names,
  shuffled pair order, rebuilt index.html, moved KEY outside the pack
  folder (`~/Downloads/KEY_upb_es_oracle_listening_v2.json`), verified
  zero leaking names. Builder `build_oracle_pack.py` fixed in repo
  (opaque names, shuffled order, fail-loud on missing, uniqueness
  asserts, identical/capped-pair filter, KEY sibling output). If any
  ratings were already made on the v1 pack, they are UNBLINDED and
  should be redone on the v2 pack.
- **Parity refuted as unconditional (holds only eos_countdown==1)**:
  CONFIRMED scoping issue. Our runs used the default countdown=1, so
  delivered generations are within scope; fork now hard-asserts
  countdown==1 + unique nonnegative Ks (fail-closed), header documents
  the scope and the full-trajectory trace semantics under oracle mode.
- **Record collapse / capped-pair / duplicate-adjacency / HTML escaping**:
  fixed in the builder (uniqueness asserts, first_cross/K40-length
  filter with reported skips, shuffled order, html.escape).
- Trajectory identity, frame accounting (nonnegative K), KEY-not-in-HTML:
  VERIFIED by reviewer (within stated limits).

## Pending (next LAN window, no SSH this window)

- Deploy fixed fork + builder to worker `~/upb-runtime/oracle_fork/`
  (worker copy still has the pre-fix fork; countdown assert absent).
- Canonical pack regeneration with the fixed builder (v2 local
  re-blind is content-identical; regeneration only if discrepancies).
- Owner rating on the re-blinded pack (not done by agents).
