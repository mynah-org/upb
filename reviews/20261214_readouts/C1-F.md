# C1-F — flat parent, plain held-out emphatics

## Audit and panel

The block marker is `c1f.DONE`. The worker-2 execution audit for prefix
`SA-c1f-` verifies all 17 entries: smoke, both trainings, all listed 1,000/2,000
panels, preservation, and the EMA zˤ panels. The aggregate tables are
`c1f_zx_20261213T173635Z.json`, `c1f_sx_20261213T173635Z.json`, and
`c1f_hx_20261213T173635Z.json`. They contain the two flat arms PFZS1 (seed
20261209) and PFZS2 (seed 20261210), the primary hybrid reference, the seen-s
control, and real speech. The acoustic panels are Kabyle (kab): the zˤ panel
has 150 target and 24 plain-z twin tokens; the sˤ panel has 57 target and 45
plain-s twins; the q sub-panel has 109 scored q targets and 16 plain-k twins.
The parent-language preservation panel covers cs, en, hi, it, sw, xh and yo,
but does not enter the C1 gate. Both training records report 1,218 excluded
donor rows, 2,997 donor and 2,997 replay rows, and the registered plain recipe.

## Raw table before the rule

At 2,000 steps PFZS1 marks/decodes/joints zˤ at 17/136/15 of 150; PFZS2 is
27/133/21. Both preserve the plain-z twin with zero false marks and 24/24
decoded as z. The corresponding sˤ joints are 11/9 of 57; these are descriptive
only because the sˤ probe is invalid on real speech. Seen q is marked 54/52 of
109, with 10/16 and 16/16 decoded as q; plain-k false marks are 0/16 in both.
The zˤ-panel cap counts are 0/146 and 3/146. The table's `parent` row is the
primary hybrid reference, because the shared analysis script always reads
`gen_HYBRID-PE`; it is not a flat-parent baseline. Thus the 38 marked / 31
joint reference count cannot be used to say that the flat arms merely
reproduce a flat parent's context mark.

## Registered rule

The registered gate fails in PFZS1: plain s is kept as s in 35/45, below the
required 36/45. PFZS2 keeps 39/45; all z, q, cap, coverage, exclusion, and
plain-k bars pass. Therefore the registered outcome is **NOT READABLE**, and
the flat arm cannot be used as a registered architectural negative.

The separately labelled parent-referenced gate cannot be applied here. The
flat-parent baseline was part of the `par` readout, but its generation entries
failed the source-contract check; the `parent` row in this table is not a
substitute. Therefore the earlier apparent **FLAT DOES NOT** reading from
zˤ joints 15 and 21 is **NOT ACCEPTED BY SELF-CHECK**. The registered
NOT-READABLE verdict stands, and this block does not estimate parent variance.

## Scientific effect

This leaves the hypothesis that the flat parent composes the held-out
emphatic untouched: the registered flat cell is unreadable and the amended
comparison is unavailable. It does not establish an architecture-level claim,
and the sˤ count is unsupported. It does support the narrower observation
that these flat arms acquire seen q while their exploratory held-out zˤ joints
are low; the result cannot be promoted to a flat-versus-hybrid conclusion.
The independent fast signal work found trained generated contrasts (including
sibilance and k/q place) separable at least as well as real speech, so this
does not explain unseen zˤ; no recogniser-independent measure of unseen zˤ
itself has yet been run.

## Next three discriminating experiments

1. Complete the pre-registered calibrated identity re-score with identity
   fixtures, on PFZS1/2, PXZS1–4, both parents, and real speech; keep greedy
   counts secondary.
2. Repair and rerun the missing flat-parent baseline through the queue, then
   read the four-seed flat extension under the amended gate; this is required
   before comparing four-seed means.
3. Run the existing-checkpoint plain-z injection before any new training: it
   tests whether the modifier vector transfers outside emphatic carrier
   contexts. The first training proposal remains I9/I9-bal only after these
    generation tests and ZS1; no alternative has overtaken it yet.
