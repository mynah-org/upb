# Neon High consultation 3 — identification vs induction of a progress representation (2026-12-24)

Independent scientific review, read-only. First line MUST confirm the
END OF INPUT marker and file count. Separate MEASURED from HYPOTHESIS.
End with a verdict. Do not grant approvals or propose file edits.

## The distinction at issue

UPB roadmap owner directive: distinguish (I) IDENTIFYING a progress
representation that already exists in the frozen Pocket-TTS backbone
(probe screen M1, falsifiers F1-F4 in BD_PREREG) from (II) INDUCING a
progress representation via temporal supervision (auxiliary head on
frozen backbone, or minimal backbone adaptation). A failure of M1-M4
may falsify "a usable implicit cursor already exists as-is" but must
not be read as falsifying "a cursor can be learned". Conversely a
trained readout succeeding does not prove the backbone latently had it.

Measured constraints (included files):
- EOS firing tracks content completion under TF manipulations
  (rate-stretch/truncation), but the carrier variable is unisolated;
  single-head ablation null; 384-head scan broadly distributed.
- Frame rate 12.5 fps (80 ms). Local words[] accounting (9,925 rows):
  6.2% of rows are CTC-infeasible at phoneme granularity (phones +
  repeat blanks > duration x 12.5 frames; worst language 19%),
  boundary quantization median 20 ms (p90 40 ms), 15.6% of inter-word
  gaps >= 200 ms. Pocket Duplex measured the same phenomenon for BPE
  at 12.5 Hz (6.9% FLEURS-IT). Syllable nuclei are always feasible.
- words[] supervision exists on subsets (structural validity checked;
  boundary accuracy vs independent reference unmeasured; anchor-pool
  coverage on DGX pending).

## Questions

1. Formalize I vs II for this system. What evidence pattern separates
   "representation absent" from "representation present but probe/
   target/granularity wrong"? Which M1 outcomes are consistent with
   each? Where does trained-readout-on-frozen-backbone sit (it
   induces the READOUT, not the representation — agree/disagree)?
2. Identifiability of induction: a progress head can shortcut to a
   clock/VAD integrator. Specify the augmentation/supervision design
   (pause insertion with flat progress target, rate stretch with
   warped target, suffix swap, target mismatch, shuffled-target
   negative control) that makes content-tracking the ONLY low-loss
   solution. What invariance must the learned head satisfy to claim
   content tracking (pause-flatness tolerance, stretch equivariance)?
3. Frozen head vs minimal adaptation: if a frozen-backbone head +
   pause/stretch augmentation learns content tracking, what exactly
   has been gained for GENERATION (EOS control needs the backbone's
   own EOS circuit to read it — coupling problem)? Compare:
   (a) frozen head as external verifier/guard (serving-time),
   (b) last-layer/limited adaptation with aux progress loss,
   (c) short continuation training with aux loss + retention gates.
   Rank by information per GPU-hour as the FIRST induction
   experiment; give the minimal discriminating design, falsifiers,
   stop criteria, and rough cost.
4. Granularity under the 12.5 fps accounting: phoneme-fractional vs
   syllable-nucleus vs word-boundary interval targets (soft targets
   with ±40 ms quantization, infeasible-row filtering). Which target
   definition is learnable and identifiable at 80 ms frames? What
   does infeasibility do to supervision bias if filtered?
5. Interaction with M1-M4 schedule: branch logic — which M1 outcomes
   GREEN-LIGHT which induction variant, which outcomes close which
   branch permanently, and what must NEVER be concluded from M1
   failure. Also: is there a cheap pre-test of inducibility that
   does not need the full M1 capture (e.g. head on existing TF
   dumps' attention summaries, or on Mimi latents directly)?
6. Risks: retention damage in (b)/(c), a shortcut head being rewarded
   by the eval, the progress head becoming a second EOS that disagrees
   with the first, deployment coupling. Mitigations.

Files follow. END OF INPUT is the last line.
