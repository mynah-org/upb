# EOS mechanism E1+E2+E3 (2026-12-21T03:35Z, Neon #19 protocol)

Estimand: diagnose convention (threshold −1.0, countdown 1,
eos_replay classify/replay verbatim). CPU on existing dumps.

## E5 (upstream source, worker-read)
- Serving `generate_audio_stream` chunks text at ≤50 tokens with
  per-chunk EOS; the pinned UPB evaluator `generate` is
  SINGLE-SHOT (prefix concat on first step, no chunking) —
  chunk-boundary premature-stop hypothesis does not apply to eval
  dumps. Gate 0 for Track C likewise answered (see neon19 recon).

## E1 (duration buckets on end_min terciles, PT11)
Premature elevation concentrates in the LONGEST-content tercile:
T3 Δ vs PAR +.10 (R1/D3A3000/D3B3000/B3b) to +.314 (D3A2000);
T1_short improves (−.09..−.18). Persistence: 3–5 of each child's
premature items were already premature in PAR (inherited item set,
training pushes borderline long items over). Duration-prior
hypothesis survives Neon F1/F2 available tests (non-uniform across
buckets; no chunk mechanism in eval).

## E2 (logit trajectory shape)
Δlogit(child−PAR) prem-vs-ctrl differences small and inconsistent
across arms/time buckets; max jump in final 6 frames similar
(premature 0.84–1.80 vs control 1.13–1.79). No sharp-misfire
signature; gradual state drift instead.

## E3 (2×2 head-swap on frozen dump states; child-states cells)
EOS heads are essentially UNMOVED by AR training (cos(parent,
child)=0.9999984, biases −0.2942…−0.2944 all arms — anchor
regularization). Swapping parent head onto child states changes
premature counts by ZERO (R1: 8/32 both cells; D3A3000: 7/33 both;
reconstruction vs stored logits ≤2.7e-06). Head-locus falsified:
premature-stop is a backbone STATE-trajectory phenomenon
(closed-loop caveat: states are child-rollout states).

## Consequence
Prevention must act on training distribution/dynamics (E4:
duration-matched replay weighting for long PT utterances is the
remaining candidate; Neon HOLD released only for design, owner
decision on prioritisation vs promotion-design work). Head
refits/bias cures are dead ends (consistent with §60 bias falsifier).

Files: e1_e2_analysis.py, e1e2_results.json, e3_headswap.py,
e3_results.json, head npz (5). Dump state relays
(dump_R1/, dump_D3A3000/) are local working copies, NOT committed
(canonical on workers); scripts rerun from worker dumps.
