"""G-50Hz-v2 known-text acoustic verifier DP prototype (pure stdlib).

CPU prototype of the Tier-2 auditor from the Helium/Neon architecture
round (reviews/20261229_arch/HELIUM_REVISION.txt section 2): decoupled
from any backbone, strictly causal per-subframe updates over synthetic
or trained emission log-probs. NOT a trained verifier — the emission
network (CTC log-probs + VAD head) is a LAN training item; this module
pins the DP semantics that Neon required be fixed before training:

- Viterbi-vs-Viterbi LLR (the round-1 beta_t background model was
  algebraically zero); SIL/GARBAGE are NOT in the CTC softmax (a
  separate binary VAD flag arrives per subframe).
- Acyclic tracks only: constrained Viterbi, unconstrained Viterbi,
  strict Forward (no repetition back-edges in Forward — round-1 cycle
  bug), plus a one-way 2-layer shadow repetition Viterbi.
- Monotonic completion latch: once latched, completed never un-fires
  during post-speech babble (round-1 jump-back bug).
- OOV wildcard: target phones outside the seen inventory emit via
  max_a logp(a) - kappa_oov and downgrade the success label.

Emission indexing: logp[0] = blank, logp[1..P] = phones 0..P-1.
Target: list of phone ids (ints in [0, P)); seen: set of trained ids.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

NEG = -1e18


def _logsumexp(vals) -> float:
    m = max(vals)
    if m <= NEG / 2:
        return NEG
    return m + math.log(sum(math.exp(v - m) for v in vals))


@dataclass
class VerifierState:
    p_complete: float          # forward posterior mass on last two states
    u_aud: float               # posterior-mean consumed phones (forward)
    v_star: float              # constrained Viterbi best score
    u_star: float              # unconstrained Viterbi best score
    llr_win: float             # mean (dV* - dU*) over last W VAD-active subframes
    repeat_flag: bool          # shadow repetition track beats constrained
    completed: bool            # latched (monotonic once True)
    oov_frac: float
    vad_active_total: int
    post_latch_vad_run: int    # consecutive VAD-active subframes since latch
    sil_run: int               # consecutive VAD-inactive subframes
    r1_margin: float           # max(R1) - V* (shadow repetition diagnostic)


class KnownTextDP:
    """Acyclic known-text DP over expanded target (b, s1, b, ..., sL, b)."""

    def __init__(self, target, n_phones, seen=None, kappa_step=0.1,
                 kappa_oov=1.0, kappa_rep=2.0, delta_rep=0.5,
                 latch_p=0.95, latch_end_gap=1.0, latch_llr_min=-0.15,
                 kappa_skip=4.0, llr_window=25, word_boundaries=None):
        self.target = list(target)
        self.L = len(self.target)
        if self.L == 0:
            raise ValueError("target must be non-empty")
        self.P = int(n_phones)
        self.seen = set(range(self.P)) if seen is None else set(seen)
        self.oov = [ph not in self.seen for ph in self.target]
        self.oov_frac = sum(self.oov) / self.L
        self.kappa_step = float(kappa_step)
        self.kappa_oov = float(kappa_oov)
        self.kappa_rep = float(kappa_rep)
        self.delta_rep = float(delta_rep)
        self.latch_p = float(latch_p)
        self.latch_end_gap = float(latch_end_gap)
        self.latch_llr_min = float(latch_llr_min)
        # Zero-duration phone penalty: the s->s+2 lattice skip lets a phone
        # vanish for free (measured: clean-skip omissions are INVISIBLE to
        # both Viterbi LLR and Forward posterior without it). Phones have
        # a minimum acoustic duration; kappa_skip is its log-prior price.
        # LAN-calibrated on real references before any serving use.
        self.kappa_skip = float(kappa_skip)
        self.llr_window = int(llr_window)
        # expanded states 0..2L: even = blank, odd 2k+1 = phone k
        self.NS = 2 * self.L + 1
        self.V = [NEG] * self.NS
        self.V[0] = 0.0
        self.alpha = [NEG] * self.NS
        self.alpha[0] = 0.0
        self.R1 = [NEG] * self.NS  # shadow repetition layer (layer 1)
        self.U = [NEG] * (self.P + 1)  # unconstrained over blank+phones
        self.U[0] = 0.0
        self._prev_u_arg = 0
        self.completed = False
        self.frozen_llr_utt = None
        self._llr_hist = []          # (dV-dU) per VAD-active subframe
        self._llr_sum_active = 0.0
        self._n_active = 0
        self._n_llr = 0              # accumulated (non-OOV) LLR frames
        self._v_star_prev = 0.0
        self._u_star_prev = 0.0
        self._sil_run = 0
        self._post_latch_vad_run = 0
        self._repeat_run = 0
        # word-end expanded-state indices (for shadow entry): end of each
        # word = blank state after its last phone; word start = phone state.
        self._word_starts = []
        if word_boundaries:
            for w0 in word_boundaries:
                if 0 <= w0 < self.L:
                    self._word_starts.append(2 * w0 + 1)

    # -- emission helpers -------------------------------------------------
    def _emit(self, logp, state):
        """Log emission for expanded state index under this subframe."""
        if state % 2 == 0:
            return logp[0]
        k = (state - 1) // 2
        ph = self.target[k]
        if self.oov[k]:
            return max(logp[1:]) - self.kappa_oov if self.P > 0 else logp[0]
        return logp[1 + ph]

    @staticmethod
    def _check_logp(logp, P):
        if len(logp) != P + 1:
            raise ValueError(f"logp length {len(logp)} != n_phones+1 {P + 1}")
        for v in logp:
            if not math.isfinite(v):
                raise ValueError("non-finite emission log-prob (fail closed)")

    # -- one subframe -------------------------------------------------------
    def step(self, logp, vad_active) -> VerifierState:
        self._check_logp(logp, self.P)
        NS, L = self.NS, self.L
        # Constrained Viterbi (acyclic: state j from j, j-1, j-2).
        # Entering a phone state (odd j) from the preceding blank costs
        # kappa_step — matched by the unconstrained track's switch penalty.
        prevV = self.V
        newV = [NEG] * NS
        for j in range(NS):
            cands = [prevV[j]]
            if j >= 1:
                pen = self.kappa_step if j % 2 == 1 else 0.0
                cands.append(prevV[j - 1] - pen)
            if j >= 2:
                cands.append(prevV[j - 2] - self.kappa_skip)
            newV[j] = max(cands) + self._emit(logp, j)
        self.V = newV
        # Shadow repetition layer: layer 1 seeded one-way from PREVIOUS
        # layer-0 scores minus kappa_rep (never from current V — no double
        # emission counting), then evolves with the same acyclic topology.
        newR = [NEG] * NS
        for j in range(NS):
            cands = [self.R1[j], prevV[j] - self.kappa_rep]
            if j >= 1:
                cands.append(self.R1[j - 1])
            if j >= 2:
                cands.append(self.R1[j - 2] - self.kappa_skip)
            newR[j] = max(cands) + self._emit(logp, j)
        self.R1 = newR
        # Strict Forward (logsumexp, same acyclic topology; skip priced)
        newA = [NEG] * NS
        for j in range(NS):
            preds = [self.alpha[j]]
            if j >= 1:
                preds.append(self.alpha[j - 1])
            if j >= 2:
                preds.append(self.alpha[j - 2] - self.kappa_skip)
            newA[j] = _logsumexp(preds) + self._emit(logp, j)
        self.alpha = newA
        # Unconstrained Viterbi over blank+phones, same switch penalty
        newU = [NEG] * (self.P + 1)
        for a in range(self.P + 1):
            best = self.U[a]
            for b in range(self.P + 1):
                if b == a:
                    continue
                pen = self.kappa_step if a != 0 else 0.0
                cand = self.U[b] - pen
                if cand > best:
                    best = cand
            newU[a] = best + logp[a]
        self.U = newU

        v_star = max(self.V)
        u_star = max(self.U)
        # forward posterior
        m = _logsumexp(self.alpha)
        if m <= NEG / 2:
            pi = [0.0] * NS
        else:
            pi = [math.exp(v - m) if v > NEG / 2 else 0.0 for v in self.alpha]
        p_complete = pi[NS - 1] + (pi[NS - 2] if NS >= 2 else 0.0)
        u_aud = sum(pi[j] * ((j + 1) // 2) for j in range(NS))

        vad = bool(vad_active)
        if vad:
            self._sil_run = 0
            self._n_active += 1
            # OOV spans excluded from LLR (Helium Tier-2 spec): when the
            # constrained best path sits in an OOV phone state, this
            # subframe's delta carries the wildcard penalty, not evidence
            # of omission — do not accumulate it.
            best_j = max(range(NS), key=lambda j: self.V[j])
            in_oov = best_j % 2 == 1 and self.oov[(best_j - 1) // 2]
            if not in_oov:
                d = (v_star - self._v_star_prev) - (u_star - self._u_star_prev)
                self._llr_hist.append(d)
                self._llr_sum_active += d
                self._n_llr += 1
        else:
            self._sil_run += 1
        self._v_star_prev = v_star
        self._u_star_prev = u_star
        win = self._llr_hist[-self.llr_window:] if self.llr_window > 0 else self._llr_hist
        llr_win = (sum(win) / len(win)) if win else 0.0

        # repetition: shadow layer strictly beats constrained, sustained 3
        repeat_now = max(self.R1) > v_star + self.delta_rep
        self._repeat_run = self._repeat_run + 1 if repeat_now else 0
        repeat_flag = self._repeat_run >= 3

        # monotonic completion latch (never un-fires). Position posterior
        # alone is NOT sufficient: a skip path saturates it too — the
        # cumulative Viterbi-vs-Viterbi LLR must also clear the floor
        # (prototype form of Helium's word_llr_ok condition).
        if not self.completed:
            end_gap = v_star - max(self.V[NS - 1], self.V[NS - 2])
            mean_llr = (self._llr_sum_active / self._n_llr) if self._n_llr else NEG
            if (p_complete >= self.latch_p and end_gap <= self.latch_end_gap
                    and mean_llr >= self.latch_llr_min):
                self.completed = True
                self.frozen_llr_utt = mean_llr
        if self.completed and vad:
            self._post_latch_vad_run += 1
        elif self.completed:
            self._post_latch_vad_run = 0

        return VerifierState(
            p_complete=p_complete, u_aud=u_aud, v_star=v_star, u_star=u_star,
            llr_win=llr_win, repeat_flag=repeat_flag, completed=self.completed,
            oov_frac=self.oov_frac, vad_active_total=self._n_active,
            post_latch_vad_run=self._post_latch_vad_run, sil_run=self._sil_run,
            r1_margin=max(self.R1) - v_star,
        )

    def success_label(self) -> str:
        """Provenance-honest success label once latched."""
        if not self.completed:
            raise ValueError("not completed")
        return "COMPLETE_VERIFIED" if self.oov_frac == 0.0 else "COMPLETE_PARTIAL_OOV_VERIFIED"
