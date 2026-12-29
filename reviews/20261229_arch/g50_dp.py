"""G-50Hz-v2 known-text acoustic verifier DP (pure stdlib, v2).

Revision after Helium XHigh + Neon XHigh reviews (2026-12-29,
reviews/20261229_mr2/). Fixes vs v1 (each measured, not cosmetic):

- CTC transition graph corrected: the j-2 "skip" edge exists only into
  EVEN (blank) states, priced kappa_skip (zero-duration deletion prior).
  Odd j-2 (direct phone->phone) is legal only for distinct adjacent
  phones (cost kappa_step, matching the unconstrained track) and is
  FORBIDDEN for identical adjacent phones — restoring the geminate
  invariant (a single long phone cannot complete a geminate target).
  v1 charged kappa_skip on odd j too, both penalizing legal CV
  transitions by -3.9 nats and letting geminates merge.
- Forward and Viterbi share ONE path measure (brute-force enumeration
  in tests/test_arch_prototypes.py verifies both exactly).
- Latch no longer relies on utterance-mean LLR alone (a single omitted
  phone dilutes below any mean floor after 0.54 s of speech): latch
  requires backtrace-verified conditions — zero non-OOV skips, every
  OOV phone occupied >= 1 VAD-active subframe, per-word LLR floor when
  word boundaries are given, plus window/mean LLR floors.
- OOV wildcard penalty is a ONE-TIME entry cost (v1 charged it per
  frame, making long real OOV phones cheaper to skip than to emit).
  OOV identity is never certified: success label downgrades, and an
  OOV slot skipped entirely fails the latch occupancy guard.
- Shadow repetition track R1 rebuilt: genuine one-way back-edges
  word_end -> word_start (and full-restart from final blank when no
  boundaries), kappa_step parity inside R1, entries onto OOV starts
  banned. v1's R1 had no back-edge at all and false-fired on clean
  speech after ~26 phones (missing kappa_step).
- Numerics: -inf sentinel with fail-closed emission checks (finite,
  log-prob bound, normalization sanity); unconstrained track O(P).

Emission indexing: logp[0] = blank, logp[1+P'] for phone id P'.
Target expanded states 0..2L: even = blank, odd 2k+1 = phone k.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

NEG = -math.inf


def _logsumexp(vals) -> float:
    m = max(vals)
    if m == NEG:
        return NEG
    return m + math.log(sum(math.exp(v - m) for v in vals if v != NEG))


@dataclass
class VerifierState:
    p_complete: float          # forward posterior mass on last two states
    u_aud: float               # posterior-mean consumed phones (forward)
    v_star: float              # constrained Viterbi best score
    u_star: float              # unconstrained Viterbi best score
    llr_win: float             # mean (dV* - dU*) over last W VAD-active subframes
    llr_ok: bool               # latch LLR conditions (window/word/mean) met
    repeat_flag: bool          # shadow repetition track sustained win
    completed: bool            # latched (monotonic once True)
    oov_frac: float
    vad_active_now: bool       # VAD flag of THIS subframe
    vad_active_total: int
    post_latch_vad_run: int    # consecutive VAD-active subframes since latch
    sil_run: int               # consecutive VAD-inactive subframes
    r1_margin: float           # max(R1) - V* (shadow repetition diagnostic)
    n_skips_non_oov: int       # backtrace zero-duration deletions (non-OOV)
    n_skips_oov: int           # backtrace zero-duration deletions (OOV slots)
    min_word_llr: float | None  # worst per-word mean LLR (None w/o boundaries)


class KnownTextDP:
    """Acyclic known-text DP over expanded target (b, s1, b, ..., sL, b)."""

    def __init__(self, target, n_phones, seen=None, kappa_step=0.1,
                 kappa_oov=1.0, kappa_rep=2.0, delta_rep=0.5,
                 latch_p=0.95, latch_end_gap=1.0, latch_llr_min=-0.15,
                 kappa_skip=4.0, llr_window=25, word_boundaries=None,
                 repeat_sustain=4):
        self.target = list(target)
        self.L = len(self.target)
        if self.L == 0:
            raise ValueError("target must be non-empty")
        self.P = int(n_phones)
        for ph in self.target:
            if not (0 <= ph < self.P):
                raise ValueError(f"target phone {ph} outside inventory [0,{self.P})")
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
        # Zero-duration deletion log-prior on blank->blank skip arcs.
        # Calibrated on clean refs + controlled deletions at LAN Stage 3;
        # never the sole omission guard (backtrace skip count is).
        self.kappa_skip = float(kappa_skip)
        self.llr_window = int(llr_window)
        self.repeat_sustain = int(repeat_sustain)
        self.NS = 2 * self.L + 1
        # word ranges from boundary start indices (sorted, unique, in-range)
        self.word_ranges = []
        if word_boundaries:
            starts = sorted({w for w in word_boundaries if 0 <= w < self.L})
            for i, s0 in enumerate(starts):
                e0 = starts[i + 1] if i + 1 < len(starts) else self.L
                self.word_ranges.append((s0, e0))
        # R1 entry edges (src, dst): word_end blank -> word_start phone;
        # without boundaries: final blank -> first phone (full restart).
        self._r1_entries = []
        if self.word_ranges:
            for (s0, e0) in self.word_ranges:
                if not self.oov[s0]:
                    self._r1_entries.append((2 * e0, 2 * s0 + 1))
        elif not self.oov[0]:
            self._r1_entries.append((self.NS - 1, 1))

        self.V = [NEG] * self.NS
        self.V[0] = 0.0
        self.alpha = [NEG] * self.NS
        self.alpha[0] = 0.0
        self.R1 = [NEG] * self.NS
        self.U = [NEG] * (self.P + 1)
        self.U[0] = 0.0
        self._bp = []  # per-frame Viterbi backpointers: list of predecessor lists
        self.completed = False
        self.frozen_llr_utt = None
        self._llr_hist = deque(maxlen=max(1, self.llr_window))
        self._llr_frames = []  # (vad_active, d_or_None, best_state) recent cap
        self._llr_sum_active = 0.0
        self._n_active = 0
        self._n_llr = 0
        self._v_star_prev = 0.0
        self._u_star_prev = 0.0
        self._sil_run = 0
        self._post_latch_vad_run = 0
        self._repeat_run = 0
        self._n_skips_non_oov = 0
        self._n_skips_oov = 0
        self._min_word_llr = None

    # -- emission / transitions -------------------------------------------
    def _emit(self, logp, state):
        if state % 2 == 0:
            return logp[0]
        k = (state - 1) // 2
        if self.oov[k]:
            return max(logp[1:]) if self.P > 0 else logp[0]
        return logp[1 + self.target[k]]

    def _enter_pen(self, j):
        """One-time OOV entry penalty when landing on OOV phone state j."""
        if j % 2 == 1 and self.oov[(j - 1) // 2]:
            return self.kappa_oov
        return 0.0

    def _direct_ok(self, j):
        """Odd j-2 (phone->phone direct): legal iff adjacent phones differ."""
        k = (j - 1) // 2
        return self.target[k] != self.target[k - 1]

    def _check_logp(self, logp):
        if len(logp) != self.P + 1:
            raise ValueError(f"logp length {len(logp)} != n_phones+1 {self.P + 1}")
        for v in logp:
            if not math.isfinite(v) or v > 1e-6:
                raise ValueError(f"emission must be finite log-prob <= 0, got {v!r}")
        if _logsumexp(list(logp)) > 0.05:
            raise ValueError("emissions not normalized (logsumexp > 0.05)")

    # -- backtrace ----------------------------------------------------------
    def _backtrace_counts(self):
        """Walk Viterbi backpointers from argmax final state. Returns
        (n_skips_non_oov, n_skips_oov, oov_occupied:set, path_states)."""
        if not self._bp:
            return 0, 0, set(), []
        j = max(range(self.NS), key=lambda x: self.V[x])
        path = [j]
        for t in range(len(self._bp) - 1, -1, -1):
            pred = self._bp[t][j]
            if pred < 0:
                break
            path.append(pred)
            j = pred
        path.reverse()
        n_skip_non = n_skip_oov = 0
        occupied = set()
        for a, b in zip(path, path[1:]):
            # frame index of 'b' == its position in path (0-based per step)
            if b - a == 2 and b % 2 == 0:
                skipped_phone = b // 2 - 1
                if 0 <= skipped_phone < self.L:
                    if self.oov[skipped_phone]:
                        n_skip_oov += 1
                    else:
                        n_skip_non += 1
        for st in path:
            if st % 2 == 1:
                k = (st - 1) // 2
                if self.oov[k]:
                    occupied.add(k)
        return n_skip_non, n_skip_oov, occupied, path

    def _word_llrs(self, path):
        """Per-word mean LLR attributed by best-path state per frame."""
        if not self.word_ranges or not path:
            return None
        sums = {}
        counts = {}
        # path[t] is state AFTER frame t; _llr_frames aligned by frame order
        for idx, st in enumerate(path):
            if idx >= len(self._llr_frames):
                break
            vad, d, _bs = self._llr_frames[idx]
            if not vad or d is None:
                continue
            if st % 2 == 1:
                k = (st - 1) // 2
            elif st >= 2:
                k = st // 2 - 1
            else:
                continue
            if k < 0 or k >= self.L or self.oov[k]:
                continue
            for wi, (s0, e0) in enumerate(self.word_ranges):
                if s0 <= k < e0:
                    sums[wi] = sums.get(wi, 0.0) + d
                    counts[wi] = counts.get(wi, 0) + 1
                    break
        vals = [sums[w] / counts[w] for w in sums if counts.get(w)]
        return min(vals) if vals else None

    # -- one subframe -------------------------------------------------------
    def step(self, logp, vad_active) -> VerifierState:
        self._check_logp(logp)
        NS = self.NS
        prevV, prevA, prevR, prevU = self.V, self.alpha, self.R1, self.U

        def advance(prev, j, extra_cands=()):
            """Best predecessor score for state j (no emission)."""
            cands = [(prev[j], j)]
            if j >= 1:
                pen = (self.kappa_step if j % 2 == 1 else 0.0) + self._enter_pen(j)
                cands.append((prev[j - 1] - pen, j - 1))
            if j >= 2:
                if j % 2 == 0:
                    cands.append((prev[j - 2] - self.kappa_skip, j - 2))
                elif self._direct_ok(j):
                    pen = self.kappa_step + self._enter_pen(j)
                    cands.append((prev[j - 2] - pen, j - 2))
            cands.extend(extra_cands)
            return max(cands)

        # Constrained Viterbi with backpointers
        newV = [NEG] * NS
        bp = [-1] * NS
        for j in range(NS):
            score, pred = advance(prevV, j)
            newV[j] = score + self._emit(logp, j)
            bp[j] = pred
        self._bp.append(bp)
        # Shadow R1: same graph + one-way entry edges from PREVIOUS V
        entry = {}
        for src, dst in self._r1_entries:
            pen = self.kappa_rep + (self.kappa_step if dst % 2 == 1 else 0.0)
            cand = prevV[src] - pen
            if dst not in entry or cand > entry[dst]:
                entry[dst] = cand
        newR = [NEG] * NS
        for j in range(NS):
            extras = [(entry[j], -2)] if j in entry else []
            score, _ = advance(prevR, j, extras)
            newR[j] = score + self._emit(logp, j)
        # Forward: SAME measures (logsumexp over scored predecessors)
        newA = [NEG] * NS
        for j in range(NS):
            preds = [prevA[j]]
            if j >= 1:
                pen = (self.kappa_step if j % 2 == 1 else 0.0) + self._enter_pen(j)
                preds.append(prevA[j - 1] - pen)
            if j >= 2:
                if j % 2 == 0:
                    preds.append(prevA[j - 2] - self.kappa_skip)
                elif self._direct_ok(j):
                    preds.append(prevA[j - 2] - self.kappa_step - self._enter_pen(j))
            newA[j] = _logsumexp(preds) + self._emit(logp, j)
        # Unconstrained Viterbi O(P): top-two prev scores
        order = sorted(range(self.P + 1), key=lambda b: prevU[b], reverse=True)
        top1, top2 = order[0], order[1] if len(order) > 1 else order[0]
        newU = [NEG] * (self.P + 1)
        for a in range(self.P + 1):
            best = prevU[a]  # stay
            b = top1 if top1 != a else top2
            pen = self.kappa_step if a != 0 else 0.0
            switch = prevU[b] - pen
            if switch > best:
                best = switch
            newU[a] = best + logp[a]

        self.V, self.alpha, self.R1, self.U = newV, newA, newR, newU
        v_star, u_star = max(self.V), max(self.U)
        m = max(self.alpha)
        if m == NEG:
            pi = [0.0] * NS
        else:
            pi = [math.exp(v - m) if v != NEG else 0.0 for v in self.alpha]
            tot = sum(pi) or 1.0
            pi = [x / tot for x in pi]
        p_complete = pi[NS - 1] + (pi[NS - 2] if NS >= 2 else 0.0)
        u_aud = sum(pi[j] * ((j + 1) // 2) for j in range(NS))
        best_j = max(range(NS), key=lambda x: self.V[x])

        vad = bool(vad_active)
        in_oov = best_j % 2 == 1 and self.oov[(best_j - 1) // 2]
        d_acc = None
        if vad:
            self._sil_run = 0
            self._n_active += 1
            if not in_oov:
                d_acc = (v_star - self._v_star_prev) - (u_star - self._u_star_prev)
                self._llr_hist.append(d_acc)
                self._llr_sum_active += d_acc
                self._n_llr += 1
        else:
            self._sil_run += 1
        self._llr_frames.append((vad, d_acc, best_j))
        if len(self._llr_frames) > 8192:
            self._llr_frames = self._llr_frames[-4096:]
        self._v_star_prev = v_star
        self._u_star_prev = u_star
        llr_win = (sum(self._llr_hist) / len(self._llr_hist)) if self._llr_hist else 0.0
        mean_llr = (self._llr_sum_active / self._n_llr) if self._n_llr else NEG

        # backtrace-verified counts (computed when latch is plausible)
        if p_complete >= 0.5 or self.completed:
            ns_non, ns_oov, occupied, path = self._backtrace_counts()
            self._n_skips_non_oov = ns_non
            self._n_skips_oov = ns_oov
            self._min_word_llr = self._word_llrs(path)
            oov_ok = all(k in occupied for k in range(self.L) if self.oov[k])
        else:
            oov_ok = False
            path = []
        llr_ok = (llr_win >= self.latch_llr_min and mean_llr >= self.latch_llr_min
                  and (self._min_word_llr is None or self._min_word_llr >= self.latch_llr_min))

        repeat_now = max(self.R1) > v_star + self.delta_rep
        self._repeat_run = self._repeat_run + 1 if repeat_now else 0
        repeat_flag = self._repeat_run >= self.repeat_sustain

        if not self.completed:
            end_gap = v_star - max(self.V[NS - 1], self.V[NS - 2])
            if (p_complete >= self.latch_p and end_gap <= self.latch_end_gap
                    and best_j == NS - 1 and self._n_skips_non_oov == 0
                    and oov_ok and llr_ok):
                self.completed = True
                self.frozen_llr_utt = mean_llr
        if self.completed and vad:
            self._post_latch_vad_run += 1
        elif self.completed:
            self._post_latch_vad_run = 0

        return VerifierState(
            p_complete=p_complete, u_aud=u_aud, v_star=v_star, u_star=u_star,
            llr_win=llr_win, llr_ok=llr_ok, repeat_flag=repeat_flag,
            completed=self.completed, oov_frac=self.oov_frac,
            vad_active_now=vad, vad_active_total=self._n_active,
            post_latch_vad_run=self._post_latch_vad_run, sil_run=self._sil_run,
            r1_margin=max(self.R1) - v_star,
            n_skips_non_oov=self._n_skips_non_oov,
            n_skips_oov=self._n_skips_oov,
            min_word_llr=self._min_word_llr,
        )

    def success_label(self) -> str:
        """Provenance-honest success label once latched. PARTIAL certifies
        only 'non-OOV phones verified + OOV slots acoustically occupied';
        OOV identity itself is UNVERIFIED by construction."""
        if not self.completed:
            raise ValueError("not completed")
        return "COMPLETE_VERIFIED" if self.oov_frac == 0.0 else "COMPLETE_PARTIAL_OOV_VERIFIED"


def aggregate_frame(states):
    """Aggregate 4 (or n) 50 Hz VerifierStates into one 12.5 Hz frame dict
    for controller.FrameSignals: latch/llr from LAST subframe, repeat OR-ed
    (transient alarms must not be lost by subsampling), vad = any-active."""
    if not states:
        raise ValueError("aggregate_frame needs >= 1 state")
    last = states[-1]
    return {
        "ver_completed": last.completed,
        "ver_llr_ok": last.llr_ok,
        "ver_llr_win": last.llr_win,
        "ver_repeat": any(s.repeat_flag for s in states),
        "ver_oov_frac": last.oov_frac,
        "ver_vad_active": any(s.vad_active_now for s in states),
    }
