You are an independent code reviewer (role: Neon, high effort). Find BUGS in the code below: wrong results, silent failure paths, off-by-one and denominator errors, race conditions, unsafe shell, fail-open guards, statistics that do not compute what their docstring says, tests that would pass with a wrong implementation. Do not praise; do not restate what the code does. For each finding give: severity (HIGH / MEDIUM / LOW), file and line or function, the concrete failing input or scenario, and the minimal fix. Separate findings you verified by reasoning through the code from suspicions. Finish with the three findings you would fix first. The code was written today and has run at most a few times.

CONTEXT: a model-agnostic speech analysis toolkit (pure Python, standard library). identity.py judges whether an expected phone is present from recogniser posteriors with a rule calibrated on real speech; select.py selects speech rows under an audio-hour budget by coverage objectives. Both are consumed by experiments whose conclusions depend on them.

=== FILE: src/stit/identity.py ===
     1	"""Absolute phonetic identity of expected segments, with explicit accounting (stdlib only; EXPERIMENTAL).
     2	
     3	A pair probe ("is this token more like A than like B?") measures SEPARATION of two classes. It does not say what
     4	was produced: a deleted segment, a third sound, or a damaged twin can all separate. This module answers the other
     5	question — is the expected segment THERE, as itself — and keeps the two apart.
     6	
     7	Token rows (one per expected segment, written by an external recogniser runner):
     8	    {"target": "q",                 the expected segment (reference label)
     9	     "speaker": "...",              real speech only: needed for the speaker-disjoint calibration
    10	     "op": "hit" | "sub" | "del",   what the recogniser's alignment did with the expected segment
    11	     "decoded": "k" | None,         the symbol aligned to it (None for a deletion)
    12	     "posterior": {"q": .41, "k": .30, ...},   maximum posterior per symbol in the token's window
    13	     "floor": 0.001,                the extraction floor: symbols below it are absent from `posterior`
    14	     "marked": true | false | None} optional: the judgment of a pair probe / modifier probe for this token
    15	
    16	Rules of the module (each has a regression test; they are the defects found in practice):
    17	- a token with NO EVIDENCE for the positive symbol (deleted, or the symbol below the floor) is never positive,
    18	  whatever the threshold (`evidence` returns None, `judge` returns False and counts it);
    19	- the evidence is ONE AGAINST THE REST: log posterior of the positive symbol minus the log of the best of EVERY
    20	  other symbol in the window. A two-class ratio (positive against its twin only) cannot see a third sound and is
    21	  kept only as a named, weaker mode;
    22	- a rule is used only after `calibrate` VALIDATED it on real speech with speaker-disjoint halves (threshold fitted
    23	  on one half, rates read on the other) and with NEGATIVE CONTROLS from other consonant classes; otherwise every
    24	  reading that needs it is INCONCLUSIVE;
    25	- `joint` requires base identity AND the modifier / contrast judgment on the same token; marking alone is reported
    26	  beside it and `claim` never calls it an acquired segment.
    27	"""
    28	
    29	from __future__ import annotations
    30	
    31	import hashlib
    32	import math
    33	
    34	NAME, VERSION, SCHEMA = "identity", "1", "stit.identity/0"
    35	MIN_PER_HALF, AUC_GATE, BACC_GATE, MAX_CONTROL_FA = 20, 0.90, 0.85, 0.05
    36	VALIDATED, REJECTED, NOT_TESTED, INCONCLUSIVE = "validated", "rejected", "not_tested", "INCONCLUSIVE"
    37	ONE_VS_REST, PAIR = "one_vs_rest", "pair"
    38	
    39	
    40	def account(tokens: list) -> dict:
    41	    """Per expected segment: correct, substituted (with the confusion counts) and deleted; they sum to n (pure).
    42	    Insertions have no expected segment: they belong to the utterance-level alignment (`stit.phonetics.error_rates`)."""
    43	    out: dict = {}
    44	    for t in tokens:
    45	        c = out.setdefault(str(t["target"]), {"n": 0, "correct": 0, "substituted": 0, "deleted": 0, "decoded": {}})
    46	        c["n"] += 1
    47	        if t.get("op") == "del" or t.get("decoded") is None:
    48	            c["deleted"] += 1
    49	            continue
    50	        d = str(t["decoded"])
    51	        c["decoded"][d] = c["decoded"].get(d, 0) + 1
    52	        c["correct" if d == str(t["target"]) else "substituted"] += 1
    53	    return out
    54	
    55	
    56	def evidence(token: dict, positive, mode: str = ONE_VS_REST, negative=()):
    57	    """Log-odds that the token's window holds one of the `positive` symbols; None = no evidence (pure).
    58	
    59	    None when the segment was deleted, when the row has no posteriors, or when every positive symbol is below the
    60	    extraction floor: such a token must never be judged positive (it used to tie with the floor and pass any
    61	    threshold below zero)."""
    62	    post = token.get("posterior")
    63	    if token.get("op") == "del" or not isinstance(post, dict):
    64	        return None
    65	    floor = float(token.get("floor") or 0.001)
    66	    pos = set(positive)
    67	    p = max([float(post.get(s, 0.0)) for s in pos] + [0.0])
    68	    if p < floor:
    69	        return None
    70	    if mode == ONE_VS_REST:
    71	        rest = max([float(v) for k, v in post.items() if k not in pos] + [floor])
    72	    elif mode == PAIR:
    73	        rest = max([float(post.get(s, 0.0)) for s in negative] + [floor])
    74	    else:
    75	        raise ValueError(f"unknown mode {mode!r}")
    76	    return math.log(p) - math.log(rest)
    77	
    78	
    79	def half(speaker: str) -> int:
    80	    """Stable speaker half (0 = fit, 1 = report)."""
    81	    return int(hashlib.sha256(("identity-calib:" + str(speaker)).encode()).hexdigest(), 16) % 2
    82	
    83	
    84	def auc(pos: list, neg: list):
    85	    if not pos or not neg:
    86	        return None
    87	    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    88	    return wins / (len(pos) * len(neg))
    89	
    90	
    91	def _threshold(pos: list, neg: list) -> float:
    92	    best = (-1.0, 0.0)
    93	    for t in sorted(set(pos + neg)):
    94	        s = sum(v >= t for v in pos) / len(pos) + sum(v < t for v in neg) / len(neg)
    95	        if s > best[0]:
    96	            best = (s, t)
    97	    return best[1]
    98	
    99	
   100	def calibrate(
   101	    tokens: list,
   102	    name: str,
   103	    positive_symbols,
   104	    positive_targets,
   105	    negative_targets,
   106	    control_targets=(),
   107	    mode: str = ONE_VS_REST,
   108	    negative_symbols=(),
   109	    min_per_half: int = MIN_PER_HALF,
   110	    auc_gate: float = AUC_GATE,
   111	    bacc_gate: float = BACC_GATE,
   112	    max_control_fa: float = MAX_CONTROL_FA,
   113	) -> dict:
   114	    """A calibration cell for "the window holds `positive_symbols`" from REAL speech tokens (pure).
   115	
   116	    positive_targets  expected segments whose tokens are the positive class (q; or z and zˤ for base identity z)
   117	    negative_targets  the confusable class (k; s and sˤ)
   118	    control_targets   other consonant classes (negative controls): the validated rule must judge at most
   119	                      `max_control_fa` of their report-half tokens positive, each class with >= min_per_half tokens
   120	                      counted; a class with fewer is listed as not tested and does not validate anything.
   121	    Speakers are split by a stable hash; a token without a speaker is not used. A positive token WITHOUT evidence
   122	    counts as a miss (it is in the denominator), a negative one as a correct rejection."""
   123	    ptg, ntg, ctg = set(positive_targets), set(negative_targets), set(control_targets)
   124	    data = {0: {"pos": [], "neg": []}, 1: {"pos": [], "neg": []}}
   125	    ctrl: dict = {}
   126	    no_speaker = no_evidence_pos = 0
   127	    low = -1e18  # stands for "no evidence" inside the rank statistics: below every real value
   128	    for t in tokens:
   129	        tg = str(t["target"])
   130	        if tg not in ptg and tg not in ntg and tg not in ctg:
   131	            continue
   132	        sp = t.get("speaker")
   133	        if sp is None or str(sp) in ("", "None"):
   134	            no_speaker += 1
   135	            continue
   136	        v = evidence(t, positive_symbols, mode, negative_symbols)
   137	        h = half(sp)
   138	        if tg in ptg:
   139	            no_evidence_pos += v is None
   140	            data[h]["pos"].append(low if v is None else v)
   141	        elif tg in ntg:
   142	            data[h]["neg"].append(low if v is None else v)
   143	        else:
   144	            ctrl.setdefault(tg, {0: [], 1: []})[h].append(low if v is None else v)
   145	    fit, rep = data[0], data[1]
   146	    cell = {
   147	        "schema": SCHEMA,
   148	        "evaluator": {"name": NAME, "version": VERSION},
   149	        "name": name,
   150	        "mode": mode,
   151	        "positive_symbols": sorted(positive_symbols),
   152	        "negative_symbols": sorted(negative_symbols),
   153	        "positive_targets": sorted(ptg),
   154	        "negative_targets": sorted(ntg),
   155	        "control_targets": sorted(ctg),
   156	        "tokens": {"fit": {k: len(v) for k, v in fit.items()}, "report": {k: len(v) for k, v in rep.items()}},
   157	        "tokens_without_speaker": no_speaker,
   158	        "positive_tokens_without_evidence": no_evidence_pos,
   159	        "split": "speaker-disjoint halves (stable hash); threshold from the fit half, rates from the report half",
   160	        "limits": "real recordings only; one recogniser's window posteriors; generated speech is outside the "
   161	        "calibrated domain",
   162	    }
   163	    if min(len(fit["pos"]), len(fit["neg"]), len(rep["pos"]), len(rep["neg"])) < min_per_half:
   164	        return {
   165	            **cell,
   166	            "status": NOT_TESTED,
   167	            "reasons": [f"fewer than {min_per_half} tokens of a class in a speaker half"],
   168	        }
   169	    thr = _threshold([v for v in fit["pos"] if v > low] or fit["pos"], fit["neg"])
   170	    sens = sum(v >= thr for v in rep["pos"]) / len(rep["pos"])
   171	    spec = sum(v < thr for v in rep["neg"]) / len(rep["neg"])
   172	    a = auc(rep["pos"], rep["neg"])
   173	    reasons = []
   174	    if a < auc_gate or (sens + spec) / 2 < bacc_gate:
   175	        reasons.append(f"AUC {a:.3f}, balanced accuracy {(sens + spec) / 2:.3f}")
   176	    controls = {}
   177	    for tg, hv in sorted(ctrl.items()):
   178	        vals = hv[1]
   179	        if len(vals) < min_per_half:
   180	            controls[tg] = {"status": NOT_TESTED, "n": len(vals)}
   181	            continue
   182	        fa = sum(v >= thr for v in vals) / len(vals)
   183	        controls[tg] = {"n": len(vals), "judged_positive": round(fa, 4)}
   184	        if fa > max_control_fa:
   185	            reasons.append(f"negative control {tg}: {fa:.3f} judged positive")
   186	    if ctg and not any("judged_positive" in c for c in controls.values()):
   187	        reasons.append("no negative control class had enough tokens")
   188	    return {
   189	        **cell,
   190	        "threshold": thr,
   191	        "auc": round(a, 4),
   192	        "sensitivity": round(sens, 4),
   193	        "specificity": round(spec, 4),
   194	        "balanced_accuracy": round((sens + spec) / 2, 4),
   195	        "negative_controls": controls,
   196	        "status": REJECTED if reasons else VALIDATED,
   197	        "reasons": reasons,
   198	    }
   199	
   200	
   201	def judge(token: dict, cell: dict):
   202	    """True / False for a VALIDATED cell (False without evidence); None when the cell may not be used (pure)."""
   203	    if cell.get("status") != VALIDATED:
   204	        return None
   205	    v = evidence(token, cell["positive_symbols"], cell["mode"], cell.get("negative_symbols") or ())
   206	    return v is not None and v >= cell["threshold"]
   207	
   208	
   209	def joint(tokens: list, target: str, twin: str, cell: dict) -> dict:
   210	    """Base identity AND modifier / contrast marking on the same token, with the twin's side (pure).
   211	
   212	    `cell` judges the identity the TARGET should have (for a modified segment: its base consonant; for a segment
   213	    with its own symbol: that symbol). `marked` on a token is the pair / modifier probe's judgment. Without a
   214	    validated cell the reading is INCONCLUSIVE and holds only the accounting and the marking counts."""
   215	    tg = [t for t in tokens if str(t["target"]) == target]
   216	    tw = [t for t in tokens if str(t["target"]) == twin]
   217	    probed = [t for t in tg if t.get("marked") is not None]
   218	    out = {
   219	        "schema": SCHEMA,
   220	        "target": target,
   221	        "twin": twin,
   222	        "n": len(tg),
   223	        "accounting": account(tg + tw),
   224	        "probed": len(probed),
   225	        "marked": sum(bool(t["marked"]) for t in probed),
   226	        "twin_n": len(tw),
   227	        "twin_probed": sum(t.get("marked") is not None for t in tw),
   228	        "twin_false_alarm": sum(bool(t.get("marked")) for t in tw if t.get("marked") is not None),
   229	    }
   230	    if cell.get("status") != VALIDATED:
   231	        return {
   232	            **out,
   233	            "status": INCONCLUSIVE,
   234	            "reason": f"identity cell {cell.get('name')!r} is {cell.get('status')}",
   235	            "claim": claim({**out, "status": INCONCLUSIVE}),
   236	        }
   237	    ident = [bool(judge(t, cell)) for t in tg]
   238	    no_ev = sum(
   239	        evidence(t, cell["positive_symbols"], cell["mode"], cell.get("negative_symbols") or ()) is None for t in tg
   240	    )
   241	    out.update(
   242	        {
   243	            "status": "COMPLETE",
   244	            "identity": sum(ident),
   245	            "without_evidence": no_ev,
   246	            "marked_and_identity": sum(i and bool(t.get("marked")) for i, t in zip(ident, tg)),
   247	            "twin_judged_positive": sum(bool(judge(t, cell)) for t in tw),
   248	        }
   249	    )
   250	    return {**out, "claim": claim(out)}
   251	
   252	
   253	def claim(j: dict) -> str:
   254	    """What a joint reading supports, in words that cannot be mistaken for more (pure)."""
   255	    if j.get("status") != "COMPLETE":
   256	        return "marking only: pairwise discrimination by a probe, identity NOT evaluated (no validated identity rule)"
   257	    return (
   258	        "joint count: tokens judged as the expected base AND marked; compare with the same count on real speech — "
   259	        "marking without identity is not an acquired segment"
   260	    )

=== FILE: src/stit/select.py ===
     1	"""Objective-driven selection of speech rows under an audio-hour budget (stdlib only; EXPERIMENTAL).
     2	
     3	One source corpus, different subsets for different objectives: an acquisition set that covers a language's phones
     4	and contexts in few hours, a compact replay set, a matched random baseline to compare them with. This module only
     5	SELECTS from labels and metadata (it reads no audio); whether a selected subset trains a better model is an
     6	experiment, and "coverage selection helps" may be claimed only against the matched random baseline of
     7	``random_matched`` (same budget, same speaker cap, same duration limits, same exclusions).
     8	
     9	Rows: ``{"id", "ipa", "duration" (seconds), "speaker", ...}``; optional per-row ``"quality"`` in [0, 1] (alignment
    10	confidence, recording quality: any calibrated score) multiplies the row's gain.
    11	
    12	Objective (monotone submodular, so greedy selection is within 1 - 1/e of the best subset for the cardinality case;
    13	with durations the greedy rule is gain per second):
    14	    F(S) = sum over units u of  w(u) * log(1 + count_S(u))
    15	units = phones (``stit.phonetics.segment``) and, with ``context=True``, ordered phone pairs inside the utterance.
    16	``weights``: "uniform" (every unit 1), "rare" (inverse square root of the unit's corpus frequency: rare phones and
    17	contexts first) or a dict unit -> weight (model weaknesses, regression risks, contrasts to protect: any unit named
    18	there gets that weight, the others 1). The concave count means the tenth example of a phone is worth less than the
    19	first: coverage first, then balance, never one speaker's favourite sentence repeated.
    20	
    21	Profiles (``PROFILES``; a profile is a small dict of the settings below, not a quality score): the SAME corpus
    22	gives different subsets for different objectives.
    23	    breadth    log utility, rarity weights: as many phone and context types as possible (the first selector)
    24	    depth      a target number of examples per context (5), then almost nothing: exposure, not variety
    25	    balanced   targets for phones (20) and contexts (3), with distinct speakers counted inside each target
    26	    rare_floor every phone gets a minimum exposure (20) before anything else counts; contexts weigh little
    27	    retention  protect a given set of units (``protect``: a model's validated contrasts, plain twins, past
    28	               regressions): each gets ``target`` examples from distinct speakers; everything else weighs little
    29	Utility of a unit seen c times: "log" = log(1 + c); "target" = min(c, T) / T plus a small residual beyond T
    30	(``residual``), so the T-th example is worth as much as the first and the next ones almost nothing. ``speaker_bonus``
    31	adds, per unit, a gain for each NEW speaker up to ``speaker_target`` (diversity inside a target, not only over the
    32	whole subset). Both stay monotone submodular, so the lazy greedy rule is unchanged.
    33	None of this says a subset trains a model better: ``curves`` gives the CPU comparison (coverage at several
    34	exposure thresholds and budgets, against the matched random baseline over seeds); the training comparison is the
    35	consumer's experiment.
    36	
    37	Constraints: total seconds <= budget; seconds per speaker <= ``speaker_cap_s``; duration limits; ``exclude``
    38	(ids, speakers or normalised texts that belong to calibration or evaluation: they are removed BEFORE selection, and
    39	the report counts them).
    40	"""
    41	
    42	from __future__ import annotations
    43	
    44	import heapq
    45	import math
    46	import random
    47	from collections import Counter
    48	
    49	from . import phonetics
    50	
    51	NAME, VERSION, SCHEMA = "select", "1", "stit.selection/0"
    52	
    53	
    54	PROFILE_KEYS = {
    55	    "utility",
    56	    "target",
    57	    "context_target",
    58	    "residual",
    59	    "weights",
    60	    "context_weight",
    61	    "speaker_bonus",
    62	    "speaker_target",
    63	    "protect",
    64	    "other_weight",
    65	}
    66	PROFILES = {
    67	    "breadth": {"utility": "log", "weights": "rare"},
    68	    "depth": {"utility": "target", "target": 20, "context_target": 5, "weights": "uniform"},
    69	    "balanced": {
    70	        "utility": "target",
    71	        "target": 20,
    72	        "context_target": 3,
    73	        "weights": "uniform",
    74	        "speaker_bonus": 0.5,
    75	        "speaker_target": 3,
    76	    },
    77	    "rare_floor": {"utility": "target", "target": 20, "context_target": 2, "weights": "uniform", "context_weight": 0.2},
    78	    "retention": {
    79	        "utility": "target",
    80	        "target": 10,
    81	        "context_target": 10,
    82	        "weights": "uniform",
    83	        "speaker_bonus": 1.0,
    84	        "speaker_target": 5,
    85	        "other_weight": 0.05,
    86	    },
    87	}
    88	
    89	
    90	def units_of(ipa: str, context: bool = True) -> list:
    91	    """Coverage units of one utterance: its phones and, with ``context``, its ordered phone pairs (pure)."""
    92	    ph = phonetics.segment(ipa)
    93	    return ph + ([f"{a}+{b}" for a, b in zip(ph, ph[1:])] if context else [])
    94	
    95	
    96	def _norm_text(row: dict) -> str:
    97	    return " ".join(str(row.get("text") or row.get("ipa") or "").lower().split())
    98	
    99	
   100	def admissible(rows: list, exclude: dict | None = None, min_s: float = 0.0, max_s: float = 1e9) -> tuple:
   101	    """Rows that may be selected, and why the others were removed (pure).
   102	
   103	    ``exclude`` = {"ids": [...], "speakers": [...], "texts": [...]}: held-out material never enters a training
   104	    selection. A row without a positive duration or without labels is removed and counted."""
   105	    ex = exclude or {}
   106	    ids, spk, txt = set(map(str, ex.get("ids", ()))), set(map(str, ex.get("speakers", ()))), set(ex.get("texts", ()))
   107	    keep, why = [], Counter()
   108	    for r in rows:
   109	        d = float(r.get("duration") or 0.0)
   110	        if d <= 0 or not str(r.get("ipa") or "").strip():
   111	            why["no_duration_or_labels"] += 1
   112	        elif not min_s <= d <= max_s:
   113	            why["duration_limits"] += 1
   114	        elif str(r.get("id")) in ids:
   115	            why["excluded_id"] += 1
   116	        elif str(r.get("speaker")) in spk:
   117	            why["excluded_speaker"] += 1
   118	        elif _norm_text(r) in txt:
   119	            why["excluded_text"] += 1
   120	        else:
   121	            keep.append(r)
   122	    return keep, dict(why)
   123	
   124	
   125	def _weights(rows_units: list, weights) -> dict:
   126	    freq = Counter(u for us in rows_units for u in set(us))
   127	    if weights == "uniform":
   128	        return {u: 1.0 for u in freq}
   129	    if weights == "rare":
   130	        return {u: 1.0 / math.sqrt(c) for u, c in freq.items()}
   131	    if isinstance(weights, dict):
   132	        return {u: float(weights.get(u, 1.0)) for u in freq}
   133	    raise ValueError(f"unknown weights {weights!r}")
   134	
   135	
   136	def greedy(
   137	    rows: list,
   138	    budget_s: float,
   139	    speaker_cap_s: float | None = None,
   140	    context: bool = True,
   141	    weights="rare",
   142	    exclude: dict | None = None,
   143	    min_s: float = 0.0,
   144	    max_s: float = 1e9,
   145	    profile: str | dict | None = None,
   146	) -> dict:
   147	    """Coverage selection: repeatedly take the row with the largest marginal gain per second that still fits (pure,
   148	    deterministic: ties go to the smaller id). Lazy evaluation keeps it fast (gains only shrink).
   149	
   150	    ``profile``: a name of ``PROFILES`` or a dict with any of utility, target, context_target, residual, weights,
   151	    context_weight, speaker_bonus, speaker_target, protect, other_weight (see the module text). Without a profile
   152	    the selector is the first one (log utility with ``weights``)."""
   153	    prof = dict(PROFILES[profile]) if isinstance(profile, str) else dict(profile or {})
   154	    unknown = set(prof) - PROFILE_KEYS
   155	    if unknown:
   156	        raise ValueError(f"unknown profile settings {sorted(unknown)}")
   157	    weights = prof.get("weights", weights)
   158	    pool, removed = admissible(rows, exclude, min_s, max_s)
   159	    us = [units_of(r["ipa"], context) for r in pool]
   160	    w = _weights(us, weights)
   161	    protect = set(prof.get("protect") or ())
   162	    if protect:  # a retention objective: the protected units carry the weight, the rest a little
   163	        w = {u: (1.0 if u in protect else float(prof.get("other_weight", 0.05))) for u in w}
   164	    cw = float(prof.get("context_weight", 1.0))
   165	    if cw != 1.0:
   166	        w = {u: (v * cw if "+" in u else v) for u, v in w.items()}
   167	    utility, residual = prof.get("utility", "log"), float(prof.get("residual", 0.02))
   168	    t_phone, t_ctx = prof.get("target", 5), prof.get("context_target", prof.get("target", 5))
   169	    bonus, spk_target = float(prof.get("speaker_bonus", 0.0)), int(prof.get("speaker_target", 0))
   170	    cnt: Counter = Counter()
   171	    per_spk: Counter = Counter()
   172	    unit_spk: dict = {}
   173	
   174	    def step(u: str, c: int) -> float:
   175	        """Marginal utility of one more example of unit u seen c times."""
   176	        if utility == "log":
   177	            return math.log(2 + c) - math.log(1 + c)
   178	        t = t_ctx if "+" in u else t_phone
   179	        t = t.get(u, 1) if isinstance(t, dict) else t
   180	        return 1.0 / t if c < t else residual * (math.log(2 + c - t) - math.log(1 + c - t))
   181	
   182	    def gain(i: int) -> float:
   183	        sp = str(pool[i].get("speaker"))
   184	        g = 0.0
   185	        for u in set(us[i]) if bonus else us[i]:
   186	            n = us[i].count(u) if bonus else 1
   187	            g += w[u] * sum(step(u, cnt[u] + k) for k in range(n))
   188	            if bonus and len(unit_spk.get(u, ())) < spk_target and sp not in unit_spk.get(u, ()):
   189	                g += w[u] * bonus
   190	        return g * float(pool[i].get("quality", 1.0)) / float(pool[i]["duration"])
   191	
   192	    heap = [(-gain(i), str(pool[i].get("id")), i) for i in range(len(pool))]
   193	    heapq.heapify(heap)
   194	    chosen, total = [], 0.0
   195	    while heap:
   196	        g, key, i = heapq.heappop(heap)
   197	        d, sp = float(pool[i]["duration"]), str(pool[i].get("speaker"))
   198	        if total + d > budget_s or (speaker_cap_s is not None and per_spk[sp] + d > speaker_cap_s):
   199	            continue  # does not fit: dropped for good (totals only grow)
   200	        fresh = -gain(i)
   201	        if heap and fresh > heap[0][0] + 1e-12:  # its gain went down since it was queued: requeue
   202	            heapq.heappush(heap, (fresh, key, i))
   203	            continue
   204	        chosen.append(i)
   205	        total += d
   206	        per_spk[sp] += d
   207	        cnt.update(us[i])
   208	        if bonus:
   209	            for u in set(us[i]):
   210	                unit_spk.setdefault(u, set()).add(sp)
   211	    sel = [pool[i] for i in chosen]
   212	    return {
   213	        "schema": SCHEMA,
   214	        "method": "greedy_coverage",
   215	        "selector": {"name": NAME, "version": VERSION},
   216	        "settings": {
   217	            "budget_s": budget_s,
   218	            "speaker_cap_s": speaker_cap_s,
   219	            "context": context,
   220	            "weights": weights if isinstance(weights, str) else "custom",
   221	            "min_s": min_s,
   222	            "max_s": max_s,
   223	            "profile": profile
   224	            if isinstance(profile, str)
   225	            else ({**prof, "protect": sorted(protect)} if prof else None),
   226	        },
   227	        "removed_before_selection": removed,
   228	        "pool_rows": len(pool),
   229	        "rows": sel,
   230	        "coverage": describe(sel, pool, context),
   231	    }
   232	
   233	
   234	def random_matched(
   235	    rows: list,
   236	    budget_s: float,
   237	    seed: int,
   238	    speaker_cap_s: float | None = None,
   239	    context: bool = True,
   240	    exclude: dict | None = None,
   241	    min_s: float = 0.0,
   242	    max_s: float = 1e9,
   243	) -> dict:
   244	    """The baseline of every selection claim: a random order of the same admissible pool, filled under the same
   245	    budget, speaker cap and duration limits (pure given the seed)."""
   246	    pool, removed = admissible(rows, exclude, min_s, max_s)
   247	    order = sorted(range(len(pool)), key=lambda i: str(pool[i].get("id")))
   248	    random.Random(seed).shuffle(order)
   249	    per_spk: Counter = Counter()
   250	    sel, total = [], 0.0
   251	    for i in order:
   252	        d, sp = float(pool[i]["duration"]), str(pool[i].get("speaker"))
   253	        if total + d > budget_s or (speaker_cap_s is not None and per_spk[sp] + d > speaker_cap_s):
   254	            continue
   255	        sel.append(pool[i])
   256	        total += d
   257	        per_spk[sp] += d
   258	    return {
   259	        "schema": SCHEMA,
   260	        "method": "random_matched",
   261	        "selector": {"name": NAME, "version": VERSION},
   262	        "settings": {
   263	            "budget_s": budget_s,
   264	            "speaker_cap_s": speaker_cap_s,
   265	            "context": context,
   266	            "seed": seed,
   267	            "min_s": min_s,
   268	            "max_s": max_s,
   269	        },
   270	        "removed_before_selection": removed,
   271	        "pool_rows": len(pool),
   272	        "rows": sel,
   273	        "coverage": describe(sel, pool, context),
   274	    }
   275	
   276	
   277	def _at_least(counts, ks) -> dict:
   278	    return {str(k): sum(1 for c in counts.values() if c >= k) for k in ks}
   279	
   280	
   281	def _token_share(sel_counts, pool_counts):
   282	    """Share of the pool's context TOKENS whose context type is present in the subset: frequent contexts weigh by
   283	    their frequency (a subset can cover many rare types and still miss little of what is actually spoken)."""
   284	    total = sum(pool_counts.values())
   285	    return round(sum(c for u, c in pool_counts.items() if u in sel_counts) / total, 4) if total else None
   286	
   287	
   288	def describe(sel: list, pool: list, context: bool = True) -> dict:
   289	    """What a subset covers of its pool: phones and contexts present, how thinly, speakers, durations, repeats
   290	    (pure)."""
   291	
   292	    def split(rows):
   293	        ph, cx = Counter(), Counter()
   294	        for r in rows:
   295	            for u in units_of(r["ipa"], context):
   296	                (cx if "+" in u else ph)[u] += 1
   297	        return ph, cx
   298	
   299	    ph_s, cx_s = split(sel)
   300	    ph_p, cx_p = split(pool)
   301	    dur = sorted(float(r["duration"]) for r in sel)
   302	    spk = Counter(str(r.get("speaker")) for r in sel)
   303	    spk_s = Counter()
   304	    for r in sel:
   305	        spk_s[str(r.get("speaker"))] += float(r["duration"])
   306	    texts = Counter(_norm_text(r) for r in sel)
   307	    q = (lambda p: dur[min(len(dur) - 1, int(p * len(dur)))]) if dur else (lambda p: None)
   308	    return {
   309	        "rows": len(sel),
   310	        "seconds": round(sum(dur), 3),
   311	        "speakers": len(spk),
   312	        "largest_speaker_share": round(max(spk_s.values()) / sum(dur), 4) if dur else None,
   313	        "phones": {
   314	            "in_pool": len(ph_p),
   315	            "covered": len(ph_s),
   316	            "missing": sorted(set(ph_p) - set(ph_s)),
   317	            "with_fewer_than_5": sorted(u for u in ph_s if ph_s[u] < 5),
   318	            "min_count": min(ph_s.values()) if ph_s else 0,
   319	            "with_at_least": _at_least(ph_s, (5, 20, 50)),
   320	            "tokens": sum(ph_s.values()),
   321	        },
   322	        # how many contexts are seen ONCE is not how many are learnable: the count of contexts with at least k
   323	        # examples says how much of the coverage carries enough exposure
   324	        "contexts": {
   325	            "in_pool": len(cx_p),
   326	            "covered": len(cx_s),
   327	            "with_at_least": _at_least(cx_s, (2, 3, 5, 10)),
   328	            "share_of_pool_tokens_covered": _token_share(cx_s, cx_p),
   329	        }
   330	        if context
   331	        else None,
   332	        "duration_s": {"q05": q(0.05), "q50": q(0.5), "q95": q(0.95)},
   333	        "repeated_texts": sum(c - 1 for c in texts.values() if c > 1),
   334	    }
   335	
   336	
   337	def curves(
   338	    rows: list,
   339	    budgets_s: list,
   340	    profiles=("breadth", "depth", "balanced", "rare_floor"),
   341	    seeds=(1, 2, 3, 4, 5),
   342	    speaker_cap_s: float | None = None,
   343	    exclude: dict | None = None,
   344	    min_s: float = 0.0,
   345	    max_s: float = 1e9,
   346	) -> dict:
   347	    """CPU comparison of selection profiles with the matched random baseline at several audio budgets (pure).
   348	
   349	    Per budget and method: phones and contexts present, contexts and phones by number of examples, the share of the
   350	    pool's context tokens whose type is held, speakers and the median row. The random baseline is the mean over
   351	    ``seeds`` with its minimum and maximum for the two headline counts. These are corpus statistics: whether a
   352	    profile trains a model better is not answered here."""
   353	    pool, _ = admissible(rows, exclude, min_s, max_s)
   354	    out = {"schema": SCHEMA, "pool_rows": len(pool), "budgets_s": list(budgets_s), "methods": {}}
   355	    kw = dict(speaker_cap_s=speaker_cap_s, exclude=exclude, min_s=min_s, max_s=max_s)
   356	
   357	    def brief(d):
   358	        return {
   359	            "rows": d["rows"],
   360	            "seconds": d["seconds"],
   361	            "speakers": d["speakers"],
   362	            "phones": d["phones"]["covered"],
   363	            "phones_at_least": d["phones"]["with_at_least"],
   364	            "contexts": d["contexts"]["covered"],
   365	            "contexts_at_least": d["contexts"]["with_at_least"],
   366	            "token_share": d["contexts"]["share_of_pool_tokens_covered"],
   367	            "median_row_s": d["duration_s"]["q50"],
   368	        }
   369	
   370	    for b in budgets_s:
   371	        rnd = [brief(random_matched(rows, b, s, **kw)["coverage"]) for s in seeds]
   372	        mean = {}
   373	        for k in ("rows", "seconds", "speakers", "phones", "contexts", "token_share", "median_row_s"):
   374	            mean[k] = round(sum(r[k] for r in rnd) / len(rnd), 3)
   375	        for k in ("phones_at_least", "contexts_at_least"):
   376	            mean[k] = {t: round(sum(r[k][t] for r in rnd) / len(rnd), 1) for t in rnd[0][k]}
   377	        mean["contexts_min_max"] = [min(r["contexts"] for r in rnd), max(r["contexts"] for r in rnd)]
   378	        mean["contexts_at_least_5_min_max"] = [
   379	            min(r["contexts_at_least"]["5"] for r in rnd),
   380	            max(r["contexts_at_least"]["5"] for r in rnd),
   381	        ]
   382	        out["methods"].setdefault("random", {})[str(b)] = mean
   383	        for name in profiles:
   384	            prof = name if isinstance(name, str) else name[1]
   385	            label = name if isinstance(name, str) else name[0]
   386	            out["methods"].setdefault(label, {})[str(b)] = brief(greedy(rows, b, profile=prof, **kw)["coverage"])
   387	    return out

=== FILE: tests/test_identity.py ===
     1	"""stit.identity: regression cases for evaluator defects found on a real project (synthetic tokens only)."""
     2	
     3	import random
     4	
     5	from stit import identity as I
     6	
     7	
     8	def tok(target, post, speaker="s0", op="hit", decoded=None, marked=None):
     9	    decoded = decoded if decoded is not None else (None if op == "del" else max(post, key=post.get))
    10	    return {
    11	        "target": target,
    12	        "speaker": speaker,
    13	        "op": op,
    14	        "decoded": decoded,
    15	        "posterior": post,
    16	        "floor": 0.001,
    17	        "marked": marked,
    18	    }
    19	
    20	
    21	def real_speech(seed=0, n_speakers=24, per=6, control_leak=0.0):
    22	    """q and k tokens of many speakers; q windows carry q, k windows carry k; p / t are other consonant classes."""
    23	    r = random.Random(seed)
    24	    out = []
    25	    for s in range(n_speakers):
    26	        sp = f"spk{s}"
    27	        for _ in range(per):
    28	            out.append(tok("q", {"q": r.uniform(0.5, 0.9), "k": r.uniform(0.01, 0.2)}, sp))
    29	            out.append(tok("k", {"k": r.uniform(0.5, 0.9), "q": r.uniform(0.002, 0.05)}, sp))
    30	            for c in ("p", "t"):
    31	                post = {c: r.uniform(0.5, 0.9)}
    32	                if r.random() < control_leak:
    33	                    post = {"q": 0.8, c: 0.1}
    34	                out.append(tok(c, post, sp))
    35	    return out
    36	
    37	
    38	def cell(**kw):
    39	    return I.calibrate(real_speech(**kw), "q", ["q"], ["q"], ["k"], control_targets=["p", "t"])
    40	
    41	
    42	def test_accounting_separates_correct_substituted_deleted_and_sums_to_n():
    43	    toks = [
    44	        tok("q", {"q": 0.8}),
    45	        tok("q", {"k": 0.7}),
    46	        tok("q", {"p": 0.6}),
    47	        tok("q", {}, op="del"),
    48	        tok("k", {"k": 0.9}),
    49	    ]
    50	    a = I.account(toks)
    51	    assert a["q"] == {"n": 4, "correct": 1, "substituted": 2, "deleted": 1, "decoded": {"q": 1, "k": 1, "p": 1}}
    52	    assert all(c["correct"] + c["substituted"] + c["deleted"] == c["n"] for c in a.values())
    53	
    54	
    55	def test_case_deleted_token_never_satisfies_identity():
    56	    """Defect: a token without the positive symbol got the floor on both sides (log-ratio 0) and passed any
    57	    threshold below zero; deleted segments were counted as present."""
    58	    c = cell()
    59	    assert c["status"] == I.VALIDATED
    60	    c = {**c, "threshold": -5.0}  # even a threshold far below zero
    61	    deleted = tok("q", {}, op="del")
    62	    absent = tok("q", {"s": 0.9})  # another sound entirely; q below the floor
    63	    assert I.evidence(deleted, ["q"]) is None and I.evidence(absent, ["q"]) is None
    64	    assert I.judge(deleted, c) is False and I.judge(absent, c) is False
    65	    j = I.joint([deleted, absent, tok("q", {"q": 0.9}, marked=True)], "q", "k", c)
    66	    assert j["identity"] == 1 and j["without_evidence"] == 2
    67	
    68	
    69	def test_case_pair_rule_is_blind_to_a_third_sound():
    70	    """Defect: "q rather than k" passed a q realised as p. One against the rest sees it; the pair mode is kept only
    71	    to show the difference."""
    72	    as_p = tok("q", {"p": 0.85, "q": 0.05, "k": 0.002})
    73	    assert I.evidence(as_p, ["q"], I.PAIR, ["k"]) > 0  # the two-class ratio says "q"
    74	    assert I.evidence(as_p, ["q"], I.ONE_VS_REST) < 0  # against the rest: not q
    75	    assert I.judge(as_p, cell()) is False
    76	
    77	
    78	def test_case_pair_probe_marking_is_not_identity():
    79	    """A probe marks 10 of 10 targets; the identity rule finds the base in 3: the joint count is 3 and the claim
    80	    never says the segment was acquired."""
    81	    c = cell()
    82	    toks = [tok("q", {"q": 0.8, "k": 0.05}, marked=True) for _ in range(3)] + [
    83	        tok("q", {"p": 0.7, "k": 0.1}, marked=True) for _ in range(7)
    84	    ]
    85	    toks += [tok("k", {"ɡ": 0.8}, marked=False) for _ in range(4)] + [tok("k", {"k": 0.8}, marked=True)]
    86	    j = I.joint(toks, "q", "k", c)
    87	    assert (j["marked"], j["identity"], j["marked_and_identity"]) == (10, 3, 3)
    88	    assert j["twin_false_alarm"] == 1 and j["accounting"]["k"]["substituted"] == 4  # a damaged twin is visible
    89	    assert "not an acquired segment" in j["claim"]
    90	
    91	
    92	def test_unvalidated_cell_makes_every_reading_inconclusive():
    93	    few = I.calibrate(real_speech(n_speakers=2, per=2), "q", ["q"], ["q"], ["k"])
    94	    assert few["status"] == I.NOT_TESTED
    95	    toks = [tok("q", {"q": 0.9}, marked=True)]
    96	    assert I.judge(toks[0], few) is None
    97	    j = I.joint(toks, "q", "k", few)
    98	    assert j["status"] == I.INCONCLUSIVE and "identity" not in j and j["marked"] == 1
    99	    assert j["claim"].startswith("marking only")
   100	
   101	
   102	def test_calibration_is_speaker_disjoint_and_counts_missing_evidence_as_misses():
   103	    toks = real_speech()
   104	    c = I.calibrate(toks, "q", ["q"], ["q"], ["k"])
   105	    halves = {}
   106	    for t in toks:
   107	        halves.setdefault(t["speaker"], set()).add(I.half(t["speaker"]))
   108	    assert all(len(h) == 1 for h in halves.values())  # no speaker on both sides
   109	    assert c["tokens"]["fit"]["pos"] + c["tokens"]["report"]["pos"] == sum(t["target"] == "q" for t in toks)
   110	    worse = toks + [tok("q", {}, sp, op="del") for sp in halves for _ in range(6)]  # half of the real q tokens deleted
   111	    c2 = I.calibrate(worse, "q", ["q"], ["q"], ["k"])
   112	    assert c2["positive_tokens_without_evidence"] == 6 * len(halves)
   113	    assert c2["sensitivity"] < 0.6 and c2["status"] == I.REJECTED  # deletions are misses, not skipped
   114	
   115	
   116	def test_negative_controls_from_other_classes_can_reject_a_rule():
   117	    ok, leaky = cell(), cell(control_leak=0.3)
   118	    assert ok["status"] == I.VALIDATED and ok["negative_controls"]["p"]["judged_positive"] <= I.MAX_CONTROL_FA
   119	    assert leaky["status"] == I.REJECTED and any("negative control" in r for r in leaky["reasons"])
   120	    none = I.calibrate(
   121	        [t for t in real_speech() if t["target"] in ("q", "k")], "q", ["q"], ["q"], ["k"], control_targets=["p"]
   122	    )
   123	    assert none["status"] == I.REJECTED and "no negative control class had enough tokens" in none["reasons"]
   124	
   125	
   126	def test_tokens_without_speaker_are_not_used():
   127	    toks = real_speech() + [{**tok("q", {"q": 0.9}), "speaker": None} for _ in range(5)]
   128	    assert I.calibrate(toks, "q", ["q"], ["q"], ["k"])["tokens_without_speaker"] == 5

=== FILE: tests/test_select.py ===
     1	"""stit.select: coverage selection under an audio budget against its matched random baseline (synthetic rows)."""
     2	
     3	import random
     4	
     5	from stit import select as S
     6	
     7	COMMON = ["pa ta ka", "ta ka pa", "ka pa ta", "pa ka ta", "ta pa ka"]
     8	RARE = ["ʃa ʒa", "ŋa ɲa", "ʁa χa", "θa ða"]
     9	
    10	
    11	def corpus(seed=0, speakers=10, n=400):
    12	    """Mostly common sentences; each rare sentence type appears a handful of times, on few speakers."""
    13	    r = random.Random(seed)
    14	    rows = []
    15	    for i in range(n):
    16	        rare = r.random() < 0.04
    17	        rows.append(
    18	            {
    19	                "id": f"u{i:04d}",
    20	                "ipa": r.choice(RARE if rare else COMMON),
    21	                "duration": r.choice([3.0, 4.0, 5.0]),
    22	                "speaker": f"s{r.randrange(2) if rare else r.randrange(speakers)}",
    23	            }
    24	        )
    25	    return rows
    26	
    27	
    28	def test_budget_speaker_cap_and_limits_are_respected_by_both_methods():
    29	    rows = corpus()
    30	    for out in (
    31	        S.greedy(rows, 120.0, speaker_cap_s=30.0, min_s=3.5),
    32	        S.random_matched(rows, 120.0, 1, speaker_cap_s=30.0, min_s=3.5),
    33	    ):
    34	        sel = out["rows"]
    35	        assert sum(r["duration"] for r in sel) <= 120.0 and all(r["duration"] >= 3.5 for r in sel)
    36	        per = {}
    37	        for r in sel:
    38	            per[r["speaker"]] = per.get(r["speaker"], 0) + r["duration"]
    39	        assert max(per.values()) <= 30.0
    40	        assert out["removed_before_selection"]["duration_limits"] > 0 and out["coverage"]["seconds"] <= 120.0
    41	
    42	
    43	def test_greedy_covers_rare_phones_that_a_matched_random_draw_misses():
    44	    rows = corpus()
    45	    g = S.greedy(rows, 60.0)["coverage"]
    46	    assert g["phones"]["missing"] == []  # every phone of the pool within one minute
    47	    misses = [len(S.random_matched(rows, 60.0, s)["coverage"]["phones"]["missing"]) for s in range(20)]
    48	    assert sum(m > 0 for m in misses) >= 15  # the random baseline usually misses some
    49	    assert g["contexts"]["covered"] >= max(
    50	        S.random_matched(rows, 60.0, s)["coverage"]["contexts"]["covered"] for s in range(20)
    51	    )
    52	
    53	
    54	def test_concave_counts_prefer_balance_over_repeating_one_sentence():
    55	    rows = [{"id": f"a{i}", "ipa": "pa ta ka", "duration": 3.0, "speaker": "s0"} for i in range(30)]
    56	    rows += [{"id": f"b{i}", "ipa": "ʃa ʒa", "duration": 3.0, "speaker": "s1"} for i in range(30)]
    57	    sel = S.greedy(rows, 60.0, weights="uniform")["rows"]
    58	    kinds = [r["ipa"] for r in sel]
    59	    assert 6 <= kinds.count("ʃa ʒa") <= 14 and len(sel) == 20  # both kinds, neither alone
    60	
    61	
    62	def test_held_out_material_never_enters_a_selection():
    63	    rows = corpus()
    64	    ex = {"ids": ["u0001", "u0002"], "speakers": ["s0"], "texts": ["ʁa χa"]}
    65	    for out in (S.greedy(rows, 300.0, exclude=ex), S.random_matched(rows, 300.0, 3, exclude=ex)):
    66	        sel = out["rows"]
    67	        assert not {r["id"] for r in sel} & {"u0001", "u0002"}
    68	        assert all(r["speaker"] != "s0" and r["ipa"] != "ʁa χa" for r in sel)
    69	        assert out["removed_before_selection"]["excluded_speaker"] > 0
    70	
    71	
    72	def test_selection_is_deterministic_and_the_baseline_depends_only_on_its_seed():
    73	    rows = corpus()
    74	    shuffled = list(rows)
    75	    random.Random(9).shuffle(shuffled)
    76	    assert [r["id"] for r in S.greedy(rows, 90.0)["rows"]] == [r["id"] for r in S.greedy(shuffled, 90.0)["rows"]]
    77	    a, b, c = (S.random_matched(x, 90.0, s)["rows"] for x, s in ((rows, 5), (shuffled, 5), (rows, 6)))
    78	    assert [r["id"] for r in a] == [r["id"] for r in b] != [r["id"] for r in c]
    79	
    80	
    81	def test_custom_weights_pull_named_units_first_and_quality_scales_the_gain():
    82	    rows = corpus()
    83	    plain = S.greedy(rows, 30.0, weights="uniform")["rows"]
    84	    pulled = S.greedy(rows, 30.0, weights={"θ": 50.0, "ð": 50.0})["rows"]
    85	    assert sum("θ" in r["ipa"] for r in pulled) > sum("θ" in r["ipa"] for r in plain)
    86	    noisy = [{**r, "quality": 0.01 if "ʃ" in r["ipa"] else 1.0} for r in rows]
    87	    assert sum("ʃ" in r["ipa"] for r in S.greedy(noisy, 30.0)["rows"]) <= sum(
    88	        "ʃ" in r["ipa"] for r in S.greedy(rows, 30.0)["rows"]
    89	    )
    90	
    91	
    92	def test_rows_without_duration_or_labels_are_counted_not_used():
    93	    rows = corpus() + [
    94	        {"id": "x1", "ipa": "", "duration": 3.0, "speaker": "s0"},
    95	        {"id": "x2", "ipa": "pa", "duration": 0, "speaker": "s0"},
    96	    ]
    97	    out = S.greedy(rows, 60.0)
    98	    assert out["removed_before_selection"]["no_duration_or_labels"] == 2 and not {"x1", "x2"} & {
    99	        r["id"] for r in out["rows"]
   100	    }
   101	
   102	
   103	def test_describe_reports_thin_coverage_and_repeats():
   104	    rows = [
   105	        {"id": "a", "ipa": "pa ta", "duration": 2.0, "speaker": "s0"},
   106	        {"id": "b", "ipa": "pa ta", "duration": 2.0, "speaker": "s0"},
   107	        {"id": "c", "ipa": "ʃa", "duration": 2.0, "speaker": "s1"},
   108	    ]
   109	    d = S.describe(rows[:2], rows)
   110	    assert (
   111	        d["phones"]["missing"] == ["ʃ"]
   112	        and d["repeated_texts"] == 1
   113	        and d["speakers"] == 1
   114	        and d["largest_speaker_share"] == 1.0
   115	    )
   116	    assert set(d["phones"]["with_fewer_than_5"]) == {"p", "a", "t"}
   117	
   118	
   119	def test_describe_reports_exposure_not_only_presence():
   120	    """A context seen once is covered but hardly learnable: the description counts contexts by how often they occur
   121	    and the share of the pool's spoken contexts that the subset holds."""
   122	    rows = [{"id": f"a{i}", "ipa": "pa ta", "duration": 2.0, "speaker": "s0"} for i in range(6)]
   123	    rows += [{"id": "b", "ipa": "ʃa ʒa", "duration": 2.0, "speaker": "s1"}]
   124	    d = S.describe(rows, rows)
   125	    cx = d["contexts"]
   126	    assert cx["covered"] == 6 and cx["with_at_least"] == {"2": 3, "3": 3, "5": 3, "10": 0}
   127	    assert cx["share_of_pool_tokens_covered"] == 1.0 and d["phones"]["with_at_least"]["5"] == 3
   128	    part = S.describe(rows[:6], rows)  # without the rare sentence: 3 of 6 context types, most of the tokens
   129	    assert part["contexts"]["covered"] == 3 and part["contexts"]["share_of_pool_tokens_covered"] == round(18 / 21, 4)
   130	
   131	
   132	def skewed(seed=3):
   133	    """A corpus where a few sentence types are very frequent and many are rare: where breadth and depth differ."""
   134	    r = random.Random(seed)
   135	    frequent = ["pa ta ka", "ta ka pa", "ka pa ta"]
   136	    rare = [f"{a}a {b}i {c}u" for a in "ʃʒŋ" for b in "ɲʁχ" for c in "θð"]
   137	    rows = []
   138	    for i in range(600):
   139	        ipa = r.choice(rare) if r.random() < 0.25 else r.choice(frequent)
   140	        rows.append({"id": f"u{i:04d}", "ipa": ipa, "duration": 4.0, "speaker": f"s{r.randrange(12)}"})
   141	    return rows
   142	
   143	
   144	def test_profiles_trade_breadth_for_depth_on_the_same_corpus():
   145	    """One corpus, different subsets: at the same budget the depth profile holds more contexts with at least five
   146	    examples than the breadth profile, which never holds fewer types. Neither is 'better': different objectives."""
   147	    rows = skewed()
   148	    b = S.greedy(rows, 80.0, profile="breadth")["coverage"]["contexts"]
   149	    d = S.greedy(rows, 80.0, profile="depth")["coverage"]["contexts"]
   150	    assert b["covered"] >= d["covered"]  # breadth never holds fewer types
   151	    assert d["with_at_least"]["5"] > b["with_at_least"]["5"]  # depth holds more contexts with enough examples
   152	
   153	
   154	def test_target_utility_stops_paying_after_the_target():
   155	    rows = [{"id": f"a{i:02d}", "ipa": "pa", "duration": 2.0, "speaker": f"s{i}"} for i in range(30)]
   156	    rows += [{"id": f"b{i:02d}", "ipa": "ʃi", "duration": 2.0, "speaker": f"t{i}"} for i in range(30)]
   157	    sel = S.greedy(rows, 40.0, profile={"utility": "target", "target": 5, "context_target": 5, "weights": "uniform"})[
   158	        "rows"
   159	    ]
   160	    kinds = [r["ipa"] for r in sel]
   161	    assert (
   162	        kinds.count("pa") == 10 and kinds.count("ʃi") == 10 and set(kinds[:10]) == {"pa", "ʃi"}
   163	    )  # both to the target first
   164	
   165	
   166	def test_rare_floor_brings_every_phone_to_its_minimum_before_anything_else():
   167	    rows = skewed()
   168	    floor = S.greedy(
   169	        rows,
   170	        400.0,
   171	        profile={"utility": "target", "target": 6, "context_target": 2, "weights": "uniform", "context_weight": 0.2},
   172	    )
   173	    assert floor["coverage"]["phones"]["with_at_least"]["5"] == floor["coverage"]["phones"]["covered"]
   174	    rnd = S.random_matched(rows, 400.0, 1)["coverage"]["phones"]
   175	    assert rnd["with_at_least"]["5"] <= floor["coverage"]["phones"]["with_at_least"]["5"]
   176	
   177	
   178	def test_speaker_bonus_spreads_each_unit_over_speakers():
   179	    rows = [{"id": f"a{i:02d}", "ipa": "ʃa", "duration": 2.0, "speaker": "s0"} for i in range(20)]
   180	    rows += [{"id": f"b{i:02d}", "ipa": "ʃa", "duration": 2.0, "speaker": f"t{i}"} for i in range(4)]
   181	    plain = S.greedy(rows, 10.0, profile={"utility": "target", "target": 5, "weights": "uniform"})["rows"]
   182	    spread = S.greedy(
   183	        rows,
   184	        10.0,
   185	        profile={"utility": "target", "target": 5, "weights": "uniform", "speaker_bonus": 1.0, "speaker_target": 4},
   186	    )["rows"]
   187	    assert len({r["speaker"] for r in plain}) == 1 and len({r["speaker"] for r in spread}) == 5
   188	
   189	
   190	def test_retention_profile_protects_named_units_first():
   191	    rows = skewed()
   192	    protect = ["θ", "ð", "χ"]
   193	    kept = S.greedy(rows, 120.0, profile={**S.PROFILES["retention"], "protect": protect})
   194	    plain = S.greedy(rows, 120.0, profile="depth")
   195	
   196	    def tokens(out):
   197	        return sum(r["ipa"].count(u) for r in out["rows"] for u in protect)
   198	
   199	    assert tokens(kept) > tokens(plain) and kept["settings"]["profile"]["protect"] == sorted(protect)
   200	
   201	
   202	def test_unknown_profile_settings_are_refused_and_no_profile_is_the_first_selector():
   203	    rows = corpus()
   204	    try:
   205	        S.greedy(rows, 60.0, profile={"quality_score": 1})
   206	        raise AssertionError("accepted an unknown setting")
   207	    except ValueError:
   208	        pass
   209	    assert [r["id"] for r in S.greedy(rows, 60.0)["rows"]] == [
   210	        r["id"] for r in S.greedy(rows, 60.0, profile="breadth")["rows"]
   211	    ]
   212	
   213	
   214	def test_curves_compare_profiles_with_the_random_baseline_at_each_budget():
   215	    out = S.curves(skewed(), [120.0, 240.0], profiles=("breadth", "depth"), seeds=(1, 2, 3))
   216	    assert set(out["methods"]) == {"random", "breadth", "depth"} and set(out["methods"]["depth"]) == {"120.0", "240.0"}
   217	    r, b = out["methods"]["random"]["240.0"], out["methods"]["breadth"]["240.0"]
   218	    assert (
   219	        b["contexts"] >= r["contexts_min_max"][1]
   220	        and r["contexts_min_max"][0] <= r["contexts"] <= r["contexts_min_max"][1]
   221	    )
   222	    assert out["methods"]["depth"]["240.0"]["contexts_at_least"]["5"] >= r["contexts_at_least_5_min_max"][0]
