#!/usr/bin/env python3
"""LOCO residual audit of modifier-delta transfer on PXZS probe caches.

numpy only.  Mac-prepared, worker-executed (CPU).  See
COMPOSER_LOCO_AUDIT_PLAN.md in this directory for the binding scope.

What this audits
----------------
PXZS caches hold per-token probe features (``h16``, 16-D) extracted from
GENERATED audio (PLAN.md section 13.6/13.7 context), for one modifier:
pharyngealisation (U+02E4, ``ˤ``).  For each host segment ``h`` that occurs
both plain and modified, this script reconstructs

    host proxy   p_h    = mean h16 over plain (unmodified) host tokens
    host delta   D_h    = mean h16 over modified host tokens - p_h

and then runs leave-one-combination-out (LOCO) evaluation: hold out all
modified tokens of one host, fit each candidate transfer form on the
remaining hosts, predict the held-out host's modified tokens as
``p_h + predicted delta``.  Forms:

    (a) additive    delta = mean delta of training hosts (host-independent)
    (b) gated       delta = 2 * Dbar * sigmoid(alpha * z_h + beta), per dim,
                    z_h = standardised host proxy; alpha/beta fit by
                    deterministic full-batch gradient descent.
                    (numpy miniature of the encoder's mod_gate shape:
                    a per-dim sigmoid gate on the host/core vector.)
    (c) inter-MLP   ridge on [z_h, Dbar] features predicting the residual
                    delta - Dbar, closed form.  DOCUMENTED APPROXIMATION:
                    the real ``inter`` residual is a GELU MLP
                    (129 -> 32 -> 256, encoder.py:194-196) with per-segment
                    dropout p=0.3 in training (encoder.py:449-451).  This
                    surrogate has neither the nonlinearity nor the dropout;
                    it is the linear-in-features member of the inter family,
                    i.e. a lower bound on what inter could express, fitted
                    without dropout shrinkage.  Read (c) accordingly.
    (d) bilinear    ridge on outer-product features outer(z_h, Dbar)
                    predicting delta - Dbar, lambda tuned by inner LOCO
                    over training hosts only.  DOCUMENTED APPROXIMATION:
                    a ridge-regularised full bilinear form, not a fitted
                    low-rank factorisation U((V core) . E[m]); shrinkage
                    plays the rank-limiting role.  lambda -> inf recovers
                    form (a) exactly, by construction (residual target).

Estimand limit (binding reading)
--------------------------------
h16 vectors are PROBE features of generated audio, downstream of the whole
chain: encoder front() -> context blocks -> fixed-norm renormalisation ->
backbone -> codec -> probe.  Decomposition of h16 deltas across hosts
measures end-to-end transfer geometry in probe-feature space.  It does NOT
measure encoder composition: the live encoder front is already measured
near-additive (PLAN 13.6: leave-one-phone-out cosine 0.992 at the front;
PLAN 13.7: gate 0.89 on every host, modifier direction cosine 0.97-1.00
across hosts), and PLAN 13.7 attributes the zˤ failure to a backbone-side
identifiability confound (identical encoder inputs, 2-4x acoustic spread
across seeds).  Host-dependence found here therefore cannot, by itself,
reopen the bilinear ENCODER proposal dropped by Neon High
(COMPOSER_AUDIT.md amendment, 2026-12-26): that reopening condition
requires >=3 modifiers on real phonetics_v2 vectors at the encoder front,
which PXZS caches (single modifier ˤ, h16 probe features) cannot supply.
What this audit CAN answer, honestly scoped: in h16 space, does the ˤ
delta transfer additively across hosts, or is it host-dependent in a
gate-shaped / bilinear-shaped way, per seed?

Fail-closed contract
--------------------
Missing/ambiguous h16 or segment fields, inconsistent h16 dimension,
no modified tokens at strength 1, or fewer than --min-hosts usable hosts
(hosts with both plain and modified tokens) raise AuditError; nothing is
silently dropped except (counted and reported) hosts lacking one side and
modified tokens at strengths other than 1.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MODIFIER_SUFFIX = "ˤ"  # U+02E4; the single PXZS modifier in scope
SEGMENT_KEYS = ("segment", "seg", "token", "tok", "phone", "label", "ipa", "text")
H_KEYS = ("h16", "features", "feat", "embedding", "emb", "vec", "x", "h")
STRENGTH_KEYS = ("strength", "scale", "dose", "mod_strength")
SENT_KEYS = ("sent_id", "sentence_id", "item_id", "utt", "utt_id", "idx", "id")
ROW_CONTAINER_KEYS = ("tokens", "rows", "items", "per_token", "records", "data")

# Fixed hyper-parameters (deterministic; documented in the plan doc).
GATED_LR = 0.5
GATED_ITERS = 400
RIDGE_INTER_LAMBDA = 1.0  # form (c); deliberately untuned, see docstring
BILINEAR_LAMBDA_GRID = tuple(float(v) for v in np.logspace(-3, 4, 15))
RIDGE_JITTER = 1e-9


class AuditError(ValueError):
    """Fail-closed audit refusal (missing fields / insufficient hosts)."""


@dataclass
class TokenRow:
    segment: str
    h: np.ndarray
    strength: float | None = None
    sent_id: str | None = None
    source: str = ""


@dataclass
class HostData:
    name: str
    plain: np.ndarray  # (n_plain, d) h16 of unmodified host tokens
    mod: np.ndarray  # (n_mod, d) h16 of modified (strength-1) host tokens

    @property
    def proxy(self) -> np.ndarray:
        """Host embedding proxy: mean h16 of unmodified host tokens."""
        return self.plain.mean(axis=0)

    @property
    def delta_mean(self) -> np.ndarray:
        """Per-host modifier delta: mean modified h16 - host proxy."""
        return self.mod.mean(axis=0) - self.proxy

    @property
    def deltas(self) -> np.ndarray:
        """Per-token deltas of modified tokens against the host proxy."""
        return self.mod - self.proxy


def _is_number_vector(v) -> bool:
    return (
        isinstance(v, (list, tuple))
        and len(v) >= 2
        and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)
    )


def _extract_rows(payload, source: str) -> list[dict]:
    """Normalise a loaded JSON payload to a list of row dicts, fail-closed."""
    if isinstance(payload, list):
        rows = payload
    elif isinstance(payload, dict):
        rows = None
        for key in ROW_CONTAINER_KEYS:
            if isinstance(payload.get(key), list):
                rows = payload[key]
                break
        if rows is None:
            list_values = [v for v in payload.values() if isinstance(v, list)]
            if len(list_values) == 1:
                rows = list_values[0]
            else:
                raise AuditError(
                    f"{source}: top-level object has no recognisable row list "
                    f"(keys={sorted(payload)}); refusing to guess"
                )
    else:
        raise AuditError(f"{source}: unsupported top-level JSON type {type(payload).__name__}")
    if not rows or not all(isinstance(r, dict) for r in rows):
        raise AuditError(f"{source}: row list is empty or contains non-object rows")
    return rows


def _detect_fields(rows: list[dict], source: str) -> tuple[str, str, str | None, str | None]:
    """Detect segment / h-vector / strength / sentence-id keys.

    The h-vector key must be unambiguous: exactly one candidate key may hold
    a consistent-length numeric vector across all sampled rows.  Anything
    else fails closed with the observed keys listed.
    """
    sample = rows[:200]
    all_keys = sorted({k for r in sample for k in r})

    seg_key = next(
        (k for k in SEGMENT_KEYS if all(k in r for r in sample)), None
    )
    if seg_key is None:
        raise AuditError(
            f"{source}: no segment-label field present in every row "
            f"(candidates={SEGMENT_KEYS}); observed keys={all_keys}"
        )

    h_candidates: list[tuple[str, int]] = []
    for key in H_KEYS:
        if not all(key in r for r in sample):
            continue
        dims = {len(r[key]) for r in sample if _is_number_vector(r[key])}
        n_vec = sum(1 for r in sample if _is_number_vector(r[key]))
        if n_vec == len(sample) and len(dims) == 1:
            h_candidates.append((key, dims.pop()))
    if not h_candidates:
        raise AuditError(
            f"{source}: no consistent numeric-vector field found "
            f"(candidates={H_KEYS}); observed keys={all_keys}"
        )
    h_dims = {d for _, d in h_candidates}
    if len(h_candidates) > 1 and len(h_dims) > 1:
        raise AuditError(
            f"{source}: ambiguous vector fields {h_candidates}; refusing to guess"
        )
    h_key, h_dim = h_candidates[0]

    # Strength may be recorded only on modified rows (plain rows omit it):
    # take the candidate with the widest coverage; rows lacking the key get
    # strength=None and are treated by segment label alone.
    strength_key = None
    best_cov = 0
    for k in STRENGTH_KEYS:
        cov = sum(1 for r in sample if k in r)
        if cov > best_cov:
            best_cov, strength_key = cov, k
    sent_key = next((k for k in SENT_KEYS if all(k in r for r in sample)), None)
    return seg_key, h_key, strength_key, sent_key


def load_probe_file(path: str | Path) -> tuple[list[TokenRow], dict]:
    """Load one PXZS probe/token JSON file into TokenRows (fail-closed)."""
    source = str(path)
    try:
        text = Path(path).read_text()
    except OSError as exc:
        raise AuditError(f"{source}: cannot read file ({exc})") from exc
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        # PXZS token exports are often JSONL (one object per line).
        try:
            payload = [json.loads(line) for line in text.splitlines() if line.strip()]
        except json.JSONDecodeError as exc:
            raise AuditError(f"{source}: cannot parse JSON or JSONL ({exc})") from exc
    rows = _extract_rows(payload, source)
    seg_key, h_key, strength_key, sent_key = _detect_fields(rows, source)

    tokens: list[TokenRow] = []
    dim: int | None = None
    for i, r in enumerate(rows):
        vec = r[h_key]
        if not _is_number_vector(vec):
            raise AuditError(f"{source}: row {i} field {h_key!r} is not a numeric vector")
        if dim is None:
            dim = len(vec)
        elif len(vec) != dim:
            raise AuditError(
                f"{source}: row {i} field {h_key!r} has dim {len(vec)}, expected {dim}"
            )
        strength = None
        if strength_key is not None and strength_key in r:
            try:
                strength = float(r[strength_key])
            except (TypeError, ValueError) as exc:
                raise AuditError(
                    f"{source}: row {i} strength field {strength_key!r} not numeric"
                ) from exc
        tokens.append(
            TokenRow(
                segment=str(r[seg_key]),
                h=np.asarray(vec, dtype=float),
                strength=strength,
                sent_id=str(r[sent_key]) if sent_key else None,
                source=source,
            )
        )
    report = {
        "source": source,
        "n_rows": len(rows),
        "segment_key": seg_key,
        "h_key": h_key,
        "h_dim": dim,
        "strength_key": strength_key,
        "sent_key": sent_key,
    }
    return tokens, report


def build_host_table(
    tokens: list[TokenRow], min_hosts: int = 3
) -> tuple[list[HostData], dict]:
    """Group tokens into per-host plain/modified tables.

    Modified = segment ends with U+02E4 and (strength absent or == 1).
    Plain = segment without the suffix (host label is the segment itself).
    Hosts lacking either side are excluded, counted, and reported; fewer
    than ``min_hosts`` usable hosts fails closed.
    """
    plain: dict[str, list[np.ndarray]] = {}
    mod: dict[str, list[np.ndarray]] = {}
    n_mod_other_strength = 0
    n_unrecognised_segment = 0
    for t in tokens:
        if t.segment.endswith(MODIFIER_SUFFIX):
            if t.strength is not None and abs(t.strength - 1.0) > 1e-6:
                n_mod_other_strength += 1
                continue
            host = t.segment[: -len(MODIFIER_SUFFIX)]
            if not host:
                n_unrecognised_segment += 1
                continue
            mod.setdefault(host, []).append(t.h)
        else:
            plain.setdefault(t.segment, []).append(t.h)

    if not mod:
        raise AuditError(
            "no modified tokens found (segment ending in U+02E4 "
            f"{MODIFIER_SUFFIX!r} at strength 1); refusing to audit an empty contrast"
        )
    excluded = {
        h: ("no plain tokens" if h not in plain else "no modified tokens")
        for h in sorted(set(plain) | set(mod))
        if h not in plain or h not in mod
    }
    hosts = [
        HostData(
            name=h,
            plain=np.asarray(plain[h], dtype=float),
            mod=np.asarray(mod[h], dtype=float),
        )
        for h in sorted(set(plain) & set(mod))
    ]
    if len(hosts) < min_hosts:
        raise AuditError(
            f"LOCO needs >= {min_hosts} usable hosts (plain + modified tokens); "
            f"found {len(hosts)} usable {sorted(h.name for h in hosts)}, "
            f"excluded={excluded}"
        )
    dims = {h.plain.shape[1] for h in hosts} | {h.mod.shape[1] for h in hosts}
    if len(dims) != 1:
        raise AuditError(f"inconsistent h-vector dims across hosts: {sorted(dims)}")
    census = {
        h.name: {"n_plain": int(len(h.plain)), "n_mod": int(len(h.mod))}
        for h in hosts
    }
    info = {
        "census": census,
        "excluded_hosts": excluded,
        "n_mod_strength_other_excluded": n_mod_other_strength,
        "n_unrecognised_segment_excluded": n_unrecognised_segment,
        "segments_seen": sorted({t.segment for t in tokens}),
    }
    return hosts, info


# --------------------------------------------------------------------------
# Transfer forms.  Each fit(hosts) returns predict(proxy) -> delta vector.
# --------------------------------------------------------------------------


def _standardiser(hosts: list[HostData]) -> tuple[np.ndarray, np.ndarray]:
    """Per-dim mean/std over host proxies (hosts weighted equally)."""
    proxies = np.asarray([h.proxy for h in hosts])
    mu = proxies.mean(axis=0)
    sd = proxies.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return mu, sd


def _train_deltas(hosts: list[HostData]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Token-weighted mean delta, per-token standardised host, per-token delta."""
    all_deltas = np.concatenate([h.deltas for h in hosts], axis=0)
    delta_bar = all_deltas.mean(axis=0)
    mu, sd = _standardiser(hosts)
    z_tokens = np.concatenate(
        [np.tile((h.proxy - mu) / sd, (len(h.mod), 1)) for h in hosts], axis=0
    )
    return delta_bar, z_tokens, all_deltas


def fit_additive(hosts: list[HostData]):
    delta_bar, _, _ = _train_deltas(hosts)

    def predict(proxy: np.ndarray) -> np.ndarray:
        return delta_bar.copy()

    return predict, {"delta_bar_norm": float(np.linalg.norm(delta_bar))}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def fit_gated(hosts: list[HostData], iters: int = GATED_ITERS, lr: float = GATED_LR):
    """Per-dim sigmoid gate: delta_k = 2 * Dbar_k * sigmoid(alpha_k z_k + beta_k).

    Initialised at alpha=0, beta=0 so the initial prediction is exactly the
    additive delta_bar; deterministic full-batch gradient descent.
    """
    delta_bar, z_tokens, y = _train_deltas(hosts)
    z_tokens = np.clip(z_tokens, -6.0, 6.0)
    mu, sd = _standardiser(hosts)
    d = delta_bar.shape[0]
    alpha = np.zeros(d)
    beta = np.zeros(d)
    n = y.shape[0]
    for _ in range(iters):
        s = _sigmoid(alpha * z_tokens + beta)  # (n, d)
        pred = 2.0 * delta_bar * s
        resid = pred - y
        # d loss/d pred = 2*resid/n ; pred depends on (alpha,beta) via 2*Dbar*s*(1-s)
        common = (2.0 / n) * resid * (2.0 * delta_bar) * s * (1.0 - s)
        alpha -= lr * (common * z_tokens).sum(axis=0)
        beta -= lr * common.sum(axis=0)

    def predict(proxy: np.ndarray) -> np.ndarray:
        z = np.clip((proxy - mu) / sd, -6.0, 6.0)
        return 2.0 * delta_bar * _sigmoid(alpha * z + beta)

    info = {
        "delta_bar_norm": float(np.linalg.norm(delta_bar)),
        "alpha": [float(v) for v in alpha],
        "beta": [float(v) for v in beta],
        "iters": int(iters),
        "lr": float(lr),
    }
    return predict, info


def _ridge_fit(X: np.ndarray, Y: np.ndarray, lam: float) -> np.ndarray:
    """Closed-form ridge with unpenalised intercept; X already has no const col."""
    Xa = np.hstack([X, np.ones((X.shape[0], 1))])
    p = Xa.shape[1]
    penalty = lam * np.eye(p)
    penalty[-1, -1] = 0.0
    A = Xa.T @ Xa + penalty + RIDGE_JITTER * np.eye(p)
    return np.linalg.solve(A, Xa.T @ Y)


def _ridge_predict(coef: np.ndarray, X: np.ndarray) -> np.ndarray:
    Xa = np.hstack([X, np.ones((X.shape[0], 1))])
    return Xa @ coef


def fit_inter_ridge(hosts: list[HostData], lam: float = RIDGE_INTER_LAMBDA):
    """Form (c): ridge on [z_h, Dbar] -> residual delta - Dbar (closed form)."""
    delta_bar, z_tokens, y = _train_deltas(hosts)
    feats = np.hstack([z_tokens, np.tile(delta_bar, (z_tokens.shape[0], 1))])
    coef = _ridge_fit(feats, y - delta_bar, lam)
    mu, sd = _standardiser(hosts)

    def predict(proxy: np.ndarray) -> np.ndarray:
        z = (proxy - mu) / sd
        f = np.concatenate([z, delta_bar])[None, :]
        return delta_bar + _ridge_predict(coef, f)[0]

    return predict, {"lambda": float(lam), "delta_bar_norm": float(np.linalg.norm(delta_bar))}


def _bilinear_features(z: np.ndarray, delta_bar: np.ndarray) -> np.ndarray:
    return np.outer(z, delta_bar).ravel()


def _fit_bilinear_lambda(hosts: list[HostData], lam: float):
    delta_bar, z_tokens, y = _train_deltas(hosts)
    feats = np.asarray([_bilinear_features(z, delta_bar) for z in z_tokens])
    coef = _ridge_fit(feats, y - delta_bar, lam)
    mu, sd = _standardiser(hosts)

    def predict(proxy: np.ndarray) -> np.ndarray:
        z = (proxy - mu) / sd
        f = _bilinear_features(z, delta_bar)[None, :]
        return delta_bar + _ridge_predict(coef, f)[0]

    return predict


def fit_bilinear(hosts: list[HostData]):
    """Form (d): outer-product ridge; lambda by inner LOCO on training hosts."""
    if len(hosts) < 2:
        raise AuditError("bilinear inner LOCO needs >= 2 training hosts")
    best_lam, best_mse = None, np.inf
    for lam in BILINEAR_LAMBDA_GRID:
        sse, n_tok = 0.0, 0
        for i, held in enumerate(hosts):
            inner_train = [h for j, h in enumerate(hosts) if j != i]
            pred_fn = _fit_bilinear_lambda(inner_train, lam)
            resid = held.deltas - pred_fn(held.proxy)
            sse += float((resid**2).sum())
            n_tok += len(held.mod)
        mse = sse / max(n_tok, 1)
        if mse < best_mse:
            best_mse, best_lam = mse, lam
    predict = _fit_bilinear_lambda(hosts, float(best_lam))
    delta_bar, _, _ = _train_deltas(hosts)
    info = {
        "lambda": float(best_lam),
        "inner_loco_mse": float(best_mse),
        "delta_bar_norm": float(np.linalg.norm(delta_bar)),
    }
    return predict, info


FORMS = {
    "a_additive": fit_additive,
    "b_gated": fit_gated,
    "c_inter_ridge": fit_inter_ridge,
    "d_bilinear": fit_bilinear,
}


# --------------------------------------------------------------------------
# LOCO evaluation and metrics
# --------------------------------------------------------------------------


def _cosine_rows(A: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(A, axis=1) * np.linalg.norm(b)
    mask = denom > 1e-12
    if not mask.any():
        return float("nan")
    return float(np.mean((A[mask] @ b) / denom[mask]))


def loco_audit(hosts: list[HostData]) -> dict:
    """Leave-one-combination-out evaluation over hosts.

    relMSE per form/host = SSE(pred vs true modified tokens) /
    SSE(host-proxy-only prediction vs true modified tokens), i.e. 1.0 is
    "predicts no modifier effect", 0 is perfect.  Aggregates are
    token-weighted (total SSE / total denominator), never host-averaged
    ratios alone.  cosine = mean per-token cosine between predicted and
    true delta vectors.
    """
    if len(hosts) < 3:
        raise AuditError(f"LOCO needs >= 3 hosts; got {len(hosts)}")
    form_names = list(FORMS)
    per_host: dict[str, dict] = {}
    agg_sse = {f: 0.0 for f in form_names}
    agg_den = 0.0
    agg_cos_num = {f: 0.0 for f in form_names}
    agg_cos_den = {f: 0 for f in form_names}
    fit_info: dict[str, dict] = {}

    for held in hosts:
        train = [h for h in hosts if h is not held]
        denom = float(((held.mod - held.proxy) ** 2).sum())
        if denom <= 1e-18:
            raise AuditError(
                f"host {held.name!r}: modified tokens identical to plain proxy; "
                "delta energy is zero, relMSE undefined"
            )
        true_deltas = held.deltas
        entry: dict = {"n_mod": int(len(held.mod)), "denominator_sse": denom}
        for form in form_names:
            predict, info = FORMS[form](train)
            fit_info.setdefault(form, {})[held.name] = info
            pred_delta = predict(held.proxy)
            resid = true_deltas - pred_delta
            sse = float((resid**2).sum())
            entry[form] = {
                "relMSE": sse / denom,
                "sse": sse,
                "mse": sse / (len(held.mod) * held.mod.shape[1]),
                "cosine_delta": _cosine_rows(true_deltas, pred_delta),
            }
            agg_sse[form] += sse
            c = _cosine_rows(true_deltas, pred_delta)
            if c == c:  # not NaN
                agg_cos_num[form] += c * len(held.mod)
                agg_cos_den[form] += len(held.mod)
        agg_den += denom
        per_host[held.name] = entry

    aggregate = {}
    for form in form_names:
        aggregate[form] = {
            "relMSE": agg_sse[form] / agg_den,
            "sse": agg_sse[form],
            "cosine_delta_token_weighted": (
                agg_cos_num[form] / agg_cos_den[form] if agg_cos_den[form] else None
            ),
        }
    rel = {f: aggregate[f]["relMSE"] for f in form_names}
    best_form = min(form_names, key=lambda f: rel[f])
    inter_rel = rel["c_inter_ridge"]
    bilinear_improvement_pct = (
        100.0 * (inter_rel - rel["d_bilinear"]) / inter_rel if inter_rel > 0 else None
    )
    additive_regressions = [
        h
        for h, e in per_host.items()
        if e["d_bilinear"]["relMSE"] > e["a_additive"]["relMSE"]
    ]
    return {
        "hosts": [h.name for h in hosts],
        "n_hosts": len(hosts),
        "n_mod_tokens_total": int(sum(len(h.mod) for h in hosts)),
        "per_host": per_host,
        "aggregate": aggregate,
        "best_form_by_relMSE": best_form,
        "bilinear_vs_inter_improvement_pct": bilinear_improvement_pct,
        "bilinear_additive_regression_hosts": additive_regressions,
        "fit_info": fit_info,
    }


def audit_one_file(path: str | Path, min_hosts: int = 3) -> dict:
    tokens, load_report = load_probe_file(path)
    hosts, census_info = build_host_table(tokens, min_hosts=min_hosts)
    result = loco_audit(hosts)
    result = {"load_report": load_report, "census": census_info, **result}
    return result


def summarise(results_by_source: dict[str, dict]) -> dict:
    """Cross-file (per-seed) summary; tokens are NEVER pooled across files."""
    summary: dict = {"n_files": len(results_by_source), "seeds": {}}
    for source, res in results_by_source.items():
        summary["seeds"][source] = {
            "n_hosts": res["n_hosts"],
            "hosts": res["hosts"],
            "aggregate_relMSE": {
                f: v["relMSE"] for f, v in res["aggregate"].items()
            },
            "bilinear_vs_inter_improvement_pct": res[
                "bilinear_vs_inter_improvement_pct"
            ],
            "bilinear_additive_regression_hosts": res[
                "bilinear_additive_regression_hosts"
            ],
            "best_form_by_relMSE": res["best_form_by_relMSE"],
        }
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="LOCO residual audit on PXZS probe caches (numpy only). "
        "One file per seed; audit is per-file, never pooled across seeds."
    )
    ap.add_argument("probe_files", nargs="+", help="gen_*_probe.json / token jsonl paths")
    ap.add_argument("--min-hosts", type=int, default=3)
    ap.add_argument("--json-out", default=None, help="write full results JSON here")
    args = ap.parse_args(argv)

    results: dict[str, dict] = {}
    for path in args.probe_files:
        try:
            results[path] = audit_one_file(path, min_hosts=args.min_hosts)
        except AuditError as exc:
            print(f"AUDIT REFUSED for {path}: {exc}", file=sys.stderr)
            return 2

    for source, res in results.items():
        print(f"== {source} ==")
        print(f"   fields: {res['load_report']}")
        print(f"   hosts ({res['n_hosts']}): {res['hosts']}  census={res['census']['census']}")
        if res["census"]["excluded_hosts"]:
            print(f"   excluded hosts: {res['census']['excluded_hosts']}")
        for form, agg in res["aggregate"].items():
            cos = agg["cosine_delta_token_weighted"]
            print(
                f"   {form:<15} relMSE={agg['relMSE']:.4f} "
                f"cos_delta={cos if cos is None else round(cos, 4)}"
            )
        imp = res["bilinear_vs_inter_improvement_pct"]
        print(
            f"   bilinear vs inter improvement: "
            f"{None if imp is None else round(imp, 2)}%  "
            f"additive-regression hosts: {res['bilinear_additive_regression_hosts']}"
        )

    if args.json_out:
        payload = {
            "estimand_limit": (
                "h16 probe features of generated audio (downstream of encoder + "
                "backbone + codec + probe), single modifier U+02E4. Does NOT "
                "measure encoder front() composition; see module docstring."
            ),
            "summary": summarise(results),
            "per_file": results,
        }
        Path(args.json_out).write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        print(f"wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
