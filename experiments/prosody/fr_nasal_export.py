#!/usr/bin/env python3
"""French nasal-vowel neutral-alignment token exporter for identity_extract.py. CPU (worker, via cpu.sh).

Why this file exists: the posterior calibration route for French nasalization
(reviews/20261216_measurers_panels/REPORT.md section 1.4) needs tokens located
without using the nasal/oral label under test. Timing must come from a recogniser
alignment in which both members of a pair share ONE recogniser token (the
Kabyle pattern, runtime/probe/kab_probe.py NEUTRAL + kab_probe_score.py
--tokens-out). Here the shared token is the oral twin: nasal aligns as oral
(ɑ̃->a, ɔ̃->ɔ, ɛ̃->ɛ, œ̃->œ). The oral twin of ɑ̃ is written "a", not "ɑ", in
this frontend (measured in the panel pool).

Output schema choice (justification): this exporter emits the SAME three-record
JSONL that kab_probe_score.py --tokens-out emits ("rec": "file" / "spans" /
"token", keyed by model/role/filename/file), because
experiments/r9/next/identity_extract.py consumes exactly that schema and
recomputes windows from the exported spans. Emitting identity_extract's OUTPUT
rows directly would duplicate its recogniser pass and its window logic here and
would drift from it; emitting the token-export schema keeps one recogniser pass
for timing (this file) and one for posteriors (identity_extract.py), with the
spans as the only contract between them. Two adaptations are forced by the
consumer and are deliberate:

  * the file record's "phones" is the NEUTRAL phone sequence (nasal vowels
    already replaced by their oral twin). identity_extract.py re-derives ids
    with the Kabyle kab_probe.to_ids(neutral=True), whose NEUTRAL table knows
    only Kabyle pairs; with pre-neutralised phones its ids are exactly this
    file's neutral ids, so its decode reference cannot reintroduce
    label-dependent timing. The true segment is preserved per token in
    "sym"/"seg" (and "kind"/"key"/"pair"), which is what identity_calib.py
    classifies on. Index j is unchanged: neutralisation is 1 phone -> 1 phone.
  * a token is "located" iff the neutral Viterbi path assigns it >=1 frame.
    kab_probe_score also refuses edge centres because it reads a hidden-state
    window of centre +-1 frame; this exporter reads no hidden states and
    identity.window clamps edge windows, so frames-present is the correct
    located criterion here. Unlocated tokens are still emitted with
    status="unlocated" and no span, so identity_extract gives them no
    max_post reading and identity_calib excludes them (feature None) --
    flagged and refused, never scored from the panel's GT alignment.

Token selection: if a panel row carries "tokens" (panel_fr_nasal.jsonl does),
only their (j, seg) pairs are used, after validating seg against the
re-segmented phone at j; mismatches are excluded and counted, never emitted.
kind/key/pair are recomputed from seg. Without panel tokens, eligibility is
recomputed exactly as in the panel builder (count_panels.py fr_tokens):
within-word oral/nasal vowel whose within-word neighbours are not a nasal
consonant (m n ɲ ŋ) and not a nasal vowel (the F8 nasal-adjacency guard).

usage: fr_nasal_export.py PANEL.jsonl TOKENS_OUT [--model-dir SNAPSHOT]
       [--threads 3] [--max-items N] [--summary-out SUMMARY.json]
       [--model-name fr_nasal_panel] [--role reference]
Refuses to overwrite TOKENS_OUT or SUMMARY.
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import sys
import unicodedata
from pathlib import Path

HOME = Path.home()

# Nasal vowels are written base + combining tilde (U+0303) in this frontend and
# in the recogniser vocab (both verified codepoint-for-codepoint); spell them
# as escapes so the constants cannot silently change under normalisation.
NASAL_OF_ORAL = {
    "a": "\u0251\u0303",   # ɑ̃
    "\u0254": "\u0254\u0303",   # ɔ̃
    "\u025b": "\u025b\u0303",   # ɛ̃
    "\u0153": "\u0153\u0303",   # œ̃
}
# (nasal, oral-as-written-in-this-frontend) calibration pairs, in report order.
PAIRS = [(NASAL_OF_ORAL[o], o) for o in ("a", "\u0254", "\u025b", "\u0153")]
NEUTRAL = {nasal: oral for nasal, oral in PAIRS}
ORAL_OF = dict(PAIRS)
PAIR_NAME_OF = {s: f"{n}|{o}" for n, o in PAIRS for s in (n, o)}
ORAL_SEGS = ("a", "\u0251", "\u0254", "\u025b", "\u0153")  # a/ɑ merged (see docstring)
NASAL_CONSONANTS = {"m", "n", "\u0272", "\u014b"}
NASAL_VOWELS = set(NEUTRAL) | {"\u0250\u0303", "a\u0303"}


def norm_seg(seg: str) -> str:
    return unicodedata.normalize("NFC", str(seg))


def strip_length(seg: str) -> str:
    return norm_seg(seg).replace("\u02d0", "").replace("\u02d1", "")


def is_nasal_vowel(seg: str) -> bool:
    return strip_length(seg) in NASAL_VOWELS or "\u0303" in unicodedata.normalize("NFD", seg)


def kind_key_pair(seg: str):
    """(kind, key, pair) for a pair-member segment, else None. key merges the
    oral twin of ɑ̃ (written "a") under "ɑ", as the panel builder does."""
    s = norm_seg(seg)
    b = strip_length(s)
    if b in NEUTRAL:
        return ("nasal", unicodedata.normalize("NFD", b)[0], PAIR_NAME_OF[b])
    if b in ORAL_SEGS:
        is_a_family = b in ("a", "\u0251")
        key = "\u0251" if is_a_family else b
        nasal = NASAL_OF_ORAL["a" if is_a_family else b]
        written = "a" if is_a_family else b
        return ("oral", key, f"{nasal}|{written}")
    return None


def position(j_in_word: int, n_in_word: int) -> str:
    return "initial" if j_in_word == 0 else "final" if j_in_word == n_in_word - 1 else "medial"


# Affricate spellings expand to two recogniser tokens but stay one phone index j
# (same equivalences as kab_probe.ALIGN_EQUIV; timing only, never a class).
ALIGN_EQUIV = {"t\u0361s": ["t", "s"], "t\u0361\u0283": ["t", "\u0283"],
               "d\u0361\u0292": ["d", "\u0292"], "d\u0361z": ["d", "z"]}


def to_ids_neutral(phones, vocab):
    """Phone list -> (ids, owner, rules), mirroring kab_probe.to_ids with the
    French NEUTRAL table. Pair members (nasal vowel and its oral twin) map to
    the SAME id, so alignment position cannot depend on the label. Returns
    (None, None, {"unmapped": seg}) fail-closed on the first unmappable phone."""
    ids, owner, rules = [], [], collections.Counter()
    for j, p in enumerate(phones):
        p = norm_seg(p)
        b = strip_length(p)
        cand, rule = None, None
        if b in NEUTRAL:
            neutral = NEUTRAL[b]
            if neutral not in vocab:
                return None, None, {"unmapped_neutral": p, "neutral": neutral}
            cand, rule = [vocab[neutral]], "neutral_group_token"
        else:
            for q, rname in ((p, "exact"), (b, "unlength")):
                if q in vocab:
                    cand, rule = [vocab[q]], rname
                    break
                e = ALIGN_EQUIV.get(q)
                if e is not None and all(x in vocab for x in e):
                    cand, rule = [vocab[x] for x in e], "equiv_position_only"
                    break
        if cand is None:
            return None, None, {"unmapped": p}
        rules[rule] += 1
        ids += cand
        owner += [j] * len(cand)
    return ids, owner, dict(rules)


def neutral_phones(phones) -> list:
    out = []
    for p in phones:
        b = strip_length(p)
        out.append(NEUTRAL.get(b, norm_seg(p)))
    return out


def flatten_phones(phones_by_word):
    """-> (phones, word_index, position) parallel lists over the utterance."""
    phones, word_index, pos = [], [], []
    for wi, ph in enumerate(phones_by_word):
        for k, p in enumerate(ph):
            phones.append(norm_seg(p))
            word_index.append(wi)
            pos.append(position(k, len(ph)))
    return phones, word_index, pos


def eligible_tokens(phones_by_word):
    """Recompute panel eligibility (no panel tokens available): yields token
    plans for within-word pair vowels not nasal-adjacent within the word."""
    out, j = [], 0
    for wi, ph in enumerate(phones_by_word):
        ph = [norm_seg(p) for p in ph]
        for k, seg in enumerate(ph):
            kk = kind_key_pair(seg)
            if kk is not None:
                def is_nasal_seg(x):
                    return strip_length(x) in NASAL_CONSONANTS or is_nasal_vowel(x)
                nasal_adj = ((k > 0 and is_nasal_seg(ph[k - 1]))
                             or (k + 1 < len(ph) and is_nasal_seg(ph[k + 1])))
                if not nasal_adj:
                    kind, key, pair = kk
                    out.append({"j": j, "sym": seg, "seg": seg, "kind": kind, "key": key,
                                "pair": pair, "word_index": wi, "position": position(k, len(ph))})
            j += 1
    return out


def plan_row(row, phones_by_word):
    """Token plan for one panel row: (selected, problems). `phones_by_word` is
    the re-segmentation (STIT expected_phones per IPA word). Panel (j, seg)
    pairs are used only when present and validated against that segmentation;
    invalid ones become problems and are never selected."""
    phones, word_index, pos = flatten_phones(phones_by_word)
    panel_tokens = row.get("tokens")
    if panel_tokens is None:
        return eligible_tokens(phones_by_word), []
    selected, problems = [], []
    for t in panel_tokens:
        try:
            j, seg = int(t["j"]), norm_seg(t["seg"])
        except (KeyError, TypeError, ValueError):
            problems.append({"token": t, "reason": "bad_j_or_seg"})
            continue
        if not 0 <= j < len(phones):
            problems.append({"j": j, "seg": seg, "reason": "j_out_of_range"})
            continue
        if phones[j] != seg:
            problems.append({"j": j, "seg": seg, "reason": "seg_mismatch", "segmented": phones[j]})
            continue
        kk = kind_key_pair(seg)
        if kk is None:
            problems.append({"j": j, "seg": seg, "reason": "not_a_pair_member"})
            continue
        kind, key, pair = kk
        selected.append({"j": j, "sym": seg, "seg": seg, "kind": kind, "key": key,
                         "pair": pair, "word_index": word_index[j], "position": pos[j]})
    return selected, problems


def frames_from_path(path, owner):
    """Viterbi state path (state index per frame, -1 = blank) -> {phone j: [frames]}."""
    frames = {}
    for t, s in enumerate(path):
        if s is not None and s >= 0:
            frames.setdefault(owner[s], []).append(t)
    return frames


def spans_of(frames):
    return {str(j): [min(f), max(f)] for j, f in sorted(frames.items()) if f}


def file_rec(model, role, filename, file, phones, status, **extra):
    rec = {"rec": "file", "model": model, "role": role, "filename": filename,
           "file": file, "phones": phones, "status": status}
    rec.update(extra)
    return rec


def token_rec(model, role, filename, file_name, plan, status, centre=None):
    rec = {"rec": "token", "model": model, "role": role, "filename": filename,
           "file": file_name, "j": plan["j"], "word_index": plan["word_index"],
           "sym": plan["sym"], "seg": plan["seg"], "kind": plan["kind"],
           "key": plan["key"], "pair": plan["pair"], "position": plan["position"],
           "status": status}
    if centre is not None:
        rec["centre_frame"] = int(centre)
        rec["centre_s"] = round(int(centre) * 0.02, 3)
    return rec


def _import_stit():
    try:
        from stit.ctc_tail import expected_phones, viterbi_states
        import stit
        return expected_phones, viterbi_states, None, str(Path(stit.__file__).resolve())
    except Exception:
        pass
    candidates = [os.environ.get("UPB_STIT_PIN_SRC"),
                  str(HOME / "upb-runtime/stit/8b9631f/src"),
                  str(HOME / "upb-runtime/stit/current/src"),
                  str(HOME / "stit-integration/src")]
    for cand in candidates:
        if cand and Path(cand, "stit", "ctc_tail.py").exists():
            sys.path.insert(0, cand)
            try:
                from stit.ctc_tail import expected_phones, viterbi_states
                import stit
                tail_verify = None
                try:
                    from stit.ctc_tail import verify as tail_verify
                except Exception:
                    tail_verify = None
                return expected_phones, viterbi_states, tail_verify, str(Path(stit.__file__).resolve())
            except Exception:
                continue
    raise SystemExit("stit.ctc_tail not importable: set PYTHONPATH to the STIT pin src "
                     "(e.g. ~/upb-runtime/stit/8b9631f/src); refusing to segment with a fallback")


def _resolve_snapshot(model_dir):
    if model_dir:
        return Path(model_dir)
    pattern = str(HOME / "upb-remote-evacuation-20261129/upb-remote/hf_models/hub/"
                        "models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*")
    for d in sorted(glob.glob(pattern)):
        if (Path(d) / "vocab.json").exists():
            return Path(d)
    raise SystemExit(f"no xlsr-53 snapshot under {pattern}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("panel")
    ap.add_argument("tokens_out", type=Path)
    ap.add_argument("--model-dir", type=Path)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--max-items", type=int)
    ap.add_argument("--summary-out", type=Path)
    ap.add_argument("--model-name", default="fr_nasal_panel")
    ap.add_argument("--role", default="reference")
    a = ap.parse_args(argv)
    if a.tokens_out.exists():
        print(f"{a.tokens_out} exists: refusing to overwrite", file=sys.stderr)
        return 6
    if a.summary_out is not None and a.summary_out.exists():
        print(f"{a.summary_out} exists: refusing to overwrite", file=sys.stderr)
        return 6

    expected_phones, viterbi_states, tail_verify, stit_path = _import_stit()
    if tail_verify is None:
        try:
            from stit.ctc_tail import verify as tail_verify
        except Exception:
            tail_verify = None

    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
    torch.set_grad_enabled(False)
    torch.set_num_threads(a.threads)

    ctc = _resolve_snapshot(a.model_dir)
    vocab_raw = json.loads((ctc / "vocab.json").read_text(encoding="utf-8"))
    voc = {k: int(v) for k, v in vocab_raw.items() if not k.startswith("<") and k != "|"}
    blank = int(vocab_raw.get("<pad>", 0))
    vocab_sha = hashlib.sha256((ctc / "vocab.json").read_bytes()).hexdigest()
    missing_neutral = sorted(set(NEUTRAL.values()) - set(voc))
    if missing_neutral:
        print(f"neutral tokens missing from recogniser vocab: {missing_neutral}", file=sys.stderr)
        return 5
    fx = Wav2Vec2FeatureExtractor.from_pretrained(ctc)
    model = Wav2Vec2ForCTC.from_pretrained(ctc).eval()

    rows = [json.loads(x) for x in open(a.panel, encoding="utf-8") if x.strip()]
    if a.max_items:
        rows = rows[: a.max_items]
    stats = collections.Counter()
    problems_all = []
    by_sym_ok = collections.Counter()
    by_sym_selected = collections.Counter()

    with open(a.tokens_out, "w", encoding="utf-8") as fo:
        def emit(d):
            fo.write(json.dumps(d, ensure_ascii=False) + "\n")
        for n, row in enumerate(rows):
            stats["items"] += 1
            filename = str(row.get("filename", ""))
            audio = Path(str(row.get("audio", "")))
            file_name = audio.name
            words = str(row.get("ipa", "")).split()
            phones_by_word = [expected_phones(w) for w in words]
            phones, _, _ = flatten_phones(phones_by_word)
            neutral = neutral_phones(phones)
            selected, problems = plan_row(row, phones_by_word)
            for p in problems:
                stats[f"seg_problem_{p['reason']}"] += 1
                if len(problems_all) < 50:
                    problems_all.append({"filename": filename, **p})
            stats["tokens_selected"] += len(selected)
            by_sym_selected.update(t["sym"] for t in selected)
            base = dict(model=a.model_name, role=a.role, filename=filename, file=file_name, phones=neutral)
            if not selected:
                emit(file_rec(**base, status="no_probed_phone"))
                stats["files_no_probed_phone"] += 1
                continue
            ids, owner, rules = to_ids_neutral(phones, voc)
            if ids is None:
                emit(file_rec(**base, status="abstained_unmapped", unmapped=rules))
                for t in selected:
                    emit(token_rec(a.model_name, a.role, filename, file_name, t, "abstained_unmapped"))
                stats["files_abstained_unmapped"] += 1
                stats["tokens_flagged_abstained_unmapped"] += len(selected)
                continue
            if not audio.exists():
                emit(file_rec(**base, status="audio_missing"))
                for t in selected:
                    emit(token_rec(a.model_name, a.role, filename, file_name, t, "audio_missing"))
                stats["files_audio_missing"] += 1
                stats["tokens_flagged_audio_missing"] += len(selected)
                continue
            try:
                x, sr = sf.read(str(audio), dtype="float32", always_2d=True)
            except Exception as e:
                emit(file_rec(**base, status="audio_error", error=f"{type(e).__name__}: {e}"))
                for t in selected:
                    emit(token_rec(a.model_name, a.role, filename, file_name, t, "audio_error"))
                stats["files_audio_error"] += 1
                stats["tokens_flagged_audio_error"] += len(selected)
                continue
            x = x.mean(1)
            duration_s = round(len(x) / sr, 4) if sr else 0.0
            if len(x) < 0.2 * sr:
                emit(file_rec(**base, status="too_short", duration_s=duration_s))
                for t in selected:
                    emit(token_rec(a.model_name, a.role, filename, file_name, t, "too_short"))
                stats["files_too_short"] += 1
                stats["tokens_flagged_too_short"] += len(selected)
                continue
            if sr != 16000:
                x = resample_poly(x, 16000, sr).astype("float32")
            logits = model(fx(x, sampling_rate=16000, return_tensors="pt").input_values).logits[0].float()
            lp = torch.log_softmax(logits, -1).numpy()
            path = viterbi_states(lp, ids, blank)
            frec_extra = {"duration_s": duration_s, "map_rules": rules}
            if tail_verify is not None:
                try:
                    tv = tail_verify(lp, ids, blank, n_phones=len(phones))
                    frec_extra["tail"] = {k: (round(v, 4) if isinstance(v, float) else v)
                                          for k, v in tv.items()
                                          if k in ("status", "reason", "verdict", "p_complete",
                                                   "expected_missing", "k_hat", "L", "T", "fit")}
                except Exception:
                    pass
            if path is None:
                emit(file_rec(**base, status="abstained_alignment", **frec_extra))
                for t in selected:
                    emit(token_rec(a.model_name, a.role, filename, file_name, t, "abstained_alignment"))
                stats["files_abstained_alignment"] += 1
                stats["tokens_flagged_abstained_alignment"] += len(selected)
                continue
            emit(file_rec(**base, status="ok", **frec_extra))
            stats["files_ok"] += 1
            frames = frames_from_path([int(s) for s in path], owner)
            emit({"rec": "spans", "model": a.model_name, "role": a.role, "filename": filename,
                  "file": file_name, "frame_s": 0.02, "spans": spans_of(frames)})
            for t in selected:
                fr = frames.get(t["j"])
                if not fr:
                    emit(token_rec(a.model_name, a.role, filename, file_name, t, "unlocated"))
                    stats["tokens_unlocated"] += 1
                    continue
                centre = fr[len(fr) // 2]
                emit(token_rec(a.model_name, a.role, filename, file_name, t, "ok", centre=centre))
                stats["tokens_ok"] += 1
                by_sym_ok[t["sym"]] += 1
            if n % 50 == 0:
                print(n, len(rows), dict(stats), flush=True)

    summary = {
        "schema": "upb-fr-nasal-export/1",
        "panel": str(a.panel),
        "tokens_out": str(a.tokens_out),
        "recogniser_snapshot": str(ctc),
        "vocab_sha256": vocab_sha,
        "stit_module": stit_path,
        "neutral": NEUTRAL,
        "pairs": [f"{n}|{o}" for n, o in PAIRS],
        "alignment": "neutral (pair members share the oral-twin recogniser token for timing "
                     "only; true segment kept in token sym/seg)",
        "stats": dict(stats),
        "tokens_selected_by_sym": dict(sorted(by_sym_selected.items())),
        "tokens_ok_by_sym": dict(sorted(by_sym_ok.items())),
        "seg_problem_examples": problems_all,
    }
    if a.summary_out is not None:
        a.summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0 if stats.get("tokens_ok") else 4


if __name__ == "__main__":
    raise SystemExit(main())
