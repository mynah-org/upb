#!/usr/bin/env python3
"""Synthetic tests for ka_readout2.py per-token dump retrofit (Mac-only).

A full original-vs-retrofit run needs kab_probe (~/fable-upb-staging),
stit.ctc_tail (~/stit-integration) and the wav2vec2 CTC snapshot
(~/upb-remote-evacuation-20261129) -- all absent on this Mac (checked
2026-12-26), so per the retrofit brief the dump-writing helpers are
unit-tested directly with handcrafted scored-token records, and the
aggregate-equality claim is checked structurally (aggregate block
verbatim in both files + original untouched per git) rather than by
running either main().

Cases:
  T1 pertoken_path convention.
  T2 scored_row happy path (exact bootstrap-loader schema).
  T3 scored_row / unaligned_row fail closed on missing/bad fields.
  T4 ids_failure_reason mirrors the original ids gate, with reasons.
  T5 paired synthetic dumps built ONLY via ka_readout2 helpers feed
     ka_paired_bootstrap.normalize_dump/validate_pair; sentence
     universe, unaligned set, per-(place,cls) counts and hit rates
     recomputed from dump rows match the handcrafted scored records.
  T6 bootstrap CLI smoke on the synthetic pair (exit 0, verdict JSON).
  T7 original ka_readout.py untouched (git diff empty) and its
     aggregate block appears verbatim in ka_readout2.py.
  T8 write_pertoken_dump round-trip.

Run: python3 reviews/20261226_night/test_ka_readout2.py
"""
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

# ka_readout2 unpacks sys.argv[1:6] at import (inherited from ka_readout.py).
sys.argv = ["ka_readout2.py", "RT", "REAL", "TTS", "EV", "OUT.json"]
spec = importlib.util.spec_from_file_location("ka_readout2", HERE / "ka_readout2.py")
kr2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kr2)

import ka_paired_bootstrap as kb  # noqa: E402

THR = {"lab": 0.5, "vel": 0.3, "cor": 0.7}
# (filename, place, cls, segment, ctx, following_vowel, frames)
SCORED = [
    ("a.wav", "lab", "EJ", "pʼ", "intervocalic", "ɑ", [3, 4]),
    ("a.wav", "lab", "ASP", "pʰ", "intervocalic", "ɑ", [5]),
    ("a.wav", "vel", "EJ", "kʼ", "initial", "i", [0, 1]),
    ("a.wav", "vel", "VOI", "ɡ", "intervocalic", "u", [7, 8, 9]),
    ("b.wav", "cor", "EJ", "tʼ", "initial", "ɛ", [2]),
    ("b.wav", "lab", "VOI", "b", "initial", "ɑ", [4, 5]),
]
CTRL_SCORES = [0.1, 0.9, 0.1, 0.1, 0.9, 0.1]   # lab/vel EJ miss, cor EJ hit
DOSE_SCORES = [0.9, 0.1, 0.8, 0.2, 0.9, 0.6]   # lab/vel EJ hit
UNALIGNED = [("c.wav", "no_manifest_row"), ("d.wav", "viterbi_failed")]


def build_dump(scores):
    rows = []
    for (fn, place, cls, seg, ctx, vowel, frames), s in zip(SCORED, scores):
        rows.append(kr2.scored_row(fn, place, cls, seg, ctx, vowel, s,
                                   THR[place], frames))
    for fn, reason in UNALIGNED:
        rows.append(kr2.unaligned_row(fn, reason))
    return rows


def expect_raise(fn, label):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f"{label}: expected ValueError (fail closed)")


def main():
    # T1: dump path convention (<OUT minus .json>_pertoken.jsonl)
    assert kr2.pertoken_path("readout.json") == "readout_pertoken.jsonl"
    assert kr2.pertoken_path("/x/y/out.json") == "/x/y/out_pertoken.jsonl"
    assert kr2.pertoken_path("out") == "out_pertoken.jsonl"
    print("T1 pertoken_path: OK")

    # T2: scored_row happy path -- exact loader schema
    r = kr2.scored_row("a.wav", "lab", "EJ", "pʼ", "intervocalic", "ɑ",
                       0.9, 0.5, [3, 4])
    assert r == {"item_id": "a.wav", "sentence_id": "a.wav", "place": "lab",
                 "cls": "EJ", "segment": "pʼ", "ctx": "intervocalic",
                 "following_vowel": "ɑ", "score": 0.9, "thr": 0.5,
                 "aligned": True, "frames": [3, 4]}, r
    print("T2 scored_row schema: OK")

    # T3: fail closed on every unmappable field
    good = dict(item_id="a.wav", place="lab", cls="EJ", segment="pʼ",
                ctx="intervocalic", following_vowel="ɑ", score=0.1,
                thr=0.5, frames=[1])
    for label, bad in [
        ("no item_id", {"item_id": None}), ("bad place", {"place": "x"}),
        ("bad cls", {"cls": "X"}), ("no segment", {"segment": ""}),
        ("other ctx", {"ctx": "other"}),
        ("non-vowel following", {"following_vowel": "pʼ"}),
        ("score None", {"score": None}), ("score NaN", {"score": float("nan")}),
        ("thr None", {"thr": None}), ("frames empty", {"frames": []}),
        ("frames None", {"frames": None}),
    ]:
        kw = {**good, **bad}
        expect_raise(lambda kw=kw: kr2.scored_row(**kw), label)
    expect_raise(lambda: kr2.unaligned_row(None, "x"), "unaligned no id")
    expect_raise(lambda: kr2.unaligned_row("a.wav", ""), "unaligned no reason")
    print("T3 fail-closed validation: OK (13 cases)")

    # T4: ids gate reasons mirror the original condition/precedence
    assert kr2.ids_failure_reason(None, 5) == "ids_none"
    assert kr2.ids_failure_reason([1, 2], 2) == "ids_too_short"
    assert kr2.ids_failure_reason([1], 5) == "ids_too_short"
    assert kr2.ids_failure_reason([1, 2, 3], 4) == "ids_len_mismatch"
    assert kr2.ids_failure_reason([1, 2, 3], 3) is None
    print("T4 ids_failure_reason: OK")

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        # T8: write_pertoken_dump round-trip (also builds T5/T6 fixtures)
        ctrl_path = Path(kr2.write_pertoken_dump(build_dump(CTRL_SCORES),
                                                  str(d / "ctrl.json")))
        dose_path = Path(kr2.write_pertoken_dump(build_dump(DOSE_SCORES),
                                                  str(d / "dose.json")))
        assert ctrl_path.name == "ctrl_pertoken.jsonl" and ctrl_path.exists()
        raw = [json.loads(l) for l in
               ctrl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert raw == build_dump(CTRL_SCORES)
        print("T8 write_pertoken_dump round-trip: OK")

        # T5: bootstrap loader path on helper-built dumps
        ctrl, ctrl_meta = kb.normalize_dump(ctrl_path)
        dose, dose_meta = kb.normalize_dump(dose_path)
        kb.validate_pair(ctrl, ctrl_meta, dose, dose_meta)
        assert ctrl_meta["n_aligned_tokens"] == len(SCORED) == 6
        assert ctrl_meta["total_sentences"] == ["a.wav", "b.wav", "c.wav", "d.wav"]
        assert ctrl_meta["aligned_sentences"] == ["a.wav", "b.wav"]
        assert ctrl_meta["unaligned_sentences"] == ["c.wav", "d.wav"]
        reasons = {r["sentence_id"]: r["reason"] for r in raw
                   if r.get("aligned") is False}
        assert reasons == dict(UNALIGNED), reasons
        assert "gen_seed" not in ctrl_meta["fields_present"]  # omitted by design
        # Dump rows recompute the aggregate cells of the scored records:
        for rows, scores in ((ctrl, CTRL_SCORES), (dose, DOSE_SCORES)):
            agg = {}
            for row, (_, place, cls, *_rest), s in zip(rows, SCORED, scores):
                assert (row["place"], row["cls"], row["score"]) == (place, cls, s)
                k, n = agg.get((place, cls), (0, 0))
                agg[(place, cls)] = (k + int(s >= THR[place]), n + 1)
            if rows is ctrl:
                assert agg[("lab", "EJ")] == (0, 1) and agg[("vel", "EJ")] == (0, 1)
            else:
                assert agg[("lab", "EJ")] == (1, 1) and agg[("vel", "EJ")] == (1, 1)
        print("T5 bootstrap loader on retrofit dumps: OK "
              f"(aligned={ctrl_meta['n_aligned_tokens']}, "
              f"unaligned={ctrl_meta['unaligned_sentences']})")

        # T6: CLI smoke through ka_paired_bootstrap.py main()
        verdict_path = d / "verdict.json"
        proc = subprocess.run(
            [sys.executable, str(HERE / "ka_paired_bootstrap.py"),
             str(ctrl_path), str(dose_path), "--out", str(verdict_path),
             "--reps", "2000", "--seed", "23"],
            capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr
        verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
        assert verdict["params"]["cov"] == 0.5  # 2 aligned / 4 total sentences
        assert verdict["places"]["lab"]["EJ_recall"]["delta_pt"] == 1.0
        assert verdict["overall_verdict_lab_vel"] == "INCONCLUSIVE"  # no --measurer
        print("T6 bootstrap CLI smoke: OK (exit 0, cov=0.5, lab delta_pt=1.0)")

    # T7: original untouched; aggregate block verbatim in the retrofit
    proc = subprocess.run(["git", "diff", "--exit-code", "--",
                           "reviews/20261225_phonetic/ka_readout.py"],
                          cwd=REPO, capture_output=True, text=True)
    assert proc.returncode == 0, f"original modified:\n{proc.stdout}"
    orig = (REPO / "reviews/20261225_phonetic/ka_readout.py").read_text(encoding="utf-8")
    retro = (HERE / "ka_readout2.py").read_text(encoding="utf-8")
    agg_block = "\n".join(orig.splitlines()[190:204])  # res=... .. json.dump(res...) in orig
    assert agg_block.splitlines()[0].lstrip().startswith('res = {"ev_dir"')
    assert agg_block in retro, "aggregate block differs from original"
    for reason in ("no_manifest_row", "wav_not_found", "ids_none",
                   "ids_too_short", "ids_len_mismatch", "viterbi_failed"):
        assert reason in retro, reason
    sha = hashlib.sha256(orig.encode()).hexdigest()[:16]
    print(f"T7 original untouched (git diff empty, sha256[:16]={sha}); "
          "aggregate block verbatim: OK")
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
