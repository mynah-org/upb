"""Deterministic words[] re-join (design contract test harness).

Pure implementation of the DATASET_CONTRACT_DESIGN.md join rules plus
synthetic-manifest tests. Fail-closed: mismatches withhold timings.
"""
import hashlib
import json


def _sha(s):
    return hashlib.sha256((s or "").encode("utf-8")).hexdigest()


def _valid_words(words, duration_s=None):
    prev_end = 0.0
    for w in words:
        if not (w["end"] > w["start"] >= prev_end):
            return f"non_monotonic_or_empty:{w.get('word')}"
        if duration_s is not None and w["end"] > duration_s + 1e-6:
            return f"beyond_duration:{w.get('word')}"
        prev_end = w["end"]
    return None


def rejoin(pool_rows, source_rows, duration_of=None):
    """Join words[] from source_rows into copies of pool_rows.

    Keys: audio_sha256 primary (rows without it never join); text+ipa sha
    equality required. Sources that agree on text/ipa but disagree on
    words[] are ambiguous. A matched source carrying no words is
    `no_timings`, never a silent empty join. When a duration map is
    supplied, a row absent from it is `timing_invalid:duration_unknown`
    (the beyond-duration check must not be silently skipped).
    Returns (rows, report) where report counts statuses."""
    index = {}
    for r in source_rows:
        if r.get("audio_sha256"):
            index.setdefault(r["audio_sha256"], []).append(r)
    report = {"joined": 0, "no_source": 0, "ambiguous": 0,
              "mismatch": 0, "timing_invalid": 0, "no_timings": 0}
    out = []
    for row in pool_rows:
        r = dict(row)
        sha = r.get("audio_sha256")
        cands = index.get(sha, []) if sha else []
        distinct = {(c.get("text"), c.get("ipa"),
                     json.dumps(c.get("words") or [], sort_keys=True)) for c in cands}
        if not cands:
            r["timing_status"] = "no_source"
            report["no_source"] += 1
        elif len(distinct) > 1:
            r["timing_status"] = "ambiguous"
            report["ambiguous"] += 1
        else:
            src = cands[0]
            if _sha(r.get("text")) != _sha(src.get("text")) or \
               _sha(r.get("ipa")) != _sha(src.get("ipa")):
                r["timing_status"] = "mismatch"
                report["mismatch"] += 1
            elif not src.get("words"):
                r["timing_status"] = "no_timings"
                r["timing_provenance"] = {
                    "source_text_sha256": _sha(src.get("text")),
                    "source_ipa_sha256": _sha(src.get("ipa"))}
                report["no_timings"] += 1
            else:
                words = src["words"]
                if duration_of is not None and r.get("audio_id") not in duration_of:
                    bad = "duration_unknown"
                    dur = None
                else:
                    dur = (duration_of or {}).get(r.get("audio_id"))
                    bad = _valid_words(words, dur)
                r["words"] = words
                r["timing_status"] = "joined" if bad is None else f"timing_invalid:{bad}"
                r["timing_provenance"] = {
                    "source_text_sha256": _sha(src.get("text")),
                    "source_ipa_sha256": _sha(src.get("ipa"))}
                report["joined" if bad is None else "timing_invalid"] += 1
        out.append(r)
    return out, report


def _synthetic_tests():
    def row(aid, sha, text, ipa, words=None, dur=None):
        r = {"audio_id": aid, "audio_sha256": sha, "text": text, "ipa": ipa}
        if words is not None:
            r["words"] = words
        return r
    src = [
        row("s1", "A", "oi a", "ˈoj a", [{"word": "ˈoj", "start": 0.1, "end": 0.4},
                                        {"word": "a", "start": 0.45, "end": 0.6}]),
        row("s2", "B", "ola", "ˈɔla", [{"word": "ˈɔla", "start": 0.0, "end": 0.5}]),
        row("s3", "C", "dup", "dˈup", [{"word": "dˈup", "start": 0.0, "end": 0.3}]),
        row("s4", "C", "dup2", "dˈup2", [{"word": "dˈup2", "start": 0.0, "end": 0.3}]),
        row("s5", "D", "bad", "bˈad", [{"word": "bˈad", "start": 0.5, "end": 0.4}]),
    ]
    pool = [
        row("p1", "A", "oi a", "ˈoj a"),          # joined
        row("p2", "ZZZ", "ola", "ˈɔla"),          # no_source
        row("p3", "C", "dup", "dˈup"),            # ambiguous (2 distinct)
        row("p4", "B", "ola!", "ˈɔla"),           # mismatch (text differs)
        row("p5", "D", "bad", "bˈad"),            # timing_invalid (end<start)
    ]
    out, rep = rejoin(pool, src)
    st = {r["audio_id"]: r["timing_status"] for r in out}
    assert st["p1"] == "joined" and out[0]["words"][0]["word"] == "ˈoj"
    assert st["p2"] == "no_source"
    assert st["p3"] == "ambiguous"
    assert st["p4"] == "mismatch"
    assert st["p5"].startswith("timing_invalid")
    assert rep == {"joined": 1, "no_source": 1, "ambiguous": 1,
                   "mismatch": 1, "timing_invalid": 1, "no_timings": 0}, rep
    # Extended fail-closed cases (2026-12-23 audit): each was probed against
    # the original implementation; B/C/D/G/I were fail-open defects there.
    W = [{"word": "a", "start": 0.0, "end": 0.5}]
    # A identical duplicate sources still join
    o, _ = rejoin([row("p", "A", "oi", "ˈoj")],
                  [row("s1", "A", "oi", "ˈoj", W), row("s2", "A", "oi", "ˈoj", W)])
    assert o[0]["timing_status"] == "joined"
    # B duplicates agreeing on text/ipa but disagreeing on words are ambiguous
    o, rp = rejoin([row("p", "A", "oi", "ˈoj")],
                   [row("s1", "A", "oi", "ˈoj", W),
                    row("s2", "A", "oi", "ˈoj", [{"word": "a", "start": 0.1, "end": 0.9}])])
    assert o[0]["timing_status"] == "ambiguous" and rp["ambiguous"] == 1 and "words" not in o[0]
    # C/D matched source without words (absent or empty) is no_timings, never joined
    for sw in (None, []):
        o, rp = rejoin([row("p", "A", "oi", "ˈoj")], [row("s1", "A", "oi", "ˈoj", sw)])
        assert o[0]["timing_status"] == "no_timings" and rp["no_timings"] == 1, o
        assert "words" not in o[0]
    # E IPA-only mismatch
    o, _ = rejoin([row("p", "A", "oi", "ˈoj")], [row("s1", "A", "oi", "ˈɔj", W)])
    assert o[0]["timing_status"] == "mismatch"
    # F word end beyond the supplied duration
    o, _ = rejoin([row("p", "A", "oi", "ˈoj")], [row("s1", "A", "oi", "ˈoj", W)],
                  duration_of={"p": 0.4})
    assert o[0]["timing_status"].startswith("timing_invalid:beyond_duration")
    # G duration map supplied but the row is absent from it: not silently skipped
    o, _ = rejoin([row("p", "A", "oi", "ˈoj")], [row("s1", "A", "oi", "ˈoj", W)],
                  duration_of={"other": 9.9})
    assert o[0]["timing_status"] == "timing_invalid:duration_unknown"
    # H overlapping words are invalid; I rows without audio_sha256 never join
    Wov = [{"word": "a", "start": 0.0, "end": 0.5}, {"word": "b", "start": 0.4, "end": 0.8}]
    o, _ = rejoin([row("p", "A", "oi", "ˈoj")], [row("s1", "A", "oi", "ˈoj", Wov)])
    assert o[0]["timing_status"].startswith("timing_invalid:non_monotonic")
    o, _ = rejoin([row("p", None, "oi", "ˈoj")], [row("s", None, "oi", "ˈoj", W)])
    assert o[0]["timing_status"] == "no_source" and "words" not in o[0]
    # L adjacent words (start == previous end) are valid
    Wadj = [{"word": "a", "start": 0.0, "end": 0.5}, {"word": "b", "start": 0.5, "end": 0.9}]
    o, _ = rejoin([row("p", "A", "oi", "ˈoj")], [row("s1", "A", "oi", "ˈoj", Wadj)])
    assert o[0]["timing_status"] == "joined"
    print("timing_rejoin synthetic tests pass:", json.dumps(rep), "+ extended fail-closed cases")


if __name__ == "__main__":
    _synthetic_tests()
