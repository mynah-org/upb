#!/usr/bin/env python3
"""Admission audit of a training pool manifest (CPU, read-only). Hard failures block admission.

Hard checks
  unique_audio_paths / unique_audio_content   every row has its own target recording (path AND sha256 of samples)
  unique_sources                              no two added rows are cut from the same source recording
  prompt_target_distinct                      prompt file differs from target file in path and content
  files_exist_and_readable, duration_matches  the manifest duration equals the file's (0.05 s)
  split_consistency                           prompt + target lie inside the source recording; target text = the
                                              last `words_target` words of the source label
  heldout_separation                          no source / target / prompt recording or content of dev / test
                                              appears in train; no reader speaker of dev / test appears in train
  heldout_sentence_separation                 no training row is cut from a sentence that dev / test also contain
                                              (same language, same full label), even with another recording:
                                              read-speech corpora repeat sentences across speakers
  text_nonempty, language_known
Reported (not gating): rows, hours, speakers, duration quantiles and distinct texts per language, duplicate texts.

usage: audit_pool.py TRAIN.jsonl BASE_DIR(dev/test) OUT.json [--sample-content N]   (N = 0 hashes every file)
"""
import collections
import hashlib
import json
import sys
from pathlib import Path


def audit(train_rows: list[dict], heldout_rows: list[dict], sha_of=None, info_of=None) -> dict:
    """Pure core: `sha_of(path)` -> content hash or None, `info_of(path)` -> duration seconds or None."""
    fails, counts = collections.defaultdict(list), collections.Counter()
    src = lambda r: (r.get("split") or {}).get("source_audio")  # noqa: E731

    def note(check, row):
        if len(fails[check]) < 5:
            fails[check].append(row["filename"])
        counts[check] += 1

    seen_path, seen_sha, seen_src = {}, {}, {}
    held_paths = {p for r in heldout_rows for p in (r["audio"], r.get("prompt_audio"), src(r)) if p}
    held_sha = {sha_of(r["audio"]) for r in heldout_rows} - {None} if sha_of else set()
    held_spk = {(r["language"], str(r["speaker"])) for r in heldout_rows if "-utt-" not in str(r["speaker"])}
    full = lambda r: str((r.get("split") or {}).get("ipa_full") or r["ipa"]).strip()  # noqa: E731
    held_sent = {(r["language"], full(r)) for r in heldout_rows}
    for r in train_rows:
        if (r["language"], full(r)) in held_sent:
            note("heldout_sentence_separation", r)
        if not str(r.get("ipa", "")).strip():
            note("text_nonempty", r)
        if not r.get("language"):
            note("language_known", r)
        for key, table, check in ((r["audio"], seen_path, "unique_audio_paths"), (src(r), seen_src, "unique_sources")):
            if key is None:
                continue
            if key in table:
                note(check, r)
            table[key] = r["filename"]
        if r.get("prompt_audio") and r["prompt_audio"] == r["audio"]:
            note("prompt_target_distinct", r)
        if {r["audio"], r.get("prompt_audio"), src(r)} & held_paths:
            note("heldout_separation", r)
        if (r["language"], str(r["speaker"])) in held_spk:
            note("heldout_separation", r)
        sp = r.get("split")
        if sp:
            words = str(sp.get("ipa_full", "")).split()
            if " ".join(words[-int(sp["words_target"]):]) != str(r["ipa"]).strip() or \
               int(sp["words_prompt"]) + int(sp["words_target"]) != len(words) or \
               not (0 < sp["prompt_s"] <= sp["target_start_s"] + 0.11) or \
               sp["target_start_s"] + float(r["duration"]) > float(sp["source_duration"]) + 0.06:
                note("split_consistency", r)
        if sha_of:
            h = sha_of(r["audio"])
            if h is None:
                note("files_exist_and_readable", r)
            else:
                if h in seen_sha or h in held_sha:
                    note("unique_audio_content" if h in seen_sha else "heldout_separation", r)
                seen_sha[h] = r["filename"]
                if r.get("prompt_audio") and sha_of(r["prompt_audio"]) == h:
                    note("prompt_target_distinct", r)
        if info_of:
            d = info_of(r["audio"])
            if d is None:
                note("files_exist_and_readable", r)
            elif abs(d - float(r["duration"])) > 0.05:
                note("duration_matches", r)
    per_lang = {}
    for lg in sorted({r["language"] for r in train_rows}):
        rows = [r for r in train_rows if r["language"] == lg]
        durs = sorted(float(r["duration"]) for r in rows)
        q = lambda p: round(durs[min(len(durs) - 1, int(p * len(durs)))], 2)  # noqa: E731
        texts = collections.Counter(str(r["ipa"]).strip() for r in rows)
        per_lang[lg] = {"rows": len(rows), "hours": round(sum(durs) / 3600, 3),
                        "speakers": len({str(r["speaker"]) for r in rows}),
                        "speaker_identity": "per recording (no speaker metadata)" if all("-utt-" in str(r["speaker"]) for r in rows) else "reader ids present",
                        "distinct_texts": len(texts), "rows_with_repeated_text": sum(c for c in texts.values() if c > 1),
                        "duration_q05_q50_q95": [q(.05), q(.5), q(.95)]}
    return {"status": "ADMITTED" if not counts else "REJECTED", "rows": len(train_rows),
            "unique_target_paths": len(seen_path), "unique_target_content": len(seen_sha) if sha_of else None,
            "unique_sources": len(seen_src), "hours": round(sum(float(r["duration"]) for r in train_rows) / 3600, 3),
            "failures": {k: {"rows": counts[k], "first": v} for k, v in fails.items()}, "per_language": per_lang}


def main() -> int:
    import soundfile as sf
    train, base, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    rows = [json.loads(x) for x in train.read_text(encoding="utf-8").splitlines() if x.strip()]
    held = [json.loads(x) for s in ("dev", "test") for x in (base / f"{s}.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    cache: dict[str, str | None] = {}

    def sha_of(path):
        if path not in cache:
            try:
                x, _ = sf.read(path, dtype="int16")
                cache[path] = hashlib.sha256(x.tobytes()).hexdigest()
            except Exception:
                cache[path] = None
        return cache[path]

    def info_of(path):
        try:
            return sf.info(path).duration
        except Exception:
            return None

    rep = audit(rows, held, sha_of, info_of)
    rep.update({"manifest": str(train), "manifest_sha256": hashlib.sha256(train.read_bytes()).hexdigest(),
                "heldout_rows": len(held), "checks": __doc__.split("usage:")[0].strip()})
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("status", "rows", "unique_target_paths", "unique_target_content", "unique_sources", "hours", "failures")}, ensure_ascii=False))
    for lg, v in rep["per_language"].items():
        print(lg, v)
    return 0 if rep["status"] == "ADMITTED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
