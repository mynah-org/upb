#!/usr/bin/env python3
"""Build the speaker-leakage manifest for the voice-invariance panel (F6 activation, 2026-12-16).

Pure stdlib, deterministic, fail-closed. Reads the prompt_pairs panel and its three
prompt pools plus the generation wav directory, and emits ONE embedder-mode JSONL
manifest for experiments/prosody/speaker_leakage.py (schema in that module's
docstring): rows carry `path`, no embeddings yet (embed_manifest.py adds them).

Row construction:
  * generated (120): one per panel row x generated wav. The generated filename is
    derived from the panel filename (`upb_true_cfg2__<panel filename>__s11.wav`) and
    cross-checked both ways against the wav directory (missing OR extra -> refuse).
    condition = challenge.prompt_condition, validated against the `__pp_<suffix>`
    in the panel filename (donor->donor, unseen_speaker->unseen, parent->parent).
    prompt_speaker = panel prompt_donor_speaker (asserted equal to
    challenge.donor.speaker), target_speaker = panel speaker (the target row's
    original speaker), item = challenge.original_filename.
  * prompt: one row per unique prompt_audio path. pool tag by serving condition:
    donor -> donor, unseen_speaker -> other (prompt/control only, NOT a donor
    competitor: unseen speakers are by construction outside the target speakers'
    original donor pool, cf. speaker_leakage docstring), parent -> parent.
  * reference, donor competitors: EVERY pool_donor utterance (untagged-by-default
    in the tool = donor; tagged donor explicitly here), so every donor speaker
    (incl. every target speaker) has a centroid. The tool excludes the prompt
    speaker identity from its own competitor set.
  * reference, controls: for unseen_speaker and parent prompt speakers, up to
    --controls-per-speaker other utterances of that speaker from its pool
    (pool=other / pool=parent respectively). Donor prompt speakers get their
    controls from the full donor-pool inclusion above. Parent-control selection
    excludes the r9pool7 target-segment TWIN of the prompt recording (pool row
    filename == the prompt's challenge.donor.filename, audio under wav/target/:
    same source recording, different segment -- not another utterance) and
    prefers non-target-segment rows (e.g. MLS flac utterances) first. Parent
    prompts whose speaker is `it-utt-<hash>` have exactly one pool row -- that
    same-source twin -- so they get ZERO controls after exclusion (recorded in
    the summary; the tool reports has_prompt_other_control=false for those
    items and parent coverage < 1; coverage 0 would make it INCONCLUSIVE).
  * reference, target originals: the panel row's own `audio` (the target text's
    original recording) tagged donor, deduplicated against pool rows by path.

Real rows are deduplicated by absolute path; a speaker or pool-tag conflict for
the same path refuses the build. Missing prompt/generated files refuse the
build; missing pool files are dropped and counted in the summary.

Usage (worker, CPU via cpu.sh):
  $UPB_STAGE/cpu.sh build_manifest.py --panel .../voiceinv/panel.jsonl \
    --pool-donor .../pool_donor.jsonl --pool-unseen .../pool_unseen.jsonl \
    --pool-parent .../pool_parent_it.jsonl --gen-dir .../gen_voiceinv2/wav \
    --out manifest.jsonl
Writes <out>.summary.json next to the manifest and prints the same summary.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

COND_SUFFIX = {"donor": "donor", "unseen_speaker": "unseen", "parent": "parent"}
COND_POOL = {"donor": "donor", "unseen_speaker": "other", "parent": "parent"}


def fail(msg: str) -> "SystemExit":
    print(f"build_manifest: REFUSING: {msg}", file=sys.stderr)
    return SystemExit(2)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def stem_key(path: str) -> str:
    stem = Path(path).stem
    return "real__" + re.sub(r"[^A-Za-z0-9_-]", "_", stem)


class RealRegistry:
    """Deduplicate real recordings by path, fail closed on speaker/pool conflicts."""

    def __init__(self) -> None:
        self.by_path: dict[str, dict] = {}
        self.dropped_missing: list[str] = []

    def add(self, path: str, speaker: str, pool: str, *, is_prompt: bool, must_exist: bool,
            what: str) -> None:
        if not os.path.isfile(path):
            if must_exist:
                raise fail(f"{what} file missing: {path}")
            self.dropped_missing.append(path)
            return
        rec = self.by_path.get(path)
        if rec is None:
            self.by_path[path] = {"speaker": speaker, "pool": pool, "is_prompt": is_prompt}
            return
        if rec["speaker"] != speaker:
            raise fail(f"speaker conflict for {path}: {rec['speaker']!r} vs {speaker!r} ({what})")
        if rec["pool"] != pool:
            raise fail(f"pool conflict for {path}: {rec['pool']!r} vs {pool!r} ({what})")
        rec["is_prompt"] = rec["is_prompt"] or is_prompt

    def keys(self) -> dict[str, str]:
        """path -> unique row key (stem, disambiguated by path hash on collision)."""
        stems: Counter = Counter(stem_key(p) for p in self.by_path)
        out = {}
        for p in sorted(self.by_path):
            k = stem_key(p)
            if stems[k] > 1:
                k = k + "__" + hashlib.sha256(p.encode()).hexdigest()[:8]
            out[p] = k
        if len(set(out.values())) != len(out):
            raise fail("row-key collision after disambiguation")
        return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--panel", required=True, type=Path)
    ap.add_argument("--pool-donor", required=True, type=Path)
    ap.add_argument("--pool-unseen", required=True, type=Path)
    ap.add_argument("--pool-parent", required=True, type=Path)
    ap.add_argument("--gen-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--controls-per-speaker", type=int, default=4,
                    help="other utterances per unseen/parent prompt speaker (default 4)")
    a = ap.parse_args()

    panel = load_jsonl(a.panel)
    pools = {"donor": load_jsonl(a.pool_donor), "unseen": load_jsonl(a.pool_unseen),
             "parent": load_jsonl(a.pool_parent)}
    pool_by_speaker: dict[str, dict[str, list[str]]] = {}
    pool_rows_by_speaker: dict[str, dict[str, list[dict]]] = {}
    for name, rows in pools.items():
        by_spk: dict[str, list[str]] = defaultdict(list)
        by_spk_rows: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            by_spk[r["speaker"]].append(r["audio"])
            by_spk_rows[r["speaker"]].append(r)
        pool_by_speaker[name] = {s: sorted(v) for s, v in by_spk.items()}
        pool_rows_by_speaker[name] = by_spk_rows

    gen_on_disk = {p.name for p in a.gen_dir.glob("*.wav")}
    registry = RealRegistry()
    generated: list[dict] = []
    expected_gen: set[str] = set()
    prompt_pool_by_path: dict[str, str] = {}
    prompt_speaker_condition: dict[str, set[str]] = defaultdict(set)

    for r in panel:
        cond = r["challenge"]["prompt_condition"]
        if cond not in COND_SUFFIX:
            raise fail(f"unknown prompt_condition {cond!r} in panel row {r['filename']}")
        if not r["filename"].endswith(f"__pp_{COND_SUFFIX[cond]}"):
            raise fail(f"panel filename {r['filename']!r} suffix disagrees with condition {cond!r}")
        prompt_speaker = r["prompt_donor_speaker"]
        if r["challenge"]["donor"]["speaker"] != prompt_speaker:
            raise fail(f"prompt_donor_speaker != challenge.donor.speaker for {r['filename']}: "
                       f"{prompt_speaker!r} vs {r['challenge']['donor']['speaker']!r}")
        gen_name = f"upb_true_cfg2__{r['filename']}__s11.wav"
        expected_gen.add(gen_name)
        gen_path = str(a.gen_dir / gen_name)
        if not os.path.isfile(gen_path):
            raise fail(f"generated wav missing for panel row {r['filename']}: {gen_path}")
        ppath = r["prompt_audio"]
        tag = COND_POOL[cond]
        if ppath in prompt_pool_by_path and prompt_pool_by_path[ppath] != tag:
            raise fail(f"prompt path {ppath} serves pools {prompt_pool_by_path[ppath]!r} and {tag!r}")
        prompt_pool_by_path[ppath] = tag
        prompt_speaker_condition[prompt_speaker].add(cond)
        registry.add(ppath, prompt_speaker, tag, is_prompt=True, must_exist=True, what="prompt")
        generated.append({
            "key": Path(gen_name).stem, "role": "generated", "condition": cond,
            "path": gen_path, "prompt_path": ppath, "prompt_speaker": prompt_speaker,
            "target_speaker": r["speaker"], "item": r["challenge"]["original_filename"],
        })
    if gen_on_disk != expected_gen:
        raise fail(f"generated wav set mismatch: missing={sorted(expected_gen - gen_on_disk)[:5]} "
                   f"extra={sorted(gen_on_disk - expected_gen)[:5]} "
                   f"(expected {len(expected_gen)}, on disk {len(gen_on_disk)})")

    # Donor competitors: every pool_donor utterance.
    for r in pools["donor"]:
        registry.add(r["audio"], r["speaker"], "donor", is_prompt=False, must_exist=False,
                     what="pool_donor reference")
    # Target originals (panel audio), donor-tagged.
    for r in panel:
        registry.add(r["audio"], r["speaker"], "donor", is_prompt=False, must_exist=True,
                     what="target original")
    # Controls for unseen / parent prompt speakers.
    controls_added = Counter()
    parent_same_source_excluded = 0
    prompt_donor_filenames: dict[str, set[str]] = defaultdict(set)
    for r in panel:
        prompt_donor_filenames[r["prompt_donor_speaker"]].add(r["challenge"]["donor"]["filename"])
    for cond, pool_name in (("unseen_speaker", "unseen"), ("parent", "parent")):
        speakers = sorted({g["prompt_speaker"] for g in generated if g["condition"] == cond})
        for spk in speakers:
            prompt_paths = {g["prompt_path"] for g in generated if g["prompt_speaker"] == spk}
            if cond == "parent":
                # Exclude same-source r9pool7 target-segment twins of any prompt
                # recording of this speaker; prefer non-target-segment rows.
                twins = prompt_donor_filenames[spk]
                cands = [r for r in pool_rows_by_speaker[pool_name].get(spk, [])
                         if r["audio"] not in prompt_paths and r["filename"] not in twins]
                parent_same_source_excluded += sum(
                    1 for r in pool_rows_by_speaker[pool_name].get(spk, [])
                    if r["filename"] in twins)
                cands.sort(key=lambda r: ("/wav/target/" in r["audio"], r["audio"]))
                others = [r["audio"] for r in cands]
            else:
                others = [p for p in pool_by_speaker[pool_name].get(spk, [])
                          if p not in prompt_paths]
            for p in others[: a.controls_per_speaker]:
                before = p not in registry.by_path
                registry.add(p, spk, COND_POOL[cond], is_prompt=False, must_exist=False,
                             what=f"{pool_name} control")
                controls_added[cond] += int(before)

    keys = registry.keys()
    rows: list[dict] = []
    for g in generated:
        rows.append({
            "key": g["key"], "role": "generated", "condition": g["condition"],
            "prompt_key": keys[g["prompt_path"]], "prompt_speaker": g["prompt_speaker"],
            "target_speaker": g["target_speaker"], "item": g["item"], "path": g["path"],
        })
    for path in sorted(registry.by_path, key=lambda p: keys[p]):
        rec = registry.by_path[path]
        rows.append({
            "key": keys[path], "role": "prompt" if rec["is_prompt"] else "reference",
            "speaker": rec["speaker"], "pool": rec["pool"], "path": path,
        })

    # Control-coverage preview (same definition the tool uses: >=1 other real
    # utterance of the prompt speaker in the manifest, prompt wav excluded).
    by_speaker: dict[str, list[str]] = defaultdict(list)
    for path, rec in registry.by_path.items():
        by_speaker[rec["speaker"]].append(path)
    coverage: dict[str, dict] = {}
    for cond in COND_SUFFIX:
        items = [g for g in generated if g["condition"] == cond]
        with_other = sum(1 for g in items
                         if any(p != g["prompt_path"] for p in by_speaker[g["prompt_speaker"]]))
        coverage[cond] = {"items": len(items), "items_with_prompt_other_control": with_other,
                          "coverage": round(with_other / len(items), 6) if items else None,
                          "prompt_speakers": sorted({g["prompt_speaker"] for g in items})}
    summary = {
        "panel_rows": len(panel), "generated_rows": len(generated),
        "generated_wavs_expected": len(expected_gen), "generated_wavs_on_disk": len(gen_on_disk),
        "real_rows": len(registry.by_path), "total_rows": len(rows),
        "real_by_pool": dict(Counter(rec["pool"] for rec in registry.by_path.values())),
        "real_role_prompt_rows": sum(1 for rec in registry.by_path.values() if rec["is_prompt"]),
        "controls_added_by_condition": dict(controls_added),
        "parent_same_source_twin_candidates_excluded": parent_same_source_excluded,
        "dropped_missing_pool_files": len(registry.dropped_missing),
        "dropped_missing_examples": registry.dropped_missing[:10],
        "prompt_speaker_pool_overlap_donor_unseen": sorted(
            set(pool_by_speaker["donor"]) & set(pool_by_speaker["unseen"])),
        "control_coverage_preview": coverage,
        "parent_prompt_speakers_without_any_control": sorted(
            s for s in coverage["parent"]["prompt_speakers"]
            if all(p in {g["prompt_path"] for g in generated if g["prompt_speaker"] == s}
                   for p in by_speaker[s])),
        "manifest_out": str(a.out),
        "controls_per_speaker": a.controls_per_speaker,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
    summary_path = a.out.with_suffix(a.out.suffix + ".summary.json")
    summary_path.write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
