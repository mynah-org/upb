#!/usr/bin/env python3
"""Build UPB Listening Gallery v3 (self-contained, offline, phone-friendly).

Reuses the audited pack tool `experiments/prosody/listening_gallery.py`
(measure_audio / content_verdicts / licence_redistributable / GATE) for QC;
this builder adds what v1/v2 packs lacked: multi-source cards (several
checkpoints per text), a separated FAILURE section, blind/hide-metrics
mode, checkpoint/type/quality filters, and worker-relay (audio_inbox)
slots for PT/AR/DE-acquisition audio that is not on this machine.

Sources are read-only: audio is extracted from the Downloads ZIPs in
memory, QC'd from a temp copy, and copied byte-identical as `raw__*`;
`play__*` is the player (WAV conversion for FLAC sources, loudness-
normalised copy only when the recorded gain warrants it — both labelled,
metrics always describe the raw original). Originals are never modified.

Selection is deterministic and recorded in manifest.json (no subjective
quality picks): every source-pack sample becomes a candidate card;
cards route to FAILURE by rule (any variant hit_cap / generated-QC FAIL /
recognised PER >= 0.85), never by taste. Re-run after relaying files
into audio_inbox/ (see NEEDS.md for the expected JSONL fields).
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import shutil
import sys
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "experiments" / "prosody"))
import listening_gallery as lg  # noqa: E402  (audited v2 tool; QC reused)

DL = Path.home() / "Downloads"
OUT_NAME = "UPB_listening_gallery_v3"
SEED = 20261221
TARGET_RMS = -20.0
PER_FAIL = 0.85  # documented failure-routing threshold (recognised PER)

def esc(v):
    return html.escape("" if v is None else str(v), quote=True)

def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()

def slug(t: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]", "_", str(t)).strip("._")
    return (s or "item")[:90]

# ---------------------------------------------------------------- licences
def licence_index() -> dict[str, dict]:
    """licence by source filename, joined from prior verified records.

    Basis is recorded per card: packA/B manifest (20261216 rights audit)
    or public INDEX dataset, else corpus-name convention (FLEURS digit
    ids = CC BY 4.0; common_voice ids = CC0 — the 20261216 convention).
    """
    idx: dict[str, dict] = {}
    for rel in ("reviews/20261216_gallery/packA_manifest.json",
                "reviews/20261216_gallery/packB_manifest.json"):
        p = REPO / rel
        if p.is_file():
            d = json.loads(p.read_text(encoding="utf-8"))
            for r in d.get("rows", []):
                src = r.get("reference_source") or {}
                if src.get("license"):
                    idx[str(r["id"])] = {"license": src["license"],
                                         "dataset": src.get("dataset") or "",
                                         "basis": rel}
    return idx

LIC = licence_index()

def licence_for(sample_id: str, filename: str, lang: str) -> dict:
    for key in (sample_id, filename):
        if key in LIC:
            return dict(LIC[key])
    # strip checkpoint prefixes used by pack manifests (A0-, XL2KFR-...)
    tail = re.sub(r"^(A0-|XL2KFR-|XL2KPV)", "", sample_id)
    if tail in LIC:
        e = dict(LIC[tail]); e["basis"] += " (id-tail join)"; return e
    low = (filename + " " + sample_id).lower()
    if "common_voice" in low:
        return {"license": "CC0-1.0", "dataset": "Common Voice",
                "basis": "corpus-name convention (20261216 rights audit)"}
    if re.search(r"\d{10,}", filename):
        return {"license": "CC BY 4.0", "dataset": "FLEURS",
                "basis": "corpus-name convention (20261216 rights audit)"}
    return {"license": "", "dataset": "", "basis": "no recorded licence — player withheld"}

# ------------------------------------------------------------------- audio io
class ZipSource:
    """Read-only extracted-bytes provider over the Downloads packs."""

    def __init__(self, zip_path: Path):
        self.zip_path = zip_path
        self.zf = zipfile.ZipFile(zip_path)
        self.sha256 = lg.sha256(zip_path)

    def read(self, entry: str) -> bytes:
        return self.zf.read(entry)

    def entries(self) -> list[str]:
        return self.zf.namelist()

    def manifest(self, name: str) -> dict:
        return json.loads(self.zf.read(name).decode("utf-8"))


def stage_audio(raw_bytes: bytes, suffix: str, staging: Path, rel_stem: str,
                qc: dict, tmpdir: Path) -> dict:
    """Write raw copy (+ labelled playback copies); return manifest entry.

    Player rule: WAV sources play the raw copy unless a loudness gain
    >= GATE norm threshold applies (then a `norm__` copy); FLAC sources
    always get a `play__` WAV conversion (browser/phone playback) with
    the raw FLAC retained. Metrics in `qc` describe the raw original.
    """
    import soundfile as sf  # local: only needed here / in measure_audio

    raw_rel = f"audio/raw__{rel_stem}{suffix.lower()}"
    raw_dst = staging / raw_rel
    raw_dst.parent.mkdir(parents=True, exist_ok=True)
    raw_dst.write_bytes(raw_bytes)
    entry = {"raw": {"path": raw_rel, "sha256": sha_bytes(raw_bytes),
                     "bytes": len(raw_bytes)},
             "player": raw_rel, "normalised": None, "converted_wav": None}
    tmp = tmpdir / f"measure{Path(rel_stem).name}{suffix}"
    tmp.write_bytes(raw_bytes)
    gain = float(qc.get("norm_gain_db") or 0.0)
    want_norm = bool(qc.get("norm_applied")) and abs(gain) >= lg.GATE["norm_min_gain_db"]
    if suffix.lower() == ".flac":
        x, sr = sf.read(str(tmp), dtype="float32", always_2d=True)
        base = tmp
        if want_norm:
            import numpy as np
            y = np.clip(x * np.float32(10 ** (gain / 20.0)), -1.0, 1.0)
            nrel = f"audio/norm__{rel_stem}.wav"
            sf.write(str(staging / nrel), y, int(sr), subtype="PCM_16")
            entry["normalised"] = {"path": nrel, "sha256": lg.sha256(staging / nrel),
                                   "bytes": (staging / nrel).stat().st_size,
                                   "gain_db": gain,
                                   "note": "loudness-normalised WAV playback copy of FLAC original; raw FLAC retained"}
            entry["player"] = nrel
            base = staging / nrel
        else:
            prel = f"audio/play__{rel_stem}.wav"
            sf.write(str(staging / prel), x, int(sr), subtype="PCM_16")
            entry["converted_wav"] = {"path": prel, "sha256": lg.sha256(staging / prel),
                                      "bytes": (staging / prel).stat().st_size,
                                      "note": "lossless WAV conversion of FLAC original for playback; raw FLAC retained"}
            entry["player"] = prel
    elif want_norm:
        import numpy as np
        x, sr = sf.read(str(tmp), dtype="float32", always_2d=True)
        y = np.clip(x * np.float32(10 ** (gain / 20.0)), -1.0, 1.0)
        nrel = f"audio/norm__{rel_stem}.wav"
        sf.write(str(staging / nrel), y, int(sr), subtype="PCM_16")
        entry["normalised"] = {"path": nrel, "sha256": lg.sha256(staging / nrel),
                               "bytes": (staging / nrel).stat().st_size,
                               "gain_db": gain,
                               "note": "loudness-normalised playback copy; raw copy retained"}
        entry["player"] = nrel
    return entry


def measure_bytes(raw_bytes: bytes, suffix: str, role: str, stit: dict,
                  tmpdir: Path, tag: str) -> dict:
    p = tmpdir / f"qc_{slug(tag)}{suffix}"
    p.write_bytes(raw_bytes)
    return lg.measure_audio(p, role, stit, target_rms_dbfs=TARGET_RMS)


def playable(qc: dict) -> bool:
    return bool(qc and qc.get("duration_s", 0) > lg.GATE["min_duration_s"]
                and not any(str(x).startswith("undecodable") for x in qc.get("reasons", []))
                and "missing_file" not in (qc.get("reasons") or []))


class Builder:
    def __init__(self, staging: Path, stit: dict, tmpdir: Path):
        self.staging = staging
        self.stit = stit
        self.tmpdir = tmpdir
        self.cards: list[dict] = []
        self.integrity_flags: list[str] = []

    def audio_role(self, card_id: str, role: str, raw: bytes, suffix: str,
                   src_zip: str, src_entry: str, expect_sha: str | None,
                   *, licence: dict | None = None, kind: str = "generated") -> dict:
        stem = f"{slug(card_id)}__{role}"
        qc = measure_bytes(raw, suffix, "generated" if kind == "generated" else role,
                           self.stit, self.tmpdir, stem)
        sha = sha_bytes(raw)
        sha_ok = None if not expect_sha else (sha == expect_sha)
        if sha_ok is False:
            self.integrity_flags.append(f"{card_id}:{role} sha mismatch vs source manifest")
        include = playable(qc)
        if role == "reference" and licence is not None:
            include = include and lg.licence_redistributable(licence.get("license", ""))[0]
        entry = None
        if include:
            entry = stage_audio(raw, suffix, self.staging, stem, qc, self.tmpdir)
        return {"qc": qc, "audio": entry, "player_included": bool(entry),
                "source": {"zip": src_zip, "entry": src_entry, "sha256": sha,
                           "manifest_sha256_match": sha_ok}}

    def variant_verdicts(self, card: dict, var: dict) -> dict:
        pseudo = {"hit_cap": var.get("hit_cap"), "recognised_ipa": var.get("recognised_ipa"),
                  "recognised_per": var.get("recognised_per"),
                  "recognised_source": var.get("recognised_source"),
                  "used_ipa": var.get("used_ipa") or card.get("expected_ipa"),
                  "target_text": card.get("target_text") or card.get("text"),
                  "reference_transcript": card.get("reference_transcript"),
                  "content_calibrated": var.get("calibrated"),
                  "tts_calibrated": var.get("calibrated")}
        return lg.content_verdicts(pseudo, {"reference": (card.get("reference") or {}).get("qc") or {}},
                                   self.stit)

    def finish_card(self, card: dict) -> None:
        fails = []
        for v in card["variants"]:
            reasons = []
            if v.get("preset_failure"):
                reasons.append(str(v["preset_failure"]))
            if v.get("hit_cap"):
                reasons.append("frame_cap")
            if (v.get("qc") or {}).get("verdict") == "FAIL":
                reasons.append("generated_qc_fail:" + ",".join((v.get("qc") or {}).get("reasons") or []))
            per = v.get("recognised_per")
            if per is not None and float(per) >= PER_FAIL:
                reasons.append(f"recognised_per_{per}_ge_{PER_FAIL}")
            v["failure_reasons"] = reasons
            v["is_failure"] = bool(reasons)
            if reasons:
                fails.append(v["label"])
        card["has_failure_variant"] = bool(fails)
        if fails and card["section"] != "failure":
            card["section_main"] = card["section"]
            card["section"] = "failure"
            card["failure_note"] = ("failure variant(s): " + "; ".join(fails)
                                    + " — see FAILURE section rules in README")
        self.cards.append(card)

    # ---- adapter A: milestone / G1.1-MIT / prompt-diagnostic packs
    def add_spec_pack(self, src: ZipSource, *, section: str, prefix: str,
                      only_ids: set[str] | None = None, comparable: str) -> None:
        doc = src.manifest("manifest.json")
        for s in doc["spec"]["samples"]:
            if only_ids is not None and s["id"] not in only_ids:
                continue
            cid = f"{prefix}-{s['id']}"
            lang = s.get("lang") or ""
            lic = licence_for(s["id"], s.get("filename") or "", lang)
            card = {"id": cid, "language": lang, "section": section,
                    "category": s.get("category") or section,
                    "text": None, "target_text": None, "reference_transcript": None,
                    "expected_ipa": s.get("ipa"), "ipa_route": (s.get("metadata") or {}).get("route"),
                    "frontend_id": None, "contrast": None,
                    "selection_note": "source-pack sample (deterministic source selection, carried verbatim)",
                    "source_zip": src.zip_path.name, "source_zip_sha256": src.sha256,
                    "protocol": (s.get("metadata") or {}).get("protocol"),
                    "measures": (s.get("metadata") or {}).get("metrics"),
                    "blind": s.get("blind")}
            ref = s.get("reference") or {}
            role = self.audio_role(cid, "reference", src.read(ref["path"]),
                                   Path(ref["path"]).suffix, src.zip_path.name,
                                   ref["path"], ref.get("sha256"), licence=lic, kind="reference")
            role["licence"] = lic
            card["reference"] = role
            card["reference_note"] = (f"licence {lic.get('license') or 'UNVERIFIED'} "
                                      f"({lic.get('basis')}); dataset {lic.get('dataset') or '—'}")
            pr = s.get("prompt") or {}
            card["prompt"] = {"metadata_only": True,
                              "note": ("corpus voice prompt: provenance metadata only, "
                                       "no player (corpus recordings are never redistributed "
                                       "as public voice prompts)"),
                              "source_entry": pr.get("path"), "sha256": pr.get("sha256")}
            card["variants"] = []
            for v in s.get("variants", []):
                pa = v.get("pack_audio") or {}
                role_v = self.audio_role(cid, f"gen_{v['id']}", src.read(pa["path"]),
                                         Path(pa["path"]).suffix, src.zip_path.name,
                                         pa["path"], pa.get("sha256"), kind="generated")
                var = {"label": v.get("label") or v["id"], "variant_id": v["id"],
                       "checkpoint": v.get("label") or v["id"], "seed": 11,
                       "hit_cap": bool(v.get("hit_cap")), "qc": role_v["qc"],
                       "audio": role_v["audio"], "player_included": role_v["player_included"],
                       "source": role_v["source"], "used_ipa": s.get("ipa"),
                       "recognised_ipa": None, "recognised_per": None,
                       "recognised_source": None, "calibrated": False,
                       "comparable": comparable, "measures": {}}
                var["verdicts"] = self.variant_verdicts(card, var)
                card["variants"].append(var)
            self.finish_card(card)

    # ---- adapter B: public cross-lingual pack (INDEX.json items)
    def add_public_pack(self, src: ZipSource) -> None:
        src.zf.read("INDEX.json")  # fail early if absent
        doc = src.manifest("INDEX.json")
        voice_meta: dict[str, dict] = {}
        for it in doc["items"]:
            for r in it.get("renders", []):
                vp = r.get("voice_prompt") or {}
                if vp.get("voice"):
                    voice_meta[vp["voice"]] = vp
        for it in doc["items"]:
            cid = f"pub-{it['id']}"
            ds = it.get("dataset") or {}
            lic = {"license": ds.get("license") or "", "dataset": ds.get("name") or "",
                   "basis": "public INDEX.json dataset record"}
            card = {"id": cid, "language": it.get("language"), "section": "lineage",
                    "category": "voice_transfer", "text": it.get("text"),
                    "target_text": it.get("text"), "reference_transcript": it.get("text"),
                    "expected_ipa": it.get("ipa"), "ipa_route": it.get("ipa_status"),
                    "frontend_id": "G1 loader (public pack)",
                    "selection_note": "all 12 public-pack items (no cherry-picking)",
                    "source_zip": src.zip_path.name, "source_zip_sha256": src.sha256,
                    "protocol": "same text/IPA/seed 11/cfg 2.0/temp 0.3; two donated CC0 voices (0a67, 1410)",
                    "measures": {"completeness_note": it.get("completeness_note")}}
            real = it.get("real") or {}
            if real.get("path"):
                role = self.audio_role(cid, "reference", src.read(real["path"]),
                                       Path(real["path"]).suffix, src.zip_path.name,
                                       real["path"], real.get("sha256"), licence=lic, kind="reference")
                role["licence"] = lic
                card["reference"] = role
                card["reference_note"] = f"{ds.get('name')} {lic['license']} — {ds.get('provenance') or ''}"
            else:
                card["reference"] = None
                card["reference_note"] = "no human reference in source pack (marked, not invented)"
            vp0 = (it.get("renders") or [{}])[0].get("voice_prompt") or {}
            card["prompt"] = {"metadata_only": False, "note": "CC0 donated voice (kyutai/tts-voices); player included below via variant voice",
                              "voice_prompt": vp0}
            card["variants"] = []
            for r in it.get("renders", []):
                gen = r.get("generation") or {}
                entry = r.get("path") if r.get("path") in src.entries() else gen.get("path")
                role_v = self.audio_role(cid, f"gen_{re.sub(r'[^A-Za-z0-9]','_', r.get('voice') or 'v')}",
                                         src.read(entry), Path(entry).suffix,
                                         src.zip_path.name, entry,
                                         r.get("sha256") or gen.get("sha256"),
                                         kind="generated")
                var = {"label": f"voice {r.get('voice')}", "variant_id": r.get("voice"),
                       "checkpoint": "G1 (public pack " + (gen.get("path") or "") + ")",
                       "seed": gen.get("seed"), "hit_cap": gen.get("stop_type") not in (None, "eos"),
                       "qc": role_v["qc"], "audio": role_v["audio"],
                       "player_included": role_v["player_included"], "source": role_v["source"],
                       "used_ipa": it.get("ipa"), "recognised_ipa": None, "recognised_per": None,
                       "recognised_source": None, "calibrated": False,
                       "comparable": "paired: same text/IPA/seed/provider settings, voice differs (cross-lingual transfer)",
                       "measures": {"stop_type": gen.get("stop_type"), "settings": gen.get("settings")}}
                var["verdicts"] = self.variant_verdicts(card, var)
                card["variants"].append(var)
            self.finish_card(card)

    # ---- adapter C: preview.1 pack (real/raw/ema triples + at_cap EOS failures)
    def add_preview_pack(self, src: ZipSource) -> None:
        doc = src.manifest("UPB_G1_v0.2.0-preview.1_LISTENING_PACK/INDEX.json")
        files = doc.get("files", [])
        prefix = "UPB_G1_v0.2.0-preview.1_LISTENING_PACK/"
        groups: dict[str, dict] = {}
        for f in files:
            fn = f.get("file", "")
            m = re.match(r"04_real_raw_ema/([^/]+)/(.+)_(REAL|raw|ema)\.flac$", fn)
            if m:
                groups.setdefault(f"{m.group(1)}-{m.group(2)}", {})[m.group(3)] = f
        per_lang_seen: dict[str, int] = defaultdict(int)
        for gid, parts in sorted(groups.items()):
            base = parts.get("REAL") or parts.get("raw") or {}
            lang = base.get("language") or gid.split("-")[0]
            if per_lang_seen[lang] >= 1:  # deterministic cap: first sorted triple per language (space for relay panels)
                continue
            per_lang_seen[lang] += 1
            cid = f"prev-{gid}"
            lic = licence_for(gid, base.get("file") or "", lang)
            card = {"id": cid, "language": lang, "section": "eos",
                    "category": "eos_stability", "text": base.get("text") or None,
                    "target_text": base.get("text") or None, "reference_transcript": base.get("text") or None,
                    "expected_ipa": base.get("ipa"), "ipa_route": None,
                    "frontend_id": "G1.0 preview.1 standalone loader",
                    "selection_note": "preview.1 real/raw/ema triples capped at first sorted triple per language (01_release_samples excluded: duplicates public pack voices)",
                    "source_zip": src.zip_path.name, "source_zip_sha256": src.sha256,
                    "protocol": "same item; human REAL vs G1 raw vs G1 EMA weights (preview.1)",
                    "measures": {}}
            card["reference"] = None
            card["variants"] = []
            real = parts.get("REAL")
            if real:
                role = self.audio_role(cid, "reference", src.read(prefix + real["file"]),
                                       ".flac", src.zip_path.name, prefix + real["file"], None,
                                       licence=lic, kind="reference")
                role["licence"] = lic
                card["reference"] = role
                card["reference_note"] = (f"licence {lic.get('license') or 'UNVERIFIED'} ({lic.get('basis')}); "
                                          "human recording in preview.1 pack")
            else:
                card["reference_note"] = "no REAL file in source triple (marked)"
            card["prompt"] = {"metadata_only": True,
                              "note": "voice prompt as recorded in preview.1 INDEX per file (see measures)"}
            for key, label in (("raw", "G1 raw"), ("ema", "G1 EMA")):
                f = parts.get(key)
                if not f:
                    continue
                role_v = self.audio_role(cid, f"gen_{key}", src.read(prefix + f["file"]),
                                         ".flac", src.zip_path.name, prefix + f["file"], None,
                                         kind="generated")
                var = {"label": label, "variant_id": key, "checkpoint": f.get("weights") or label,
                       "seed": 11, "hit_cap": (f.get("stop") not in (None, "own stop", "eos")),
                       "qc": role_v["qc"], "audio": role_v["audio"],
                       "player_included": role_v["player_included"], "source": role_v["source"],
                       "used_ipa": f.get("ipa") or base.get("ipa"), "recognised_ipa": None,
                       "recognised_per": None, "recognised_source": None, "calibrated": False,
                       "comparable": "paired: same item/prompt/seed; raw vs EMA weights differ",
                       "measures": {"frames": f.get("frames"), "stop": f.get("stop"), "note": f.get("note")}}
                var["verdicts"] = self.variant_verdicts(card, var)
                card["variants"].append(var)
            self.finish_card(card)
        for f in files:
            if "/at_cap_" in (f.get("file") or "") or (f.get("file") or "").startswith("at_cap"):
                cid = f"prevfail-{Path(f['file']).stem}"
                card = {"id": cid, "language": f.get("language"), "section": "failure",
                        "category": "eos_pathology", "text": f.get("text") or None,
                        "target_text": f.get("text") or None, "reference_transcript": None,
                        "expected_ipa": f.get("ipa"), "ipa_route": None,
                        "frontend_id": "G1.0 preview.1",
                        "selection_note": "all at_cap files in preview.1 INDEX (EOS failures kept untrimmed)",
                        "source_zip": src.zip_path.name, "source_zip_sha256": src.sha256,
                        "protocol": f.get("weights"), "measures": {"frames": f.get("frames"), "stop": f.get("stop")},
                        "reference": None, "reference_note": "no human reference shipped for at_cap items in preview.1 (marked)",
                        "prompt": {"metadata_only": True, "note": "see source INDEX entry"},
                        "variants": []}
                role_v = self.audio_role(cid, "gen_atcap", src.read(prefix + f["file"]),
                                         ".flac", src.zip_path.name, prefix + f["file"], None,
                                         kind="generated")
                var = {"label": "at-cap render (EOS never fired)", "variant_id": "at_cap",
                       "checkpoint": f.get("weights") or "preview.1", "seed": 11, "hit_cap": True,
                       "qc": role_v["qc"], "audio": role_v["audio"],
                       "player_included": role_v["player_included"], "source": role_v["source"],
                       "used_ipa": f.get("ipa"), "recognised_ipa": None, "recognised_per": None,
                       "recognised_source": None, "calibrated": False,
                       "comparable": "non-comparable single render (pathology demonstration)",
                       "measures": {"frames": f.get("frames"), "stop": f.get("stop")}}
                var["verdicts"] = self.variant_verdicts(card, var)
                card["variants"].append(var)
                self.finish_card(card)

    # ---- adapter D: UPB Research Listening Pack v2 (Mixed23 vs UPB-23 era)
    def add_research_pack(self, src: ZipSource) -> None:
        P = "UPB_Research_Listening_Pack_v2/"
        doc = src.manifest(P + "manifest.json")
        backbone = doc.get("backbone") or {}

        def rvar(cid, label, vid, entry, ipa, hyp, per, cap, comparable, seed=11, ckpt=None):
            role_v = self.audio_role(cid, f"gen_{vid}", src.read(entry), ".wav",
                                     src.zip_path.name, entry, None, kind="generated")
            var = {"label": label, "variant_id": vid, "checkpoint": ckpt or label,
                   "seed": seed, "hit_cap": bool(cap), "qc": role_v["qc"],
                   "audio": role_v["audio"], "player_included": role_v["player_included"],
                   "source": role_v["source"], "used_ipa": ipa,
                   "recognised_ipa": hyp, "recognised_per": per,
                   "recognised_source": "research-v2 phone recogniser (calibration unrecorded)",
                   "calibrated": False, "comparable": comparable, "measures": {}}
            return var

        # A group: fixed sentences, Mixed23 vs UPB-23 paired
        by_id: dict[str, list[dict]] = defaultdict(list)
        for it in doc["items"]:
            if it["group"] == "A":
                by_id[it["id"]].append(it)
        for tid, items in sorted(by_id.items()):
            if tid in ("A_ha", "A_sw", "A_tr"):  # space reserved for relayed PT/AR/DE panels
                continue
            lang = items[0].get("language")
            cid = f"res-{tid}"
            card = {"id": cid, "language": lang,
                    "section": "acquisition" if lang in ("de", "es") else "lineage",
                    "category": items[0].get("kind") or "fixed_sentence",
                    "text": items[0].get("text"), "target_text": items[0].get("text"),
                    "reference_transcript": None, "expected_ipa": items[0].get("ipa"),
                    "ipa_route": None, "frontend_id": f"research-v2 (backbone {backbone.get('repo')}@{backbone.get('revision')})",
                    "contrast": None,
                    "selection_note": "research-v2 group A fixed sentence (all A texts)",
                    "source_zip": src.zip_path.name, "source_zip_sha256": src.sha256,
                    "protocol": "same text/IPA/voice/seed/settings; Mixed23 vs UPB-23 seed1",
                    "measures": {}, "reference": None,
                    "reference_note": "no human reference in research-v2 for group A (marked)",
                    "prompt": {"metadata_only": True,
                               "note": f"voice_reference: {items[0].get('voice_reference')} (corpus voice; metadata only)"},
                    "variants": []}
            for it in items:
                rec = it.get("recogniser_before") or {}
                var = rvar(cid, it.get("system") or it.get("variant"), it.get("variant"),
                           P + it["file"], it.get("ipa"), rec.get("hyp"), rec.get("per"),
                           it.get("hit_frame_limit"),
                           "paired: same text/IPA/voice/seed/settings; checkpoint differs",
                           seed=it.get("seed"),
                           ckpt=f"{it.get('system')} sha {it.get('encoder_sha256') or backbone.get('model_safetensors_sha256')}")
                var["measures"] = {"settings": it.get("settings"), "leak": rec.get("leak")}
                var["verdicts"] = self.variant_verdicts(card, var)
                card["variants"].append(var)
            self.finish_card(card)
        # B group: minimal pairs (one UPB-23 render per member)
        pairs = [("B1_voicing_k", "B1_voicing_g", "k|g voicing (it)"),
                 ("B2_nasal_n", "B2_nasal_nj", "n|ɲ nasal (es)"),
                 ("B3_fric_sh", "B3_fric_zh", "ʃ|ʒ fricative pair (fr)"),
                 ("B4_length_short", "B4_length_long", "singleton|geminate length (it)")]
        item_by_id = {it["id"]: it for it in doc["items"]}
        for a, b, cname in pairs:
            ia, ib = item_by_id.get(a), item_by_id.get(b)
            if not ia or not ib:
                continue
            cid = f"res-{a}+{b}"
            card = {"id": cid, "language": ia.get("language"), "section": "contrasts",
                    "category": "phonetic_contrast", "text": f"{ia.get('text')} / {ib.get('text')}",
                    "target_text": None, "reference_transcript": None,
                    "expected_ipa": f"{ia.get('ipa')} / {ib.get('ipa')}",
                    "ipa_route": None, "frontend_id": "research-v2",
                    "contrast": cname,
                    "selection_note": "research-v2 group B minimal pair (all B pairs)",
                    "source_zip": src.zip_path.name, "source_zip_sha256": src.sha256,
                    "protocol": "UPB-23 seed1; pair members differ only in the target segment",
                    "measures": {}, "reference": None,
                    "reference_note": "no human reference in research-v2 group B (marked)",
                    "prompt": {"metadata_only": True, "note": f"voice_reference: {ia.get('voice_reference')}"},
                    "variants": []}
            for it in (ia, ib):
                rec = it.get("recogniser_before") or {}
                var = rvar(cid, f"{it.get('text')} ({it['id']})", it["id"], P + it["file"],
                           it.get("ipa"), rec.get("hyp"), rec.get("per"), it.get("hit_frame_limit"),
                           "pair member: compare with its twin (same system/seed/settings)")
                var["verdicts"] = self.variant_verdicts(card, var)
                card["variants"].append(var)
            self.finish_card(card)
        # C group: holdout/compositional demos; C3 is a documented limitation -> FAILURE
        cgroups: dict[str, list[dict]] = defaultdict(list)
        for it in doc["items"]:
            if it["group"] == "C":
                cgroups[it["id"]].append(it)
        for tid, items in sorted(cgroups.items()):
            cid = f"res-{tid}"
            card = {"id": cid, "language": items[0].get("language"), "section": "compositional",
                    "category": items[0].get("kind"),
                    "text": items[0].get("text"), "target_text": items[0].get("text"),
                    "reference_transcript": None, "expected_ipa": items[0].get("ipa"),
                    "ipa_route": None, "frontend_id": "research-v2 holdout encoders (see variant labels)",
                    "contrast": None,
                    "selection_note": "research-v2 group C holdout demo (all C texts)",
                    "source_zip": src.zip_path.name, "source_zip_sha256": src.sha256,
                    "protocol": items[0].get("system"), "measures": {}, "reference": None,
                    "reference_note": "no human reference in research-v2 group C (marked)",
                    "prompt": {"metadata_only": True, "note": f"voice_reference: {items[0].get('voice_reference')}"},
                    "variants": []}
            for it in items:
                rec = it.get("recogniser_before") or {}
                var = rvar(cid, it.get("system") or it.get("variant"), it.get("variant"),
                           P + it["file"], it.get("ipa"), rec.get("hyp"), rec.get("per"),
                           it.get("hit_frame_limit"),
                           "paired within card (same text/voice/seed)" if len(items) > 1 else "single render (non-comparable)")
                if tid.startswith("C3"):
                    var["preset_failure"] = "documented limitation: retroflex lateral outside backbone inventory"
                var["verdicts"] = self.variant_verdicts(card, var)
                card["variants"].append(var)
            self.finish_card(card)
        self._research_extras(src, P)

    def _research_extras(self, src: ZipSource, P: str) -> None:
        # isolated words (de/es/fr) — SHORT_SAFE s11, Mixed23 vs UPB
        words = json.loads(src.zf.read(P + "audio_extra/words_ours.json").decode())
        scores = json.loads(src.zf.read(P + "audio_extra/scores.json").decode())
        by_id: dict[str, list[dict]] = defaultdict(list)
        for w in words:
            if w["language"] in ("de", "es", "fr"):
                by_id[w["id"]].append(w)
        for wid, items in sorted(by_id.items()):
            cid = f"resW-{wid}"
            card = {"id": cid, "language": items[0]["language"], "section": "acquisition",
                    "category": "isolated_word", "text": items[0].get("word"),
                    "target_text": items[0].get("word"), "reference_transcript": None,
                    "expected_ipa": items[0].get("ipa"), "ipa_route": items[0].get("ipa_source"),
                    "frontend_id": "research-v2 SHORT_SAFE (cfg3, min_frames_before_eos=6)",
                    "contrast": None,
                    "selection_note": "research-v2 isolated word (all de/es/fr words)",
                    "source_zip": src.zip_path.name, "source_zip_sha256": src.sha256,
                    "protocol": "SHORT_SAFE settings, seed 11; Mixed23 vs UPB paired; no embedded human word wav (scores.json real PER in measures)",
                    "measures": {"real_recogniser": (scores.get("real") or {}).get(wid)},
                    "reference": None,
                    "reference_note": "human word recording not embedded in research-v2 (PER reference in measures; marked)",
                    "prompt": {"metadata_only": True, "note": f"voice: {items[0].get('voice')} (corpus voice; metadata only)"},
                    "variants": []}
            for it in items:
                var = self._rvar2(src, cid, it.get("variant"), P + "audio_extra/" + it["file"],
                                  it.get("ipa"), it.get("hyp"), it.get("per"), it.get("cap"),
                                  "paired: same word/voice/seed/settings; checkpoint differs")
                var["verdicts"] = self.variant_verdicts(card, var)
                card["variants"].append(var)
            self.finish_card(card)
        # held-out corpus sentences X (with real references)
        extra = json.loads(src.zf.read(P + "audio_extra/extra.json").decode())
        doc = src.manifest(P + "manifest.json")
        xtext = {i["id"]: i for i in (doc.get("extra_sentences") or {}).get("items", [])}
        by_x: dict[str, list[dict]] = defaultdict(list)
        for e in extra:
            by_x[e["id"]].append(e)
        for xid, items in sorted(by_x.items()):
            if xid in ("X_ko_1", "X_rw_1", "X_zu_1"):  # space reserved for relayed panels
                continue
            cid = f"resX-{xid}"
            lang = items[0]["language"]
            lic = licence_for(xid, items[0].get("source_row") or "", lang)
            card = {"id": cid, "language": lang, "section": "compositional",
                    "category": "heldout_sentence",
                    "text": (xtext.get(xid) or {}).get("text"),
                    "target_text": (xtext.get(xid) or {}).get("text"),
                    "reference_transcript": (xtext.get(xid) or {}).get("text"),
                    "expected_ipa": items[0].get("ipa"), "ipa_route": None,
                    "frontend_id": "research-v2 SHORT_SAFE",
                    "contrast": None,
                    "selection_note": "research-v2 held-out corpus sentence X (all X ids; unselected in source)",
                    "source_zip": src.zip_path.name, "source_zip_sha256": src.sha256,
                    "protocol": "SHORT_SAFE seed 11; Mixed23 vs UPB paired; human reference embedded",
                    "measures": {}, "reference": None,
                    "prompt": {"metadata_only": True,
                               "note": f"voice_row: {items[0].get('voice_row')} (corpus voice; metadata only)"},
                    "variants": []}
            real_entry = P + f"audio_extra/real/{xid}__real.wav"
            if real_entry in src.entries():
                role = self.audio_role(cid, "reference", src.read(real_entry), ".wav",
                                       src.zip_path.name, real_entry, None, licence=lic, kind="reference")
                role["licence"] = lic
                card["reference"] = role
                card["reference_note"] = (f"licence {lic.get('license') or 'UNVERIFIED'} ({lic.get('basis')}); "
                                          f"source_row {items[0].get('source_row')}")
            else:
                card["reference_note"] = "no embedded real wav for this X id in research-v2 (marked)"
            for it in items:
                var = self._rvar2(src, cid, it.get("variant"), P + "audio_extra/" + it["file"],
                                  it.get("ipa"), it.get("hyp"), it.get("per"), it.get("cap"),
                                  "paired: same sentence/voice/seed/settings; checkpoint differs")
                var["measures"] = {"leak": it.get("leak"), "empty": it.get("empty")}
                var["verdicts"] = self.variant_verdicts(card, var)
                card["variants"].append(var)
            self.finish_card(card)

    def _rvar2(self, src, cid, vid, entry, ipa, hyp, per, cap, comparable):
        role_v = self.audio_role(cid, f"gen_{vid}", src.read(entry), ".wav",
                                 src.zip_path.name, entry, None, kind="generated")
        return {"label": vid, "variant_id": vid, "checkpoint": vid, "seed": 11,
                "hit_cap": bool(cap), "qc": role_v["qc"], "audio": role_v["audio"],
                "player_included": role_v["player_included"], "source": role_v["source"],
                "used_ipa": ipa, "recognised_ipa": hyp, "recognised_per": per,
                "recognised_source": "research-v2 phone recogniser (calibration unrecorded)",
                "calibrated": False, "comparable": comparable, "measures": {}}

    # ---- adapter E: coordinator-relayed worker audio (audio_inbox/*.jsonl)
    def add_inbox(self, inbox: Path) -> int:
        n = 0
        for jf in sorted(inbox.glob("*.jsonl")):
            if jf.name == "s62_eval_manifest.jsonl":
                continue  # §62 panel manifest: consumed via gen panels (adapter F); identical item set verified
            rows = [json.loads(l) for l in jf.read_text(encoding="utf-8").splitlines() if l.strip()]
            by_item: dict[str, list[dict]] = defaultdict(list)
            for r in rows:
                by_item[str(r.get("item_id") or Path(str(r.get("file", "x"))).stem)].append(r)
            for item_id, rs in sorted(by_item.items()):
                cid = f"inbox-{item_id}"
                r0 = rs[0]
                lang = r0.get("language") or ""
                lic = licence_for(item_id, str(r0.get("reference_file") or ""), lang)
                card = {"id": cid, "language": lang, "section": "acquisition",
                        "category": r0.get("category") or "worker_relay",
                        "text": r0.get("text"), "target_text": r0.get("text"),
                        "reference_transcript": r0.get("text"),
                        "expected_ipa": r0.get("expected_ipa"), "ipa_route": r0.get("ipa_route"),
                        "frontend_id": r0.get("frontend_id"),
                        "contrast": r0.get("contrast"),
                        "selection_note": f"coordinator relay {jf.name} (NEEDS.md P0/P1)",
                        "source_zip": jf.name, "source_zip_sha256": lg.sha256(jf),
                        "protocol": r0.get("protocol"), "measures": {},
                        "reference": None, "reference_note": "no reference_file in relay row (marked)",
                        "prompt": {"metadata_only": True,
                                   "note": f"prompt_id {r0.get('prompt_id')}; prompt_text {r0.get('prompt_text')}; prompt_ipa {r0.get('prompt_ipa')} (provenance from relay; no player)"},
                        "variants": []}
                reff = r0.get("reference_file")
                if reff and (inbox / reff).is_file():
                    raw = (inbox / reff).read_bytes()
                    role = self.audio_role(cid, "reference", raw, Path(reff).suffix,
                                           jf.name, reff, None, licence=lic, kind="reference")
                    role["licence"] = lic
                    card["reference"] = role
                    card["reference_note"] = f"licence {lic.get('license') or 'UNVERIFIED'} ({lic.get('basis')})"
                for r in rs:
                    f = inbox / str(r.get("file", ""))
                    if f.is_file():
                        role_v = self.audio_role(cid, f"gen_{slug(str(r.get('checkpoint') or 'v'))}",
                                                 f.read_bytes(), f.suffix, jf.name,
                                                 str(r.get("file")), None, kind="generated")
                        var = {"label": str(r.get("checkpoint") or r.get("file")),
                               "variant_id": str(r.get("checkpoint") or "v"),
                               "checkpoint": r.get("checkpoint"), "seed": r.get("seed"),
                               "hit_cap": bool(r.get("hit_cap")), "qc": role_v["qc"],
                               "audio": role_v["audio"], "player_included": role_v["player_included"],
                               "source": role_v["source"], "used_ipa": r.get("used_ipa"),
                               "recognised_ipa": r.get("recognised_ipa"),
                               "recognised_per": r.get("recognised_per"),
                               "recognised_source": r.get("recognised_source"),
                               "calibrated": bool(r.get("calibrated")),
                               "comparable": r.get("comparable") or "non-comparable unless relay states otherwise",
                               "measures": {"cfg": r.get("cfg"), "temperature": r.get("temperature"),
                                            "max_frames": r.get("max_frames"), "step": r.get("checkpoint_step")}}
                    else:
                        var = {"label": str(r.get("checkpoint") or r.get("file")), "variant_id": "missing",
                               "checkpoint": r.get("checkpoint"), "seed": r.get("seed"), "hit_cap": bool(r.get("hit_cap")),
                               "qc": {"verdict": "FAIL", "reasons": ["missing_file"]}, "audio": None,
                               "player_included": False, "source": {"zip": jf.name, "entry": str(r.get("file"))},
                               "used_ipa": r.get("used_ipa"), "recognised_ipa": r.get("recognised_ipa"),
                               "recognised_per": r.get("recognised_per"), "recognised_source": r.get("recognised_source"),
                               "calibrated": bool(r.get("calibrated")),
                               "comparable": r.get("comparable") or "non-comparable", "measures": {}}
                    var["verdicts"] = self.variant_verdicts(card, var)
                    card["variants"].append(var)
                self.finish_card(card)
                n += 1
        return n

    # ---- adapter F: relayed worker gen panels (nested eval_manifest layout)
    CKPT_LABELS = {
        "SEQ62PARENT23-EMA": "TRIM25P-S23 parent @500 (step-4 parent)",
        "SEQ62D3A23-EMA": "D3a-3000-natural S23 @3000",
        "SEQ62D3B23R1-EMA": "D3b-3000-PTcontext S23 @3000 (§62 R1 cell)",
        "SEQ62B3B23R1-EMA": "B3b S23 @2000 (§62 R1 cell)",
        "SEQ62PARENT11-EMA": "TRIM25P-S11 parent @500 (seed11 parent, §62)",
        "SEQ62R1_11-EMA": "R1 seed11 replica (§62 cell; step from results.json)",
        "SEQSTEP5B3AR-S23AR-EMA": "B3b S23 @2000",
        "SEQSTEP5D3AAR-S23AR3K-EMA": "D3a-3000-natural S23 @3000",
        "SEQSTEP5D3BAR-S23R1AR3K-EMA": "D3b-3000-PTcontext S23 @3000",
        "SEQSTEP5R1AR-S11AR-EMA": "R1 seed11 @2000 (B3 recipe replica)",
        "SEQSTEP5B3AR-S23PT-EMA": "B3b S23 @2000",
        "SEQSTEP5D3AAR-S23PT3K-EMA": "D3a-3000-natural S23 @3000",
        "SEQSTEP5D3BAR-S23R1PT3K-EMA": "D3b-3000-PTcontext S23 @3000",
        "SEQSTEP5D3AAR-S23DE3K-EMA": "D3a cumulative @3000 (DE retention)",
        "SEQSTEP5D3BAR-S23R1DE3K-EMA": "D3b cumulative @3000 (DE retention)",
        "SEQSTEP5D3AAR-S23ES3K-EMA": "D3a cumulative @3000 (ES retention)",
        "SEQSTEP5D3BAR-S23R1ES3K-EMA": "D3b cumulative @3000 (ES retention)",
    }
    REF_LICENCE_NOTE = {
        "ar": "CV17-ar CC0-1.0 (documented 2026-12-19); ref wav relayed in refs/ when present",
        "de": "MLS CC BY 4.0 (20261216 audit); ref wav relayed in refs/ when present",
        "es": "MLS CC BY 4.0 (20261216 audit); ref wav relayed in refs/ when present",
        "pt": "recipe_eu pt (licence not recorded in relay); refs deliberately NOT relayed — marked missing",
    }
    REF_LICENCE = {
        "ar": {"license": "CC0-1.0", "dataset": "Common Voice CV17-ar",
               "basis": "CC0-1.0 documented 2026-12-19 (FINDINGS); wav relayed in audio_inbox/refs/"},
        "de": {"license": "CC BY 4.0", "dataset": "MLS de",
               "basis": "20261216 rights audit; wav relayed in audio_inbox/refs/"},
        "es": {"license": "CC BY 4.0", "dataset": "MLS es",
               "basis": "20261216 rights audit; wav relayed in audio_inbox/refs/"},
    }

    def _gen_panel(self, inbox: Path, dirname: str) -> dict | None:
        hits = [p for p in inbox.rglob("eval_manifest.jsonl")
                if p.parent.parent.name == dirname]
        if not hits:
            return None
        gd = sorted(hits)[0].parent
        rows = {}
        for l in (gd / "eval_manifest.jsonl").read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                rows[str(r["filename"])] = r
        res = json.loads((gd / "results.json").read_text(encoding="utf-8"))
        recs = {str(r["filename"]): r for r in res.get("records", [])}
        return {"dir": gd, "rows": rows, "records": recs, "results": res,
                "label": self.CKPT_LABELS.get(dirname, dirname),
                "step": res.get("checkpoint_step"), "config": res.get("effective_config") or {}}

    def add_worker_panels(self, inbox: Path) -> int:
        def hkey(fn: str) -> str:
            return hashlib.sha256(f"{SEED}\x00{fn}".encode()).hexdigest()

        def pick(rows: dict, pred, n: int, exclude: set) -> list[str]:
            cands = sorted((fn for fn, r in rows.items() if pred(r) and fn not in exclude), key=hkey)
            return cands[:n]

        def mkcard(cid, lang, section, category, row, panels, contrast, note, preset=None):
            ipa = row.get("ipa") or ""
            card = {"id": cid, "language": lang, "section": section, "category": category,
                    "text": None, "target_text": None, "reference_transcript": None,
                    "expected_ipa": ipa, "ipa_route": "worker eval manifest IPA (used_ipa = manifest ipa)",
                    "frontend_id": "worker native eval (upb-native-eval/2, upb_true_cfg2)",
                    "contrast": contrast,
                    "selection_note": note,
                    "source_zip": str(panels[0]["dir"].relative_to(inbox)),
                    "source_zip_sha256": lg.sha256(panels[0]["dir"] / "results.json"),
                    "protocol": "free-running native eval; cfg/temp/seed from results.effective_config per variant",
                    "measures": {"reference_duration_s": row.get("duration"),
                                 "reference_worker_file": Path(str(row.get("audio", ""))).name,
                                 "speaker": row.get("speaker"), "split": row.get("split") if isinstance(row.get("split"), str) else "eval"},
                    "reference": None,
                    "reference_note": ("human reference: see relay match below (worker pool file above); "
                                       + self.REF_LICENCE_NOTE.get(lang, "licence unrecorded in relay")),
                    "prompt": {"metadata_only": True,
                               "note": (f"prompt {Path(str(row.get('prompt_audio', ''))).name} "
                                        f"policy={row.get('prompt_policy')} speaker={row.get('speaker')}"
                                        + (f" prompt_ipa={row.get('prompt_ipa')}" if row.get("prompt_ipa") else "")
                                        + " (corpus prompt; metadata only, no player)")},
                    "variants": []}
            # human reference from relay refs/ (basename match; never invented)
            refs_dir = inbox / "refs"
            stem = re.sub(r"^(ar|de|es|pt)__", "", str(row.get("filename") or ""))
            cands = [Path(str(row.get("audio") or "")).name,
                     f"{row.get('filename')}.wav", f"{row.get('filename')}.flac",
                     f"{stem}.wav", f"{stem}.flac"]
            ref_path = next((refs_dir / c for c in cands if c and (refs_dir / c).is_file()), None)
            if ref_path is not None and lang in self.REF_LICENCE:
                lic = self.REF_LICENCE[lang]
                role = self.audio_role(cid, "reference", ref_path.read_bytes(), ref_path.suffix,
                                       "audio_inbox/refs", f"refs/{ref_path.name}", None,
                                       licence=lic, kind="reference")
                role["licence"] = lic
                card["reference"] = role
                card["measures"]["reference_relay_file"] = f"refs/{ref_path.name}"
                card["reference_note"] = (f"human reference relayed (refs/{ref_path.name}); "
                                          f"licence {lic['license']} ({lic['basis']})")
            elif ref_path is not None:
                card["measures"]["reference_relay_file"] = f"refs/{ref_path.name}"
                card["reference_note"] = (f"ref wav present (refs/{ref_path.name}) but licence unrecorded "
                                          "for this language — player withheld (fail closed)")
            else:
                card["reference_note"] = ("no relayed reference wav (basename absent from refs/; "
                                          "worker pool file in measures); "
                                          + self.REF_LICENCE_NOTE.get(lang, "licence unrecorded in relay"))
            cfg = panels[0]["config"]
            for p in panels:
                rec = p["records"].get(str(row["filename"])) or {}
                wav_rel = rec.get("wav_file") or f"wav/upb_true_cfg2__{row['filename']}__s11.wav"
                wav = p["dir"] / wav_rel
                rel_src = str(wav.relative_to(inbox)) if wav.is_relative_to(inbox) else wav_rel
                if wav.is_file():
                    role_v = self.audio_role(cid, f"gen_{slug(p['label'])}", wav.read_bytes(), ".wav",
                                             str(p["dir"].relative_to(inbox)), rel_src, None,
                                             kind="generated")
                    var = {"label": p["label"], "variant_id": slug(p["label"]),
                           "checkpoint": f"{p['label']} (dir {p['dir'].parent.name}, step {p.get('step')})",
                           "seed": (rec.get("seed") or (p["config"].get("seeds") or [11])[0]),
                           "hit_cap": bool(rec.get("hit_max_frames")),
                           "qc": role_v["qc"], "audio": role_v["audio"],
                           "player_included": role_v["player_included"], "source": role_v["source"],
                           "used_ipa": ipa, "recognised_ipa": None, "recognised_per": None,
                           "recognised_source": None, "calibrated": False,
                           "comparable": ("paired: same eval item/prompt/seed/config across checkpoints "
                                          "(manifest filename sets verified in builder)")
                           if len(panels) > 1 else "single render (non-comparable)",
                           "measures": {"frames": rec.get("frames"), "duration_s": rec.get("duration_s"),
                                        "duration_ratio": rec.get("duration_ratio"),
                                        "cfg": p["config"].get("cfg"), "temp": p["config"].get("temp"),
                                        "max_frames": p["config"].get("max_frames")}}
                else:
                    var = {"label": p["label"], "variant_id": slug(p["label"]),
                           "checkpoint": p["label"], "seed": 11, "hit_cap": bool(rec.get("hit_max_frames")),
                           "qc": {"verdict": "FAIL", "reasons": ["missing_file"]}, "audio": None,
                           "player_included": False,
                           "source": {"zip": str(p["dir"].relative_to(inbox)), "entry": rel_src},
                           "used_ipa": ipa, "recognised_ipa": None, "recognised_per": None,
                           "recognised_source": None, "calibrated": False,
                           "comparable": "paired panel member (file missing in relay)",
                           "measures": {"duration_ratio": rec.get("duration_ratio")}}
                if preset and preset(var, rec):
                    var["preset_failure"] = preset(var, rec)
                var["verdicts"] = self.variant_verdicts(card, var)
                card["variants"].append(var)
            self.finish_card(card)
            return card

        n = 0
        used: set[str] = set()
        # --- AR §62 seed23 lineage: parent/B3b@2000/D3a@3000/D3b@3000, q|k and ʕ|ħ
        s62_23 = [self._gen_panel(inbox, d) for d in
                  ("SEQ62PARENT23-EMA", "SEQ62B3B23R1-EMA", "SEQ62D3A23-EMA", "SEQ62D3B23R1-EMA")]
        s62_23 = [p for p in s62_23 if p]
        if len(s62_23) == 4 and len({frozenset(p["rows"]) for p in s62_23}) == 1:
            rows = s62_23[0]["rows"]
            for fn in pick(rows, lambda r: "q" in (r.get("ipa") or "") and "ʕ" not in (r.get("ipa") or ""), 4, used):
                used.add(fn)
                mkcard(f"ar62-q-{fn}", "ar", "acquisition", "q_k_contrast", rows[fn],
                       s62_23, "q|k (uvular vs velar stop; parent→B3b@2000→D3a/D3b@3000)",
                       "§62 panel (4 cells, identical 150-item sets verified): hash-order first 4 q-items without ʕ (seed 20261221)")
                n += 1
            for fn in pick(rows, lambda r: "ʕ" in (r.get("ipa") or ""), 3, used):
                used.add(fn)
                mkcard(f"ar62-aa-{fn}", "ar", "acquisition", "pharyngeal_contrast", rows[fn],
                       s62_23, "ʕ|ħ (pharyngeal contrast retained through AR training)",
                       "§62 panel (4 cells, identical sets verified): hash-order first 3 ʕ-items")
                n += 1
        # --- AR §62 seed11 lineage: parent vs R1 replica (paired only if sets match)
        s62_11 = [self._gen_panel(inbox, d) for d in ("SEQ62PARENT11-EMA", "SEQ62R1_11-EMA")]
        s62_11 = [p for p in s62_11 if p]
        if len(s62_11) == 2 and len({frozenset(p["rows"]) for p in s62_11}) == 1:
            rows = s62_11[0]["rows"]
            for fn in pick(rows, lambda r: "q" in (r.get("ipa") or "") and "ʕ" not in (r.get("ipa") or ""), 2, used):
                used.add(fn)
                mkcard(f"ar62s11-q-{fn}", "ar", "acquisition", "q_k_contrast_seed11", rows[fn],
                       s62_11, "q|k seed11 lineage (parent vs R1 replica; step per variant record)",
                       "§62 seed11 cells (identical sets verified): hash-order first 2 fresh q-items without ʕ")
                n += 1
            for fn in pick(rows, lambda r: "ʕ" in (r.get("ipa") or ""), 1, used):
                used.add(fn)
                mkcard(f"ar62s11-aa-{fn}", "ar", "acquisition", "pharyngeal_contrast_seed11", rows[fn],
                       s62_11, "ʕ|ħ seed11 lineage (parent vs R1 replica)",
                       "§62 seed11 cells: hash-order first fresh ʕ-item")
                n += 1
        # --- AR preserve dose curve (4 checkpoints, same 60 items)
        ar_panels = [self._gen_panel(inbox, d) for d in
                     ("SEQSTEP5B3AR-S23AR-EMA", "SEQSTEP5D3AAR-S23AR3K-EMA",
                      "SEQSTEP5D3BAR-S23R1AR3K-EMA", "SEQSTEP5R1AR-S11AR-EMA")]
        ar_panels = [p for p in ar_panels if p]
        if len(ar_panels) == 4 and len({frozenset(p["rows"]) for p in ar_panels}) == 1:
            rows = ar_panels[0]["rows"]
            dose_used: set[str] = set()
            for tag, pred in (("q", lambda r: "q" in (r.get("ipa") or "")),
                              ("aa", lambda r: "ʕ" in (r.get("ipa") or ""))):
                for fn in pick(rows, pred, 1, dose_used):
                    dose_used.add(fn)
                    mkcard(f"ar-dose-{tag}-{fn}", "ar", "acquisition", "dose_curve", rows[fn],
                           ar_panels, "q dose curve 2000→3000 (B3b/D3a/D3b/R1s11)"
                           if tag == "q" else "ʕ retained across dose checkpoints",
                           "AR preserve panel (same 60 items × 4 checkpoints): hash-order first item per contrast")
                    n += 1
        # --- PT: nasalization/retention (3 checkpoints) + premature stops
        pt_panels = [self._gen_panel(inbox, d) for d in
                     ("SEQSTEP5B3AR-S23PT-EMA", "SEQSTEP5D3AAR-S23PT3K-EMA",
                      "SEQSTEP5D3BAR-S23R1PT3K-EMA")]
        pt_panels = [p for p in pt_panels if p]
        if len(pt_panels) == 3 and len({frozenset(p["rows"]) for p in pt_panels}) == 1:
            rows = pt_panels[0]["rows"]
            pt_used: set[str] = set()
            for fn in pick(rows, lambda r: any(ch in (r.get("ipa") or "") for ch in "ãẽĩõũɐ̃"), 3, pt_used):
                pt_used.add(fn)
                mkcard(f"pt-nasal-{fn}", "pt", "acquisition", "nasalization_retention", rows[fn],
                       pt_panels, "nasal vowel (ã/ẽ/ĩ/õ/ũ/ɐ̃) retention through AR training",
                       "PT preserve panel: hash-order first 3 nasal-IPA items (B3b@2000/D3a@3000/D3b@3000 paired)")
                n += 1
            d3a = pt_panels[1]
            early = sorted(
                ((rec.get("duration_ratio") or 9.9, fn) for fn, rec in d3a["records"].items()
                 if (rec.get("duration_ratio") or 9.9) < 0.55 and fn not in pt_used))
            for _ratio, fn in early[:2]:
                pt_used.add(fn)

                def preset(var, rec, _r=_ratio):
                    rr = rec.get("duration_ratio")
                    if rr is not None and float(rr) < 0.55:
                        return (f"premature-stop candidate: recorded duration_ratio {rr:.3f} < 0.55 "
                                "(generation record vs reference duration; not EOS ground truth)")
                    return None

                mkcard(f"pt-early-{fn}", "pt", "acquisition", "premature_stop", rows[fn],
                       pt_panels, "premature-stop case (PT early-stop pathology)",
                       "PT preserve panel: two lowest D3a duration_ratio items < 0.55 (deterministic rule)",
                       preset=preset)
                n += 1
        # --- DE retention incl. ç items; ES retention anchors
        for lang, dirs, tag in (("de", ("SEQSTEP5D3AAR-S23DE3K-EMA", "SEQSTEP5D3BAR-S23R1DE3K-EMA"), "de"),
                                ("es", ("SEQSTEP5D3AAR-S23ES3K-EMA", "SEQSTEP5D3BAR-S23R1ES3K-EMA"), "es")):
            panels = [self._gen_panel(inbox, d) for d in dirs]
            panels = [p for p in panels if p]
            if len(panels) == 2 and len({frozenset(p["rows"]) for p in panels}) == 1:
                rows = panels[0]["rows"]
                if lang == "de":
                    chosen = pick(rows, lambda r: "ç" in (r.get("ipa") or ""), 2, set())
                    for fn in chosen:
                        mkcard(f"de-ret-{fn}", "de", "acquisition", "ç_retention", rows[fn], panels,
                               "ç (acquired consonant) retained through AR training; target IPA contains ç",
                               "DE preserve panel: hash-order first 2 ç-IPA items (D3a/D3b cumulative paired)")
                        n += 1
                    for fn in pick(rows, lambda r: "x" in (r.get("ipa") or "") and "ç" not in (r.get("ipa") or ""), 1, set(chosen)):
                        mkcard(f"de-retx-{fn}", "de", "acquisition", "x_control", rows[fn], panels,
                               "x control item (no ç in target IPA; separate item, non-paired vs ç cards)",
                               "DE preserve panel: hash-order first x-without-ç item")
                        n += 1
                else:
                    for fn in pick(rows, lambda r: True, 2, set()):
                        mkcard(f"es-ret-{fn}", "es", "acquisition", "retention_anchor", rows[fn], panels,
                               None, "ES preserve panel: hash-order first 2 items (D3a/D3b cumulative paired)")
                        n += 1
        return n


SECTIONS = [
    ("acquisition", "Acquisition & retention — DE / ES (local) + PT / AR (relay)"),
    ("contrasts", "Phonetic contrasts"),
    ("compositional", "Compositional generalization & held-out sentences"),
    ("prosody", "Prosody & duration"),
    ("eos", "EOS stability (incl. prompt interventions)"),
    ("lineage", "Checkpoint lineage & voice transfer (paired)"),
    ("failure", "FAILURE — regressions, EOS pathology, limits (never hidden)"),
]


def qc_brief(qc: dict | None) -> str:
    if not qc:
        return "no audio"
    bits = []
    if qc.get("duration_s") is not None:
        bits.append(f"{qc['duration_s']}s")
    if qc.get("rms_dbfs") is not None:
        bits.append(f"RMS {qc['rms_dbfs']} dBFS")
    if qc.get("peak_dbfs") is not None:
        bits.append(f"peak {qc['peak_dbfs']} dBFS")
    if qc.get("clip_rate"):
        bits.append(f"clip {qc['clip_rate']}")
    if qc.get("lead_s_est") is not None or qc.get("trail_s_est") is not None:
        bits.append(f"lead {qc.get('lead_s_est')}s / trail {qc.get('trail_s_est')}s (energy est.)")
    return " · ".join(bits) or qc.get("verdict", "")


def player_html(label: str, audio: dict | None, note: str, *, blind_label: str) -> str:
    if audio:
        extra = ""
        if audio.get("normalised"):
            extra = " (loudness-normalised copy; raw retained)"
        elif audio.get("converted_wav"):
            extra = " (WAV playback conversion; raw retained)"
        return (f'<div class="pl"><span class="plabel" data-blind="{esc(blind_label)}">{esc(label)}</span>{esc(extra)}'
                f'<audio controls preload="none" src="{esc(audio["player"])}"></audio></div>')
    return f'<div class="pl"><span class="plabel" data-blind="{esc(blind_label)}">{esc(label)}</span><span class="muted">{esc(note)}</span></div>'


def card_html(c: dict) -> str:
    lang = c.get("language") or "?"
    ckpts = " ".join(str(v.get("checkpoint") or "") for v in c["variants"]).lower()
    quals = set()
    for v in c["variants"]:
        quals.add(str((v.get("qc") or {}).get("verdict") or "MISSING"))
        quals.add(str(((v.get("verdicts") or {}).get("tts_completion") or {}).get("verdict") or "INCONCLUSIVE"))
    if (c.get("reference") or {}).get("qc"):
        quals.add(str(c["reference"]["qc"].get("verdict")))
    badges = "".join(f'<span class="badge {esc(q)}">{esc(q)}</span>' for q in sorted(quals))
    fail_badge = '<span class="badge FAIL">FAILURE</span>' if c.get("has_failure_variant") else ""
    ref = c.get("reference") or {}
    ref_html = player_html("Human reference", ref.get("audio"),
                           "no playable verified reference — " + (c.get("reference_note") or ""),
                           blind_label="Reference")
    var_html = ""
    for i, v in enumerate(c["variants"], 1):
        fb = ('<span class="badge FAIL">failure: ' + esc("; ".join(v.get("failure_reasons") or [])) + "</span>"
              if v.get("is_failure") else "")
        cap = '<span class="badge FAIL">frame cap</span>' if v.get("hit_cap") else ""
        per = (f'<br><span class="muted">recognised IPA</span> <code>{esc(v.get("recognised_ipa"))}</code>'
               f' · PER {esc(v.get("recognised_per"))} ({esc(v.get("recognised_source") or "")})'
               if v.get("recognised_ipa") or v.get("recognised_per") is not None else "")
        var_html += (
            f'<div class="var"><span class="vlabel" data-blind="Variant {i}">{esc(v.get("label"))}</span>{fb}{cap}'
            f'<span class="muted" data-metrics> checkpoint {esc(v.get("checkpoint"))} · seed {esc(v.get("seed"))}'
            f' · {esc(v.get("comparable") or "")}</span>'
            + player_html(v.get("label") or f"Variant {i}", v.get("audio"),
                          "no playable audio (QC/decoding — see manifest)", blind_label=f"Variant {i}")
            + f'<div class="metrics" data-metrics>{esc(qc_brief(v.get("qc")))}{per}</div></div>')
    prompt = c.get("prompt") or {}
    prompt_html = ""
    if prompt.get("note") or prompt.get("audio"):
        pa = ""
        if prompt.get("audio"):
            pa = f'<audio controls preload="none" src="{esc(prompt["audio"]["player"])}"></audio>'
        prompt_html = f'<p class="muted" data-metrics>voice prompt: {esc(prompt.get("note"))}{pa}</p>'
    txt = esc(c.get("text") or "(text not recorded in source manifest)")
    exp = esc(c.get("expected_ipa") or "—")
    route = " · ".join(str(x) for x in (c.get("ipa_route"), c.get("frontend_id")) if x) or "route not recorded"
    contrast = f'<br><span class="muted">target contrast: {esc(c["contrast"])}</span>' if c.get("contrast") else ""
    proto = f'<br><span class="muted">protocol: {esc(c["protocol"])}</span>' if c.get("protocol") else ""
    fnote = f'<p class="failnote">{esc(c.get("failure_note"))}</p>' if c.get("failure_note") else ""
    return (f'<article class="card" data-lang="{esc(lang)}" data-section="{esc(c.get("section"))}" '
            f'data-ckpt="{esc(ckpts)}" data-qual="{" ".join(esc(q) for q in quals)}">'
            f'<h3><span class="lang">{esc(lang.upper())}</span> <code>{esc(c["id"])}</code>{fail_badge}{badges}</h3>'
            f'<p class="txt">{txt}</p>'
            f'<p class="ipa"><span class="muted">expected IPA</span> <code>{esc(exp)}</code>{contrast}'
            f'<br><span class="muted">{esc(route)}</span>{proto}</p>'
            f'{fnote}<div class="ref">{ref_html}<div class="metrics" data-metrics>{esc(qc_brief(ref.get("qc")))}'
            f' · {esc(c.get("reference_note") or "")}</div></div>'
            f'{var_html}{prompt_html}'
            f'<p class="muted" data-metrics>selection: {esc(c.get("selection_note") or "")} · source {esc(c.get("source_zip"))}</p>'
            f'</article>')


def render_html(cards: list[dict], inbox_cards: int, qc_label: str) -> str:
    langs = sorted({str(c.get("language")) for c in cards if c.get("language")})
    ckpts = sorted({str(v.get("checkpoint")) for c in cards for v in c["variants"] if v.get("checkpoint")})
    by_sec: dict[str, list[dict]] = defaultdict(list)
    for c in cards:
        by_sec[c["section"]].append(c)
    secs = ""
    for key, title in SECTIONS:
        sub = by_sec.get(key, [])
        # sort: language then id (deterministic)
        sub = sorted(sub, key=lambda c: (str(c.get("language")), c["id"]))
        if not sub and not (key == "acquisition" and inbox_cards == 0):
            continue
        secs += f'<section id="sec-{key}"><h2>{esc(title)} <span class="muted">({len(sub)})</span></h2>'
        if key == "acquisition" and inbox_cards == 0:
            secs += (f'<p class="notice">Portuguese nasalization/retention/premature-stop and Arabic '
                     f'q|k + ʕ|ħ parent-vs-3000-step audio is relayed from the workers — see '
                     f'<code>NEEDS.md</code> in this pack (exact dirs). This notice is replaced by real '
                     f'cards on rebuild after relay into <code>audio_inbox/</code>. German/Spanish '
                     f'acquisition below is verified local audio.</p>')
        secs += "".join(card_html(c) for c in sub)
        secs += "</section>"
    lang_opts = '<option value="">all languages</option>' + "".join(
        f'<option value="{esc(x)}">{esc(x)}</option>' for x in langs)
    ckpt_opts = '<option value="">all checkpoints</option>' + "".join(
        f'<option value="{esc(x.lower())}">{esc(x[:60])}</option>' for x in ckpts)
    nav = "".join(f'<a href="#sec-{k}">{esc(t.split(" — ")[0])}</a> ' for k, t in SECTIONS)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>UPB Listening Gallery v3</title><style>
body{{font-family:system-ui,-apple-system,sans-serif;margin:0 auto;max-width:900px;padding:.8rem;background:#0b1220;color:#e5e7eb;line-height:1.42}}
h1{{font-size:1.35rem}}h2{{margin-top:1.4rem;font-size:1.05rem}}h3{{font-size:.95rem;margin:.2rem 0 .4rem}}
.card{{border:1px solid #334155;border-radius:10px;padding:.7rem .8rem;margin:.6rem 0;background:#111c30}}
.card audio{{width:100%;height:38px}}.pl{{margin:.35rem 0}}.plabel,.vlabel{{display:block;font-weight:600;font-size:.88rem;color:#cbd5e1}}
.lang{{background:#1d4ed8;color:#fff;border-radius:4px;padding:.05rem .4rem;font-size:.8rem}}
.badge{{display:inline-block;border-radius:4px;padding:0 .4rem;font-size:.7rem;color:#fff;background:#64748b;margin-left:.3rem}}
.badge.PASS{{background:#15803d}}.badge.WARN{{background:#b45309}}.badge.FAIL{{background:#b91c1c}}.badge.INCONCLUSIVE{{background:#475569}}
.muted{{color:#94a3b8;font-size:.82rem}}.txt{{font-size:1.02rem;margin:.3rem 0}}code{{color:#bfdbfe;word-break:break-word}}
.ipa{{margin:.3rem 0}}.failnote{{color:#fca5a5;font-size:.85rem}}.notice{{background:#2b2110;border-left:4px solid #f59e0b;padding:.6rem .8rem}}
nav a{{color:#93c5fd;margin-right:.5rem;font-size:.85rem}}#filters{{position:sticky;top:0;background:#0b1220;padding:.5rem 0;z-index:2;display:flex;gap:.5rem;flex-wrap:wrap;align-items:center}}
select,input[type=search]{{font-size:.95rem;max-width:44vw}}button{{font-size:.95rem}}
body.blind [data-metrics],body.blind .badge{{display:none}}body.blind .hidden-note{{display:block}}
.hidden-note{{display:none;color:#fbbf24;font-size:.85rem}}
</style></head><body>
<h1>UPB Listening Gallery v3</h1>
<p class="muted">Self-contained offline pack (no server, no internet). {len(cards)} example cards. QC: {esc(qc_label)}.
Players are raw copies unless labelled loudness-normalised / WAV-converted (raw retained; metrics describe raw).
Demonstration selection is deterministic and recorded in <code>manifest.json</code> — not a benchmark. Failure cards are never hidden.</p>
<p class="hidden-note">Blind mode on: checkpoint/variant labels and metrics hidden.</p>
<nav>{nav}</nav>
<div id="filters">
<label>Lang <select id="f_lang">{lang_opts}</select></label>
<label>Checkpoint <select id="f_ck">{ckpt_opts}</select></label>
<label>Quality <select id="f_q"><option value="">all</option><option>PASS</option><option>WARN</option><option>FAIL</option><option>INCONCLUSIVE</option></select></label>
<label>Search <input id="f_s" type="search" placeholder="text/IPA/id"></label>
<button id="f_blind" type="button">Blind / hide metrics</button>
<span id="count" class="muted"></span></div>
{secs}
<script>
var cards=[].slice.call(document.querySelectorAll('.card'));
function upd(){{var l=document.getElementById('f_lang').value.toLowerCase(),k=document.getElementById('f_ck').value.toLowerCase(),
q=document.getElementById('f_q').value,s=document.getElementById('f_s').value.toLowerCase(),n=0;
cards.forEach(function(c){{var ok=(!l||c.dataset.lang.toLowerCase()==l)&&(!k||c.dataset.ckpt.indexOf(k)>=0)&&
(!q||(' '+c.dataset.qual+' ').indexOf(' '+q+' ')>=0)&&(!s||c.textContent.toLowerCase().indexOf(s)>=0);
c.style.display=ok?'':'none';if(ok)n++;}});
document.getElementById('count').textContent=n+' shown';}}
['f_lang','f_ck','f_q'].forEach(function(id){{document.getElementById(id).addEventListener('change',upd);}});
document.getElementById('f_s').addEventListener('input',upd);
document.getElementById('f_blind').addEventListener('click',function(){{
document.body.classList.toggle('blind');
var on=document.body.classList.contains('blind');
document.querySelectorAll('[data-blind]').forEach(function(e){{if(!e.dataset.orig)e.dataset.orig=e.textContent;e.textContent=on?e.dataset.blind:e.dataset.orig;}});
}});
upd();
</script></body></html>
"""


def write_zip(pack: Path, zip_path: Path) -> str:
    """Deterministic ZIP: top folder UPB_listening_gallery_v3/, fixed timestamps."""
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(pack.rglob("*")):
            if p.is_file():
                info = zipfile.ZipInfo(f"{OUT_NAME}/{p.relative_to(pack).as_posix()}",
                                       date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                zf.writestr(info, p.read_bytes())
    return lg.sha256(zip_path)


def build(out_root: Path, stit_src: str | None) -> dict:
    stit = lg.load_stit(stit_src)
    if not stit["available"] and (Path.home() / "source/personal/mynah-stit/src").is_dir():
        stit = lg.load_stit(str(Path.home() / "source/personal/mynah-stit/src"))
    qc_label = ("stit.audio.level_stats (local mynah-stit src)"
                if stit["available"] else "FALLBACK_UNCALIBRATED internal energy measures (NOT STIT)")
    pack = (out_root / OUT_NAME).resolve()
    if pack.exists() and any(pack.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty pack dir: {pack}")
    staging = Path(tempfile.mkdtemp(prefix=f".{OUT_NAME}.tmp-", dir=str(out_root)))
    tmpdir = Path(tempfile.mkdtemp(prefix="galleryv3-qc-"))
    try:
        b = Builder(staging, stit, tmpdir)
        def need(name):
            p = DL / name
            if not p.is_file():
                raise FileNotFoundError(f"source pack missing: {p}")
            return ZipSource(p)
        b.add_spec_pack(need("UPB_PROSODY_MILESTONE_PACK_20261214_v2.zip"),
                        section="prosody", prefix="ms",
                        comparable="paired: same reference/prompt/seed 11/cfg 2.0/temp 0.3; EMA checkpoint differs (G1/A0/A1)")
        b.add_spec_pack(need("UPB_G11_MIT_INFERENCE_PACK_20261215_r1.zip"),
                        section="lineage", prefix="mit",
                        comparable="paired: same item/prompt/seed/cfg (CPU strict-IPA); G1-original vs A0, historical route")
        diag = need("UPB_PROSODY_PROMPT_DIAGNOSTIC_PACK_20261215_v1.zip")
        diag_ids = sorted(s["id"] for s in diag.manifest("manifest.json")["spec"]["samples"])[:2]
        b.add_spec_pack(diag, section="eos", prefix="pdiag", only_ids=set(diag_ids),
                        comparable="prompt intervention: same checkpoint/text/seed; prompt trimmed/swapped vs base")
        for c in b.cards:
            if c["id"].startswith("pdiag-"):
                c["selection_note"] = ("prompt-diagnostic intervention demo (first 2 sorted sample ids of "
                                       "source pack; base vs prompt_trim vs prompt_swap)")
        b.add_public_pack(need("UPB_G1_public_listening_20261214.zip"))
        b.add_preview_pack(need("UPB_G1_v0.2.0-preview.1_LISTENING_PACK.zip"))
        b.add_research_pack(need("UPB_Research_Listening_Pack_v2.zip"))
        inbox_cards = b.add_inbox(HERE / "audio_inbox") + b.add_worker_panels(HERE / "audio_inbox")
        # stage CC0 donated voices once; attach players to public cards
        voices_qc: dict[str, dict] = {}
        pub = ZipSource(DL / "UPB_G1_public_listening_20261214.zip")
        for vn in ("0a67", "1410"):
            entry = f"prompts/cross_lingual/{vn}.wav"
            if entry in pub.entries():
                raw = pub.read(entry)
                rel = f"audio/voice__{vn}.wav"
                dst = staging / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(raw)
                voices_qc[vn] = measure_bytes(raw, ".wav", "prompt", stit, tmpdir, f"voice{vn}")
                for c in b.cards:
                    if not c["id"].startswith("pub-"):
                        continue
                    vp = (c.get("prompt") or {}).get("voice_prompt") or {}
                    want = vp.get("voice") or Path(str(vp.get("path") or "")).name
                    if vn in want:
                        c["prompt"]["audio"] = {"player": rel, "sha256": sha_bytes(raw),
                                                "voice": f"{vn}.wav"}
                        c["prompt"]["note"] = (f"CC0 donated voice {vn}.wav (kyutai/tts-voices/voice-donations); "
                                               "shared player — second render uses the other donated voice (see variants)")
        cards = b.cards
        if not (60 <= len(cards) <= 130):
            raise ValueError(f"card count {len(cards)} outside 60..130 target band")
        qc_label_full = qc_label + ("; modules: " + ",".join(sorted(stit.get("modules", {}))) if stit.get("modules") else "")
        (staging / "index.html").write_text(render_html(cards, inbox_cards, qc_label_full), encoding="utf-8")
        manifest = {"schema": "upb-listening-gallery-v3/1", "seed": SEED,
                    "qc": {"label": qc_label_full, "gate": lg.GATE, "target_rms_dbfs": TARGET_RMS,
                           "per_failure_threshold": PER_FAIL,
                           "stit_src": stit.get("src"), "stit_available": stit["available"]},
                    "selection": ("deterministic: all samples of each local source pack (documented "
                                  "exclusions: preview 01_release_samples duplicating public voices; "
                                  "promptdiag first-2-sorted-ids intervention demos; research cleanvoice/"
                                  "variety duplicates excluded); FAILURE routing by rule in finish_card "
                                  "(hit_cap OR generated QC FAIL OR PER>=0.85 OR preset documented limit)"),
                    "counts": {"cards": len(cards),
                               "by_section": dict(Counter(c["section"] for c in cards)),
                               "by_language": dict(Counter(str(c.get("language")) for c in cards)),
                               "inbox_cards": inbox_cards,
                               "integrity_flags": b.integrity_flags},
                    "voices": voices_qc, "cards": cards}
        (staging / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        qc_rows = {}
        for c in cards:
            qc_rows[c["id"]] = {"reference": (c.get("reference") or {}).get("qc"),
                                "variants": {v["variant_id"]: {"qc": v.get("qc"),
                                                               "verdicts": v.get("verdicts"),
                                                               "failure_reasons": v.get("failure_reasons")}
                                             for v in c["variants"]}}
        (staging / "QC_REPORT.json").write_text(json.dumps(
            {"schema": "upb-listening-gallery-v3-qc/1", "label": qc_label_full, "gate": lg.GATE,
             "target_rms_dbfs": TARGET_RMS, "rows": qc_rows}, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
            encoding="utf-8")
        (staging / "ATTRIBUTION.md").write_text(attribution(cards), encoding="utf-8")
        (staging / "README.md").write_text(readme(cards, inbox_cards), encoding="utf-8")
        errors = lg.verify_pack(staging)
        if errors:
            raise ValueError("verification failed: " + "; ".join(errors[:20]))
        lines = []
        for p in sorted(staging.rglob("*")):
            if p.is_file() and p.name != "SHA256SUMS":
                lines.append(f"{lg.sha256(p)}  {p.relative_to(staging).as_posix()}")
        (staging / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
        if pack.exists():
            shutil.rmtree(pack)
        os.replace(staging, pack)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        shutil.rmtree(tmpdir, ignore_errors=True)
        raise
    shutil.rmtree(tmpdir, ignore_errors=True)
    zip_path = out_root / f"{OUT_NAME}.zip"
    if zip_path.exists():
        zip_path.unlink()
    zsha = write_zip(pack, zip_path)
    return {"pack": str(pack), "zip": str(zip_path), "zip_sha256": zsha, "cards": len(cards)}


def attribution(cards: list[dict]) -> str:
    lines = ["# Attribution and licences (gallery v3)", "",
             "Human references are embedded only where the recorded licence passes the "
             "fail-closed allowlist (CC0/PD/CC-BY/CC-BY-SA). Corpus voice prompts are "
             "metadata-only. Donated CC0 voices (0a67/1410) are embedded as shared players.", "",
             "| card | language | dataset | licence | basis |", "|---|---|---|---|---|"]
    seen = set()
    for c in sorted(cards, key=lambda x: x["id"]):
        ref = c.get("reference") or {}
        lic = ref.get("licence") or {}
        if not lic:
            continue
        k = (c["id"], lic.get("license"), lic.get("dataset"))
        if k in seen:
            continue
        seen.add(k)
        lines.append(f"| {c['id']} | {c.get('language') or ''} | {lic.get('dataset') or '—'} "
                     f"| {lic.get('license') or 'UNVERIFIED'} | {lic.get('basis') or '—'} |")
    lines += ["", "Generated (TTS) audio is internal research output of the cited source packs; "
              "see manifest.json per-card source ZIP + entry + SHA-256.", ""]
    return "\n".join(lines)


def readme(cards: list[dict], inbox_cards: int) -> str:
    by_sec = Counter(c["section"] for c in cards)
    by_lang = Counter(str(c.get("language")) for c in cards)
    return f"""# UPB Listening Gallery v3

Self-contained offline listening gallery: open `index.html` from disk
(`file://`) or after extracting the ZIP anywhere. No server, no internet,
no dependencies. Phone-friendly cards; sticky filters (language /
checkpoint / quality / search) and a blind/hide-metrics toggle.

## Contents ({len(cards)} cards)

- Sections: {dict(by_sec)}
- Languages: {dict(by_lang)}
- FAILURE section is separated and rule-routed (frame cap, generated-QC
  FAIL, recognised PER ≥ {PER_FAIL}, documented limits) — never hidden,
  never cherry-picked. EOS pathologies are shown untrimmed/unrepaired.
- `audio/raw__*` = byte-identical originals; `play__*`/`norm__*` are
  labelled playback copies (FLAC→WAV conversion / loudness normalisation).
  All metrics describe the raw originals. Originals were never modified.
- PT nasalization/retention/premature-stop and AR q|k + ʕ|ħ
  parent-vs-3000-step cards fill from `audio_inbox/` on rebuild
  ({"present: %d relay cards" % inbox_cards if inbox_cards else "pending worker relay — see NEEDS.md"}).

## Files

- `index.html` — the gallery (relative paths only)
- `manifest.json` — per-card sources (ZIP+entry+SHA-256), QC, verdicts, comparability
- `QC_REPORT.json` — gate thresholds + per-file measures
- `ATTRIBUTION.md` — licences per embedded reference
- `SHA256SUMS` — checksums of every file in this pack

## Limits

Energy-based speech bounds are estimates, not calibrated VAD/ASR.
Recognised IPA/PER is shown only where the source pack recorded it and is
labelled uncalibrated unless the card says otherwise. Paired labels state
exactly what was held comparable; anything else is marked non-comparable.
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-root", default=str(HERE / "build"))
    ap.add_argument("--stit-src", default=None)
    a = ap.parse_args()
    res = build(Path(a.out_root), a.stit_src)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
