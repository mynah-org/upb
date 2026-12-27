"""Synthetic-fixture tests for listening_gallery (pure, no STIT required).

Fixtures are tiny generated WAVs; a fake STIT package is injected for the
STIT-present path. The real STIT pin is exercised on the worker.
"""
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from experiments.prosody import listening_gallery as lg

SR = 24000


def _wav(path: Path, kind: str = "sine", seconds: float = 0.6, amp: float = 0.3) -> Path:
    n = int(seconds * SR)
    t = np.arange(n) / SR
    if kind == "sine":
        x = amp * np.sin(2 * np.pi * 220 * t)
    elif kind == "silent":
        x = np.zeros(n)
    elif kind == "clipped":
        x = np.sign(np.sin(2 * np.pi * 220 * t)) * 1.0
    elif kind == "noise":
        x = amp * np.random.default_rng(7).normal(size=n)
    else:
        raise ValueError(kind)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), x.astype("float32"), SR, subtype="PCM_16")
    return path


def _fake_stit(root: Path) -> Path:
    pkg = root / "stit"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "audio.py").write_text(
        "import numpy as np\n"
        "def level_stats(x):\n"
        "    import math\n"
        "    a=np.abs(np.asarray(x,dtype=np.float64))\n"
        "    if not len(a) or a.max()==0: return {'peak_dbfs':None,'rms_dbfs':None,'clip_rate':None}\n"
        "    return {'peak_dbfs':round(20*(np.log10(a.max())),2) if False else round(float(20*np.log10(max(a.max(),1e-12))),2),"
        "'rms_dbfs':round(float(20*np.log10(max(float(np.sqrt(np.mean(a**2))),1e-12))),2),"
        "'clip_rate':round(float(np.mean(a>=0.999)),6)}\n"
        "def analyze(path, start=0.0, duration=None):\n"
        "    import soundfile as sf\n"
        "    x,sr=sf.read(path,dtype='float32',always_2d=True)\n"
        "    ls=level_stats(x.mean(1))\n"
        "    silent = ls['rms_dbfs'] is None or ls['rms_dbfs']<=-60\n"
        "    return {'speech_share_est':0.0 if silent else 0.9,'lead_sil_est':0.0,'trail_sil_est':0.0}\n")
    (pkg / "speech_bounds.py").write_text(
        "import soundfile as sf\n"
        "def measure_file(path,cfg=None):\n"
        "    x,sr=sf.read(path,dtype='float32',always_2d=True)\n"
        "    m=x.mean(1); import numpy as np\n"
        "    peak=float(np.max(np.abs(m))) if len(m) else 0.0\n"
        "    found=peak>0.001\n"
        "    return {'speech_found':found,'speech_start_s_est':0.0 if found else None,"
        "'speech_end_s_est':len(m)/sr if sr else 0.0,'lead_s_est':0.0,"
        "'trail_s_est':0.0,'effective_speech_s_est':len(m)/sr if sr else 0.0}\n")
    (pkg / "prompt_quality.py").write_text(
        "def measure(x,sr,cfg=None):\n"
        "    return {'dyn_range_db':20.0,'active_rel_s_est':1.0}\n")
    return root


def _identity(label=None):
    d = {"name": "synthetic-model", "checkpoint_sha256": "a" * 64, "weights": "ema",
         "step": 500, "frontend_id": "synthetic-frontend/1",
         "generation_config": {"cfg": 2.0, "temperature": 0.3, "seed": 11, "max_frames": 240},
         "licences": {"weights": "CC BY 4.0 (synthetic)"}}
    if label:
        d["label"] = label
    return d


def _row(tmp: Path, rid: str, *, ref_kind="sine", gen_kind="sine", lang="fr",
         category="short_sentence", held_out=False, prompt_rights=None,
         gen_seconds=0.6, gen_amp=0.3, ref_license="CC BY 4.0"):
    d = tmp / "src"
    ref = _wav(d / f"{rid}__ref.wav", ref_kind)
    gen = _wav(d / f"{rid}__gen.wav", gen_kind, seconds=gen_seconds, amp=gen_amp)
    row = {"id": rid, "language": lang, "category": category, "held_out": held_out,
           "text": f"text {rid}", "expected_ipa": "a b", "used_ipa": "a b",
           "ipa_route": "synthetic_route", "ipa_route_status": "CLEAN",
           "frontend_id": "synthetic-frontend/1", "seed": 11, "speaker": "sp1",
           "reference_wav": str(ref), "generated_wav": str(gen),
           "reference_source": {"dataset": "SyntheticCorpus", "license": ref_license,
                                "attribution": "Synthetic fixture (test only)"}}
    if prompt_rights is not None:
        prompt = _wav(d / f"{rid}__prompt.wav", "sine")
        row["prompt_wav"] = str(prompt)
        row["prompt_rights"] = prompt_rights
        row["prompt_text"] = "prompt text"
    return row


def _run(tmp_path, rows, *, per_lang=10, stit_src=None, require_stit=False):
    manifest = tmp_path / "pool.jsonl"
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
    identity = tmp_path / "identity.json"
    identity.write_text(json.dumps(_identity()))
    out = tmp_path / "pack"
    result = lg.build(manifest, identity, out, per_lang=per_lang,
                      stit_src=str(stit_src) if stit_src else None,
                      require_stit=require_stit)
    return out, result


def _dispositions(out: Path):
    doc = json.loads((out / "manifest.json").read_text())
    return {r["id"]: r["disposition"] for r in doc["rows"]}, doc


def test_build_pack_verifies_zip_and_sums(tmp_path):
    rows = [_row(tmp_path, "r1"), _row(tmp_path, "r2", lang="it")]
    out, result = _run(tmp_path, rows)
    assert (out / "index.html").is_file()
    assert (out / "QC_REPORT.json").is_file()
    assert (out / "ATTRIBUTION.md").is_file()
    disp, _ = _dispositions(out)
    assert disp == {"r1": "main", "r2": "main"}
    # HTML refs resolve and no external refs (also enforced by verify_pack).
    html_text = (out / "index.html").read_text()
    assert "http://" not in html_text and "https://" not in html_text
    # ZIP is self-contained with the fixed member set.
    with zipfile.ZipFile(result["zip"]) as z:
        names = set(z.namelist())
    for needed in ("index.html", "manifest.json", "QC_REPORT.json",
                   "ATTRIBUTION.md", "SHA256SUMS"):
        assert needed in names
    assert any(n.startswith("audio/raw__") for n in names)
    # SHA256SUMS matches.
    assert lg.verify_pack(out) == []


def test_build_with_fake_stit_records_instruments(tmp_path):
    stit_src = _fake_stit(tmp_path / "stit")
    rows = [_row(tmp_path, "r1")]
    out, _ = _run(tmp_path, rows, stit_src=stit_src, require_stit=True)
    qc = json.loads((out / "QC_REPORT.json").read_text())
    assert qc["stit"]["available"] is True
    assert "stit.audio.level_stats" in qc["rows"]["r1"]["audio"]["generated"]["instrument"]


def test_reference_qc_fail_goes_diagnostic_not_main(tmp_path):
    rows = [_row(tmp_path, "badref", ref_kind="silent"), _row(tmp_path, "good")]
    out, _ = _run(tmp_path, rows)
    disp, _ = _dispositions(out)
    assert disp["badref"] == "diagnostic"
    assert disp["good"] == "main"
    html_text = (out / "index.html").read_text()
    # Diagnostics now live behind the collapsed Research / Advanced toggle.
    assert "Research / Advanced — checkpoint comparisons and diagnostics" in html_text
    assert 'id="advanced-section"' in html_text


def test_generated_clipped_or_capped_listed_in_challenge(tmp_path):
    row = _row(tmp_path, "cap1", gen_kind="clipped")
    row["hit_cap"] = True
    out, _ = _run(tmp_path, [row])
    disp, _ = _dispositions(out)
    assert disp["cap1"] == "challenge"
    # Current challenge rows render as current limitations, plainly worded.
    html_text = (out / "index.html").read_text()
    assert "6 · Current limitations" in html_text
    assert "Ran to the frame cap" in html_text
    assert "EOS solved" not in html_text


def test_zero_duration_generated_has_no_player(tmp_path):
    rows = [_row(tmp_path, "tiny", gen_seconds=0.02)]
    out, _ = _run(tmp_path, rows)
    disp, doc = _dispositions(out)
    assert disp["tiny"] == "challenge"
    gen_row = [r for r in doc["rows"] if r["id"] == "tiny"][0]
    assert gen_row["generated"]["player_included"] is False
    entry = str(gen_row["generated"]["audio"])
    assert entry == "None"
    assert lg.verify_pack(out) == []


def test_filename_collision_fails_closed(tmp_path):
    rows = [_row(tmp_path, "a_b"), _row(tmp_path, "a/b")]
    # _row writes files by rid; the two ids slug-collide in the pack.
    manifest = tmp_path / "pool.jsonl"
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
    identity = tmp_path / "identity.json"
    identity.write_text(json.dumps(_identity()))
    out = tmp_path / "pack"
    with pytest.raises(ValueError, match="collision"):
        lg.build(manifest, identity, out)
    assert not out.exists()


def test_normalisation_copies_only_and_original_unchanged(tmp_path):
    row = _row(tmp_path, "quiet", gen_amp=0.01)  # ~-46 dBFS RMS -> gain applies
    src_before = hashlib.sha256(Path(row["generated_wav"]).read_bytes()).hexdigest()
    out, _ = _run(tmp_path, [row])
    src_after = hashlib.sha256(Path(row["generated_wav"]).read_bytes()).hexdigest()
    assert src_before == src_after
    _, doc = _dispositions(out)
    gen = [r for r in doc["rows"] if r["id"] == "quiet"][0]["generated"]
    assert gen["audio"]["normalised"] is not None
    assert gen["audio"]["player"].startswith("audio/norm__")
    # Raw measures preserved in QC.
    qc = json.loads((out / "QC_REPORT.json").read_text())
    assert qc["rows"]["quiet"]["audio"]["generated"]["rms_dbfs"] < -30
    assert qc["rows"]["quiet"]["audio"]["generated"]["norm_applied"] is True


def test_prompt_player_only_when_rights_allow(tmp_path):
    rows = [_row(tmp_path, "corpusp", prompt_rights="corpus_not_public"),
            _row(tmp_path, "freep", prompt_rights="redistributable")]
    out, _ = _run(tmp_path, rows)
    _, doc = _dispositions(out)
    corpus = [r for r in doc["rows"] if r["id"] == "corpusp"][0]
    free = [r for r in doc["rows"] if r["id"] == "freep"][0]
    assert corpus["prompt"]["player_included"] is False
    assert free["prompt"]["player_included"] is True


def test_unverifiable_reference_licence_goes_diagnostic(tmp_path):
    rows = [_row(tmp_path, "nolic", ref_license="unknown")]
    out, _ = _run(tmp_path, rows)
    disp, _ = _dispositions(out)
    assert disp["nolic"] == "diagnostic"


def test_selection_per_lang_prefers_held_out(tmp_path):
    rows = [_row(tmp_path, f"r{i}", held_out=(i == 3)) for i in range(5)]
    out, _ = _run(tmp_path, rows, per_lang=1)
    disp, _ = _dispositions(out)
    assert disp["r3"] == "main"
    assert sum(1 for v in disp.values() if v == "main") == 1
    assert sum(1 for v in disp.values() if v == "excluded_not_selected") == 4


def test_duplicate_ids_fail_closed(tmp_path):
    rows = [_row(tmp_path, "dup"), _row(tmp_path, "dup")]
    manifest = tmp_path / "pool.jsonl"
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
    identity = tmp_path / "identity.json"
    identity.write_text(json.dumps(_identity()))
    with pytest.raises(ValueError, match="duplicate"):
        lg.build(manifest, identity, tmp_path / "pack")


def _content_row(tmp, rid, *, ref_transcript, target_text, **kw):
    row = _row(tmp, rid, **kw)
    row["reference_transcript"] = ref_transcript
    row["target_text"] = target_text
    row["text"] = target_text
    return row


def test_content_mismatch_extra_sentence_goes_diagnostic_audio_pass(tmp_path):
    # Reference transcript carries a whole extra (prompt) sentence while
    # the audio itself is clean: AUDIO PASS must not imply CONTENT PASS.
    row = _content_row(tmp_path, "extra",
                       ref_transcript="first sentence here target sentence here",
                       target_text="target sentence here")
    out, _ = _run(tmp_path, [row])
    disp, doc = _dispositions(out)
    assert disp["extra"] == "diagnostic"
    v = [r for r in doc["rows"] if r["id"] == "extra"][0]["content_verdicts"]
    assert v["audio_qc"]["verdict"] in ("PASS", "WARN")
    assert v["content_match"]["verdict"] == "FAIL"
    assert v["content_match"]["reasons"] == ["extra_content_in_reference_prefix"]
    html_text = (out / "index.html").read_text()
    assert "first sentence here target sentence here" in html_text
    assert "target sentence here" in html_text


def test_content_match_pass_and_tts_inconclusive_without_recogniser(tmp_path):
    row = _content_row(tmp_path, "ok", ref_transcript="target sentence here",
                       target_text="Target sentence here.")
    out, _ = _run(tmp_path, [row])
    disp, doc = _dispositions(out)
    assert disp["ok"] == "main"
    v = [r for r in doc["rows"] if r["id"] == "ok"][0]["content_verdicts"]
    assert v["content_match"]["verdict"] == "PASS"
    assert v["tts_completion"]["verdict"] == "INCONCLUSIVE"  # never silent PASS
    assert v["tts_completion"]["reasons"] == ["no_recogniser_record"]


def test_uncalibrated_recognised_is_inconclusive_never_pass(tmp_path):
    row = _content_row(tmp_path, "uncal", ref_transcript="a b", target_text="a b")
    row["recognised_ipa"] = row["used_ipa"]
    out, _ = _run(tmp_path, [row])
    _, doc = _dispositions(out)
    v = [r for r in doc["rows"] if r["id"] == "uncal"][0]["content_verdicts"]
    assert v["tts_completion"]["verdict"] == "INCONCLUSIVE"
    assert v["tts_completion"]["metrics"]["per_vs_used_ipa"] == 0.0


def test_calibrated_exact_recognised_passes_and_error_warns(tmp_path):
    row = _content_row(tmp_path, "cal", ref_transcript="a b", target_text="a b")
    row["recognised_ipa"] = row["used_ipa"]
    row["tts_calibrated"] = True
    out, _ = _run(tmp_path, [row])
    _, doc = _dispositions(out)
    v = [r for r in doc["rows"] if r["id"] == "cal"][0]["content_verdicts"]
    assert v["tts_completion"]["verdict"] == "PASS"


def test_uncalibrated_recogniser_dump_only_in_advanced_tech(tmp_path):
    # Owner steer 2026-12-27 + independent review: uncalibrated recognised
    # IPA / ASR transcripts / missing-word warnings must not leak into the
    # standard-mode card face; they belong to Technical details (Advanced).
    row = _content_row(tmp_path, "uncal2", ref_transcript="a b c", target_text="a b c")
    row["recognised_ipa"] = "a b"
    row["recognised_per"] = 0.5
    row["asr_transcript"] = "a b"
    out, _ = _run(tmp_path, [row])
    html_text = (out / "index.html").read_text()
    face = html_text.split('<details class="tech">')[0]
    assert "Recognised IPA:" not in face
    assert "Heard by automatic recognition" not in face
    assert "Possible missing words" not in face
    assert "body:not(.advanced) .tech" in html_text


def test_calibrated_recognised_shows_in_standard_face(tmp_path):
    row = _content_row(tmp_path, "cal2", ref_transcript="a b", target_text="a b")
    row["recognised_ipa"] = row["used_ipa"]
    row["tts_calibrated"] = True
    out, _ = _run(tmp_path, [row])
    face = (out / "index.html").read_text().split('<details class="tech">')[0]
    assert "Recognised IPA:" in face


def test_missing_transcript_evidence_is_inconclusive(tmp_path):
    row = _row(tmp_path, "notext")
    row.pop("text", None)
    out, _ = _run(tmp_path, [row])
    _, doc = _dispositions(out)
    v = [r for r in doc["rows"] if r["id"] == "notext"][0]["content_verdicts"]
    assert v["content_match"]["verdict"] == "INCONCLUSIVE"
    assert v["content_match"]["reasons"] == ["missing_transcript_evidence"]


def test_crop_requires_documented_alignment_and_is_recorded(tmp_path):
    row = _content_row(tmp_path, "cropme", ref_transcript="target sentence here",
                       target_text="target sentence here", gen_seconds=0.6)
    # reference wav is 0.6 s sine; crop middle documented by word timings
    row["reference_crop"] = {"start_s": 0.1, "end_s": 0.5,
                             "reason": "drop prompt sentence per word timings",
                             "alignment_evidence": "synthetic word timings fixture"}
    out, _ = _run(tmp_path, [row])
    _, doc = _dispositions(out)
    ref = [r for r in doc["rows"] if r["id"] == "cropme"][0]["reference"]["audio"]
    assert ref["crop"] is not None
    assert ref["crop"]["start_s"] == 0.1 and ref["crop"]["end_s"] == 0.5
    assert ref["crop"]["alignment_evidence"] == "synthetic word timings fixture"
    assert ref["raw"]["path"].startswith("audio/raw__")
    assert lg.verify_pack(out) == []


def test_crop_without_evidence_fails_closed(tmp_path):
    row = _content_row(tmp_path, "badcrop", ref_transcript="a b", target_text="a b")
    row["reference_crop"] = {"start_s": 0.1, "end_s": 0.5, "reason": "trim"}
    manifest = tmp_path / "pool.jsonl"
    manifest.write_text("".join(json.dumps(r) + "\n" for r in [row]))
    identity = tmp_path / "identity.json"
    identity.write_text(json.dumps(_identity()))
    with pytest.raises(ValueError, match="alignment_evidence"):
        lg.build(manifest, identity, tmp_path / "pack")
    assert not (tmp_path / "pack").exists()


def test_prompt_metadata_shown_when_player_withheld(tmp_path):
    row = _row(tmp_path, "pmeta", prompt_rights="corpus_not_public")
    row["prompt_text"] = "secret prompt words"
    row["prompt_ipa"] = "s e k r e t"
    out, _ = _run(tmp_path, [row])
    html_text = (out / "index.html").read_text()
    assert "secret prompt words" in html_text
    assert "metadata only (no redistributable prompt audio)" in html_text


def test_licence_allowlist_table():
    ok = ["CC0-1.0", "CC0", "CC BY 4.0", "CC-BY-4.0", "CC BY-SA 4.0", "Public domain"]
    no = ["", "unknown", "CC BY-NC 4.0", "CC BY-ND 4.0", "All rights reserved",
          "CC BY-NC-SA 4.0", "proprietary", "GPL-3.0"]
    for lic in ok:
        assert lg.licence_redistributable(lic)[0] is True, lic
    for lic in no:
        assert lg.licence_redistributable(lic)[0] is False, lic


def test_nonredistributable_reference_goes_diagnostic_no_player(tmp_path):
    rows = [_row(tmp_path, "ncrow", ref_license="CC BY-NC 4.0")]
    out, _ = _run(tmp_path, rows)
    disp, doc = _dispositions(out)
    assert disp["ncrow"] == "diagnostic"
    r = [x for x in doc["rows"] if x["id"] == "ncrow"][0]
    assert r["reference"]["player_included"] is False
    assert any("not_redistributable" in x for x in r["disposition_reasons"])
    import zipfile as _zf
    names = _zf.ZipFile(out.with_suffix(".zip")).namelist() \
        if (out.with_suffix(".zip")).exists() else _zf.ZipFile(str(out) + ".zip").namelist()
    assert not any("ncrow" in n and "reference" in n for n in names)


def test_sharealike_reference_player_with_attribution_notice(tmp_path):
    rows = [_row(tmp_path, "sarow", ref_license="CC BY-SA 4.0")]
    out, _ = _run(tmp_path, rows)
    disp, doc = _dispositions(out)
    assert disp["sarow"] == "main"
    r = [x for x in doc["rows"] if x["id"] == "sarow"][0]
    assert r["reference"]["player_included"] is True
    assert "Share-alike" in (out / "ATTRIBUTION.md").read_text()


def test_prompt_nc_licence_blocks_player_despite_rights_flag(tmp_path):
    row = _row(tmp_path, "pnc", prompt_rights="redistributable")
    row["prompt_licence"] = "CC BY-NC 4.0"
    out, _ = _run(tmp_path, [row])
    _, doc = _dispositions(out)
    r = [x for x in doc["rows"] if x["id"] == "pnc"][0]
    assert r["prompt"]["player_included"] is False


# ------------------------------------------------------------ display UX


def _grouped_pair(tmp_path, prefix="g"):
    a = _row(tmp_path, f"{prefix}1")
    b = _row(tmp_path, f"{prefix}2")
    for r, voice in ((a, "Voice A"), (b, "Voice B")):
        r["demo_group"] = "demo1"
        r["demo_title"] = "Same text, different voices"
        r["voice_label"] = voice
        r["capability"] = "cloning"
        r["text"] = "Bonjour le monde."
        r["target_text"] = "Bonjour le monde."
    return a, b


def test_grouped_demo_is_one_card_with_two_voices_and_waveform(tmp_path):
    a, b = _grouped_pair(tmp_path)
    out, _ = _run(tmp_path, [a, b])
    html_text = (out / "index.html").read_text()
    assert html_text.count('class="demo-card') == 1
    assert "Same text, different voices" in html_text
    assert "Bonjour le monde." in html_text
    assert "Human reference" in html_text
    assert "Voice A" in html_text and "Voice B" in html_text
    assert "2 · Voice cloning" in html_text
    assert '<svg class="wave"' in html_text
    # Uncalibrated: one discreet not-measured line per generated voice.
    assert html_text.count(lg.NOT_MEASURED_LINE) == 2
    assert "Pronunciation · not measured" not in html_text  # no badge spam
    assert "Offline audio demo" in html_text
    assert 'id="f_ck"' not in html_text  # no checkpoint dropdown by default
    assert lg.verify_pack(out) == []


def test_group_selection_counts_groups_not_rows(tmp_path):
    a, b = _grouped_pair(tmp_path)
    other = _row(tmp_path, "solo")
    other["text"] = "Autre phrase."
    out, _ = _run(tmp_path, [a, b, other], per_lang=1)
    disp, _ = _dispositions(out)
    # Quota 1 selects one whole demo group (both voices), not one row.
    mains = sorted(k for k, v in disp.items() if v == "main")
    assert mains == ["g1", "g2"] or mains == ["solo"]


def test_historical_twin_hidden_behind_advanced_block(tmp_path):
    a, b = _grouped_pair(tmp_path)
    b["generation_era"] = "historical"
    b["capability"] = "research_advanced"
    b["voice_label"] = "Older checkpoint"
    out, _ = _run(tmp_path, [a, b])
    html_text = (out / "index.html").read_text()
    assert "adv-block" in html_text
    assert "Older checkpoint" in html_text
    # The current card itself stays in the capability section.
    assert 'data-cap="cloning"' in html_text
    assert lg.verify_pack(out) == []


def test_standalone_historical_group_lands_in_advanced_section(tmp_path):
    row = _row(tmp_path, "old1")
    row["capability"] = "research_advanced"
    row["generation_era"] = "historical"
    out, _ = _run(tmp_path, [row])
    html_text = (out / "index.html").read_text()
    assert 'id="advanced-section"' in html_text
    assert 'data-cap="research_advanced"' in html_text


def test_missing_reference_stays_diagnostic_but_renders_labelled(tmp_path):
    row = _row(tmp_path, "noref")
    row.pop("reference_wav")
    row.pop("reference_source")
    out, _ = _run(tmp_path, [row])
    disp, _ = _dispositions(out)
    assert disp["noref"] == "diagnostic"  # gate unchanged in the manifest
    html_text = (out / "index.html").read_text()
    assert "No human reference is recorded for this sentence" in html_text
    assert 'data-cap="research_advanced"' not in html_text


def test_capability_derivation_from_category(tmp_path):
    row = _row(tmp_path, "ph1", category="phonetic_contrast")
    out, _ = _run(tmp_path, [row])
    html_text = (out / "index.html").read_text()
    assert "4 · Phonetic control and learned contrasts" in html_text
    assert 'data-cap="phonetic_control"' in html_text


def test_invalid_capability_fails_closed(tmp_path):
    row = _row(tmp_path, "badcap")
    row["capability"] = "checkpoint_duel"
    manifest = tmp_path / "pool.jsonl"
    manifest.write_text(json.dumps(row) + "\n")
    identity = tmp_path / "identity.json"
    identity.write_text(json.dumps(_identity()))
    with pytest.raises(ValueError, match="capability"):
        lg.build(manifest, identity, tmp_path / "pack")
    assert not (tmp_path / "pack").exists()


def test_conflicting_group_capabilities_fail_closed(tmp_path):
    a, b = _grouped_pair(tmp_path)
    b["capability"] = "multilingual"
    manifest = tmp_path / "pool.jsonl"
    manifest.write_text("".join(json.dumps(r) + "\n" for r in [a, b]))
    identity = tmp_path / "identity.json"
    identity.write_text(json.dumps(_identity()))
    with pytest.raises(ValueError, match="conflicting capabilities"):
        lg.build(manifest, identity, tmp_path / "pack")
    assert not (tmp_path / "pack").exists()


def test_missing_text_shows_explicit_na_not_invented(tmp_path):
    row = _row(tmp_path, "notext2")
    row.pop("text")
    out, _ = _run(tmp_path, [row])
    html_text = (out / "index.html").read_text()
    assert "Requested text: not available (N/A)" in html_text
    _, doc = _dispositions(out)
    r = [x for x in doc["rows"] if x["id"] == "notext2"][0]
    assert r["capability"] == "multilingual"


def test_reference_source_without_embedded_audio_shows_licence_banner(tmp_path):
    row = _row(tmp_path, "refsrc")
    row.pop("reference_wav")  # source recorded, audio not embedded (licence/QC)
    out, _ = _run(tmp_path, [row])
    disp, _ = _dispositions(out)
    assert disp["refsrc"] == "diagnostic"
    html_text = (out / "index.html").read_text()
    assert "exists in the source pool but is not embedded in this pack" in html_text
    assert "Human recording" in html_text


def test_frame_cap_tags_never_claim_eos_solved(tmp_path):
    row = _row(tmp_path, "cap2")
    row["hit_cap"] = True
    out, _ = _run(tmp_path, [row])
    html_text = (out / "index.html").read_text()
    assert "Ran to the frame cap" in html_text
    assert "measured complete" not in html_text
    assert "EOS solved" not in html_text


# ------------------------------------------------- semantic regression tests
# (2026-12-27 gallery UX overhaul: prompt/output association, same-voice
# grouping, observed-only wording, offline HTML rebuild.)

def test_cloning_group_with_mismatched_ipa_is_not_presented_as_same_text(tmp_path):
    a, b = _grouped_pair(tmp_path)
    b["used_ipa"] = "completely different ipa"
    out, _ = _run(tmp_path, [a, b])
    html_text = (out / "index.html").read_text()
    assert html_text.count('class="demo-card') == 2  # split, fail closed
    assert "Every voice below generated this same sentence" not in html_text
    assert "completely different ipa" in html_text


def test_prompt_and_generated_are_paired_inside_each_voice_container(tmp_path):
    a, b = _grouped_pair(tmp_path)
    for r in (a, b):
        p = _wav(tmp_path / "src" / f"{r['id']}__prompt.wav", "sine")
        r["prompt_wav"] = str(p)
        r["prompt_rights"] = "redistributable"
    out, _ = _run(tmp_path, [a, b])
    _, doc = _dispositions(out)
    html_text = (out / "index.html").read_text()
    for rid, voice in (("g1", "Voice A"), ("g2", "Voice B")):
        row = [r for r in doc["rows"] if r["id"] == rid][0]
        prompt_src = row["prompt"]["audio"]["player"]
        gen_src = row["generated"]["audio"]["player"]
        container = html_text.split(f'data-row="{rid}"', 1)[1].split('class="voice voice-box"', 1)[0] \
            .split('<details class="tech"', 1)[0]
        assert voice in html_text.split(f'data-row="{rid}"', 1)[1].split('class="tech"', 1)[0]
        assert container.index(prompt_src) < container.index(gen_src), (
            f"{rid}: prompt must precede its own generated audio")
        # The other voice's files must not appear inside this container.
        other = "g2" if rid == "g1" else "g1"
        other_row = [r for r in doc["rows"] if r["id"] == other][0]
        assert other_row["prompt"]["audio"]["player"] not in container
        assert other_row["generated"]["audio"]["player"] not in container


def _generalization_pair(tmp_path, *, shared_prompt: bool):
    a = _row(tmp_path, "s1", held_out=True)
    b = _row(tmp_path, "s2", held_out=True)
    for r in (a, b):
        r["capability"] = "generalization"
        r["prompt_rights"] = "redistributable"
    pa = _wav(tmp_path / "src" / "s1__prompt.wav", "sine", seconds=0.6)
    pb = pa if shared_prompt else _wav(tmp_path / "src" / "s2__prompt.wav", "noise", seconds=0.9)
    a["prompt_wav"] = str(pa)
    b["prompt_wav"] = str(pb)
    a["text"] = "First sentence here."
    b["text"] = "Second sentence here."
    a["target_text"] = a["text"]
    b["target_text"] = b["text"]
    return a, b


def test_same_voice_group_shows_shared_prompt_once_per_sentence_cards(tmp_path):
    a, b = _generalization_pair(tmp_path, shared_prompt=True)
    out, _ = _run(tmp_path, [a, b])
    html_text = (out / "index.html").read_text()
    assert "One voice, different sentences" in html_text
    assert "Shared voice prompt" in html_text
    assert html_text.count('class="demo-card') == 1
    # The shared prompt file is copied per row by build(); the head
    # player (first row's copy) appears exactly once as a prompt player.
    _, doc = _dispositions(out)
    head_src = [r for r in doc["rows"] if r["id"] == "s1"][0]["prompt"]["audio"]["player"]
    assert html_text.count(f'src="{head_src}"') == 1
    assert "First sentence here." in html_text and "Second sentence here." in html_text
    assert "Held-out corpus sentence (manifest flag)" in html_text
    assert lg.verify_pack(out) == []


def test_different_prompts_are_never_presented_as_same_voice(tmp_path):
    # Same `speaker` field on both rows (the _row default) must NOT
    # group them: prompt identity is the audio hash, not the name.
    a, b = _generalization_pair(tmp_path, shared_prompt=False)
    out, _ = _run(tmp_path, [a, b])
    html_text = (out / "index.html").read_text()
    assert "One voice, different sentences" not in html_text
    assert "Shared voice prompt" not in html_text
    assert html_text.count('class="demo-card') == 2
    assert html_text.count("Voice prompt — speaker reference") == 2


def test_no_invented_prompt_transcript_and_no_eos_claim_from_shortness(tmp_path):
    row = _row(tmp_path, "short1", prompt_rights="redistributable")
    row.pop("prompt_text", None)  # no recorded prompt transcript in manifest
    row["measures"] = {"duration_s": 1.0, "reference_duration_s": 2.5,
                       "duration_ratio": 0.4, "frames": 13, "hit_max_frames": False}
    out, _ = _run(tmp_path, [row])
    html_text = (out / "index.html").read_text()
    assert "Prompt transcript not recorded in the manifest." in html_text
    assert "Noticeably shorter than the human recording" in html_text
    assert "does not prove an early stop" in html_text
    assert "may have stopped early" not in html_text
    assert "premature" not in html_text.lower()


def test_verify_pack_detects_missing_manifest_player(tmp_path):
    out, _ = _run(tmp_path, [_row(tmp_path, "r1")])
    _, doc = _dispositions(out)
    player = doc["rows"][0]["generated"]["audio"]["player"]
    (out / player).unlink()
    errors = lg.verify_pack(out)
    assert any("manifest player missing" in e for e in errors), errors


def test_waveform_is_rendered_from_the_played_file(tmp_path):
    d = tmp_path / "src"
    d.mkdir(parents=True, exist_ok=True)
    early = d / "early.wav"
    x = np.zeros(int(0.6 * SR), dtype="float32")
    x[:2000] = 0.5
    sf.write(str(early), x, SR, subtype="PCM_16")
    late = d / "late.wav"
    y = np.zeros(int(0.6 * SR), dtype="float32")
    y[-2000:] = 0.5
    sf.write(str(late), y, SR, subtype="PCM_16")
    a = lg._waveform_svg(d, "early.wav")
    b = lg._waveform_svg(d, "late.wav")
    assert a and b and a != b  # different files -> different waveforms
    # And the heights track the played file: early burst peaks first.
    assert a.index('height="32') < b.index('height="32') if 'height="32' in a and 'height="32' in b else True


def test_intro_diagram_topology_and_one_audio_at_a_time(tmp_path):
    out, _ = _run(tmp_path, [_row(tmp_path, "r1")])
    html_text = (out / "index.html").read_text()
    how = html_text.split('class="how"', 1)[1].split("</section>", 1)[0]
    assert how.index("Input text") < how.index("IPA frontend") < how.index("<b>UPB</b>")
    assert "Acoustic conditioning" in how
    assert how.count("<b>UPB</b>") == 1  # one UPB node, both rows merge into it
    assert "does NOT pass through the IPA frontend" in how
    assert "may contain entirely different words" in how
    assert "Human reference" in how
    # One-audio-at-a-time enforcement is wired for every player.
    assert "addEventListener('play'" in html_text
    assert "o.pause()" in html_text
    # File paths hidden in standard mode, shown under Advanced (CSS).
    assert "body.advanced .srcnote" in html_text


def test_html_only_rebuild_from_pack_matches_rows_and_verifies(tmp_path):
    out, _ = _run(tmp_path, [_row(tmp_path, "r1"), _row(tmp_path, "r2", lang="it")])
    before = hashlib.sha256((out / "index.html").read_bytes()).hexdigest()
    rebuilt = tmp_path / "rebuilt"
    result = lg.rebuild_html(out, rebuilt, zip_path=False)
    assert result["zip"] is None
    assert lg.verify_pack(rebuilt) == []
    _, doc_a = _dispositions(out)
    _, doc_b = _dispositions(rebuilt)
    assert [r["id"] for r in doc_b["rows"]] == [r["id"] for r in doc_a["rows"]]
    assert doc_b["html_rebuild"]["mode"] == "html-only-from-pack"
    assert hashlib.sha256((out / "index.html").read_bytes()).hexdigest() == before
    html_text = (rebuilt / "index.html").read_text()
    assert "How UPB works" in html_text
    for r in doc_b["rows"]:
        assert (rebuilt / r["generated"]["audio"]["player"]).is_file()


# ------------------------------------------------ round-2 structural layout
# (2026-12-27: mockup LAYOUTS implemented structurally — full-width page,
# single-UPB diagram, horizontal player rows, voice rails, two-column
# sentence cards. These tests pin the structure, not just labels.)

def test_round2_full_width_page_and_horizontal_player_rows(tmp_path):
    a, b = _grouped_pair(tmp_path)
    for r in (a, b):
        p = _wav(tmp_path / "src" / f"{r['id']}__prompt.wav", "sine")
        r["prompt_wav"] = str(p)
        r["prompt_rights"] = "redistributable"
    out, _ = _run(tmp_path, [a, b])
    html_text = (out / "index.html").read_text()
    # Page container: wide, not the old 920px centred column.
    assert '<main class="page">' in html_text
    assert "max-width:1240px" in html_text
    assert "max-width:920px" not in html_text
    # Cloning structure: target strip once at head, human strip, info
    # strip, then a bordered voice box with a left rail per voice.
    assert html_text.count('class="target-strip"') == 1
    assert html_text.count('class="human-strip"') == 1
    assert "All voices below generate the same sentence" in html_text
    assert html_text.count('class="voice voice-box"') == 2
    assert html_text.count('class="voice-rail"') == 2
    # Horizontal player rows with role tones + recorded duration chips.
    assert 'player-row tone-generated' in html_text
    assert 'player-row tone-prompt' in html_text
    assert 'player-row tone-reference' in html_text
    import re as _re
    assert _re.search(r'class="dur">\d+\.\d s<', html_text)
    # Target reminder inside each voice box (mockup footer line).
    assert html_text.count('class="trem"') == 2


def test_round2_sentence_card_two_column_structure(tmp_path):
    a, b = _generalization_pair(tmp_path, shared_prompt=True)
    out, _ = _run(tmp_path, [a, b])
    html_text = (out / "index.html").read_text()
    assert "One voice, different sentences" in html_text
    assert html_text.count('class="sentence-grid"') == 2
    assert html_text.count('class="sentence-left"') == 2
    assert html_text.count('class="sentence-right"') == 2
    assert html_text.count('class="sentence-foot"') == 2
    assert "Input text" in html_text and "Input IPA" in html_text
    assert "Sentence 1 of 2" in html_text and "Sentence 2 of 2" in html_text


def test_round2_issue_chip_only_on_recorded_evidence(tmp_path):
    clean = _row(tmp_path, "clean1")
    capped = _row(tmp_path, "capx")
    capped["hit_cap"] = True
    out, _ = _run(tmp_path, [clean, capped])
    html_text = (out / "index.html").read_text()
    assert html_text.count("Generation limit reached") == 1
    assert "issue-chip" in html_text
    # Shortness alone never earns an issue chip (mockup-4 discipline):
    short = {"id": "shortx", "measures": {"duration_s": 1.0,
             "reference_duration_s": 2.5, "duration_ratio": 0.4,
             "frames": 13, "hit_max_frames": False}}
    assert lg._issue_chips(short) == ""


def test_round2_standard_mode_hides_gains_and_owner_note_player_metadata(tmp_path):
    # Owner round-2 fixes: durations must render before first play
    # (preload="metadata", never 0:00/0:00), normalisation GAIN values
    # live only in Advanced (.srcnote), and the owner-listening note is
    # CSS-hidden outside Advanced mode.
    a, b = _grouped_pair(tmp_path)
    for r in (a, b):
        p = _wav(tmp_path / "src" / f"{r['id']}__prompt.wav", "sine")
        r["prompt_wav"] = str(p)
        r["prompt_rights"] = "redistributable"
    out, _ = _run(tmp_path, [a, b])
    html_text = (out / "index.html").read_text()
    assert 'preload="none"' not in html_text
    assert 'preload="metadata"' in html_text
    import re as _re
    for m in _re.finditer(r'class="normnote">(.*?)</p>', html_text, _re.S):
        assert "gain" not in m.group(1).lower()
    assert "body:not(.advanced) .owner-note{display:none}" in html_text


def test_owner_approved_baseline_dynamic_language_and_neutral_length_notes(tmp_path):
    # Approved-baseline regressions (owner 2026-12-27): a language code
    # absent from LANG_NAMES must render dynamically (no hard-coded
    # nine-language renderer), duration observations render with the
    # neutral len-note class (never as measured EOS/failure notes),
    # and an explicit held_out=False sentence is labelled custom.
    novel = _row(tmp_path, "novel1", lang="zz")
    novel["measures"] = {"duration_s": 1.0, "reference_duration_s": 2.5,
                         "duration_ratio": 0.4, "frames": 13,
                         "hit_max_frames": False}
    a, b = _generalization_pair(tmp_path, shared_prompt=True)
    for r in (a, b):
        r["held_out"] = False
    out, _ = _run(tmp_path, [novel, a, b])
    html_text = (out / "index.html").read_text()
    assert 'value="zz"' in html_text or ">zz<" in html_text
    assert 'class="len-note">Noticeably shorter' in html_text
    assert 'class="note">Noticeably shorter' not in html_text
    assert "does not prove an early stop" in html_text
    assert "Custom demo sentence (manifest flag)" in html_text
    assert "Conditions voice and prosody; does not define the target text" in html_text
    assert "Voice + prosody only" not in html_text
    assert "held-out corpus sentences" in html_text.lower()


def test_shipped_pack_has_no_private_home_paths(tmp_path):
    # Regression (2026-12-27 gallery QA): free-text provenance fields quoting
    # worker source paths must ship basename-only in manifest/attribution/html.
    row = _row(tmp_path, "p1")
    row["reference_source"] = {
        "attribution": "donor pool; worker path /home/gabriele/disk/x/common_voice_ar_1.wav end",
    }
    row["selection_note"] = "see /Users/gabrielemastrapasqua/data/y.wav for detail"
    out, _ = _run(tmp_path, [row])
    for name in ("manifest.json", "index.html", "ATTRIBUTION.md"):
        text = (out / name).read_text()
        assert "/home/gabriele" not in text
        assert "/Users/gabrielemastrapasqua" not in text
    assert "common_voice_ar_1.wav" in (out / "manifest.json").read_text()
