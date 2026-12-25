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
    assert html_text.count('class="demo-card"') == 1
    assert "Same text, different voices" in html_text
    assert "Bonjour le monde." in html_text
    assert "Human recording" in html_text
    assert "Voice A" in html_text and "Voice B" in html_text
    assert "2 · Voice cloning" in html_text
    assert '<svg class="wave"' in html_text
    assert "Pronunciation · not measured" in html_text  # uncalibrated: never a silent pass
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
    assert "Completeness · cut off at cap" in html_text
    assert "EOS · hit frame cap" in html_text
    assert "measured complete" not in html_text
    assert "EOS solved" not in html_text
