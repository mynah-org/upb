"""Held-out-segment table and panel builder (pure Python)."""
import importlib.util
import json
from pathlib import Path

XZ = Path(__file__).resolve().parents[1] / "experiments" / "r9" / "acq" / "xz"


def mod(name):
    spec = importlib.util.spec_from_file_location(name, XZ / f"{name}.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def system(tmp, name, marked, plain, calibration="validated"):
    d = tmp / name; d.mkdir()
    lines = []
    for member, phone, vals in (("marked", "zˤ", marked), ("plain", "z", plain)):
        for i, v in enumerate(vals):
            lines.append({"model": name, "filename": f"s{i:03d}", "seed": 11, "tok": i, "pair": "zˤ|z", "phone": phone, "member": member, "position": "medial",
                          "novelty": "all", "score": 1.0 if v else -1.0, "judged_marked": bool(v)})
    (d / "kab_tokens.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines), encoding="utf-8")
    cells = {f"{name}|zˤ|z|{ph}|*|all": {"pair": "zˤ|z", "phone": ph, "position": "*", "novelty": "all", "calibration": calibration} for ph in ("z", "zˤ")}
    cells[f"{name}|zˤ|z|z|initial|all"] = {"pair": "zˤ|z", "phone": "z", "position": "initial", "novelty": "all", "calibration": "not_tested"}
    (d / "kab_probe.json").write_text(json.dumps({"cells": cells}, ensure_ascii=False), encoding="utf-8")
    return f"{name}={d}"


def test_recall_and_false_alarm_are_separate_and_paired_differences_use_common_sentences(tmp_path, capsys):
    xt = mod("xz_table")
    seen = system(tmp_path, "SEEN", [1] * 30 + [0] * 10, [0] * 40)
    held = system(tmp_path, "HELD", [1] * 10 + [0] * 30, [1] * 4 + [0] * 36)
    out = tmp_path / "t.json"
    assert xt.main(["--pairs", "zˤ|z", "--against", "SEEN", "--json", str(out), seen, held]) == 0
    r = json.loads(out.read_text())["systems"]
    assert r["SEEN"]["zˤ|z"]["recall"]["rate"] == 0.75 and r["SEEN"]["zˤ|z"]["false_alarm"]["rate"] == 0.0
    h = r["HELD"]["zˤ|z"]
    assert h["recall"]["rate"] == 0.25 and h["false_alarm"]["rate"] == 0.1 and h["recall"]["tokens"] == 40
    assert abs(h["recall_minus_ref"]["diff"] + 0.5) < 1e-9 and h["recall_minus_ref"]["ci95"][1] < 0 and h["recall_minus_ref"]["items"] == 40
    assert abs(h["fa_minus_ref"]["diff"] - 0.1) < 1e-9
    assert "recall" in capsys.readouterr().out


def test_an_unvalidated_probe_cell_gives_inconclusive_and_no_rate(tmp_path, capsys):
    xt = mod("xz_table")
    s = system(tmp_path, "S", [1] * 5, [0] * 5, calibration="rejected")
    out = tmp_path / "t.json"
    assert xt.main(["--pairs", "zˤ|z,ðˤ|ð", "--json", str(out), s]) == 0
    r = json.loads(out.read_text())["systems"]["S"]
    assert r["zˤ|z"] == {"verdict": "INCONCLUSIVE", "calibration": "rejected"} and r["ðˤ|ð"]["calibration"] == "absent"
    assert "0." not in capsys.readouterr().out
    assert xt.main(["--against", "NOPE", s]) == 2


def test_panel_builder_keeps_every_row_with_the_segment_in_order_and_never_overwrites(tmp_path):
    bp = mod("build_xz_panel")
    src, out = tmp_path / "kab.jsonl", tmp_path / "p.jsonl"
    rows = [{"filename": f"f{i}", "ipa": ipa, "speaker": f"sp{i % 2}"} for i, ipa in enumerate(["azˤar", "azar", "zˤ zˤ", "sˤ"])]
    src.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    assert bp.main([str(src), "zˤ", str(out)]) == 0
    assert [json.loads(x)["filename"] for x in out.read_text(encoding="utf-8").splitlines()] == ["f0", "f2"]
    info = json.loads((tmp_path / "p.jsonl.info.json").read_text())
    assert info["rows"] == 2 and info["tokens"] == 3 and info["speakers"] == 1
    assert bp.main([str(src), "zˤ", str(out)]) == 6
    assert bp.main([str(src), "ʕ", str(tmp_path / "q.jsonl")]) == 4


def test_current_scorer_schema_is_read_with_real_reference_rates_and_unscored_tokens_left_out(tmp_path):
    xt = mod("xz_table")
    d = tmp_path / "N"; d.mkdir()
    rec = lambda model, role, f, sym, score, status="ok": {"rec": "token", "model": model, "role": role, "filename": f, "sym": sym, "status": status,   # noqa: E731
                                                            "scores": {"zˤ|z": score} if status == "ok" else {}}
    lines = [{"rec": "file", "model": "M", "role": "upb_true_cfg2", "filename": "a", "status": "ok"}, {"rec": "spans", "model": "M", "role": "upb_true_cfg2", "filename": "a"},
             {"rec": "file", "model": "M", "role": "upb_true_cfg2", "filename": "d", "status": "abstained_alignment"},
             rec("M", "upb_true_cfg2", "a", "zˤ", 2.0), rec("M", "upb_true_cfg2", "b", "zˤː", -1.0), rec("M", "upb_true_cfg2", "b", "z", -3.0),
             rec("M", "upb_true_cfg2", "c", "zˤ", 0.0, status="flagged_not_scored"), rec("M", "upb_true_cfg2", "c", "s", 5.0),
             rec("real_reference", "reference", "a", "zˤ", 4.0), rec("real_reference", "reference", "b", "z", -4.0)]
    (d / "kab_tokens.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines), encoding="utf-8")
    (d / "kab_probe.json").write_text(json.dumps({"cells": {"k": {"pair": "zˤ|z", "position": "*", "novelty": "all", "calibration": "validated"}}}), encoding="utf-8")
    out = tmp_path / "t.json"
    assert xt.main(["--pairs", "zˤ|z", "--json", str(out), f"M={d}"]) == 0
    assert json.loads(out.read_text())["systems"]["M"]["files_not_scored"] == {"abstained_alignment": 1}
    r = json.loads(out.read_text())["systems"]["M"]["zˤ|z"]
    assert r["recall"]["rate"] == 0.5 and r["recall"]["tokens"] == 2 and r["false_alarm"]["rate"] == 0.0 and r["false_alarm"]["tokens"] == 1
    assert r["real_recall"]["rate"] == 1.0 and r["real_false_alarm"]["rate"] == 0.0


def test_coverage_and_conservative_bounds_count_every_missing_token_against_the_system(tmp_path):
    """Owner instruction 2026-12-10: alignment coverage, paired common-sample result and a missing-sample sensitivity
    for every phonetic readout. Expected tokens = positions scored on the real recordings."""
    xt = mod("xz_table")

    def system(name, marked_hits, marked_scored, plain_fa, plain_scored, expected=10):
        d = tmp_path / name; d.mkdir()
        lines = []
        for j in range(expected):                                                    # real recordings: every position scored
            lines.append({"rec": "token", "model": "real_reference", "role": "reference", "filename": f"s{j}", "j": 0, "sym": "zˤ", "status": "ok", "scores": {"zˤ|z": 3.0}})
            lines.append({"rec": "token", "model": "real_reference", "role": "reference", "filename": f"s{j}", "j": 1, "sym": "z", "status": "ok", "scores": {"zˤ|z": -3.0}})
        for j in range(expected):
            ok = j < marked_scored
            lines.append({"rec": "file", "model": name, "role": "m", "filename": f"s{j}", "status": "ok" if ok else "abstained_alignment"})
            if ok:
                lines.append({"rec": "token", "model": name, "role": "m", "filename": f"s{j}", "j": 0, "sym": "zˤ", "status": "ok", "scores": {"zˤ|z": 1.0 if j < marked_hits else -1.0}})
            if j < plain_scored:
                lines.append({"rec": "token", "model": name, "role": "m", "filename": f"s{j}", "j": 1, "sym": "z", "status": "ok", "scores": {"zˤ|z": 1.0 if j < plain_fa else -1.0}})
        (d / "kab_tokens.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines), encoding="utf-8")
        (d / "kab_probe.json").write_text(json.dumps({"cells": {"k": {"pair": "zˤ|z", "position": "*", "novelty": "all", "calibration": "validated"}}}), encoding="utf-8")
        return f"{name}={d}"

    ref = system("REF", 8, 10, 0, 10)                         # everything scored: recall .8, FA 0
    arm = system("ARM", 6, 6, 1, 6)                           # 4 of 10 sentences not scored; perfect on the survivors
    out = tmp_path / "t.json"
    assert xt.main(["--pairs", "zˤ|z", "--against", "REF", "--json", str(out), arm, ref]) == 0
    r = json.loads(out.read_text())["systems"]
    a = r["ARM"]["zˤ|z"]
    assert a["recall"]["rate"] == 1.0 and a["recall_coverage"] == {"scored": 6, "expected": 10, "missing": 4, "coverage": 0.6,
                                                                    "rate_if_missing_judged_plain": 0.6, "rate_if_missing_judged_marked": 1.0}
    assert a["fa_coverage"]["rate_if_missing_judged_marked"] == 0.5 and abs(a["false_alarm"]["rate"] - 1 / 6) < 1e-9
    assert r["REF"]["zˤ|z"]["recall_coverage"]["coverage"] == 1.0 and r["ARM"]["files_not_scored"] == {"abstained_alignment": 4}
    lo, hi = a["recall_minus_ref_sensitivity"]
    assert abs(lo - (0.6 - 0.8)) < 1e-9 and abs(hi - (1.0 - 0.8)) < 1e-9      # all expected tokens: -.20 .. +.20, the sign is not determined
    assert a["recall_minus_ref"]["items"] == 6 and a["recall_minus_ref"]["diff"] == 0.0   # on the 6 common scored sentences both are perfect
    against, for_ = a["fa_minus_ref_sensitivity"]             # review of 2026-12-10 (finding 1): the first number is the one AGAINST the system
    assert abs(against - 0.5) < 1e-9 and abs(for_ - 0.1) < 1e-9 and against > for_ and a["sensitivity_order"][0] == "missing_against_system"


def _export(tmp_path, name, real, model, files=()):
    """real / model: {(file, j, sym): score or None (written with a not-scored status)}."""
    d = tmp_path / name; d.mkdir()
    lines = [{"rec": "file", "model": "x", "role": role, "filename": f, "status": st} for role, f, st in files]
    for role, toks in (("reference", real), ("m", model)):
        for (f, j, sym), sc in toks.items():
            lines.append({"rec": "token", "model": "x", "role": role, "filename": f, **({} if j is None else {"j": j}), "sym": sym,
                          "status": "ok" if sc is not None else "unlocated", "scores": {"zˤ|z": sc} if sc is not None else {}})
    (d / "kab_tokens.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines) + "\n", encoding="utf-8")
    (d / "kab_probe.json").write_text(json.dumps({"cells": {"k": {"pair": "zˤ|z", "position": "*", "novelty": "all", "calibration": "validated"}}}), encoding="utf-8")
    return f"{name}={d}"


def test_coverage_is_never_computed_against_the_models_own_tokens(tmp_path, capsys):
    """Review of 2026-12-10, findings 2 and 10: without scored real recordings the expected inventory was the model's
    own tokens (coverage 100 % whatever was lost); a scored token without a position, or a position scored twice,
    gave bounds above 1."""
    xt = mod("xz_table")
    model = {(f"s{i}", 0, "zˤ"): 1.0 for i in range(5)} | {(f"s{i}", 1, "z"): -1.0 for i in range(5)}
    real = {(f"s{i}", 0, "zˤ"): 2.0 for i in range(10)} | {(f"s{i}", 1, "z"): -2.0 for i in range(10)}
    out = tmp_path / "t.json"
    assert xt.main(["--pairs", "zˤ|z", "--json", str(out), _export(tmp_path, "NOREAL", {}, model)]) == 0
    r = json.loads(out.read_text())["systems"]["NOREAL"]["zˤ|z"]
    assert r["recall_coverage"] is None and r["fa_coverage"] is None and "not available" in capsys.readouterr().out
    nopos = dict(model); nopos[("s7", None, "zˤ")] = 1.0
    assert xt.main(["--pairs", "zˤ|z", "--json", str(out), _export(tmp_path, "NOPOS", real, nopos)]) == 0
    r = json.loads(out.read_text())["systems"]["NOPOS"]["zˤ|z"]
    assert r["recall_coverage"] is None and r["fa_coverage"]["coverage"] == 0.5
    assert xt.main(["--pairs", "zˤ|z", "--json", str(out), _export(tmp_path, "OK", real, model)]) == 0
    r = json.loads(out.read_text())["systems"]["OK"]["zˤ|z"]
    assert r["recall_coverage"]["coverage"] == 0.5 and r["recall_coverage"]["rate_if_missing_judged_marked"] == 1.0


def test_paired_sensitivity_uses_one_inventory_and_reports_unscored_real_recordings(tmp_path, capsys):
    """Review of 2026-12-10, finding 2: two systems whose exports score different real positions were compared on
    different denominators (and a width of zero was reported for tokens one of them had lost)."""
    xt = mod("xz_table")
    full = {(f"s{i}", 0, "zˤ"): 2.0 for i in range(10)} | {(f"s{i}", 1, "z"): -2.0 for i in range(10)}
    short = {k: v for k, v in full.items() if int(k[0][1:]) < 8}                 # this export's real recordings miss two sentences
    short[("s9", 0, "zˤ")] = None                                               # and one real token is present but not scored
    ref = _export(tmp_path, "REF", full, {k: (1.0 if k[2] == "zˤ" else -1.0) for k in full})          # recall 1, FA 0 on 10
    arm = _export(tmp_path, "ARM", short, {k: (1.0 if k[2] == "zˤ" else -1.0) for k in short if short[k] is not None},
                  files=[("reference", "s8", "abstained_unmapped")])            # perfect on its 8, nothing on the other 2
    out = tmp_path / "t.json"
    assert xt.main(["--pairs", "zˤ|z", "--against", "REF", "--json", str(out), arm, ref]) == 0
    r = json.loads(out.read_text())["systems"]
    a = r["ARM"]["zˤ|z"]
    assert a["recall_coverage"]["expected"] == 8 and a["recall_coverage"]["coverage"] == 1.0     # alone, against its own export's real recordings
    assert a["sensitivity_inventory"] == {"marked": 10, "plain": 10}
    lo, hi = a["recall_minus_ref_sensitivity"]
    assert abs(lo - (0.8 - 1.0)) < 1e-9 and abs(hi - 0.0) < 1e-9                # the two lost sentences count: -.20 .. 0, not 0 .. 0
    against, for_ = a["fa_minus_ref_sensitivity"]
    assert abs(against - 0.2) < 1e-9 and abs(for_ - 0.0) < 1e-9
    assert r["ARM"]["reference_not_scored"] == {"abstained_unmapped": 1, "token:unlocated": 1}
    assert "real recordings the probe could not score" in capsys.readouterr().out


def test_replacement_panel_takes_prompts_from_the_whole_manifest_and_marks_prompts_holding_the_segment(tmp_path):
    b = mod("build_xz_panel2")
    row = lambda f, spk, ipa: {"filename": f, "speaker": spk, "language": "kab", "ipa": ipa, "audio": str(tmp_path / f"{f}.wav")}   # noqa: E731
    rows = [row("a1", "A", "azˤa"), row("a2", "A", "aka"), row("a3", "A", "izˤi"),       # A: a prompt without the segment exists
            row("b1", "B", "uzˤu"), row("b2", "B", "ezˤe"),                               # B: only a prompt holding the segment
            row("c1", "C", "azˤ"),                                                         # C: no other recording
            row("d1", "D", "ozˤo"), row("d2", "D", "ozˤo"),                               # D: the other recording has the same text
            row("e1", "E", "aka")]
    out, info = b.build(rows, "zˤ")
    got = {r["filename"]: r for r in out}
    assert set(got) == {"a1", "a3", "b1", "b2"} and sorted(info["left_out_no_independent_prompt"]) == ["c1", "d1", "d2"]
    assert got["a1"]["prompt_filename"] == "a2" and got["a3"]["prompt_filename"] == "a2" and not got["a1"]["prompt_holds_segment"]
    assert got["b1"]["prompt_filename"] == "b2" and got["b1"]["prompt_holds_segment"] and info["rows_prompt_holds_segment"] == 2
    assert all(r["prompt_audio"] != r["audio"] and r["prompt_ipa"] != r["ipa"] for r in out) and info["rows_with_segment"] == 7
    src = tmp_path / "m.jsonl"; src.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    assert b.main([str(src), "zˤ", str(tmp_path / "p.jsonl")]) == 0 and b.main([str(src), "zˤ", str(tmp_path / "p.jsonl")]) == 6


def test_run_check_refuses_foreign_stale_empty_and_partly_scored_readouts(tmp_path):
    import hashlib
    rc = mod("xz_run_check")
    panel = tmp_path / "p.jsonl"; names = ["a", "b", "c"]
    panel.write_text("".join(json.dumps({"filename": n}) + "\n" for n in names))
    sha = hashlib.sha256(panel.read_bytes()).hexdigest()

    def make(d, **kw):
        out = tmp_path / d; (out / "kab").mkdir(parents=True)
        gen = {"status": kw.get("status", "COMPLETE"), "contract": {"checks": {k: "PASS" for k in rc.CHECKS}, "rows": {"manifest_sha256": kw.get("man", sha)}, "checkpoint": {"sha256": "CK"}},
               "records": [{"filename": n, "frames": kw.get("frames", 9), "wav_file": f"{n}.wav"} for n in kw.get("names", names)]}
        if kw.get("drop_check"):
            gen["contract"]["checks"].pop("generation_parity")
        (out / "kab" / "results.json").write_text(json.dumps(gen))
        (out / "kab_probe.json").write_text(json.dumps({"cells": {"x": 1}}))
        (out / "kab_tokens.jsonl").write_text("".join(json.dumps({"rec": "file", "role": "upb", "filename": n}) + "\n" for n in kw.get("scored", names))
                                               + json.dumps({"rec": "file", "role": "reference", "filename": "c"}) + "\n")
        return rc.problems(str(out), str(panel), kw.get("ck", "CK"), kw.get("go", False), size=lambda p: 5000, exists=lambda p: True)
    assert make("ok") == []
    assert len(make("status", status="CONTRACT_VIOLATION")) == 1 and len(make("man", man="other")) == 1 and len(make("ck", ck="other")) == 1
    assert len(make("rows", names=["a", "b"], scored=["a", "b"])) == 2 and len(make("dup", names=["a", "b", "b"])) == 1 and len(make("frames", frames=0)) == 1
    assert len(make("chk", drop_check=True)) == 1
    assert len(make("scored", scored=["a", "b"])) == 1 and make("scored_go", scored=["a"], go=True) == []          # the reference's record of c does not count


def test_direct_contrasts_are_paired_by_token_and_the_recovered_fraction_is_relative_to_the_parent(tmp_path):
    c = mod("xz2_contrasts")

    def system(name, marked, plain):
        d = tmp_path / name; d.mkdir()
        lines = []
        for role, mk, pl in (("reference", [1] * 20, [0] * 20), ("upb", marked, plain)):
            for sym, vals, off in (("zˤ", mk, 0), ("z", pl, 100)):
                for i, v in enumerate(vals):
                    if v is None:
                        continue
                    lines.append({"rec": "token", "role": role, "filename": f"f{i % 10}", "j": off + i, "sym": sym, "status": "ok", "scores": {"zˤ|z": 1.0 if v else -1.0}})
        (d / "kab_tokens.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines), encoding="utf-8")
        return c.load(str(d), "zˤ|z")
    inv, pe = system("pe", [1] * 4 + [0] * 16, [1] * 5 + [0] * 15)
    _, seen = system("seen", [1] * 20, [0] * 20)
    _, held = system("held", [1] * 12 + [0] * 8, [0] * 20)
    _, miss = system("miss", [1] * 12 + [None] * 8, [0] * 20)
    spk = {f"f{i}": f"s{i}" for i in range(10)}
    r = c.analyse({"H:parent": pe, "H:seen": seen, "H:heldout": held, "F:parent": pe, "F:seen": seen, "F:heldout": pe}, inv, spk, set(spk), "zˤ|z")
    assert r["inventory"]["marked_tokens"] == 20 and r["absolute"]["H:heldout"]["recall"]["rate"] == 0.6 and r["absolute"]["H:parent"]["false_alarm"]["rate"] == 0.25
    assert abs(r["recovered"]["H"]["fraction"] - 0.5) < 1e-9 and r["recovered"]["F"]["fraction"] == 0.0          # (0.6 - 0.2) / (1.0 - 0.2)
    d = r["direct"]["F - H"]
    assert abs(d["heldout_recall"]["diff"] + 0.4) < 1e-9 and d["heldout_recall"]["ci95"][1] < 0 and abs(d["parent_relative_gain_difference"]["diff"] + 0.4) < 1e-9
    r2 = c.analyse({"H:parent": pe, "H:seen": seen, "H:heldout": miss}, inv, spk, set(spk), "zˤ|z")
    a = r2["absolute"]["H:heldout"]["recall"]
    assert a["rate"] == 1.0 and a["scored"] == 12 and a["missing_conservative"] == 0.6                              # scored-only against the conservative bound
    b = r2["parent"]["H"]["heldout_minus_parent"]["recall"]
    assert b["missing_first"] == 8 and abs(b["missing_bounds"][0] - 0.4) < 1e-9 and abs(b["missing_bounds"][1] - 0.8) < 1e-9   # two-sided: all 8 missing as misses, or as hits
    d0 = r["absolute"]["H:heldout"]["discrimination"]
    assert abs(d0["recall_minus_fa"] - 0.6) < 1e-9 and d0["auc"] == 0.8 and r["absolute"]["H:parent"]["discrimination"]["recall_minus_fa"] < 0
    r3 = c.analyse({"A:parent": pe, "A:seen": seen, "A:heldout": pe, "H:parent": pe, "H:seen": seen, "H:heldout": held}, inv, spk, set(spk), "zˤ|z")
    assert r3["parent"]["H"] == r["parent"]["H"] and r3["recovered"]["H"] == r["recovered"]["H"]                          # intervals do not depend on which other systems are given
