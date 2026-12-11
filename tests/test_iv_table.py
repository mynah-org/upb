"""iv_table.py: rates under an intervention, coverage and paired differences on synthetic token exports (pure)."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("iv_table", ROOT / "experiments" / "r9" / "next" / "iv_table.py")
T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)
PAIR = "zˤ|z"


def export(path, system):
    """20 marked tokens and 10 plain ones on real speech; `system` gives the score of each token or None (unread)."""
    rows = []
    for i in range(30):
        sym = "zˤ" if i < 20 else "z"
        base = {"rec": "token", "filename": f"f{i}", "j": 0, "sym": sym, "status": "ok"}
        rows.append({**base, "model": "real_reference", "role": "reference", "scores": {PAIR: 5.0 if sym == "zˤ" else -5.0}})
        s = system(i, sym)
        rows.append({**base, "model": "S", "role": "x", **({"scores": {PAIR: s}} if s is not None else {"status": "flagged", "scores": {}})})
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def run(tmp_path, **systems):
    panel = tmp_path / "panel.jsonl"
    panel.write_text("".join(json.dumps({"filename": f"f{i}", "speaker": f"s{i % 15}"}) + "\n" for i in range(30)))
    args = []
    for name, fn in systems.items():
        export(tmp_path / f"{name}.jsonl", fn)
        args.append(f"{name}={tmp_path / (name + '.jsonl')}")
    out = tmp_path / "out.json"
    assert T.main([str(panel), str(out), PAIR] + args) == 0
    return json.loads(out.read_text())


def test_a_removal_that_unmarks_every_token_reads_as_the_full_drop_with_no_unread_token(tmp_path):
    r = run(tmp_path, untouched=lambda i, s: 3.0 if s == "zˤ" and i < 16 else -3.0, removed=lambda i, s: -3.0)
    m = r["members"]["marked"]
    assert r["reference"] == "untouched" and m["inventory"] == 20 and m["speakers"] == 15
    assert m["systems"]["untouched"]["rate"] == 0.8 and m["systems"]["removed"]["rate"] == 0.0
    v = m["systems"]["removed"]["vs_reference"]
    assert v["common_tokens"] == 20 and v["diff"] == -0.8 and v["ci95"][1] < 0 and v["unread_change"] == 0
    assert r["members"]["plain"]["systems"]["removed"]["rate"] == 0.0


def test_unread_tokens_are_counted_and_bound_the_rate_on_both_sides(tmp_path):
    """A destroyed token the probe cannot score is not a 'not marked' token: it is reported, and the bounds show it."""
    r = run(tmp_path, untouched=lambda i, s: 3.0, garbled=lambda i, s: None if i < 10 else 3.0)
    g = r["members"]["marked"]["systems"]["garbled"]
    assert g["scored"] == 10 and g["unread"] == 10 and g["rate"] == 1.0
    assert g["rate_if_unread_not_marked"] == 0.5 and g["rate_if_unread_marked"] == 1.0
    v = g["vs_reference"]
    assert v["common_tokens"] == 10 and v["diff"] == 0.0 and v["unread_change"] == 10 and v["unread_here_only"] == 10 and v["unread_in_reference_only"] == 0
    assert v["diff_bounds_with_unread"] == [-0.5, 0.0]                      # the ten unread tokens could all be "not marked"


def test_unread_tokens_on_different_sides_do_not_cancel(tmp_path):
    """The reference misses five tokens, the intervened system five others: the net change of the unread count is
    zero, and both sides are still reported."""
    r = run(tmp_path, untouched=lambda i, s: None if i < 5 else 3.0, iv=lambda i, s: None if 5 <= i < 10 else -3.0)
    v = r["members"]["marked"]["systems"]["iv"]["vs_reference"]
    assert v["unread_change"] == 0 and v["unread_here_only"] == 5 and v["unread_in_reference_only"] == 5 and v["common_tokens"] == 10 and v["diff"] == -1.0
    assert v["diff_bounds_with_unread"] == [-1.0, -0.5]


def test_exports_with_no_common_token_are_refused(tmp_path):
    panel = tmp_path / "panel.jsonl"
    panel.write_text(json.dumps({"filename": "other", "speaker": "s"}) + "\n")
    export(tmp_path / "a.jsonl", lambda i, s: 1.0); export(tmp_path / "b.jsonl", lambda i, s: 1.0)
    assert T.main([str(panel), str(tmp_path / "o.json"), PAIR, f"a={tmp_path / 'a.jsonl'}", f"b={tmp_path / 'b.jsonl'}"]) == 4


def test_a_panel_with_only_plain_tokens_gives_the_plain_member_alone(tmp_path):
    panel = tmp_path / "panel.jsonl"
    panel.write_text("".join(json.dumps({"filename": f"f{i}", "speaker": f"s{i}"}) + "\n" for i in range(20, 30)))
    export(tmp_path / "a.jsonl", lambda i, s: -1.0)
    export(tmp_path / "b.jsonl", lambda i, s: 1.0 if i % 2 else -1.0)
    out = tmp_path / "o.json"
    assert T.main([str(panel), str(out), PAIR, f"null={tmp_path / 'a.jsonl'}", f"inject={tmp_path / 'b.jsonl'}"]) == 0
    r = json.loads(out.read_text())
    assert r["members"]["marked"]["inventory"] == 0 and r["members"]["plain"]["inventory"] == 10
    assert r["members"]["plain"]["systems"]["inject"]["vs_reference"]["diff"] == 0.5
    assert T.main([str(panel), str(out), PAIR, f"null={tmp_path / 'a.jsonl'}"]) in (2, 6)        # refuses to overwrite / too few systems


def test_an_export_with_a_smaller_reference_inventory_is_refused_unless_declared(tmp_path):
    """An unfinished scoring holds fewer reference tokens: it must not shrink every system's inventory silently."""
    panel = tmp_path / "panel.jsonl"
    panel.write_text("".join(json.dumps({"filename": f"f{i}", "speaker": f"s{i % 15}"}) + "\n" for i in range(30)))
    export(tmp_path / "a.jsonl", lambda i, s: 1.0); export(tmp_path / "b.jsonl", lambda i, s: 1.0)
    rows = [x for x in (tmp_path / "b.jsonl").read_text().splitlines() if json.loads(x)["filename"] not in ("f0", "f1", "f25")]
    (tmp_path / "b.jsonl").write_text("\n".join(rows) + "\n")
    args = [str(panel), str(tmp_path / "o.json"), PAIR, f"a={tmp_path / 'a.jsonl'}", f"b={tmp_path / 'b.jsonl'}"]
    assert T.main(args) == 5 and not (tmp_path / "o.json").exists()
    assert T.main(args + ["--common-inventory"]) == 0
    t = json.loads((tmp_path / "o.json").read_text())
    assert t["tokens_dropped_from_the_inventory"] == 3 and t["reference_inventory_per_export"] == {"a": 30, "b": 27}
    assert t["members"]["marked"]["inventory"] == 18 and t["members"]["plain"]["inventory"] == 9
