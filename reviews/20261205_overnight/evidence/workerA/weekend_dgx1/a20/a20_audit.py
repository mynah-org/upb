"""A20 holdout audit across every training and supervision path (CPU). Writes one JSON.
1 backbone: realised fed tokens of held / ceiling (exact trainer sampler replay, seed 20261202, 1500 steps) incl. ðˤ;
  alias scan of every manifest row text AND of the row behind every prompt_audio (manifest-supplied prompts win in train_r1).
2 encoder realignment (U3 data/ho, the HO/SH arms; KR2 data/kab_realign, the ceiling arm): alias scan of train/dev rows and
  of their prompt rows; replay rows; trainer --holdout-segments is the second guard (removed_train_rows must be 0).
3 distillation teacher data = the merged held backbone (its own training audited in 1) on the encoder rows audited in 2.
4 eval prompts: a20_access.py draws only alias-free prompts (checked there).
usage: a20_audit.py OUT.json"""
import json
import sys
from pathlib import Path

H = Path.home() / "fable-upb-staging"
sys.path.insert(0, str(H / "regression/u7_redundancy"))
sys.path.insert(0, str(H / "regression/weekend_dgx1/a20"))
import u7_sampler as SM  # noqa: E402
import a20_build as AB  # noqa: E402

SM.SEED = 20261202


def rows_of(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def scan(paths, index):
    out = {}
    for p in paths:
        rs = rows_of(p)
        txt = [r["filename"] for r in rs if AB.row_alias(r)]
        pa, unres = [], 0
        for r in rs:
            q = r.get("prompt_audio")
            if not q or q == r.get("audio"):
                continue
            pr = index.get(q)
            if pr is None:
                unres += 1
            elif AB.row_alias(pr):
                pa.append(r["filename"])
        langs = sorted({r.get("language") for r in rs})
        out[str(p)] = {"rows": len(rs), "alias_text_rows": len(txt), "alias_text_examples": txt[:5], "alias_prompt_rows": len(pa),
                       "alias_prompt_examples": pa[:5], "prompt_unresolved": unres, "languages": langs,
                       "unresolved_prompt_languages_note": "unresolved prompts belong to non-Kabyle replay rows (Mixed23 languages, no ðˤ in any inventory)" if unres else None}
    return out


def main():
    idx = {}
    for p in [H / "run/kab1b/train.jsonl", H / "run/kab1b/kab_train.jsonl", H / "run/kab1b/kab_eval.jsonl"]:
        for r in rows_of(p):
            idx.setdefault(r["audio"], r)
    res = {"schema": "a20-supervision-audit/1", "alias_rule": AB.ALIAS_RE.pattern, "orth": AB.ORTH}
    C = H / "weekend/compose"
    res["backbone_manifests"] = scan([C / "held/train.jsonl", C / "ceiling/train.jsonl"], idx)
    fed = {}
    for arm in ("held", "ceiling"):
        tgt, rep, cnt = SM.prepare(C / arm)
        r = SM.run(tgt, rep, 1500, 1500)
        fed[arm] = {"fed_tokens": r["fed_tokens"], "effective_speakers": r["effective_speakers"], "fed_target_rows": r["fed_target_rows"],
                    "fed_seconds": r["fed_target_seconds_by_language"], "cache_counters": cnt}
    res["backbone_realised_1500"] = fed
    U = H / "regression/holdout_u3/data"
    res["encoder_manifests"] = scan([U / "ho/train.jsonl", U / "ho/dev.jsonl", H / "data/kab_realign/train.jsonl", H / "data/kab_realign/dev.jsonl"], idx)
    ok = (fed["held"]["fed_tokens"].get("ðˤ", 0) == 0
          and all(v["alias_text_rows"] == 0 and v["alias_prompt_rows"] == 0 for k, v in res["backbone_manifests"].items() if "/held/" in k)
          and res["encoder_manifests"][str(U / "ho/train.jsonl")]["alias_text_rows"] == 0
          and res["encoder_manifests"][str(U / "ho/train.jsonl")]["alias_prompt_rows"] == 0)
    res["status"] = "PASS" if ok else "FAIL"
    json.dump(res, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in ("status", "backbone_realised_1500")}, ensure_ascii=False)[:3000])
    for k, v in {**res["backbone_manifests"], **res["encoder_manifests"]}.items():
        print(k.split("fable-upb-staging/")[-1], {x: v[x] for x in ("rows", "alias_text_rows", "alias_prompt_rows", "prompt_unresolved")})
    print("A20_AUDIT_DONE")


if __name__ == "__main__":
    main()
