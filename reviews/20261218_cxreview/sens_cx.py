#!/usr/bin/env python3
"""Independent sensitivity audit for the DE c|x cell (CPU, pure stdlib reading of
contrast_export rows; no model, no audio). Ports experiments/r9/next/identity_calib.py
feature()/best_threshold()/half() verbatim for the --one-vs-rest c-positive rule.

Modes:
  sweep    NAME=GEN.jsonl[:REC.json] ...   threshold grid +-0.30 around both fitted
                                            thresholds (step 0.05) + per-arm diagnostics
  paired   LABEL=ARM.jsonl|PARENT.jsonl ...  McNemar + file/speaker cluster bootstrap
  thrboot  REAL.jsonl PANEL.jsonl CODEC.jsonl  reproduce both thresholds, plateau,
                                            swapped-half threshold, speaker-bootstrap
                                            distribution of best_threshold on fit half
  poolcount MANIFEST.jsonl ...             c/x token counts (STIT expected_phones,
                                            exact-seg semantics of count_cells/exporter)

Usage: sens_cx.py MODE --out CSV [mode args]
All modes append rows (with a `section` column) to --out CSV (header written if new).
"""
from __future__ import annotations
import argparse, collections, csv, hashlib, json, math, os, random, sys, unicodedata
from pathlib import Path

REAL_T = -3.849728683351119
CODEC_T = -3.716781217791177
# swapped-half fitted thresholds measured by thrboot mode in this audit (fit half1):
SWAP_REAL_T = -2.635537
SWAP_CODEC_T = -2.186845
NO_EVIDENCE = -1e9
FLOOR = 0.001


def half(speaker):
    return int(hashlib.sha256(("identity-calib:" + str(speaker)).encode()).hexdigest(), 16) % 2


def feature(r):
    """identity_calib.feature, ONE_VS_REST=True, pos=['ç'] (neg unused in ovr)."""
    mp = r.get("max_post")
    if not isinstance(mp, dict):
        return None
    floor = float(r.get("max_post_floor") or FLOOR)
    p = max([float(mp.get("ç", 0.0))] + [0.0])
    if p < floor:
        return NO_EVIDENCE
    n = max([float(v) for k, v in mp.items() if k != "ç"] + [floor])
    return math.log(p) - math.log(n)


def load_rows(spec):
    seen, rows = set(), []
    for f in str(spec).split("+"):
        for x in open(f, encoding="utf-8"):
            if x.strip():
                r = json.loads(x)
                k = (r.get("filename"), r.get("j"))
                if k not in seen:
                    seen.add(k)
                    rows.append(r)
    return rows


def emit(out_path, rows):
    existing = []
    fields = []
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        with open(out_path, encoding="utf-8") as fh:
            rd = csv.DictReader(fh)
            fields = list(rd.fieldnames or [])
            existing = list(rd)
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in existing + rows:
            w.writerow(r)


def cap_files(rec_path):
    if not rec_path:
        return set()
    d = json.load(open(rec_path, encoding="utf-8"))
    items = d.get("items", []) if isinstance(d, dict) else d
    return {str(it.get("filename")) for it in items if it.get("hit_max_frames")}


def cmd_sweep(a):
    out_rows = []
    offsets = [round(-0.30 + 0.05 * i, 10) for i in range(13)]
    grid = {}  # threshold -> tag (prefer exact tags)
    for center_name, center in (("real", REAL_T), ("codec", CODEC_T)):
        for off in offsets:
            t = center + off
            grid.setdefault(round(t, 10), []).append(f"{center_name}{off:+.2f}")
    grid.setdefault(round(SWAP_REAL_T, 10), []).append("swap_real(fit1)")
    grid.setdefault(round(SWAP_CODEC_T, 10), []).append("swap_codec(fit1)")
    for spec in a.arm:
        name, rest = spec.split("=", 1)
        parts = rest.split(":")
        gen_path, rec_path = parts[0], (parts[1] if len(parts) > 1 else None)
        rows = load_rows(gen_path)
        caps = cap_files(rec_path)
        by_seg = {}
        for seg in ("ç", "x"):
            toks = [r for r in rows if str(r.get("sym", "")).replace("ː", "") == seg]
            feats = [(feature(r), r) for r in toks]
            read = [(f, r) for f, r in feats if f is not None]
            by_seg[seg] = {
                "selected": len(toks), "read": len(read),
                "unread": len(toks) - len(read),
                "noevidence": sum(1 for f, _ in read if f == NO_EVIDENCE),
                "feats": feats,
                "files": {str(r.get("filename")) for _, r in read},
                "speakers": {str(r.get("speaker")) for _, r in read},
                "status": collections.Counter(str(r.get("status")) for r in toks),
                "cap_files": caps & {str(r.get("filename")) for _, r in read},
                "cap_tokens": sum(1 for _, r in read if str(r.get("filename")) in caps),
            }
        for seg in ("ç", "x"):
            d = by_seg[seg]
            judged_real = sum(1 for f, _ in d["feats"] if f is not None and f >= REAL_T)
            out_rows.append({
                "section": "diag", "arm": name, "seg": seg,
                "n_selected": d["selected"], "n_read": d["read"], "n_unread": d["unread"],
                "n_noevidence": d["noevidence"], "judged_at_real_t": judged_real,
                "files_with_seg_read": len(d["files"]),
                "speakers_with_seg_read": len(d["speakers"]),
                "cap_files_with_seg": len(d["cap_files"]), "tokens_in_cap_files": d["cap_tokens"],
                "status_ok": d["status"].get("ok", 0),
                "status_other": sum(v for k, v in d["status"].items() if k != "ok"),
                "judged_in_cap_files_real_t": sum(
                    1 for f, r in d["feats"] if f is not None and f >= REAL_T
                    and str(r.get("filename")) in caps),
            })
        # per-file x-token concentration
        xfiles = collections.Counter(str(r.get("filename")) for f, r in by_seg["x"]["feats"] if f is not None)
        xspeakers = collections.Counter(str(r.get("speaker")) for f, r in by_seg["x"]["feats"] if f is not None)
        out_rows.append({
            "section": "diag", "arm": name, "seg": "x_concentration",
            "x_files": len(xfiles), "x_max_tokens_one_file": max(xfiles.values()) if xfiles else 0,
            "x_speakers": len(xspeakers),
            "x_max_tokens_one_speaker": max(xspeakers.values()) if xspeakers else 0,
            "x_tokens_top_speaker_share": round(max(xspeakers.values()) / sum(xspeakers.values()), 4) if xspeakers else "",
        })
        for t in sorted(grid):
            res = {}
            for seg in ("ç", "x"):
                d = by_seg[seg]
                read = [(f, r) for f, r in d["feats"] if f is not None]
                j = sum(1 for f, _ in read if f >= t)
                share_read = j / len(read) if read else float("nan")
                share_sel = j / d["selected"] if d["selected"] else float("nan")
                res[seg] = (j, share_read, share_sel)
            rec_pass = res["ç"][1] >= 0.95
            fa_pass = res["x"][1] <= 0.05
            out_rows.append({
                "section": "sweep", "arm": name, "threshold": f"{t:.4f}",
                "threshold_tag": ";".join(grid[t]),
                "c_judged": res["ç"][0], "c_read": by_seg["ç"]["read"],
                "c_share_read": round(res["ç"][1], 4), "c_share_selected": round(res["ç"][2], 4),
                "c_recall_pass": int(rec_pass),
                "x_judged": res["x"][0], "x_read": by_seg["x"]["read"],
                "x_share_read": round(res["x"][1], 4), "x_share_selected": round(res["x"][2], 4),
                "x_fa_pass": int(fa_pass),
                "cell_pass": int(rec_pass and fa_pass),
            })
    emit(a.out, out_rows)
    print(f"sweep: {len(out_rows)} rows -> {a.out}")


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    s = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2 * s)


def cmd_paired(a):
    rng = random.Random(20261218)
    out_rows = []
    for spec in a.pair:
        label, rest = spec.split("=", 1)
        arm_path, parent_path = rest.split("@")
        def tokmap(path):
            m = {}
            for r in load_rows(path):
                m[(str(r.get("filename")), r.get("j"))] = r
            return m
        arm, par = tokmap(arm_path), tokmap(parent_path)
        for tname, t in (("real", REAL_T), ("codec", CODEC_T)):
            for seg in ("ç", "x"):
                common = []
                for k, r in arm.items():
                    if k not in par:
                        continue
                    if str(r.get("sym", "")).replace("ː", "") != seg:
                        continue
                    fa, fp = feature(r), feature(par[k])
                    if fa is None or fp is None:
                        continue
                    common.append((str(r.get("filename")), str(r.get("speaker")), int(fa >= t), int(fp >= t)))
                b = sum(1 for _, _, x, y in common if x == 1 and y == 0)  # arm only
                c = sum(1 for _, _, x, y in common if x == 0 and y == 1)  # parent only
                n = len(common)
                ja = sum(x for _, _, x, _ in common)
                jp = sum(y for _, _, _, y in common)
                row = {
                    "section": "paired", "pair": label, "threshold_rule": tname,
                    "seg": seg, "n_common_read": n, "arm_judged": ja, "parent_judged": jp,
                    "delta_share_arm_minus_parent": round((ja - jp) / n, 4) if n else "",
                    "discord_arm_only": b, "discord_parent_only": c,
                    "mcnemar_exact_p": round(mcnemar_exact(b, c), 4) if n else "",
                }
                for unit_name, unit_idx in (("file", 0), ("speaker", 1)):
                    units = collections.defaultdict(list)
                    for tok in common:
                        units[(tok[unit_idx])].append(tok)
                    keys = sorted(units)
                    diffs = []
                    for _ in range(a.boot):
                        sa = sp = nn = 0
                        for _ in range(len(keys)):
                            grp = units[keys[rng.randrange(len(keys))]]
                            nn += len(grp)
                            sa += sum(x for _, _, x, _ in grp)
                            sp += sum(y for _, _, _, y in grp)
                        diffs.append((sa - sp) / nn if nn else 0.0)
                    diffs.sort()
                    lo = diffs[int(0.025 * len(diffs))]
                    hi = diffs[int(0.975 * len(diffs)) - 1]
                    row[f"{unit_name}_cluster_ci_lo"] = round(lo, 4)
                    row[f"{unit_name}_cluster_ci_hi"] = round(hi, 4)
                    row[f"{unit_name}_units"] = len(keys)
                out_rows.append(row)
    emit(a.out, out_rows)
    print(f"paired: {len(out_rows)} rows -> {a.out}")


def best_threshold(pos, neg):
    best = (-1.0, 0.0)
    for t in sorted(set(pos + neg)):
        s = sum(v >= t for v in pos) / len(pos) + sum(v < t for v in neg) / len(neg)
        if s > best[0]:
            best = (s, t)
    return best[1]


def plateau(pos, neg):
    scored = []
    for t in sorted(set(pos + neg)):
        s = sum(v >= t for v in pos) / len(pos) + sum(v < t for v in neg) / len(neg)
        scored.append((s, t))
    mx = max(s for s, _ in scored)
    ts = [t for s, t in scored if s == mx]
    eps_ranges = {}
    for eps in (0.002, 0.005, 0.01, 0.02):
        ets = [t for s, t in scored if s >= mx - eps]
        eps_ranges[eps] = (min(ets), max(ets))
    return min(ts), max(ts), mx, eps_ranges


def fit_data(rows, spk):
    data = {0: {"pos": [], "neg": []}, 1: {"pos": [], "neg": []}}
    by_spk = collections.defaultdict(list)  # (half, speaker, cls) -> feats
    for r in rows:
        if not (r.get("condition") == "original" or r.get("role") == "reference"):
            continue
        s = str(r.get("sym", "")).replace("ː", "")
        cls = "pos" if s == "ç" else "neg" if s == "x" else None
        v = feature(r)
        if cls is None or v is None:
            continue
        sp = spk.get(str(r.get("filename")))
        if sp is None or sp == "None":
            continue
        h = half(sp)
        data[h][cls].append(v)
        by_spk[(h, str(sp), cls)].append(v)
    return data, by_spk


def cmd_thrboot(a):
    spk = {}
    for x in open(a.panel, encoding="utf-8"):
        if x.strip():
            r = json.loads(x)
            spk[str(r["filename"])] = str(r.get("speaker"))
    rng = random.Random(20261218)
    out_rows = []
    for label, path in (("real", a.real), ("codec", a.codec)):
        rows = load_rows(path)
        # codec rows: speaker via panel map (codec panel subset of real panel filenames)
        data, by_spk = fit_data(rows, spk)
        for fit_half in (0, 1):
            rep_half = 1 - fit_half
            fit, rep = data[fit_half], data[rep_half]
            t = best_threshold(fit["pos"], fit["neg"])
            plo, phi, mx, eps_ranges = plateau(fit["pos"], fit["neg"])
            sens = sum(v >= t for v in rep["pos"]) / len(rep["pos"])
            spec = sum(v < t for v in rep["neg"]) / len(rep["neg"])
            row = {
                "section": "thrboot", "set": label, "fit_half": fit_half,
                "fit_pos": len(fit["pos"]), "fit_neg": len(fit["neg"]),
                "rep_pos": len(rep["pos"]), "rep_neg": len(rep["neg"]),
                "threshold": round(t, 6), "plateau_lo": round(plo, 6), "plateau_hi": round(phi, 6),
                "plateau_width": round(phi - plo, 6), "fit_best_sens_plus_spec": round(mx, 4),
                "rep_recall": round(sens, 4), "rep_fa": round(1 - spec, 4),
                "eps002_lo": round(eps_ranges[0.002][0], 4), "eps002_hi": round(eps_ranges[0.002][1], 4),
                "eps005_lo": round(eps_ranges[0.005][0], 4), "eps005_hi": round(eps_ranges[0.005][1], 4),
                "eps01_lo": round(eps_ranges[0.01][0], 4), "eps01_hi": round(eps_ranges[0.01][1], 4),
                "eps02_lo": round(eps_ranges[0.02][0], 4), "eps02_hi": round(eps_ranges[0.02][1], 4),
            }
            speakers = sorted({sp for (h, sp, _) in by_spk if h == fit_half})
            boots = []
            for _ in range(a.boot):
                pos, neg = [], []
                for _ in range(len(speakers)):
                    sp = speakers[rng.randrange(len(speakers))]
                    pos += by_spk.get((fit_half, sp, "pos"), [])
                    neg += by_spk.get((fit_half, sp, "neg"), [])
                if pos and neg:
                    boots.append(best_threshold(pos, neg))
            boots.sort()
            if boots:
                row["boot_n"] = len(boots)
                row["boot_median"] = round(boots[len(boots) // 2], 4)
                row["boot_p025"] = round(boots[int(0.025 * len(boots))], 4)
                row["boot_p975"] = round(boots[int(0.975 * len(boots)) - 1], 4)
                row["boot_iqr_lo"] = round(boots[int(0.25 * len(boots))], 4)
                row["boot_iqr_hi"] = round(boots[int(0.75 * len(boots)) - 1], 4)
            out_rows.append(row)
            print(label, "fit_half", fit_half, row)
    emit(a.out, out_rows)


def cmd_poolcount(a):
    sys.path.insert(0, a.stit_src)
    from stit.ctc_tail import expected_phones
    def count_ipa(text):
        n_c = n_x = 0
        base_extra = collections.Counter()
        for w in str(text).split():
            for p in expected_phones(w):
                seg = unicodedata.normalize("NFC", str(p))
                if seg == "ç":
                    n_c += 1
                elif seg == "x":
                    n_x += 1
                else:
                    b = unicodedata.normalize("NFD", seg.replace("ː", "").replace("ˑ", ""))[0] if seg else ""
                    if b in ("ç", "x"):
                        base_extra[seg] += 1
        return n_c, n_x, base_extra
    out_rows = []
    seen_by_label = {}
    for spec in a.manifest:
        label, path = spec.split("=", 1)
        kind = "ipa" if "v3a" not in path else "v3a"
        files = set()
        rows_n = speakers = 0
        spk_set = set()
        n_c = n_x = 0
        extra = collections.Counter()
        dur_ok_c = dur_ok_x = dur_ok_rows = 0
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if kind == "v3a":
                p = str(r.get("path", ""))
                if "mls_dev/audio/" not in p:
                    continue
                text = r.get("transcript", "")
                base = Path(p).name[:-5] if p.endswith(".flac") else Path(p).stem
                fn = f"de__{base}"
                reader = base.split("_")[0]
                dur = float(r.get("duration", 0) or 0)
            else:
                text = r.get("ipa", "")
                fn = str(r.get("filename", ""))
                reader = str(r.get("speaker", ""))
                dur = float(r.get("duration", 0) or 0)
            if fn in files:
                continue
            files.add(fn)
            rows_n += 1
            spk_set.add(reader)
            c, x, ex = count_ipa(text)
            n_c += c
            n_x += x
            extra.update(ex)
            if a.dur_min <= dur <= a.dur_max:
                dur_ok_rows += 1
                dur_ok_c += c
                dur_ok_x += x
        seen_by_label[label] = files
        out_rows.append({
            "section": "poolcount", "manifest": label, "kind": kind, "path": path,
            "rows_dedup": rows_n, "speakers": len(spk_set),
            "c_tokens": n_c, "x_tokens": n_x,
            "c_tokens_dur_ok": dur_ok_c, "x_tokens_dur_ok": dur_ok_x, "rows_dur_ok": dur_ok_rows,
            "base_variant_extra": dict(extra),
        })
    labels = list(seen_by_label)
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            out_rows.append({
                "section": "pool_overlap", "a": labels[i], "b": labels[j],
                "overlap_files": len(seen_by_label[labels[i]] & seen_by_label[labels[j]]),
            })
    emit(a.out, out_rows)
    print(f"poolcount: {len(out_rows)} rows -> {a.out}")


def cmd_poolsubset(a):
    sys.path.insert(0, a.stit_src)
    from stit.ctc_tail import expected_phones
    report = json.load(open(a.report, encoding="utf-8"))
    eval_readers = {str(x) for x in report.get("eval_readers", [])}
    excl = set()
    for path in a.exclude:
        kind = "v3a" if "v3a" in path else "ipa"
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if kind == "v3a":
                p = str(r.get("path", ""))
                if "mls_dev/audio/" in p:
                    excl.add(f"de__{Path(p).name[:-5]}")
            else:
                excl.add(str(r.get("filename", "")))
    out_rows = []
    for label, path in (s.split("=", 1) for s in a.pool):
        stats = collections.Counter()
        readers_all, readers_eval = set(), set()
        seen = set()
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            p = str(r.get("path", ""))
            if "mls_dev/audio/" not in p:
                continue
            base = Path(p).name[:-5]
            fn = f"de__{base}"
            if fn in seen:
                continue
            seen.add(fn)
            reader = base.split("_")[0]
            readers_all.add(reader)
            dur = float(r.get("duration", 0) or 0)
            if reader in eval_readers:
                readers_eval.add(reader)
                if fn in excl:
                    stats["eval_reader_excluded_files"] += 1
                    continue
                stats["eval_reader_kept_files"] += 1
                c = x = 0
                for w in str(r.get("transcript", "")).split():
                    for seg0 in expected_phones(w):
                        seg = unicodedata.normalize("NFC", str(seg0))
                        if seg == "ç":
                            c += 1
                        elif seg == "x":
                            x += 1
                stats["kept_c"] += c
                stats["kept_x"] += x
                if a.dur_min <= dur <= a.dur_max:
                    stats["kept_dur_ok_files"] += 1
                    stats["kept_dur_ok_c"] += c
                    stats["kept_dur_ok_x"] += x
            else:
                stats["other_reader_files"] += 1
        out_rows.append({
            "section": "poolsubset", "pool": label, "path": path,
            "eval_readers_n": len(eval_readers),
            "readers_all_de": len(readers_all), "readers_eval_present": len(readers_eval),
            "excluded_files_n": len(excl),
            "eval_reader_excluded_files": stats["eval_reader_excluded_files"],
            "eval_reader_kept_files": stats["eval_reader_kept_files"],
            "kept_c": stats["kept_c"], "kept_x": stats["kept_x"],
            "kept_dur_ok_files": stats["kept_dur_ok_files"],
            "kept_dur_ok_c": stats["kept_dur_ok_c"], "kept_dur_ok_x": stats["kept_dur_ok_x"],
            "other_reader_files": stats["other_reader_files"],
            "dur_min": a.dur_min, "dur_max": a.dur_max,
        })
    emit(a.out, out_rows)
    print(f"poolsubset: {len(out_rows)} rows -> {a.out}")


def cmd_pdist(a):
    out_rows = []
    bins = [(0.0, 0.001), (0.001, 0.01), (0.01, 0.05), (0.05, 0.2), (0.2, 0.5), (0.5, 1.01)]
    for spec in a.arm:
        name, path = spec.split("=", 1)
        rows = load_rows(path)
        for seg in ("ç", "x"):
            toks = [r for r in rows if str(r.get("sym", "")).replace("ː", "") == seg]
            recs = []
            for r in toks:
                f = feature(r)
                if f is None:
                    continue
                mp = r.get("max_post") or {}
                pc = float(mp.get("ç", 0.0))
                recs.append((pc, int(f >= REAL_T), int(f >= CODEC_T)))
            for lo, hi in bins:
                sel = [x for x in recs if lo <= x[0] < hi]
                out_rows.append({
                    "section": "pdist", "arm": name, "seg": seg,
                    "pc_bin": f"[{lo},{hi})", "n": len(sel),
                    "judged_pos_real_t": sum(x[1] for x in sel),
                    "judged_pos_codec_t": sum(x[2] for x in sel),
                })
            judged_x = sorted(pc for pc, j, _ in recs if j) if seg == "x" else []
            if judged_x:
                out_rows.append({
                    "section": "pdist", "arm": name, "seg": seg,
                    "pc_bin": "FA_tokens_pç_list_real_t",
                    "n": len(judged_x),
                    "pc_values": ";".join(f"{v:.4f}" for v in judged_x),
                })
    emit(a.out, out_rows)
    print(f"pdist: {len(out_rows)} rows -> {a.out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["sweep", "paired", "thrboot", "poolcount", "poolsubset", "pdist"])
    ap.add_argument("--report")
    ap.add_argument("--exclude", action="append", default=[])
    ap.add_argument("--pool", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", action="append", default=[])
    ap.add_argument("--pair", action="append", default=[])
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--real")
    ap.add_argument("--codec")
    ap.add_argument("--panel")
    ap.add_argument("--manifest", action="append", default=[])
    ap.add_argument("--stit-src", default=str(Path.home() / "upb-runtime/stit/8b9631f/src"))
    ap.add_argument("--dur-min", type=float, default=2.0)
    ap.add_argument("--dur-max", type=float, default=14.0)
    a = ap.parse_args()
    {"sweep": cmd_sweep, "paired": cmd_paired, "thrboot": cmd_thrboot,
     "poolcount": cmd_poolcount, "poolsubset": cmd_poolsubset, "pdist": cmd_pdist}[a.mode](a)


if __name__ == "__main__":
    main()
