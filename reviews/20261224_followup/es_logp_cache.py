"""ES logp cache for STIT ctc_completeness DEV screen (worker CPU).

Replicates es_battery_v4 variant construction EXACTLY (same builders,
same abstain rules) but saves per-item CTC logp arrays (float16 npz)
plus the token-id variants the DEV scorer needs, so the experimental
scorer can be evaluated on CPU (Mac) in seconds without re-running the
recogniser. No scoring here beyond the battery's own path construction
(viterbi_states for DROP/OMIT spans), which defines the variants.

usage: cpu.sh es_logp_cache.py POOL_JSONL MODEL_SNAPSHOT STIT_SRC OUT_DIR \
           [--threads 3] [--languages es] [--rt-dir DIR]
Output: OUT_DIR/items.npz (logp_full per item, stacked object-free:
per-item files item_{i:05d}.npz) + OUT_DIR/index.jsonl (meta per item).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from es_battery_v4 import (  # noqa: E402
    MAP_CFG, SR16K, _bad_collapsed, append_segment, choose_substitute,
    drop_last_phone_ids, insert_pause, length_bin, load_pool_rows,
    select_pool_rows, splice_excise, truncate_sample, pad_fade,
)
import numpy as np  # noqa: E402


def main(argv):
    pool_path, model_dir, stit_src, out_dir = argv[1:5]
    threads, languages, rt_dir = 3, {"es"}, None
    i = 5
    while i < len(argv):
        if argv[i] == "--threads": threads = int(argv[i+1]); i += 2
        elif argv[i] == "--languages": languages = {s for s in argv[i+1].split(",") if s}; i += 2
        elif argv[i] == "--rt-dir": rt_dir = argv[i+1]; i += 2
        else: i += 1
    os.makedirs(out_dir, exist_ok=True)
    sys.path.insert(0, os.path.abspath(stit_src))
    from stit.ctc_tail import expected_phones, map_phones, viterbi_states
    from stit.speech_bounds import measure
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
    torch.set_grad_enabled(False)
    torch.set_num_threads(threads)
    vocab = {k: int(v) for k, v in
             json.load(open(os.path.join(model_dir, "vocab.json"))).items()}
    blank = int(vocab.get("<pad>", 0))
    fx = Wav2Vec2FeatureExtractor.from_pretrained(model_dir)
    model = Wav2Vec2ForCTC.from_pretrained(model_dir).eval()
    pool_dir = os.path.dirname(os.path.abspath(pool_path))

    def logp_of(x16):
        inp = fx(x16, sampling_rate=SR16K, return_tensors="pt")
        with torch.no_grad():
            out = model(**inp)
        return torch.log_softmax(out.logits[0].float(), dim=-1).numpy()

    def resolve_audio(row):
        p = str(row.get("audio") or "")
        if not p: return None
        if os.path.isabs(p): return p if os.path.exists(p) else None
        cand = p if os.path.exists(p) else os.path.join(pool_dir, p)
        return cand if os.path.exists(cand) else None

    rows, _ = load_pool_rows(pool_path)
    selected = select_pool_rows(rows, languages, 0)
    index = []
    for row_idx, row in enumerate(selected):
        meta = {"idx": row_idx, "filename": row.get("filename"),
                "language": row.get("language"), "status": "ok"}
        wav = resolve_audio(row)
        if wav is None:
            meta["status"] = "missing_audio"; index.append(meta); continue
        try:
            x, sr = sf.read(wav, dtype="float32", always_2d=True)
        except Exception as exc:
            meta["status"] = f"audio_read_error:{type(exc).__name__}"
            index.append(meta); continue
        x = x.mean(axis=1)
        x16 = x if sr == SR16K else resample_poly(x, SR16K, sr).astype("float32")
        bounds = measure(x16, SR16K)
        speech_end = bounds.get("speech_end_s_est")
        if not bounds.get("speech_found") or speech_end is None:
            meta["status"] = "no_speech"; index.append(meta); continue
        ipa = str(row.get("ipa") or "")
        phones = [p for w in ipa.split() for p in expected_phones(w)]
        mapped = map_phones(phones, vocab, MAP_CFG) if phones else None
        if (not phones or mapped is None or mapped["unmapped"]
                or mapped.get("dropped") or _bad_collapsed(mapped)
                or not mapped["ids"]):
            meta["status"] = "abstain_mapping"; index.append(meta); continue
        ids = [int(v) for v in mapped["ids"]]
        owner = [int(o) for o in mapped["owner"]]
        n_phones = len(phones)
        meta.update({"speech_end_s": speech_end, "n_phones": n_phones,
                     "n_tokens": len(ids), "bin": length_bin(n_phones),
                     "blank": blank,
                     "vocab_size": len(vocab)})
        lp_full = logp_of(x16)
        arrays = {"logp_full": lp_full.astype(np.float16)}
        meta["ids"] = ids; meta["owner"] = owner
        # WRONG_FINAL ids (scored on lp_full in DEV screen)
        q = choose_substitute(vocab.keys(), phones[-1])
        if q is not None:
            mw = map_phones(phones[:-1] + [q], vocab, MAP_CFG)
            if not (mw["unmapped"] or mw.get("dropped") or _bad_collapsed(mw)):
                meta["ids_wrong_final"] = [int(v) for v in mw["ids"]]
                meta["substitute"] = q; meta["orig_final"] = phones[-1]
        for k, lab in ((1, "LAST1"), (2, "LAST2")):
            kept = drop_last_phone_ids(ids, owner, n_phones, k)
            if kept is not None:
                meta[f"ids_{lab.lower()}"] = [int(v) for v in kept]
                meta[f"nphones_{lab.lower()}"] = n_phones - k
        cut = truncate_sample(speech_end)
        if cut is not None and 1 <= cut < len(x16):
            arrays["logp_trunc30"] = logp_of(pad_fade(x16[:cut])).astype(np.float16)
            meta["trunc_cut_s"] = cut / SR16K
        path_full = viterbi_states(lp_full, ids, blank)
        for k, lab in ((1, "DROP_LAST1"), (2, "DROP_LAST2")):
            j0 = n_phones - k
            if path_full is None or j0 < 0: continue
            toks = {t for t, o in enumerate(owner) if o == j0}
            starts = [t for t, s in enumerate(path_full) if s in toks]
            if not starts: continue
            cut_samp = starts[0] * int(round(0.02 * SR16K))
            if cut_samp < 1 or cut_samp >= len(x16): continue
            arrays[lab.lower()] = logp_of(pad_fade(x16[:cut_samp])).astype(np.float16)
            meta[f"{lab.lower()}_excised_ms"] = max(
                0.0, (speech_end * SR16K - cut_samp) / SR16K * 1000.0)
        # COMPLETE_MIMI_RT
        if rt_dir:
            cand = os.path.join(rt_dir, str(row.get("filename")) + ".wav")
            if os.path.exists(cand):
                try:
                    xr, srr = sf.read(cand, dtype="float32", always_2d=True)
                    xr = xr.mean(axis=1)
                    xr16 = xr if srr == SR16K else resample_poly(xr, SR16K, srr).astype("float32")
                    arrays["logp_mimi_rt"] = logp_of(xr16).astype(np.float16)
                except Exception:
                    pass
        # INTERNAL_OMIT / PAUSE_INSERT from middle span
        j0 = n_phones // 2
        span_start = span_end = None
        if path_full is not None and 0 <= j0 < n_phones:
            toks0 = {t for t, o in enumerate(owner) if o == j0}
            toks1 = {t for t, o in enumerate(owner) if o == j0 + 1}
            st0 = [t for t, s in enumerate(path_full) if s in toks0]
            st1 = [t for t, s in enumerate(path_full) if s in toks1]
            if st0:
                span_start = st0[0] * int(round(0.02 * SR16K))
                span_end = (st1[0] if st1 else len(path_full)) * int(round(0.02 * SR16K))
        if (span_start is not None and span_end is not None
                and span_start >= 1 and span_end < len(x16)):
            joined = splice_excise(x16, span_start, span_end)
            arrays["logp_internal_omit"] = logp_of(pad_fade(joined)).astype(np.float16)
            meta["omit_excised_ms"] = (span_end - span_start) / SR16K * 1000.0
            arrays["logp_pause_insert"] = logp_of(
                insert_pause(x16, span_start, pause_s=0.75)).astype(np.float16)
        try:
            arrays["logp_rate_slow"] = logp_of(
                resample_poly(x16, 5, 4).astype("float32")).astype(np.float16)
        except Exception:
            pass
        tail0 = max(0, int(round(speech_end * SR16K)) - SR16K)
        rep = append_segment(x16, x16[tail0:int(round(speech_end * SR16K))])
        arrays["logp_repeat_tail"] = logp_of(rep).astype(np.float16)
        if row_idx + 1 < len(selected):
            nw = resolve_audio(selected[row_idx + 1])
            babble = None
            if nw:
                try:
                    xn, sn = sf.read(nw, dtype="float32", always_2d=True)
                    xn = xn.mean(axis=1)
                    xn16 = xn if sn == SR16K else resample_poly(xn, SR16K, sn).astype("float32")
                    babble = xn16[:SR16K]
                except Exception:
                    babble = None
            if babble is not None and len(babble) >= SR16K // 2:
                arrays["logp_append_babble"] = logp_of(
                    append_segment(x16, babble)).astype(np.float16)
        arrays["logp_zero"] = logp_of(
            np.zeros(3 * SR16K, dtype="float32")).astype(np.float16)
        np.savez_compressed(os.path.join(out_dir, f"item_{row_idx:05d}.npz"), **arrays)
        meta["variants"] = sorted(arrays.keys())
        index.append(meta)
        if row_idx % 25 == 0:
            print(f"item {row_idx}/{len(selected)}", flush=True)
    with open(os.path.join(out_dir, "index.jsonl"), "w") as f:
        for m in index:
            f.write(json.dumps(m) + "\n")
    print("DONE", len(index), "items ->", out_dir)


if __name__ == "__main__":
    main(sys.argv)
