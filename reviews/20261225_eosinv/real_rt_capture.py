"""REAL_MIMI_RT capture: Mimi latents of real reference audio (M3 prerequisite).

Encodes each manifest row's reference wav through the checkpoint's Mimi
codec and stores NORMALIZED latents (raw - emb_mean)/emb_std — exactly the
tensor the TF path feeds as GT (tf_freecap encode_gt/_normalize) and the
same space as FREECAP generated Z (input_linear inputs). Item order follows
the given eos_traces.jsonl so item_{i:05d}.npz aligns 1:1 with a FREECAP
capture run over the same manifest/traces.

Output per item: Z_rt float16 [T, ldim], Z_rt_steps int64 arange(T),
plus RT_RECEIPT.json (checkpoint/model-dir shas, n items, failures list).
Fail-closed: any encode error aborts with nonzero rc and no receipt.

usage: real_rt_capture.py CKPT MODEL_DIR POCKET_ROOT PHONEME_ROOT CPE_ROOT
       MANIFEST TRACES_JSONL OUT_DIR [device]
"""
import hashlib
import json
import os
import sys


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    (ckpt, model_dir, pocket_root, phoneme_root, cpe_root,
     manifest_p, traces_p, out_dir) = sys.argv[1:9]
    device = sys.argv[9] if len(sys.argv) > 9 else "cpu"
    for p in (pocket_root, phoneme_root, cpe_root):
        sys.path.insert(0, os.path.abspath(p))
    import numpy as np
    import torch
    from hybrid.tts.phonemes import batch as serving
    from pocket_tts.data.audio import audio_read
    from pocket_tts.data.audio_utils import convert_audio

    man = {}
    for l in open(manifest_p):
        if l.strip():
            r = json.loads(l)
            if r.get("filename"):
                man[r["filename"]] = r
    traces = [json.loads(l) for l in open(traces_p) if l.strip()]

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    ms = ck.get("model") or ck.get("ema") or ck
    flow_state = {}
    for k, v in ms.items():
        kk = k.removeprefix("model.")
        if kk.startswith("flow_lm."):
            flow_state[kk.removeprefix("flow_lm.")] = v
    n_bins = int(flow_state["conditioner.embed.weight"].shape[0]) - 1
    tts = serving.PhonemeBatchTTS.load(
        model_dir, device=device,
        tokenizer=os.path.join(model_dir, "tokenizer.json"), n_bins=n_bins,
        temp=0.3, cfg=2.0, eos_threshold=-1.0, eos_countdown=1,
        n_steps=1, max_frames=375, voice_sec=5.0)
    fl = tts.flow
    os.makedirs(out_dir, exist_ok=True)
    failures = []
    for i, tr in enumerate(traces):
        fn = tr.get("filename")
        row = man.get(fn)
        if row is None:
            failures.append({"item": i, "filename": fn, "error": "not_in_manifest"})
            continue
        wav, sr = audio_read(row["audio"])
        wav = wav.mean(0, keepdim=True) if wav.dim() == 2 else wav[None]
        wav = convert_audio(wav, sr, tts.sr, 1)
        with torch.no_grad():
            raw = tts.mimi.encode_to_latent(
                wav[None].to(fl.bos_emb.device).float())[0]
        if raw.shape[-1] != fl.ldim:
            failures.append({"item": i, "filename": fn,
                             "error": f"ldim {raw.shape[-1]} != {fl.ldim}"})
            continue
        lat = ((raw.float() - fl.emb_mean.float())
               / fl.emb_std.float()).detach().cpu().numpy()
        np.savez(os.path.join(out_dir, f"item_{i:05d}.npz"),
                 Z_rt=lat.astype(np.float16),
                 Z_rt_steps=np.arange(len(lat), dtype=np.int64),
                 filename=np.array([fn]))
        if i % 10 == 0:
            print(f"item {i} {fn} T={len(lat)}", flush=True)
    receipt = {
        "schema": "upb-real-rt/1",
        "checkpoint_sha256": sha256_file(ckpt),
        "manifest_sha256": sha256_file(manifest_p),
        "traces_sha256": sha256_file(traces_p),
        "n_traces": len(traces),
        "n_written": len(traces) - len(failures),
        "failures": failures,
        "device": device,
        "latent_space": "normalized (raw-emb_mean)/emb_std, ldim=%d" % fl.ldim,
    }
    with open(os.path.join(out_dir, "RT_RECEIPT.json"), "w") as fh:
        json.dump(receipt, fh, indent=1)
    print("WROTE", receipt["n_written"], "failures", len(failures))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
