You are Neon High (gemini-4-neon-high, effort high), an independent ML scientist co-investigating UPB. This is a read-only investigation: do not edit, run, queue or authorise anything. Begin by confirming the END OF INPUT marker and the inlined file count. Classify measured facts vs hypotheses, flag any conceptual errors in our framing, and propose alternative mechanisms of your own.

PHENOMENON (measured, inlined): FX3-500 EMA on the frozen French panel (n=100, seed 11, temp 0.3, EOS threshold -1.0, cap 240 frames). At CFG=2.0: corpus PER 0.104, 1/100 caps. At CFG=1.0: PER 0.168 but 54/100 items hit the frame cap. Decomposition (inlined receipt): on the 46 items completed under both, CFG1 is still worse (deletions 198 vs 102, substitutions 424 vs 282, insertions ~equal); capped CFG1 items have almost no tail insertions after the last matched reference token and a hyp/ref ratio of 0.968 despite 19.2s mean duration; guided EOS logits end at +0.91 mean (CFG2) vs -6.14 mean / max -3.48 (CFG1 capped). Implementation (inlined): the pinned UPB evaluator computes z = z_uncond + cfg*(z_cond - z_uncond) over a duplicated unconditional row, applies out_eos to the GUIDED z, and at cfg==1.0 drops the unconditional row entirely (single conditional row); upstream Pocket-TTS applies out_eos to the post-projection conditional output in its own forward. Decoupled flow/EOS guidance is therefore an evaluator-loop change. Prior context inlined: French 4k degradation (bulk + insertions, RMS drift up), A0/A1 EOS seed anomalies (caps at seeds 29/47 with EOS logits below -1), R49/E1 held design (teacher-forced EOS tomography with cond/uncond logits proposed but not yet implemented).

QUESTIONS (answer all, with cheapest discriminating experiments ranked by cost):
1. CAUSAL MECHANISM: why does CFG=1 keep a relatively good PER (0.168) yet cap 54% of items? Does guidance act directly on the EOS logit (through the guided-z input to out_eos), or indirectly via hidden states, flow decoding, autoregressive feedback and acoustic trajectory drift? Use the inlined generate() loop and trace statistics; state what trace evidence would separate direct vs indirect paths.
2. PER DECOMPOSITION: is our reading correct that non-stopping does not inflate PER via post-end continuations (tail insertions ~0, hyp/ref <1 on capped items)? What else could the extra ~9s of capped audio be, and how would you verify it from existing WAVs/traces (repetition, silence proportion, phone-rate trajectory, alignment position of the expected end)?
3. EOS TOMOGRAPHY: design the smallest measurement set on EXISTING checkpoints/artifacts (guided vs cond vs uncond EOS logits, delta-EOS, delta-z norm, teacher-forced vs free-running divergence point, logit trajectories around the true phonetic end) - what exactly to log, on which items, and what pattern would confirm/refute each mechanism from Q1.
4. INFERENCE-ONLY MARGIN: assess decoupled CFG (flow guidance vs EOS-head guidance), intermediate CFG sweep 1.0-2.0, dynamic/layer-selective guidance and any more original alternative you propose. For each: implementation locus in the inlined loop, expected effect on caps/PER/duration, failure risks (premature truncation), and compute cost - specifically whether lowering the coefficient removes the unconditional forward pass (check the use_cfg branch) or not.
5. IMPLICATIONS: internal pauses, prosody, duration, naturalness, stopping, multilingual generalisation. Is there a plausible shared mechanism with the French 4k degradation (bulk drift + insertion spike + RMS rise) or are they independent? What would falsify a link?
6. EFFICIENCY: can reduced/selective CFG actually save compute end-to-end (per-step cost vs number of frames generated), and what is the honest measurement protocol?

CONSTRAINTS: reuse existing artifacts and CPU/STIT analyses first; propose a small inference-only battery (no training) with per-experiment GPU-h estimates, acceptance criteria and stop rules, sequenced after the zero-cost trace analyses. Do not defend our hypotheses - attack them where the evidence warrants.

END OF INPUT follows the inlined files.

===== FILE: IMPL_PINNED_EVAL_GENERATE.py (eval_upb_native.py SHA-256 e110835478202977f46a3df0de145ed0c021c6de0fe2dcd6cd17cccdbb4ed52f, generate() excerpt) =====
def generate(flow_lm, cpe, ipa, voice_latents, *, language, mimi, cfg, temp, eos_threshold, eos_countdown,
             max_frames, seed, n_steps=1):
    """Same prefix layout, guidance, noise draw and EOS rule as the serving bridge, plus the EOS logit trace."""
    import numpy as np
    import torch
    import torch.nn.functional as Fn
    from pocket_tts.models import flow_lm as F
    from pocket_tts.modules.stateful_module import increment_steps, init_states

    decode = {"lsd": F.lsd_decode, "flow_matching": F.ot_decode, "drifting": F.drifting_decode,
              "pointwise": F.pointwise_decode}[flow_lm.flow_type]
    dev, dtype = flow_lm.bos_emb.device, flow_lm.bos_emb.dtype
    torch.manual_seed(int(seed))
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))
    with torch.no_grad():
        emb, lens = cpe.encode_texts([ipa], languages=[language])
        n_seg = int(lens[0])
        t_emb = emb[0, :n_seg].to(dev, dtype)
        v_emb = Fn.linear(voice_latents[None].to(dev, flow_lm.speaker_proj_weight.dtype), flow_lm.speaker_proj_weight)[0]
        row_cond = torch.cat([flow_lm.bos_before_voice[0], v_emb, t_emb], dim=0)
        use_cfg = cfg != 1.0
        rows = [row_cond, flow_lm.bos_before_voice[0]] if use_cfg else [row_cond]
        width = max(r.shape[0] for r in rows)
        pads = [width - r.shape[0] for r in rows]
        R = len(rows)
        prefix = torch.zeros(R, width, row_cond.shape[-1], device=dev, dtype=dtype)
        for b, r in enumerate(rows):
            prefix[b, width - r.shape[0]:] = r
        state = init_states(flow_lm, R, width + max_frames + 2)
        pad_t = torch.tensor(pads, device=dev, dtype=torch.long)
        for s in state.values():
            if isinstance(s, dict) and "pad" in s:
                s["pad"].copy_(pad_t)
        x_lat = flow_lm.bos_emb.view(1, 1, -1).expand(R, 1, -1)
        first, countdown, kept, ended, trace = True, -1, [], False, []
        for _ in range(max_frames):
            inp = flow_lm.input_linear(x_lat)
            if first:
                inp = torch.cat([prefix, inp], dim=1)
                first = False
            out = flow_lm.out_norm(flow_lm.transformer(inp, state))
            if flow_lm.z_proj is not None:
                out = flow_lm.z_proj(out)
            increment_steps(flow_lm, state, increment=inp.shape[1])
            z_all = out[:, -1].float()
            z = (z_all[1:2] + cfg * (z_all[0:1] - z_all[1:2])) if use_cfg else z_all[0:1]
            noise = (temp ** 0.5) * torch.randn(1, flow_lm.ldim, device=dev, dtype=z.dtype)
            latent = decode(partial(flow_lm.flow_net, z), noise, n_steps)
            eos_val = float(flow_lm.out_eos(z).squeeze().item())
            trace.append(round(eos_val, 3))
            if eos_val > eos_threshold and countdown < 0:
                countdown = int(eos_countdown)
            if countdown > 0:
                countdown -= 1
            if countdown == 0:
                ended = True
                break
            kept.append(latent[0].detach().cpu())
            x_lat = latent[:, None, :].to(dtype).expand(R, 1, -1).contiguous()
        if kept:
            lat_norm = torch.stack(kept, dim=0)
            lat_raw = lat_norm * flow_lm.emb_std.detach().cpu() + flow_lm.emb_mean.detach().cpu()
            ratio = int(round(mimi.encoder_frame_rate / mimi.frame_rate))
            mstate = init_states(mimi, 1, (lat_raw.shape[0] + 2) * ratio)
            audio = mimi.decode_from_latent(lat_raw[None].to(dev, dtype), mstate)
            wav = audio[0, 0].detach().float().cpu().numpy().copy()
        else:
            lat_raw = torch.zeros(0, flow_lm.ldim)
            wav = np.zeros(0, dtype=np.float32)
    return {"latents_raw": lat_raw, "waveform": wav, "frames": int(lat_raw.shape[0]), "hit_max_frames": not ended,
            "segment_length": n_seg, "eos_trace": trace}


def main() -> int:
    args = parse_args()
    cfgs = args.cfg or [1.0, 2.0]
    seeds = args.seed or [11, 29]
    lang_modes = args.lang_mode or ["true"]
    args.out.mkdir(parents=True, exist_ok=True)

===== FILE: IMPL_POCKET_FLOWLM_EXCERPT.py (pocket_tts installed package: init out_eos/z_proj, forward, backbone excerpts) =====
        if self.insert_bos_before_voice:
            # Add BOS value that's to be inserted before the voice condition
            self.bos_before_voice = torch.nn.Parameter(torch.randn((1, 1, self.dim), dtype=dtype))

        self.input_linear = nn.Linear(self.ldim, dim, bias=False, dtype=dtype)
        self.transformer = transformer
        self.out_norm = nn.LayerNorm(dim, eps=1e-5)
        self.z_proj = None if z_dim is None else nn.Linear(dim, z_dim, bias=False, dtype=dtype)
        self.out_eos = nn.Linear(z_dim or dim, 1, dtype=dtype)

    @property
    def device(self) -> str:

        transformer_out = self.backbone(input_, text_embeddings, sequence, model_state=model_state)
        transformer_out = transformer_out.to(torch.float32)
        assert sampler_decode_steps > 0

        transformer_out = transformer_out[:, -1]
        out_eos = self.out_eos(transformer_out) > eos_threshold

        noise_shape = transformer_out.shape[:-1] + (self.ldim,)
        std = temp**0.5
        noise = torch.empty(noise_shape, dtype=transformer_out.dtype, device=transformer_out.device)
        if noise_clamp is None:
            torch.nn.init.normal_(noise, mean=0.0, std=std)
        else:
            torch.nn.init.trunc_normal_(noise, mean=0.0, std=std, a=-noise_clamp, b=noise_clamp)
        conditioned_flow = partial(self.flow_net, transformer_out)
        if self.flow_type == "lsd":
            decode = lsd_decode
        elif self.flow_type == "flow_matching":
            decode = ot_decode
        elif self.flow_type == "drifting":
            decode = drifting_decode
        elif self.flow_type == "pointwise":
            decode = pointwise_decode
        else:
            raise ValueError(f"Unknown flow type: {self.flow_type}")
        return decode(conditioned_flow, noise, sampler_decode_steps), out_eos

    def backbone(
        self,
        input_: torch.Tensor,
        #     torch.save(text_embeddings, "debug_flow_lm_text_embeddings.pt")
        input_ = torch.cat([text_embeddings, input_], dim=1)
        # transformer_out = self.transformer(input_, model_state=model_state)
        transformer_out = self.transformer(input_, model_state)
        if self.out_norm:
            transformer_out = self.out_norm(transformer_out)
        # remove the prefix from the model outputs (condition is prepended)
        transformer_out = transformer_out[:, -sequence.shape[1] :]
        if self.z_proj is not None:
            transformer_out = self.z_proj(transformer_out)
        return transformer_out

    def _sample_next_latent(
        self,
        sequence: torch.Tensor,
        text_embeddings: torch.Tensor,

===== FILE: FX3_TRAIN_CONFIG.json =====
{
  "parent": {
    "path": "~/fable-upb-staging/regression/upb_native_r9/runs/W2-HYBRID/train/checkpoint_008000.pt",
    "sha256": "0eedf70c4b1b3787da149231d6212bb2565af620a93c38d9b402fb108da429e5",
    "step": 8000,
    "weights": "ema",
    "mode": "donor_admission_fork",
    "arm": "hybrid_v3"
  },
  "parent_weights": "ema",
  "model_dir": "~/upb-runtime/foundation/english24l",
  "pocket_root": "~/upb-remote-evacuation-20261129/upb-pocket-tts",
  "donor_manifest": "~/upb-runtime/exp/s1/fr_dose/R3.jsonl",
  "donor_dev_manifest": "~/upb-runtime/exp/s1/fr_dose/dev.jsonl",
  "donor_language": "fr",
  "allow_existing_language": false,
  "init_language_from": "",
  "replay_manifest": "~/fable-upb-staging/data/r9pool7s/train.jsonl",
  "replay_dev_manifest": "~/fable-upb-staging/data/mls23clean/dev.jsonl",
  "replay_languages": "en,it,hi,xh,yo,sw,cs",
  "exclude_donor_segments": "",
  "atomic_add_donor_segments": false,
  "max_donor_rows": 100000,
  "max_replay_rows": 3000,
  "max_dev_rows": 0,
  "replay_stratified": false,
  "out": "~/upb-runtime/exp/nc1/FX3/train",
  "scope": "joint",
  "selective_layers": "",
  "selective_modules": "out_eos",
  "freeze_modules": "",
  "steps": 4000,
  "batch_size": 8,
  "donor_share": 0.5,
  "contrast_batch": 4,
  "twin_pairs": {
    "q": "k",
    "ħ": "h",
    "ðˤ": "ð",
    "zˤ": "z",
    "tˤ": "t",
    "sˤ": "s",
    "rˤ": "r"
  },
  "twin_weight": 0.0,
  "twin_margin": 0.05,
  "twin_frame_frac": 0.0,
  "twin_detach": false,
  "twin_keep_weight": 0.0,
  "retain_pairs": "",
  "retain_weight": 0.0,
  "retain_frame_frac": 0.25,
  "anchor_z_weight": 0.0,
  "anchor_eos_weight": 0.0,
  "history_noise": 0.0,
  "flow_batch_multiplier": 4,
  "text_dropout": 0.2,
  "voice_dropout": 0.2,
  "donor_voice_dropout": -1.0,
  "lr_backbone": 1e-05,
  "lr_encoder": 0.0002,
  "lr_min_ratio": 1.0,
  "warmup": 100,
  "weight_decay": 0.0,
  "clip": 1.0,
  "ema_decay": 0.999,
  "eos_weight": 0.1,
  "eval_every": 250,
  "save_every": "500,1000,2000,3000,4000",
  "seed": 20261209,
  "eval_seed": 424242,
  "max_seconds": 20.0,
  "prompt_seconds": 5.0,
  "device": "cuda",
  "resume": null,
  "stop_at": 0,
  "no_initial_save": true,
  "recipe": "acq3",
  "options": {
    "parent_weights": "ema",
    "donor_language": "fr",
    "init_language_from": "",
    "replay_languages": "en,it,hi,xh,yo,sw,cs",
    "exclude_donor_segments": "",
    "max_donor_rows": 100000,
    "max_replay_rows": 3000,
    "max_dev_rows": 0,
    "replay_stratified": false,
    "scope": "joint",
    "selective_layers": "",
    "selective_modules": "out_eos",
    "freeze_modules": "",
    "steps": 4000,
    "batch_size": 8,
    "donor_share": 0.5,
    "contrast_batch": 4,
    "twin_pairs": "q:k,ħ:h,ðˤ:ð,zˤ:z,tˤ:t,sˤ:s,rˤ:r",
    "twin_weight": 0.0,
    "twin_margin": 0.05,
    "twin_frame_frac": 0.0,
    "anchor_z_weight": 0.0,
    "anchor_eos_weight": 0.0,
    "history_noise": 0.0,
    "flow_batch_multiplier": 4,
    "text_dropout": 0.2,
    "voice_dropout": 0.2,
    "donor_voice_dropout": -1.0,
    "lr_backbone": 1e-05,
    "lr_encoder": 0.0002,
    "lr_min_ratio": 1.0,
    "warmup": 100,
    "weight_decay": 0.0,
    "clip": 1.0,
    "ema_decay": 0.999,
    "eos_weight": 0.1,
    "eval_every": 250,
    "seed": 20261209,
    "eval_seed": 424242,
    "max_seconds": 20.0,
    "prompt_seconds": 5.0,
    "allow_existing_language": false
  },
  "model_sha256": "778b53dbb241068107362d9fc73e53751f5f1176ac4b690a7f96b4ad7d8b9f9a",
  "tokenizer_sha256": "f498428e1eafee50492f7be13dc9bfafcfc12e508cd0eb1b01c92ecd5d8c6687",
  "contract_revision": 2,
  "recipe_revision": 3,
  "contrast_history": "noised_with_history_noise",
  "flow_weight": {
    "present": true,
    "already_fixed": false,
    "reference_logvar": 0.0,
    "abs_max_before": {
      "0.weight": 0.0,
      "0.bias": 0.0,
      "2.weight": 0.0,
      "2.bias": 0.0,
      "4.weight": 0.0,
      "4.bias": 0.0,
      "6.weight": 0.0,
      "6.bias": 0.06754427403211594
    }
  },
  "donor_voice_dropout_effective": 0.2,
  "feature_version": 3,
  "kind": "donor_admission",
  "sources": {
    "upbn/acquire3.py": "8a3fb9749635d7de566471cc65ff06de7806e70c748db341541f1b11620ee34f",
    "upbn/objective3.py": "01cd89680cb5eaca68ec978e8afb86bd0fcb86f3087cf00f1de204459c0c0f00",
    "upbn/acquire.py": "0cbfd304ad91376392df9c3f522ca3da91837ebfd079126ee279703619c2c87d",
    "upbn/train.py": "2378d34cd2c397babd45ad4bc6297b69e031aca3f331e7930096fe847fa6f615",
    "upbn/encoder.py": "e01aa3485a91c457f1dbce4fffade6b959c37a22c7b098a23123228896ce3e6d",
    "upbn/schema_v3.py": "b671de1bbfb57d68346d8980d1dddad079916b2e2bb7e9efaea68e5f8b98d24e",
    "upbn/phonetics_v2.py": "de73c8d735cd0e071d5bbae8a4172901b9bfd846ad5e29844db3b3f8ba0acb9f"
  },
  "donor_rows": 722,
  "donor_seconds": 10516.632,
  "donor_speakers": 72,
  "donor_rows_removed_excluded": 0,
  "excluded_segments": [],
  "contrast_rows": 0,
  "replay_rows": 2997,
  "donor_dev_rows": 20,
  "replay_dev_rows": 142,
  "donor_dev_words_seen_in_train": 0.782051282051282,
  "dropped_prompt": [
    0,
    2,
    3,
    0
  ],
  "donor_rows_per_step": 4,
  "replay_rows_per_step": 4,
  "replay_rows_by_language": {
    "cs": 602,
    "en": 523,
    "hi": 376,
    "it": 425,
    "sw": 623,
    "xh": 145,
    "yo": 303
  },
  "layers_trained": [],
  "modules_trained": null,
  "modules_frozen": [],
  "trainable_backbone_parameters": 311916609,
  "trainable_by_group": {
    "flow_net": 9758752,
    "input_linear": 32768,
    "layer_00": 12587008,
    "layer_01": 12587008,
    "layer_02": 12587008,
    "layer_03": 12587008,
    "layer_04": 12587008,
    "layer_05": 12587008,
    "layer_06": 12587008,
    "layer_07": 12587008,
    "layer_08": 12587008,
    "layer_09": 12587008,
    "layer_10": 12587008,
    "layer_11": 12587008,
    "layer_12": 12587008,
    "layer_13": 12587008,
    "layer_14": 12587008,
    "layer_15": 12587008,
    "layer_16": 12587008,
    "layer_17": 12587008,
    "layer_18": 12587008,
    "layer_19": 12587008,
    "layer_20": 12587008,
    "layer_21": 12587008,
    "layer_22": 12587008,
    "layer_23": 12587008,
    "other_backbone": 1056,
    "out_eos": 1025,
    "out_norm": 2048,
    "speaker_proj_weight": 32768,
    "upb_encoder": 856307
  },
  "trainable_encoder_parameters": 856307,
  "featurization": {
    "segments": 264706,
    "unknown_symbol": 0,
    "atomic_unknown": 0,
    "atomic_fallback_base": 0,
    "unknown_language_rows": 0
  },
  "languages": [
    "cs",
    "en",
    "hi",
    "it",
    "sw",
    "xh",
    "yo",
    "fr"
  ],
  "manifests_sha256": {
    "~/upb-runtime/exp/s1/fr_dose/R3.jsonl": "c9a10496b976b409b8a22460462eab9842ed1dc2986f551a9f1832bd52bbed35",
    "~/upb-runtime/exp/s1/fr_dose/dev.jsonl": "89beaaf0eedd1def6c50f4d5748e3d5ecd0150ea69c3aed967b9462b54e3aa9b",
    "~/fable-upb-staging/data/r9pool7s/train.jsonl": "44005561dfa26b2499104ba1debf17d3dd7bcfa3acb89827cdb945002e86bd09",
    "~/fable-upb-staging/data/mls23clean/dev.jsonl": "5c1523ee478c9721af1ee6ad229bb93415efece39d25484de32db7715efab38d"
  }
}

===== FILE: CFG_DECOMP_SUMMARY.json =====
{
 "all": {
  "cfg1": {
   "n": 100,
   "ins": 212,
   "del": 488,
   "sub": 885,
   "tail_ins": 14,
   "edits_per_ref": 0.1679,
   "hyp_ref_ratio": 0.972,
   "mean_duration_s": 16.574,
   "mean_tail_repeat": 0.045,
   "eos_last_mean": -3.05,
   "eos_max_mean": -1.611,
   "eos_mean_last10_mean": -5.504
  },
  "cfg2": {
   "n": 100,
   "ins": 177,
   "del": 189,
   "sub": 620,
   "tail_ins": 12,
   "edits_per_ref": 0.1045,
   "hyp_ref_ratio": 1.0,
   "mean_duration_s": 9.769,
   "mean_tail_repeat": 0.045,
   "eos_last_mean": 0.909,
   "eos_max_mean": 0.936,
   "eos_mean_last10_mean": -6.183
  }
 },
 "completed_both": {
  "cfg1": {
   "n": 46,
   "ins": 94,
   "del": 198,
   "sub": 424,
   "tail_ins": 11,
   "edits_per_ref": 0.1693,
   "hyp_ref_ratio": 0.977,
   "mean_duration_s": 13.49,
   "mean_tail_repeat": 0.045,
   "eos_last_mean": 0.583,
   "eos_max_mean": 0.583,
   "eos_mean_last10_mean": -4.71
  },
  "cfg2": {
   "n": 46,
   "ins": 93,
   "del": 102,
   "sub": 282,
   "tail_ins": 10,
   "edits_per_ref": 0.1128,
   "hyp_ref_ratio": 1.001,
   "mean_duration_s": 9.249,
   "mean_tail_repeat": 0.045,
   "eos_last_mean": 0.97,
   "eos_max_mean": 0.97,
   "eos_mean_last10_mean": -6.305
  }
 },
 "cfg1_capped": {
  "cfg1": {
   "n": 54,
   "ins": 118,
   "del": 290,
   "sub": 461,
   "tail_ins": 3,
   "edits_per_ref": 0.1668,
   "hyp_ref_ratio": 0.968,
   "mean_duration_s": 19.2,
   "mean_tail_repeat": 0.045,
   "eos_last_mean": -6.144,
   "eos_max_mean": -3.481,
   "eos_mean_last10_mean": -6.18
  },
  "cfg2": {
   "n": 54,
   "ins": 84,
   "del": 87,
   "sub": 338,
   "tail_ins": 2,
   "edits_per_ref": 0.0977,
   "hyp_ref_ratio": 1.0,
   "mean_duration_s": 10.212,
   "mean_tail_repeat": 0.046,
   "eos_last_mean": 0.856,
   "eos_max_mean": 0.906,
   "eos_mean_last10_mean": -6.079
  }
 },
 "cfg1_completed": {
  "cfg1": {
   "n": 46,
   "ins": 94,
   "del": 198,
   "sub": 424,
   "tail_ins": 11,
   "edits_per_ref": 0.1693,
   "hyp_ref_ratio": 0.977,
   "mean_duration_s": 13.49,
   "mean_tail_repeat": 0.045,
   "eos_last_mean": 0.583,
   "eos_max_mean": 0.583,
   "eos_mean_last10_mean": -4.71
  },
  "cfg2": {
   "n": 46,
   "ins": 93,
   "del": 102,
   "sub": 282,
   "tail_ins": 10,
   "edits_per_ref": 0.1128,
   "hyp_ref_ratio": 1.001,
   "mean_duration_s": 9.249,
   "mean_tail_repeat": 0.045,
   "eos_last_mean": 0.97,
   "eos_max_mean": 0.97,
   "eos_mean_last10_mean": -6.305
  }
 }
}
===== FILE: CFG_DECOMP_PER_ITEM.txt =====
filename cfg1[ins del sub cap dur_s eos_last] cfg2[ins del sub cap dur_s eos_last]
fr__10082_9061_000007 3/4/13/1/19.2/-9.828 1/4/11/0/11.28/0.979
fr__10082_9061_000061 1/3/9/0/16.24/-0.968 2/3/5/0/10.16/-0.363
fr__10082_9061_000064 6/4/7/0/13.52/-0.758 7/2/7/0/11.36/-0.602
fr__10082_9061_000094 2/3/10/0/13.84/-0.377 1/3/6/0/9.68/1.037
fr__10082_9061_000164 2/2/8/0/10.96/-0.589 2/0/4/0/8.24/1.468
fr__10082_9061_000170 3/2/5/0/15.36/-0.88 2/1/2/0/9.28/0.054
fr__10082_9061_000176 2/2/7/0/15.28/-0.907 3/0/6/0/8.24/-0.913
fr__10082_9061_000198 5/2/8/1/19.2/-6.859 1/2/8/0/11.76/-0.67
fr__10827_11650_000002 3/2/9/0/11.52/-0.085 3/2/6/0/8.88/1.095
fr__10827_11650_000010 0/2/23/1/19.2/-6.02 1/4/13/0/10.4/-0.622
fr__10827_11650_000012 24/3/6/1/19.2/-3.794 2/1/10/0/9.6/1.044
fr__10827_11650_000019 9/24/13/1/19.2/-7.673 1/1/7/0/11.68/0.491
fr__10827_11650_000031 2/3/19/0/14.08/-0.694 3/6/13/0/11.28/-0.822
fr__10827_11650_000043 1/2/6/0/14.56/0.73 1/2/4/0/9.6/-0.791
fr__10827_11650_000051 4/4/24/0/14.56/-0.398 3/3/8/0/10.56/-0.822
fr__10827_11650_000058 3/2/15/0/16.08/-0.875 3/1/11/0/10.48/-0.848
fr__12541_10527_000008 1/2/7/1/19.2/-5.337 2/0/4/0/9.6/0.109
fr__12541_10527_000015 2/2/3/1/19.2/-5.916 4/1/6/0/9.6/4.214
fr__12541_10527_000023 2/4/7/1/19.2/-5.166 1/1/4/0/8.4/3.15
fr__12541_10527_000028 2/4/7/1/19.2/-4.859 1/3/7/0/8.72/1.171
fr__12541_10527_000046 1/12/9/1/19.2/-10.764 1/2/3/0/10.8/-0.598
fr__12541_10527_000067 2/3/10/1/19.2/-5.151 2/3/8/0/12.72/1.24
fr__12541_10527_000090 1/6/3/1/19.2/-5.421 1/1/3/0/7.04/-0.731
fr__12541_10527_000169 2/2/7/0/13.68/-0.313 1/0/4/0/8.72/-0.943
fr__12981_10625_000008 1/5/9/0/12.08/0.857 4/3/8/0/9.04/4.94
fr__12981_10625_000034 1/3/1/0/14.96/0.197 1/1/1/0/12.16/-0.664
fr__12981_10625_000042 0/4/4/0/8.08/-0.426 1/3/4/0/5.36/-0.881
fr__13177_14238_000017 2/3/8/0/16.0/1.948 0/1/5/0/10.88/-0.819
fr__13177_14238_000026 3/5/17/0/14.08/7.018 1/5/8/0/10.56/-0.754
fr__13177_14238_000030 0/6/13/1/19.2/-10.497 1/1/4/0/12.08/0.751
fr__13177_14238_000041 1/6/9/0/14.56/-0.794 1/4/8/0/11.12/-0.854
fr__13177_14238_000057 3/6/13/0/13.84/0.989 2/2/5/0/7.44/-0.897
fr__13177_14238_000069 3/9/11/0/15.28/-0.33 0/4/7/0/10.24/0.265
fr__13177_14238_000082 0/4/16/1/19.2/-2.836 1/4/8/0/10.48/0.796
fr__13177_14238_000083 3/2/6/0/13.2/1.334 2/3/8/0/9.04/0.006
fr__13634_14327_000012 0/5/11/1/19.2/-5.818 0/3/6/0/9.12/-0.088
fr__13634_14327_000076 0/6/11/1/19.2/-3.639 0/1/7/0/11.12/-0.752
fr__13634_14327_000098 0/0/1/1/19.2/-7.355 0/0/0/0/2.08/-0.186
fr__13634_14327_000157 1/1/9/1/19.2/-5.472 3/0/6/0/7.52/-0.671
fr__13634_14327_000170 1/6/14/0/16.24/-0.925 1/6/10/0/9.52/2.51
fr__13634_14327_000179 0/4/4/1/19.2/-4.353 1/1/5/0/10.56/3.864
fr__13634_14327_000183 0/0/0/0/13.44/-0.095 0/0/1/0/4.32/0.566
fr__13634_14327_000201 1/2/7/1/19.2/-5.135 0/0/8/0/9.36/1.942
fr__14_394_000014 1/2/7/1/19.2/-6.689 0/2/8/0/9.68/6.421
fr__14_394_000017 1/24/11/1/19.2/-11.043 1/4/10/0/10.56/7.091
fr__14_394_000018 4/3/15/1/19.2/-6.464 8/2/21/0/9.52/1.697
fr__14_394_000032 1/1/13/1/19.2/-7.061 1/2/16/0/7.52/-0.088
fr__14_394_000034 0/3/6/1/19.2/-6.544 2/2/6/0/7.6/3.826
fr__14_394_000041 2/9/13/0/9.68/4.744 3/8/14/0/8.16/-0.978
fr__14_394_000057 7/1/24/1/19.2/-6.417 5/3/11/0/10.56/7.172
fr__14_394_000060 2/6/12/0/14.08/0.016 3/4/16/0/9.36/0.872
fr__2316_1745_000006 1/5/19/0/16.24/3.638 2/4/4/0/10.56/4.654
fr__2316_1745_000007 2/3/8/0/14.0/3.335 2/4/5/0/9.92/6.888
fr__2316_1745_000023 2/23/10/0/10.64/3.499 3/1/9/0/9.68/4.421
fr__2316_1745_000030 1/5/7/1/19.2/-5.899 2/2/3/0/8.32/-0.811
fr__2316_1745_000031 0/5/7/0/15.44/0.772 0/0/4/0/10.4/0.281
fr__2316_1745_000053 0/28/6/0/10.56/-0.613 1/1/7/0/9.92/7.656
fr__2316_1745_000061 3/2/15/0/14.08/6.089 3/0/10/0/10.56/8.137
fr__2316_1745_000068 1/5/11/1/19.2/-4.2 2/0/4/0/10.56/6.909
fr__2926_1745_000003 3/1/5/0/15.44/0.113 2/1/3/0/9.6/0.694
fr__2926_1745_000005 6/4/6/1/19.2/-3.416 5/4/6/0/8.24/0.369
fr__4699_3731_000005 1/6/6/1/19.2/-10.711 1/0/1/0/13.44/-0.174
fr__4699_3731_000011 0/2/7/0/16.24/-0.918 1/1/2/0/9.04/0.792
fr__4699_3731_000015 0/5/6/1/19.2/-10.202 1/3/5/0/11.28/-0.859
fr__4699_3731_000017 1/3/11/1/19.2/-5.795 3/2/7/0/9.68/0.984
fr__5021_3078_000004 1/2/7/1/19.2/-5.762 2/1/3/0/8.88/2.436
fr__5021_3078_000005 1/0/3/0/8.4/0.259 0/0/2/0/6.32/-0.227
fr__5021_3078_000009 1/1/5/0/15.44/-0.515 0/1/3/0/9.52/-0.506
fr__5021_3078_000012 0/20/3/1/19.2/-6.53 1/1/2/0/9.04/1.046
fr__5021_3078_000013 1/0/8/0/15.44/0.533 1/0/7/0/9.92/-0.236
fr__5021_3078_000019 7/2/3/0/9.68/1.418 3/1/2/0/8.96/-0.078
fr__5021_3078_000021 3/0/10/1/19.2/-3.333 0/1/6/0/9.44/-0.191
fr__6348_4991_000002 1/5/6/1/19.2/-5.27 2/0/5/0/10.16/-0.732
fr__6348_4991_000007 1/2/6/1/19.2/-5.836 1/1/3/0/9.6/1.391
fr__6348_4991_000014 4/4/19/0/14.4/0.214 4/5/10/0/10.8/-0.056
fr__6348_4991_000024 1/7/15/0/11.28/-0.71 1/8/13/0/8.72/0.239
fr__6348_4991_000025 1/2/9/0/14.64/-0.769 2/1/4/0/9.92/4.326
fr__6348_4991_000040 2/8/13/1/19.2/-5.667 2/0/11/0/11.52/-0.714
fr__7239_2432_000012 4/6/16/0/18.72/-0.121 4/2/10/0/10.56/0.525
fr__7239_2432_000017 1/2/8/0/14.96/0.051 3/1/3/0/9.44/-0.25
fr__7239_2432_000038 4/6/10/1/19.2/-4.268 1/0/6/0/7.04/0.216
fr__7239_2432_000059 1/2/16/1/19.2/-7.173 1/4/4/0/11.68/-0.887
fr__7239_2432_000061 0/50/4/1/19.2/-7.044 0/2/15/1/19.2/-5.475
fr__7239_2432_000160 2/2/7/0/14.08/3.489 2/3/4/0/8.4/7.098
fr__7239_2432_000177 3/3/7/0/5.44/-0.262 5/0/6/0/3.68/-0.837
fr__78_1028_000010 1/3/2/0/9.68/-0.795 1/0/2/0/7.44/-0.881
fr__8582_4991_000001 1/1/6/1/19.2/-5.009 1/1/6/0/10.24/0.321
fr__8582_4991_000006 2/3/8/1/19.2/-4.563 1/1/4/0/12.08/-0.936
fr__8582_4991_000008 1/3/4/1/19.2/-5.509 1/2/2/0/10.24/0.506
fr__8582_4991_000009 3/11/7/1/19.2/-10.656 0/4/6/0/12.56/-0.887
fr__8582_4991_000012 4/2/2/1/19.2/-5.648 2/1/1/0/9.92/1.957
fr__8582_4991_000013 3/2/8/1/19.2/-4.931 3/2/8/0/11.2/-0.985
fr__8778_2928_000014 1/3/6/1/19.2/-5.942 2/1/5/0/10.56/0.037
fr__8778_2928_000016 2/2/8/1/19.2/-4.896 2/2/6/0/12.08/-0.303
fr__8778_2928_000059 4/2/6/1/19.2/-5.267 3/0/4/0/11.52/0.316
fr__8778_2928_000251 1/2/7/1/19.2/-5.678 0/2/4/0/8.72/-0.874
fr__8778_2928_000256 3/2/2/0/10.56/-0.304 3/1/1/0/8.4/1.136
fr__8778_2928_000284 3/0/7/1/19.2/-6.009 0/1/4/0/11.6/-0.434
fr__8778_2928_000323 1/4/3/1/19.2/-4.916 2/0/3/0/12.72/0.972
fr__8778_2928_000380 1/2/10/1/19.2/-5.55 2/1/4/0/10.56/1.497
===== FILE: CFG1_VS_CFG2_DECOMP_20261215.md =====
# CFG=1 vs CFG=2 decomposition — FX3-500 French panel (2026-12-15)

Coordinator CPU/Gate-0 follow-up. Same checkpoint (FX3 EMA 500), panel
(n=100), seed 11, temperature 0.3, EOS threshold −1.0, cap 240 frames; only
CFG differs (2.0 vs 1.0). Generation artifacts already existed for cfg=2
(R0R4 smoke4); cfg=1 was generated at takeover (R0G0-FX3-500-CFG1) and
scored with `UPB_PRESERVE_CONDITION=upb_true_cfg1`. Decomposition by
Levenshtein alignment of recogniser phone strings (`cfg_decomp.py`,
worker receipt `readout-input-r0r5/cfg_decomp.json` on dgx);
`tail_ins` = insertions after the last matched reference token;
EOS trace = guided-logit journal from the pinned evaluator.

## Corpus results

| subset | cond | ins | del | sub | edits/ref | hyp/ref | mean dur (s) | EOS last mean | EOS max mean |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all (100) | cfg1 | 212 | 488 | 885 | 0.1679 | 0.972 | 16.57 | −3.05 | −1.61 |
| all (100) | cfg2 | 177 | 189 | 620 | 0.1045 | 1.000 | 9.77 | +0.91 | +0.94 |
| completed both (46) | cfg1 | 94 | 198 | 424 | 0.1693 | 0.977 | 13.49 | +0.58 | +0.58 |
| completed both (46) | cfg2 | 93 | 102 | 282 | 0.1128 | 1.001 | 9.25 | +0.97 | +0.97 |
| cfg1 capped (54) | cfg1 | 118 | 290 | 461 | 0.1668 | 0.968 | 19.20 | −6.14 | −3.48 |
| cfg1 capped (54) | cfg2 (same items) | 84 | 87 | 338 | 0.0977 | 1.000 | 10.21 | +0.86 | +0.91 |

Caps: cfg1 54/100, cfg2 1/100 (the same 46 items complete under both;
1 cfg2 cap is inside the cfg1-completed set by the completed-both filter).

## Readings (hypotheses, pending Neon investigation)

- The cfg1 PER penalty is **not** cap inflation alone: on the 46 items
  completed under both conditions, cfg1 still has 0.1693 vs 0.1128
  edits/ref, driven by deletions (198 vs 102) and substitutions
  (424 vs 282) with insertions nearly equal (94 vs 93).
- Capped cfg1 items are not post-end babble by these measures: tail
  insertions are tiny in both conditions (cfg1 capped tail_ins total 3),
  hypothesis/phone ratio is 0.968 (recogniser hears *fewer* phones), and
  the crude tail-repetition proxy is identical (0.045). The extra ~9 s of
  audio on capped items is largely non-phone content for the recogniser
  (silence/drift/repetition below phone level — to be checked acoustically).
- EOS behaviour splits cleanly: cfg2 guided logits end at +0.91 mean
  (crossing −1.0 triggers the countdown stop); cfg1 capped items end at
  −6.14 with max −3.48 (never approach the threshold), while cfg1 items
  that do complete cross late (last +0.58, duration 13.5 s vs 9.2 s for
  the same items at cfg2).
- Implementation note for the mechanism review: at cfg=1 the evaluator
  runs a single conditional row (`use_cfg = cfg != 1.0` drops the
  unconditional row entirely), and `out_eos` is applied to the *guided*
  combination at cfg≠1 but to the conditional output at cfg=1. Decoupled
  flow/EOS guidance is therefore an evaluator-loop change, not a model
  change.

Status: `PROVISIONAL` measurement; causal interpretation is the subject of
the parallel Neon High investigation (bundle `PROMPT_NEON_CFG1_20261215.md`).
No checkpoint, threshold or serving change is authorised by this receipt.

===== FILE: R0_PARENT_RETENTION_20261215.md =====
# R0 parent baseline + retention closure — 2026-12-15

Status: `PROVISIONAL` (operational PASS; scientific promotion still requires
the codec/Gate-2 closure and Neon interpretation). Zero training. Parent
generations are inference-only on checkpoints already pinned in
`R0_PRELOCK_RECEIPT_20261215.md`; panels are the frozen R0 French (n=100)
and Kabyle (146 items / 33 q / 41 k tokens) panels.

## Encoder pin resolution (per checkpoint)

| checkpoint family | training-time encoder source | generation pin used |
|---|---|---|
| FX3/FX3b, K0L/K0Lb continuations | `e01aa348…` | `e58f996` (R0R5, PASS) |
| W2-HYBRID parent | `6e078808…` | `16ceef2` (R0P7) |

R0P6 (parent at `e58f996`) failed closed with CONTRACT_VIOLATION and is
preserved as a technical failure; R0P7 at `16ceef2` passed generation on
dgx (FR) and dgx2 (FR RAW, peer checkpoint file, SHA-256 prefix
`0eedf70c…` = W2 index). Queue SCORE entries for R0P7 did not execute
(dependency BLOCKED / worker exception); scoring was completed manually
with the same validated wrappers (`preserve_score.sh` SHA `d23ad76b…`,
Kabyle `run.sh score`), so no generation was repeated.

## French: parent vs continuations (EMA, matched panel, seed 11)

Corpus PER (real-speech floor 0.178, cap rows in parens): parent W2
0.351 (2/100); FX3 500/2k/4k = 0.104/0.109/0.144 (1/1/1);
FX3b 500/2k/4k = 0.105/0.109/0.143 (1/2/4).

Paired per-sentence change (STIT paired v3, candidate − parent, 100 units):

| comparison | mean ΔPER | 95% CI |
|---|---:|---|
| FX3-500 − W2 | −0.2472 | [−0.2623, −0.2319] |
| FX3-2k − W2 | −0.2397 | [−0.2553, −0.2235] |
| FX3-4k − W2 | −0.1911 | [−0.2207, −0.1492] |
| FX3-2k − FX3-500 | +0.0075 | [−0.0013, +0.0168] |
| FX3-4k − FX3-500 | +0.0561 | [+0.0272, +0.1015] |
| FX3b-2k − FX3b-500 | +0.0073 | [−0.0028, +0.0184] |
| FX3b-4k − FX3b-500 | +0.0717 | [+0.0223, +0.1433] |

Paired files (worker-local): dgx `paired_parent_fr_dgx.json`
SHA-256 `8a2ddce6…`, `paired_fr500_dgx.json` `2249cd0b…`; dgx2
`paired_fr500_dgx2.json` `d719ba10…`.

Reading: the parent cannot realise the French panel (0.35 vs floor 0.178);
500 steps of continuation already reach 0.104–0.105 — below the
real-speech floor, which forbids a naive "acquisition complete" claim
(speaking-rate/active-duration covariate required, see R0R5 readout).
2k adds nothing detectable over 500; 4k degrades significantly in both
seeds. Retention on parent languages is **not** measured by this panel
(it is the French target panel); historical continuation readouts reported
parent PER preserved on calibrated languages, still to be re-closed under
the current contract before any promotion.

## RAW vs EMA (parent, French)

Parent RAW (dgx2, peer checkpoint): corpus PER 0.368, cap 6/100;
per-sentence mean 0.3738 vs FX3b-2k EMA 0.1127 (Δ +0.2611). Parent EMA
per-sentence 0.3527. RAW continuations were not generated in this closure;
RAW checkpoint state exists (`model` + `ema` keys verified by mmap key
listing on FX3-500), so a RAW/EMA discriminator cell is feasible when the
next training block is designed. This readout does not separate RAW/EMA
for the continuation arms themselves.

## Kabyle: parent vs continuations (calibrated q|k cells, validated, AUC 1.0)

| arm | q judged marked (33 tok) | k judged marked — false alarm (41 tok) |
|---|---:|---:|
| W2 parent EMA 8k | 0.121 [0.029, 0.242] | 0.024 [0.000, 0.081] |
| K0L EMA 2k | 0.576 [0.419, 0.742] | 0.000 |
| K0Lb EMA 2k | 0.576 [0.429, 0.742] | 0.024 [0.000, 0.081] |
| real reference | 1.000 | 0.000 |

Acquisition over parent ≈ +0.455 q-recall at unchanged false alarm.
Parent probe rescored artifacts: dgx `R0P7-W2-KAB-EMA` probe/tokens
(2026-12-15, manual `run.sh score`, rc=0).

## Gate-0 CPU forensics (STIT pinned `8b9631f`, existing WAVs, 0 GPU-h)

Energy-estimate instruments (`stit.speech_bounds` + `stit.acoustic`, not
calibrated VAD), same 100-item French panel and references:

| arm | effective speech mean (s) | trail mean (s) | phones/active s⁻¹ | RMS dBFS mean |
|---|---:|---:|---:|---:|
| Real FR | 11.43 | 0.42 | 8.27 | −26.18 |
| W2 EMA parent | 8.77 | 1.09 | 10.85 | −27.58 |
| FX3 500 / 2k / 4k | 8.67 / 9.06 / 9.24 | 0.58 / 0.68 / 0.68 | 10.92 / 10.49 / 10.34 | −27.13 / −25.79 / −23.45 |
| FX3b 500 / 2k / 4k | 8.78 / 9.01 / 9.41 | 0.70 / 0.82 / 0.69 | 10.78 / 10.51 / 10.23 | −27.25 / −26.08 / −23.40 |

Readings (hypotheses, pending core-vs-tail edit split): generated speech
is *faster* than real (phones/active ≈10.2–10.9 vs 8.27), so the
sub-floor PER is not slow hyper-articulation; effective-speech ratio
gen/real is 0.76–0.82. Trail improves from parent (1.09 s) to continuations
(0.58–0.82 s) but stays above real (0.42 s). RMS level drifts upward with
exposure (−27.1 dBFS at 500 → −23.4 at 4k, both seeds), a concrete
overexposure correlate. Clip fraction is 0 everywhere. Worker receipts:
`fr_forensics_dgx.json` / `fr_forensics_dgx2.json` under
`readout-input-r0r5/` on each worker.

## Probe P2 — where the base lives in the encoder (CPU, PXZS1–4 + W2, Kabyle panel)

`encoder_context_probe.py` (identical script SHA on both workers), RAW
weights at 2k, frozen Kabyle panel. At the encoder `out` layer, for every
checkpoint (W2 parent included): plain base readback 1.00; marked-segment
base recovery raw 0.00 but **projected 1.00 for zˤ in all five checkpoints**
(PXZS1–4 and W2). The modifier sweep at `out` collapses raw recovery by
scale 0.75 in all checkpoints identically. Small mid-layer differences exist
(e.g. PXZS1 tˤ ctx1 raw 0.62 vs W2 1.00; PXZS1 zˤ ctx1 projected 0.09 vs W2
0.64) but no wholesale encoder information loss at acquisition.

Reading (PROVISIONAL): the encoder output retains base identity linearly
once the modifier direction is removed, in the parent and in every acquired
checkpoint alike. The strength>1.0 base collapse heard in audio is therefore
**not** encoder information loss at `out`; it is downstream interpretation
(backbone conditioning / dose geometry). The discriminating next step is
activation patching (encoder outputs are already adequate; patch backbone
blocks between PXZS and W2), not encoder retraining. Worker receipts:
`p2_probe_dgx.json`, `p2_probe_dgx2.json` under `readout-input-r0r5/`.

## CFG discriminator (FX3-500 at cfg=1.0, 2026-12-15)

Same checkpoint/panel/seed at cfg=1.0 (direct `run_generate.sh`, EMA):
corpus PER 0.168 but **54/100 items hit the 240-frame cap**, vs cfg=2.0
PER 0.104 with 1/100 caps. Guidance is therefore load-bearing for stopping
in this system, not only for intelligibility: removing it collapses EOS
behaviour while PER moves toward the real-speech floor (0.178). The
sub-floor cfg=2 PER is partly guidance sharpening, and the cap explosion
at cfg=1 supports testing decoupled flow/EOS guidance in E1
(`CFG-DeltaEOS`) before any serving-threshold change. Scored with
`UPB_PRESERVE_CONDITION=upb_true_cfg1`; the queued score entry failed on
the cfg2 condition default and was completed manually, no regeneration.

## Not verified here

Parent-language retention under the current contract, codec round-trip
closure per cell, RAW continuations, K0X/K0Xb@4000 (manifest solution:
frozen Kabyle panel SHA `2b27382d…`, queued only after budget/design
decision), and any causal mechanism for the 4k degradation. No checkpoint
is promoted by this receipt.

===== FILE: NEON_R49_RECONCILIATION_20261215.md =====
# R49 Neon reconciliation — 2026-12-15

- Reviewer: Neon High, `gemini-4-neon-high`, effort `high`, read-only plan mode.
- Prompt source: `reviews/20261215_research/PROMPT_R49_NEON_20261215.md`.
- Bundle marker: confirmed; 8 files inlined.
- Bundle SHA-256: `01d96c2bf3e443feea51eb034d49dff2404c86b8eb1390eb6ad11f149f36c5b3`.
- Exact answer: `NEON_R49_REVIEW_20261215.md`, SHA-256 `ab83eb51fca0fbeff13c14a14b74d364837b3fbf9b5ce66bba079e156b399ec6`.
- Verdict: **HOLD** for the GPU chain as preregistered.

## Reconciliation

1. **Confirmed and adopted:** E1 did not implement teacher forcing; its seed
   list omitted 47; guided-only EOS and head-averaged attention cannot separate
   the proposed mechanisms. The preregistration is amended before any GPU
   queueing.
2. **Confirmed and adopted:** the existing queue generator uses non-`SA-`
   IDs, lacks full source identity and artifact expectations, has permissive
   dependency defaults, and the runner can mask scorer failures. No generated
   entry is accepted for R49.
3. **Confirmed and adopted:** dgx2 has divergent EOS runner hashes and the
   hard-coded mutable staging path would make a copied script ineffective. The
   stale route remains blocked; a new immutable staging root and full hashes
   are required.
4. **Confirmed and adopted:** E0 needs distinct target-content and acoustic
   speech-end labels; E2 needs tail-trim as well as lead-trim, a locked
   within-speaker/cross-speaker panel and a resolvable paired rule; M needs
   multi-seed paired bounds and explicit invalid-instrument handling; U-0 must
   start with a small codec calibration gate.
5. **Not adopted as evidence:** Neon’s hypotheses about the likely failure
   mechanisms remain hypotheses until the corrected probes run. No threshold,
   checkpoint, MIT label or release is promoted from this review.

Immediate action is CPU-only recovery and targeted historical result retrieval.
GPU work resumes only after the corrected executable chain is independently
reviewed and passes the global and R49 sub-budget guards.

===== FILE: NEON_R49_REVIEW_20261215.md =====
Confirmed: `END OF INPUT` marker visible; 8 files inlined (`R49_PREREG`, `QUEUE_FACTORIAL`, `RUN_FACTORIAL`, `EOS_FACTORIAL_GEN`, `BUILD_FACTORIAL`, `BUDGET_GUARD`, `QUEUE_WORKER`, `STAGE0_AUDIO`).

*Tag legend used throughout: `[MEASURED FACT]` = directly observed in the 8 inlined files (no commands executed, no external files read); `[HYPOTHESIS]` = scientific/operational inference not yet empirically verified; `[RECOMMENDATION]` = concrete corrective action or alternative.*

---

## 1. Scientific Discrimination and Separation from Release Promotion, MIT Training, and E3

### Separation of tracks and governance
- `[MEASURED FACT]` `R49_PREREG` explicitly excludes E3/stop-head refitting, new anchors, MIT training, and uploads, forbids promoting exploratory results to release claims, and keeps release, G1.1-MIT, and research milestones separate.
- `[MEASURED FACT]` E1 explicitly prohibits threshold or checkpoint selection, and M explicitly forbids interpreting serving gates (`zero crashes/unknowns`, `cap-rate delta <= 1 pp`) as evidence that MIT labels are superior.
- `[RECOMMENDATION]` Add an explicit non-promotion clause to `E2-heldout` stating that passing `E2-heldout` validates an inference-side prompt preprocessing candidate only and does not itself alter the G1 serving contract or promote a release without separate release-gate verification.

### Phase-by-phase scientific discrimination and script mismatch
- `[MEASURED FACT]` **E0 vs `STAGE0_AUDIO`:** `STAGE0_AUDIO` computes only 20 ms RMS energy above `max(0.05 * rms.max(), 1e-4)` on `row["audio"]`, hardcodes `"status": "EXPLORATORY"` and `"vad_ground_truth": False`, and has no reference timestamps, MAE calculation, trailing-silence false-alarm calculation, or loop/babble detector.
- `[HYPOTHESIS]` Even if an acoustic speech-end detector meets `MAE <= 50 ms` and `trailing-silence FA <= 5%`, it will still fail to separate *valid target-speech completion* from *post-completion loops or babble*, because loops and babble contain vocal energy up to the frame cap. Moreover, peak-relative thresholding (`0.05 * rms.max()`) can clip quiet final obstruents/nasals on files with loud transients while triggering trailing-silence false alarms on high-noise-floor files.
- `[MEASURED FACT]` **E1 vs `EOS_FACTORIAL_GEN` and `BUILD_FACTORIAL`:** `R49_PREREG` E1 specifies *"teacher-forced real-target, seed-11 and seed-29/47 cap trajectories"*. However, `EOS_FACTORIAL_GEN` implements only free-running autoregressive decoding (`x_lat = latent[:, None, :]`, no teacher-forcing mode), `QUEUE_FACTORIAL` hardcodes seeds `(11, 29, 3, 5, 7, 13, 17, 23)` (omitting seed `47`), and `BUILD_FACTORIAL` constructs a 12-text × 16-prompt crossing rather than a real-target teacher-forced vs seed-11 vs seed-29/47 diagnostic panel.
- `[MEASURED FACT]` **CFG blind spot in `EOS_FACTORIAL_GEN`:** `EOS_FACTORIAL_GEN` computes `z = z_all[1:2] + cfg * (z_all[0:1] - z_all[1:2])` and evaluates `flow_lm.out_eos(z)` only on guided `z`, while capturing attention only on row `0` (`q[0]`, `k[0]`) and saving only guided `z`.
- `[HYPOTHESIS]` Without logging `out_eos(z_cond)` and `out_eos(z_uncond)` separately, E1 cannot distinguish conditional stop-head weakness from CFG-amplified unconditional drift suppressing EOS.
- `[MEASURED FACT]` **E2 vs `BUILD_FACTORIAL`:** `R49_PREREG` E2 specifies *"raw, deterministic lead-trim and supported prompt controls (within-speaker and cross-speaker strata separately)"* and warns *"Speaker changes are never interpreted as prompt-tail causality"*. `BUILD_FACTORIAL` has no trimming transform, no raw-vs-trim factor, and no within-speaker different-utterance stratum (non-`own` prompts come from other recordings without speaker stratification).
- `[HYPOTHESIS]` `R49_PREREG` contains an internal ambiguity between **"lead-trim"** (leading silence) and **"prompt-tail causality"** (trailing silence), and trimming alters prompt latent length (`n_v`), confounding silence removal with prompt-length reduction unless a duration-matched control is included.
- `[MEASURED FACT]` **M (MIT compatibility/adjudication):** No executable script for M-CPU or M-GPU is inlined or hash-pinned. `R49_PREREG` runs MIT labels inference-only through `G1/A0` (trained on historical IPA).
- `[HYPOTHESIS]` On an inference-only `G1/A0` checkpoint, a cap-rate or phonetic drop under MIT IPA conflates *MIT frontend/table defects* with *symbol/convention distribution shift relative to G1's training IPA* unless an IPA-diff and CPE-token coverage audit is run first. Additionally, `RUN_FACTORIAL` explicitly documents that the wav2vec2 scorer fails its real-speech floor on Yoruba (`yo`), so M cannot rely on wav2vec2 phonetic deltas for `yo` (and potentially `xh`).
- `[MEASURED FACT]` **U-0 (compositional calibration):** No executable script is inlined or hash-pinned. `R49_PREREG` combines codec separability calibration and paired-seed G-ctl/geodesic/tomography into a single `1.5 GPU-h` phase.
- `[HYPOTHESIS]` Combining calibration and downstream mechanism runs into one ungated stage risks spending GPU-h on cells that fail codec calibration (`CODEC_CEILING`).

---

## 2. Coherence of Thresholds, `missing=attempted`, and Paired Controls

- `[MEASURED FACT]` `R49_PREREG` requires `missing=attempted` bounds and paired common-sample results in the *Required readout*, but none of the five phase decision rules define how missing/invalid/unaligned rows enter the pass/fail inequalities.
- `[HYPOTHESIS]` In **E2**, if raw prompts cap more often than trimmed prompts and capping rows fail alignment/scoring, comparing only valid rows creates selection bias, while comparing common-sample rows alone ignores newly recovered utterances. Both paired common-sample deltas and `missing=attempted` worst-case/best-case bounds must be wired directly into the gate.
- `[MEASURED FACT]` **E0 gate (`MAE <= 50 ms`, `trailing-silence FA <= 5%`):** Neither sample size $N$, stratum quotas, ground-truth annotation protocol, nor the definition of a trailing-silence event (e.g., duration threshold) is specified; `STAGE0_AUDIO` already has a `"valid": False` return path whose accounting in E0 is unspecified.
- `[HYPOTHESIS]` If the manual E0 audit has small $N$ (e.g., 20–30 items), `<= 5%` corresponds to at most 1 item, giving poor precision; and `"valid": False` rows must count as failures in the denominator under `missing=attempted`.
- `[MEASURED FACT]` **E2 gate (`caps reduced >= 3 pp OR >= 40% relative`, `premature truncation <= +0.5 pp`, `does not worsen calibrated phonetic/intelligibility readouts`):** No sample size $N$, operational definition of premature truncation, target metric, or non-inferiority margin is specified.
- `[HYPOTHESIS]` Three statistical incoherences exist here:
  1. `+0.5 pp` requires at least $N \ge 400$ paired generations per arm to resolve even 2 events (at $N \le 200$, a single event is $\ge 0.5\text{–}1.0\text{ pp}$).
  2. Using `OR` (`>= 3 pp OR >= 40% relative`) lets a clinically negligible 3 pp drop on a 60% cap stratum pass.
  3. Requiring zero point-estimate worsening (`<= 0`) with no non-inferiority margin gives ~50% false-failure under a true null effect.
- `[MEASURED FACT]` **M gate (`zero crashes/unknowns`, `cap-rate delta within 1 point`, 150 rows/language):** `R49_PREREG` simultaneously requires retaining all `unsafe`/`alignment`/`no-table` strata and does not state seed multiplicity.
- `[HYPOTHESIS]` At 1 seed × 150 rows/language, 1 row is `0.67 pp` and 2 rows are `1.33 pp`, so a `1 pp` per-language cap-rate gate is narrower than single-seed discrete variance. Furthermore, "zero unknowns" conflicts with retaining `no-table`/`unsafe` strata unless "zero crashes and zero *untagged* unknowns on clean-executable rows" is explicitly distinguished from fail-closed tagged non-authoritative strata.
- `[MEASURED FACT]` **U-0 gate (`AUC_codec >= 0.80`, `d_codec >= 1.0`, `TCE >= 0.70`, `OTL <= 0.25`):** Exact formulas (e.g., whether `d_codec` is Cohen's $d$ on codec-reconstructed vs raw audio or latent probes; exact definitions of `TCE` and `OTL`), minimum pair counts, alignment-coverage floor, and twin false-alarm threshold are not specified.
- `[HYPOTHESIS]` `AUC_codec` and `d_codec` alone do not guarantee low operating-point twin false-alarm rate; omitting alignment coverage and `missing=attempted` bounds risks locking cells with high alignment dropout.

---

## 3. Queue Dependency, Budget, and Integrity Assertions — Silent Violations in Existing Scripts

### Budget guard violations (`BUDGET_GUARD` vs `QUEUE_FACTORIAL` / `RUN_FACTORIAL`)
- `[MEASURED FACT]` `BUDGET_GUARD` (`uncounted()`) refuses any standalone queue (`standalone.json`, local or peer) containing an entry whose `id` does not start with `"SA-"`, and passes prefix filter `"R10,SA"` to `experiments/r9/v3/budget_guard.py`.
- `[MEASURED FACT]` `QUEUE_FACTORIAL` emits entry IDs prefixed with `"R9b-EOSFACT-..."`.
- `[MEASURED FACT]` `BUDGET_GUARD` skips `uncounted()` on `UPB_CAMPAIGN_QUEUE` (`if q != env["UPB_CAMPAIGN_QUEUE"]: uncounted(entries, q)`).
- `[MEASURED FACT]` Therefore: queueing `QUEUE_FACTORIAL` entries into `standalone.json` will cause `BUDGET_GUARD` to fail-closed and block subsequent stages; queueing them into `UPB_CAMPAIGN_QUEUE` will allow their GPU-hours to run **silently uncounted** against the 180 GPU-h global ceiling.
- `[MEASURED FACT]` Neither `QUEUE_FACTORIAL` nor `RUN_FACTORIAL` invokes `BUDGET_GUARD` in `preflight` or carries a stage GPU-h estimate, and `BUDGET_GUARD` only checks the global `UPB_BUDGET_CEILING` (180 GPU-h), not R49's `4.9 GPU-h` sub-ceiling or per-phase ceilings.
- `[MEASURED FACT]` `BUDGET_GUARD` hardcodes `cat ~/upb-runtime/queues/standalone.json` over SSH on `UPB_PEER_SSH` rather than reading a configured peer runtime path.

### Queue dependency and artifact-contract violations (`QUEUE_WORKER` vs `QUEUE_FACTORIAL` / `RUN_FACTORIAL`)
- `[MEASURED FACT]` In `QUEUE_WORKER`, `DEFAULT_ALLOW` includes `"FAIL"` and `"INCONCLUSIVE"`. Any gated R49 entry (such as `E1`/`E2` gated on `E0 PASS`, or `E2-heldout` gated on `E2 PASS`) that uses `depends` without explicitly setting `"allow_dependency_status": ["PASS"]` will **silently run even if its upstream gate failed or was inconclusive**.
- `[MEASURED FACT]` `QUEUE_FACTORIAL` omits `"expect"`. In `QUEUE_WORKER`, an entry without `"expect"` finishes with `artifact_state = "UNVERIFIED"`, which causes any downstream consumer specifying `requires: [{"id": ..., "artifact_state": "READY"}]` to become `BLOCKED` (unless it pins `run_id` manually).
- `[MEASURED FACT]` `QUEUE_FACTORIAL` `STAGES` mode generates `S1`, `S2`, `S3` with empty `depends: []` (shallow-copied from `base`), so `S2` and `S3` do not depend on `S1`/`S2`.
- `[MEASURED FACT]` In `QUEUE_WORKER`, `reconcile_dependencies()` only propagates and auto-unblocks `depends` (local queue only), not `requires`. A consumer blocked by `admission()` via `requires` has no `blocked_origin = "dependency"` and will not auto-unblock after producer retry. Cross-queue `requires` (`"queue": path`) requires a local file path and silently `"WAIT"`s indefinitely if unreadable, so cross-worker dependencies (`dgx` E0 → `dgx2` U-0) are not natively synchronized.
- `[MEASURED FACT]` `RUN_FACTORIAL` violates R49's stage-separable `generation → scoring → readout` retry design by bundling manifest build, GPU generation, recognition input prep, and GPU CTC scoring into one monolithic entry.
- `[MEASURED FACT]` **Critical silent-pass bug in `RUN_FACTORIAL`:** `score_recognition.py` is wrapped in `set +e ... rc=$? ... set -e`, and `RUN_FACTORIAL` still writes `"status": "COMPLETE"` and exits `0` regardless of `rc` (even on CUDA OOM, crash, or missing output, setting `SCORER=NO_RECOGNITION`). Because `QUEUE_FACTORIAL` sets `"pass_statuses": ["COMPLETE"]`, `QUEUE_WORKER` classifies a crashed scoring stage as `PASS`.
- `[MEASURED FACT]` `RUN_FACTORIAL` checks recording completeness via `find "$OUT/diag" -name '*.npz' | wc -l` vs `n_gen`, which counts any pre-existing/stale `.npz` files in `$OUT/diag` (especially across `STABLE_ID` reuse) rather than checking exact 1-to-1 key correspondence.

### Instrumentation and data-integrity defects (`EOS_FACTORIAL_GEN`)
- `[MEASURED FACT]` `EOS_FACTORIAL_GEN` maps `(str(Path(r["prompt_audio"]).resolve()), r["ipa"]) -> r["filename"]`. Any two manifest rows sharing the same resolved prompt audio and IPA string silently collide, overwriting `.npz` diagnostic files.
- `[MEASURED FACT]` `EOS_FACTORIAL_GEN` relies on monkeypatching `serving.PhonemeBatchTTS.voice_latents` to track `CAPTURE["prompt"]`, and skips `.npz` saving during the 60-frame parity probe (`max_frames > 60`).
- `[HYPOTHESIS]` If `eval_upb_native.py` (not inlined) caches voice latents across rows sharing a prompt path, `CAPTURE["prompt"]` will remain stale and silently misattribute or drop `.npz` diagnostics, without failing the 60-frame parity probe.
- `[MEASURED FACT]` `install_attention_capture` executes `s.masked_fill(~attn_mask[0, :, -1:], float("-inf"))`, assuming boolean `attn_mask` and identical Q/K head counts (non-GQA).

---

## 4. Handling of Known `dgx2` Hash Drift (Fail-Closed Audit)

- `[MEASURED FACT]` `dgx2` hash drift is **NOT** handled fail-closed by the current scripts; in fact, the pinned scripts actively contradict the preregistered mitigation:
  1. `R49_PREREG` requires that a stale `dgx2` copy be *"copied to a new immutable staging path, never silently accepted"*. Yet `QUEUE_FACTORIAL` hardcodes `R9 = "/home/user/fable-upb-staging/regression/upb_native_r9"` and `RUN_FACTORIAL` hardcodes `STAGE=/home/user/fable-upb-staging` and `R9=$STAGE/regression/upb_native_r9`. Running the pinned `run_factorial.sh` (`e602331f...`) from a new immutable staging path would silently jump back to the stale `/home/user/fable-upb-staging/regression/upb_native_r9` tree.
  2. `QUEUE_FACTORIAL` does not use `QUEUE_WORKER`'s built-in `source_identity` manifest mechanism (`scripts/check_source_identity.py`).
  3. `QUEUE_FACTORIAL`'s `preflight` checks only the first 16 hex characters (`cut -c1-16`) of `eval_upb_native.py` and checks **zero** hashes for `run_factorial.sh`, `eos_factorial_gen.py`, `build_factorial.py`, `prepare_recognition_input.py`, `score_recognition.py`, `stage0_audio.py`, or the checkpoint.
  4. `RUN_FACTORIAL` only records `sha256sum ... > "$OUT/source_hashes.sha256"` (overwriting previous stages) and never asserts equality against pinned digests.
  5. No hashes are pinned in `R49_PREREG` for the scripts that actually execute E0 calibration, E1 teacher forcing, E2 trimming/manifest building, M, or U-0.
- `[RECOMMENDATION]` Require every R49 queue entry on both `dgx` and `dgx2` to declare `QUEUE_WORKER`'s `source_identity` manifest covering full 64-hex SHA-256 digests of every executed script, imported local module, and target checkpoint, and replace hardcoded staging paths in a new reviewed wrapper (with a new pinned SHA-256) that resolves its own directory (`SCRIPT_DIR`) or a required `UPB_STAGE_ROOT` env var and fails closed if unset or mismatched.

---

## 5. Concrete, Low-Cost Alternatives for Under-Specified Phases

- `[RECOMMENDATION]` **E0 (0 GPU-h, CPU-only):**
  - Lock a stratified audit manifest of $N = 60\text{–}80$ existing waveforms (e.g., 20 capping waveforms, 20 paired seed-11 stopping twins, the 3 human-listening rows, 20 matched real targets).
  - Separate two explicit calibration readouts: (a) acoustic speech-end MAE (`<= 50 ms`) and trailing-silence FA (`<= 5%`, with trailing silence explicitly defined, e.g., `>= 200 ms` terminal non-speech) against manual/validated timestamps, counting `"valid": False` as failures under `missing=attempted`; (b) target-content-completion time vs loop/babble classification (e.g., forced-aligner/ASR end-of-target-text timestamp + post-completion vocal-energy ratio).
- `[RECOMMENDATION]` **E1 (`<= 0.6 GPU-h`, sharper discrimination):**
  - Write and review a small companion diagnostic script (preserving historical `eos_factorial_gen.py` untouched) that runs 3 matched passes on 20–30 cap-prone items + 10–20 matched never-capping controls:
    1. Teacher-forced Mimi-encoded real target latents;
    2. Free-running seed-11 (stopping twin);
    3. Free-running seed-29 and seed-47 (capping twins), plus a low-cost noise-switch counterfactual around baseline stop frame `w` (`w-5..w+5`) reusing `EOS_FACTORIAL_GEN`'s already-implemented `--noise-plan` engine.
  - Record `eos_guided`, `eos_cond = out_eos(z_cond)`, `eos_uncond = out_eos(z_uncond)`, `first_eos_crossing_frame`, and conditional attention cursor. Pre-register the 3-way classification rule (stop-head/CFG weakness vs attention stall vs stochastic flow drift).
- `[RECOMMENDATION]` **E2 (`1.2 GPU-h` + `0.4 GPU-h` held-out):**
  - Resolve the lead-trim vs tail-trim ambiguity by running a 4-arm matched ablation on identical `(text, speaker, seed)` tuples: `P0` raw prompt, `P1` deterministic tail-trim (fixed pad, e.g., 40 ms), `P2` deterministic lead+tail edge-trim, and `P3` within-speaker alternative-utterance length-matched control (separating silence removal from `n_v` length reduction and speaker identity). Keep cross-speaker as a separate descriptive stratum.
  - Size each arm to $N \ge 400$ paired generations (e.g., 50 texts × 8 seeds or 100 texts × 4 seeds) so `+0.5 pp` premature truncation is resolvable; tighten cap-reduction gate to `>= 3 pp AND >= 20% relative` (or baseline-stratified); define premature truncation operationally using the locked E0 instrument; specify a non-inferiority margin + `missing=attempted` rule for phonetic/intelligibility readouts on valid-scorer languages only.
- `[RECOMMENDATION]` **M (`0 GPU-h` M-CPU + `1.2 GPU-h` M-GPU):**
  - In M-CPU, run an exact historical-vs-MIT IPA diff and CPE tokenization/OOV audit over all 150 rows/language (`sw/xh/yo`) stratified by clean vs `unsafe`/`alignment`/`no-table`, separating table defects from G1 symbol-convention shift before spending GPU-h.
  - In M-GPU, run multi-seed paired evaluation (e.g., 4 seeds × 150 rows = 600 paired generations/language, fitted to 1.2 GPU-h) so `1 pp` is above single-row noise; gate separately on `0 crashes / 0 untagged unknowns` on clean rows while verifying fail-closed status on retained unsafe/no-table strata; report both paired clean and `missing=attempted` bounds; pre-declare invalid-scorer cells (e.g., Yoruba wav2vec2) as `INSTRUMENT_INVALID` rather than gating on them.
- `[RECOMMENDATION]` **U-0 (`1.5 GPU-h` split into `U-0a` + `U-0b`):**
  - Split into `U-0a` (~0.25 GPU-h: codec encode→decode round-trip calibration on known positive and twin-negative real recordings, computing `AUC_codec`, Cohen's `d_codec`, alignment coverage, operating-point target recall AND twin false alarm, with `missing=attempted` bounds and minimum $N$) → gate `allow_dependency_status: ["PASS"]` → `U-0b` (~1.25 GPU-h: paired-seed G-ctl/geodesic/tomography ONLY on cells locked by `U-0a`, with explicit pre-registered formulas for `TCE` and `OTL`).

---

## What Remains Unverified in This Review
- `[MEASURED FACT]` The following referenced components were not inlined and were not inspected: `eval_upb_native.py`, `experiments/r9/v3/budget_guard.py`, `scripts/check_source_identity.py`, `verify_artifacts.py`, `prepare_recognition_input.py`, `score_recognition.py`, live worker queue files, `UPB_BUDGET_CEILING`, and the yet-to-be-provided executables for E0 calibration, E1 teacher forcing, E2 trimming, M, and U-0.
- `[MEASURED FACT]` This is an independent read-only scientific review only — not an implementation test, release gate, or owner authorization.

---

## Verdict: **HOLD**

Do not queue the R49 GPU chain until the following blocking fixes are completed and re-verified:

1. **Fix budget-ID and budget-guard compliance (`SA-` prefix + preflight guard + 4.9 GPU-h sub-ceiling):** All standalone queue entries must use `SA-` IDs (never `R9b-`), must invoke `budget.py` in `preflight` with explicit per-stage GPU-h estimates, and must enforce R49's `4.9 GPU-h` aggregate reservation (not only the 180 GPU-h global ceiling).
2. **Make `dgx2` hash drift genuinely fail-closed:** Remove hardcoded `/home/user/fable-upb-staging/regression/upb_native_r9` paths in a new reviewed runner (so an immutable staging path is actually executed), attach full 64-hex `source_identity` manifests to every entry covering all scripts and checkpoints, and pin the exact executables for every phase (E0, E1, E2, M, U-0).
3. **Fix queue fail-open and stage-isolation bugs:**
   - Set `"allow_dependency_status": ["PASS"]` explicitly on every gated entry (do not rely on `QUEUE_WORKER`'s `DEFAULT_ALLOW`, which accepts `FAIL` and `INCONCLUSIVE`).
   - Add `"expect"` specs to every producer entry so `artifact_state` reaches `"READY"` for downstream `requires`, and add explicit `depends` between progressive stages.
   - Split generation, scoring, and readout into separate queue entries (or fail-closed on non-expected `score_recognition.py` exit codes rather than converting crashes into `COMPLETE`/`PASS`), and verify exact 1-to-1 `.npz` key completeness instead of `find | wc -l`.
   - Fix `(prompt_audio, ipa)` key collision in `EOS_FACTORIAL_GEN` and verify `voice_latents` is not cached ahead of `CAPTURE["prompt"]` in `eval_upb_native.py`.
4. **Provide reviewed, pinned executables matching the preregistered designs:**
   - E0 calibration script (speech-end MAE + trailing-silence FA + loop/babble separation against reference timestamps, not `STAGE0_AUDIO` alone);
   - E1 teacher-forcing + `eos_cond`/`eos_uncond` diagnostic script;
   - E2 deterministic prompt-trim and within-speaker/cross-speaker manifest builder;
   - M-CPU/M-GPU and U-0a/U-0b scripts.
5. **Tighten under-specified phase gates before execution:** Resolve E2 lead-trim vs tail-trim ambiguity, specify sample sizes/seed counts so E2 (`0.5 pp`) and M (`1 pp`) thresholds are statistically resolvable, integrate `missing=attempted` bounds and non-inferiority margins into E0/E2/M/U-0 gates, distinguish clean-row crashes from tagged fail-closed strata in M, and write exact formulas plus twin false-alarm/alignment-coverage gates for U-0 (`d_codec`, `TCE`, `OTL`).

===== FILE: R0_R5_READOUT_20261215.md =====
# R0R5 continuity readout — 2026-12-15

Status: `PROVISIONAL`; operational chain complete, scientific promotion deferred pending independent interpretation and the missing retention/codec closure. Neon specifically recommends reserving `REQUIRES RE-EVALUATION` for a discovered defect, not for a readout that is simply incomplete.

## Scope and integrity

This is the lean, generation-only R0 continuation block. It reused the frozen French and Kabyle panels and existing checkpoints; it did not train or regenerate the already valid smoke panels.

- dgx: `FX3` EMA at 2,000 and 4,000 steps; `K0Lb` EMA at 2,000 steps.
- dgx2: `FX3b` EMA at 2,000 and 4,000 steps; `K0L` EMA at 2,000 steps.
- Generation, scoring, provenance and expected record/audio counts passed for every live R0R5 entry.
- Generator SHA-256: `b3ecc70371bb8021241d1fde790eba76aca5d423866625d4c68ac9d607c6b58c`.
- Scoring wrapper SHA-256: `d23ad76b42d34103a0726f25768272e6e76aca769c6816283f253ef243bc7606`.
- Pairing source used for this readout: `experiments/nc1/paired_recognition.py`, SHA-256 `d34bebee55182c0fe5f0f30e5be98efc76485fed3269f71e1d921baeadc44b40`.
- Remote pairing output: `~/upb-runtime/readout-input-r0r5/paired_r0r5.json` on dgx, SHA-256 `6f548eed802e839f9c1ba9a7542285e9d8f2f5cb34ed508e8fcb6fa434e9ff0e`.

The first failed R0 chains and their recovery remain preserved in `R0_RECOVERY_20261215.md`; they are not scientific evidence.

## French: matched dose result

All four recognition readouts contain 100/100 items, use the same `fr` panel and `upb_true_cfg2`, and pass the scorer contract. The real-speech diagnostic floor is PER `0.177792` (recognizer/instrument reference, not a model target).

| comparison | paired mean PER change (candidate − baseline) | 95% paired interval | cap count | interpretation |
|---|---:|---:|---:|---|
| FX3 4k − FX3 2k | +0.048553 | [0.019479, 0.093373] | 1 vs 1 | worse at 4k on this matched panel |
| FX3b 4k − FX3b 2k | +0.064422 | [0.018841, 0.129200] | 4 vs 2 | worse at 4k on this matched panel |
| FX3b 2k − FX3 2k | −0.000375 | [−0.011409, 0.011126] | 2 vs 1 | no detectable seed/worker difference at 2k |
| FX3b 4k − FX3 4k | +0.015494 | [−0.013118, 0.057066] | 4 vs 1 | no decisive cross-seed difference at 4k |

Corpus PERs were:

- FX3: `0.108921` at 2k and `0.144416` at 4k;
- FX3b: `0.108709` at 2k and `0.143145` at 4k.

The lean matched result strengthens the already registered hypothesis that prolonged constant-rate exposure can degrade French rather than improve it. It does **not** identify whether the mechanism is forgetting, learning-rate exposure, EMA/stopping, or another cause. It also does not close parent-language retention because no new parent panel was generated in this lean block.

## Kabyle: calibrated q/k probe

Both 2k panels contain 292 items and 1,464 tokens; 12 items were flagged and 2 tokens abstained as specified by the probe. The calibrated `q|k` cells are usable for the all-position aggregate.

| arm | q judged marked | k judged marked (false alarm) |
|---|---:|---:|
| K0L EMA 2k | 0.576 [0.419, 0.742] | 0.000 [0.000, 0.000] |
| K0Lb EMA 2k | 0.576 [0.429, 0.742] | 0.024 [0.000, 0.081] |
| real reference | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] |

This is compatible with acquisition of a partially expressed `q` contrast at 2k, but it is not a promoted finding: the observed q recall is below the real reference, the K0L/K0Lb difference is small and not independently adjudicated here, and existing R0 rules still require the full retention and codec closure. No claim is made for other Kabyle contrasts from this block.

### Rule-2 denominator and worker-probe correction

The q/k cells above were checked against the scored-token denominators rather than inferred from the aggregate token count. Each model and the real reference has exactly 33 scored `q` tokens and 41 scored `k` tokens in the 2k panel on both worker outputs. The 12 flagged items and 2 unmapped tokens belong to other contrasts and are not silently included in either q or k cell.

The original K0L worker probe used a different local probe implementation from the dgx K0Lb probe. To remove that operational confound, K0L was rescored on dgx2 with the exact dgx probe source, SHA-256 `c9eca6c9de04938e2b7b9fed3e968068150bf3de33eaa3d6a08759e495e0b8d9`, into separate `.unified.json` and `_unified.jsonl` artifacts. The unified K0L output is `~/upb-runtime/exp/nc1/R0R5-K0L-2000-EMA/gen_kab_zx_k0l/R0R5-K0L-2000-EMA_probe.unified.json`, SHA-256 `7b24868d97638105ecbd47f57030306ff79ab4ef26e1c71287e1949dd8092fbf`; its q/k cells and aggregate statistics are identical to the original K0L result. This closes the q/k cell comparison, but not broader probe-output parity or the remaining non-q/k contrasts.

## Zero-GPU French tail diagnostic

The worker CPU wrapper was used to compute edit-operation counts, paired item deltas and generated WAV durations from the same four recognition outputs. This is diagnostic, not a new evaluator contract.

- `FX3` 4k−2k: mean item delta `+0.048553`, median `+0.024490`, 10% trimmed mean `+0.028572`; 60/100 items worsened, 34 improved, 6 tied. Removing the one capped item from each arm leaves mean delta `+0.048727`, so the degradation is not explained by cap rows alone. Aggregate edit counts (insertions, deletions, substitutions) changed `262/176/590` → `386/234/743`.
- `FX3b` 4k−2k: mean `+0.064422`, median `+0.020105`, 10% trimmed mean `+0.026707`; 67/100 worsened, 22 improved, 11 tied. Removing both capped rows leaves mean delta `+0.025299`; aggregate counts changed `260/162/604` → `422/225/704`.
- The worst regression is the same text, `fr__13634_14327_000098`, in both seeds, but with different failure modes: FX3 grows from 2.32 s / 29 frames to 8.56 s / 107 frames, while FX3b changes from a 19.2 s cap / 240 frames to 6.88 s / 86 frames. This supports a text-triggered instability with stochastic EOS/flow outcomes, not a uniform phoneme shift.
- FX3b also has two cap rows at 2k and four at 4k; the cap-excluded degradation remains positive. The diagnostic therefore supports investigating EOS/tail dynamics first, while it cannot distinguish them from target overexposure or recognizer sensitivity.

## Decision

1. Keep French 2k as the economical continuation operating point for the next preregistered comparison; do not extend plain exposure to 4k as an automatic default.
2. Do not start a new training from this readout alone. The registered R0 budget was respected, and the next training decision still needs parent-retention evidence and Neon reconciliation.
3. Preserve the continuation-vs-balanced-replay and new-anchor alternatives. The data support investigating exposure/retention controls, not choosing continuation as the universal solution.
4. R49/E0–E2/M/U remains held independently by the preregistration defects recorded in `NEON_R49_REVIEW_20261215.md`; this R0 result does not repair those gates.

## Not verified here

Parent-language retention, RAW-vs-EMA separation, codec/recognizer closure for every planned contrast, a causal mechanism for the French 4k degradation, and any universal-language or zero-shot conclusion were not verified by this lean block.

===== FILE: CAUSAL_EMA_RESULTS_20261215.md =====
# EMA causal prosody suite — completed exploratory readout

Date: 2026-12-15. Status: **EXPLORATORY_COMPLETE; no promotion**.

## Operational closure

The first dependent readout attempt is preserved as `NO_RESULT`: the worker had
an older copy of `run_causal_readout.py` and rejected the valid no-event
identity controls under the old contract. This was an operational deployment
failure, not a model verdict. The local tested script was redeployed and its
SHA-256 was checked on `dgx2` before retry:

`bbdd10ce2bc1f7a7b87e16f1dc59576131babbbf90a727ba6b67f971b1593d16`

The retry completed with `EXPLORATORY_COMPLETE`, `control_failures=[]`, and
readout SHA-256
`095501bf113382c8c7931f193afdaa10640b20a783a345a566f94179ff0c9bee` at
`~/upb-runtime/exp/prosody/A1-causal-readout-feb7464a-r1/readout.json` on
`dgx2`. All five generation arms and the multi-seed baseline completed; all
six STIT reports returned `PASS` with exit code 0. No training was launched.

## Measured

- The typed channel is causally active on the modified rows at seed 11: all
  applicable identity controls are sample-identical (`max_abs_diff=0`), with
  109/109 shifted no-op rows, 48/48 type-swap no-event rows, and 49/49
  unknown/null controls unchanged. This establishes an input-conditioned
  waveform response, not human-like prosody.
- Removing internal boundary labels produces a large exploratory RMS signal on
  the 18 internal-event rows: boundary hit rate falls from `0.6389` to `0.1389`
  for `null_known_true` and `0.1944` for `unknown_boundary`. The direct
  `unknown_boundary - null_known_true` contrast has 78 event-bearing rows and
  48 exact no-event controls; all no-event deltas are zero, while event-row
  mean absolute deltas are nonzero. All event-row medians are zero, however.
- Position shifting disrupts the original pause locations but does not show
  directed relocation to the shifted target. The preregistered distance
  interaction is `-0.0584` on 11 paired rows, but the arm is actually farther
  from the shifted target (`0.1024`) than baseline (`0.0933`). The position
  result is therefore not evidence of controllable relocation.
- Type-swap is a weak placebo-like perturbation in the identifiable strata:
  `minor_only` is absent, `major_only` is final-only (`n=61`), and the mixed
  `n=18` stratum confounds internal and final swaps.
- Seed variation is much larger for aggregate timing: seeds 29/47 produce
  18 max-frame hits and about `+0.77–0.83 s` mean duration relative to seed 11.
  This makes pooled duration and EOS conclusions fragile until the seed/EOS
  anomaly is audited.

## Evidence level and limits

This is **exploration**, not confirmation or a publishable result. The STIT
pipeline executed successfully, but the instrument uses an uncalibrated
peak-normalized RMS envelope (`calibrated_vad=false`, `word_alignment=false`)
and the suite has no forced alignment, calibrated VAD, ASR/phonetic fidelity,
confidence intervals, missing-sample bounds, or human listening. One
`null_known_true` output hit the frame cap. The full readout contains STIT
reports; the independent Neon bundle intentionally omitted their bulky
per-observation section, so Neon’s “STIT not verified in the excerpt” is a
review-scope limitation, not evidence that the STIT stage failed.

## CPU follow-up on the EOS anomaly

The saved-output audit was run read-only through the worker CPU wrapper after
verifying the deployed script hash
`97f90231dc33ccf2ef5957ff32eebf71e2b9757b50b832574faeac60098de7de` against
the local revision. The multi-seed seed-11 records match the existing A1 EMA
baseline on all 127 common rows and all checked fields, including waveform
SHA-256, frames, duration, cap flag and filename (`seed11_identity_pass=true`).
The EOS anomaly is therefore not explained by a seed-11 staging mismatch:
seed 29 has 10/127 frame-cap rows (1 cs, 2 xh, 7 yo), seed 47 has 8/127
(1 cs, 1 en, 2 xh, 4 yo), while seed 11 has 0/127. This makes the large
seed-dependent timing variation a real observed property of the saved
generation conditions, although its mechanism (EOS tail, sampling, or another
decoder interaction) remains unresolved.

## Decision

The result supports only the narrow statement that typed internal boundary
presence can affect this A1 generation under the tested decoder and that
removing it often removes an RMS-detected low-energy interval. It does not
establish semantic boundary-type control, localized pause relocation,
boundary-knownness semantics, phonetic preservation, or human-like prosody.
No checkpoint is promoted and no new training is proposed from this readout.

The smallest useful next test is CPU-only forced word alignment/ASR plus
calibrated VAD on the existing cap-hit rows and the 18 internal-event rows. A
future GPU probe should use separated early/late internal boundaries across
seeds 11/29/47 and measure continuous inter-word gaps at both sites.

Independent scientific review: `NEON_CAUSAL_RESULTS_REVIEW_20261215.md`.

END OF INPUT
