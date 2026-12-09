"""Build regression/weekend_dgx1/a31/train_vi_a31.py from regression/voice_inv/train_vi.py (unchanged file) by explicit text
patches, and a31_gen.py from regression/u7_redundancy/u7_gen.py. Every patch must apply exactly once or the build aborts.
A31 option: --voice-summary {off,pool,identity}
  pool     : mean-pool the valid frames of the two independent same-speaker prompts (A and B; A only if no B), tile to 4 slots,
             learned Linear(4C -> 4C) (identity init), independent level / channel jitter (training only, --vs-jitter), 4 reserved
             prefix positions replace the raw prompt
  identity : 4 evenly spaced raw frames of prompt A through the same Linear(4C -> 4C) (identity init): position- and
             parameter-matched comparator, no pooling, no jitter
Rows whose voice was dropped keep 0 voice frames. Module saved as voice_summary_<step>.safetensors (+ .json)."""
import sys
from pathlib import Path

H = Path.home() / "fable-upb-staging"
OUT = H / "regression/weekend_dgx1/a31"
src = (H / "regression/voice_inv/train_vi.py").read_text()

MODULE = '''

class VoiceSummary(torch.nn.Module):
    """A31 speaker-summary projection (weekend plan A31): input [B, S, C] -> [B, S, C], Linear(S*C -> S*C), identity init."""

    def __init__(self, c: int, slots: int = 4):
        super().__init__()
        self.c, self.slots = c, slots
        self.proj = torch.nn.Linear(slots * c, slots * c)
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(slots * c))
            self.proj.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        return self.proj(x.reshape(b, -1)).reshape(b, self.slots, self.c)


def summary_inputs(mode: str, voices: list, voices2: list, slots: int = 4) -> torch.Tensor:
    """voices / voices2: per-row valid prompt latents [Tv, C] (voices2 entries may be None)."""
    out = []
    for v, v2 in zip(voices, voices2):
        if mode == "pool":
            m = v.mean(0) if v2 is None else (v.mean(0) + v2.mean(0)) / 2
            out.append(m[None].expand(slots, -1))
        else:
            idx = torch.linspace(0, v.shape[0] - 1, slots).round().long().to(v.device)
            out.append(v[idx])
    return torch.stack(out)


def apply_summary(vs, mode, batch, items, jitter, gen, training=True):
    frames = batch.voice_frames.clone()
    voices = [batch.voice[i, :max(1, int(frames[i]))] if int(frames[i]) > 0 else batch.voice[i, :1] for i in range(len(items))]
    voices2 = [it["voice2"].to(batch.voice.device) if (mode == "pool" and "voice2" in it) else None for it in items]
    x = summary_inputs(mode, voices, voices2, vs.slots)
    if training and mode == "pool" and jitter > 0:
        b, s, c = x.shape
        level = torch.exp(torch.randn(b, 1, 1, generator=gen) * jitter).to(x.device)
        chan = (1 + torch.randn(b, 1, c, generator=gen) * jitter / 2).to(x.device)
        x = x * level * chan
    batch.voice = vs(x)
    batch.voice_frames = torch.where(frames > 0, torch.full_like(frames, vs.slots), frames)
    return batch
'''


def sub(s, old, new):
    n = s.count(old)
    if n != 1:
        sys.exit(f"patch anchor found {n} times: {old[:70]!r}")
    return s.replace(old, new)


s = src
s = sub(s, '"""VOICE-INVARIANCE COPY', '"""A31 COPY (regression/weekend_dgx1/a31/train_vi_a31.py) of regression/voice_inv/train_vi.py + --voice-summary\n(4-slot speaker-summary projection / matched identity projection; see mk_a31.py). Original docstring follows.\nVOICE-INVARIANCE COPY')
s = sub(s, '\ndef main() -> int:', MODULE + '\n\ndef main() -> int:')
s = sub(s, '    ap.add_argument("--target-voice-drop"',
        '    ap.add_argument("--voice-summary", choices=("off", "pool", "identity"), default="off", help="A31 4-slot voice summary")\n'
        '    ap.add_argument("--vs-jitter", type=float, default=0.1, help="A31 pool arm: level / channel jitter (training only)")\n'
        '    ap.add_argument("--target-voice-drop"')
s = sub(s, '    if args.two_prompt != "off":\n        tn = ', '    if args.two_prompt != "off" or args.voice_summary == "pool":\n        tn = ')
s = sub(s, '    opt = torch.optim.AdamW(groups,',
        '    vs = None\n'
        '    if args.voice_summary != "off":\n'
        '        if args.resume:\n'
        '            raise ContractError("--voice-summary does not support --resume")\n'
        '        vs = VoiceSummary(int(model.ldim), 4).to(device)\n'
        '        groups.append({"params": list(vs.parameters()), "lr": args.lr_lora})\n'
        '        params = params + list(vs.parameters())\n'
        '    vs_gen = torch.Generator().manual_seed(args.seed + 104729)  # separate stream: row sampling unchanged\n'
        '    opt = torch.optim.AdamW(groups,')
s = sub(s, '        safetensors.torch.save_file(full_delta(fl, base_table), str(path))\n',
        '        safetensors.torch.save_file(full_delta(fl, base_table), str(path))\n'
        '        if vs is not None:\n'
        '            safetensors.torch.save_file({k: v.detach().cpu().contiguous() for k, v in vs.state_dict().items()}, str(args.out / f"voice_summary_{step:06d}.safetensors"))\n'
        '            (args.out / f"voice_summary_{step:06d}.json").write_text(json.dumps({"mode": args.voice_summary, "slots": vs.slots, "c": vs.c, "jitter": args.vs_jitter, "step": step}) + "\\n")\n')
s = sub(s, '        tokens = [it["tokens"] for it in items]\n        for g, lr in zip(',
        '        if vs is not None:\n'
        '            batch = apply_summary(vs, args.voice_summary, batch, items, args.vs_jitter, vs_gen)\n'
        '        tokens = [it["tokens"] for it in items]\n        for g, lr in zip(')
s = sub(s, '"two_prompt": args.two_prompt,', '"two_prompt": args.two_prompt, "voice_summary": args.voice_summary, "vs_jitter": args.vs_jitter, "vs_trainable": (4 * int(model.ldim)) ** 2 + 4 * int(model.ldim) if args.voice_summary != "off" else 0,')
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "train_vi_a31.py").write_text(s)

g = (H / "regression/u7_redundancy/u7_gen.py").read_text()
g = sub(g, '    vcache, records, not_done, stopped = {}, [], [], None\n',
        '    vcache, records, not_done, stopped = {}, [], [], None\n'
        '    # A31: env A31_VS = "name=voice_summary.safetensors,..." applies that system\'s summary module to the prompt latents\n'
        '    vsmods = {}\n'
        '    for spec in [x for x in os.environ.get("A31_VS", "").split(",") if x]:\n'
        '        nm, pth = spec.split("=", 1)\n'
        '        sys.path.insert(0, str(Path.home() / "fable-upb-staging/regression/weekend_dgx1/a31"))\n'
        '        import train_vi_a31 as TV\n'
        '        mj = json.loads(Path(pth).with_suffix(".json").read_text())\n'
        '        mod = TV.VoiceSummary(mj["c"], mj["slots"])\n'
        '        mod.load_state_dict(safetensors.torch.load_file(pth))\n'
        '        vsmods[nm] = (mod.to(tts.device if hasattr(tts, "device") else dev).eval(), mj["mode"], TV)\n')
g = sub(g, '                    wave = tts.generate([(it["ipa"], vcache[vp])], seed=seed)[0]\n',
        '                    vlat = vcache[vp]\n'
        '                    if name in vsmods:\n'
        '                        mod, mode, TV = vsmods[name]\n'
        '                        with torch.no_grad():\n'
        '                            vlat = mod(TV.summary_inputs(mode, [vlat.to(next(mod.parameters()).device).float()], [None], mod.slots))[0]\n'
        '                    wave = tts.generate([(it["ipa"], vlat)], seed=seed)[0]\n')
if "import torch" not in g:
    g = sub(g, "import safetensors.torch", "import safetensors.torch\nimport torch")
(OUT / "a31_gen.py").write_text(g)
print("A31_BUILD_OK")
