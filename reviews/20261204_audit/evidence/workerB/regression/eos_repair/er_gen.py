#!/usr/bin/env python3
"""EOS repair arms (regression/eos_repair, 2026-12-04): thin wrapper around the UNCHANGED
p4_acquisition/generate_acquisition.py (same items, prompts, seeds, delta contract checks, output schema). The only
change is the EOS decision of named models, applied through a tap around `flow.out_eos`:
  ER_FLOOR="name:k,..."      no stop possible during the first k decoder steps of each utterance for model `name`
                             (MinEOS of release_upb/local_short_safe/prompt_guard.py; SHORT_SAFE uses k = 6)
  ER_HEAD="name:/path.pt,..." model `name` reads a replacement EOS head {"weight", "bias"} (eos_head_refit format)
                             instead of Mixed23's head; the backbone weights / delta are unchanged.
  ER_LOG=path.jsonl          per utterance: model, seed, ipa, frames, first 12 logits, first raw crossing.
Model identity: generate_acquisition evaluates "base" first, then the --delta models in argument order, calling
acq.apply_delta(+1) before each; the wrapper counts those calls (base = before the first one). The noise draws do
not depend on the EOS decision, so an utterance whose head does not fire in the first k steps is bit-identical to the
unfloored one (harness check in er_jobs.sh). Usage: the generate_acquisition.py arguments, unchanged."""
import json, os, sys
from pathlib import Path

S = Path.home() / "fable-upb-staging"; X = S / "fable-experiments"
sys.path.insert(0, str(X))
argv = sys.argv[1:]
def arg(name):
    return argv[argv.index(name) + 1]
sys.path.insert(0, arg("--phoneme-root")); sys.path.insert(0, arg("--pocket-root"))
import torch  # noqa: E402
from hybrid.tts.phonemes import batch as serving  # noqa: E402
from upb_iface import acq  # noqa: E402
from p4_acquisition import generate_acquisition as ga  # noqa: E402

names = ["base"] + [d.split("=", 1)[0] for i, d in enumerate(argv) if i > 0 and argv[i - 1] == "--delta"]
def parse(env):
    return {a: b for a, _, b in (x.partition(":") for x in os.environ.get(env, "").split(",") if x.strip())}
FLOOR = {k: int(v) for k, v in parse("ER_FLOOR").items()}
HEADS = {k: torch.load(v, weights_only=False) for k, v in parse("ER_HEAD").items()}
for k in list(FLOOR) + list(HEADS):
    if k not in names:
        raise SystemExit(f"ER_FLOOR / ER_HEAD names a model that is not evaluated: {k} (models {names})")
LOG = open(os.environ["ER_LOG"], "w") if os.environ.get("ER_LOG") else None
state = {"model": 0}


class Tap(torch.nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner, self.t, self.log, self.cache = inner, 0, [], {}

    def head(self, name, z):
        if name not in HEADS:
            return self.inner(z)
        if name not in self.cache:
            h = HEADS[name]
            w = torch.as_tensor(h["weight"]).float().reshape(-1, 1).to(z.device)
            b = torch.as_tensor(h["bias"]).float().reshape(1).to(z.device)
            self.cache[name] = (w, b)
        w, b = self.cache[name]
        return (z.float() @ w + b).to(self.inner.weight.dtype)

    def forward(self, z):
        name = names[state["model"]]
        y = self.head(name, z)
        self.log.append(float(y.reshape(-1)[0]))
        if self.t < FLOOR.get(name, 0):
            y = torch.full_like(y, -1e4)
        self.t += 1
        return y


_apply = acq.apply_delta
def apply_delta(fl, delta, sign=1.0):
    if any("out_eos" in k for k in delta):
        raise SystemExit("delta contains out_eos: pass the head with ER_HEAD instead")
    _apply(fl, delta, sign)
    if sign > 0:
        state["model"] += 1
acq.apply_delta = apply_delta

_load = serving.PhonemeBatchTTS.load.__func__
def load(cls, *a, **k):
    tts = _load(cls, *a, **k)
    tap = Tap(tts.flow.out_eos); tts.flow.out_eos = tap
    gen = tts.generate
    def generate(items, *ga_, **kw):
        tap.t, tap.log = 0, []
        out = gen(items, *ga_, **kw)
        if LOG:
            fr = int(round(len(out[0]) / tts.samples_per_frame))
            LOG.write(json.dumps({"model": names[state["model"]], "seed": kw.get("seed"), "ipa": items[0][0], "frames": fr,
                                  "floor": FLOOR.get(names[state["model"]], 0), "head": names[state["model"]] in HEADS,
                                  "logits": [round(x, 3) for x in tap.log[:12]],
                                  "first_raw_crossing": next((i for i, x in enumerate(tap.log) if x > tts.eos_threshold), None)},
                                 ensure_ascii=False) + "\n"); LOG.flush()
        return out
    tts.generate = generate
    return tts
serving.PhonemeBatchTTS.load = classmethod(load)

if __name__ == "__main__":
    print(json.dumps({"er_models": names, "floor": FLOOR, "heads": sorted(HEADS)}), flush=True)
    sys.argv = [str(X / "p4_acquisition/generate_acquisition.py")] + argv
    rc = ga.main()
    if state["model"] != len(names) - 1:
        raise SystemExit(f"model counter {state['model']} != {len(names) - 1}: identity mapping broken")
    raise SystemExit(rc)
