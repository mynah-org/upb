"""Pure shell-contract tests for the bounded prosody launcher."""
import os
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).parents[1]


def _sandbox(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    repo = tmp_path / "repo"
    (repo / "experiments/prosody").mkdir(parents=True)
    (repo / "standalone").mkdir()
    (repo / "upbn").mkdir()
    shutil.copy(ROOT / "experiments/prosody/run_train.sh", repo / "experiments/prosody/run_train.sh")
    (repo / "upbn/core.py").write_text("# source\n")
    (repo / "runtime").mkdir()
    (repo / "runtime/cpe").mkdir(parents=True)
    (repo / "runtime/cpe/neon_cpe").mkdir()
    (repo / "runtime/cpe/neon_cpe/bridge.py").write_text("# source\n")
    (repo / "runtime/cpe/bin").mkdir(parents=True)
    (repo / "runtime/cpe/bin/train_cpe_distill.py").write_text("# source\n")
    foundation = tmp_path / "foundation"; foundation.mkdir()
    (foundation / "model.safetensors").write_bytes(b"model")
    (foundation / "tokenizer.json").write_bytes(b"tokenizer")
    pocket = tmp_path / "pocket"; pocket.mkdir()
    runtime = tmp_path / "runtime"; runtime.mkdir()
    py = tmp_path / "fake-python"
    py.write_text("""#!/bin/sh
echo "$*" >> "$UPB_FAKE_ARGS"
if [ "$1" = "-" ]; then exec python3 "$@"; fi
exit 0
""")
    py.chmod(0o755)
    (repo / "standalone/env.sh").write_text(f'''UPB_REPO=$(cd "$(dirname "${{BASH_SOURCE[0]}}")/.." && pwd)
UPB_PY={py}
UPB_RUNTIME={runtime}
UPB_FOUNDATION={foundation}
UPB_POCKET_ROOT={pocket}
UPB_HF_HOME={tmp_path}/hf
UPB_PHONEME_ROOT={tmp_path}/phon
UPB_STAGE={tmp_path}/stage
UPB_STIT_HISTORICAL={tmp_path}/stit
UPB_MIN_FREE_GB=0
export UPB_REPO UPB_PY UPB_RUNTIME UPB_FOUNDATION UPB_POCKET_ROOT UPB_HF_HOME UPB_PHONEME_ROOT UPB_STAGE UPB_STIT_HISTORICAL UPB_MIN_FREE_GB
upb_need_free() {{ return 0; }}
''')
    (repo / "standalone/guards.sh").write_text('''upb_guard_gate() { echo "$*" >> "$UPB_FAKE_GATE"; return 0; }
upb_guard_budget() { return 0; }
upb_need_free() { return 0; }
''')
    train = tmp_path / "train.jsonl"; train.write_text('{"ipa":"a","language":"en"}\n')
    dev = tmp_path / "dev.jsonl"; dev.write_text('{"ipa":"a","language":"en"}\n')
    receipt = tmp_path / "receipt.json"; receipt.write_text('{}\n')
    return repo, train, dev, receipt


def _run(tmp_path: Path, steps: str | None):
    repo, train, dev, receipt = _sandbox(tmp_path)
    run = tmp_path / "run"
    env = os.environ.copy()
    env.update({"UPB_FAKE_ARGS": str(tmp_path / "args"), "UPB_FAKE_GATE": str(tmp_path / "gate")})
    env.pop("UPB_GATE_STAGE", None)
    env.pop("UPB_TRIM_SILENCE", None)
    if steps is None:
        env.pop("UPB_PROSODY_STEPS", None)
    else:
        env["UPB_PROSODY_STEPS"] = steps
    result = subprocess.run([str(repo / "experiments/prosody/run_train.sh"), str(run), "hybrid_v3",
                             str(train), str(dev), str(receipt), "none"], env=env,
                            text=True, capture_output=True)
    return result, run, Path(env["UPB_FAKE_ARGS"]), Path(env["UPB_FAKE_GATE"])


def test_launcher_passes_smoke_steps_to_gate_recipe_and_trainer(tmp_path):
    result, run, args, gate = _run(tmp_path, "10")
    assert result.returncode == 0, result.stderr
    assert "10" in gate.read_text()
    assert "--steps 10" in args.read_text()
    assert "steps 10" in (run / "recipe.txt").read_text()
    assert "stage PROSODY_A01_SMOKE" in (run / "recipe.txt").read_text()


def test_launcher_default_is_full_recipe(tmp_path):
    result, run, args, _ = _run(tmp_path, None)
    assert result.returncode == 0, result.stderr
    assert "--steps 8000" in args.read_text()
    assert "steps 8000" in (run / "recipe.txt").read_text()


def test_launcher_rejects_zero_non_numeric_and_over_ceiling(tmp_path):
    for bad in ("", "0", "x", "8001"):
        result, _, _, _ = _run(tmp_path / bad.replace("/", "_"), bad)
        assert result.returncode == 4, (bad, result.stdout, result.stderr)
