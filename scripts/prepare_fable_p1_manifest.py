#!/usr/bin/env python3
"""Prepare a speaker-disjoint Fable P1 manifest from DoReCo full-phone rows.

This is data preparation only. It preserves the source IPA, audio path and
speaker identity, and emits the schema consumed by Fable's P1 interface
contract. It deliberately does not synthesize speaker IDs or reuse a target
utterance as its own prompt.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--train-speaker", default="kent02")
    ap.add_argument("--eval-speaker", default="kent03")
    ap.add_argument("--train-limit", type=int, default=96)
    ap.add_argument("--dev-limit", type=int, default=32)
    ap.add_argument("--test-limit", type=int, default=32)
    args = ap.parse_args()

    rows = [json.loads(line) for line in args.source.read_text(encoding="utf-8").splitlines()]
    by_speaker: dict[str, list[dict]] = {}
    for row in rows:
        if row.get("speaker") in (args.train_speaker, args.eval_speaker):
            by_speaker.setdefault(str(row["speaker"]), []).append(row)
    if len(by_speaker.get(args.train_speaker, [])) < args.train_limit:
        raise SystemExit("insufficient train-speaker rows")
    if len(by_speaker.get(args.eval_speaker, [])) < args.dev_limit + args.test_limit:
        raise SystemExit("insufficient eval-speaker rows")

    def convert(row: dict) -> dict:
        audio = str(row["audio"])
        if audio.startswith("/root/upb-remote/"):
            audio = "/home/gabriele/upb-remote-evacuation-20261129/upb-remote/" + audio.removeprefix("/root/upb-remote/")
        return {"filename": row["id"], "audio": audio, "ipa": row["ipa"],
                "language": row.get("language", "eng"), "speaker": row["speaker"],
                "duration": row.get("duration_s")}

    train = [convert(r) for r in by_speaker[args.train_speaker][:args.train_limit]]
    dev = [convert(r) for r in by_speaker[args.eval_speaker][:args.dev_limit]]
    test = [convert(r) for r in by_speaker[args.eval_speaker][args.dev_limit:args.dev_limit + args.test_limit]]
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in (("train", train), ("dev", dev), ("test", test)):
        (args.out / f"{name}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in data), encoding="utf-8")
    print(json.dumps({"train": len(train), "dev": len(dev), "test": len(test),
                      "train_speaker": args.train_speaker, "eval_speaker": args.eval_speaker}, indent=2))


if __name__ == "__main__":
    main()
