#!/usr/bin/env python3
"""Add complete DoReCo phone spans to the prepared Beja metadata."""
import csv
import glob
import json
import os
from pathlib import Path

ROOT = Path(os.environ.get("UPB_ROOT", "/root/upb-remote"))
DATA = ROOT / "datasets/doreco_beja_quantity"
CLDF = Path(glob.glob(str(ROOT / "datasets/doreco/cldf-datasets-doreco-*/cldf"))[0])


def main():
    mapping = {r["Grapheme"]: r["IPA"] for r in csv.DictReader((CLDF.parent / "etc/orthography.tsv").open(), delimiter="\t")}
    examples = {}
    with (CLDF / "examples.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["Language_ID"] == "beja1238":
                examples[row["ID"]] = row
    words = {}
    with (CLDF / "words.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["Language_ID"] == "beja1238":
                words[row["wd_ID"]] = row
    by_example = {key: [] for key in examples}
    for phone in csv.DictReader((CLDF / "phones.csv").open(newline="")):
        word = words.get(phone["wd_ID"])
        if word and word["Example_ID"] in by_example:
            by_example[word["Example_ID"]].append(phone)
    out = []
    for line in (DATA / "metadata.jsonl").read_text().splitlines():
        row = json.loads(line)
        start = float(row["start_s"])
        phones = []
        for phone in sorted(by_example.get(row["id"], []), key=lambda p: float(p["start"])):
            if phone["Token_Type"] != "xsampa" or phone["ph"] not in mapping:
                continue
            phones.append({"xsampa": phone["ph"], "ipa": mapping[phone["ph"]], "start_s": float(phone["start"]) - start, "end_s": float(phone["end"]) - start, "duration_s": float(phone["duration"])})
        row["phones"] = phones
        out.append(row)
    target = DATA / "metadata_fullphones.jsonl"
    target.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in out))
    (DATA / "fullphones_summary.json").write_text(json.dumps({"status": "COMPLETE", "rows": len(out), "phones": sum(len(r["phones"]) for r in out), "source": str(CLDF), "annotation": "DoReCo 2.0 phone tier; X-SAMPA converted with orthography.tsv"}, indent=2) + "\n")
    print(json.dumps({"rows": len(out), "phones": sum(len(r["phones"]) for r in out), "output": str(target)}, indent=2))


if __name__ == "__main__":
    main()
