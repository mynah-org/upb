"""Human reference recordings and source links of the cases.

A case's `reference` is {"kind": "evaluation_recording" | "commons" | "lingua_libre" | "wiktionary" | "link",
"path" (local file, optional), "url", "license", "attribution", "dataset", "dialect", "expected_pronunciation"}.
A local file is copied into the pack only when its licence is in REDISTRIBUTABLE; otherwise only the link is shown.
Nothing is synthesised here, and a case without a reference is shown as having none.
"""
from __future__ import annotations

import os
import shutil

from labcore import sha256_file

REDISTRIBUTABLE = ("CC0-1.0", "CC0", "PD", "Public domain", "CC-BY-4.0", "CC-BY-SA-4.0", "CC-BY-3.0", "CC-BY-SA-3.0")


def place(case: dict, out_dir: str) -> dict:
    ref = dict(case.get("reference") or {})
    if not ref:
        return {"present": False, "note": "no human reference recorded for this case"}
    ref["present"] = True
    p = ref.get("path")
    lic = str(ref.get("license") or "")
    if p and os.path.isfile(p) and (lic in REDISTRIBUTABLE or (lic.startswith(("CC BY", "CC0", "Public domain", "CC-BY", "PD")) and "NC" not in lic and "ND" not in lic)):
        os.makedirs(os.path.join(out_dir, "refs"), exist_ok=True)
        name = f"{case['id']}__ref{os.path.splitext(p)[1] or '.wav'}"
        shutil.copyfile(p, os.path.join(out_dir, "refs", name))
        ref.update({"file": f"refs/{name}", "sha256": sha256_file(p)})
    elif p:
        ref["note"] = "local copy not redistributed (licence not in the redistributable list, or file missing): link only"
    ref.pop("path", None)
    return ref
