#!/usr/bin/env python3
"""Bytes of a torch checkpoint by top-level key, WITHOUT loading any tensor and without torch (read-only, small
memory): the file is a zip archive; the pickle inside names, for every tensor, the storage record that holds its
bytes. The pickle is read with stub classes (nothing in it is executed), each storage is charged once to the first
top-level key path that reaches it, and its size is the size of its zip member.
usage: ckpt_parts.py FILE.pt [DEPTH]      DEPTH = levels of keys to report (default 1)
output: JSON {"file", "bytes", "members", "parts": {key: {"bytes", "tensors"}}, "shared": bytes reached again from a later key}"""
import json
import pickle
import sys
import zipfile


class _Stub:
    def __init__(self, *a, **k):
        self.args, self.state = a, None

    def __setstate__(self, s):
        self.state = s


class _Ref:
    def __init__(self, key):
        self.key = key


def _rebuild_tensor(storage, *rest):
    return storage


class _U(pickle.Unpickler):
    def find_class(self, module, name):
        if name in ("_rebuild_tensor_v2", "_rebuild_tensor", "_rebuild_parameter", "_rebuild_parameter_with_state"):
            return _rebuild_tensor
        if module == "collections" and name == "OrderedDict":
            import collections
            return collections.OrderedDict
        return type(name, (_Stub,), {})

    def persistent_load(self, pid):
        return _Ref(str(pid[2])) if isinstance(pid, tuple) and len(pid) > 2 and pid[0] == "storage" else _Ref("?")


def parts(path, depth=1):
    z = zipfile.ZipFile(path)
    names = z.namelist()
    pkl = next(n for n in names if n.endswith("data.pkl"))
    prefix = pkl[:-len("data.pkl")]
    size = {n[len(prefix) + 5:]: z.getinfo(n).file_size for n in names if n.startswith(prefix + "data/")}
    obj = _U(z.open(pkl)).load()
    out, seen, shared = {}, set(), 0

    def walk(o, key):
        nonlocal shared
        if isinstance(o, _Ref):
            b = size.get(o.key, 0)
            if o.key in seen:
                shared += b
                return
            seen.add(o.key)
            e = out.setdefault(key, {"bytes": 0, "tensors": 0}); e["bytes"] += b; e["tensors"] += 1
        elif isinstance(o, dict):
            for k, v in o.items():
                walk(v, key if key.count("/") + 1 >= depth and key else (f"{key}/{k}" if key else str(k)))
        elif isinstance(o, (list, tuple)):
            for v in o:
                walk(v, key or "[list]")
        elif isinstance(o, _Stub):
            walk(o.state, key or "[object]"); walk(list(o.args), key or "[object]")
    walk(obj, "")
    return {"file": path, "bytes": sum(z.getinfo(n).file_size for n in names), "members": len(names), "parts": out, "shared": shared}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    print(json.dumps(parts(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1), indent=1))
