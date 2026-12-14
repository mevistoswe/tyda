"""Konverterar Riksarkivets SATRN-checkpoint (MMOCR, pickle) till safetensors – en gång.

Pickle granskas först statiskt (pickletools); därefter avpicklas den med en vitlista:
bara tensor-/storage-byggare, OrderedDict/Counter, numpy-arrayer och _codecs.encode tillåts.
MMEngines loggobjekt (HistoryBuffer) ersätts av en tom stubb. Allt annat stoppas.
Endast state_dict sparas; tjänsten laddar sedan bara safetensors-filen.

  python scripts/convert_satrn.py
"""
import collections
import io
import json
import pickle
import pickletools
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "models" / "satrn_htr" / "model.pth"
DST = ROOT / "models" / "satrn_htr" / "model.safetensors"

ALLOWED = {
    ("collections", "OrderedDict"), ("collections", "Counter"),
    ("torch._utils", "_rebuild_tensor_v2"), ("torch", "FloatStorage"), ("torch", "LongStorage"),
    ("numpy.core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "scalar"),
    ("numpy", "ndarray"), ("numpy", "dtype"), ("_codecs", "encode"),
}
STUBS = {("mmengine.logging.history_buffer", "HistoryBuffer")}


class _Stub:
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        pass


def check_static(data: bytes):
    found, strings = set(), []
    for op, arg, _ in pickletools.genops(data):
        if op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE"):
            strings.append(arg)
        elif op.name == "STACK_GLOBAL":
            found.add(tuple(strings[-2:]))
        elif op.name == "GLOBAL":
            found.add(tuple(arg.split(" ", 1)))
        elif op.name in ("INST", "OBJ"):
            sys.exit(f"otillåten opkod {op.name}")
    bad = found - ALLOWED - STUBS
    if bad:
        sys.exit(f"otillåtna globals i pickle: {sorted(bad)}")
    return found


def main():
    import numpy  # noqa: F401  (numpy.core.multiarray behövs för vitlistan)
    import torch
    from safetensors.torch import save_file

    z = zipfile.ZipFile(SRC)
    pkl = next(n for n in z.namelist() if n.endswith("data.pkl"))
    print("globals:", sorted(map(".".join, check_static(z.read(pkl)))))

    class Safe(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) in STUBS:
                return _Stub
            if module == "numpy.core.multiarray":   # numpy 2 har flyttat modulen
                import numpy.core.multiarray as m  # noqa: F401
            if (module, name) not in ALLOWED:
                raise pickle.UnpicklingError(f"stoppad: {module}.{name}")
            return super().find_class(module, name)

    safe_module = type("safe_pickle", (), {"Unpickler": Safe, "load": pickle.load,
                                            "__name__": "safe_pickle"})
    ckpt = torch.load(SRC, map_location="cpu", weights_only=False, pickle_module=safe_module)
    sd = {k: v.contiguous() for k, v in ckpt["state_dict"].items() if isinstance(v, torch.Tensor)}
    save_file(sd, DST, metadata={"source": "Riksarkivet/satrn_htr model.pth", "format": "pt"})
    shapes = {k: list(v.shape) for k, v in sd.items()}
    (DST.parent / "state_dict_shapes.json").write_text(json.dumps(shapes, indent=0))
    print(f"{len(sd)} tensorer → {DST.name} ({DST.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
