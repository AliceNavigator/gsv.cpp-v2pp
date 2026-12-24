import argparse
import json
import os
import sys
import types

import numpy as np
import torch
import gguf

KNOWN = {
    "v2": {"sample_rate": 32000, "n_layers_flow": 4, "gin_channels": 512, "hidden": 192},
    "v2pro": {"sample_rate": 32000, "n_layers_flow": 4, "gin_channels": 512, "hidden": 192},

    "v2proplus": {"sample_rate": 32000, "n_layers_flow": 4, "gin_channels": 1024, "hidden": 192},
}

CONV_SUFFIXES = ("conv_pre.weight", "conv_post.weight", "cond.weight", "weight")
SKIP_PREFIXES = ("enc_q.",)

SKIP_SV_PREFIXES = ("sv_emb.", "ge_to512.", "prelu.")
VERSION_TAGS = {b"01", b"05", b"06", b"07", b"08"}

def _read_checkpoint_bytes(path):

    with open(path, "rb") as f:
        data = bytearray(f.read())
    if len(data) >= 2 and (bytes(data[:2]) in VERSION_TAGS or bytes(data[:2]) != b"PK"):
        data[:2] = b"PK"
    return bytes(data)

def _load_torch_obj(data):
    try:
        return torch.load(__import__("io").BytesIO(data), map_location="cpu", weights_only=False)
    except ModuleNotFoundError as exc:

        if "utils" not in str(exc):
            raise
        mod = types.ModuleType("utils")

        class HParams:
            pass

        mod.HParams = HParams
        sys.modules.setdefault("utils", mod)
        return torch.load(__import__("io").BytesIO(data), map_location="cpu", weights_only=False)

def load_state(path):
    obj = _load_torch_obj(_read_checkpoint_bytes(path))
    if isinstance(obj, dict):
        for key in ("weight", "state_dict", "model"):
            inner = obj.get(key)
            if isinstance(inner, dict) and inner and hasattr(next(iter(inner.values())), "numel"):
                return inner
        if obj and hasattr(next(iter(obj.values())), "numel"):
            return obj
    raise SystemExit(f"cannot find a state dict in {path}")

def detect_version(sd, override=None):
    if override:
        return override
    if not any(k.startswith("flow.flows.") for k in sd):
        raise SystemExit("this checkpoint has no flow.flows.*: not a v2-family SoVITS")

    return "v2"

def is_conv1d(name, t):
    if t.dim() != 3:
        return False
    low = name.lower()
    return any(low.endswith(s) for s in CONV_SUFFIXES) or low.endswith(".weight") and (
        "conv" in low or ".ups." in low or ".resblocks." in low or "c_" in low
    )

def main():
    ap = argparse.ArgumentParser(description="GPT-SoVITS v2-family SoVITS -> GGUF")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--version", default=None, choices=sorted(KNOWN))
    ap.add_argument("--f16", action="store_true", help="store weights as f16 (bias/norm stay f32)")
    ap.add_argument("--keep-enc-q", action="store_true", help="keep the posterior encoder (training only)")
    ap.add_argument("--keep-sv-weights", action="store_true",
                    help="keep sv_emb./ge_to512./prelu. tensors (not used by the fixed-reference .svge patch)")
    a = ap.parse_args()

    sd = load_state(a.ckpt)
    version = detect_version(sd, a.version)

    kept = {
        k: v
        for k, v in sd.items()
        if (a.keep_enc_q or not k.startswith(SKIP_PREFIXES))
        and (a.keep_sv_weights or not k.startswith(SKIP_SV_PREFIXES))
    }
    writer = gguf.GGUFWriter(a.out, "gsv-v2sovits")
    writer.add_string("v2sovits.version", version)
    meta = KNOWN.get(version, KNOWN["v2"])
    for k, v in meta.items():
        writer.add_uint32(f"v2sovits.{k}", v)
    writer.add_uint32("v2sovits.n_tensors", len(kept))
    n_conv = 0
    for name, t in kept.items():
        if not torch.is_tensor(t):
            continue
        if is_conv1d(name, t):

            arr = t.detach().float().contiguous().numpy()
            n_conv += 1
        else:
            arr = t.detach().float().contiguous().numpy()
        low = name.lower()
        keep_f32 = arr.ndim == 1 or "norm" in low or low.endswith(".bias")
        if a.f16 and not keep_f32:
            arr = arr.astype(np.float16)
            writer.add_tensor(name, arr, raw_dtype=gguf.GGMLQuantizationType.F16)
        else:
            writer.add_tensor(name, arr, raw_dtype=gguf.GGMLQuantizationType.F32)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    groups = {}
    for name, t in kept.items():
        if torch.is_tensor(t):
            g = name.split(".")[0]
            groups[g] = groups.get(g, 0) + t.numel()
    print(
        json.dumps(
            {
                "out": a.out,
                "version": version,
                "tensors": len(kept),
                "conv1d_permuted": n_conv,
                "params_M": round(sum(v.numel() for v in kept.values() if torch.is_tensor(v)) / 1e6, 2),
                "size_MB": round(os.path.getsize(a.out) / 1e6, 2),
                "groups_M": {k: round(v / 1e6, 2) for k, v in sorted(groups.items(), key=lambda kv: -kv[1])},
            },
            ensure_ascii=False,
        )
    )

if __name__ == "__main__":
    main()
