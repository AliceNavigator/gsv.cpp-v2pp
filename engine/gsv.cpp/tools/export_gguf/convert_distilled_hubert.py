import argparse
import json
import os

import numpy as np
import torch
import gguf

CONV_KERNEL = [10, 3, 3, 3, 3, 2, 2]
CONV_STRIDE = [5, 2, 2, 2, 2, 2, 2]
DILATIONS = [1, 2, 4, 8, 16, 32]
HIDDEN = 192
N_HEAD = 4
FFN = 768
N_ATTN = 2
GN_GROUPS = 8
OUT_DIM = 768
GN_EPS = 1e-5

def load_state(path):
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict):
        for key in ("state_dict", "model", "student"):
            inner = obj.get(key)
            if isinstance(inner, dict) and inner and hasattr(next(iter(inner.values())), "numel"):
                return inner
        if obj and hasattr(next(iter(obj.values())), "numel"):
            return obj
    raise SystemExit(f"cannot find a state dict in {path}")

def conv_w(w):

    return w.detach().float().permute(2, 1, 0).contiguous().numpy()

def lin_w(w):
    return w.detach().float().contiguous().numpy()

def vec(v):
    return v.detach().float().contiguous().numpy()

def main():
    ap = argparse.ArgumentParser(description="Distilled HuBERT (student_v0) -> GGUF")
    ap.add_argument("--ckpt", required=True, help="student_v0.pt")
    ap.add_argument("--out", required=True, help="output .gguf")
    a = ap.parse_args()

    sd = load_state(a.ckpt)
    writer = gguf.GGUFWriter(a.out, "gsv-dhubert")
    writer.add_uint32("dhubert.n_conv", len(CONV_KERNEL))
    writer.add_uint32("dhubert.n_tcn", len(DILATIONS))
    writer.add_uint32("dhubert.n_attn", N_ATTN)
    writer.add_uint32("dhubert.hidden", HIDDEN)
    writer.add_uint32("dhubert.n_head", N_HEAD)
    writer.add_uint32("dhubert.ffn", FFN)
    writer.add_uint32("dhubert.gn_groups", GN_GROUPS)
    writer.add_uint32("dhubert.out_dim", OUT_DIM)
    writer.add_float32("dhubert.gn_eps", GN_EPS)
    writer.add_array("dhubert.conv_kernel", CONV_KERNEL)
    writer.add_array("dhubert.conv_stride", CONV_STRIDE)
    writer.add_array("dhubert.dilations", DILATIONS)

    n = 0
    for i in range(len(CONV_KERNEL)):
        p = f"front.{i}."
        writer.add_tensor(f"front.{i}.c_w", conv_w(sd[p + "conv.weight"]))
        writer.add_tensor(f"front.{i}.c_b", vec(sd[p + "conv.bias"]))
        writer.add_tensor(f"front.{i}.g_w", vec(sd[p + "norm.weight"]))
        writer.add_tensor(f"front.{i}.g_b", vec(sd[p + "norm.bias"]))
        n += 4

    for i in range(len(DILATIONS)):
        p = f"tcn.{i}."
        writer.add_tensor(f"tcn.{i}.c1_w", conv_w(sd[p + "c1.weight"]))
        writer.add_tensor(f"tcn.{i}.c1_b", vec(sd[p + "c1.bias"]))
        writer.add_tensor(f"tcn.{i}.n1_w", vec(sd[p + "n1.weight"]))
        writer.add_tensor(f"tcn.{i}.n1_b", vec(sd[p + "n1.bias"]))
        writer.add_tensor(f"tcn.{i}.c2_w", conv_w(sd[p + "c2.weight"]))
        writer.add_tensor(f"tcn.{i}.c2_b", vec(sd[p + "c2.bias"]))
        writer.add_tensor(f"tcn.{i}.n2_w", vec(sd[p + "n2.weight"]))
        writer.add_tensor(f"tcn.{i}.n2_b", vec(sd[p + "n2.bias"]))
        n += 8

    for i in range(N_ATTN):
        p = f"attn.layers.{i}."
        writer.add_tensor(f"attn.{i}.qkv_w", lin_w(sd[p + "self_attn.in_proj_weight"]))
        writer.add_tensor(f"attn.{i}.qkv_b", vec(sd[p + "self_attn.in_proj_bias"]))
        writer.add_tensor(f"attn.{i}.o_w", lin_w(sd[p + "self_attn.out_proj.weight"]))
        writer.add_tensor(f"attn.{i}.o_b", vec(sd[p + "self_attn.out_proj.bias"]))
        writer.add_tensor(f"attn.{i}.ff1_w", lin_w(sd[p + "linear1.weight"]))
        writer.add_tensor(f"attn.{i}.ff1_b", vec(sd[p + "linear1.bias"]))
        writer.add_tensor(f"attn.{i}.ff2_w", lin_w(sd[p + "linear2.weight"]))
        writer.add_tensor(f"attn.{i}.ff2_b", vec(sd[p + "linear2.bias"]))
        writer.add_tensor(f"attn.{i}.ln1_w", vec(sd[p + "norm1.weight"]))
        writer.add_tensor(f"attn.{i}.ln1_b", vec(sd[p + "norm1.bias"]))
        writer.add_tensor(f"attn.{i}.ln2_w", vec(sd[p + "norm2.weight"]))
        writer.add_tensor(f"attn.{i}.ln2_b", vec(sd[p + "norm2.bias"]))
        n += 12

    writer.add_tensor("head_w", conv_w(sd["head.weight"]))
    writer.add_tensor("head_b", vec(sd["head.bias"]))
    n += 2

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(json.dumps({"out": a.out, "tensors": n, "size_MB": round(os.path.getsize(a.out) / 1e6, 2)}))

if __name__ == "__main__":
    main()
