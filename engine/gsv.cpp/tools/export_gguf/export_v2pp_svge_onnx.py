import argparse
import io
import os
import sys
import types

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gsv-dir", required=True)
    ap.add_argument("--sovits", required=True)
    ap.add_argument("--sv-ckpt", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    gsv = os.path.abspath(args.gsv_dir)
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    sys.path.insert(0, gsv)
    sys.path.insert(0, os.path.join(gsv, "eres2net"))
    from module import modules
    from ERes2NetV2 import ERes2NetV2

    data = bytearray(open(args.sovits, "rb").read())
    data[:2] = b"PK"
    mod = types.ModuleType("utils")
    mod.HParams = type("HParams", (), {})
    sys.modules["utils"] = mod
    obj = torch.load(io.BytesIO(bytes(data)), map_location="cpu", weights_only=False)
    sd = obj
    if isinstance(obj, dict):
        for k in ("weight", "state_dict", "model"):
            v = obj.get(k)
            if isinstance(v, dict) and v and hasattr(next(iter(v.values())), "numel"):
                sd = v
                break

    class SVWrap(torch.nn.Module):
        def __init__(self, sv):
            super().__init__()
            self.sv = sv

        def forward(self, feat):
            return self.sv.forward3(feat)

    sv = ERes2NetV2(baseWidth=24, scale=4, expansion=4)
    sv.load_state_dict(torch.load(args.sv_ckpt, map_location="cpu", weights_only=False))
    sv.float().eval()
    svw = SVWrap(sv).eval()
    T = 345
    feat = torch.randn(1, T, 80)
    with torch.no_grad():
        torch.onnx.export(svw, (feat,), os.path.join(out, "sv_eres2netv2.onnx"),
            opset_version=17, input_names=["fbank"], output_names=["sv_emb"],
            dynamic_axes={"fbank": {1: "T"}, "sv_emb": {0: "B"}}, do_constant_folding=True)
    print("sv onnx done", os.path.getsize(os.path.join(out, "sv_eres2netv2.onnx")))

    class RefCond(torch.nn.Module):
        def __init__(self, ref_enc, sv_emb, prelu, ge_to512):
            super().__init__()
            self.ref_enc = ref_enc
            self.sv_emb = sv_emb
            self.prelu = prelu
            self.ge_to512 = ge_to512

        def forward(self, spec, sv):
            n = spec.size(2)
            y = spec[:, :704, :]
            mask = torch.ones((1, 1, n), dtype=spec.dtype)
            ge = self.ref_enc(y * mask, mask)
            ge = self.prelu(ge + self.sv_emb(sv).unsqueeze(-1))
            ge512 = self.ge_to512(ge.transpose(2, 1)).transpose(2, 1)
            return ge.reshape(1, 1024), ge512.reshape(1, 512)

    re = modules.MelStyleEncoder(704, style_vector_dim=1024)
    re.load_state_dict({k[8:]: v for k, v in sd.items() if k.startswith("ref_enc.")})
    se = torch.nn.Linear(20480, 1024)
    se.load_state_dict({k[7:]: v for k, v in sd.items() if k.startswith("sv_emb.")})
    pr = torch.nn.PReLU(1024)
    pr.weight.data.copy_(sd["prelu.weight"].float())
    g5 = torch.nn.Linear(1024, 512)
    g5.load_state_dict({k[9:]: v for k, v in sd.items() if k.startswith("ge_to512.")})
    for m in (re, se, pr, g5):
        m.float().eval()
    rc = RefCond(re, se, pr, g5).eval()
    spec = torch.randn(1, 704, 173)
    svx = torch.randn(1, 20480)
    with torch.no_grad():
        torch.onnx.export(rc, (spec, svx), os.path.join(out, "ref_cond.onnx"),
            opset_version=17, input_names=["spec", "sv_emb"], output_names=["ge_style", "ge_enc"],
            dynamic_axes={"spec": {2: "T"}, "ge_style": {0: "B"}, "ge_enc": {0: "B"}}, do_constant_folding=True)
    print("ref_cond onnx done", os.path.getsize(os.path.join(out, "ref_cond.onnx")))


if __name__ == "__main__":
    main()
