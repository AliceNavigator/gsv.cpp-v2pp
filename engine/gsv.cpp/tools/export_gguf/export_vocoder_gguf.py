import argparse
import os
import sys

import numpy as np
import torch

UPS = [10, 6, 2, 2, 2]

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="models/vocoder.pth")
    ap.add_argument("--out", default="models/gsv-vocoder-f16.gguf")

    args = ap.parse_args()

    try:
        from gguf import GGUFWriter
    except ImportError:
        print("[export] pip install gguf", file=sys.stderr)
        return 2

    sd = torch.load(args.ckpt, map_location="cpu")
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    if not any(k.startswith("conv_pre.") for k in sd):
        sd = {k.split(".", 1)[1]: v for k, v in sd.items() if k.startswith("generator.")}

    fl = np.float32

    def w(name: str) -> np.ndarray:
        return sd[name].detach().float().cpu().numpy().astype(fl)

    def b(name: str) -> np.ndarray:

        return sd[name].detach().float().cpu().numpy().astype(np.float32)

    def conv_w(name: str) -> np.ndarray:

        return np.ascontiguousarray(w(name))

    def up_w(name: str) -> np.ndarray:

        return np.ascontiguousarray(sd[name].detach().float().cpu().numpy().astype(np.float32))

    ups_k = [int(sd[f"ups.{i}.weight"].shape[2]) for i in range(len(UPS))]

    def upsub(i):
        wt = sd[f"ups.{i}.weight"].detach().float().cpu().numpy()
        cin, cout, k = wt.shape
        st = UPS[i]
        M = 3
        W = np.zeros((M, cin, cout * st), dtype=np.float32)
        pad = (k - st) // 2
        for m in range(M):
            for r in range(st):
                kk = (1 - m) * st + r + pad
                if 0 <= kk < k:
                    W[m, :, r * cout:(r + 1) * cout] = wt[:, :, kk]

        return np.ascontiguousarray(W.transpose(2, 1, 0))

    gw = GGUFWriter(args.out, "gsv-vocoder")
    gw.add_uint32("gsv.voc.mel", int(sd["conv_pre.weight"].shape[1]))
    gw.add_uint32("gsv.voc.sr", 48000)
    gw.add_uint32("gsv.voc.hop", int(np.prod(UPS)))
    gw.add_array("gsv.voc.ups", UPS)
    gw.add_array("gsv.voc.ups_k", ups_k)
    gw.add_array("gsv.voc.res_k", [3, 3, 3])
    gw.add_array("gsv.voc.res_dil", [1, 3, 5])
    gw.add_uint32("gsv.voc.res_blocks", 3)
    gw.add_bool("gsv.voc.f32", True)

    gw.add_tensor("voc.conv_pre.weight", conv_w("conv_pre.weight"))
    gw.add_tensor("voc.conv_pre.bias", b("conv_pre.bias"))
    for i in range(len(UPS)):
        gw.add_tensor(f"voc.upsub.{i}.weight", upsub(i))
        gw.add_tensor(f"voc.upsub.{i}.bias", np.tile(b(f"ups.{i}.bias"), UPS[i]))
    for j in range(15):
        for c in (1, 2):
            for k in range(3):
                base = f"resblocks.{j}.convs{c}.{k}"
                gw.add_tensor(f"voc.{base}.weight", conv_w(base + ".weight"))
                gw.add_tensor(f"voc.{base}.bias", b(base + ".bias"))
    gw.add_tensor("voc.conv_post.weight", conv_w("conv_post.weight"))
    gw.add_tensor("voc.conv_post.bias", b("conv_post.bias"))

    gw.write_header_to_file()
    gw.write_kv_data_to_file()
    gw.write_tensors_to_file()
    gw.close()

    print(f"[export] wrote {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB, "
          "f32 weights)")
    return 0

if __name__ == "__main__":
    sys.exit(main())
