import argparse, os
import numpy as np
import torch

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="models/s2Gv5turbo.pth")
    ap.add_argument("--out", default="models/gsv-refcode.gguf")
    args = ap.parse_args()

    import gguf
    sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = sd.get("weight", sd)

    w = gguf.GGUFWriter(args.out, "gsv.refcode")
    w.add_architecture()
    w.add_string("general.name", "gsv-refcode")
    w.add_uint32("refcode.ssl_dim", 768)
    w.add_uint32("refcode.conv_kernel", 2)
    w.add_uint32("refcode.conv_stride", 2)
    w.add_uint32("refcode.bins", 1024)

    def add(name, t):
        arr = np.ascontiguousarray(t.detach().float().numpy())
        w.add_tensor(name, arr, raw_dtype=gguf.GGMLQuantizationType.F32)
        print("  %-28s %s" % (name, tuple(arr.shape)))

    w3 = sd["ssl_proj.weight"].float()
    assert tuple(w3.shape) == (768, 768, 2), w3.shape

    add("refcode.ssl_proj.w0", w3[:, :, 0].contiguous())
    add("refcode.ssl_proj.w1", w3[:, :, 1].contiguous())
    add("refcode.ssl_proj.bias", sd["ssl_proj.bias"])
    add("refcode.codebook.embed", sd["quantizer.vq.layers.0._codebook.embed"])
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    print("wrote", args.out, os.path.getsize(args.out), "bytes")

if __name__ == "__main__":
    main()
