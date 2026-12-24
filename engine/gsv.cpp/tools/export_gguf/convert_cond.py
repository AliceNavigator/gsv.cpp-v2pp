import argparse, os, sys, collections
import numpy as np
import torch

def wn_materialize(g, v, eps=1e-12):

    norm = v.norm(dim=list(range(1, v.dim())), keepdim=True).clamp_min(eps)
    return g * v / norm

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="models/s2Gv5turbo.pth")
    ap.add_argument("--out", default="models/gsv-cond-f32.gguf")
    ap.add_argument("--spec", default="", help="e.g. wns1=f16")
    args = ap.parse_args()

    import gguf
    sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = sd.get("weight", sd)

    w = gguf.GGUFWriter(args.out, "gsv.cond")
    w.add_architecture()
    w.add_string("general.name", "gsv-cond")

    w.add_uint32("cond.rvq.bins", 1024)
    w.add_uint32("cond.rvq.dim", 768)
    w.add_uint32("cond.rvq.n_q", 1)
    w.add_uint32("cond.hidden", 192)
    w.add_uint32("cond.bridge_out", 512)
    w.add_uint32("cond.semantic_frame_rate_hz", 25)

    spec = {}
    for kv in (args.spec or "").split(','):
        if kv:
            k, v = kv.split('=')
            spec[k.strip()] = v.strip().lower()

    def pick(name):

        low = name.lower()
        if low.endswith('.bias') or low.endswith('_b') or 'codebook' in low:
            return 'f32'
        if 'bridge' in low:
            return spec.get('bridge', 'f32')
        if name.startswith('wns1.') and ('weight_w' in low or '.conv.weight' in low or '.weight' in low):
            return spec.get('wns1', 'f32')
        return 'f32'

    def add(name, t):
        arr = t.detach().float().numpy()

        dt = pick(name)
        if dt == 'f16':
            arr = arr.astype(np.float16)
        w.add_tensor(name, np.ascontiguousarray(arr),
                     raw_dtype=gguf.GGMLQuantizationType.F32 if dt == 'f32'
                     else gguf.GGMLQuantizationType.F16)

    add("rvq.codebook", sd["quantizer.vq.layers.0._codebook.embed"])

    for k, v in sd.items():
        if k.startswith("bridge."):
            add(k.replace("bridge.0.", "bridge."), v)

    n_ref = 0
    for k, v in sd.items():
        if k.startswith("ref_enc."):
            add(k, v); n_ref += 1

    n_wn = 0
    skip_g = set()
    for k, v in sd.items():
        if not k.startswith("wns1."):
            continue
        if k.endswith(".weight_g"):
            base = k[:-len("_g")]
            add(base + "_w", wn_materialize(v, sd[base + "_v"]))
            n_wn += 1
        elif k.endswith(".weight_v"):
            continue
        else:
            add(k, v)
            n_wn += 1

    n_ep = 0
    for k, v in sd.items():
        if k.startswith("enc_p."):
            add(k, v); n_ep += 1

    for k, v in sd.items():
        if k.startswith("ssl_proj.") or k.startswith("linear_mel."):
            add(k, v)

    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    print(f"wrote {args.out}: ref_enc={n_ref}, wns1={n_wn}, enc_p={n_ep}")

if __name__ == "__main__":
    main()
