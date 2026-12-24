from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(root / "GPT-SoVITS-CPUFast-main"))
    ap.add_argument("--config", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    repo = Path(args.repo).resolve()
    config = Path(args.config).resolve()
    ref = Path(args.ref).resolve()
    out = Path(args.out).resolve() if args.out else ref.with_name(ref.name + ".svge")
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo / "GPT_SoVITS"))
    torch.set_num_threads(args.threads)

    from TTS_infer_pack.TTS import TTS, TTS_Config

    tts = TTS(TTS_Config(str(config)))
    if not getattr(tts, "is_v2pro", False):
        raise SystemExit("this model is not a v2Pro/v2ProPlus checkpoint (is_v2pro is false)")
    tts.set_ref_audio(str(ref))
    spec, audio16 = tts.prompt_cache["refer_spec"][0]
    sv_model = tts.sv_model
    with torch.no_grad():

        spec = spec.float()
        audio16 = audio16.float()
        sv_emb = sv_model.compute_embedding3(audio16)
        ge, ge_text = tts.vits_model.build_decode_condition([spec], [sv_emb])
        ge = ge.float().reshape(-1).cpu().numpy()
        ge_text = ge_text.float().reshape(-1).cpu().numpy()
    if ge.size + ge_text.size != 1536:
        raise SystemExit(f"unexpected conditioning sizes: {ge.size}+{ge_text.size}")
    packed = np.concatenate([ge, ge_text]).astype("<f4")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(packed.tobytes())
    print(f"wrote {out}: {packed.size} float32 ({out.stat().st_size} bytes)")
    print(f"ge_style[1024] norm={float(np.linalg.norm(ge)):.4f} mean={float(ge.mean()):.5f} range=[{ge.min():.3f},{ge.max():.3f}]")
    print(f"ge_enc[512]    norm={float(np.linalg.norm(ge_text)):.4f} mean={float(ge_text.mean()):.5f} range=[{ge_text.min():.3f},{ge_text.max():.3f}]")

if __name__ == "__main__":
    main()
