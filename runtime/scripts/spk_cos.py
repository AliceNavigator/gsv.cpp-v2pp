from __future__ import annotations

import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

def load_model(sv_dir: Path, ckpt: Path):
    sys.path.insert(0, str(sv_dir / "eres2net"))
    from ERes2NetV2 import ERes2NetV2

    state = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    model = ERes2NetV2(baseWidth=24, scale=4, expansion=4)
    model.load_state_dict(state)
    model.eval()
    return model

def embed(model, wav_path: Path):
    import kaldi

    x, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != 16000:
        frac = Fraction(16000, sr).limit_denominator(1000)
        x = resample_poly(x, frac.numerator, frac.denominator).astype(np.float32)
    with torch.no_grad():
        t = torch.from_numpy(x).unsqueeze(0)
        feat = torch.stack([kaldi.fbank(t[0].unsqueeze(0), num_mel_bins=80, sample_frequency=16000, dither=0)])
        e192 = model.forward(feat).reshape(-1).numpy().astype(np.float64)
        e20k = model.forward3(feat).reshape(-1).numpy().astype(np.float64)
    return e192, e20k

def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sv-dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--json-out", default=None)
    ap.add_argument("files", nargs="+")
    args = ap.parse_args()
    model = load_model(Path(args.sv_dir), Path(args.ckpt))
    r192, r20k = embed(model, Path(args.ref))
    rows = []
    for f in args.files:
        e192, e20k = embed(model, Path(f))
        row = {"file": Path(f).name, "cos192_vs_ref": round(cos(e192, r192), 4),
               "cos20k_vs_ref": round(cos(e20k, r20k), 4)}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps({"ref": args.ref, "rows": rows}, ensure_ascii=False, indent=2),
                                       encoding="utf-8")

if __name__ == "__main__":
    main()
