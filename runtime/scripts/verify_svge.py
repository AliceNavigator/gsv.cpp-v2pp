import hashlib
import json
import sys
from pathlib import Path

import numpy as np

if len(sys.argv) < 2:
    raise SystemExit("usage: python verify_svge.py <file.svge> [svge_info.json]")
p = Path(sys.argv[1])
raw = p.read_bytes()
a = np.frombuffer(raw, dtype="<f4")
print({"file": str(p), "bytes": len(raw), "floats": int(a.size), "sha256": hashlib.sha256(raw).hexdigest()})
if a.size != 1536:
    raise SystemExit("FAIL: expected 1536 float32 (6144 bytes)")
print(f"ge_style[1024] norm={float(np.linalg.norm(a[:1024])):.4f}")
print(f"ge_enc[512]    norm={float(np.linalg.norm(a[1024:])):.4f}")
if len(sys.argv) >= 3:
    info = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    ok = info["sha256"] == hashlib.sha256(raw).hexdigest() and abs(info["ge_style_norm"] - float(np.linalg.norm(a[:1024]))) < 1e-3
    print("MATCH svge_info" if ok else "WARN: differs from svge_info.json (expected if you generated for another reference audio)")
