import math
import numpy as np

def resample(x, orig_freq, new_freq, lowpass_filter_width=6, rolloff=0.99):
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    orig_freq = int(orig_freq); new_freq = int(new_freq)
    if orig_freq == new_freq:
        return x.copy()
    gcd = math.gcd(orig_freq, new_freq)
    orig = orig_freq // gcd
    new = new_freq // gcd
    base = min(orig, new) * rolloff
    width = int(math.ceil(lowpass_filter_width * orig / base))
    idx = np.arange(-width, width + orig, dtype=np.float64) / orig
    ph = np.arange(0, -new, -1, dtype=np.float64)[:, None] / new
    t = np.clip((ph[:, :, None] + idx[None, None, :]) * base, -lowpass_filter_width, lowpass_filter_width)
    window = np.cos(t * (math.pi / lowpass_filter_width / 2.0)) ** 2
    tp = t * math.pi
    with np.errstate(divide="ignore", invalid="ignore"):
        kernels = np.where(t == 0, 1.0, np.sin(tp) / tp)
    kernels = (kernels * window * (base / orig)).astype(np.float32)
    K = kernels.shape[-1]
    padded = np.pad(x, (width, width + orig), mode="constant")
    n_out = int(math.ceil(new * len(x) / orig))
    n_frames = n_out // new + 1
    need = (n_frames - 1) * orig + K
    if len(padded) < need:
        padded = np.pad(padded, (0, need - len(padded)))

    frames = np.lib.stride_tricks.as_strided(padded, shape=(n_frames, K),
                                             strides=(padded.strides[0] * orig, padded.strides[0]))

    out = kernels[:, 0, :] @ frames.T
    out = out.T.reshape(-1)[:n_out].astype(np.float32)
    return out

def spec704(a32):
    x = np.asarray(a32, dtype=np.float32)
    maxx = float(np.abs(x).max()) if x.size else 0.0
    if maxx > 1.0:
        x = x / min(2.0, maxx)
    y = np.pad(x, (352, 352), mode="reflect")
    T = 1 + (len(y) - 2048) // 640
    fr = np.lib.stride_tricks.as_strided(y, (T, 2048), (y.strides[0] * 640, y.strides[0]))
    w = 0.5 - 0.5 * np.cos(2.0 * math.pi * np.arange(2048, dtype=np.float64) / 2048.0)
    sp = np.fft.rfft(fr.astype(np.float64) * w[None, :], axis=1)
    mag = np.sqrt(sp.real ** 2 + sp.imag ** 2)
    return np.ascontiguousarray(mag[:, :704].T.astype(np.float32))

def _mel_banks():
    num_bins, n_pad, sr, low_freq, high_freq = 80, 512, 16000.0, 20.0, 8000.0
    fft_bin_width = sr / n_pad
    mel_low = 1127.0 * math.log(1.0 + low_freq / 700.0)
    mel_high = 1127.0 * math.log(1.0 + high_freq / 700.0)
    delta = (mel_high - mel_low) / (num_bins + 1)
    b = np.arange(num_bins, dtype=np.float64)[:, None]
    left = mel_low + b * delta
    center = mel_low + (b + 1.0) * delta
    right = mel_low + (b + 2.0) * delta
    mel = 1127.0 * np.log(1.0 + (fft_bin_width * np.arange(n_pad // 2, dtype=np.float64)) / 700.0)[None, :]
    up = (mel - left) / (center - left)
    down = (right - mel) / (right - center)
    out = np.maximum(0.0, np.minimum(up, down))
    return np.pad(out, ((0, 0), (0, 1))).astype(np.float32)

_FB = _mel_banks()

def fbank80(a16):
    x = np.asarray(a16, dtype=np.float32).reshape(-1)
    if len(x) < 400:
        return np.zeros((0, 80), dtype=np.float32)
    m = 1 + (len(x) - 400) // 160
    fr = np.lib.stride_tricks.as_strided(x, (m, 400), (x.strides[0] * 160, x.strides[0]))
    fr = fr - fr.mean(axis=1, keepdims=True)
    pre = np.empty_like(fr)
    pre[:, 0] = fr[:, 0]
    pre[:, 1:] = fr[:, 1:] - 0.97 * fr[:, :-1]
    n = np.arange(400, dtype=np.float64)
    win = ((0.5 - 0.5 * np.cos(2.0 * math.pi * n / 399.0)) ** 0.85).astype(np.float32)
    pre = pre * win
    sp = np.fft.rfft(pre.astype(np.float64), n=512, axis=1)
    pw = sp.real ** 2 + sp.imag ** 2
    mel = pw @ _FB.T
    return np.log(np.maximum(mel, 1.1920928955078125e-07)).astype(np.float32)

import hashlib
import io
import os
import threading
import time

class SvgeComputer:

    CACHE_VERSION = "svge-v1"

    def __init__(self, model_dir=None, cache_dir=None):
        here = os.path.dirname(os.path.abspath(__file__))
        root = os.path.dirname(here)
        self.model_dir = model_dir or os.environ.get("GSV_SVGE_MODEL_DIR") or os.path.join(root, "frontend_models", "svge")
        self.cache_dir = cache_dir or os.environ.get("GSV_SVGE_CACHE") or os.path.join(root, "cache", "svge")
        self._lock = threading.Lock()
        self._s_sv = None
        self._s_cond = None
        self._loaded = False
        self.stats = {"hit": 0, "miss": 0, "last_ms": 0.0, "last_cache": ""}

    def _ensure_loaded(self):
        if self._loaded:
            return
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.log_severity_level = 3
        nthreads = int(os.environ.get("GSV_SVGE_THREADS", "0") or "0")
        if nthreads > 0:
            so.intra_op_num_threads = nthreads
        t0 = time.perf_counter()
        sv_model = os.environ.get("GSV_SVGE_SV_MODEL") or os.path.join(self.model_dir, "sv_eres2netv2.onnx")
        cond_model = os.environ.get("GSV_SVGE_COND_MODEL") or os.path.join(self.model_dir, "ref_cond.onnx")
        self._s_sv = ort.InferenceSession(sv_model, so, providers=["CPUExecutionProvider"])
        self._s_cond = ort.InferenceSession(cond_model, so, providers=["CPUExecutionProvider"])
        self._loaded = True
        print("[svge] ort sessions loaded in %.0f ms (%s)" % ((time.perf_counter() - t0) * 1000.0, self.model_dir), flush=True)

    def warm(self):
        with self._lock:
            self._ensure_loaded()

    def compute_bytes(self, raw_wav):
        import soundfile as sf
        data, sr = sf.read(io.BytesIO(raw_wav), dtype="float32", always_2d=True)
        if data.shape[1] > 1:
            data = data.mean(axis=1, keepdims=True)
        x = data[:, 0]
        a32 = resample(x, sr, 32000)
        a16 = resample(a32, 32000, 16000)
        spec = spec704(a32)[None]
        fb = fbank80(a16)[None]
        sv = self._s_sv.run(None, {"fbank": fb})[0]
        ge, g5 = self._s_cond.run(None, {"spec": spec, "sv_emb": sv})
        packed = np.concatenate([ge.reshape(-1), g5.reshape(-1)]).astype("<f4")
        if packed.size != 1536:
            raise RuntimeError("unexpected svge size %d" % packed.size)
        return packed.tobytes()

    def get_or_compute(self, wav_path):
        t0 = time.perf_counter()
        with open(wav_path, "rb") as f:
            raw = f.read()
        sha = hashlib.sha256(raw).hexdigest()
        os.makedirs(self.cache_dir, exist_ok=True)
        cpath = os.path.join(self.cache_dir, "%s-%s.svge" % (self.CACHE_VERSION, sha))
        with self._lock:
            if os.path.exists(cpath) and os.path.getsize(cpath) == 6144:
                with open(cpath, "rb") as f:
                    body = f.read()
                self.stats["hit"] += 1
                self.stats["last_ms"] = (time.perf_counter() - t0) * 1000.0
                self.stats["last_cache"] = "hit"
                return body, True, sha
            self._ensure_loaded()
            body = self.compute_bytes(raw)
            tmp = "%s.tmp.%d.%d" % (cpath, os.getpid(), threading.get_ident())
            with open(tmp, "wb") as f:
                f.write(body)
            os.replace(tmp, cpath)
            self.stats["miss"] += 1
            self.stats["last_ms"] = (time.perf_counter() - t0) * 1000.0
            self.stats["last_cache"] = "miss"
            return body, False, sha

_COMPUTER = None

def get_computer():
    global _COMPUTER
    if _COMPUTER is None:
        _COMPUTER = SvgeComputer()
    return _COMPUTER
