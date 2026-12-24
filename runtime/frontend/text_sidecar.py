import argparse
import concurrent.futures
import json
import os
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

_T0 = time.perf_counter()
from frontend.frontend import Frontend
_T_IMPORT = time.perf_counter() - _T0

_lock = threading.Lock()
_frontends = {}
_ready = threading.Event()
_warm_ms = {"v": 0.0}
_svge = None
_svge_err = ""
_svge_lock = threading.Lock()
_g2p_workers = max(1, min(8, int(os.environ.get("GSV_G2P_WORKERS", "1") or "1")))
_g2p_executor = None
_g2p_executor_lock = threading.Lock()

def _get_executor():
    global _g2p_executor
    with _g2p_executor_lock:
        if _g2p_executor is None:
            _g2p_executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=_g2p_workers, thread_name_prefix="g2p")
        return _g2p_executor

def _get_svge():
    global _svge, _svge_err
    with _svge_lock:
        if _svge is None:
            try:
                from svge_ort import get_computer
                _svge = get_computer()
            except Exception as e:
                _svge_err = "%s: %s" % (type(e).__name__, e)
                raise
    return _svge

def warm_svge():
    try:
        _get_svge().warm()
    except Exception as e:
        print("[svge] warm failed: %s: %s" % (type(e).__name__, e), file=sys.stderr, flush=True)

_G2P_CACHE_MAX = 256
_g2p_cache = {}
_g2p_cache_order = []
_g2p_stats = {"hit": 0, "miss": 0}

def g2p_cached(text, lang):
    key = (lang, text)
    with _lock:
        hit = _g2p_cache.get(key)
        if hit is not None:
            _g2p_stats["hit"] += 1
            return hit
        _g2p_stats["miss"] += 1

    body = g2p(text, lang)
    with _lock:
        if key not in _g2p_cache:
            if len(_g2p_cache_order) >= _G2P_CACHE_MAX:
                _g2p_cache.pop(_g2p_cache_order.pop(0), None)
            _g2p_cache[key] = body
            _g2p_cache_order.append(key)
    return body

def get_frontend(lang):
    with _lock:
        fe = _frontends.get(lang)
        if fe is None:
            fe = Frontend(language=lang)
            _frontends[lang] = fe
        return fe

def warm():
    t0 = time.perf_counter()
    get_frontend("zh")
    try:
        warmed = g2p_cached("今天的天气很好。", "zh")
        _warm_ms["g2p_first"] = bool(warmed.get("phones"))
    except Exception as e:
        _warm_ms["g2p_first"] = False
        print("[sidecar] warm g2p failed: %s: %s" % (type(e).__name__, e), file=sys.stderr, flush=True)
    _warm_ms["v"] = (time.perf_counter() - t0) * 1000
    _ready.set()
    print("[sidecar] zh frontend warm in %.1fs (import %.1fs, workers=%d)"
          % (_warm_ms["v"] / 1000.0, _T_IMPORT, _g2p_workers), flush=True)

def check_data():

    import frontend.frontend as ff
    d = os.environ.get("GSV_G2PW_MODEL", "")
    if not d:
        print("[sidecar] WARNING: GSV_G2PW_MODEL is not set; looking for the default "
              "G2PWModel directory", file=sys.stderr, flush=True)
    elif not os.path.isdir(os.path.join(d, "")):
        print("[sidecar] ERROR: GSV_G2PW_MODEL=%s is not a directory" % d,
              file=sys.stderr, flush=True)
    elif not os.path.exists(os.path.join(d, "g2pW.onnx")):
        print("[sidecar] ERROR: %s does not contain g2pW.onnx" % d, file=sys.stderr, flush=True)

def g2p(text, lang):
    fe = get_frontend(lang)
    phones, word2ph, ids, bert_segs = fe(text, language=lang)
    return {
        "phones": [int(x) for x in phones],
        "word2ph": [int(x) for x in word2ph],
        "bert_ids": [int(x) for x in (ids or [])],

        "bert_segs": [
            {"ids": [int(x) for x in s["ids"]],
             "w2p": [int(x) for x in s["w2p"]],
             "start": int(s["start"])}
            for s in (bert_segs or [])
        ],
    }

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "gsv-text-sidecar/0.1"

    def log_message(self, fmt, *args):
        sys.stderr.write("[sidecar] %s\n" % (fmt % args))

    def _json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):

            pass

    def _handle_svge(self):
        try:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
            ref = req.get("ref") or req.get("ref_audio_path") or ""
            if not ref:
                self._json(400, {"message": "ref path is required"})
                return
            if not os.path.isfile(ref):
                self._json(400, {"message": "ref audio not found: %s" % ref})
                return
            t0 = time.perf_counter()
            body, cached, sha = _get_svge().get_or_compute(ref)
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-SVGE-Cache", "hit" if cached else "miss")
            self.send_header("X-SVGE-Sha256", sha)
            self.end_headers()
            self.wfile.write(body)
            print("[sidecar] /svge %s sha=%s.. %.0f ms" %
                  ("HIT" if cached else "MISS", sha[:12], (time.perf_counter() - t0) * 1000.0), flush=True)
        except Exception as e:
            traceback.print_exc()
            self._json(500, {"message": "%s: %s" % (type(e).__name__, e)})

    def do_GET(self):
        if self.path.startswith("/health"):
            self._json(200, {"ok": True, "ready": _ready.is_set(),
                             "warm_ms": round(_warm_ms["v"], 1),
                             "g2p_workers": _g2p_workers,
                             "warm_g2p": bool(_warm_ms.get("g2p_first")),
                             "g2p_cache": dict(_g2p_stats),
                             "g2p_cache_entries": len(_g2p_cache),
                             "svge_loaded": bool(_svge is not None and _svge._loaded),
                             "svge": (dict(_svge.stats) if _svge is not None else None)})
        else:
            self._json(404, {"message": "not found"})

    def _handle_g2p_batch(self):
        if not _ready.wait(timeout=180):
            self._json(503, {"message": "text frontend still warming"})
            return
        try:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
            items = req.get("items")
            if items is None:
                default_lang = req.get("lang", "zh")
                items = [{"text": t, "lang": default_lang} for t in req.get("texts", [])]
            if not isinstance(items, list) or len(items) == 0 or len(items) > 128:
                self._json(400, {"message": "items must contain 1..128 text entries"})
                return
            parsed = []
            for item in items:
                if not isinstance(item, dict):
                    self._json(400, {"message": "each item must be an object"})
                    return
                parsed.append((str(item.get("text", "")), str(item.get("lang", "zh"))))
            t0 = time.perf_counter()
            with _lock:
                was_cached = [key in _g2p_cache for key in parsed]
            ex = _get_executor()
            futs = [ex.submit(g2p_cached, text, lang) for text, lang in parsed]
            rows = []
            for fut, cached in zip(futs, was_cached):
                out = dict(fut.result())
                out["cached"] = cached
                rows.append(out)
            self._json(200, {"items": rows, "count": len(rows),
                             "wall_ms": round((time.perf_counter() - t0) * 1000, 1)})
        except Exception as e:
            traceback.print_exc()
            self._json(500, {"message": "%s: %s" % (type(e).__name__, e)})

    def do_POST(self):
        if self.path.startswith("/g2p_batch"):
            self._handle_g2p_batch()
            return
        if self.path.startswith("/svge"):
            self._handle_svge()
            return
        if not self.path.startswith("/g2p"):
            self._json(404, {"message": "not found"})
            return
        if not _ready.wait(timeout=180):
            self._json(503, {"message": "text frontend still warming"})
            return
        try:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
            text = req.get("text", "")
            lang = req.get("lang", "zh")
            t0 = time.perf_counter()
            with _lock:
                cached = (lang, text) in _g2p_cache
            out = dict(_get_executor().submit(g2p_cached, text, lang).result())
            out["ms"] = round((time.perf_counter() - t0) * 1000, 1)
            out["cached"] = cached
            self._json(200, out)
        except Exception as e:
            traceback.print_exc()
            self._json(500, {"message": "%s: %s" % (type(e).__name__, e)})

def _watch_parent(pid):

    if not pid:
        return

    def loop():
        while True:
            time.sleep(2.0)
            try:
                if os.name == "nt":
                    import ctypes
                    h = ctypes.windll.kernel32.OpenProcess(0x00100000, False, int(pid))
                    if not h:
                        break
                    w = ctypes.windll.kernel32.WaitForSingleObject(h, 0)
                    ctypes.windll.kernel32.CloseHandle(h)
                    if w == 0:
                        break
                else:
                    os.kill(int(pid), 0)
            except Exception:
                break
        os._exit(0)

    threading.Thread(target=loop, daemon=True).start()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9882)
    ap.add_argument("--parent-pid", type=int, default=0)
    args = ap.parse_args()
    _watch_parent(args.parent_pid)

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print("[sidecar] listening on http://%s:%d (warming zh frontend in background)"
          % (args.host, args.port), flush=True)
    check_data()
    threading.Thread(target=warm, daemon=True).start()
    threading.Thread(target=warm_svge, daemon=True).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()

if __name__ == "__main__":
    main()
