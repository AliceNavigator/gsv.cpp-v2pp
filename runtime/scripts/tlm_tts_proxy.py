from __future__ import annotations

import argparse
import io
import json
import sys
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import soundfile as sf

BACKEND_URL = "http://127.0.0.1:9881/tts"
BACKEND_TIMEOUT = 19.0

def to_ogg_vorbis(wav_bytes: bytes) -> bytes:
    data, sample_rate = sf.read(io.BytesIO(wav_bytes), dtype="int16", always_2d=True)
    out = io.BytesIO()
    sf.write(out, data, sample_rate, format="OGG", subtype="VORBIS")
    return out.getvalue()

class Handler(BaseHTTPRequestHandler):
    server_version = "TLMTTSProxy/1.0"

    def log_message(self, fmt: str, *args: object) -> None:
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def _send(self, code: int, body: bytes, content_type: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path.rstrip("/") == "/health":
            self._send(200, b'{"status":"ok"}')
        else:
            self._send(404, b'{"error":"not found"}')

    def do_POST(self) -> None:
        if self.path.split("?", 1)[0].rstrip("/") != "/tts":
            self._send(404, b'{"error":"not found"}')
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            request = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception as exc:
            self._send(400, json.dumps({"error": f"bad request: {exc}"}).encode())
            return

        payload = {
            "text": request.get("text", ""),
            "text_lang": request.get("text_lang", "zh"),
            "ref_audio_path": request.get("ref_audio_path", ""),
            "prompt_text": request.get("prompt_text", ""),
            "prompt_lang": request.get("prompt_lang", "auto"),
            "aux_ref_audio_paths": request.get("aux_ref_audio_paths") or [],
            "text_split_method": request.get("text_split_method") or "cut0",
            "media_type": "wav",
            "streaming_mode": 0,
        }
        for key in ("seed", "max_steps", "early_stop", "temperature", "top_k", "repetition_penalty"):
            if key in request and request[key] is not None:
                payload[key] = request[key]
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        backend_request = urllib.request.Request(
            BACKEND_URL, data=body, headers={"Content-Type": "application/json"}, method="POST"
        )
        headers = {}
        if self.headers.get("Authorization"):
            headers["Authorization"] = self.headers["Authorization"]
        for key, value in headers.items():
            backend_request.add_header(key, value)
        try:
            with urllib.request.urlopen(backend_request, timeout=BACKEND_TIMEOUT) as response:
                wav_bytes = response.read()
                content_type = response.headers.get("Content-Type", "")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")
            self._send(502, json.dumps({"error": f"backend HTTP {exc.code}", "detail": detail}, ensure_ascii=False).encode())
            return
        except Exception as exc:
            self._send(504, json.dumps({"error": f"backend failed: {exc}"}).encode())
            return
        if "audio" not in content_type.lower() and not wav_bytes.startswith(b"RIFF"):
            self._send(502, json.dumps({"error": "backend did not return audio", "detail": wav_bytes[:500].decode("utf-8", "replace")}).encode())
            return
        try:
            ogg_bytes = to_ogg_vorbis(wav_bytes)
        except Exception as exc:
            self._send(500, json.dumps({"error": f"ogg encode failed: {exc}"}).encode())
            return
        self._send(200, ogg_bytes, "audio/ogg")

def main() -> None:
    global BACKEND_URL, BACKEND_TIMEOUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--listen", default="127.0.0.1:9880")
    parser.add_argument("--backend", default=BACKEND_URL)
    parser.add_argument("--timeout", type=float, default=BACKEND_TIMEOUT)
    args = parser.parse_args()
    BACKEND_URL = args.backend
    BACKEND_TIMEOUT = args.timeout
    host, _, port = args.listen.rpartition(":")
    server = ThreadingHTTPServer((host or "127.0.0.1", int(port)), Handler)
    print(f"TLM TTS proxy listening on http://{args.listen}/tts -> {BACKEND_URL}", flush=True)
    server.serve_forever()

if __name__ == "__main__":
    main()
