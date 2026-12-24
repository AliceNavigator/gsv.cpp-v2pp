from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

TESTS = {
    "A_short": "今天的天气很好。",
    "B_medium": "人工智能正在改变我们的生活，语音合成技术让机器能够用自然、温暖的声音和人交流。",
    "C_long": "夜晚的星空格外明亮，微风轻轻吹过湖面，带来一阵清凉。远处的灯光倒映在水里，像一条闪闪发光的丝带。我们坐在岸边，听着虫鸣，聊着过去的点点滴滴，时间仿佛在这一刻慢了下来。",
    "D_tlm": "主人欢迎回来，今天想和我一起做些什么呢？",
}
PROMPT_TEXT = "说不定听到好听的歌，宝宝就不哭了。"

def probe_audio(raw: bytes):

    try:
        import soundfile as sf

        info = sf.info(io.BytesIO(raw))
        return {
            "format": info.format,
            "subtype": info.subtype,
            "sr": info.samplerate,
            "channels": info.channels,
            "frames": info.frames,
            "duration": round(info.frames / float(info.samplerate), 4),
        }
    except Exception as exc:
        return {"error": str(exc)}

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:9880/tts")
    ap.add_argument("--mode", choices=["direct", "tlm"], default="direct")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--prompt", default=PROMPT_TEXT)
    ap.add_argument("--prompt-lang", default="auto")
    ap.add_argument("--label", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--tests", default="A_short,B_medium,C_long")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-steps", type=int, default=1500)
    ap.add_argument("--early-stop", type=int, default=1500)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--save-wav", action="store_true")
    ap.add_argument("--no-record", action="store_true")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    runs = []
    for rep in range(args.repeats):
        for name in args.tests.split(","):
            text = TESTS[name]
            if args.mode == "direct":
                payload = {
                    "text": text,
                    "text_lang": "zh",
                    "ref_audio_path": args.ref,
                    "prompt_text": args.prompt,
                    "prompt_lang": args.prompt_lang,
                    "text_split_method": "cut0",
                    "media_type": "wav",
                    "stream": False,
                    "seed": args.seed,
                    "max_steps": args.max_steps,
                    "early_stop": args.early_stop,
                }
            else:
                payload = {
                    "text": text,
                    "text_lang": "zh",
                    "ref_audio_path": args.ref,
                    "prompt_text": args.prompt,
                    "prompt_lang": args.prompt_lang,
                    "aux_ref_audio_paths": [],
                    "text_split_method": "cut0",
                    "media_type": "ogg",
                    "streaming_mode": True,
                    "seed": args.seed,
                    "max_steps": args.max_steps,
                    "early_stop": args.early_stop,
                }
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers = {"Content-Type": "application/json; charset=utf-8"}
            if args.mode == "tlm":
                headers["Authorization"] = "Bearer "
            req = urllib.request.Request(args.url, data=body, headers=headers, method="POST")
            t0 = time.perf_counter()
            row = {"test": name, "repeat": rep, "chars": len(text), "text": text, "seed": args.seed}
            try:
                with urllib.request.urlopen(req, timeout=args.timeout) as resp:
                    raw = resp.read()
                    row["http"] = resp.status
                    row["content_type"] = resp.headers.get("Content-Type", "")
            except urllib.error.HTTPError as exc:
                raw = exc.read()
                row["http"] = exc.code
                row["content_type"] = exc.headers.get("Content-Type", "") if exc.headers else ""
                row["error_body"] = raw[:400].decode("utf-8", "replace")
            except Exception as exc:
                raw = b""
                row["http"] = 0
                row["error"] = repr(exc)
            row["wall_sec"] = round(time.perf_counter() - t0, 3)
            row["bytes"] = len(raw)
            row["sha256"] = hashlib.sha256(raw).hexdigest()[:16]
            if raw:
                row["magic"] = repr(raw[:4])
                row["audio"] = probe_audio(raw)
                if "duration" in row["audio"] and row["wall_sec"] > 0:
                    row["rtf"] = round(row["wall_sec"] / max(row["audio"]["duration"], 1e-6), 3)
                if args.save_wav:
                    ext = ".ogg" if args.mode == "tlm" else ".wav"
                    fn = outdir / f"{args.label}_{name}_r{rep}{ext}"
                    fn.write_bytes(raw)
                    row["file"] = str(fn)
            runs.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)

    summary = {"label": args.label, "mode": args.mode, "url": args.url, "ref": args.ref,
               "threads_note": "server-side", "runs": runs}
    if not args.no_record:
        (outdir / f"{args.label}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"wrote {outdir / (args.label + '.json')}")

if __name__ == "__main__":
    sys.exit(main())
