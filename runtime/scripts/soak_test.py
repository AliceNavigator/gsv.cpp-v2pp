from __future__ import annotations

import argparse
import io
import json
import random
import time
import urllib.error
import urllib.request
from pathlib import Path

import psutil
import soundfile as sf

TEXTS = {
    "A_short": "今天的天气很好。",
    "D_tlm": "主人欢迎回来，今天想和我一起做些什么呢？",
    "B_medium": "人工智能正在改变我们的生活，语音合成技术让机器能够用自然、温暖的声音和人交流。",
}

def health(url_base: str):
    try:
        with urllib.request.urlopen(url_base + "/health", timeout=5) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception as e:
        return {"ok": False, "error": repr(e)}

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:9880/tts")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--soak-sec", type=float, default=1800.0)
    ap.add_argument("--pid", type=int, default=0)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    url_base = args.url.rsplit("/tts", 1)[0]
    proc = psutil.Process(args.pid) if args.pid else None
    rnd = random.Random(args.seed)
    bench = ["D_tlm", "A_short", "A_short", "B_medium", "D_tlm", "A_short"]
    rows = []
    idx = 0
    phase = 1
    soak_end = None
    t_all0 = time.perf_counter()

    def rss_mb():
        try:
            return round(proc.memory_info().rss / 1048576.0, 1) if proc else None
        except Exception:
            return None

    health_log = []
    while True:
        if phase == 1 and idx >= args.count:
            phase = 2
            soak_end = time.perf_counter() + args.soak_sec
            print(f"[soak] phase 1 done at {idx} requests, elapsed {time.perf_counter() - t_all0:.0f}s; "
                  f"phase 2 for {args.soak_sec:.0f}s", flush=True)
        if phase == 2 and time.perf_counter() >= soak_end:
            break
        if phase == 1:
            name = bench[idx % len(bench)]
        else:
            name = rnd.choice(["D_tlm", "A_short", "A_short", "B_medium"])
        seed = rnd.randint(1, 2_000_000_000)
        payload = {
            "text": TEXTS[name], "text_lang": "zh", "ref_audio_path": args.ref,
            "prompt_text": "说不定听到好听的歌，宝宝就不哭了。", "prompt_lang": "auto",
            "text_split_method": "cut0", "media_type": "wav", "stream": False, "seed": seed,
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(args.url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        t0 = time.perf_counter()
        row = {"i": idx, "phase": phase, "test": name, "seed": seed, "rss_before_mb": rss_mb()}
        raw = b""
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                raw = resp.read()
                row["http"] = resp.status
        except urllib.error.HTTPError as exc:
            raw = exc.read()
            row["http"] = exc.code
            row["error_body"] = raw[:300].decode("utf-8", "replace")
        except Exception as exc:
            row["http"] = 0
            row["error"] = repr(exc)
        row["wall_sec"] = round(time.perf_counter() - t0, 3)
        if raw and row.get("http") == 200:
            try:
                info = sf.info(io.BytesIO(raw))
                row["sr"] = info.samplerate
                row["dur"] = round(info.frames / float(info.samplerate), 3)
            except Exception as exc:
                row["decode_error"] = repr(exc)
        row["rss_after_mb"] = rss_mb()
        rows.append(row)
        bad = row.get("http") != 200 or "decode_error" in row or "error" in row
        if idx % 10 == 0 or bad:
            h = health(url_base)
            health_log.append({"i": idx, "elapsed_s": round(time.perf_counter() - t_all0, 1), "health": h})
            print(f"[soak] i={idx} phase={phase} {name} http={row.get('http')} wall={row['wall_sec']}s "
                  f"dur={row.get('dur')} rss={row['rss_after_mb']}MB health_ok={h.get('ok')} "
                  f"elapsed={time.perf_counter() - t_all0:.0f}s", flush=True)
        if idx % 5 == 0:
            (out / "soak_progress.json").write_text(json.dumps({
                "phase": phase, "idx": idx, "elapsed_s": round(time.perf_counter() - t_all0, 1),
                "failures": sum(1 for r in rows if r.get("http") != 200 or "decode_error" in r or "error" in r),
                "rows": rows, "health": health_log,
            }, ensure_ascii=False), encoding="utf-8")
        idx += 1

    failures = [r for r in rows if r.get("http") != 200 or "decode_error" in r or "error" in r]
    rss_vals = [r["rss_after_mb"] for r in rows if r.get("rss_after_mb")]
    summary = {
        "total_requests": len(rows),
        "phase1_count": sum(1 for r in rows if r["phase"] == 1),
        "phase2_count": sum(1 for r in rows if r["phase"] == 2),
        "soak_sec_target": args.soak_sec,
        "elapsed_s": round(time.perf_counter() - t_all0, 1),
        "failures": len(failures),
        "failure_rows": failures[:10],
        "rss_first_mb": rss_vals[0] if rss_vals else None,
        "rss_last_mb": rss_vals[-1] if rss_vals else None,
        "rss_min_mb": min(rss_vals) if rss_vals else None,
        "rss_max_mb": max(rss_vals) if rss_vals else None,
        "wall_max_s": max(r["wall_sec"] for r in rows),
        "dur_max_s": max((r.get("dur") or 0) for r in rows),
        "health_ok_all": all(h["health"].get("ok") for h in health_log),
        "rows": rows,
        "health": health_log,
    }
    (out / "soak_result.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[soak] DONE", json.dumps({k: v for k, v in summary.items() if k not in ("rows", "health", "failure_rows")},
                                     ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
