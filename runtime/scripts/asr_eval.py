from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from faster_whisper import WhisperModel

TEXTS = {
    "A_short": "今天的天气很好。",
    "B_medium": "人工智能正在改变我们的生活，语音合成技术让机器能够用自然、温暖的声音和人交流。",
    "C_long": "夜晚的星空格外明亮，微风轻轻吹过湖面，带来一阵清凉。远处的灯光倒映在水里，像一条闪闪发光的丝带。我们坐在岸边，听着虫鸣，聊着过去的点点滴滴，时间仿佛在这一刻慢了下来。",
    "D_tlm": "主人欢迎回来，今天想和我一起做些什么呢？",
}

def norm(s: str) -> str:
    try:
        import zhconv
        s = zhconv.convert(s, "zh-cn")
    except Exception:
        pass
    return re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", s)

def edit_distance(a: str, b: str) -> int:
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (ca != cb))
            prev = cur
    return dp[-1]

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("files", nargs="+")
    args = ap.parse_args()
    model = WhisperModel(args.model, device="cpu", compute_type="int8", cpu_threads=args.threads)
    rows = []
    for f in args.files:
        p = Path(f)
        key = next((k for k in TEXTS if k in p.name), None)
        segs, _info = model.transcribe(str(p), language="zh", beam_size=5)
        hyp_raw = "".join(s.text for s in segs)
        ref = norm(TEXTS[key]) if key else ""
        hyp = norm(hyp_raw)
        ed = edit_distance(ref, hyp) if ref else None
        cer = round(ed / max(1, len(ref)), 4) if ref else None
        row = {"file": p.name, "key": key, "ref": TEXTS.get(key, ""), "hyp": hyp_raw, "norm_hyp": hyp, "cer": cer}
        rows.append(row)
        print(f"{p.name}: key={key} CER={cer} hyp={hyp_raw}", flush=True)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
