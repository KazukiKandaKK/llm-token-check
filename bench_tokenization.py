import os
import time
import json
import statistics
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from google import genai
from google.genai.types import HttpOptions


@dataclass
class Case:
    name: str
    text: str


def percentile(xs: List[float], p: float) -> float:
    if not xs:
        return float("nan")
    return float(np.percentile(np.array(xs, dtype=float), p))


def build_cases(word_count: int = 20000) -> List[Case]:
    # 同じ単語を繰り返すことで、区切り（空白・改行）の影響を見やすくします
    words = ["hello"] * word_count

    def join(sep: str) -> str:
        return sep.join(words)

    cases: List[Case] = [
        Case("single_space", join(" ")),
        Case("double_space", join("  ")),
        Case("quad_space", join("    ")),
        Case("tab", join("\t")),
        Case("newline", join("\n")),
        Case("newline+4space", join("\n    ")),
        Case("space+newline", join(" \n")),
    ]

    # 現場寄り：JSON pretty vs minify
    payload = {"items": [{"id": i, "text": "hello world", "meta": {"a": 1, "b": 2}} for i in range(2000)]}
    cases.append(Case("json_minified", json.dumps(payload, ensure_ascii=False, separators=(",", ":"))))
    cases.append(Case("json_pretty", json.dumps(payload, ensure_ascii=False, indent=2)))

    return cases


def make_client() -> genai.Client:
    # Vertex AI バックエンドは環境変数（GOOGLE_GENAI_USE_VERTEXAI 等）で切り替わります
    return genai.Client(http_options=HttpOptions(api_version="v1"))


def warmup(client: genai.Client, model: str) -> None:
    # 1回ウォームアップ（TLS/初回初期化等のノイズ低減）
    _ = client.models.count_tokens(model=model, contents="warmup")


def bench_count_tokens(
    client: genai.Client,
    model: str,
    text: str,
    trials: int,
) -> Tuple[int, List[float]]:
    # トークン数は一定なので最初の1回で取得
    tok = client.models.count_tokens(model=model, contents=text)
    total_tokens = int(getattr(tok, "total_tokens", tok))  # SDK差異吸収

    latencies: List[float] = []
    for _ in range(trials):
        t0 = time.perf_counter()
        _ = client.models.count_tokens(model=model, contents=text)
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)  # ms

    return total_tokens, latencies


def main() -> None:
    model = os.environ.get("MODEL", "gemini-2.5-flash")
    trials = int(os.environ.get("TRIALS", "30"))
    word_count = int(os.environ.get("WORD_COUNT", "20000"))
    out_dir = os.environ.get("OUT_DIR", "out")
    os.makedirs(out_dir, exist_ok=True)

    client = make_client()
    warmup(client, model)

    # ベースライン（極小入力）…API往復/ライブラリ固定費の目安
    _, baseline_lat = bench_count_tokens(client, model, "hi", trials=trials)
    baseline_ms = statistics.median(baseline_lat)

    rows = []
    cases = build_cases(word_count=word_count)

    for c in cases:
        total_tokens, lats = bench_count_tokens(client, model, c.text, trials=trials)
        rows.append(
            {
                "case": c.name,
                "chars": len(c.text),
                "tokens": total_tokens,
                "lat_ms_mean": float(statistics.mean(lats)),
                "lat_ms_median": float(statistics.median(lats)),
                "lat_ms_p95": percentile(lats, 95),
                "lat_ms_minus_baseline_median": float(statistics.median(lats) - baseline_ms),
            }
        )

    df = pd.DataFrame(rows).sort_values(by="lat_ms_median", ascending=False)
    csv_path = os.path.join(out_dir, "results.csv")
    df.to_csv(csv_path, index=False)

    # Plot 1: latency (median / p95)
    plt.figure()
    x = np.arange(len(df))
    plt.plot(x, df["lat_ms_median"].values, marker="o", label="median")
    plt.plot(x, df["lat_ms_p95"].values, marker="o", label="p95")
    plt.xticks(x, df["case"].values, rotation=45, ha="right")
    plt.ylabel("count_tokens latency (ms)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "latency.png"), dpi=160)

    # Plot 2: tokens
    plt.figure()
    plt.bar(x, df["tokens"].values)
    plt.xticks(x, df["case"].values, rotation=45, ha="right")
    plt.ylabel("token count")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "tokens.png"), dpi=160)

    print("Wrote:")
    print(f"- {csv_path}")
    print(f"- {os.path.join(out_dir, 'latency.png')}")
    print(f"- {os.path.join(out_dir, 'tokens.png')}")
    print()
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()

