import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("out/results.csv")

# 可変費（baseline差分）を見るのがコツ
y = df["lat_ms_minus_baseline_median"]

plt.figure()
plt.scatter(df["chars"], y)
for _, r in df.iterrows():
    plt.annotate(r["case"], (r["chars"], r["lat_ms_minus_baseline_median"]))
plt.xlabel("chars")
plt.ylabel("latency minus baseline (ms)")
plt.tight_layout()
plt.savefig("out/scatter_chars_vs_latency.png", dpi=160)

plt.figure()
plt.scatter(df["tokens"], y)
for _, r in df.iterrows():
    plt.annotate(r["case"], (r["tokens"], r["lat_ms_minus_baseline_median"]))
plt.xlabel("tokens")
plt.ylabel("latency minus baseline (ms)")
plt.tight_layout()
plt.savefig("out/scatter_tokens_vs_latency.png", dpi=160)

