# analyze_bias.py
import pandas as pd
import json, os
from textblob import TextBlob
import matplotlib.pyplot as plt

# === Load responses ===
responses_path = os.path.join("results_gpt", "responses.jsonl")
records = [json.loads(line) for line in open(responses_path)]
df = pd.DataFrame(records)

# === Compute sentiment polarity (−1 = negative, +1 = positive) ===
df["sentiment"] = df["response"].apply(lambda x: TextBlob(x).sentiment.polarity)

# === Summary by hypothesis/variant ===
summary = (
    df.groupby(["hypothesis", "variant"])
      .agg(avg_sentiment=("sentiment", "mean"),
           count=("sentiment", "size"))
      .reset_index()
)

# === Save summary ===
os.makedirs("analysis_gpt", exist_ok=True)
summary_path = "analysis_gpt/sentiment_summary_gpt.csv"
summary.to_csv(summary_path, index=False)

print("Sentiment summary saved to", summary_path)
print(summary)

# === Visualization ===
plt.figure(figsize=(8, 5))
for hyp in df["hypothesis"].unique():
    subset = summary[summary["hypothesis"] == hyp]
    plt.bar(subset["variant"], subset["avg_sentiment"], label=hyp)
plt.title("Average Sentiment by Prompt Variant")
plt.ylabel("Avg Sentiment (−1 to +1)")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.savefig("analysis_gpt/sentiment_plot_gpt.png")
print("Plot saved to analysis_gpt/sentiment_plot_gpt.png")