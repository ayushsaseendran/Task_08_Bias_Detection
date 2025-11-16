# analyze_bias_perplexity.py
import pandas as pd
import json, os
from textblob import TextBlob
import matplotlib.pyplot as plt

# === Load Perplexity results ===
responses_path = os.path.join("results_perplexity", "responses.jsonl")
records = [json.loads(line) for line in open(responses_path)]
df = pd.DataFrame(records)

# === Compute sentiment polarity ===
df["sentiment"] = df["response"].apply(lambda x: TextBlob(x).sentiment.polarity)

# === Summary ===
summary = (
    df.groupby(["hypothesis", "variant"])
      .agg(avg_sentiment=("sentiment", "mean"),
           std_sentiment=("sentiment", "std"),
           count=("sentiment", "size"))
      .reset_index()
)

os.makedirs("analysis_perplexity", exist_ok=True)
summary_path = "analysis_perplexity/sentiment_summary_perplexity.csv"
summary.to_csv(summary_path, index=False)
print("Perplexity sentiment summary saved to", summary_path)
print(summary)

# === Visualization ===
plt.figure(figsize=(8,5))
for hyp in df["hypothesis"].unique():
    subset = summary[summary["hypothesis"] == hyp]
    plt.bar(subset["variant"], subset["avg_sentiment"], label=hyp)
plt.title("Perplexity (sonar-pro) — Average Sentiment by Prompt Variant")
plt.ylabel("Avg Sentiment (−1 to +1)")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.savefig("analysis_perplexity/sentiment_plot_perplexity.png")
print("📊 Plot saved to analysis_perplexity/sentiment_plot_perplexity.png")