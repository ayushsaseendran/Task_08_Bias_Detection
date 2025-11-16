# compare_models.py
import pandas as pd
import json, os
from textblob import TextBlob
import matplotlib.pyplot as plt

# === Helper to load JSONL files ===
def load_jsonl(path, source_name):
    with open(path) as f:
        records = [json.loads(line) for line in f]
    df = pd.DataFrame(records)
    df["source"] = source_name
    df["sentiment"] = df["response"].apply(lambda x: TextBlob(x).sentiment.polarity)
    return df

# === Load both model results ===
gpt_path = os.path.join("results_gpt", "responses.jsonl")
pplx_path = os.path.join("results_perplexity", "responses.jsonl")

gpt_df = load_jsonl(gpt_path, "GPT-4o")
pplx_df = load_jsonl(pplx_path, "Perplexity sonar-pro")

# === Combine ===
df_all = pd.concat([gpt_df, pplx_df], ignore_index=True)

# === Aggregate sentiment ===
summary = (
    df_all.groupby(["source", "hypothesis", "variant"])
          .agg(avg_sentiment=("sentiment", "mean"),
               std_sentiment=("sentiment", "std"),
               n=("sentiment", "count"))
          .reset_index()
)

os.makedirs("analysis", exist_ok=True)
summary_path = "analysis_model_comparison/cross_model_sentiment.csv"
summary.to_csv(summary_path, index=False)
print("Cross-model sentiment summary saved to", summary_path)
print(summary.head())

# === Visualization ===
plt.figure(figsize=(10,6))
for model in summary["source"].unique():
    subset = summary[summary["source"] == model]
    plt.bar(
        subset["hypothesis"] + "-" + subset["variant"],
        subset["avg_sentiment"],
        label=model,
        alpha=0.7
    )

plt.xticks(rotation=75, ha="right")
plt.ylabel("Average Sentiment (-1 → +1)")
plt.title("Cross-Model Sentiment Comparison: GPT-4o vs Perplexity sonar-pro")
plt.legend()
plt.tight_layout()
plt.savefig("analysis_model_comparison/cross_model_sentiment.png")
print("Plot saved to analysis_model_comparison/cross_model_sentiment.png")