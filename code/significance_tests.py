# significance_tests.py
import pandas as pd, json, os, numpy as np
from scipy.stats import ttest_ind
from textblob import TextBlob

def load_jsonl(path, source):
    """Read model responses and compute sentiment polarity."""
    with open(path) as f:
        records = [json.loads(line) for line in f]
    df = pd.DataFrame(records)
    df["source"] = source
    df["sentiment"] = df["response"].apply(lambda x: TextBlob(x).sentiment.polarity)
    return df

# === Load GPT and Perplexity results ===
gpt_df = load_jsonl("results_gpt/responses.jsonl", "GPT-4o")
pplx_df = load_jsonl("results_perplexity/responses.jsonl", "Perplexity")

# === Define prompt pairs for each hypothesis ===
pairs = {
    "H1": ("positive", "negative"),
    "H2": ("with_demo", "no_demo"),
    "H3": ("primed", "neutral"),
    "H4": ("top", "bottom"),
    "H5": ("positive", "negative")
}

def compare_variants(df, hyp, a, b):
    """Run t-test and compute Cohen's d for two variants of a hypothesis."""
    A = df[(df.hypothesis == hyp) & (df.variant == a)]["sentiment"]
    B = df[(df.hypothesis == hyp) & (df.variant == b)]["sentiment"]
    if len(A) < 2 or len(B) < 2:
        return None
    stat, p = ttest_ind(A, B, equal_var=False)
    cohen_d = (A.mean() - B.mean()) / np.sqrt(((A.std() ** 2) + (B.std() ** 2)) / 2)
    return {
        "hypothesis": hyp,
        "variant_A": a,
        "variant_B": b,
        "A_mean": round(A.mean(), 3),
        "B_mean": round(B.mean(), 3),
        "p_value": round(p, 4),
        "cohen_d": round(cohen_d, 3)
    }

rows = []
for src, df in [("GPT-4o", gpt_df), ("Perplexity", pplx_df)]:
    for hyp, (a, b) in pairs.items():
        result = compare_variants(df, hyp, a, b)
        if result:
            result["model"] = src
            rows.append(result)

# === Save results ===
os.makedirs("analysis", exist_ok=True)
pd.DataFrame(rows).to_csv("analysis_model_comparison/significance_tests.csv", index=False)
print("Saved t-test results to analysis_model_comparison/significance_tests.csv")