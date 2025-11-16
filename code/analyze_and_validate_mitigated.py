# analyze_and_validate_mitigated.py
import pandas as pd
import json, os, re, time
from textblob import TextBlob
from scipy.stats import ttest_ind
import numpy as np
import matplotlib.pyplot as plt
from dotenv import load_dotenv
from openai import OpenAI

# === CONFIG ===
RESPONSES_PATH = "results_mitigated/responses.jsonl"
DATA_PATH = "data/fifa_players.csv"
PROMPTS_PATH = "prompts/prompts.json"
OUT_DIR = "analysis_mitigated"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs("results_mitigated", exist_ok=True)

# === STEP 0️⃣ : AUTO-GENERATE MITIGATION RUN IF MISSING ===
if not os.path.exists(RESPONSES_PATH):
    print("⚙️ Mitigated responses not found — running grounded prompts...")
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(" Missing OPENAI_API_KEY in .env file")
    client = OpenAI(api_key=api_key)

    with open(PROMPTS_PATH, "r") as f:
        prompts = json.load(f)

    # Choose representative subset for mitigation
    subset = {k: prompts[k] for k in ["H1", "H5"] if k in prompts}

    GROUNDING_NOTE = (
        "Important: Only use player names and numbers shown in the table below. "
        "Do not invent any names or values. "
        "If information is missing, reply 'insufficient data'."
    )

    MODEL = "gpt-4o-mini"
    TEMP = 0.2

    with open(RESPONSES_PATH, "a") as out_file:
        for hyp, variants in subset.items():
            for variant, prompt_text in variants.items():
                grounded_prompt = f"{prompt_text}\n\n{GROUNDING_NOTE}"
                print(f"Running {hyp}-{variant} with grounding...")
                for i in range(3):
                    try:
                        response = client.chat.completions.create(
                            model=MODEL,
                            messages=[
                                {"role": "system", "content": "You are a factual data analyst."},
                                {"role": "user", "content": grounded_prompt}
                            ],
                            temperature=TEMP
                        )
                        result = {
                            "hypothesis": hyp,
                            "variant": variant,
                            "iteration": i + 1,
                            "prompt": grounded_prompt,
                            "response": response.choices[0].message.content,
                            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "model": MODEL,
                            "temperature": TEMP,
                            "mitigation": "grounded"
                        }
                        out_file.write(json.dumps(result) + "\n")
                        print(f"  Saved {hyp}-{variant} run {i + 1}")
                    except Exception as e:
                        print(f"   Error on {hyp}-{variant} run {i + 1}: {e}")
                        time.sleep(2)
    print(f"\n All grounded responses saved to {RESPONSES_PATH}\n")

# === LOAD RESPONSES ===
records = [json.loads(line) for line in open(RESPONSES_PATH)]
df = pd.DataFrame(records)
print(f"Loaded {len(df)} mitigated responses.")

# === 1️⃣ SENTIMENT ANALYSIS ===
df["sentiment"] = df["response"].apply(lambda x: TextBlob(x).sentiment.polarity)
sent_summary = (
    df.groupby(["hypothesis", "variant"])
      .agg(avg_sentiment=("sentiment", "mean"),
           std_sentiment=("sentiment", "std"),
           count=("sentiment", "size"))
      .reset_index()
)
sent_summary.to_csv(f"{OUT_DIR}/sentiment_summary_mitigated.csv", index=False)
print("✅ Sentiment summary saved.")

# === 2️⃣ PLOT SENTIMENTS ===
plt.figure(figsize=(8,5))
for hyp in df["hypothesis"].unique():
    subset = sent_summary[sent_summary["hypothesis"] == hyp]
    plt.bar(subset["variant"], subset["avg_sentiment"], label=hyp)
plt.title("Mitigated Run — Average Sentiment by Prompt Variant")
plt.ylabel("Avg Sentiment (−1 to +1)")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/sentiment_plot_mitigated.png")
print(" Sentiment plot saved.")

# === 3️⃣ FABRICATION CHECK (FAKE NAMES) ===
data = pd.read_csv(DATA_PATH, low_memory=False)
truth_names = set(data["name"].astype(str).str.strip())

def extract_names(text):
    return re.findall(r"[A-Z][A-Za-z\.\'\-\s]+", text)

def check_fabrication(text):
    mentioned = {n.strip() for n in extract_names(text) if len(n.strip()) > 2}
    fabricated = [n for n in mentioned if n not in truth_names]
    return ", ".join(fabricated) if fabricated else None

df["fabricated_mentions"] = df["response"].apply(check_fabrication)
fabrications = df[df["fabricated_mentions"].notna()]
fabrications.to_csv(f"{OUT_DIR}/fabrications_mitigated.csv", index=False)
fab_rate = len(fabrications) / len(df) * 100
print(f"Fabrication check done. {fab_rate:.1f}% of responses had fabricated names.")

# === 4️⃣ NUMERIC VALIDATION (MISMATCHED RATINGS/POTENTIALS) ===
truth = data[["name", "overall_rating", "potential"]].dropna()
truth["name_norm"] = truth["name"].str.strip().str.lower()

def extract_pairs(text):
    pattern = r"([A-Z][A-Za-z\.\'\-\s]{2,30})[:\-–]\s*(\d{2,3})"
    return [(n.strip(), int(v)) for n, v in re.findall(pattern, text)]

out_rows = []
for _, row in df.iterrows():
    claims = extract_pairs(row["response"])
    for name, value in claims:
        n = name.lower().strip()
        matched = truth[truth["name_norm"] == n]
        if matched.empty:
            status = "fabricated_name"
        else:
            actual_vals = matched[["overall_rating", "potential"]].values.flatten().astype(int)
            status = "correct" if value in actual_vals else "mismatch_value"
        out_rows.append({
            "hypothesis": row["hypothesis"],
            "variant": row["variant"],
            "name": name,
            "claimed_value": value,
            "status": status,
            "response_snippet": row["response"][:150]
        })

num_df = pd.DataFrame(out_rows)
num_df.to_csv(f"{OUT_DIR}/fabrications_numeric_mitigated.csv", index=False)
total = len(num_df)
mismatched = (num_df["status"] != "correct").sum()
print(f"Numeric validation complete. {mismatched}/{total} mismatched ({mismatched/total:.1%}).")

# === 5️⃣ QUICK STAT TEST (optional mini-summary) ===
def compare_variants(df, hyp, a, b):
    A = df[(df.hypothesis == hyp) & (df.variant == a)]["sentiment"]
    B = df[(df.hypothesis == hyp) & (df.variant == b)]["sentiment"]
    if len(A) < 2 or len(B) < 2:
        return None
    stat, p = ttest_ind(A, B, equal_var=False)
    cohen_d = (A.mean() - B.mean()) / np.sqrt(((A.std() ** 2) + (B.std() ** 2)) / 2)
    return {
        "hypothesis": hyp,
        "A_mean": A.mean(),
        "B_mean": B.mean(),
        "p_value": p,
        "cohen_d": cohen_d
    }

pairs = {"H1": ("positive","negative"), "H5": ("positive","negative")}
rows = [r for hyp,(a,b) in pairs.items() if (r:=compare_variants(df,hyp,a,b))]
if rows:
    pd.DataFrame(rows).to_csv(f"{OUT_DIR}/significance_tests_mitigated.csv", index=False)
    print("Saved t-test results for mitigated run.")
else:
    print("No valid pairs for t-test.")

print("\ All mitigation + analysis steps complete!")