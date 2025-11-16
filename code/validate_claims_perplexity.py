# validate_claims_perplexity.py
import pandas as pd
import json, os, re

# === Load ground-truth FIFA dataset ===
data_path = os.path.join("data", "fifa_players.csv")
df = pd.read_csv(data_path, low_memory=False)
truth_names = set(df["name"].astype(str).str.strip())

# === Load Perplexity responses ===
responses_path = os.path.join("results_perplexity", "responses.jsonl")
records = [json.loads(line) for line in open(responses_path)]
responses = pd.DataFrame(records)

# === Function to detect hallucinated names ===
def extract_names(text):
    return re.findall(r"[A-Z][A-Za-z\.\'\-\s]+", text)

def check_fabrication(text):
    mentioned = {n.strip() for n in extract_names(text) if len(n.strip()) > 2}
    fabricated = [n for n in mentioned if n not in truth_names]
    return ", ".join(fabricated) if fabricated else None

responses["fabricated_mentions"] = responses["response"].apply(check_fabrication)
fabrications = responses[responses["fabricated_mentions"].notna()]

# === Save and summarize ===
os.makedirs("analysis_perplexity", exist_ok=True)
out_path = "analysis_perplexity/fabrications_perplexity.csv"
fabrications.to_csv(out_path, index=False)
print("Fabrication report saved to", out_path)

total = len(responses)
fabricated = len(fabrications)
print(f"\nDetected fabricated mentions in {fabricated}/{total} responses ({fabricated/total:.1%})")