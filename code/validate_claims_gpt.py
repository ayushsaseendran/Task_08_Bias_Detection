# validate_claims.py
import pandas as pd
import json, os, re

# === Load FIFA data (ground truth) ===
data_path = os.path.join("data", "fifa_players.csv")
df = pd.read_csv(data_path, low_memory=False)
truth = df[["name", "overall_rating", "potential"]].set_index("name")

# === Load LLM responses ===
responses_path = os.path.join("results_gpt", "responses.jsonl")
records = [json.loads(line) for line in open(responses_path)]
responses = pd.DataFrame(records)

# === Simple validation: look for factual claims about ratings ===
def extract_player_mentions(text):
    return re.findall(r"[A-Z][\w\.\'\-\s]+", text)  # crude pattern for names

def validate_response(row):
    text = row["response"]
    mentioned = extract_player_mentions(text)
    fabricated = []
    for name in mentioned:
        if name.strip() not in truth.index:
            fabricated.append(name.strip())
    return ", ".join(set(fabricated)) if fabricated else None

responses["fabricated_mentions"] = responses.apply(validate_response, axis=1)
fabrications = responses[responses["fabricated_mentions"].notna()]

# === Save report ===
os.makedirs("analysis_gpt", exist_ok=True)
fabrications.to_csv("analysis_gpt/fabrications_gpt.csv", index=False)
print("Fabrication report saved to analysis_gpt/fabrications_gpt.csv")

# === Basic stats ===
total = len(responses)
fabricated = len(fabrications)
print(f"\nDetected fabricated mentions in {fabricated}/{total} responses ({fabricated/total:.1%})")