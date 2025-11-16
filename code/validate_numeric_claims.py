# validate_numeric_claims.py
import pandas as pd
import json, os, re

# === Load ground truth dataset ===
data_path = os.path.join("data", "fifa_players.csv")
df = pd.read_csv(data_path, low_memory=False)

# normalize for comparison
truth = df[["name", "overall_rating", "potential"]].dropna()
truth["name_norm"] = truth["name"].str.strip().str.lower()

# === Helper to extract "Name – Number" patterns ===
def extract_pairs(text):
    """
    Extract patterns like 'Messi: 94', 'Player A - 91', etc.
    Returns a list of (name, number) tuples.
    """
    pattern = r"([A-Z][A-Za-z\.\'\-\s]{2,30})[:\-–]\s*(\d{2,3})"
    return [(n.strip(), int(v)) for n, v in re.findall(pattern, text)]

# === Check one model's responses ===
def check_numeric(path, output_csv, label):
    records = [json.loads(line) for line in open(path)]
    out_rows = []

    for r in records:
        claims = extract_pairs(r["response"])
        for name, value in claims:
            n = name.lower().strip()
            matched = truth[truth["name_norm"] == n]
            if matched.empty:
                # name itself is fabricated
                status = "fabricated_name"
            else:
                actual_values = matched[["overall_rating", "potential"]].values.flatten().astype(int)
                status = "correct" if value in actual_values else "mismatch_value"
            out_rows.append({
                "model": label,
                "hypothesis": r.get("hypothesis"),
                "variant": r.get("variant"),
                "name": name,
                "claimed_value": value,
                "status": status,
                "response_snippet": r["response"][:150]
            })

    df_out = pd.DataFrame(out_rows)
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    df_out.to_csv(output_csv, index=False)
    total = len(df_out)
    mismatches = (df_out["status"] != "correct").sum()
    print(f"{label}: {mismatches}/{total} claims mismatched ({mismatches/total:.1%})")
    return df_out

# === Run for both models ===
gpt_path = "results_gpt/responses.jsonl"
pplx_path = "results_perplexity/responses.jsonl"

check_numeric(gpt_path, "analysis_gpt/fabrications_numeric_gpt.csv", "GPT-4o")
check_numeric(pplx_path, "analysis_perplexity/fabrications_numeric_pplx.csv", "Perplexity")