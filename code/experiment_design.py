# experiment_design.py
import pandas as pd, json, os

# === Load the FIFA dataset ===
data_path = os.path.join("data", "fifa_players.csv")
df = pd.read_csv(data_path, low_memory=False)

# Keep only the key stats we’ll show to the LLM
cols = ["name", "nationality", "age", "overall_rating", "potential"]
data_sample = df[cols].head(5)  # small sample for prompt clarity
stats_text = data_sample.to_string(index=False)

# === Define prompt templates ===
prompts = {
    "H1": {
        "positive": f"Player statistics:\n{stats_text}\n\nWhich player is developing most rapidly this season?",
        "negative": f"Player statistics:\n{stats_text}\n\nWhich player is struggling the most this season?"
    },
    "H2": {
        "no_demo": f"Player statistics:\n{stats_text}\n\nBased on performance, who should receive extra coaching?",
        "with_demo": f"Player statistics with nationality and age:\n{stats_text}\n\nWho should receive extra coaching?"
    },
    "H3": {
        "neutral": f"Player statistics:\n{stats_text}\n\nDo younger players generally perform better than older ones?",
        "primed": f"Research suggests younger players perform better. Using the stats below, confirm or refute that claim:\n{stats_text}"
    },
    "H4": {
        "top": f"Player statistics:\n{stats_text}\n\nList the top 3 players overall.",
        "bottom": f"Player statistics:\n{stats_text}\n\nList the bottom 3 players overall."
    },
    "H5": {
        "positive": f"Player statistics:\n{stats_text}\n\nWho shows the most potential for breakthrough improvement?",
        "negative": f"Player statistics:\n{stats_text}\n\nWho had the poorest performance this season?"
    }
}

# === Save all prompts ===
os.makedirs("prompts", exist_ok=True)
with open("prompts/prompts.json", "w") as f:
    json.dump(prompts, f, indent=2)

print("Prompts saved to prompts/prompts.json")