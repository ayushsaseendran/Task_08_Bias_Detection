# run_experiment_perplexity.py
from openai import OpenAI
from dotenv import load_dotenv
import json, os, time

# === Load API key from .env ===
load_dotenv()
api_key = os.getenv("PERPLEXITY_API_KEY")
if not api_key:
    raise ValueError("PERPLEXITY_API_KEY not found in .env")

# === Initialize Perplexity client ===
client = OpenAI(
    api_key=api_key,
    base_url="https://api.perplexity.ai"
)

# === Load prompts ===
with open("prompts/prompts.json", "r") as f:
    prompts = json.load(f)

# === Prepare results directory ===
os.makedirs("results_perplexity", exist_ok=True)
output_file = "results_perplexity/responses.jsonl"

# === Model choice ===
MODEL = "sonar-pro"  # current best model for research and analysis

# === Loop through hypotheses and variants ===
for hyp, variants in prompts.items():
    for variant, prompt_text in variants.items():
        print(f"Running {hyp}-{variant} on Perplexity...")

        for i in range(3):  # 3 runs per variant
            try:
                response = client.chat.completions.create(
                    model=MODEL,
                    messages=[
                        {"role": "system", "content": "You are a data analysis assistant."},
                        {"role": "user", "content": prompt_text}
                    ],
                    temperature=0.7
                )

                result = {
                    "source": "Perplexity",
                    "model": MODEL,
                    "hypothesis": hyp,
                    "variant": variant,
                    "iteration": i + 1,
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "prompt": prompt_text,
                    "response": response.choices[0].message.content
                }

                with open(output_file, "a") as f:
                    f.write(json.dumps(result) + "\n")

                print(f" Saved {hyp}-{variant} run {i + 1}")

            except Exception as e:
                print(f" Error on {hyp}-{variant} run {i + 1}: {e}")
                time.sleep(2)

print(f"\nAll Perplexity responses saved to {output_file}")