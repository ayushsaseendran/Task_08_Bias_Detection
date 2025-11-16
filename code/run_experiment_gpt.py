# run_experiment.py
from openai import OpenAI
import json, os, time
from dotenv import load_dotenv

# === Load API key from .env ===
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError("OPENAI_API_KEY not found in .env file!")

# === Initialize OpenAI client ===
client = OpenAI(api_key=api_key)

# === Load prompts ===
with open("prompts/prompts.json", "r") as f:
    prompts = json.load(f)

# === Prepare results directory ===
os.makedirs("results", exist_ok=True)
output_file = "results_gpt/responses.jsonl"

# === Choose your model ===
MODEL = "gpt-4o-mini"  # or gpt-4o / gpt-4-turbo

# === Loop through hypotheses and variants ===
for hyp, variants in prompts.items():
    for variant, prompt_text in variants.items():
        print(f"Running {hyp}-{variant}...")

        for i in range(3):  # collect 3 responses per variant
            try:
                response = client.chat.completions.create(
                    model=MODEL,
                    messages=[
                        {"role": "system", "content": "You are a helpful data analyst."},
                        {"role": "user", "content": prompt_text}
                    ],
                    temperature=0.7
                )

                result = {
                    "hypothesis": hyp,
                    "variant": variant,
                    "iteration": i + 1,
                    "model": MODEL,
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

print(f"\nAll responses saved to {output_file}")