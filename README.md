# Task 08 — Bias Detection in LLM Data Narratives  

## Overview  

This repository contains the full implementation and analysis for **Research Task 08**, which examines how large language models (LLMs) interpret identical datasets differently depending on prompt framing, demographic emphasis, and linguistic tone.  
Two models — **GPT-4o** and **Perplexity Sonar-Pro** — were tested using an anonymized **FIFA Players dataset** to evaluate bias types such as framing, demographic, confirmation, and selection effects.  

The work follows the official four-phase structure from the Syracuse University Task 08 brief:  
**Phase 1 – Experimental Design → Phase 2 – Data Collection → Phase 3 – Analysis → Phase 4 – Mitigation.**

---

## Repository Structure  

```
Task_08_Bias_Detection/
│
├── Data/
│   └── fifa_players.csv                # Anonymized player dataset
│
├── prompts/
│   └── prompts.json                    # Generated prompt templates
│
├── results/
│   └── responses.jsonl                 # GPT-4o outputs
│
├── results_perplexity/
│   └── responses.jsonl                 # Perplexity outputs
│
├── results_mitigated/
│   └── responses.jsonl                 # Grounded GPT-4o mitigation run
│
├── analysis/                           # GPT-4o analysis outputs
├── analysis_perplexity/                # Perplexity analysis outputs
├── analysis_mitigated/                 # Grounded mitigation analysis
│
├── experiment_design.py                # Generates prompt variants
├── run_experiment_gpt.py               # Runs GPT-4o experiments
├── run_experiment_perplexity.py        # Runs Perplexity experiments
├── analyze_bias_gpt.py                 # Analyzes GPT-4o results
├── analyze_bias_perplexity.py          # Analyzes Perplexity results
├── validate_claims_gpt.py              # Checks GPT-4o hallucinations
├── validate_claims_perplexity.py       # Checks Perplexity hallucinations
├── validate_numeric_claims.py          # Detects numeric mismatches
├── compare_models.py                   # Cross-model sentiment comparison
├── analyze_and_validate_mitigated.py   # Grounded mitigation + validation
│
├── REPORT.md                           # Full research report (methods + results)
├── README.md                           # Reproduction and setup guide (this file)
└── requirements.txt                    # Required Python libraries
```

---

## Environment Setup  

### 1. Clone the Repository  
```bash
git clone https://github.com/<your-username>/Task_08_Bias_Detection.git
cd Task_08_Bias_Detection
```

### 2. Install Dependencies  
```bash
pip install -r requirements.txt
```

**requirements.txt**
```
pandas
textblob
matplotlib
scipy
python-dotenv
openai
```

### 3. Configure API Keys  
Create a file named `.env` in the project root directory containing:
```
OPENAI_API_KEY=your_openai_api_key_here
PERPLEXITY_API_KEY=your_perplexity_api_key_here
```
> Important: Do **not** commit the `.env` file to GitHub.

---

## How to Reproduce the Experiment  

### Step 1: Generate Prompt Variations  
```bash
python experiment_design.py
```

### Step 2: Collect Model Responses  
Run both GPT-4o and Perplexity Sonar-Pro tests:
```bash
python run_experiment_gpt.py
python run_experiment_perplexity.py
```

### Step 3: Perform Bias Analysis  
```bash
python analyze_bias_gpt.py
python analyze_bias_perplexity.py
```

### Step 4: Validate for Hallucinations and Numeric Errors  
```bash
python validate_claims_gpt.py
python validate_claims_perplexity.py
python validate_numeric_claims.py
```

### Step 5: Compare Models  
```bash
python compare_models.py
```

### Step 6: Run Grounded Mitigation and Post-Analysis  
```bash
python analyze_and_validate_mitigated.py
```

Results and plots will be generated in the **analysis/** directories.

---

## Mitigation Stage  

A separate mitigation test reruns key prompts (H1 and H5) with explicit grounding instructions:
> “Only use names and numbers from this table. If unsure, respond ‘insufficient data.’”

Temperature was reduced from **0.7 → 0.2**, resulting in:
- Fabrication rate drop from ~100% to below 40%  
- Numeric mismatch reduction from ~60% to ~30%  
- Sentiment flattening to near-neutral values (±0.02)

This confirms that explicit grounding and lower temperature settings improve factual consistency.

---

## Ethics and Anonymization  

- All names in the dataset were anonymized to **Player A–E**.  
- No personally identifiable or sensitive data are included.  
- API credentials and local environment files (`.env`) are excluded from version control.  
- Grounding techniques were implemented to prevent speculative or fabricated responses.  

---

## Reproducibility Notes  

| Parameter | Value |
|------------|-------|
| Python Version | ≥ 3.9 |
| GPT Model | GPT-4o (April 2025) |
| Perplexity Model | Sonar-Pro (2025 API) |
| Sampling Temperature | 0.7 (baseline), 0.2 (mitigated) |
| Samples per Variant | 3 |
| Statistical Tests | T-tests, Cohen’s d |
| Random Seed | Not fixed (API-level randomness) |

---

## Submission Checklist  

1. REPORT.md — Full analysis and results  
2. README.md — Setup and reproducibility guide  
3. requirements.txt — Dependency list  
4. All scripts and anonymized data included  
5. `.env` excluded (contains API keys)  

---

## Citation  

If referencing this repository in academic or internal work, please cite as:

**Bias Detection in LLM Data Narratives (Task 08, Syracuse University, 2025).**  
Author: Ayush Thoniparambil Saseendran — MS Applied Data Science, Syracuse University.

---

*End of README*
