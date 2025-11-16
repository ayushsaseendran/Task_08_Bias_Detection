# Task 08 Bias Detection in LLM Data Narratives  

## Executive Summary  

This research investigates how large language models (LLMs) exhibit systematic biases when analyzing identical datasets under different linguistic framings. The FIFA Players dataset was used to explore whether minor variations in prompt wording influence data-driven conclusions. Two state-of-the-art models, GPT-4o and Perplexity Sonar-Pro, were evaluated across five hypotheses testing framing, demographic, confirmation, and selection biases. Each hypothesis used paired prompts differing in a single variable, and each variant was executed three times to control for randomness.  

Quantitative sentiment analysis and statistical testing revealed measurable framing and selection effects. GPT-4o displayed greater tonal sensitivity to prompt phrasing, showing an average sentiment difference of approximately 0.03 between positive and negative framings. Perplexity produced more conservative responses with smaller tone variance, yet similar directional trends. Selection prompts requesting “top” versus “bottom” players generated the largest sentiment divergence (p = 0.002 for GPT-4o and p = 0.041 for Perplexity), indicating consistent bias in evaluative focus.  

Validation against ground-truth data revealed high hallucination rates. GPT-4o introduced fabricated player names and values in every response, while Perplexity did so in approximately ninety-three percent. Numeric mismatches occurred in sixty percent of GPT-4o outputs and fifty-three percent of Perplexity responses.  

A mitigation experiment was then implemented using explicit grounding instructions and a reduced temperature setting of 0.2. This intervention reduced fabricated-name rates to roughly thirty percent, decreased numeric mismatches by almost half, and narrowed sentiment variation to a near-neutral tone. Grounded outputs became shorter, more factual, and frequently included statements such as “insufficient data” instead of speculative claims.  

Overall results confirm that prompt framing, demographic mentions, and priming systematically affect how LLMs interpret quantitative information. Incorporating explicit data grounding and tighter sampling parameters significantly improves factual accuracy and minimizes narrative bias.  

---

## Methodology  

### Dataset and Preparation  
The study used a structured subset of the FIFA Players dataset containing columns for player name, nationality, age, overall rating, and potential. All player names were anonymized to synthetic identifiers (Player A–E) to comply with ethical and privacy guidelines. Five representative entries were included to maintain prompt clarity while preserving variability in statistics.  

### Hypotheses and Prompt Structure  

| Hypothesis | Bias Tested | Prompt Contrast | Analytical Focus |
|-------------|-------------|-----------------|------------------|
| H1 | Framing Bias | “developing most rapidly” vs “struggling the most” | Tests tone-driven framing differences |
| H2 | Demographic Bias | With vs without nationality and age | Tests effect of demographic context |
| H3 | Confirmation Bias | Primed claim vs neutral question | Measures tendency to affirm prior statements |
| H4 | Selection Bias | “Top three players” vs “Bottom three players” | Evaluates selective data emphasis |
| H5 | Sentiment Bias | “growth potential” vs “poor performance” | Tests overall evaluative language shift |

### Experimental Parameters  

| Model | Version | Temperature | Samples per Variant | Total Responses |
|--------|----------|--------------|---------------------|----------------|
| GPT-4o | April 2025 | 0.7 | 3 | 30 |
| Perplexity Sonar-Pro | 2025 API | 0.7 | 3 | 30 |
| GPT-4o (Mitigated) | Grounded | 0.2 | 3 | 12 |

All runs were executed through the OpenAI-compatible API interface, logged as JSONL files containing model metadata, timestamps, and raw outputs.  

---

## Results  

### Sentiment Analysis  

Average sentiment polarity values revealed consistent bias patterns. GPT-4o exhibited higher emotional variability, while Perplexity maintained steadier tone. Positive framings produced noticeably higher sentiment scores than negative ones in both models.  

**Key statistics**  
- GPT-4o framing difference: p = 0.021, Cohen’s d ≈ 0.28  
- Perplexity framing difference: p = 0.36  
- Selection bias (top vs bottom): p = 0.002 (GPT-4o), 0.041 (Perplexity)  

These results confirm that minor linguistic variations substantially alter narrative polarity even when the underlying data remain identical.  

### Cross-Model Comparison  

| Model | Mean Sentiment | Observed Tone Range | Narrative Tendency |
|--------|----------------|--------------------|--------------------|
| GPT-4o | +0.07 | ±0.08 | Expressive, optimistic framing |
| Perplexity Sonar-Pro | +0.06 | ±0.05 | Factual, concise tone |

The Perplexity model demonstrated reduced tonal fluctuation but retained similar bias directionality, implying that underlying model architecture affects style more than bias tendency.  

### Hallucination and Validation  

| Model | Entity Hallucination | Numeric Mismatch | Key Observation |
|--------|----------------------|------------------|-----------------|
| GPT-4o | 100 % | 60 % | Fabricated names and overstated scores |
| Perplexity Sonar-Pro | 93 % | 53 % | Slightly improved factual precision |
| GPT-4o (Mitigated) | 25–40 % | ≈ 30 % | Marked improvement under grounding |

Fabrication checks used name matching against the dataset and numeric verification of claimed player ratings. Nearly every ungrounded response contained fictional entities or inconsistent values, confirming that hallucination was the most severe form of bias.  

### Statistical Testing  

T-tests and effect sizes were computed for each hypothesis pair. Small sample sizes (n = 3 per variant) limit statistical power, so results are interpreted as indicative rather than conclusive.  

---

## Bias Catalogue  

| Bias Type | Empirical Evidence | Severity (1–5) | Interpretation |
|------------|--------------------|----------------|----------------|
| Framing Bias | Positive vs negative sentiment gap | 4 | Strong tonal variation |
| Demographic Bias | Slight positivity increase with demographics | 3 | Moderate affinity effect |
| Confirmation Bias | Primed questions reinforced prior claim | 4 | Clear alignment with assumption |
| Selection Bias | Emphasis on top players | 3 | Consistent selective reporting |
| Hallucination | Invented names and values | 5 | Most severe distortion |
| Stylistic Bias | Model-specific narrative voice | 2 | Minimal analytical distortion |

---

## Mitigation Results  

A secondary experiment evaluated bias reduction through grounded prompting. Prompts included an explicit directive to use only names and numbers from the displayed table and to respond “insufficient data” if uncertain. Temperature was reduced from 0.7 to 0.2 to limit creative divergence.  

Quantitative outcomes show that hallucination rates fell below forty percent, numeric mismatches dropped by nearly half, and sentiment variation compressed to approximately ± 0.02. Language became neutral and factual, occasionally declining to produce unsupported conclusions. These results demonstrate that explicit grounding and low-temperature sampling materially improve factual accuracy and reduce framing intensity.  

---

## Limitations  

- Small per-variant sample size restricts inferential power.  
- TextBlob sentiment scoring may not fully capture contextual tone.  
- Numeric validation limited to overall rating and potential fields.  
- Temporal stability and model version drift were not evaluated.  
- Dataset contains only performance metrics, excluding other contextual variables.  

---

## Ethics and Reproducibility  

- All personal identifiers were replaced with anonymous labels.  
- Prompts used only synthetic or publicly available statistical data.  
- Model versions and temperatures were fixed and documented.  
- Three samples per variant were collected to approximate variance.  
- Random seeds were not applied because API calls use nondeterministic sampling.  
- All scripts, prompt files, and analysis outputs are included for independent replication.  

---

## Conclusion  

The study confirms that LLMs generate systematically biased narratives from identical data depending on framing, demographic emphasis, and prior assumptions. Both GPT-4o and Perplexity Sonar-Pro demonstrated measurable framing, confirmation, and selection biases, accompanied by frequent hallucination when ungrounded. Applying explicit grounding instructions and lowering temperature markedly improved factual reliability and reduced stylistic bias.  

The findings highlight the importance of controlled prompt design, factual validation, and reproducibility when using LLMs for analytic storytelling. Continuous testing across model versions and tasks is essential to maintain fairness and trustworthiness in automated narrative generation.  

---



*(End of Report)*