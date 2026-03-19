# BERT Real-Time Sentiment & Intent Detection + LDA Topic Modeling

## Social Media Crisis Detection Pipeline — Climate Change Reddit Data

---

## Objective

This notebook builds an end-to-end crisis detection pipeline that analyzes Reddit posts about climate change. Using three pre-trained BERT-based transformer models, it extracts sentiment, crisis intent, and named entities from each post to identify emerging social media crises.

---

## Dataset

The pipeline uses **The Reddit Climate Change Dataset (Posts)**, which aggregates climate-related submissions from various subreddits. For computational efficiency, a **10% random sample** was used, resulting in **62,082 posts** for analysis.

---

## Preprocessing

Before feeding text into the models, the following preprocessing steps were applied:

1. **Text Combination** — Each post's `title` and `selftext` (body) fields were merged into a single unified text column.
2. **Deleted/Removed Filtering** — Posts marked as `[deleted]` or `[removed]` were replaced with empty strings.
3. **URL Removal** — All URLs and web links were stripped from the text.
4. **Special Character Cleaning** — Non-alphanumeric characters (excluding basic punctuation) were removed.
5. **Whitespace Normalization** — Extra whitespace was collapsed into single spaces.
6. **Truncation** — All model inputs were truncated to 512 tokens to comply with BERT's maximum sequence length.

---

## Models Used

| Model | Task | Source |
|-------|------|--------|
| `nlptown/bert-base-multilingual-uncased-sentiment` | Sentiment Analysis | HuggingFace |
| `facebook/bart-large-mnli` | Zero-Shot Crisis Intent Classification | HuggingFace |
| `dslim/bert-base-NER` | Named Entity Recognition (NER) | HuggingFace |

---

## Pipeline Components

### 1. Sentiment Analysis

Each post was scored on a continuous **0–1 scale** (0 = extremely negative, 1 = positive) using a BERT model fine-tuned on product reviews for 1–5 star ratings. The star output was normalized to the 0–1 range using the formula: `score = (star_rating - 1) / 4.0`.

**Key Findings:**

- Mean sentiment score: **0.408**
- Median sentiment score: **0.250**
- The distribution is heavily skewed toward negative sentiment, with the largest cluster of posts scoring near 0.0 (over 25,000 posts). This indicates the climate change discourse on Reddit leans predominantly negative.

![Distribution of BERT Sentiment Scores](sentiment_score_distribution.png)

**Figure — Distribution of BERT Sentiment Scores (10% Sample):**
A histogram of sentiment scores across five bins reveals a bimodal pattern. The tallest bar sits at the 0.0 bin (~26,000 posts), confirming a strong negative skew. A secondary peak appears at the 0.8–1.0 range (~12,000 posts each), showing a smaller but notable cluster of positive posts. The middle bins (0.2–0.6) contain fewer posts (~5,000–7,000 each). A red dashed vertical line marks the mean at 0.41, which falls between the two peaks, pulled upward by the positive cluster.

### 2. Zero-Shot Crisis Intent Classification

Each post was classified into one of five predefined crisis categories using Facebook's BART-large-MNLI model, which requires no task-specific training data:

| Crisis Category | Posts | Percentage | Avg. Confidence |
|----------------|-------|------------|-----------------|
| Mass community concern | 34,117 | 55.0% | 0.594 |
| Environmental disaster | 19,238 | 31.0% | 0.585 |
| Regulatory violation | 3,828 | 6.2% | 0.443 |
| Health hazard | 2,815 | 4.5% | 0.561 |
| Corporate misconduct | 2,084 | 3.4% | 0.592 |

**Key Findings:**

- Over half of all posts were classified as **mass community concern**, reflecting the grassroots nature of climate discourse on Reddit.
- **Environmental disaster** was the second most common label at 31%.
- Confidence scores generally peaked around 0.4–0.6, with mass community concern and environmental disaster showing the broadest distributions.

![Crisis Intent Distribution and Confidence Scores](crisis_label_distribution.png)

**Figure — Crisis Intent Distribution (Top Label):**
A horizontal bar chart displays the number of posts per crisis category. Mass community concern dominates with ~34,000 posts, followed by environmental disaster at ~20,000. The remaining three categories — regulatory violation, health hazard, and corporate misconduct — each account for fewer than 4,000 posts, forming a long tail.

**Figure — Confidence Distribution by Crisis Label:**
An overlaid histogram shows the confidence score distributions for all five crisis labels. Mass community concern (purple) and environmental disaster (blue) have the broadest and tallest distributions, both peaking around 0.4–0.5 confidence. Regulatory violation (red) clusters at lower confidence scores (0.3–0.4), while corporate misconduct (orange) and health hazard (green) show smaller, flatter distributions spread across the 0.4–0.8 range. This suggests that the model is most decisive when classifying posts as mass community concern or environmental disaster.

### 3. Named Entity Recognition (NER)

The `dslim/bert-base-NER` model extracted four categories of entities from each post: persons, organizations, locations, and miscellaneous.

**Entity Counts:**

- Unique organizations detected: **9,532**
- Unique locations detected: **2,451**
- Unique persons detected: **4,905**

**Top Entities by Frequency:**

- **Organizations**: UN, EPA, Exxon, NASA, Congress, EU, IPCC, CNN
- **Locations**: US, Australia, China, California, Earth, UK, Paris, Canada
- **Persons**: Trump, Bernie Sanders, Obama, Greta Thunberg, Al Gore, Bill Nye, Joe Biden

![Top Named Entities by Category](named_entity_freq.png)

**Figure — Top Entities by Category (Three-Panel Bar Chart):**
Three horizontal bar charts display the most frequently mentioned entities across the dataset:

- **Top Organizations (red):** The UN leads by a wide margin (~750 mentions), followed by the EPA (~400). Exxon, NASA, Congress, EU, IPCC, and CNN each appear roughly 150–250 times, reflecting the intersection of policy, science, and media in climate discussions.
- **Top Locations (green):** The US dominates (~1,200 mentions), with Australia, China, California, Earth, UK, Paris, America, and Canada each appearing 300–700 times. The prominence of Paris likely reflects references to the Paris Climate Agreement.
- **Top Persons (blue):** Trump is the most frequently mentioned person (~2,500 mentions) — more than double the next closest, Bernie Sanders (~1,100). Obama, Greta Thunberg, Al Gore, Bill Nye, and Joe Biden each appear 100–600 times. The political skew reflects Reddit's engagement with US politics in the context of climate policy.

---

## Unified Output

Each post produces a structured BERT output record combining all three analysis streams:

```
{
    "post_id": "x2smmw",
    "sentiment_score": 0.25,
    "top_crisis_label": "environmental disaster",
    "crisis_confidence": 0.82,
    "entities_detected": {"PER": [...], "ORG": [...], "LOC": [...], "MISC": [...]}
}
```

---

## Summary

The pipeline successfully demonstrates how pre-trained transformer models can be applied to social media data for real-time crisis monitoring without any model fine-tuning. The combination of sentiment scoring, zero-shot classification, and entity extraction provides a multi-dimensional view of each post, enabling analysts to quickly identify emerging crises, track public sentiment, and pinpoint the key actors and locations involved in climate change discourse.
