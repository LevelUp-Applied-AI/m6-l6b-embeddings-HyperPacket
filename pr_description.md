# Pull Request: Lab 6B Embeddings Implementation

## Summary
Implemented TF-IDF, GloVe, and DistilBERT text representation methods and built the similarity comparison matrix. Also included the three challenge tiers (Normalization, Subword Tokenization Analysis, and Retrieval Evaluation Harness) inside the `challenges/` folder.

## Task 5 Analysis

### Category Agreement
For strongly typed queries like "tech" and "sport", all three methods frequently return top-3 results from the same category. However, while they may agree on the category, they often *disagree* on the specific articles. This is because TF-IDF zeroes in on specific keyword overlap (e.g., exact player names or company titles), whereas BERT captures the broader semantic theme and GloVe averages common vocabulary, leading to different top-k rankings within the same category.

### TF-IDF vs. DistilBERT Disagreement
TF-IDF and DistilBERT commonly disagree on queries involving mixed topics (e.g., economic policy). TF-IDF often stays strictly within a category (like "business") by anchoring onto explicit financial keywords, whereas DistilBERT might pull a "politics" article that discusses similar economic themes but uses different specific vocabulary. This highlights that exact keyword overlap rigidly locks onto topics, while semantic meaning (BERT) identifies conceptual similarity even when vocabularies diverge.

### OOV Observation
* OOV Rate: **43.63%** (12,917 OOV words out of a vocabulary of 29,603).
* The missing words are primarily punctuation-attached tokens (e.g., `efficiency.`, `trapped.`), specific proper nouns, and numbers (e.g., `61.2`). 
* Because GloVe employs a naive whitespace split and "skip it" strategy, these missing words cause the GloVe embedding to ignore specific entities, quantities, and end-of-sentence words. As a result, the sentence vector becomes a generic average of basic verbs and stop-words, diminishing the representation's quality for nuanced text.

## Completion Checklist
- [x] TF-IDF implementation
- [x] GloVe parsing and vectorization
- [x] DistilBERT mean-pooling extraction
- [x] Method comparisons
- [x] Local tests passing
- [x] Challenges implemented (Tiers 1, 2, and 3) in `challenges/`
