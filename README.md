# Solving NYT Connections with Word2Vec Embeddings and Constrained K-Means Clustering

### Angelo Amato

## Overview

This project investigates whether static word embeddings (Word2Vec) combined with constrained K-Means clustering can "play" the New York Times *Connections* puzzle, a game where 16 words must be sorted into 4 groups of 4 based on a hidden connection. The goal is to explore the strengths and limitations of purely semantic similarity as a strategy for a puzzle that is intentionally designed to exploit misdirection and non-semantic relationships.

## Methods

- **Word2Vec (Google News 300d):** Each puzzle word is embedded into a 300-dimensional vector using Google's pretrained Word2Vec model, which captures semantic similarity based on word co-occurrence in a large news corpus.
- **K-Means Clustering (k=4):** Standard K-Means is used to identify 4 cluster centers in the embedding space.
- **Hungarian Algorithm (Constrained Assignment):** Since Connections requires exactly 4 words per group, we replace K-Means' free assignment step with the Hungarian algorithm — a combinatorial optimization method that finds the minimum-cost one-to-one assignment, enforcing equal group sizes by replicating each cluster center 4 times in a 16×16 cost matrix.
- **Evaluation:** Each predicted grouping is compared against the true solution. A group is scored as correct only if all 4 words exactly match a true category.

## Key Results

- The model performed very poorly overall, with 670 of the 716 games checked being completely incorrect. In 38 of the games the solver only guessed one group correctly. In the entire dataset, only one game was solved correctly.
- While accuracies are very low across all difficulty levels, they do trend downwards as difficulty increases (from ~2.7% on the easiest category to ~1% on the hardest), which is consistent with the model performing worse on trickier categories.
- The solver had slightly higher accuracy in the first few months of the dataset, with a gradual decline over time. While this aligns with a personal intuition that puzzles have become more abstract, the overall accuracies are too low to draw definitive conclusions.
- These results demonstrate that static semantic embeddings are fundamentally misaligned with how Connections puzzles are constructed — groups are often based on non-semantic relationships (shared prefixes, wordplay, cultural references, polysemy) and are adversarially designed with semantic red herrings, which is exactly the type of trap that Word2Vec-based clustering falls into.

## How to Run

1. **Clone the repository:**

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download the Word2Vec model (first time only, ~1.7 GB):**
   ```bash
   python -c "import gensim.downloader as api; api.load('word2vec-google-news-300')"
   ```

4. **Ensure the dataset is in place:**
   - Place `Connections_Data.csv` in the `data/` folder.
   - Data can also be found at this [link](https://www.kaggle.com/datasets/eric27n/the-new-york-times-connections?resource=download) on Kaggle.

5. **Run the notebook:**
   ```bash
   cd notebooks
   jupyter notebook main_analysis.ipynb
   ```

## Project Structure

```
├── data/
│   └── Connections_Data.csv       # NYT Connections puzzle dataset
├── src/
│   ├── game.py                    # Game and Category data classes, CSV loader
│   └── solver.py                  # Word2Vec solver with constrained K-Means
├── notebooks/
│   └── main_analysis.ipynb        # Full analysis notebook
├── outputs/                       # Saved plots and figures
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.10+
- pandas
- numpy
- gensim
- scikit-learn
- scipy
- matplotlib