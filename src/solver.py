"""
solver.py - Connections puzzle solver using Word2Vec embeddings and constrained K-Means.

This module uses pretrained Word2Vec embeddings to represent each word as a vector,
then applies K-Means clustering with a constraint that each cluster must contain
exactly 4 words. The constrained assignment is solved optimally using the
Hungarian algorithm (linear sum assignment).
"""

import numpy as np
import gensim.downloader as api
from sklearn.cluster import KMeans
from scipy.optimize import linear_sum_assignment
from typing import List, Dict, Optional

from src.game import Game


class ConnectionsSolver:
    """Solves NYT Connections puzzles using Word2Vec embeddings and constrained K-Means.

    The solver works in three steps:
        1. Embed each of the 16 words using a pretrained Word2Vec model.
        2. Run K-Means (k=4) to find 4 cluster centers.
        3. Use the Hungarian algorithm to optimally assign words to clusters
           with the constraint that each cluster gets exactly 4 words.

    Attributes:
        model: The loaded Word2Vec model.
        model_name: Name of the gensim pretrained model used.
    """

    def __init__(self, model_name: str = "word2vec-google-news-300"):
        """Initialize the solver by loading a pretrained Word2Vec model.

        Args:
            model_name: Name of the gensim pretrained model to load.
        """
        print(f"Loading pretrained model: {model_name}...")
        self.model_name = model_name
        self.model = api.load(model_name)
        print(f"Model loaded. Vocabulary size: {len(self.model.key_to_index)}")

    def get_embedding(self, word: str) -> Optional[np.ndarray]:
        """Get the Word2Vec embedding for a single word.

        Tries the original word, then lowercase, then uppercase, then capitalized.
        Returns None if the word is not in the vocabulary.

        Args:
            word: The word to embed.

        Returns:
            The embedding vector, or None if not found.
        """
        for variant in [word, word.lower(), word.upper(), word.capitalize()]:
            if variant in self.model.key_to_index:
                return self.model[variant]
        return None

    def embed_words(self, words: List[str]) -> Optional[Dict[str, np.ndarray]]:
        """Get embeddings for a list of words.

        If any word is not found in the vocabulary, returns None to indicate
        that this puzzle should be skipped entirely.

        Args:
            words: List of words to embed.

        Returns:
            Dict mapping word -> embedding vector, or None if any word is OOV.
        """
        embeddings = {}

        for word in words:
            emb = self.get_embedding(word)
            if emb is None:
                return None
            embeddings[word] = emb

        return embeddings

    def constrained_assignment(
        self, embeddings: np.ndarray, centers: np.ndarray, group_size: int = 4
    ) -> np.ndarray:
        """Optimally assign words to clusters with exactly `group_size` per cluster.

        Uses the Hungarian algorithm on a cost matrix of distances from each word
        to each cluster center, with each cluster replicated `group_size` times
        to enforce the size constraint.

        Args:
            embeddings: Array of shape (n_words, dim) with word embeddings.
            centers: Array of shape (k, dim) with cluster centers.
            group_size: Number of words per cluster (default 4).

        Returns:
            Array of cluster labels of shape (n_words,).
        """
        distances = np.linalg.norm(
            embeddings[:, np.newaxis, :] - centers[np.newaxis, :, :], axis=2
        )

        cost_matrix = np.repeat(distances, group_size, axis=1)

        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        labels = col_ind // group_size
        return labels

    def solve(self, game: Game) -> Optional[Dict[str, List[str]]]:
        """Solve a Connections puzzle.

        Returns None if any word in the puzzle is not in the model's vocabulary,
        indicating the puzzle should be skipped.

        Args:
            game: A Game object containing the 16 words and solution.

        Returns:
            Dict mapping a cluster id (str) to its list of 4 words,
            or None if the puzzle contains OOV words.
        """
        words = game.words
        embeddings_dict = self.embed_words(words)

        if embeddings_dict is None:
            return None

        embedding_matrix = np.array([embeddings_dict[w] for w in words])

        kmeans = KMeans(n_clusters=4, n_init=10, random_state=42)
        kmeans.fit(embedding_matrix)

        labels = self.constrained_assignment(embedding_matrix, kmeans.cluster_centers_)

        groups = {}
        for word, label in zip(words, labels):
            group_key = str(label)
            if group_key not in groups:
                groups[group_key] = []
            groups[group_key].append(word)

        return groups


def evaluate_solution(predicted: Dict[str, List[str]], game: Game) -> Dict:
    """Evaluate a predicted solution against the true solution.

    A predicted group is considered correct if it exactly matches one of
    the true categories (regardless of order).

    Args:
        predicted: Dict mapping cluster id -> list of 4 words.
        game: The Game object with the true solution.

    Returns:
        Dict with evaluation metrics:
            - correct_groups: number of exactly matched groups (0-4)
            - total_groups: total groups (always 4)
            - accuracy: correct_groups / total_groups
            - details: list of dicts with per-group match info
    """
    pred_groups = [set(words) for words in predicted.values()]

    correct = 0
    details = []

    for pred_set in pred_groups:
        matched = False
        for cat in game.categories:
            if pred_set == set(cat.words):
                details.append({
                    "predicted": sorted(pred_set),
                    "matched_category": cat.name,
                    "level": cat.level,
                    "correct": True
                })
                matched = True
                correct += 1
                break
        if not matched:
            details.append({
                "predicted": sorted(pred_set),
                "matched_category": None,
                "level": None,
                "correct": False
            })

    return {
        "correct_groups": correct,
        "total_groups": 4,
        "accuracy": correct / 4,
        "details": details
    }