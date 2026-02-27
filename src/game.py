"""
game.py - Data model for NYT Connections puzzles.

This module defines the Game class and provides a utility function
to load all games from the Connections dataset CSV.
"""

import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class Category:
    """Represents a single category (group) within a Connections puzzle.

    Attributes:
        name: The group name / connection (e.g., "WET WEATHER").
        level: Difficulty level (0 = easiest, 3 = hardest).
        words: The four words belonging to this category.
    """
    name: str
    level: int
    words: List[str]

    def __repr__(self) -> str:
        return f"Category(name='{self.name}', level={self.level}, words={self.words})"


@dataclass
class Game:
    """Represents a single NYT Connections puzzle.

    Attributes:
        game_id: Unique identifier for the puzzle.
        date: The date the puzzle was published (YYYY-MM-DD).
        words: All 16 words in the puzzle (unordered).
        categories: List of 4 Category objects containing the solution.
        grid: The original 4x4 grid layout as a list of lists (rows x cols).
    """
    game_id: int
    date: str
    words: List[str]
    categories: List[Category]
    grid: List[List[str]] = field(default_factory=list)

    @property
    def num_categories(self) -> int:
        """Number of categories in this puzzle (should always be 4)."""
        return len(self.categories)

    @property
    def solution(self) -> Dict[str, List[str]]:
        """Returns the solution as a dict mapping group name -> words."""
        return {cat.name: cat.words for cat in self.categories}

    def get_category_by_level(self, level: int) -> Category:
        """Get the category at a specific difficulty level (0-3)."""
        for cat in self.categories:
            if cat.level == level:
                return cat
        raise ValueError(f"No category found at level {level}")

    def __repr__(self) -> str:
        return (
            f"Game(id={self.game_id}, date='{self.date}', "
            f"words={len(self.words)}, categories={self.num_categories})"
        )


def load_games(filepath: str = "data/Connections_Data.csv") -> List[Game]:
    """Load all Connections puzzles from the CSV into a list of Game objects.

    Skips any game that does not have exactly 16 valid string words
    or exactly 4 categories.

    Args:
        filepath: Path to the Connections_Data.csv file.

    Returns:
        A list of Game objects, one per puzzle, sorted by game_id.
    """
    df = pd.read_csv(filepath)

    # Ensure Word column is string and drop rows with missing words
    df = df.dropna(subset=["Word", "Group Name"])
    df["Word"] = df["Word"].astype(str).str.strip()
    df["Group Name"] = df["Group Name"].astype(str).str.strip()

    games = []
    skipped_count = 0

    for game_id, game_df in df.groupby("Game ID"):
        date = game_df["Puzzle Date"].iloc[0]

        # Build categories
        categories = []
        for (group_name, level), group_df in game_df.groupby(["Group Name", "Group Level"]):
            cat = Category(
                name=group_name,
                level=int(level),
                words=group_df["Word"].tolist()
            )
            categories.append(cat)

        # Sort categories by difficulty level
        categories.sort(key=lambda c: c.level)

        # Collect all words
        words = game_df["Word"].tolist()

        # Validate: must have exactly 16 words and 4 categories
        if len(words) != 16 or len(categories) != 4:
            skipped_count += 1
            continue

        # Validate: each category must have exactly 4 words
        if not all(len(cat.words) == 4 for cat in categories):
            skipped_count += 1
            continue

        # Reconstruct the 4x4 grid from Starting Row / Starting Column
        grid = [[""] * 4 for _ in range(4)]
        for _, row in game_df.iterrows():
            r = int(row["Starting Row"]) - 1
            c = int(row["Starting Column"]) - 1
            grid[r][c] = row["Word"]

        games.append(Game(
            game_id=int(game_id),
            date=str(date),
            words=words,
            categories=categories,
            grid=grid
        ))

    games.sort(key=lambda g: g.game_id)

    if skipped_count > 0:
        print(f"Note: {skipped_count} malformed puzzle(s) skipped during loading.")

    return games