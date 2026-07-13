"""
sentiment.py - Task 12: Sentiment Labeling
============================================
This module creates sentiment labels from the numeric rating column.

Mapping:
  Rating 1-2  ->  negative  (encoded as 0)
  Rating 3    ->  neutral   (encoded as 1)
  Rating 4-5  ->  positive  (encoded as 2)

New columns created:
  - sentiment_label   : str   ("negative", "neutral", "positive")
  - sentiment_encoded : int   (0, 1, 2)

Run standalone:
    python src/sentiment.py    (from project root)

Author : NLP Project Team
Date   : 2026-07-12
"""

import os
import sys

import pandas as pd

# ---------------------------------------------------------------------------
# Ensure src/ is importable when running as a script
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils import load_clean_data, save_dataframe, logger


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  SENTIMENT LABELING CONFIGURATION                                    ║
# ╚══════════════════════════════════════════════════════════════════════════╝

# Rating-to-sentiment mapping
SENTIMENT_MAP = {
    1.0: "negative",
    2.0: "negative",
    3.0: "neutral",
    4.0: "positive",
    5.0: "positive",
}

# Label-to-integer encoding (for ML classifiers)
LABEL_ENCODING = {
    "negative": 0,
    "neutral":  1,
    "positive": 2,
}

# Reverse mapping for display
ENCODING_LABELS = {v: k for k, v in LABEL_ENCODING.items()}


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  TASK 12 -- SENTIMENT LABELING                                       ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def label_sentiments(df: pd.DataFrame) -> pd.DataFrame:
    """
    Map the numeric `rating` column to sentiment labels and integer codes.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset with a `rating` column (values 1.0 - 5.0).

    Returns
    -------
    pd.DataFrame -- with new `sentiment_label` and `sentiment_encoded` cols.
    """
    separator = "=" * 60
    logger.info(separator)
    logger.info("  TASK 12 -- Sentiment Labeling")
    logger.info(separator)

    if "rating" not in df.columns:
        logger.error("Column 'rating' not found in DataFrame.")
        sys.exit(1)

    df = df.copy()

    # ------------------------------------------------------------------
    # Step 1: Map ratings to sentiment labels
    # ------------------------------------------------------------------
    df["sentiment_label"] = df["rating"].map(SENTIMENT_MAP)

    # Check for any unmapped ratings (e.g. NaN or unexpected values)
    unmapped = df["sentiment_label"].isnull().sum()
    if unmapped > 0:
        logger.warning(f"  {unmapped} rows have unmapped ratings -- "
                       f"filling as 'neutral'.")
        df["sentiment_label"] = df["sentiment_label"].fillna("neutral")

    # ------------------------------------------------------------------
    # Step 2: Encode labels as integers
    # ------------------------------------------------------------------
    df["sentiment_encoded"] = df["sentiment_label"].map(LABEL_ENCODING)

    # ------------------------------------------------------------------
    # Summary statistics
    # ------------------------------------------------------------------
    total = len(df)
    label_counts = df["sentiment_label"].value_counts()

    print(f"\n{separator}")
    print("  SENTIMENT LABELING RESULTS")
    print(separator)
    print(f"  Total reviews        : {total}")
    print(f"  Unmapped ratings     : {unmapped}")
    print(f"\n  Rating -> Sentiment mapping:")
    print(f"    1.0, 2.0  ->  negative  (0)")
    print(f"    3.0       ->  neutral   (1)")
    print(f"    4.0, 5.0  ->  positive  (2)")

    # Label distribution
    print(f"\n  Sentiment distribution:")
    for label in ["negative", "neutral", "positive"]:
        count = label_counts.get(label, 0)
        pct = count / total * 100
        bar = "#" * int(pct)
        code = LABEL_ENCODING[label]
        print(f"    {label:>10s} (code {code}) : {count:>4d}  "
              f"({pct:>5.1f}%)  {bar}")

    # Rating breakdown within each sentiment
    print(f"\n  Detailed rating breakdown per sentiment:")
    for label in ["negative", "neutral", "positive"]:
        subset = df[df["sentiment_label"] == label]
        rating_dist = subset["rating"].value_counts().sort_index()
        ratings_str = ", ".join(
            f"{r:.0f}-star: {c}" for r, c in rating_dist.items()
        )
        print(f"    {label:>10s} : {ratings_str}")

    # Class balance analysis
    print(f"\n  Class balance analysis:")
    majority_class = label_counts.max()
    minority_class = label_counts.min()
    imbalance_ratio = majority_class / minority_class if minority_class > 0 else float("inf")
    print(f"    Majority class      : {label_counts.idxmax()} ({majority_class})")
    print(f"    Minority class      : {label_counts.idxmin()} ({minority_class})")
    print(f"    Imbalance ratio     : {imbalance_ratio:.2f}:1")

    if imbalance_ratio > 3:
        print(f"    [NOTE] Dataset is imbalanced. Consider using stratified "
              f"sampling or class weights in classification.")

    # Show a few sample rows
    print(f"\n{separator}")
    print("  SAMPLE ROWS (first 2 per sentiment)")
    print(separator)
    for label in ["negative", "neutral", "positive"]:
        subset = df[df["sentiment_label"] == label].head(2)
        for _, row in subset.iterrows():
            review_snippet = row["clean_review_text"][:80]
            print(f"    [{label:>8s}] rating={row['rating']:.0f}  "
                  f"\"{review_snippet}...\"")

    logger.info(f"  Task 12 complete -- {total} reviews labeled "
                f"({label_counts.to_dict()}).")
    return df


# ---------------------------------------------------------------------------
# Entry point -- run Task 12 standalone
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Load the cleaned dataset (with NLP features from Tasks 4-11)
    df = load_clean_data("clean_car_reviews.csv")

    # Task 12: Sentiment Labeling
    df = label_sentiments(df)

    # Save updated dataset
    save_dataframe(df, "clean_car_reviews.csv")

    print("\n[OK]  Task 12 complete.  Sentiment labels added.\n")
