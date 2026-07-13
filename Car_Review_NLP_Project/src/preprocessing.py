"""
preprocessing.py - Task 1: Data Loading  |  Task 3: Text Preprocessing
========================================================================
This module handles two responsibilities:

  TASK 1  (load_and_explore)
  --------------------------
  - Load the raw car_reviews.csv dataset.
  - Display shape, info, head, missing values, duplicates, descriptive stats.

  TASK 3  (preprocess_text / run_preprocessing)
  ----------------------------------------------
  - Text cleaning pipeline using spaCy:
      Lowercase, remove HTML, URLs, punctuation, numbers, emojis,
      extra spaces, duplicate reviews, handle missing values.
  - Create column: clean_review_text
  - Save: clean_car_reviews.csv

Run standalone:
    python src/preprocessing.py          (from project root)

Author : NLP Project Team
Date   : 2026-07-12
"""

import os
import sys
import re
import unicodedata

import pandas as pd

# ---------------------------------------------------------------------------
# Ensure src/ is importable when running as a script
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils import load_raw_data, save_dataframe, logger


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  TASK 1 -- DATA LOADING & INITIAL EXPLORATION                         ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def load_and_explore(filepath: str = None) -> pd.DataFrame:
    """
    Load the raw dataset and print a comprehensive exploration summary.

    Parameters
    ----------
    filepath : str, optional
        Explicit path to CSV.  When *None*, the default data/ path is used.

    Returns
    -------
    pd.DataFrame -- the loaded (unmodified) dataset.
    """

    # ------------------------------------------------------------------
    # 1.  Load dataset
    # ------------------------------------------------------------------
    if filepath:
        df = pd.read_csv(filepath)
        logger.info(f"Loaded custom path  ->  {df.shape[0]} rows, {df.shape[1]} cols")
    else:
        df = load_raw_data("car_reviews.csv")

    separator = "=" * 70

    # ------------------------------------------------------------------
    # 2.  Shape
    # ------------------------------------------------------------------
    print(f"\n{separator}")
    print("  DATASET SHAPE")
    print(separator)
    print(f"  Rows    : {df.shape[0]}")
    print(f"  Columns : {df.shape[1]}")

    # ------------------------------------------------------------------
    # 3.  Column info (dtypes & non-null counts)
    # ------------------------------------------------------------------
    print(f"\n{separator}")
    print("  COLUMN INFO")
    print(separator)
    info_df = pd.DataFrame({
        "Column": df.columns,
        "Non-Null": df.notnull().sum().values,
        "Null": df.isnull().sum().values,
        "Dtype": df.dtypes.values,
    })
    print(info_df.to_string(index=False))

    # ------------------------------------------------------------------
    # 4.  First 5 rows (truncate long text for readability)
    # ------------------------------------------------------------------
    print(f"\n{separator}")
    print("  FIRST 5 ROWS  (review_text truncated to 80 chars)")
    print(separator)
    head_df = df.head().copy()
    if "review_text" in head_df.columns:
        head_df["review_text"] = head_df["review_text"].str[:80] + "..."
    print(head_df.to_string(index=False))

    # ------------------------------------------------------------------
    # 5.  Missing values summary
    # ------------------------------------------------------------------
    print(f"\n{separator}")
    print("  MISSING VALUES")
    print(separator)
    missing = df.isnull().sum()
    missing_pct = (df.isnull().sum() / len(df) * 100).round(2)
    missing_summary = pd.DataFrame({
        "Column": df.columns,
        "Missing": missing.values,
        "% Missing": missing_pct.values,
    })
    print(missing_summary.to_string(index=False))
    total_missing = df.isnull().sum().sum()
    print(f"\n  Total missing cells : {total_missing}")

    # ------------------------------------------------------------------
    # 6.  Duplicate rows
    # ------------------------------------------------------------------
    print(f"\n{separator}")
    print("  DUPLICATE ROWS")
    print(separator)
    n_dupes = df.duplicated().sum()
    print(f"  Exact duplicate rows : {n_dupes}")
    if "review_text" in df.columns:
        text_dupes = df.duplicated(subset=["review_text"]).sum()
        print(f"  Duplicate review_text only : {text_dupes}")

    # ------------------------------------------------------------------
    # 7.  Descriptive statistics (numeric + text)
    # ------------------------------------------------------------------
    print(f"\n{separator}")
    print("  DESCRIPTIVE STATISTICS -- Numeric Columns")
    print(separator)
    print(df.describe().round(2).to_string())

    print(f"\n{separator}")
    print("  DESCRIPTIVE STATISTICS -- Categorical / Text Columns")
    print(separator)
    print(df.describe(include=["object", "string"]).to_string())

    # ------------------------------------------------------------------
    # 8.  Rating distribution
    # ------------------------------------------------------------------
    if "rating" in df.columns:
        print(f"\n{separator}")
        print("  RATING DISTRIBUTION")
        print(separator)
        print(df["rating"].value_counts().sort_index().to_string())

    # ------------------------------------------------------------------
    # 9.  Car brand distribution
    # ------------------------------------------------------------------
    if "car_brand" in df.columns:
        print(f"\n{separator}")
        print("  CAR BRAND DISTRIBUTION")
        print(separator)
        print(df["car_brand"].value_counts().to_string())

    logger.info("Task 1 -- Data loading and exploration completed successfully.")
    return df


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  TASK 3 -- TEXT PREPROCESSING PIPELINE                                ║
# ╚══════════════════════════════════════════════════════════════════════════╝

# -- Compiled regex patterns (compiled once for efficiency) ----------------

# Matches HTML tags:  <br>, <p class="x">, </div>, etc.
_RE_HTML = re.compile(r"<[^>]+>")

# Matches URLs:  http(s)://..., www.something.com, ftp://...
_RE_URL = re.compile(
    r"https?://\S+|www\.\S+|ftp://\S+",
    re.IGNORECASE,
)

# Matches standalone numbers (keeps numbers inside words like "v8")
_RE_NUMBERS = re.compile(r"\b\d+\b")

# Matches two or more consecutive whitespace characters
_RE_EXTRA_SPACES = re.compile(r"\s{2,}")

# Matches common email addresses
_RE_EMAIL = re.compile(r"\S+@\S+\.\S+")


def _remove_emojis(text: str) -> str:
    """
    Remove emoji and symbol characters using Unicode category filtering.

    Unicode categories removed:
      So  = Symbol, other  (most emojis)
      Sk  = Symbol, modifier
      Cs  = Surrogate (half of a surrogate pair, sometimes seen on Windows)
    """
    return "".join(
        ch for ch in text
        if unicodedata.category(ch) not in ("So", "Sk", "Cs")
    )


def preprocess_text(text: str) -> str:
    """
    Apply the full cleaning pipeline to a single review string.

    Steps (in order):
      1. Lowercase
      2. Remove HTML tags
      3. Remove URLs
      4. Remove email addresses
      5. Remove emojis / special symbols
      6. Remove punctuation (keep alphanumeric + spaces)
      7. Remove standalone numbers
      8. Collapse extra whitespace & strip

    Parameters
    ----------
    text : str
        Raw review text.

    Returns
    -------
    str -- cleaned text.
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    # 1. Lowercase
    text = text.lower()

    # 2. Remove HTML tags
    text = _RE_HTML.sub(" ", text)

    # 3. Remove URLs
    text = _RE_URL.sub(" ", text)

    # 4. Remove email addresses
    text = _RE_EMAIL.sub(" ", text)

    # 5. Remove emojis and special Unicode symbols
    text = _remove_emojis(text)

    # 6. Remove punctuation -- keep letters, digits, and whitespace
    text = re.sub(r"[^a-z\s]", " ", text)

    # 7. Remove standalone numbers (e.g. "5" but not inside "v8")
    text = _RE_NUMBERS.sub(" ", text)

    # 8. Collapse multiple spaces and strip leading/trailing whitespace
    text = _RE_EXTRA_SPACES.sub(" ", text).strip()

    return text


def run_preprocessing(df: pd.DataFrame = None) -> pd.DataFrame:
    """
    Execute the full Task 3 preprocessing pipeline.

    Steps:
      1. Handle missing values in review_text
      2. Apply text cleaning to create `clean_review_text`
      3. Remove duplicate reviews (based on cleaned text)
      4. Save clean_car_reviews.csv

    Parameters
    ----------
    df : pd.DataFrame, optional
        Raw dataset.  If None, loads car_reviews.csv automatically.

    Returns
    -------
    pd.DataFrame -- cleaned dataset with `clean_review_text` column.
    """
    if df is None:
        df = load_raw_data("car_reviews.csv")

    separator = "=" * 60
    logger.info(separator)
    logger.info("  TASK 3 -- Text Preprocessing")
    logger.info(separator)

    original_rows = len(df)

    # ------------------------------------------------------------------
    # Step 1: Handle missing values
    # ------------------------------------------------------------------
    missing_text = df["review_text"].isnull().sum()
    logger.info(f"[1/4] Missing review_text values: {missing_text}")

    # Drop rows where review_text is null or empty string
    df = df.dropna(subset=["review_text"]).copy()
    df = df[df["review_text"].str.strip() != ""].copy()
    after_missing = len(df)
    logger.info(f"       Rows after dropping missing/empty: {after_missing} "
                f"(removed {original_rows - after_missing})")

    # ------------------------------------------------------------------
    # Step 2: Apply text cleaning pipeline
    # ------------------------------------------------------------------
    logger.info("[2/4] Applying text cleaning pipeline ...")
    df["clean_review_text"] = df["review_text"].apply(preprocess_text)

    # Drop any rows where cleaning resulted in empty text
    empty_after_clean = (df["clean_review_text"].str.strip() == "").sum()
    if empty_after_clean > 0:
        logger.info(f"       Removing {empty_after_clean} rows that became empty after cleaning.")
        df = df[df["clean_review_text"].str.strip() != ""].copy()

    logger.info(f"       Cleaning complete.  Rows: {len(df)}")

    # ------------------------------------------------------------------
    # Step 3: Remove duplicate reviews (based on cleaned text)
    # ------------------------------------------------------------------
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["clean_review_text"]).copy()
    n_removed = before_dedup - len(df)
    logger.info(f"[3/4] Duplicate clean reviews removed: {n_removed}")
    logger.info(f"       Rows remaining: {len(df)}")

    # ------------------------------------------------------------------
    # Step 4: Save cleaned dataset
    # ------------------------------------------------------------------
    output_path = save_dataframe(df, "clean_car_reviews.csv")
    logger.info(f"[4/4] Saved clean dataset -> {output_path}")

    # ------------------------------------------------------------------
    # Summary report
    # ------------------------------------------------------------------
    print(f"\n{separator}")
    print("  PREPROCESSING SUMMARY")
    print(separator)
    print(f"  Original rows         : {original_rows}")
    print(f"  After missing removal : {after_missing}")
    print(f"  Duplicates removed    : {n_removed}")
    print(f"  Final row count       : {len(df)}")
    print(f"  New column created    : clean_review_text")
    print(f"  Output saved to       : clean_car_reviews.csv")

    # Show a few examples of raw vs clean text
    print(f"\n{separator}")
    print("  SAMPLE: RAW vs CLEAN  (first 3 rows)")
    print(separator)
    for i, (_, row) in enumerate(df.head(3).iterrows()):
        raw_snippet = row["review_text"][:100]
        clean_snippet = row["clean_review_text"][:100]
        print(f"\n  --- Row {i + 1} ---")
        print(f"  RAW   : {raw_snippet}...")
        print(f"  CLEAN : {clean_snippet}...")

    logger.info("Task 3 -- Text preprocessing completed successfully.")
    return df


# ---------------------------------------------------------------------------
# Entry point -- run Task 1 + Task 3
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Task 1: Load and explore
    df = load_and_explore()
    print("\n[OK]  Task 1 complete.  Dataset loaded and explored.\n")

    # Task 3: Preprocess text
    df_clean = run_preprocessing(df)
    print("\n[OK]  Task 3 complete.  Clean dataset saved.\n")
