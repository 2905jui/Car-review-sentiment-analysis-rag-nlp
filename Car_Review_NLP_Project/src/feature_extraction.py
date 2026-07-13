"""
feature_extraction.py - NLP Pipeline Tasks 4-11
=================================================
This module implements the core spaCy-based NLP feature extraction steps:

  Task 4  - Sentence Segmentation
  Task 5  - Tokenization
  Task 6  - Stopword Removal
  Task 7  - POS Tagging
  Task 8  - Lemmatization
  Task 9  - Phrase Matching
  Task 10 - Information Extraction
  Task 11 - Named Entity Recognition

Run standalone:
    python src/feature_extraction.py    (from project root)

Author : NLP Project Team
Date   : 2026-07-12
"""

import os
import sys
from typing import Optional

import pandas as pd
import spacy

# ---------------------------------------------------------------------------
# Ensure src/ is importable when running as a script
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils import load_clean_data, save_dataframe, logger

# ---------------------------------------------------------------------------
# Load spaCy model (shared across all tasks in this module)
# ---------------------------------------------------------------------------
# We load the model once at module level to avoid repeated loading.
# en_core_web_sm includes: tokenizer, tagger, parser, NER, lemmatizer.
logger.info("Loading spaCy model (en_core_web_sm) ...")
nlp = spacy.load("en_core_web_sm")
logger.info(f"spaCy model loaded  ->  pipeline components: {nlp.pipe_names}")


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  TASK 4 -- SENTENCE SEGMENTATION                                     ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def sentence_segmentation(
    df: pd.DataFrame,
    text_col: str = "review_text",
    output_col: str = "sentences",
    batch_size: int = 100,
) -> pd.DataFrame:
    """
    Split every review into individual sentences using spaCy's parser.

    NOTE: We use the *original* review_text (not clean_review_text) because
    sentence boundary detection relies on punctuation (periods, question
    marks, etc.) which was stripped during cleaning.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset with a text column to segment.
    text_col : str
        Column containing the text to segment (default: review_text).
    output_col : str
        Name of the new column to store sentence lists.
    batch_size : int
        Number of texts to process per spaCy pipe batch.

    Returns
    -------
    pd.DataFrame -- with a new `sentences` column (list of strings per row).
    """
    separator = "=" * 60
    logger.info(separator)
    logger.info("  TASK 4 -- Sentence Segmentation")
    logger.info(separator)

    # Validate input column exists
    if text_col not in df.columns:
        logger.error(f"Column '{text_col}' not found in DataFrame.")
        sys.exit(1)

    texts = df[text_col].fillna("").tolist()
    logger.info(f"  Processing {len(texts)} reviews ...")

    # ------------------------------------------------------------------
    # Use nlp.pipe() for efficient batch processing
    # ------------------------------------------------------------------
    # We disable NER and lemmatizer here since we only need the parser
    # for sentence boundary detection -- this speeds up processing.
    all_sentences = []

    for doc in nlp.pipe(texts, batch_size=batch_size,
                        disable=["ner", "lemmatizer"]):
        # Extract sentence text, strip whitespace, filter empty
        sents = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
        all_sentences.append(sents)

    df = df.copy()
    df[output_col] = all_sentences

    # ------------------------------------------------------------------
    # Add a sentence count column for easy analysis
    # ------------------------------------------------------------------
    df["sentence_count"] = df[output_col].apply(len)

    # ------------------------------------------------------------------
    # Summary statistics
    # ------------------------------------------------------------------
    total_sentences = df["sentence_count"].sum()
    avg_sentences = df["sentence_count"].mean()
    max_sentences = df["sentence_count"].max()
    min_sentences = df["sentence_count"].min()

    print(f"\n{separator}")
    print("  SENTENCE SEGMENTATION RESULTS")
    print(separator)
    print(f"  Reviews processed       : {len(df)}")
    print(f"  Total sentences found   : {total_sentences}")
    print(f"  Avg sentences/review    : {avg_sentences:.1f}")
    print(f"  Min sentences/review    : {min_sentences}")
    print(f"  Max sentences/review    : {max_sentences}")

    # Show distribution of sentence counts
    print(f"\n  Sentence count distribution:")
    bins = [(1, 3), (4, 6), (7, 10), (11, 20), (21, 50), (51, 999)]
    for lo, hi in bins:
        count = ((df["sentence_count"] >= lo) & (df["sentence_count"] <= hi)).sum()
        label = f"{lo}-{hi}" if hi < 999 else f"{lo}+"
        bar = "#" * min(count // 2, 40)
        print(f"    {label:>6s} sentences : {count:>4d}  {bar}")

    # Show example: first review split into sentences
    print(f"\n{separator}")
    print("  EXAMPLE: First review segmented into sentences")
    print(separator)
    first_sents = df[output_col].iloc[0]
    for i, sent in enumerate(first_sents[:8], 1):
        # Truncate very long sentences for display
        display = sent[:100] + "..." if len(sent) > 100 else sent
        print(f"    [{i:>2d}] {display}")
    if len(first_sents) > 8:
        print(f"    ... and {len(first_sents) - 8} more sentences")

    logger.info(f"  Task 4 complete -- {total_sentences} sentences extracted.")
    return df


# ======================================================================== #
# ║  TASK 5 -- TOKENIZATION                                             ║ #
# ======================================================================== #

def tokenize_reviews(
    df: pd.DataFrame,
    text_col: str = "clean_review_text",
    output_col: str = "tokens",
    batch_size: int = 100,
) -> pd.DataFrame:
    """
    Tokenize each review using spaCy's tokenizer.

    We tokenize the *cleaned* text (clean_review_text) so that downstream
    NLP steps (stopword removal, POS tagging, lemmatization) operate on
    a normalised input.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset containing the cleaned text column.
    text_col : str
        Column to tokenize (default: clean_review_text).
    output_col : str
        Name of the new column storing token lists.
    batch_size : int
        Batch size for nlp.pipe().

    Returns
    -------
    pd.DataFrame -- with a new `tokens` column (list[str] per row).
    """
    separator = "=" * 60
    logger.info(separator)
    logger.info("  TASK 5 -- Tokenization")
    logger.info(separator)

    # Validate input column
    if text_col not in df.columns:
        logger.error(f"Column '{text_col}' not found in DataFrame.")
        sys.exit(1)

    texts = df[text_col].fillna("").tolist()
    logger.info(f"  Tokenizing {len(texts)} reviews ...")

    # ------------------------------------------------------------------
    # Use nlp.pipe() with only the tokenizer enabled for speed.
    # spaCy's tokenizer always runs; disabling all pipeline components
    # means we only get tokenization -- very fast.
    # ------------------------------------------------------------------
    all_tokens = []

    for doc in nlp.pipe(texts, batch_size=batch_size,
                        disable=["tok2vec", "tagger", "parser",
                                 "attribute_ruler", "lemmatizer", "ner"]):
        # Extract token text; skip whitespace-only tokens
        tokens = [token.text for token in doc if token.text.strip()]
        all_tokens.append(tokens)

    df = df.copy()
    df[output_col] = all_tokens

    # ------------------------------------------------------------------
    # Add a token count column
    # ------------------------------------------------------------------
    df["token_count"] = df[output_col].apply(len)

    # ------------------------------------------------------------------
    # Compute summary statistics
    # ------------------------------------------------------------------
    total_tokens = df["token_count"].sum()
    avg_tokens = df["token_count"].mean()
    max_tokens = df["token_count"].max()
    min_tokens = df["token_count"].min()

    # Build vocabulary (unique tokens across all reviews)
    vocab = set()
    for toks in all_tokens:
        vocab.update(toks)
    vocab_size = len(vocab)

    print(f"\n{separator}")
    print("  TOKENIZATION RESULTS")
    print(separator)
    print(f"  Reviews tokenized       : {len(df)}")
    print(f"  Total tokens            : {total_tokens:,}")
    print(f"  Vocabulary size         : {vocab_size:,}")
    print(f"  Avg tokens/review       : {avg_tokens:.1f}")
    print(f"  Min tokens/review       : {min_tokens}")
    print(f"  Max tokens/review       : {max_tokens}")

    # Token count distribution
    print(f"\n  Token count distribution:")
    bins = [(1, 50), (51, 100), (101, 200), (201, 500), (501, 1000), (1001, 99999)]
    for lo, hi in bins:
        count = ((df["token_count"] >= lo) & (df["token_count"] <= hi)).sum()
        label = f"{lo}-{hi}" if hi < 99999 else f"{lo}+"
        bar = "#" * min(count // 2, 40)
        print(f"    {label:>10s} tokens : {count:>4d}  {bar}")

    # Show first review's tokens
    print(f"\n{separator}")
    print("  EXAMPLE: First review tokens (first 30)")
    print(separator)
    sample_tokens = df[output_col].iloc[0][:30]
    print(f"    {sample_tokens}")
    remaining = len(df[output_col].iloc[0]) - 30
    if remaining > 0:
        print(f"    ... and {remaining} more tokens")

    logger.info(f"  Task 5 complete -- {total_tokens:,} tokens, "
                f"vocabulary size {vocab_size:,}.")
    return df


# ======================================================================== #
# |  TASK 6 -- STOPWORD REMOVAL                                          | #
# ======================================================================== #

# Build the stopword set once from spaCy's default English stop words.
# We also add a few domain-irrelevant tokens that survive cleaning.
_STOP_WORDS = nlp.Defaults.stop_words.copy()
_STOP_WORDS.update({"s", "ve", "re", "ll", "d", "m", "t"})


def remove_stopwords(
    df: pd.DataFrame,
    token_col: str = "tokens",
    output_col: str = "filtered_tokens",
) -> pd.DataFrame:
    """
    Remove English stopwords from the token lists.

    Uses spaCy's built-in English stopword list (326 words) plus a
    handful of contraction remnants ("s", "ve", "re", etc.).

    Parameters
    ----------
    df : pd.DataFrame
        Dataset with a column of token lists.
    token_col : str
        Column containing lists of tokens (default: tokens).
    output_col : str
        Name of the new column for filtered token lists.

    Returns
    -------
    pd.DataFrame -- with a new `filtered_tokens` column.
    """
    separator = "=" * 60
    logger.info(separator)
    logger.info("  TASK 6 -- Stopword Removal")
    logger.info(separator)

    # Validate input column
    if token_col not in df.columns:
        logger.error(f"Column '{token_col}' not found. Run Task 5 first.")
        sys.exit(1)

    logger.info(f"  Stopword list size: {len(_STOP_WORDS)} words")
    logger.info(f"  Filtering {len(df)} reviews ...")

    # ------------------------------------------------------------------
    # Filter stopwords from each review's token list
    # ------------------------------------------------------------------
    def _filter(token_list):
        """Remove stopwords from a single token list."""
        if isinstance(token_list, str):
            # Handle case where column was loaded from CSV as string repr
            import ast
            token_list = ast.literal_eval(token_list)
        return [t for t in token_list if t.lower() not in _STOP_WORDS]

    df = df.copy()
    df[output_col] = df[token_col].apply(_filter)

    # ------------------------------------------------------------------
    # Compute before / after statistics
    # ------------------------------------------------------------------
    total_before = df["token_count"].sum()
    df["filtered_token_count"] = df[output_col].apply(len)
    total_after = df["filtered_token_count"].sum()
    removed = total_before - total_after
    pct_removed = (removed / total_before * 100) if total_before > 0 else 0

    # Vocabulary comparison
    vocab_before = set()
    for toks in df[token_col]:
        if isinstance(toks, str):
            import ast
            toks = ast.literal_eval(toks)
        vocab_before.update(toks)

    vocab_after = set()
    for toks in df[output_col]:
        vocab_after.update(toks)

    print(f"\n{separator}")
    print("  STOPWORD REMOVAL RESULTS")
    print(separator)
    print(f"  Stopwords in list       : {len(_STOP_WORDS)}")
    print(f"  Total tokens before     : {total_before:,}")
    print(f"  Total tokens after      : {total_after:,}")
    print(f"  Tokens removed          : {removed:,} ({pct_removed:.1f}%)")
    print(f"  Vocab before            : {len(vocab_before):,}")
    print(f"  Vocab after             : {len(vocab_after):,}")
    print(f"  Avg tokens/review before: {total_before / len(df):.1f}")
    print(f"  Avg tokens/review after : {total_after / len(df):.1f}")

    # Show top 10 removed stopwords by frequency
    from collections import Counter
    removed_counter = Counter()
    for idx, row in df.iterrows():
        orig = row[token_col]
        if isinstance(orig, str):
            import ast
            orig = ast.literal_eval(orig)
        for t in orig:
            if t.lower() in _STOP_WORDS:
                removed_counter[t] += 1
    print(f"\n  Top 10 removed stopwords:")
    for word, count in removed_counter.most_common(10):
        print(f"    {word:>12s} : {count:>5,}")

    # Show example
    print(f"\n{separator}")
    print("  EXAMPLE: First review -- filtered tokens (first 25)")
    print(separator)
    sample = df[output_col].iloc[0][:25]
    print(f"    {sample}")
    remaining = len(df[output_col].iloc[0]) - 25
    if remaining > 0:
        print(f"    ... and {remaining} more tokens")

    logger.info(f"  Task 6 complete -- removed {removed:,} stopwords "
                f"({pct_removed:.1f}%).")
    return df


# ======================================================================== #
# |  TASK 7 -- POS TAGGING                                              | #
# ======================================================================== #

def pos_tagging(
    df: pd.DataFrame,
    text_col: str = "clean_review_text",
    batch_size: int = 100,
) -> pd.DataFrame:
    """
    Perform Part-of-Speech tagging and extract words by category.

    Extracts four POS groups:
      - Nouns      (POS tag: NOUN, PROPN)
      - Verbs      (POS tag: VERB)
      - Adjectives (POS tag: ADJ)
      - Adverbs    (POS tag: ADV)

    We run the full spaCy tagger on clean_review_text (the cleaned text
    has no punctuation, so POS results are based on word context only).

    Parameters
    ----------
    df : pd.DataFrame
        Dataset with a cleaned text column.
    text_col : str
        Column to analyse (default: clean_review_text).
    batch_size : int
        Batch size for nlp.pipe().

    Returns
    -------
    pd.DataFrame -- with new columns: nouns, verbs, adjectives, adverbs.
    """
    separator = "=" * 60
    logger.info(separator)
    logger.info("  TASK 7 -- POS Tagging")
    logger.info(separator)

    if text_col not in df.columns:
        logger.error(f"Column '{text_col}' not found in DataFrame.")
        sys.exit(1)

    texts = df[text_col].fillna("").tolist()
    logger.info(f"  POS-tagging {len(texts)} reviews ...")

    # ------------------------------------------------------------------
    # Process with tagger enabled (disable NER for speed)
    # ------------------------------------------------------------------
    all_nouns, all_verbs, all_adjs, all_advs = [], [], [], []

    for doc in nlp.pipe(texts, batch_size=batch_size,
                        disable=["ner"]):
        nouns = [t.text for t in doc if t.pos_ in ("NOUN", "PROPN")]
        verbs = [t.text for t in doc if t.pos_ == "VERB"]
        adjs  = [t.text for t in doc if t.pos_ == "ADJ"]
        advs  = [t.text for t in doc if t.pos_ == "ADV"]

        all_nouns.append(nouns)
        all_verbs.append(verbs)
        all_adjs.append(adjs)
        all_advs.append(advs)

    df = df.copy()
    df["nouns"]      = all_nouns
    df["verbs"]      = all_verbs
    df["adjectives"] = all_adjs
    df["adverbs"]    = all_advs

    # ------------------------------------------------------------------
    # Aggregate statistics
    # ------------------------------------------------------------------
    from collections import Counter

    total_nouns = sum(len(n) for n in all_nouns)
    total_verbs = sum(len(v) for v in all_verbs)
    total_adjs  = sum(len(a) for a in all_adjs)
    total_advs  = sum(len(a) for a in all_advs)
    grand_total = total_nouns + total_verbs + total_adjs + total_advs

    print(f"\n{separator}")
    print("  POS TAGGING RESULTS")
    print(separator)
    print(f"  Reviews processed  : {len(df)}")
    print(f"  Total POS tokens   : {grand_total:,}")
    print(f"    Nouns            : {total_nouns:>7,}  "
          f"({total_nouns / grand_total * 100:.1f}%)")
    print(f"    Verbs            : {total_verbs:>7,}  "
          f"({total_verbs / grand_total * 100:.1f}%)")
    print(f"    Adjectives       : {total_adjs:>7,}  "
          f"({total_adjs / grand_total * 100:.1f}%)")
    print(f"    Adverbs          : {total_advs:>7,}  "
          f"({total_advs / grand_total * 100:.1f}%)")

    # Top words per category
    categories = [
        ("NOUNS",      all_nouns),
        ("VERBS",      all_verbs),
        ("ADJECTIVES", all_adjs),
        ("ADVERBS",    all_advs),
    ]
    for cat_name, cat_data in categories:
        counter = Counter()
        for lst in cat_data:
            counter.update(lst)
        print(f"\n  Top 10 {cat_name}:")
        for word, count in counter.most_common(10):
            print(f"    {word:>15s} : {count:>5,}")

    # Show example for the first review
    print(f"\n{separator}")
    print("  EXAMPLE: First review POS breakdown")
    print(separator)
    print(f"    Nouns (first 10)      : {all_nouns[0][:10]}")
    print(f"    Verbs (first 10)      : {all_verbs[0][:10]}")
    print(f"    Adjectives (first 10) : {all_adjs[0][:10]}")
    print(f"    Adverbs (first 10)    : {all_advs[0][:10]}")

    logger.info(f"  Task 7 complete -- {grand_total:,} POS tokens extracted.")
    return df


# ======================================================================== #
# |  TASK 8 -- LEMMATIZATION                                            | #
# ======================================================================== #

def lemmatize_reviews(
    df: pd.DataFrame,
    text_col: str = "clean_review_text",
    output_col: str = "lemmatized_text",
    batch_size: int = 100,
) -> pd.DataFrame:
    """
    Lemmatize each review using spaCy's lemmatizer.

    Converts every token to its dictionary base form (lemma):
      - "driving" -> "drive"
      - "better"  -> "good"
      - "cars"    -> "car"

    The result is stored as a single joined string (not a list) so it
    can be used directly by TF-IDF and other text vectorisers later.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset with a cleaned text column.
    text_col : str
        Column to lemmatize (default: clean_review_text).
    output_col : str
        Name of the new column for lemmatized text.
    batch_size : int
        Batch size for nlp.pipe().

    Returns
    -------
    pd.DataFrame -- with a new `lemmatized_text` column.
    """
    separator = "=" * 60
    logger.info(separator)
    logger.info("  TASK 8 -- Lemmatization")
    logger.info(separator)

    if text_col not in df.columns:
        logger.error(f"Column '{text_col}' not found in DataFrame.")
        sys.exit(1)

    texts = df[text_col].fillna("").tolist()
    logger.info(f"  Lemmatizing {len(texts)} reviews ...")

    # ------------------------------------------------------------------
    # Use nlp.pipe() with tagger + lemmatizer enabled.
    # The lemmatizer needs POS tags to produce correct lemmas,
    # so we keep tok2vec, tagger, attribute_ruler, and lemmatizer.
    # Parser and NER are disabled for speed.
    # ------------------------------------------------------------------
    all_lemmatized = []
    all_lemma_tokens = []

    for doc in nlp.pipe(texts, batch_size=batch_size,
                        disable=["parser", "ner"]):
        # Get lemma for each non-whitespace token
        lemmas = [token.lemma_ for token in doc if token.text.strip()]
        all_lemma_tokens.append(lemmas)
        # Join into a single string for downstream vectorisation
        all_lemmatized.append(" ".join(lemmas))

    df = df.copy()
    df[output_col] = all_lemmatized

    # ------------------------------------------------------------------
    # Compute vocabulary reduction statistics
    # ------------------------------------------------------------------
    # Original vocabulary (from clean_review_text tokens)
    vocab_original = set()
    for text in texts:
        vocab_original.update(text.split())
    orig_size = len(vocab_original)

    # Lemmatized vocabulary
    vocab_lemma = set()
    for lemmas in all_lemma_tokens:
        vocab_lemma.update(lemmas)
    lemma_size = len(vocab_lemma)

    reduction = orig_size - lemma_size
    pct_reduction = (reduction / orig_size * 100) if orig_size > 0 else 0

    # Average text length comparison
    avg_orig_len = sum(len(t) for t in texts) / len(texts)
    avg_lemma_len = sum(len(t) for t in all_lemmatized) / len(all_lemmatized)

    print(f"\n{separator}")
    print("  LEMMATIZATION RESULTS")
    print(separator)
    print(f"  Reviews processed       : {len(df)}")
    print(f"  Vocab (original)        : {orig_size:,}")
    print(f"  Vocab (lemmatized)      : {lemma_size:,}")
    print(f"  Vocab reduction         : {reduction:,} ({pct_reduction:.1f}%)")
    print(f"  Avg text length (orig)  : {avg_orig_len:.0f} chars")
    print(f"  Avg text length (lemma) : {avg_lemma_len:.0f} chars")

    # Show word-level lemmatization examples
    print(f"\n  Lemmatization examples (from corpus):")
    # Find interesting before->after pairs
    example_pairs = []
    sample_doc = nlp(texts[0][:500])  # Use first review as sample
    seen = set()
    for token in sample_doc:
        if (token.text != token.lemma_
                and token.text.strip()
                and token.text not in seen
                and len(token.text) > 2):
            example_pairs.append((token.text, token.lemma_, token.pos_))
            seen.add(token.text)
        if len(example_pairs) >= 10:
            break

    for original, lemma, pos in example_pairs:
        print(f"    {original:>18s}  ->  {lemma:<18s}  ({pos})")

    # Show before/after for the first review
    print(f"\n{separator}")
    print("  EXAMPLE: First review -- original vs lemmatized (first 120 chars)")
    print(separator)
    print(f"    ORIGINAL    : {texts[0][:120]}...")
    print(f"    LEMMATIZED  : {all_lemmatized[0][:120]}...")

    logger.info(f"  Task 8 complete -- vocab reduced from {orig_size:,} "
                f"to {lemma_size:,} ({pct_reduction:.1f}% reduction).")
    return df


# ======================================================================== #
# |  TASK 9 -- PHRASE MATCHING                                          | #
# ======================================================================== #

from spacy.matcher import Matcher

def _build_phrase_patterns() -> dict[str, list]:
    """
    Define phrase-matching patterns for car-review domain concepts.

    Each key is a category label; the value is a list of spaCy Matcher
    token patterns.  Patterns use LOWER to be case-insensitive.

    Categories:
      - fuel_efficiency
      - engine_performance
      - maintenance_cost
      - driving_experience
      - customer_service
      - safety_features
    """
    patterns = {
        # -- Fuel efficiency --
        "fuel_efficiency": [
            [{"LOWER": "fuel"}, {"LOWER": "efficiency"}],
            [{"LOWER": "fuel"}, {"LOWER": "economy"}],
            [{"LOWER": "fuel"}, {"LOWER": "consumption"}],
            [{"LOWER": "fuel"}, {"LOWER": "efficient"}],
            [{"LOWER": "gas"}, {"LOWER": "mileage"}],
            [{"LOWER": "fuel"}, {"LOWER": "mileage"}],
            [{"LOWER": "fuel"}, {"LOWER": "cost"}],
            [{"LOWER": "low"}, {"LOWER": "fuel"}],
        ],
        # -- Engine performance --
        "engine_performance": [
            [{"LOWER": "engine"}, {"LOWER": "performance"}],
            [{"LOWER": "engine"}, {"LOWER": "power"}],
            [{"LOWER": "engine"}, {"LOWER": "noise"}],
            [{"LOWER": "engine"}, {"LOWER": "sound"}],
            [{"LOWER": "turbo"}, {"LOWER": "engine"}],
            [{"LOWER": "engine"}, {"LOWER": "failure"}],
            [{"LOWER": "horsepower"}],
            [{"LOWER": "acceleration"}],
        ],
        # -- Maintenance cost --
        "maintenance_cost": [
            [{"LOWER": "maintenance"}, {"LOWER": "cost"}],
            [{"LOWER": "maintenance"}, {"LOWER": "costs"}],
            [{"LOWER": "repair"}, {"LOWER": "cost"}],
            [{"LOWER": "repair"}, {"LOWER": "costs"}],
            [{"LOWER": "running"}, {"LOWER": "cost"}],
            [{"LOWER": "running"}, {"LOWER": "costs"}],
            [{"LOWER": "service"}, {"LOWER": "cost"}],
            [{"LOWER": "service"}, {"LOWER": "costs"}],
            [{"LOWER": "cheap"}, {"LOWER": "maintenance"}],
            [{"LOWER": "expensive"}, {"LOWER": "repair"}],
        ],
        # -- Driving experience --
        "driving_experience": [
            [{"LOWER": "driving"}, {"LOWER": "experience"}],
            [{"LOWER": "driving"}, {"LOWER": "comfort"}],
            [{"LOWER": "ride"}, {"LOWER": "quality"}],
            [{"LOWER": "ride"}, {"LOWER": "comfort"}],
            [{"LOWER": "road"}, {"LOWER": "handling"}],
            [{"LOWER": "smooth"}, {"LOWER": "ride"}],
            [{"LOWER": "road"}, {"LOWER": "noise"}],
            [{"LOWER": "steering"}, {"LOWER": "feel"}],
        ],
        # -- Customer service --
        "customer_service": [
            [{"LOWER": "customer"}, {"LOWER": "service"}],
            [{"LOWER": "customer"}, {"LOWER": "support"}],
            [{"LOWER": "dealer"}, {"LOWER": "service"}],
            [{"LOWER": "after"}, {"LOWER": "sales"}, {"LOWER": "service"}],
            [{"LOWER": "warranty"}, {"LOWER": "service"}],
            [{"LOWER": "service"}, {"LOWER": "center"}],
            [{"LOWER": "service"}, {"LOWER": "centre"}],
        ],
        # -- Safety features --
        "safety_features": [
            [{"LOWER": "safety"}, {"LOWER": "features"}],
            [{"LOWER": "safety"}, {"LOWER": "rating"}],
            [{"LOWER": "safety"}, {"LOWER": "ratings"}],
            [{"LOWER": "airbag"}],
            [{"LOWER": "airbags"}],
            [{"LOWER": "abs"}, {"LOWER": "brakes"}],
            [{"LOWER": "blind"}, {"LOWER": "spot"}],
            [{"LOWER": "lane"}, {"LOWER": "assist"}],
            [{"LOWER": "cruise"}, {"LOWER": "control"}],
            [{"LOWER": "collision"}, {"LOWER": "warning"}],
        ],
    }
    return patterns


def phrase_matching(
    df: pd.DataFrame,
    text_col: str = "review_text",
    output_col: str = "matched_phrases",
    batch_size: int = 100,
) -> pd.DataFrame:
    """
    Extract domain-specific phrases from reviews using spaCy Matcher.

    Uses the *original* review_text (with punctuation) for more accurate
    multi-word matching than cleaned text.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset with a text column.
    text_col : str
        Column to search for phrases (default: review_text).
    output_col : str
        Name of the new column storing matched phrases.
    batch_size : int
        Batch size for nlp.pipe().

    Returns
    -------
    pd.DataFrame -- with new `matched_phrases` column (list of dicts).
    """
    separator = "=" * 60
    logger.info(separator)
    logger.info("  TASK 9 -- Phrase Matching")
    logger.info(separator)

    if text_col not in df.columns:
        logger.error(f"Column '{text_col}' not found in DataFrame.")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Build the Matcher with all patterns
    # ------------------------------------------------------------------
    matcher = Matcher(nlp.vocab)
    pattern_defs = _build_phrase_patterns()

    total_patterns = 0
    for category, patterns in pattern_defs.items():
        for i, pattern in enumerate(patterns):
            rule_id = f"{category}__{i}"
            matcher.add(rule_id, [pattern])
            total_patterns += 1

    logger.info(f"  Registered {total_patterns} patterns across "
                f"{len(pattern_defs)} categories.")

    texts = df[text_col].fillna("").tolist()
    logger.info(f"  Scanning {len(texts)} reviews ...")

    # ------------------------------------------------------------------
    # Run Matcher on each review
    # ------------------------------------------------------------------
    from collections import Counter

    all_matches = []
    category_counter = Counter()
    phrase_counter = Counter()
    reviews_with_matches = 0

    for doc in nlp.pipe(texts, batch_size=batch_size,
                        disable=["lemmatizer"]):
        matches = matcher(doc)
        review_phrases = []

        for match_id, start, end in matches:
            rule_name = nlp.vocab.strings[match_id]
            category = rule_name.split("__")[0]
            phrase_text = doc[start:end].text.lower()

            review_phrases.append({
                "category": category,
                "phrase": phrase_text,
            })
            category_counter[category] += 1
            phrase_counter[phrase_text] += 1

        if review_phrases:
            reviews_with_matches += 1
        all_matches.append(review_phrases)

    df = df.copy()
    df[output_col] = all_matches

    # ------------------------------------------------------------------
    # Summary statistics
    # ------------------------------------------------------------------
    total_matches = sum(len(m) for m in all_matches)
    coverage = reviews_with_matches / len(df) * 100

    print(f"\n{separator}")
    print("  PHRASE MATCHING RESULTS")
    print(separator)
    print(f"  Total patterns          : {total_patterns}")
    print(f"  Categories              : {len(pattern_defs)}")
    print(f"  Total matches found     : {total_matches:,}")
    print(f"  Reviews with matches    : {reviews_with_matches} / {len(df)} "
          f"({coverage:.1f}%)")

    # Matches per category
    print(f"\n  Matches by category:")
    for cat in sorted(pattern_defs.keys()):
        count = category_counter.get(cat, 0)
        bar = "#" * min(count, 40)
        print(f"    {cat:>22s} : {count:>4d}  {bar}")

    # Top matched phrases
    print(f"\n  Top 15 matched phrases:")
    for phrase, count in phrase_counter.most_common(15):
        print(f"    {phrase:>25s} : {count:>4d}")

    # Show example matches from first few reviews that have matches
    print(f"\n{separator}")
    print("  EXAMPLE MATCHES (first 3 reviews with hits)")
    print(separator)
    shown = 0
    for idx, row_matches in enumerate(all_matches):
        if row_matches and shown < 3:
            brand = df.iloc[idx].get("car_brand", "?")
            model = df.iloc[idx].get("car_model", "?")
            print(f"\n    Review {idx + 1} ({brand} {model}):")
            for m in row_matches[:5]:
                print(f"      [{m['category']}] \"{m['phrase']}\"")
            if len(row_matches) > 5:
                print(f"      ... and {len(row_matches) - 5} more")
            shown += 1

    logger.info(f"  Task 9 complete -- {total_matches:,} phrase matches "
                f"across {reviews_with_matches} reviews.")
    return df


# ======================================================================== #
# |  TASK 10 -- INFORMATION EXTRACTION                                  | #
# ======================================================================== #

# Car feature keyword dictionary: category -> set of trigger words
_FEATURE_KEYWORDS: dict[str, set[str]] = {
    "mileage":     {"mileage", "km", "kms", "kilometres", "kilometers",
                    "odometer", "distance", "miles"},
    "engine":      {"engine", "motor", "turbo", "cylinder", "horsepower",
                    "hp", "torque", "power", "transmission", "gearbox"},
    "comfort":     {"comfort", "comfortable", "seat", "seats", "seating",
                    "interior", "cabin", "ride", "suspension", "noise",
                    "quiet", "spacious", "legroom", "headroom"},
    "safety":      {"safety", "airbag", "airbags", "abs", "brakes",
                    "collision", "blind", "lane", "camera", "sensor",
                    "sensors", "crash", "rating"},
    "reliability": {"reliable", "reliability", "dependable", "durable",
                    "durability", "breakdown", "fault", "faults",
                    "defect", "problem", "problems", "issue", "issues",
                    "warranty", "recall"},
    "price":       {"price", "cost", "value", "money", "affordable",
                    "expensive", "cheap", "budget", "worth", "investment",
                    "resale"},
    "service":     {"service", "servicing", "dealer", "dealership",
                    "mechanic", "maintenance", "repair", "repairs",
                    "workshop", "technician"},
}

# Opinion words: adjectives and adverbs commonly expressing sentiment
_OPINION_ADJECTIVES = {
    "good", "great", "excellent", "amazing", "fantastic", "wonderful",
    "superb", "outstanding", "brilliant", "perfect", "best", "reliable",
    "comfortable", "smooth", "powerful", "efficient", "spacious",
    "affordable", "quiet", "responsive",
    "bad", "poor", "terrible", "awful", "horrible", "worst", "noisy",
    "expensive", "uncomfortable", "unreliable", "slow", "weak",
    "disappointing", "faulty", "rough", "loud", "costly", "cheap",
    "small", "tight", "average", "decent", "nice", "impressive",
    "beautiful", "ugly", "stunning", "solid", "firm", "soft",
}


def extract_features(
    df: pd.DataFrame,
    text_col: str = "review_text",
    batch_size: int = 100,
) -> pd.DataFrame:
    """
    Extract car features and feature-opinion pairs from reviews.

    Two-stage process:
      1. **Feature detection**: Identify which feature categories are
         mentioned in each review using keyword matching.
      2. **Opinion pairing**: For each feature keyword found, look for
         nearby opinion adjectives/adverbs using spaCy's dependency
         parse tree to build structured (feature, opinion) pairs.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset with a text column.
    text_col : str
        Column to extract from (default: review_text).
    batch_size : int
        Batch size for nlp.pipe().

    Returns
    -------
    pd.DataFrame -- with `extracted_features` and `feature_opinion_pairs`.
    """
    separator = "=" * 60
    logger.info(separator)
    logger.info("  TASK 10 -- Information Extraction")
    logger.info(separator)

    if text_col not in df.columns:
        logger.error(f"Column '{text_col}' not found in DataFrame.")
        sys.exit(1)

    texts = df[text_col].fillna("").tolist()
    logger.info(f"  Processing {len(texts)} reviews ...")

    from collections import Counter

    all_features = []       # list[list[str]]  -- feature categories per review
    all_pairs = []           # list[list[dict]] -- feature-opinion pairs per review
    feature_counter = Counter()
    pair_counter = Counter()

    # ------------------------------------------------------------------
    # Process each review with full spaCy pipeline
    # ------------------------------------------------------------------
    for doc in nlp.pipe(texts, batch_size=batch_size):
        review_features = set()
        review_pairs = []

        # Build a set of token lemmas for fast keyword lookup
        token_texts = {t.text.lower() for t in doc}

        # --- Stage 1: Detect feature categories ---
        for category, keywords in _FEATURE_KEYWORDS.items():
            if keywords & token_texts:
                review_features.add(category)
                feature_counter[category] += 1

        # --- Stage 2: Build feature-opinion pairs ---
        for token in doc:
            token_lower = token.text.lower()
            # Check if this token is a feature keyword
            matched_category = None
            for category, keywords in _FEATURE_KEYWORDS.items():
                if token_lower in keywords:
                    matched_category = category
                    break

            if matched_category is None:
                continue

            # Look for opinion words among children and nearby tokens
            opinions_found = set()

            # Check syntactic children (dependency parse)
            for child in token.children:
                if child.text.lower() in _OPINION_ADJECTIVES:
                    opinions_found.add(child.text.lower())

            # Check the token's head if it's a modifier
            if token.head.text.lower() in _OPINION_ADJECTIVES:
                opinions_found.add(token.head.text.lower())

            # Also check a small context window (+/- 3 tokens)
            start = max(0, token.i - 3)
            end = min(len(doc), token.i + 4)
            for nearby in doc[start:end]:
                if (nearby.text.lower() in _OPINION_ADJECTIVES
                        and nearby.i != token.i):
                    opinions_found.add(nearby.text.lower())

            for opinion in opinions_found:
                pair = {"feature": matched_category,
                        "keyword": token_lower,
                        "opinion": opinion}
                review_pairs.append(pair)
                pair_counter[(matched_category, opinion)] += 1

        all_features.append(sorted(review_features))
        all_pairs.append(review_pairs)

    df = df.copy()
    df["extracted_features"] = all_features
    df["feature_opinion_pairs"] = all_pairs

    # ------------------------------------------------------------------
    # Summary statistics
    # ------------------------------------------------------------------
    total_pairs = sum(len(p) for p in all_pairs)
    reviews_with_features = sum(1 for f in all_features if f)
    coverage = reviews_with_features / len(df) * 100

    print(f"\n{separator}")
    print("  INFORMATION EXTRACTION RESULTS")
    print(separator)
    print(f"  Reviews processed       : {len(df)}")
    print(f"  Reviews with features   : {reviews_with_features} ({coverage:.1f}%)")
    print(f"  Feature-opinion pairs   : {total_pairs:,}")

    # Feature category frequency
    print(f"\n  Feature mentions by category:")
    for cat in sorted(_FEATURE_KEYWORDS.keys()):
        count = feature_counter.get(cat, 0)
        bar = "#" * min(count // 3, 40)
        print(f"    {cat:>14s} : {count:>4d}  {bar}")

    # Top feature-opinion pairs
    print(f"\n  Top 15 feature-opinion pairs:")
    for (feat, opinion), count in pair_counter.most_common(15):
        print(f"    {feat:>12s} + {opinion:<15s} : {count:>4d}")

    # Show examples
    print(f"\n{separator}")
    print("  EXAMPLE EXTRACTIONS (first 3 reviews with pairs)")
    print(separator)
    shown = 0
    for idx, (feats, pairs) in enumerate(zip(all_features, all_pairs)):
        if pairs and shown < 3:
            brand = df.iloc[idx].get("car_brand", "?")
            model = df.iloc[idx].get("car_model", "?")
            print(f"\n    Review {idx + 1} ({brand} {model}):")
            print(f"      Features: {feats}")
            for p in pairs[:6]:
                print(f"      {p['feature']:>12s} | "
                      f"{p['keyword']:<14s} -> {p['opinion']}")
            if len(pairs) > 6:
                print(f"      ... and {len(pairs) - 6} more pairs")
            shown += 1

    logger.info(f"  Task 10 complete -- {total_pairs:,} feature-opinion pairs "
                f"from {reviews_with_features} reviews.")
    return df


# ======================================================================== #
# |  TASK 11 -- NAMED ENTITY RECOGNITION (NER)                         | #
# ======================================================================== #

def named_entity_recognition(
    df: pd.DataFrame,
    text_col: str = "review_text",
    output_col: str = "named_entities",
    batch_size: int = 100,
) -> pd.DataFrame:
    """
    Extract named entities from reviews using spaCy's NER model.

    Entity types captured (en_core_web_sm):
      ORG      - Organisations (Toyota, Mazda, Ford, etc.)
      GPE      - Geopolitical entities (countries, cities)
      DATE     - Dates and time periods
      MONEY    - Monetary values
      PRODUCT  - Products (car models, features)
      PERSON   - People names
      CARDINAL - Numerals not covered by other types
      QUANTITY - Measurements (km, litres, etc.)
      And others (LOC, EVENT, WORK_OF_ART, etc.)

    Uses the *original* review_text for richer entity recognition
    (capitalisation and punctuation aid NER accuracy).

    Parameters
    ----------
    df : pd.DataFrame
        Dataset with a text column.
    text_col : str
        Column to extract entities from (default: review_text).
    output_col : str
        Name of the new column storing entity lists.
    batch_size : int
        Batch size for nlp.pipe().

    Returns
    -------
    pd.DataFrame -- with `named_entities` column (list of dicts per row).
    """
    separator = "=" * 60
    logger.info(separator)
    logger.info("  TASK 11 -- Named Entity Recognition")
    logger.info(separator)

    if text_col not in df.columns:
        logger.error(f"Column '{text_col}' not found in DataFrame.")
        sys.exit(1)

    texts = df[text_col].fillna("").tolist()
    logger.info(f"  Extracting entities from {len(texts)} reviews ...")

    from collections import Counter

    all_entities = []
    type_counter = Counter()        # count of each entity type
    entity_counter = Counter()      # count of each (text, label) pair
    reviews_with_entities = 0

    # ------------------------------------------------------------------
    # Process with NER enabled (disable lemmatizer for speed)
    # ------------------------------------------------------------------
    for doc in nlp.pipe(texts, batch_size=batch_size,
                        disable=["lemmatizer"]):
        review_ents = []

        for ent in doc.ents:
            ent_text = ent.text.strip()
            # Skip very short or purely numeric entities
            if len(ent_text) < 2:
                continue

            entity_info = {
                "text":  ent_text,
                "label": ent.label_,
                "start": ent.start_char,
                "end":   ent.end_char,
            }
            review_ents.append(entity_info)
            type_counter[ent.label_] += 1
            entity_counter[(ent_text, ent.label_)] += 1

        if review_ents:
            reviews_with_entities += 1
        all_entities.append(review_ents)

    df = df.copy()
    df[output_col] = all_entities

    # ------------------------------------------------------------------
    # Summary statistics
    # ------------------------------------------------------------------
    total_entities = sum(len(e) for e in all_entities)
    coverage = reviews_with_entities / len(df) * 100

    print(f"\n{separator}")
    print("  NAMED ENTITY RECOGNITION RESULTS")
    print(separator)
    print(f"  Reviews processed       : {len(df)}")
    print(f"  Reviews with entities   : {reviews_with_entities} ({coverage:.1f}%)")
    print(f"  Total entities found    : {total_entities:,}")
    print(f"  Unique entity types     : {len(type_counter)}")

    # Entity type distribution
    print(f"\n  Entity type distribution:")
    for label, count in type_counter.most_common():
        bar = "#" * min(count // 5, 40)
        # Get spaCy's human-readable description
        desc = spacy.explain(label) or label
        print(f"    {label:>10s} ({desc:<30s}) : {count:>5,}  {bar}")

    # Top entities per major type
    major_types = ["ORG", "GPE", "DATE", "MONEY", "PRODUCT", "PERSON"]
    for etype in major_types:
        type_ents = [(text, cnt) for (text, lbl), cnt
                     in entity_counter.most_common()
                     if lbl == etype]
        if type_ents:
            print(f"\n  Top 8 {etype} entities:")
            for text, count in type_ents[:8]:
                # Truncate long entity text for display
                display = text[:30] + "..." if len(text) > 30 else text
                print(f"    {display:>32s} : {count:>4d}")

    # Show example entities from the first 3 reviews with entities
    print(f"\n{separator}")
    print("  EXAMPLE ENTITIES (first 3 reviews)")
    print(separator)
    shown = 0
    for idx, ents in enumerate(all_entities):
        if ents and shown < 3:
            brand = df.iloc[idx].get("car_brand", "?")
            model = df.iloc[idx].get("car_model", "?")
            print(f"\n    Review {idx + 1} ({brand} {model}):")
            for e in ents[:8]:
                print(f"      [{e['label']:>8s}]  {e['text']}")
            if len(ents) > 8:
                print(f"      ... and {len(ents) - 8} more entities")
            shown += 1

    logger.info(f"  Task 11 complete -- {total_entities:,} entities "
                f"from {reviews_with_entities} reviews.")
    return df


# ---------------------------------------------------------------------------
# Entry point -- run Tasks 4-11 standalone
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Load the cleaned dataset (produced by Task 3)
    df = load_clean_data("clean_car_reviews.csv")

    # Task 4: Sentence Segmentation
    df = sentence_segmentation(df)
    print("\n[OK]  Task 4 complete.\n")

    # Task 5: Tokenization
    df = tokenize_reviews(df)
    print("\n[OK]  Task 5 complete.\n")

    # Task 6: Stopword Removal
    df = remove_stopwords(df)
    print("\n[OK]  Task 6 complete.\n")

    # Task 7: POS Tagging
    df = pos_tagging(df)
    print("\n[OK]  Task 7 complete.\n")

    # Task 8: Lemmatization
    df = lemmatize_reviews(df)
    print("\n[OK]  Task 8 complete.\n")

    # Task 9: Phrase Matching
    df = phrase_matching(df)
    print("\n[OK]  Task 9 complete.\n")

    # Task 10: Information Extraction
    df = extract_features(df)
    print("\n[OK]  Task 10 complete.\n")

    # Task 11: Named Entity Recognition
    df = named_entity_recognition(df)
    print("\n[OK]  Task 11 complete.\n")

    # Save updated dataset
    save_dataframe(df, "clean_car_reviews.csv")
    print("[OK]  Dataset saved with all NLP columns.\n")
