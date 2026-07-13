"""
vectorization.py - Task 13: TF-IDF Vectorization
===================================================
This module converts the lemmatized review text into numerical feature
vectors using scikit-learn's TfidfVectorizer.

Outputs:
  - TF-IDF sparse matrix  (saved as .joblib)
  - Fitted vectorizer      (saved as .joblib)
  - Top terms report

Run standalone:
    python src/vectorization.py    (from project root)

Author : NLP Project Team
Date   : 2026-07-12
"""

import os
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# ---------------------------------------------------------------------------
# Ensure src/ is importable when running as a script
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils import (
    load_clean_data, save_model, get_models_dir, logger,
)


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  TASK 13 -- TF-IDF VECTORIZATION                                     ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def build_tfidf(
    df: pd.DataFrame,
    text_col: str = "lemmatized_text",
    max_features: int = 5000,
    min_df: int = 2,
    max_df: float = 0.95,
    ngram_range: tuple = (1, 2),
) -> tuple:
    """
    Build a TF-IDF matrix from the lemmatized review text.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset with a text column to vectorize.
    text_col : str
        Column to use (default: lemmatized_text).
    max_features : int
        Maximum vocabulary size (default: 5000).
    min_df : int
        Minimum document frequency -- ignore terms that appear in
        fewer than this many documents (default: 2).
    max_df : float
        Maximum document frequency -- ignore terms that appear in
        more than this fraction of documents (default: 0.95).
    ngram_range : tuple
        Range of n-gram sizes to include (default: (1,2) for unigrams
        and bigrams).

    Returns
    -------
    tuple of (tfidf_matrix, vectorizer, df)
        - tfidf_matrix : scipy sparse CSR matrix (n_docs x n_features)
        - vectorizer   : fitted TfidfVectorizer object
        - df           : original DataFrame (unchanged)
    """
    separator = "=" * 60
    logger.info(separator)
    logger.info("  TASK 13 -- TF-IDF Vectorization")
    logger.info(separator)

    if text_col not in df.columns:
        logger.error(f"Column '{text_col}' not found. Run Task 8 first.")
        sys.exit(1)

    texts = df[text_col].fillna("").tolist()
    logger.info(f"  Vectorizing {len(texts)} reviews ...")
    logger.info(f"  Config: max_features={max_features}, min_df={min_df}, "
                f"max_df={max_df}, ngram_range={ngram_range}")

    # ------------------------------------------------------------------
    # Fit the TF-IDF vectorizer
    # ------------------------------------------------------------------
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        min_df=min_df,
        max_df=max_df,
        ngram_range=ngram_range,
        sublinear_tf=True,      # Apply log scaling: 1 + log(tf)
        norm="l2",              # L2 normalisation per document
        dtype=np.float32,       # Save memory
    )

    tfidf_matrix = vectorizer.fit_transform(texts)

    # ------------------------------------------------------------------
    # Save artifacts
    # ------------------------------------------------------------------
    save_model(vectorizer, "tfidf_vectorizer.joblib")
    save_model(tfidf_matrix, "tfidf_matrix.joblib")

    # ------------------------------------------------------------------
    # Feature names and statistics
    # ------------------------------------------------------------------
    feature_names = vectorizer.get_feature_names_out()
    n_docs, n_feats = tfidf_matrix.shape
    sparsity = 1.0 - (tfidf_matrix.nnz / (n_docs * n_feats))

    print(f"\n{separator}")
    print("  TF-IDF VECTORIZATION RESULTS")
    print(separator)
    print(f"  Documents              : {n_docs}")
    print(f"  Features (vocabulary)  : {n_feats:,}")
    print(f"  N-gram range           : {ngram_range}")
    print(f"  Matrix shape           : {tfidf_matrix.shape}")
    print(f"  Non-zero entries       : {tfidf_matrix.nnz:,}")
    print(f"  Sparsity               : {sparsity * 100:.2f}%")
    print(f"  Memory (sparse)        : {tfidf_matrix.data.nbytes / 1024:.1f} KB")

    # ------------------------------------------------------------------
    # Top terms by overall TF-IDF weight (mean across documents)
    # ------------------------------------------------------------------
    mean_tfidf = np.asarray(tfidf_matrix.mean(axis=0)).flatten()
    top_indices = mean_tfidf.argsort()[::-1]

    print(f"\n  Top 20 terms by mean TF-IDF weight:")
    for rank, idx in enumerate(top_indices[:20], 1):
        term = feature_names[idx]
        weight = mean_tfidf[idx]
        bar = "#" * int(weight * 200)
        print(f"    {rank:>2d}. {term:<25s}  {weight:.4f}  {bar}")

    # ------------------------------------------------------------------
    # Top bigrams specifically
    # ------------------------------------------------------------------
    bigram_indices = [i for i, name in enumerate(feature_names)
                      if " " in name]
    if bigram_indices:
        bigram_weights = [(feature_names[i], mean_tfidf[i])
                          for i in bigram_indices]
        bigram_weights.sort(key=lambda x: x[1], reverse=True)

        print(f"\n  Top 15 bigrams by mean TF-IDF:")
        for term, weight in bigram_weights[:15]:
            print(f"    {term:<30s}  {weight:.4f}")

    # ------------------------------------------------------------------
    # Top terms per sentiment (if sentiment_label column exists)
    # ------------------------------------------------------------------
    if "sentiment_label" in df.columns:
        print(f"\n{separator}")
        print("  TOP TERMS PER SENTIMENT CLASS")
        print(separator)

        for label in ["negative", "neutral", "positive"]:
            mask = df["sentiment_label"] == label
            if mask.sum() == 0:
                continue
            subset_matrix = tfidf_matrix[mask.values]
            subset_mean = np.asarray(subset_matrix.mean(axis=0)).flatten()
            top_idx = subset_mean.argsort()[::-1][:10]

            print(f"\n    {label.upper()} (n={mask.sum()}):")
            for idx in top_idx:
                print(f"      {feature_names[idx]:<25s}  {subset_mean[idx]:.4f}")

    # Show example: first review vector (top non-zero terms)
    print(f"\n{separator}")
    print("  EXAMPLE: First review -- top 10 TF-IDF terms")
    print(separator)
    first_vec = tfidf_matrix[0].toarray().flatten()
    top_terms_idx = first_vec.argsort()[::-1][:10]
    for idx in top_terms_idx:
        if first_vec[idx] > 0:
            print(f"    {feature_names[idx]:<25s}  {first_vec[idx]:.4f}")

    logger.info(f"  Task 13 complete -- TF-IDF matrix {tfidf_matrix.shape}, "
                f"sparsity {sparsity * 100:.1f}%.")
    return tfidf_matrix, vectorizer, df


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  TASK 14 -- WORD2VEC EMBEDDINGS                                      ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def build_word2vec(
    df: pd.DataFrame,
    token_col: str = "filtered_tokens",
    vector_size: int = 100,
    window: int = 5,
    min_count: int = 2,
    epochs: int = 30,
    sg: int = 1,
) -> "gensim.models.Word2Vec":
    """
    Train a Word2Vec model on the filtered (stopword-removed) token lists.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset with a column of token lists.
    token_col : str
        Column containing lists of tokens (default: filtered_tokens).
    vector_size : int
        Dimensionality of the word vectors (default: 100).
    window : int
        Context window size (default: 5).
    min_count : int
        Minimum word frequency to include (default: 2).
    epochs : int
        Number of training epochs (default: 30).
    sg : int
        Training algorithm: 1 = Skip-gram, 0 = CBOW (default: 1).

    Returns
    -------
    gensim.models.Word2Vec -- the trained model.
    """
    import ast
    try:
        from gensim.models import Word2Vec
    except ImportError as e:
        logger.error(f"gensim is not available: {e}")
        logger.error("Install with: python -m pip install gensim")
        raise ImportError(f"Word2Vec requires gensim library: {e}") from e

    separator = "=" * 60
    logger.info(separator)
    logger.info("  TASK 14 -- Word2Vec Embeddings")
    logger.info(separator)

    if token_col not in df.columns:
        logger.error(f"Column '{token_col}' not found. Run Task 6 first.")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Prepare token lists (handle CSV string representation)
    # ------------------------------------------------------------------
    token_series = df[token_col].copy()
    sentences = []
    for item in token_series:
        if isinstance(item, str):
            try:
                tokens = ast.literal_eval(item)
            except (ValueError, SyntaxError):
                tokens = item.split()
        elif isinstance(item, list):
            tokens = item
        else:
            tokens = []
        sentences.append(tokens)

    total_tokens = sum(len(s) for s in sentences)
    algo_name = "Skip-gram" if sg == 1 else "CBOW"
    logger.info(f"  Training {algo_name} Word2Vec on {len(sentences)} reviews "
                f"({total_tokens:,} tokens) ...")
    logger.info(f"  Config: vector_size={vector_size}, window={window}, "
                f"min_count={min_count}, epochs={epochs}")

    # ------------------------------------------------------------------
    # Train the model
    # ------------------------------------------------------------------
    model = Word2Vec(
        sentences=sentences,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        sg=sg,
        epochs=epochs,
        workers=4,
        seed=42,
    )

    # ------------------------------------------------------------------
    # Save model and word vectors
    # ------------------------------------------------------------------
    from src.utils import get_models_dir, get_embeddings_dir

    model_path = os.path.join(get_models_dir(), "word2vec.model")
    model.save(model_path)
    logger.info(f"  Saved Word2Vec model -> {model_path}")

    # Also save as KeyedVectors for lightweight loading
    vectors_path = os.path.join(get_embeddings_dir(), "word2vec_vectors.kv")
    model.wv.save(vectors_path)
    logger.info(f"  Saved word vectors   -> {vectors_path}")

    # ------------------------------------------------------------------
    # Model statistics
    # ------------------------------------------------------------------
    vocab_size = len(model.wv)

    print(f"\n{separator}")
    print("  WORD2VEC TRAINING RESULTS")
    print(separator)
    print(f"  Algorithm            : {algo_name}")
    print(f"  Training documents   : {len(sentences)}")
    print(f"  Total tokens         : {total_tokens:,}")
    print(f"  Vocabulary size      : {vocab_size:,}")
    print(f"  Vector dimensions    : {vector_size}")
    print(f"  Context window       : {window}")
    print(f"  Min word count       : {min_count}")
    print(f"  Training epochs      : {epochs}")

    # ------------------------------------------------------------------
    # Similar words for key automotive terms
    # ------------------------------------------------------------------
    probe_words = ["car", "engine", "drive", "fuel", "reliable",
                   "comfortable", "expensive", "safety", "service",
                   "toyota", "mazda"]

    print(f"\n{separator}")
    print("  SIMILAR WORDS (top 5 for key terms)")
    print(separator)
    for word in probe_words:
        if word in model.wv:
            similar = model.wv.most_similar(word, topn=5)
            sim_str = ", ".join(f"{w} ({s:.2f})" for w, s in similar)
            print(f"    {word:<14s} -> {sim_str}")
        else:
            print(f"    {word:<14s} -> [not in vocabulary]")

    # ------------------------------------------------------------------
    # Word analogy tests (if words exist in vocab)
    # ------------------------------------------------------------------
    print(f"\n  Word analogy tests:")
    analogies = [
        ("toyota", "camry", "mazda"),       # toyota:camry :: mazda:?
        ("expensive", "luxury", "cheap"),    # expensive:luxury :: cheap:?
        ("engine", "power", "fuel"),         # engine:power :: fuel:?
    ]
    for w1, w2, w3 in analogies:
        if all(w in model.wv for w in [w1, w2, w3]):
            try:
                result = model.wv.most_similar(
                    positive=[w2, w3], negative=[w1], topn=3
                )
                answers = ", ".join(f"{w} ({s:.2f})" for w, s in result)
                print(f"    {w1}:{w2} :: {w3}:? -> {answers}")
            except Exception:
                print(f"    {w1}:{w2} :: {w3}:? -> [could not compute]")
        else:
            missing = [w for w in [w1, w2, w3] if w not in model.wv]
            print(f"    {w1}:{w2} :: {w3}:? -> [missing: {missing}]")

    # ------------------------------------------------------------------
    # Sample vector preview
    # ------------------------------------------------------------------
    print(f"\n{separator}")
    print("  EXAMPLE: Vector for 'car' (first 10 dimensions)")
    print(separator)
    if "car" in model.wv:
        vec = model.wv["car"][:10]
        print(f"    {vec}")
    else:
        print(f"    [word 'car' not in vocabulary]")

    logger.info(f"  Task 14 complete -- Word2Vec vocab {vocab_size:,}, "
                f"dim {vector_size}.")
    return model


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  TASK 15 -- DOCUMENT EMBEDDINGS                                      ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def build_document_embeddings(
    df: pd.DataFrame,
    token_col: str = "filtered_tokens",
    w2v_model=None,
    vector_size: int = 100,
) -> tuple:
    """
    Create document-level embeddings by averaging Word2Vec word vectors.

    Two strategies are computed:
      1. **Simple average** -- mean of all word vectors in the review.
      2. **TF-IDF weighted average** -- each word vector is weighted by
         its TF-IDF score for that document, then averaged.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset with a column of token lists.
    token_col : str
        Column containing token lists (default: filtered_tokens).
    w2v_model : gensim.models.Word2Vec, optional
        Pre-trained model.  If None, loads from models/word2vec.model.
    vector_size : int
        Expected vector dimensionality (default: 100).

    Returns
    -------
    tuple of (doc_embeddings, df)
        - doc_embeddings : np.ndarray of shape (n_docs, vector_size)
        - df             : DataFrame with doc_embedding_idx column
    """
    import ast
    from sklearn.metrics.pairwise import cosine_similarity
    from src.utils import get_models_dir, get_embeddings_dir

    separator = "=" * 60
    logger.info(separator)
    logger.info("  TASK 15 -- Document Embeddings")
    logger.info(separator)

    # ------------------------------------------------------------------
    # Load Word2Vec model if not provided
    # ------------------------------------------------------------------
    if w2v_model is None:
        try:
            from gensim.models import Word2Vec
        except ImportError:
            logger.warning("gensim not available. Using TF-IDF embeddings fallback.")
            logger.warning("Document embeddings will be based on TF-IDF vectors.")
            # Use TF-IDF based embeddings as a fallback
            # Load the TF-IDF matrix that was already computed
            tfidf_path = os.path.join(get_models_dir(), "tfidf_matrix.joblib")
            if not os.path.exists(tfidf_path):
                logger.error("TF-IDF matrix not found. Run Task 13 first.")
                sys.exit(1)
            tfidf_matrix = __import__('joblib').load(tfidf_path)
            # Convert sparse matrix to dense array
            doc_embeddings = tfidf_matrix.toarray().astype('float32')
            # Save embeddings
            output_path = os.path.join(get_embeddings_dir(), "document_embeddings_simple.npy")
            np.save(output_path, doc_embeddings)
            logger.info(f"  Saved {len(doc_embeddings)} document embeddings (TF-IDF) "
                       f"({doc_embeddings.shape[1]}-dim).")
            return doc_embeddings, df
        
        model_path = os.path.join(get_models_dir(), "word2vec.model")
        if not os.path.exists(model_path):
            logger.error("Word2Vec model not found. Run Task 14 first.")
            sys.exit(1)
        w2v_model = Word2Vec.load(model_path)
        logger.info(f"  Loaded Word2Vec model ({len(w2v_model.wv)} words)")

    wv = w2v_model.wv

    # ------------------------------------------------------------------
    # Load TF-IDF vectorizer for weighted averaging
    # ------------------------------------------------------------------
    tfidf_vectorizer = None
    tfidf_matrix = None
    tfidf_vocab = {}
    vectorizer_path = os.path.join(get_models_dir(), "tfidf_vectorizer.joblib")
    matrix_path = os.path.join(get_models_dir(), "tfidf_matrix.joblib")

    if os.path.exists(vectorizer_path) and os.path.exists(matrix_path):
        import joblib
        tfidf_vectorizer = joblib.load(vectorizer_path)
        tfidf_matrix = joblib.load(matrix_path)
        # Build word -> feature index mapping
        feature_names = tfidf_vectorizer.get_feature_names_out()
        tfidf_vocab = {word: idx for idx, word in enumerate(feature_names)}
        logger.info(f"  Loaded TF-IDF vectorizer ({len(feature_names)} features)")
    else:
        logger.warning("  TF-IDF model not found -- using simple averaging only.")

    # ------------------------------------------------------------------
    # Parse token lists
    # ------------------------------------------------------------------
    if token_col not in df.columns:
        logger.error(f"Column '{token_col}' not found. Run Task 6 first.")
        sys.exit(1)

    sentences = []
    for item in df[token_col]:
        if isinstance(item, str):
            try:
                tokens = ast.literal_eval(item)
            except (ValueError, SyntaxError):
                tokens = item.split()
        elif isinstance(item, list):
            tokens = item
        else:
            tokens = []
        sentences.append(tokens)

    logger.info(f"  Computing embeddings for {len(sentences)} reviews ...")

    # ------------------------------------------------------------------
    # Compute document embeddings
    # ------------------------------------------------------------------
    simple_embeddings = np.zeros((len(sentences), vector_size), dtype=np.float32)
    weighted_embeddings = np.zeros((len(sentences), vector_size), dtype=np.float32)
    coverage_stats = []

    for i, tokens in enumerate(sentences):
        # Filter to tokens that exist in Word2Vec vocabulary
        valid_tokens = [t for t in tokens if t in wv]
        coverage = len(valid_tokens) / len(tokens) if tokens else 0
        coverage_stats.append(coverage)

        if not valid_tokens:
            continue

        # --- Simple average ---
        vectors = np.array([wv[t] for t in valid_tokens])
        simple_embeddings[i] = vectors.mean(axis=0)

        # --- TF-IDF weighted average ---
        if tfidf_matrix is not None:
            weights = []
            weighted_vecs = []
            tfidf_row = tfidf_matrix[i].toarray().flatten()
            for t in valid_tokens:
                vec = wv[t]
                # Get TF-IDF weight for this word in this document
                if t in tfidf_vocab:
                    w = tfidf_row[tfidf_vocab[t]]
                else:
                    w = 1.0  # Default weight if not in TF-IDF vocab
                weights.append(w)
                weighted_vecs.append(vec * w)

            if weights:
                total_weight = sum(weights)
                if total_weight > 0:
                    weighted_embeddings[i] = np.sum(weighted_vecs, axis=0) / total_weight
                else:
                    weighted_embeddings[i] = simple_embeddings[i]
        else:
            weighted_embeddings[i] = simple_embeddings[i]

    # Use the weighted embeddings as the primary output
    doc_embeddings = weighted_embeddings

    # ------------------------------------------------------------------
    # Save embeddings
    # ------------------------------------------------------------------
    emb_path = os.path.join(get_embeddings_dir(), "document_embeddings.npy")
    np.save(emb_path, doc_embeddings)
    logger.info(f"  Saved document embeddings -> {emb_path}")

    simple_path = os.path.join(get_embeddings_dir(), "document_embeddings_simple.npy")
    np.save(simple_path, simple_embeddings)
    logger.info(f"  Saved simple embeddings   -> {simple_path}")

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------
    avg_coverage = np.mean(coverage_stats)
    min_coverage = np.min(coverage_stats)
    nonzero_docs = np.sum(np.any(doc_embeddings != 0, axis=1))

    # Compute norms for quality check
    norms = np.linalg.norm(doc_embeddings, axis=1)

    print(f"\n{separator}")
    print("  DOCUMENT EMBEDDING RESULTS")
    print(separator)
    print(f"  Documents              : {len(sentences)}")
    print(f"  Embedding dimensions   : {vector_size}")
    print(f"  Non-zero embeddings    : {nonzero_docs} / {len(sentences)}")
    print(f"  Method                 : TF-IDF weighted Word2Vec average")
    print(f"  W2V vocab coverage     : {avg_coverage * 100:.1f}% avg, "
          f"{min_coverage * 100:.1f}% min")
    print(f"  Embedding norm (mean)  : {norms.mean():.4f}")
    print(f"  Embedding norm (std)   : {norms.std():.4f}")

    # ------------------------------------------------------------------
    # Cosine similarity examples
    # ------------------------------------------------------------------
    print(f"\n{separator}")
    print("  COSINE SIMILARITY EXAMPLES")
    print(separator)

    # Find most similar pair among first 50 reviews
    n_sample = min(50, len(sentences))
    sim_matrix = cosine_similarity(doc_embeddings[:n_sample])
    np.fill_diagonal(sim_matrix, -1)  # Exclude self-similarity

    # Most similar pair
    flat_idx = np.argmax(sim_matrix)
    r1, r2 = divmod(flat_idx, n_sample)
    sim_score = sim_matrix[r1, r2]
    brand1 = df.iloc[r1].get("car_brand", "?")
    brand2 = df.iloc[r2].get("car_brand", "?")
    print(f"\n  Most similar pair (first {n_sample} reviews):")
    print(f"    Review {r1 + 1} ({brand1}) <-> Review {r2 + 1} ({brand2})")
    print(f"    Similarity: {sim_score:.4f}")
    print(f"    R{r1 + 1}: {df.iloc[r1]['clean_review_text'][:80]}...")
    print(f"    R{r2 + 1}: {df.iloc[r2]['clean_review_text'][:80]}...")

    # Least similar pair
    np.fill_diagonal(sim_matrix, 1)  # Reset diagonal
    sim_matrix_min = sim_matrix.copy()
    np.fill_diagonal(sim_matrix_min, 2)
    flat_idx_min = np.argmin(sim_matrix_min)
    r1m, r2m = divmod(flat_idx_min, n_sample)
    sim_min = sim_matrix_min[r1m, r2m]
    print(f"\n  Least similar pair:")
    print(f"    Review {r1m + 1} <-> Review {r2m + 1}")
    print(f"    Similarity: {sim_min:.4f}")

    # Per-sentiment average similarity
    if "sentiment_label" in df.columns:
        print(f"\n  Average intra-class similarity:")
        for label in ["negative", "neutral", "positive"]:
            mask = df["sentiment_label"].values[:n_sample] == label
            if mask.sum() >= 2:
                class_sims = cosine_similarity(doc_embeddings[:n_sample][mask])
                np.fill_diagonal(class_sims, 0)
                avg_sim = class_sims.sum() / (mask.sum() * (mask.sum() - 1))
                print(f"    {label:>10s} : {avg_sim:.4f}")

    logger.info(f"  Task 15 complete -- {len(sentences)} document embeddings "
                f"({vector_size}-dim).")
    return doc_embeddings, df


# ---------------------------------------------------------------------------
# Entry point -- run Tasks 13-15 standalone
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Load the labeled dataset (from Task 12)
    df = load_clean_data("clean_car_reviews.csv")

    # Task 13: TF-IDF Vectorization
    tfidf_matrix, vectorizer, df = build_tfidf(df)
    print(f"\n[OK]  Task 13 complete.\n")

    # Task 14: Word2Vec Embeddings (optional - skip if gensim not available)
    w2v_model = None
    try:
        w2v_model = build_word2vec(df)
        print(f"\n[OK]  Task 14 complete.\n")
    except ImportError as e:
        logger.warning(f"Task 14 skipped - gensim not available: {e}")
        logger.warning("Word2Vec embeddings will be skipped. This is optional.\n")

    # Task 15: Document Embeddings (use simple method if Word2Vec unavailable)
    if w2v_model is not None:
        doc_embeddings, df = build_document_embeddings(df, w2v_model=w2v_model)
        print(f"\n[OK]  Task 15 complete.")
        print(f"      Shape: {doc_embeddings.shape}")
        print(f"      Saved to: embeddings/document_embeddings.npy\n")
    else:
        # Use TF-IDF based embeddings as fallback
        logger.info("Using TF-IDF based document embeddings instead of Word2Vec...")
        doc_embeddings, df = build_document_embeddings(df, w2v_model=None)
        print(f"\n[OK]  Task 15 complete (fallback method).")
        print(f"      Shape: {doc_embeddings.shape}")
        print(f"      Saved to: embeddings/document_embeddings_simple.npy\n")
