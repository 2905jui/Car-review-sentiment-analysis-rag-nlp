"""
retrieval.py - Task 17: Retrieval System
==========================================
This module implements a retrieval system that finds the most relevant
car reviews for a given query using multiple strategies:

  1. TF-IDF cosine similarity  (sparse, keyword-based)
  2. Word2Vec document embedding similarity  (dense, semantic)
  3. Hybrid retrieval  (combined TF-IDF + embedding scores)

This module is the foundation for the RAG pipeline (Task 18).

Run standalone:
    python src/retrieval.py    (from project root)

Author : NLP Project Team
Date   : 2026-07-13
"""

import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# Ensure src/ is importable when running as a script
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils import (
    load_clean_data, get_models_dir, get_embeddings_dir, logger,
)


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  RETRIEVAL ENGINE                                                    ║
# ╚══════════════════════════════════════════════════════════════════════════╝

class ReviewRetriever:
    """
    Multi-strategy retrieval engine for car reviews.

    Supports:
      - TF-IDF based retrieval  (keyword matching)
      - Embedding based retrieval  (semantic similarity)
      - Hybrid retrieval  (weighted combination)

    Usage
    -----
    >>> retriever = ReviewRetriever(df)
    >>> results = retriever.search("fuel efficient SUV", top_k=5)
    """

    def __init__(self, df: pd.DataFrame, load_models: bool = True):
        """
        Initialise the retriever with the review dataset.

        Parameters
        ----------
        df : pd.DataFrame
            The full review dataset (with all NLP columns).
        load_models : bool
            If True, automatically load TF-IDF and embedding models.
        """
        self.df = df.copy()
        self.tfidf_vectorizer = None
        self.tfidf_matrix = None
        self.doc_embeddings = None
        self.w2v_model = None

        if load_models:
            self._load_models()

    def _load_models(self):
        """Load saved TF-IDF and embedding models from disk."""
        import joblib

        # --- TF-IDF ---
        vec_path = os.path.join(get_models_dir(), "tfidf_vectorizer.joblib")
        mat_path = os.path.join(get_models_dir(), "tfidf_matrix.joblib")
        if os.path.exists(vec_path) and os.path.exists(mat_path):
            self.tfidf_vectorizer = joblib.load(vec_path)
            self.tfidf_matrix = joblib.load(mat_path)
            logger.info(f"  Loaded TF-IDF ({self.tfidf_matrix.shape})")
        else:
            logger.warning("  TF-IDF models not found.")

        # --- Document embeddings ---
        emb_path = os.path.join(get_embeddings_dir(), "document_embeddings.npy")
        if os.path.exists(emb_path):
            self.doc_embeddings = np.load(emb_path)
            logger.info(f"  Loaded doc embeddings ({self.doc_embeddings.shape})")
        else:
            # Try fallback path
            emb_fallback = os.path.join(get_embeddings_dir(), "document_embeddings_simple.npy")
            if os.path.exists(emb_fallback):
                self.doc_embeddings = np.load(emb_fallback)
                logger.info(f"  Loaded doc embeddings fallback ({self.doc_embeddings.shape})")
            else:
                logger.warning("  Document embeddings not found.")

        # --- Word2Vec (for query embedding) ---
        try:
            from gensim.models import Word2Vec
            w2v_path = os.path.join(get_models_dir(), "word2vec.model")
            if os.path.exists(w2v_path):
                self.w2v_model = Word2Vec.load(w2v_path)
                logger.info(f"  Loaded Word2Vec ({len(self.w2v_model.wv)} words)")
            else:
                logger.warning("  Word2Vec model not found.")
        except ImportError:
            logger.warning("  gensim not available - Word2Vec embedding disabled.")
            self.w2v_model = None

    # ------------------------------------------------------------------
    # Query preprocessing
    # ------------------------------------------------------------------
    def _preprocess_query(self, query: str) -> str:
        """Basic query preprocessing: lowercase, strip."""
        return query.lower().strip()

    def _query_to_tfidf(self, query: str):
        """Transform a query string into a TF-IDF vector."""
        if self.tfidf_vectorizer is None:
            return None
        query_clean = self._preprocess_query(query)
        return self.tfidf_vectorizer.transform([query_clean])

    def _query_to_embedding(self, query: str) -> np.ndarray:
        """
        Transform a query string into a document embedding using Word2Vec.
        Averages the word vectors for words in the query.
        """
        if self.w2v_model is None:
            return None

        query_clean = self._preprocess_query(query)
        tokens = query_clean.split()
        wv = self.w2v_model.wv
        valid = [t for t in tokens if t in wv]

        if not valid:
            return np.zeros(self.w2v_model.vector_size, dtype=np.float32)

        vectors = np.array([wv[t] for t in valid])
        return vectors.mean(axis=0).astype(np.float32)

    # ------------------------------------------------------------------
    # Retrieval strategies
    # ------------------------------------------------------------------
    def search_tfidf(self, query: str, top_k: int = 5) -> pd.DataFrame:
        """
        Retrieve reviews using TF-IDF cosine similarity.

        Parameters
        ----------
        query : str
            Search query text.
        top_k : int
            Number of results to return.

        Returns
        -------
        pd.DataFrame with columns: rank, score, car_brand, car_model,
                                     rating, sentiment_label, review_snippet
        """
        query_vec = self._query_to_tfidf(query)
        if query_vec is None:
            logger.error("TF-IDF model not available.")
            return pd.DataFrame()

        scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        return self._build_results(scores, top_k, method="tfidf")

    def search_embedding(self, query: str, top_k: int = 5) -> pd.DataFrame:
        """
        Retrieve reviews using Word2Vec document embedding similarity.
        """
        if self.doc_embeddings is None:
            logger.error("Document embeddings not available.")
            return pd.DataFrame()

        query_emb = self._query_to_embedding(query)
        if query_emb is None:
            return pd.DataFrame()

        scores = cosine_similarity(
            query_emb.reshape(1, -1), self.doc_embeddings
        ).flatten()
        return self._build_results(scores, top_k, method="embedding")

    def search_hybrid(
        self, query: str, top_k: int = 5,
        tfidf_weight: float = 0.5, emb_weight: float = 0.5
    ) -> pd.DataFrame:
        """
        Hybrid retrieval: weighted combination of TF-IDF and embedding scores.

        Parameters
        ----------
        query : str
            Search query text.
        top_k : int
            Number of results to return.
        tfidf_weight : float
            Weight for TF-IDF scores (default: 0.5).
        emb_weight : float
            Weight for embedding scores (default: 0.5).
        """
        # Get TF-IDF scores
        query_tfidf = self._query_to_tfidf(query)
        if query_tfidf is not None and self.tfidf_matrix is not None:
            tfidf_scores = cosine_similarity(
                query_tfidf, self.tfidf_matrix
            ).flatten()
        else:
            tfidf_scores = np.zeros(len(self.df))

        # Get embedding scores
        if self.doc_embeddings is not None:
            query_emb = self._query_to_embedding(query)
            if query_emb is not None:
                emb_scores = cosine_similarity(
                    query_emb.reshape(1, -1), self.doc_embeddings
                ).flatten()
            else:
                emb_scores = np.zeros(len(self.df))
        else:
            emb_scores = np.zeros(len(self.df))

        # Combine scores (normalise to [0,1] first)
        if tfidf_scores.max() > 0:
            tfidf_norm = tfidf_scores / tfidf_scores.max()
        else:
            tfidf_norm = tfidf_scores

        if emb_scores.max() > 0:
            emb_norm = emb_scores / emb_scores.max()
        else:
            emb_norm = emb_scores

        hybrid_scores = tfidf_weight * tfidf_norm + emb_weight * emb_norm
        return self._build_results(hybrid_scores, top_k, method="hybrid")

    def search(self, query: str, top_k: int = 5,
               method: str = "hybrid") -> pd.DataFrame:
        """
        Unified search interface.

        Parameters
        ----------
        method : str
            One of 'tfidf', 'embedding', 'hybrid'.
        """
        if method == "tfidf":
            return self.search_tfidf(query, top_k)
        elif method == "embedding":
            return self.search_embedding(query, top_k)
        elif method == "hybrid":
            return self.search_hybrid(query, top_k)
        else:
            raise ValueError(f"Unknown method: {method}")

    # ------------------------------------------------------------------
    # Result formatting
    # ------------------------------------------------------------------
    def _build_results(
        self, scores: np.ndarray, top_k: int, method: str
    ) -> pd.DataFrame:
        """Build a formatted results DataFrame from similarity scores."""
        top_indices = scores.argsort()[::-1][:top_k]

        results = []
        for rank, idx in enumerate(top_indices, 1):
            row = self.df.iloc[idx]
            snippet = str(row.get("clean_review_text", ""))[:120]
            results.append({
                "rank": rank,
                "score": round(float(scores[idx]), 4),
                "method": method,
                "car_brand": row.get("car_brand", ""),
                "car_model": row.get("car_model", ""),
                "rating": row.get("rating", ""),
                "sentiment": row.get("sentiment_label", ""),
                "review_snippet": snippet,
                "review_index": int(idx),
            })

        return pd.DataFrame(results)

    # ------------------------------------------------------------------
    # Filter-based retrieval
    # ------------------------------------------------------------------
    def search_by_brand(
        self, query: str, brand: str, top_k: int = 5,
        method: str = "hybrid"
    ) -> pd.DataFrame:
        """Search within a specific car brand."""
        mask = self.df["car_brand"].str.lower().str.contains(
            brand.lower(), na=False
        )
        if mask.sum() == 0:
            logger.warning(f"No reviews found for brand: {brand}")
            return pd.DataFrame()

        # Create a temporary retriever for the brand subset
        brand_retriever = ReviewRetriever(
            self.df[mask].reset_index(drop=True), load_models=False
        )
        # Copy models
        brand_retriever.tfidf_vectorizer = self.tfidf_vectorizer

        if self.tfidf_matrix is not None:
            brand_retriever.tfidf_matrix = self.tfidf_matrix[mask.values]
        if self.doc_embeddings is not None:
            brand_retriever.doc_embeddings = self.doc_embeddings[mask.values]
        brand_retriever.w2v_model = self.w2v_model

        return brand_retriever.search(query, top_k, method)


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  TASK 17 -- DEMO & EVALUATION                                       ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def run_retrieval_demo(df: pd.DataFrame) -> ReviewRetriever:
    """
    Demonstrate the retrieval system with sample queries.

    Returns the initialised ReviewRetriever for downstream use.
    """
    separator = "=" * 60
    logger.info(separator)
    logger.info("  TASK 17 -- Retrieval System")
    logger.info(separator)

    # Initialise the retriever
    retriever = ReviewRetriever(df)

    # ------------------------------------------------------------------
    # Demo queries
    # ------------------------------------------------------------------
    demo_queries = [
        "fuel efficient family car",
        "reliable engine low maintenance",
        "comfortable interior smooth ride",
        "safety features for highway driving",
        "bad customer service expensive repairs",
    ]

    print(f"\n{separator}")
    print("  RETRIEVAL SYSTEM DEMO")
    print(separator)
    print(f"  Dataset    : {len(df)} reviews")
    print(f"  TF-IDF     : {'loaded' if retriever.tfidf_matrix is not None else 'N/A'}")
    print(f"  Embeddings : {'loaded' if retriever.doc_embeddings is not None else 'N/A'}")
    print(f"  Word2Vec   : {'loaded' if retriever.w2v_model is not None else 'N/A'}")

    for query in demo_queries:
        print(f"\n{'─' * 60}")
        print(f"  Query: \"{query}\"")
        print(f"{'─' * 60}")

        # Run all three methods
        for method in ["tfidf", "embedding", "hybrid"]:
            results = retriever.search(query, top_k=3, method=method)
            print(f"\n    [{method.upper()}] Top 3:")
            for _, r in results.iterrows():
                print(f"      #{r['rank']}  score={r['score']:.4f}  "
                      f"{r['car_brand']} {r['car_model']}  "
                      f"({r['sentiment']}, {r['rating']}★)")
                print(f"          \"{r['review_snippet']}...\"")

    # ------------------------------------------------------------------
    # Brand-specific search demo
    # ------------------------------------------------------------------
    print(f"\n{separator}")
    print("  BRAND-SPECIFIC SEARCH")
    print(separator)

    brand_queries = [
        ("Toyota", "reliable family car"),
        ("Mazda", "fun to drive sporty"),
    ]

    for brand, query in brand_queries:
        print(f"\n  Brand: {brand}  |  Query: \"{query}\"")
        results = retriever.search_by_brand(query, brand, top_k=3)
        if results.empty:
            print(f"    No results found.")
            continue
        for _, r in results.iterrows():
            print(f"    #{r['rank']}  score={r['score']:.4f}  "
                  f"{r['car_brand']} {r['car_model']}  "
                  f"({r['sentiment']}, {r['rating']}★)")
            print(f"        \"{r['review_snippet']}...\"")

    # ------------------------------------------------------------------
    # Method comparison
    # ------------------------------------------------------------------
    print(f"\n{separator}")
    print("  METHOD COMPARISON (overlap in top-5 results)")
    print(separator)

    comparison_query = "best value reliable car"
    tfidf_res = retriever.search(comparison_query, top_k=5, method="tfidf")
    emb_res = retriever.search(comparison_query, top_k=5, method="embedding")
    hybrid_res = retriever.search(comparison_query, top_k=5, method="hybrid")

    tfidf_set = set(tfidf_res["review_index"]) if len(tfidf_res) > 0 else set()
    emb_set = set(emb_res["review_index"]) if len(emb_res) > 0 else set()
    hybrid_set = set(hybrid_res["review_index"]) if len(hybrid_res) > 0 else set()

    print(f"\n  Query: \"{comparison_query}\"")
    print(f"    TF-IDF ∩ Embedding  : {len(tfidf_set & emb_set)} / 5 overlap")
    print(f"    TF-IDF ∩ Hybrid     : {len(tfidf_set & hybrid_set)} / 5 overlap")
    print(f"    Embedding ∩ Hybrid  : {len(emb_set & hybrid_set)} / 5 overlap")

    logger.info("  Task 17 complete -- Retrieval system operational.")
    return retriever


# ---------------------------------------------------------------------------
# Entry point -- run Task 17 standalone
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Load the labeled dataset
    df = load_clean_data("clean_car_reviews.csv")

    # Run the retrieval demo
    retriever = run_retrieval_demo(df)

    print(f"\n[OK]  Task 17 complete.")
    print(f"      ReviewRetriever ready for RAG pipeline (Task 18).\n")
