"""
rag.py - Task 18: Retrieval-Augmented Generation (RAG)
========================================================
This module implements a RAG pipeline that:
  1. Accepts a natural-language user query
  2. Retrieves the most relevant car reviews (via Task 17)
  3. Synthesises the retrieved context into a structured recommendation

Since this is a self-contained university project (no external LLM API),
we use a **template-based generation** approach that aggregates the
retrieved evidence into human-readable recommendations.

Components:
  - QueryParser       : extracts intent, brand, and feature filters
  - ContextBuilder    : assembles retrieved reviews into an LLM-style
                        context block
  - ResponseGenerator : synthesises a structured answer from context
  - RAGPipeline       : orchestrates the full workflow

Run standalone:
    python src/rag.py    (from project root)

Author : NLP Project Team
Date   : 2026-07-13
"""

import os
import sys
import re
from collections import Counter

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Ensure src/ is importable when running as a script
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils import load_clean_data, logger
from src.retrieval import ReviewRetriever


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  QUERY PARSER                                                        ║
# ╚══════════════════════════════════════════════════════════════════════════╝

class QueryParser:
    """
    Parse a user query to extract structured intent and filters.

    Extracts:
      - intent       : 'recommend', 'compare', 'summarise', 'pros_cons'
      - brand_filter : specific car brand (if mentioned)
      - features     : requested feature categories
    """

    # Known car brands in the dataset
    KNOWN_BRANDS = {
        "toyota", "mazda", "subaru", "honda", "kia", "nissan",
        "ford", "mitsubishi", "hyundai", "suzuki",
    }

    # Intent keywords
    INTENT_KEYWORDS = {
        "recommend": ["recommend", "suggest", "best", "which", "should",
                      "buy", "purchase", "looking for", "want"],
        "compare":   ["compare", "versus", "vs", "difference", "better",
                      "or", "between"],
        "summarise": ["summary", "summarise", "summarize", "overview",
                      "tell me about", "what do people think"],
        "pros_cons": ["pros", "cons", "advantages", "disadvantages",
                      "good and bad", "strengths", "weaknesses"],
    }

    # Feature keywords for filtering
    FEATURE_KEYWORDS = {
        "fuel":        ["fuel", "economy", "mileage", "efficient", "consumption", "gas"],
        "engine":      ["engine", "power", "performance", "horsepower", "turbo"],
        "comfort":     ["comfort", "comfortable", "interior", "ride", "seats"],
        "safety":      ["safety", "safe", "airbag", "crash", "brakes"],
        "reliability": ["reliable", "reliability", "dependable", "durable"],
        "price":       ["price", "value", "affordable", "expensive", "cheap", "cost"],
        "service":     ["service", "dealer", "maintenance", "repair", "warranty"],
    }

    def parse(self, query: str) -> dict:
        """
        Parse the query into structured components.

        Returns
        -------
        dict with keys: query, intent, brand, features
        """
        query_lower = query.lower().strip()

        # Detect intent
        intent = "recommend"  # default
        for intent_name, keywords in self.INTENT_KEYWORDS.items():
            if any(kw in query_lower for kw in keywords):
                intent = intent_name
                break

        # Detect brand filter
        brand = None
        for b in self.KNOWN_BRANDS:
            if b in query_lower:
                brand = b.capitalize()
                break

        # Detect feature interests
        features = []
        for feat, keywords in self.FEATURE_KEYWORDS.items():
            if any(kw in query_lower for kw in keywords):
                features.append(feat)

        return {
            "query": query,
            "intent": intent,
            "brand": brand,
            "features": features,
        }


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CONTEXT BUILDER                                                     ║
# ╚══════════════════════════════════════════════════════════════════════════╝

class ContextBuilder:
    """
    Assemble retrieved reviews into a structured context block
    suitable for generation / template rendering.
    """

    def build_context(
        self, results_df: pd.DataFrame, full_df: pd.DataFrame
    ) -> dict:
        """
        Build a rich context from retrieval results.

        Returns
        -------
        dict with keys:
          - reviews     : list of review dicts
          - brands      : Counter of brands
          - models      : Counter of models
          - sentiments  : Counter of sentiments
          - avg_rating  : float
          - features_mentioned : Counter of extracted features
          - top_opinions : list of (feature, opinion, count) tuples
        """
        reviews = []
        brands = Counter()
        models = Counter()
        sentiments = Counter()
        ratings = []
        all_features = Counter()
        all_opinions = []

        for _, row in results_df.iterrows():
            idx = row.get("review_index", 0)
            if idx >= len(full_df):
                continue

            full_row = full_df.iloc[idx]
            review_text = str(full_row.get("clean_review_text", ""))
            brand = str(full_row.get("car_brand", "Unknown"))
            model = str(full_row.get("car_model", "Unknown"))
            rating = float(full_row.get("rating", 0))
            sentiment = str(full_row.get("sentiment_label", "unknown"))

            reviews.append({
                "text": review_text,
                "brand": brand,
                "model": model,
                "rating": rating,
                "sentiment": sentiment,
                "score": row.get("score", 0),
            })

            brands[brand] += 1
            models[f"{brand} {model}"] += 1
            sentiments[sentiment] += 1
            ratings.append(rating)

            # Extract features from this review
            import ast
            extracted = full_row.get("extracted_features", "[]")
            if isinstance(extracted, str):
                try:
                    extracted = ast.literal_eval(extracted)
                except (ValueError, SyntaxError):
                    extracted = []
            for feat in extracted:
                all_features[feat] += 1

            # Extract opinions
            opinions = full_row.get("feature_opinion_pairs", "[]")
            if isinstance(opinions, str):
                try:
                    opinions = ast.literal_eval(opinions)
                except (ValueError, SyntaxError):
                    opinions = []
            for op in opinions:
                all_opinions.append((op.get("feature", ""), op.get("opinion", "")))

        # Aggregate opinions
        opinion_counter = Counter(all_opinions)
        top_opinions = [
            (feat, opinion, count)
            for (feat, opinion), count in opinion_counter.most_common(10)
        ]

        return {
            "reviews": reviews,
            "brands": brands,
            "models": models,
            "sentiments": sentiments,
            "avg_rating": np.mean(ratings) if ratings else 0.0,
            "features_mentioned": all_features,
            "top_opinions": top_opinions,
            "total_retrieved": len(reviews),
        }


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  RESPONSE GENERATOR                                                  ║
# ╚══════════════════════════════════════════════════════════════════════════╝

class ResponseGenerator:
    """
    Generate structured responses from context using templates.

    This replaces an LLM in the pipeline -- it uses rule-based
    template rendering to produce human-readable answers.
    """

    def generate(self, parsed_query: dict, context: dict) -> str:
        """
        Generate a response based on intent and context.

        Parameters
        ----------
        parsed_query : dict
            Output of QueryParser.parse().
        context : dict
            Output of ContextBuilder.build_context().

        Returns
        -------
        str -- formatted response text.
        """
        intent = parsed_query["intent"]

        if intent == "recommend":
            return self._generate_recommendation(parsed_query, context)
        elif intent == "compare":
            return self._generate_comparison(parsed_query, context)
        elif intent == "pros_cons":
            return self._generate_pros_cons(parsed_query, context)
        elif intent == "summarise":
            return self._generate_summary(parsed_query, context)
        else:
            return self._generate_recommendation(parsed_query, context)

    # ------------------------------------------------------------------
    # Template: Recommendation
    # ------------------------------------------------------------------
    def _generate_recommendation(self, query: dict, ctx: dict) -> str:
        lines = []
        lines.append("=" * 60)
        lines.append("  CAR RECOMMENDATION")
        lines.append("=" * 60)
        lines.append(f"\n  Your query: \"{query['query']}\"")
        if query["brand"]:
            lines.append(f"  Brand filter: {query['brand']}")
        if query["features"]:
            lines.append(f"  Features of interest: {', '.join(query['features'])}")

        lines.append(f"\n  Based on {ctx['total_retrieved']} relevant reviews:")
        lines.append(f"  Average rating: {'★' * int(round(ctx['avg_rating']))} "
                      f"({ctx['avg_rating']:.1f}/5.0)")

        # Top recommended models
        lines.append(f"\n  🏆 Top Recommended Models:")
        for model, count in ctx["models"].most_common(3):
            reviews = [r for r in ctx["reviews"] if f"{r['brand']} {r['model']}" == model]
            avg_r = np.mean([r["rating"] for r in reviews])
            pos = sum(1 for r in reviews if r["sentiment"] == "positive")
            lines.append(f"    • {model} (avg {avg_r:.1f}★, "
                          f"{pos}/{len(reviews)} positive)")

        # Key features highlighted
        if ctx["features_mentioned"]:
            lines.append(f"\n  📋 Key Features Mentioned:")
            for feat, count in ctx["features_mentioned"].most_common(5):
                lines.append(f"    • {feat}: mentioned in {count} reviews")

        # Top opinions
        if ctx["top_opinions"]:
            lines.append(f"\n  💬 What Reviewers Say:")
            for feat, opinion, count in ctx["top_opinions"][:5]:
                lines.append(f"    • {feat} is \"{opinion}\" "
                              f"({count} mentions)")

        # Sample review excerpts
        lines.append(f"\n  📝 Review Excerpts:")
        for r in ctx["reviews"][:3]:
            snippet = r["text"][:150]
            lines.append(f"    [{r['brand']} {r['model']}, {r['rating']:.0f}★] "
                          f"\"{snippet}...\"")

        lines.append(f"\n{'=' * 60}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Template: Comparison
    # ------------------------------------------------------------------
    def _generate_comparison(self, query: dict, ctx: dict) -> str:
        lines = []
        lines.append("=" * 60)
        lines.append("  CAR COMPARISON")
        lines.append("=" * 60)
        lines.append(f"\n  Your query: \"{query['query']}\"")

        # Group reviews by brand/model
        model_groups = {}
        for r in ctx["reviews"]:
            key = f"{r['brand']} {r['model']}"
            model_groups.setdefault(key, []).append(r)

        for model, reviews in list(model_groups.items())[:3]:
            avg_r = np.mean([r["rating"] for r in reviews])
            pos = sum(1 for r in reviews if r["sentiment"] == "positive")
            lines.append(f"\n  📊 {model}:")
            lines.append(f"    Rating: {'★' * int(round(avg_r))} ({avg_r:.1f})")
            lines.append(f"    Positive: {pos}/{len(reviews)} reviews")
            if reviews:
                lines.append(f"    Sample: \"{reviews[0]['text'][:120]}...\"")

        lines.append(f"\n{'=' * 60}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Template: Pros & Cons
    # ------------------------------------------------------------------
    def _generate_pros_cons(self, query: dict, ctx: dict) -> str:
        lines = []
        lines.append("=" * 60)
        lines.append("  PROS & CONS ANALYSIS")
        lines.append("=" * 60)
        lines.append(f"\n  Your query: \"{query['query']}\"")
        lines.append(f"  Based on {ctx['total_retrieved']} reviews "
                      f"(avg {ctx['avg_rating']:.1f}★)")

        # Split by sentiment
        pos_reviews = [r for r in ctx["reviews"] if r["sentiment"] == "positive"]
        neg_reviews = [r for r in ctx["reviews"] if r["sentiment"] == "negative"]

        lines.append(f"\n  ✅ PROS ({len(pos_reviews)} positive reviews):")
        positive_opinions = [
            (f, o) for f, o, _ in ctx["top_opinions"]
            if o in {"good", "great", "excellent", "comfortable", "reliable",
                     "smooth", "spacious", "quiet", "responsive", "affordable",
                     "nice", "impressive", "powerful", "best", "perfect"}
        ]
        for feat, opinion in positive_opinions[:5]:
            lines.append(f"    • {feat}: {opinion}")
        if not positive_opinions:
            for r in pos_reviews[:3]:
                lines.append(f"    • \"{r['text'][:100]}...\"")

        lines.append(f"\n  ❌ CONS ({len(neg_reviews)} negative reviews):")
        negative_opinions = [
            (f, o) for f, o, _ in ctx["top_opinions"]
            if o in {"bad", "poor", "terrible", "expensive", "noisy", "slow",
                     "uncomfortable", "unreliable", "rough", "loud", "weak",
                     "disappointing", "faulty", "costly", "tight"}
        ]
        for feat, opinion in negative_opinions[:5]:
            lines.append(f"    • {feat}: {opinion}")
        if not negative_opinions:
            for r in neg_reviews[:3]:
                lines.append(f"    • \"{r['text'][:100]}...\"")

        lines.append(f"\n{'=' * 60}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Template: Summary
    # ------------------------------------------------------------------
    def _generate_summary(self, query: dict, ctx: dict) -> str:
        lines = []
        lines.append("=" * 60)
        lines.append("  REVIEW SUMMARY")
        lines.append("=" * 60)
        lines.append(f"\n  Your query: \"{query['query']}\"")
        lines.append(f"\n  📊 Overview ({ctx['total_retrieved']} reviews):")
        lines.append(f"    Average rating : {ctx['avg_rating']:.1f}/5.0")

        for sent, count in ctx["sentiments"].most_common():
            pct = count / ctx["total_retrieved"] * 100
            lines.append(f"    {sent:>10s}     : {count} ({pct:.0f}%)")

        lines.append(f"\n  🚗 Models found:")
        for model, count in ctx["models"].most_common(5):
            lines.append(f"    • {model} ({count} reviews)")

        if ctx["features_mentioned"]:
            lines.append(f"\n  📋 Most discussed features:")
            for feat, count in ctx["features_mentioned"].most_common(5):
                lines.append(f"    • {feat} ({count} mentions)")

        lines.append(f"\n{'=' * 60}")
        return "\n".join(lines)


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  RAG PIPELINE                                                       ║
# ╚══════════════════════════════════════════════════════════════════════════╝

class RAGPipeline:
    """
    Complete Retrieval-Augmented Generation pipeline.

    Usage
    -----
    >>> rag = RAGPipeline(df)
    >>> response = rag.ask("What's a good fuel efficient family car?")
    >>> print(response)
    """

    def __init__(self, df: pd.DataFrame, top_k: int = 10):
        """
        Initialise the RAG pipeline.

        Parameters
        ----------
        df : pd.DataFrame
            Full review dataset.
        top_k : int
            Number of reviews to retrieve per query (default: 10).
        """
        self.df = df
        self.top_k = top_k
        self.parser = QueryParser()
        self.context_builder = ContextBuilder()
        self.generator = ResponseGenerator()
        self.retriever = ReviewRetriever(df)
        logger.info("  RAG Pipeline initialised.")

    def ask(self, query: str, top_k: int = None) -> str:
        """
        Process a natural-language query through the full RAG pipeline.

        Steps:
          1. Parse query  (intent, brand, features)
          2. Retrieve reviews  (hybrid search)
          3. Build context  (aggregate evidence)
          4. Generate response  (template-based)

        Parameters
        ----------
        query : str
            Natural-language question or request.
        top_k : int, optional
            Override the default number of reviews to retrieve.

        Returns
        -------
        str -- formatted response.
        """
        return self.ask_with_evidence(query, top_k)["response"]

    def ask_with_evidence(self, query: str, top_k: int = None) -> dict:
        """Answer a question and return the retrieved review evidence.

        This method is useful for user interfaces: ``response`` is the
        generated answer, while ``sources`` contains the reviews used to
        produce it.  ``ask`` remains the simple string-only API.
        """
        query = query.strip()
        if not query:
            return {
                "response": "Please enter a question about car reviews.",
                "parsed_query": None,
                "sources": pd.DataFrame(),
            }

        k = top_k or self.top_k

        # Step 1: Parse query
        parsed = self.parser.parse(query)

        # Step 2: Retrieve reviews
        if parsed["brand"]:
            results = self.retriever.search_by_brand(
                query, parsed["brand"], top_k=k, method="hybrid"
            )
        else:
            results = self.retriever.search(
                query, top_k=k, method="hybrid"
            )

        if results.empty:
            return {
                "response": (f"No relevant reviews found for: \"{query}\"\n"
                             f"Try a different query or check the brand name."),
                "parsed_query": parsed,
                "sources": results,
            }

        # Step 3: Build context
        context = self.context_builder.build_context(results, self.df)

        # Step 4: Generate response
        response = self.generator.generate(parsed, context)

        return {
            "response": response,
            "parsed_query": parsed,
            "sources": results,
        }


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  TASK 18 -- DEMO & EVALUATION                                       ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def run_rag_demo(df: pd.DataFrame) -> RAGPipeline:
    """
    Demonstrate the full RAG pipeline with diverse queries.

    Returns the initialised RAGPipeline for interactive use.
    """
    separator = "=" * 60
    logger.info(separator)
    logger.info("  TASK 18 -- RAG Pipeline")
    logger.info(separator)

    # Initialise RAG
    rag = RAGPipeline(df, top_k=10)

    # ------------------------------------------------------------------
    # Demo queries covering all intent types
    # ------------------------------------------------------------------
    demo_queries = [
        # Recommendation
        "What's the best fuel efficient family car?",
        # Brand-specific recommendation
        "Recommend a reliable Toyota for daily driving",
        # Pros & Cons
        "What are the pros and cons of the Mazda CX-5?",
        # Summary
        "Give me a summary of Subaru reviews",
        # Comparison
        "Compare Toyota and Mazda for reliability",
    ]

    print(f"\n{separator}")
    print("  RAG PIPELINE DEMO")
    print(separator)
    print(f"  Dataset      : {len(df)} reviews")
    print(f"  Retriever    : Hybrid (TF-IDF + Embedding)")
    print(f"  Generator    : Template-based synthesis")
    print(f"  Top-K        : {rag.top_k}")

    for i, query in enumerate(demo_queries, 1):
        print(f"\n\n{'▓' * 60}")
        print(f"  QUERY {i}: {query}")
        print(f"{'▓' * 60}")

        # Parse
        parsed = rag.parser.parse(query)
        print(f"\n  [Parser] Intent={parsed['intent']}, "
              f"Brand={parsed['brand']}, "
              f"Features={parsed['features']}")

        # Generate full response
        response = rag.ask(query)
        print(f"\n{response}")

    logger.info("  Task 18 complete -- RAG pipeline operational.")
    return rag


# ---------------------------------------------------------------------------
# Entry point -- run Task 18 standalone
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Load the labeled dataset
    df = load_clean_data("clean_car_reviews.csv")

    # Run the RAG demo
    rag = run_rag_demo(df)

    print(f"\n[OK]  Task 18 complete.")
    print(f"      RAG Pipeline ready for interactive use.")
    print(f"      Usage: rag.ask('your question here')\n")
