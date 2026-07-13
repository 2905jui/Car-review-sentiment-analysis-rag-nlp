"""
eda.py - Task 2: Exploratory Data Analysis
============================================
Generate professional publication-quality visualizations:

  1. Rating distribution (bar chart)
  2. Car brand distribution (horizontal bar)
  3. Review length distribution (histogram + KDE)
  4. Reviews per year (line / bar)
  5. Word frequency (top-20 bar chart)
  6. Word cloud

All plots are saved to  outputs/figures/

Run standalone:
    python src/eda.py          (from project root)

Author : NLP Project Team
Date   : 2026-07-12
"""

import os
import sys
import re
from collections import Counter

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
from wordcloud import WordCloud

# ---------------------------------------------------------------------------
# Ensure src/ is importable when running as a script
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils import load_raw_data, get_figures_dir, save_plot, logger

# ---------------------------------------------------------------------------
# Global style configuration
# ---------------------------------------------------------------------------
# Dark, modern aesthetic palette
BG_COLOR = "#0f0f1a"
CARD_COLOR = "#1a1a2e"
TEXT_COLOR = "#e0e0e8"
ACCENT_COLORS = [
    "#6c5ce7",  # purple
    "#00cec9",  # teal
    "#fd79a8",  # pink
    "#ffeaa7",  # gold
    "#55efc4",  # mint
    "#74b9ff",  # sky blue
    "#e17055",  # coral
    "#dfe6e9",  # light grey
    "#a29bfe",  # lavender
    "#81ecec",  # aqua
]
GRADIENT_CMAP = "viridis"

# Apply a consistent dark style
sns.set_theme(style="darkgrid", rc={
    "axes.facecolor": CARD_COLOR,
    "figure.facecolor": BG_COLOR,
    "text.color": TEXT_COLOR,
    "axes.labelcolor": TEXT_COLOR,
    "xtick.color": TEXT_COLOR,
    "ytick.color": TEXT_COLOR,
    "grid.color": "#2d2d44",
    "grid.alpha": 0.4,
    "axes.edgecolor": "#2d2d44",
    "font.family": "sans-serif",
    "font.size": 11,
})


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  HELPER: lightweight tokeniser (no spaCy dependency for EDA)           ║
# ╚══════════════════════════════════════════════════════════════════════════╝

# Common English stop words for word-frequency / wordcloud
_STOPWORDS = set(
    "i me my myself we our ours ourselves you your yours yourself yourselves "
    "he him his himself she her hers herself it its itself they them their "
    "theirs themselves what which who whom this that these those am is are was "
    "were be been being have has had having do does did doing a an the and but "
    "if or because as until while of at by for with about against between "
    "through during before after above below to from up down in out on off "
    "over under again further then once here there when where why how all any "
    "both each few more most other some such no nor not only own same so than "
    "too very s t can will just don should now d ll m o re ve y ain aren "
    "couldn didn doesn hadn hasn haven isn ma mightn mustn needn shan shouldn "
    "wasn weren won wouldn also really much car get got one would even like "
    "still going go well could us ve been".split()
)


def _simple_tokenize(text: str) -> list[str]:
    """
    Lowercase, strip non-alpha characters, remove stop words.
    Used only for EDA word-frequency plots (spaCy is not needed here).
    """
    tokens = re.findall(r"[a-z]{3,}", text.lower())
    return [t for t in tokens if t not in _STOPWORDS]


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PLOT 1 — Rating Distribution                                         ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def plot_rating_distribution(df: pd.DataFrame) -> str:
    """Bar chart of rating distribution with value annotations."""
    fig, ax = plt.subplots(figsize=(9, 5.5))

    ratings = df["rating"].value_counts().sort_index()
    bars = ax.bar(
        ratings.index.astype(str),
        ratings.values,
        color=ACCENT_COLORS[:len(ratings)],
        edgecolor="#2d2d44",
        linewidth=0.8,
        width=0.65,
        zorder=3,
    )

    # Annotate each bar with the count
    for bar, val in zip(bars, ratings.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 4,
            str(val),
            ha="center", va="bottom",
            fontsize=12, fontweight="bold", color=TEXT_COLOR,
        )

    ax.set_xlabel("Rating", fontsize=13, fontweight="bold", labelpad=10)
    ax.set_ylabel("Number of Reviews", fontsize=13, fontweight="bold", labelpad=10)
    ax.set_title("Rating Distribution", fontsize=16, fontweight="bold",
                 color="#a29bfe", pad=15)
    ax.set_ylim(0, ratings.max() * 1.18)
    fig.tight_layout()
    return save_plot(fig, "01_rating_distribution.png")


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PLOT 2 — Car Brand Distribution                                      ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def plot_brand_distribution(df: pd.DataFrame) -> str:
    """Horizontal bar chart of reviews per car brand."""
    fig, ax = plt.subplots(figsize=(9, 5.5))

    brands = df["car_brand"].value_counts().sort_values()
    colors = sns.color_palette("viridis", n_colors=len(brands))

    bars = ax.barh(
        brands.index,
        brands.values,
        color=colors,
        edgecolor="#2d2d44",
        linewidth=0.6,
        height=0.65,
        zorder=3,
    )

    # Annotate counts at bar tips
    for bar, val in zip(bars, brands.values):
        ax.text(
            bar.get_width() + 2,
            bar.get_y() + bar.get_height() / 2,
            str(val),
            ha="left", va="center",
            fontsize=10, fontweight="bold", color=TEXT_COLOR,
        )

    ax.set_xlabel("Number of Reviews", fontsize=13, fontweight="bold", labelpad=10)
    ax.set_ylabel("Car Brand", fontsize=13, fontweight="bold", labelpad=10)
    ax.set_title("Reviews per Car Brand", fontsize=16, fontweight="bold",
                 color="#00cec9", pad=15)
    ax.set_xlim(0, brands.max() * 1.15)
    fig.tight_layout()
    return save_plot(fig, "02_brand_distribution.png")


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PLOT 3 — Review Length Distribution                                   ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def plot_review_length_distribution(df: pd.DataFrame) -> str:
    """Histogram + KDE of review text length (in characters)."""
    fig, ax = plt.subplots(figsize=(9, 5.5))

    lengths = df["review_text"].str.len()

    ax.hist(
        lengths,
        bins=40,
        color="#6c5ce7",
        edgecolor="#2d2d44",
        alpha=0.75,
        zorder=3,
        label="Frequency",
    )

    # Overlay a KDE on a twin axis
    ax2 = ax.twinx()
    sns.kdeplot(lengths, ax=ax2, color="#fd79a8", linewidth=2.2, label="KDE")
    ax2.set_ylabel("")
    ax2.tick_params(right=False, labelright=False)

    # Stats annotation box
    stats_text = (
        f"Mean: {lengths.mean():.0f}\n"
        f"Median: {lengths.median():.0f}\n"
        f"Std: {lengths.std():.0f}"
    )
    ax.text(
        0.97, 0.95, stats_text,
        transform=ax.transAxes, ha="right", va="top",
        fontsize=10, color=TEXT_COLOR,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#2d2d44",
                  edgecolor="#6c5ce7", alpha=0.85),
    )

    ax.set_xlabel("Review Length (characters)", fontsize=13,
                  fontweight="bold", labelpad=10)
    ax.set_ylabel("Frequency", fontsize=13, fontweight="bold", labelpad=10)
    ax.set_title("Review Length Distribution", fontsize=16, fontweight="bold",
                 color="#fd79a8", pad=15)
    fig.tight_layout()
    return save_plot(fig, "03_review_length_distribution.png")


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PLOT 4 — Reviews Per Year                                            ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def plot_reviews_per_year(df: pd.DataFrame) -> str:
    """Bar + line chart of review volume over years."""
    fig, ax = plt.subplots(figsize=(9, 5.5))

    # Parse date column
    dates = pd.to_datetime(df["date"], errors="coerce")
    years = dates.dt.year.dropna().astype(int)
    year_counts = years.value_counts().sort_index()

    bars = ax.bar(
        year_counts.index.astype(str),
        year_counts.values,
        color="#00cec9",
        edgecolor="#2d2d44",
        width=0.6,
        alpha=0.85,
        zorder=3,
        label="Count",
    )

    # Overlay trend line
    ax.plot(
        range(len(year_counts)),
        year_counts.values,
        color="#ffeaa7",
        marker="o",
        linewidth=2.2,
        markersize=7,
        zorder=4,
        label="Trend",
    )

    # Annotate bar values
    for bar, val in zip(bars, year_counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2,
            str(val),
            ha="center", va="bottom",
            fontsize=10, fontweight="bold", color=TEXT_COLOR,
        )

    ax.set_xlabel("Year", fontsize=13, fontweight="bold", labelpad=10)
    ax.set_ylabel("Number of Reviews", fontsize=13, fontweight="bold", labelpad=10)
    ax.set_title("Reviews Per Year", fontsize=16, fontweight="bold",
                 color="#ffeaa7", pad=15)
    ax.legend(loc="upper left", fontsize=10, framealpha=0.6)
    ax.set_ylim(0, year_counts.max() * 1.20)
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    return save_plot(fig, "04_reviews_per_year.png")


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PLOT 5 — Top-20 Word Frequency                                       ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def plot_word_frequency(df: pd.DataFrame, top_n: int = 20) -> str:
    """Horizontal bar chart of the most frequent words across all reviews."""
    fig, ax = plt.subplots(figsize=(9, 6.5))

    # Tokenise all reviews
    all_tokens = []
    for text in df["review_text"].dropna():
        all_tokens.extend(_simple_tokenize(text))

    word_counts = Counter(all_tokens).most_common(top_n)
    words, counts = zip(*word_counts)

    colors = sns.color_palette("magma_r", n_colors=top_n)

    bars = ax.barh(
        list(reversed(words)),
        list(reversed(counts)),
        color=list(reversed(colors)),
        edgecolor="#2d2d44",
        height=0.65,
        zorder=3,
    )

    # Annotate
    for bar, val in zip(bars, reversed(counts)):
        ax.text(
            bar.get_width() + 5,
            bar.get_y() + bar.get_height() / 2,
            str(val),
            ha="left", va="center",
            fontsize=9, fontweight="bold", color=TEXT_COLOR,
        )

    ax.set_xlabel("Frequency", fontsize=13, fontweight="bold", labelpad=10)
    ax.set_ylabel("Word", fontsize=13, fontweight="bold", labelpad=10)
    ax.set_title(f"Top {top_n} Most Frequent Words", fontsize=16,
                 fontweight="bold", color="#e17055", pad=15)
    ax.set_xlim(0, max(counts) * 1.12)
    fig.tight_layout()
    return save_plot(fig, "05_word_frequency.png")


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PLOT 6 — Word Cloud                                                  ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def plot_wordcloud(df: pd.DataFrame) -> str:
    """Generate a colourful word cloud from all review texts."""
    fig, ax = plt.subplots(figsize=(12, 6.5))

    corpus = " ".join(df["review_text"].dropna().tolist())

    wc = WordCloud(
        width=1600,
        height=800,
        background_color=BG_COLOR,
        colormap="cool",
        max_words=200,
        stopwords=_STOPWORDS,
        collocations=True,
        contour_width=1,
        contour_color="#6c5ce7",
        min_font_size=8,
        max_font_size=120,
        prefer_horizontal=0.75,
    ).generate(corpus)

    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title("Word Cloud of Car Reviews", fontsize=18, fontweight="bold",
                 color="#74b9ff", pad=15)
    fig.tight_layout(pad=1.0)
    return save_plot(fig, "06_wordcloud.png")


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  MASTER FUNCTION — Run All EDA                                        ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def run_eda(df: pd.DataFrame = None) -> dict[str, str]:
    """
    Execute the full EDA pipeline and save all plots.

    Parameters
    ----------
    df : pd.DataFrame, optional
        If None, loads raw car_reviews.csv automatically.

    Returns
    -------
    dict  mapping plot name -> saved file path.
    """
    if df is None:
        df = load_raw_data("car_reviews.csv")

    logger.info("=" * 60)
    logger.info("  TASK 2 -- Exploratory Data Analysis")
    logger.info("=" * 60)

    saved = {}

    # --- 1. Rating distribution ---
    logger.info("[1/6] Plotting rating distribution ...")
    saved["rating_distribution"] = plot_rating_distribution(df)

    # --- 2. Car brand distribution ---
    logger.info("[2/6] Plotting car brand distribution ...")
    saved["brand_distribution"] = plot_brand_distribution(df)

    # --- 3. Review length distribution ---
    logger.info("[3/6] Plotting review length distribution ...")
    saved["review_length"] = plot_review_length_distribution(df)

    # --- 4. Reviews per year ---
    if "date" in df.columns:
        logger.info("[4/6] Plotting reviews per year ...")
        saved["reviews_per_year"] = plot_reviews_per_year(df)
    else:
        logger.warning("[4/6] Skipped -- 'date' column not found.")

    # --- 5. Word frequency ---
    logger.info("[5/6] Plotting word frequency ...")
    saved["word_frequency"] = plot_word_frequency(df, top_n=20)

    # --- 6. Word cloud ---
    logger.info("[6/6] Generating word cloud ...")
    saved["wordcloud"] = plot_wordcloud(df)

    # Summary
    logger.info("-" * 60)
    logger.info(f"  EDA complete.  {len(saved)} plots saved to:")
    logger.info(f"  {get_figures_dir()}")
    logger.info("-" * 60)

    return saved


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    results = run_eda()

    print("\n" + "=" * 60)
    print("  SAVED PLOTS")
    print("=" * 60)
    for name, path in results.items():
        print(f"  {name:30s} -> {os.path.basename(path)}")
    print("\n[OK]  Task 2 -- EDA complete.\n")
