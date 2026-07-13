"""
utils.py - Shared Utility Functions
=====================================
Provides common helper functions used across all modules:
  - Path resolution for project directories
  - Dataset loading
  - Plot saving
  - Model serialization helpers

Author : NLP Project Team
Date   : 2026-07-12
"""

import os
import sys
import logging
import joblib
import pandas as pd
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Configure logging for the entire project
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("CarReviewNLP")


# ---------------------------------------------------------------------------
# Project directory helpers
# ---------------------------------------------------------------------------

def get_project_root() -> str:
    """Return the absolute path to the project root directory."""
    # utils.py lives in  <project_root>/src/
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def get_data_dir() -> str:
    """Return the absolute path to the data/ directory."""
    return os.path.join(get_project_root(), "data")


def get_output_dir() -> str:
    """Return the absolute path to the outputs/ directory."""
    return os.path.join(get_project_root(), "outputs")


def get_figures_dir() -> str:
    """Return the absolute path to the outputs/figures/ directory."""
    path = os.path.join(get_output_dir(), "figures")
    os.makedirs(path, exist_ok=True)
    return path


def get_reports_dir() -> str:
    """Return the absolute path to the outputs/reports/ directory."""
    path = os.path.join(get_output_dir(), "reports")
    os.makedirs(path, exist_ok=True)
    return path


def get_models_dir() -> str:
    """Return the absolute path to the models/ directory."""
    path = os.path.join(get_project_root(), "models")
    os.makedirs(path, exist_ok=True)
    return path


def get_embeddings_dir() -> str:
    """Return the absolute path to the embeddings/ directory."""
    path = os.path.join(get_project_root(), "embeddings")
    os.makedirs(path, exist_ok=True)
    return path


# ---------------------------------------------------------------------------
# Data I/O helpers
# ---------------------------------------------------------------------------

def load_raw_data(filename: str = "car_reviews.csv") -> pd.DataFrame:
    """
    Load the raw car-reviews CSV from the data/ directory.

    Parameters
    ----------
    filename : str
        Name of the CSV file (default: car_reviews.csv).

    Returns
    -------
    pd.DataFrame
    """
    filepath = os.path.join(get_data_dir(), filename)
    if not os.path.exists(filepath):
        logger.error(f"Dataset not found at {filepath}")
        sys.exit(1)
    df = pd.read_csv(filepath)
    logger.info(f"Loaded {filename}  ->  {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def load_clean_data(filename: str = "clean_car_reviews.csv") -> pd.DataFrame:
    """Load the cleaned CSV produced by preprocessing.py."""
    filepath = os.path.join(get_data_dir(), filename)
    if not os.path.exists(filepath):
        logger.error(f"Clean dataset not found at {filepath}. Run preprocessing.py first.")
        sys.exit(1)
    df = pd.read_csv(filepath)
    logger.info(f"Loaded {filename}  ->  {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def save_dataframe(df: pd.DataFrame, filename: str, directory: str = None) -> str:
    """
    Save a DataFrame to CSV inside data/ (or a custom directory).

    Returns the absolute path to the saved file.
    """
    if directory is None:
        directory = get_data_dir()
    os.makedirs(directory, exist_ok=True)
    filepath = os.path.join(directory, filename)
    df.to_csv(filepath, index=False)
    logger.info(f"Saved DataFrame -> {filepath}")
    return filepath


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

def save_plot(fig: plt.Figure, filename: str, dpi: int = 150) -> str:
    """
    Save a matplotlib figure to outputs/figures/.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    filename : str  – e.g. "rating_distribution.png"
    dpi : int

    Returns
    -------
    str – absolute path of the saved image.
    """
    filepath = os.path.join(get_figures_dir(), filename)
    fig.savefig(filepath, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info(f"Saved plot -> {filepath}")
    return filepath


# ---------------------------------------------------------------------------
# Model serialization helpers
# ---------------------------------------------------------------------------

def save_model(model, filename: str) -> str:
    """Persist a scikit-learn / gensim model with joblib."""
    filepath = os.path.join(get_models_dir(), filename)
    joblib.dump(model, filepath)
    logger.info(f"Saved model -> {filepath}")
    return filepath


def load_model(filename: str):
    """Load a previously saved model."""
    filepath = os.path.join(get_models_dir(), filename)
    if not os.path.exists(filepath):
        logger.error(f"Model not found at {filepath}")
        sys.exit(1)
    model = joblib.load(filepath)
    logger.info(f"Loaded model <- {filepath}")
    return model


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"Project root : {get_project_root()}")
    print(f"Data dir     : {get_data_dir()}")
    print(f"Figures dir  : {get_figures_dir()}")
    print(f"Reports dir  : {get_reports_dir()}")
    print(f"Models dir   : {get_models_dir()}")
    print(f"Embeddings   : {get_embeddings_dir()}")
    print("[OK]  utils.py self-test passed.")
