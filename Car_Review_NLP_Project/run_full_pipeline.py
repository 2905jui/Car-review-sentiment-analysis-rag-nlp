#!/usr/bin/env python3
"""
run_full_pipeline.py - Master Pipeline Runner
==============================================
Orchestrates execution of all NLP tasks in correct sequence.

Execution order:
  1. preprocessing.py  (Task 1 & 3)  - Data loading and cleaning
  2. eda.py           (Task 2)      - Exploratory Data Analysis
  3. feature_extraction.py (Tasks 4-11) - NLP feature extraction
  4. sentiment.py     (Task 12)     - Sentiment labeling
  5. vectorization.py (Tasks 13-15) - TF-IDF and Word2Vec
  6. retrieval.py     (Task 17)     - Retrieval setup
  7. rag.py          (Task 18)     - RAG pipeline demo

Author : NLP Project Team
Date   : 2026-07-13
"""

import os
import sys
import subprocess
import time
from pathlib import Path

# Project root: <project_root>/run_full_pipeline.py
PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))

# Ensure src/ is importable
sys.path.insert(0, PROJECT_ROOT)

from src.utils import logger


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PIPELINE RUNNER                                                       ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def run_module(module_name: str, description: str) -> bool:
    """
    Execute a Python module in a subprocess and return success status.

    Parameters
    ----------
    module_name : str
        Name of the module file (e.g., "preprocessing.py")
    description : str
        Human-readable description of what the module does.

    Returns
    -------
    bool -- True if subprocess completed with exit code 0, False otherwise.
    """
    module_path = os.path.join(PROJECT_ROOT, "src", module_name)
    
    if not os.path.exists(module_path):
        logger.error(f"Module not found: {module_path}")
        return False
    
    separator = "=" * 70
    logger.info(separator)
    logger.info(f"  RUNNING: {description}")
    logger.info(f"  File:    {module_name}")
    logger.info(separator)
    
    try:
        result = subprocess.run(
            [sys.executable, module_path],
            cwd=PROJECT_ROOT,
            capture_output=False,
            text=True,
            timeout=3600,  # 1-hour timeout per module
        )
        
        if result.returncode == 0:
            logger.info(f"✓ {description} completed successfully.\n")
            return True
        else:
            logger.error(f"✗ {description} failed with exit code {result.returncode}.\n")
            return False
    except subprocess.TimeoutExpired:
        logger.error(f"✗ {description} timed out (1 hour limit exceeded).\n")
        return False
    except Exception as e:
        logger.error(f"✗ {description} encountered exception: {e}\n")
        return False


def main():
    """Execute the full NLP pipeline."""
    
    print("\n")
    print("╔" + "═" * 68 + "╗")
    print("║" + " " * 15 + "FULL NLP PIPELINE RUNNER" + " " * 29 + "║")
    print("║" + " " * 18 + "Car Review Sentiment Analysis" + " " * 21 + "║")
    print("╚" + "═" * 68 + "╝")
    print()
    
    start_time = time.time()
    
    # Define pipeline tasks
    tasks = [
        ("preprocessing.py", "Task 1 & 3: Data Loading & Text Preprocessing"),
        ("eda.py", "Task 2: Exploratory Data Analysis"),
        ("feature_extraction.py", "Tasks 4-11: NLP Feature Extraction"),
        ("sentiment.py", "Task 12: Sentiment Labeling"),
        ("vectorization.py", "Tasks 13-15: TF-IDF & Word2Vec Embeddings"),
        ("retrieval.py", "Task 17: Retrieval System Setup"),
        ("rag.py", "Task 18: RAG Pipeline Demo"),
    ]
    
    results = []
    failed_tasks = []
    
    # Execute each task in sequence
    for module_name, description in tasks:
        success = run_module(module_name, description)
        results.append((description, success))
        
        if not success:
            failed_tasks.append(description)
            logger.warning(f"Pipeline will continue but {description} failed.\n")
        
        # Small delay between modules for clarity
        time.sleep(0.5)
    
    # Final summary
    elapsed_time = time.time() - start_time
    elapsed_minutes = elapsed_time / 60
    
    print("\n")
    print("╔" + "═" * 68 + "╗")
    print("║" + " " * 20 + "PIPELINE SUMMARY" + " " * 31 + "║")
    print("╚" + "═" * 68 + "╝")
    print()
    
    print(f"Total execution time: {elapsed_minutes:.1f} minutes\n")
    print("Task Results:")
    print("-" * 70)
    
    for description, success in results:
        status = "✓ PASS" if success else "✗ FAIL"
        print(f"{status:8s} | {description}")
    
    print("-" * 70)
    
    total_tasks = len(results)
    passed_tasks = sum(1 for _, success in results if success)
    failed_count = total_tasks - passed_tasks
    
    print(f"\nSummary: {passed_tasks}/{total_tasks} tasks passed")
    
    if failed_count == 0:
        print("\n" + "🎉 " * 10)
        print("✓ ALL TASKS COMPLETED SUCCESSFULLY!")
        print("🎉 " * 10)
        print("\n✓ GREEN FLAG: Your pipeline is ready for production!\n")
        return 0
    else:
        print(f"\n⚠ {failed_count} task(s) failed:")
        for task in failed_tasks:
            print(f"  - {task}")
        print("\nPlease review the error messages above and fix the issues.\n")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
