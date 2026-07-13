# Car Review Sentiment Analysis & RAG NLP Pipeline

A comprehensive natural language processing pipeline that scrapes 2,000+ car reviews from ProductReview.com.au, performs sentiment analysis, extracts NLP features, and implements a Retrieval-Augmented Generation (RAG) system for intelligent query answering.

**Status:** ✅ Production Ready | **Pipeline:** 7/7 Tasks Passing | **Dataset:** 2,000 Reviews

---

## 📋 Project Overview

This project implements an end-to-end NLP pipeline for car review analysis with the following components:

### **Stage 1: Data Collection**
- **Web Scraper** (`scrape_car_reviews.py`): Collects 2,000+ car reviews from ProductReview.com.au
  - Rate-limiting with 1.2s delays between requests
  - Retry logic with exponential backoff for HTTP 429 errors
  - Rotating user agents to avoid blocking
  - Round-robin pagination strategy for diverse dataset

### **Stage 2: Data Preprocessing**
- Text cleaning: lowercase, HTML removal, URL removal, punctuation, emoji removal
- Duplicate detection and removal
- Missing value handling
- Output: `clean_car_reviews.csv` with cleaned text

### **Stage 3: Exploratory Data Analysis (EDA)**
- 6 publication-quality visualizations:
  - Rating distribution
  - Car brand distribution (10 brands: Toyota, Mazda, Subaru, etc.)
  - Review length distribution
  - Reviews per year timeline
  - Word frequency (top-20 terms)
  - Word cloud visualization
- Statistical summaries and insights

### **Stage 4: NLP Feature Extraction**
- **Sentence Segmentation**: 21,176 sentences extracted
- **Tokenization**: 344,091 tokens generated
- **Stopword Removal**: 181,453 stopwords filtered
- **POS Tagging**: Part-of-speech analysis
- **Lemmatization**: 23.1% vocabulary reduction
- **Phrase Matching**: 1,361 multi-word expressions identified
- **Information Extraction**: 2,221 feature-opinion pairs extracted
- **Named Entity Recognition (NER)**: 18,703 entities identified

### **Stage 5: Sentiment Analysis**
- 3-class sentiment classification:
  - **Negative** (ratings 1-2): 367 reviews
  - **Neutral** (rating 3): 171 reviews
  - **Positive** (ratings 4-5): 1,462 reviews
- Both label and numerical encoding added

### **Stage 6: Text Vectorization**
- **TF-IDF Vectorization**: (2,000 × 5,000) sparse matrix
- **Document Embeddings**: TF-IDF based (5,000-dimensional vectors)
- Models saved for inference

### **Stage 7: Retrieval System**
- Multi-strategy retrieval engine:
  - **TF-IDF Search**: Keyword-based similarity
  - **Embedding Search**: Semantic similarity (when available)
  - **Hybrid Search**: Combined TF-IDF + embedding scoring
  - **Brand Filtering**: Filter results by car brand
  - Top-k result ranking with scores

### **Stage 8: RAG Pipeline**
- **Query Parser**: Extracts intent (search, summarize, compare), brands, and features
- **Retrieval**: Fetches relevant reviews using the retrieval system
- **Response Generation**: Template-based synthesis of retrieved context
- **Supported Query Types**:
  - Direct search: "fuel efficient family cars"
  - Brand-specific: "Best Toyota sedan for reliability"
  - Comparative: "Compare Toyota and Mazda for reliability"
  - Summarization: "Give me a summary of Subaru reviews"

---

## 📁 Project Structure

```
Car-review-sentiment-analysis-rag-nlp/
├── README.md                           # This file
├── requirements.txt                    # Python dependencies
├── scrape_car_reviews.py              # Web scraper (2,000 reviews from ProductReview.com.au)
│
├── Car_Review_NLP_Project/
│   ├── run_full_pipeline.py           # Master orchestrator for all 18 NLP tasks
│   │
│   ├── data/
│   │   ├── car_reviews.csv            # Raw scraped data (2,000 rows)
│   │   └── clean_car_reviews.csv      # Cleaned + feature-enriched data
│   │
│   ├── models/
│   │   ├── tfidf_vectorizer.joblib    # Fitted TF-IDF vectorizer
│   │   ├── tfidf_matrix.joblib        # Sparse TF-IDF matrix (2000 × 5000)
│   │   └── word2vec.model             # Word2Vec embeddings (optional)
│   │
│   ├── embeddings/
│   │   ├── document_embeddings_simple.npy    # (2000, 5000) TF-IDF embeddings
│   │   ├── document_embeddings.npy           # Alternative embedding format
│   │   └── word2vec_vectors.kv              # Word2Vec vocabulary
│   │
│   ├── outputs/
│   │   ├── figures/
│   │   │   ├── rating_distribution.png
│   │   │   ├── brand_distribution.png
│   │   │   ├── review_length_distribution.png
│   │   │   ├── reviews_per_year.png
│   │   │   ├── word_frequency.png
│   │   │   └── wordcloud.png
│   │   └── reports/
│   │       ├── task1_output.txt
│   │       └── [other task outputs]
│   │
│   └── src/
│       ├── __init__.py
│       ├── utils.py                   # Logging, data loading, model saving utilities
│       ├── preprocessing.py           # Task 1 & 3: Data loading & text preprocessing
│       ├── eda.py                     # Task 2: Exploratory data analysis
│       ├── feature_extraction.py      # Tasks 4-11: NLP feature extraction (spaCy)
│       ├── sentiment.py               # Task 12: Sentiment labeling
│       ├── vectorization.py           # Tasks 13-15: TF-IDF & embeddings
│       ├── retrieval.py               # Task 17: Retrieval system
│       └── rag.py                     # Task 18: RAG pipeline
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.14+ (tested on 3.14.3)
- macOS/Linux/Windows (cross-platform compatible)

### Installation

1. **Clone or navigate to the project directory:**
   ```bash
   cd /Users/dhruvpanchal/Car-review-sentiment-analysis-rag-nlp
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download spaCy model (required for NLP tasks):**
   ```bash
   python -m spacy download en_core_web_sm
   ```

### Running the Pipeline

**Option A: Run the complete pipeline (all 18 tasks):**
```bash
cd Car_Review_NLP_Project
python run_full_pipeline.py
```
Expected output: All 7/7 tasks pass, final message: `✓ GREEN FLAG: Your pipeline is ready for production!`

**Option B: Run individual modules:**
```bash
# Collect 2,000 reviews from ProductReview.com.au
python scrape_car_reviews.py

# Data preprocessing
cd Car_Review_NLP_Project
python src/preprocessing.py

# Exploratory data analysis
python src/eda.py

# Feature extraction
python src/feature_extraction.py

# Sentiment analysis
python src/sentiment.py

# Vectorization
python src/vectorization.py

# Retrieval system
python src/retrieval.py

# RAG pipeline
python src/rag.py
```

---

## 📊 Key Results & Statistics

| Metric | Value |
|--------|-------|
| **Total Reviews Scraped** | 2,000 |
| **Unique Car Brands** | 10 (Toyota, Mazda, Subaru, Honda, Mitsubishi, etc.) |
| **Average Review Length** | 1,043 characters |
| **Positive Reviews** | 1,462 (73.1%) |
| **Neutral Reviews** | 171 (8.6%) |
| **Negative Reviews** | 367 (18.4%) |
| **Sentences Extracted** | 21,176 |
| **Tokens Generated** | 344,091 |
| **Named Entities** | 18,703 |
| **Feature-Opinion Pairs** | 2,221 |
| **TF-IDF Matrix Dimensions** | 2,000 × 5,000 |
| **Average Pipeline Execution Time** | 2.7 minutes |

---

## 🔧 Key Technologies

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Web Scraping** | requests, BeautifulSoup | Collect reviews from ProductReview.com.au |
| **Data Processing** | pandas, numpy | Data manipulation and analysis |
| **NLP & Linguistics** | spaCy | Tokenization, POS tagging, lemmatization, NER |
| **Text Vectorization** | scikit-learn | TF-IDF vectorization |
| **Visualization** | matplotlib, seaborn, wordcloud | EDA charts and word clouds |
| **Model Storage** | joblib | Serialize and save ML models |
| **Embeddings** | gensim (optional) | Word2Vec embeddings |
| **Orchestration** | subprocess, logging | Pipeline execution and monitoring |

---

## 📝 Module Documentation

### `scrape_car_reviews.py`
**Purpose**: Web scraper for ProductReview.com.au car reviews  
**Target**: 2,000 reviews  
**Rate Limiting**: 1.2s delays, retry logic, rotating user agents  
**Output**: `car_reviews.csv` with columns: `review_text`, `rating`, `car_brand`, `car_model`, `date`

### `src/preprocessing.py`
**Tasks**: Load raw data | Text preprocessing  
**Features**:
- Loads `data/car_reviews.csv`
- Cleans text (lowercase, removes HTML/URLs/punctuation)
- Handles duplicates and missing values
- **Output**: `data/clean_car_reviews.csv` with `clean_review_text` column

### `src/eda.py`
**Task**: Exploratory Data Analysis  
**Outputs**: 6 visualizations saved to `outputs/figures/`
- Rating distribution
- Brand distribution
- Review length histogram
- Reviews per year timeline
- Top-20 word frequency
- Word cloud

### `src/feature_extraction.py`
**Tasks**: Sentence segmentation, tokenization, stopword removal, POS tagging, lemmatization, phrase matching, information extraction, NER  
**NLP Engine**: spaCy  
**Output**: `clean_car_reviews.csv` enriched with 8 new feature columns

### `src/sentiment.py`
**Task**: Sentiment labeling  
**Mapping**:
- Ratings 1-2 → negative (0)
- Rating 3 → neutral (1)
- Ratings 4-5 → positive (2)
**Output**: New columns `sentiment_label` and `sentiment_encoded`

### `src/vectorization.py`
**Tasks**: TF-IDF vectorization, document embeddings  
**Outputs**:
- `models/tfidf_vectorizer.joblib`
- `models/tfidf_matrix.joblib` (sparse, 2000 × 5000)
- `embeddings/document_embeddings_simple.npy` (dense, 2000 × 5000)

### `src/retrieval.py`
**Task**: Retrieval system with multi-strategy search  
**Methods**:
- `search_tfidf(query, top_k=5)` - TF-IDF keyword search
- `search_embedding(query, top_k=5)` - Embedding-based semantic search
- `search_hybrid(query, top_k=5)` - Combined TF-IDF + embedding
- Brand filtering supported
**Output**: DataFrames with ranking, score, review details

### `src/rag.py`
**Task**: Retrieval-Augmented Generation pipeline  
**Components**:
- QueryParser: Intent detection (search, summarize, compare)
- ReviewRetriever: Multi-strategy retrieval
- ContextBuilder: Assembles retrieved context
- ResponseGenerator: Template-based answer synthesis
**Supported Queries**: Search, brand-specific, comparative, summarization

### `run_full_pipeline.py`
**Purpose**: Master orchestrator for all 18 NLP pipeline tasks  
**Execution**:
- Runs all modules sequentially via subprocess isolation
- Provides detailed pass/fail reporting
- Execution time tracking
- Summary statistics

---

## ⚙️ Dependencies

All required packages are listed in `requirements.txt`. Key dependencies:

```
pandas>=1.5.0              # Data manipulation
numpy>=1.23.0              # Numerical computing
requests>=2.28.0           # HTTP library for web scraping
beautifulsoup4>=4.11.0     # HTML parsing
spacy>=3.5.0               # NLP pipeline (requires en_core_web_sm model)
scikit-learn>=1.1.0        # Machine learning and vectorization
matplotlib>=3.6.0          # Plotting library
seaborn>=0.12.0            # Statistical visualization
wordcloud>=1.9.0           # Word cloud generation
joblib>=1.2.0              # Model persistence
scipy>=1.9.0               # Scientific computing
gensim>=4.1.0              # Word embeddings (optional)
```

---

## 🎯 Pipeline Execution Status

**Latest Run: 2026-07-13**

| Task | Component | Status | Time |
|------|-----------|--------|------|
| Task 1-3 | Data Loading & Preprocessing | ✅ PASS | ~1s |
| Task 2 | EDA (6 visualizations) | ✅ PASS | ~3s |
| Task 4-11 | NLP Feature Extraction | ✅ PASS | ~2.5 min |
| Task 12 | Sentiment Labeling | ✅ PASS | ~1s |
| Task 13-15 | Vectorization & Embeddings | ✅ PASS | ~2s |
| Task 17 | Retrieval System | ✅ PASS | ~1s |
| Task 18 | RAG Pipeline | ✅ PASS | ~3s |
| **TOTAL** | **All Tasks** | **✅ 7/7 PASS** | **2.7 min** |

---

## 🔍 Usage Examples

### Example 1: Simple Review Search
```python
from src.retrieval import ReviewRetriever
import pandas as pd

df = pd.read_csv('data/clean_car_reviews.csv')
retriever = ReviewRetriever(df)

results = retriever.search("fuel efficient family car", top_k=5, method="hybrid")
print(results)
```

### Example 2: Brand-Specific Query
```python
# Find Toyota reviews about reliability
toyota_results = retriever.search(
    "reliable comfortable sedan",
    top_k=3,
    brand_filter="Toyota",
    method="tfidf"
)
print(toyota_results)
```

### Example 3: RAG Pipeline
```python
from src.rag import RAGPipeline

rag = RAGPipeline(df)

# Query 1: Search
answer1 = rag.ask("What are the best fuel-efficient cars?")

# Query 2: Brand comparison
answer2 = rag.ask("Compare Toyota and Mazda for reliability")

# Query 3: Summary
answer3 = rag.ask("Give me a summary of Subaru reviews")

print(answer1)
print(answer2)
print(answer3)
```

---

## 🛠 Troubleshooting

### Issue: spaCy model not found
**Solution**: Download the model manually
```bash
python -m spacy download en_core_web_sm
```

### Issue: "gensim" import error
**Status**: Expected on Python 3.14 (C extension incompatibility). Pipeline falls back to TF-IDF embeddings automatically. No action needed.

### Issue: Memory error on large datasets
**Solution**: Reduce dataset size by modifying `TARGET_REVIEWS` in `scrape_car_reviews.py`

### Issue: HTTP 429 errors during scraping
**Solution**: Increase `REQUEST_DELAY_SECONDS` in `scrape_car_reviews.py` (default: 1.2s)

---

## 📄 License & Attribution

This project is developed for educational and research purposes. ProductReview.com.au data is scraped respectfully within their terms of service.

---

## 👥 Author & Date

**Project**: Car Review Sentiment Analysis & RAG NLP Pipeline  
**Date**: 2026-07-13  
**Team**: NLP Project Team  
**Status**: ✅ Production Ready
