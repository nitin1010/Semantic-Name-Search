# 🔍 Semantic Name Search

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-green)](https://github.com/facebookresearch/faiss)

A semantic name matching system that finds phonetically similar names using vector embeddings and FAISS similarity search.

## Technologies Used

- **Vector Search**: FAISS (Facebook AI Similarity Search)
- **Embeddings**: Sentence Transformers (all-MiniLM-L6-v2)
- **Language**: Python 3.8+
- **Dependencies**: numpy, faiss-cpu, sentence-transformers, pickle

## Techniques and Methods

### Vector Similarity Search
- **Semantic Embeddings**: Convert names to 384-dimensional vectors using sentence-transformers
- **Cosine Similarity**: FAISS IndexFlatIP for fast similarity computation
- **Normalization**: L2 normalization of embeddings for accurate similarity scoring
- **Phonetic Matching**: Captures sound-based similarities beyond exact string matching

### Search Implementation
- **Persistent Indexing**: Built-once FAISS index stored locally for fast subsequent searches
- **Real-time Query**: Instant embedding and similarity search for user input
- **Ranked Results**: Top-K results with similarity scores (0-100%)
- **Input Validation**: Sanitization and validation of name inputs

### Dataset
- **Indian Names**: Curated list of phonetically similar names (Geetha/Gita, Karthik/Kartik, etc.)
- **Variations**: Multiple spelling variations for each name base
- **79 Total Names**: Covering common Indian name variations

## Features

- **Semantic Search**: Finds similar-sounding names regardless of spelling variations
- **Fast Retrieval**: Sub-second search across entire name database
- **Similarity Scoring**: Percentage-based similarity scores for ranking
- **Persistent Storage**: Index built once, reused for all searches
- **Interactive CLI**: Command-line interface for real-time name matching

## How to Run

### Quick Setup
```bash
git clone https://github.com/your-username/vector-name-matcher.git
cd vector-name-matcher
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python name_matcher.py