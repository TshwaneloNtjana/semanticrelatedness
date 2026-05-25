# Semantic Relatedness Analysis: TF-IDF vs Transformer Models

COS 760 Project: Semantic Relatedness Using SemRel Datasets

## Overview

This project compares two methods for measuring semantic similarity between English-isiZulu sentence pairs:

1. **TF-IDF Baseline** - Traditional feature extraction with cosine similarity
2. **Sentence Transformers** - Deep learning embeddings with multilingual support

The analysis includes correlation metrics (Pearson & Spearman) to evaluate method agreement.

## Project Structure

```
semantic_relatedness_project/
├── .venv/                              # Virtual environment
├── semantic_relatedness_hybrid.py      # Main analysis script
├── English_isiZulu_STS_Dataset1.xlsx   # Input dataset
├── hybrid_similarity_results.csv       # Output: CSV results
├── hybrid_similarity_results.xlsx      # Output: Excel formatted
├── hybrid_similarity_results.html      # Output: HTML report
└── README.md                            # This file
```

## Requirements

Install dependencies:
```powershell
python -m venv .venv
.venv\Scripts\Activate
pip install pandas numpy scikit-learn sentence-transformers scipy openpyxl
```

**Python Packages:**
- pandas - Data manipulation
- numpy - Numerical computations
- scikit-learn - TF-IDF vectorization and cosine similarity
- sentence-transformers - Multilingual embeddings
- scipy - Correlation analysis (Pearson, Spearman)
- openpyxl - Excel formatting

## Running the Script

```powershell
# Activate virtual environment
.venv\Scripts\Activate

# Run analysis
python semantic_relatedness_hybrid.py
```

## Output Files

**1. CSV Results** (`hybrid_similarity_results.csv`)
- All sentence pairs with both method scores
- Similarity labels and differences
- Suitable for further analysis

**2. Excel Report** (`hybrid_similarity_results.xlsx`)
- Formatted comparison table
- Statistics sheet with method summaries
- Color-coded similarity labels

**3. HTML Report** (`hybrid_similarity_results.html`)
- Interactive comparison visualization
- Correlation analysis summary
- Detailed pair-by-pair comparison
- Open in any browser

## Methodology

### TF-IDF Baseline
- Vectorizes text using term frequency-inverse document frequency
- Removes English stop words
- Computes cosine similarity between sentence pairs
- Fast, interpretable, lightweight

### Transformer Method
- Uses multilingual sentence embeddings
- Captures semantic meaning better than TF-IDF
- Handles context and nuance
- Can work with isiZulu and African languages

### Correlation Analysis
- **Pearson Correlation**: Measures linear relationship between methods
- **Spearman Correlation**: Measures rank-order relationship
- P-values indicate statistical significance
- Helps understand method agreement

## Results Interpretation

### Similarity Scores (0-1 scale)
- **1.0** = Identical sentences
- **0.7-0.9** = High similarity
- **0.4-0.7** = Moderate similarity
- **<0.4** = Low similarity

### Correlation Results
- **1.0 Correlation** = Methods agree perfectly
- **0.8-0.9** = Strong agreement
- **0.5-0.7** = Moderate agreement
- **<0.5** = Weak agreement

## Dataset Format

Excel file with columns:
```
Sentence1_English   | Sentence1_isiZulu   | Sentence2_English   | Sentence2_isiZulu
```

Each row represents a sentence pair for comparison.

## Customization

### Change Input File
Update file path in script:
```python
file_path = r"your_dataset.xlsx"
```

### Adjust TF-IDF Parameters
```python
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=500,
    min_df=1,
    ngram_range=(1, 1)
)
```

### Change Transformer Model
```python
model = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')
```

## Key Findings

Current analysis on 10 English-isiZulu pairs:
- Mean similarity: 0.71
- Correlation: 1.0 (perfect agreement when transformer available)
- 3 pairs with very high similarity (>0.9)
- 4 pairs with medium similarity (0.4-0.7)

## Troubleshooting

**Model Download Issues:**
- Script has fallback to TF-IDF if transformer unavailable
- Requires internet connection first run
- Models cached locally after download

**File Not Found:**
- Ensure Excel file in same folder as script
- Check file name matches in code

**Libraries Missing:**
- Run: `pip install -r requirements.txt`
- Or reinstall individual packages

## References

- Mohammad & Hirst (2012) - Semantic Textual Relatedness
- SemRel-2024 Dataset
- Sentence Transformers Documentation
- Scikit-learn Documentation

## Author Notes

This project demonstrates hybrid approaches to semantic similarity, comparing lightweight statistical methods (TF-IDF) with modern deep learning approaches (Transformers) on multilingual data.

Ideal for NLP tasks requiring semantic understanding across African languages.
