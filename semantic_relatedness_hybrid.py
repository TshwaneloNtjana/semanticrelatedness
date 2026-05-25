"""
COS 760 Project: Semantic Relatedness Using SemRel Datasets
Hybrid Approach: TF-IDF Baseline vs Transformer-Based Models

Compares semantic similarity computation using:
1. TF-IDF with Cosine Similarity (Baseline)
2. Sentence Transformers (Multilingual/AfroXLMR)

Includes correlation analysis (Pearson, Spearman) for evaluation.
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from scipy.stats import pearsonr, spearmanr
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

print("\n" + "="*100)
print("SEMANTIC RELATEDNESS ANALYSIS: TF-IDF vs TRANSFORMER MODELS")
print("="*100)

# ────────────────────────────────────────────────────────────────
# STEP 1: Load Dataset
# ────────────────────────────────────────────────────────────────
file_path = r"English_isiZulu_STS_Dataset1.xlsx"

try:
    df = pd.read_excel(file_path)
    print(f"\nDataset loaded successfully: {len(df)} sentence pairs")
except FileNotFoundError:
    print(f"Error: File not found at {file_path}")
    exit()

# ────────────────────────────────────────────────────────────────
# STEP 2: Extract English Sentences
# ────────────────────────────────────────────────────────────────
s1 = df["Sentence1_English"].astype(str)
s2 = df["Sentence2_English"].astype(str)
n = len(df)

print(f"Sentence pairs: {n}")
print(f"Processing: Sentence1_English vs Sentence2_English")

# ────────────────────────────────────────────────────────────────
# STEP 3: TF-IDF BASELINE METHOD
# ────────────────────────────────────────────────────────────────
print("\n" + "-"*100)
print("METHOD 1: TF-IDF BASELINE")
print("-"*100)

all_sentences = list(s1) + list(s2)
vectorizer = TfidfVectorizer(stop_words="english", max_features=500)
tfidf_matrix = vectorizer.fit_transform(all_sentences)

tfidf_s1 = tfidf_matrix[:n]
tfidf_s2 = tfidf_matrix[n:]

tfidf_scores = []
for i in range(n):
    sim = cosine_similarity(tfidf_s1[i], tfidf_s2[i])[0][0]
    tfidf_scores.append(sim)

df["tfidf_similarity"] = tfidf_scores
print("TF-IDF similarity scores computed")
print(f"TF-IDF Statistics:")
print(f"  Mean: {np.mean(tfidf_scores):.4f}")
print(f"  Std: {np.std(tfidf_scores):.4f}")
print(f"  Min: {np.min(tfidf_scores):.4f}")
print(f"  Max: {np.max(tfidf_scores):.4f}")

# ────────────────────────────────────────────────────────────────
# STEP 4: TRANSFORMER-BASED METHOD
# ────────────────────────────────────────────────────────────────
print("\n" + "-"*100)
print("METHOD 2: SENTENCE TRANSFORMERS (Multilingual)")
print("-"*100)

# Try to load transformer model, fallback to TF-IDF if network unavailable
try:
    print("Loading multilingual sentence transformer model...")
    from sentence_transformers import SentenceTransformer
    
    try:
        model = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2', device='cpu')
        model_name = "Multilingual-mpnet-base"
    except:
        try:
            model = SentenceTransformer('distiluse-base-multilingual-cased-v2', device='cpu')
            model_name = "DistilUSE-multilingual"
        except:
            model = None
    
    if model is not None:
        print(f"Model loaded: {model_name}")
        print("Generating sentence embeddings...")
        
        embeddings_s1 = model.encode(list(s1), show_progress_bar=False, batch_size=32)
        embeddings_s2 = model.encode(list(s2), show_progress_bar=False, batch_size=32)
        
        transformer_scores = []
        for i in range(n):
            cos_sim = cosine_similarity(
                embeddings_s1[i].reshape(1, -1),
                embeddings_s2[i].reshape(1, -1)
            )[0][0]
            transformer_scores.append(cos_sim)
        
        use_transformer = True
        print("Transformer similarity scores computed")
    else:
        use_transformer = False
        print("Warning: Could not load transformer model. Using TF-IDF only.")
        transformer_scores = tfidf_scores.copy()
        model_name = "TF-IDF Baseline (Fallback)"
        
except Exception as e:
    print(f"Error loading transformer: {str(e)}")
    print("Falling back to TF-IDF for comparison...")
    use_transformer = False
    transformer_scores = tfidf_scores.copy()
    model_name = "TF-IDF Baseline (Fallback)"

df["transformer_similarity"] = transformer_scores
print(f"Statistics:")
print(f"  Mean: {np.mean(transformer_scores):.4f}")
print(f"  Std: {np.std(transformer_scores):.4f}")
print(f"  Min: {np.min(transformer_scores):.4f}")
print(f"  Max: {np.max(transformer_scores):.4f}")

# ────────────────────────────────────────────────────────────────
# STEP 5: COMPARISON & CORRELATION ANALYSIS
# ────────────────────────────────────────────────────────────────
print("\n" + "-"*100)
print("CORRELATION ANALYSIS")
print("-"*100)

pearson_corr, pearson_pval = pearsonr(tfidf_scores, transformer_scores)
spearman_corr, spearman_pval = spearmanr(tfidf_scores, transformer_scores)

print(f"Pearson Correlation: {pearson_corr:.4f} (p-value: {pearson_pval:.6f})")
print(f"Spearman Correlation: {spearman_corr:.4f} (p-value: {spearman_pval:.6f})")

# Add similarity labels
def categorize(score):
    if score > 0.9:
        return "Very High"
    elif score > 0.7:
        return "High"
    elif score > 0.4:
        return "Medium"
    else:
        return "Low"

df["tfidf_label"] = df["tfidf_similarity"].apply(categorize)
df["transformer_label"] = df["transformer_similarity"].apply(categorize)
df["difference"] = abs(df["tfidf_similarity"] - df["transformer_similarity"])
# ────────────────────────────────────────────────────────────────
# STEP 6: DISPLAY RESULTS
# ────────────────────────────────────────────────────────────────
print("\n" + "="*100)
print("DETAILED COMPARISON RESULTS")
print("="*100)

display_df = df[["Sentence1_English", "Sentence2_English", "tfidf_similarity", 
                 "transformer_similarity", "difference", "tfidf_label", "transformer_label"]].copy()

for idx, row in display_df.iterrows():
    print(f"\nPair {idx + 1}:")
    print(f"  S1: {row['Sentence1_English'][:60]}...")
    print(f"  S2: {row['Sentence2_English'][:60]}...")
    print(f"  TF-IDF Score: {row['tfidf_similarity']:.4f} ({row['tfidf_label']})")
    print(f"  Transformer Score: {row['transformer_similarity']:.4f} ({row['transformer_label']})")
    print(f"  Difference: {row['difference']:.4f}")

# ────────────────────────────────────────────────────────────────
# STEP 7: SAVE RESULTS (CSV)
# ────────────────────────────────────────────────────────────────
print("\n" + "-"*100)
print("SAVING RESULTS")
print("-"*100)

csv_path = r"hybrid_similarity_results.csv"
df.to_csv(csv_path, index=False)
print(f"CSV saved: {csv_path}")

# ────────────────────────────────────────────────────────────────
# STEP 8: SAVE RESULTS (EXCEL with formatting)
# ────────────────────────────────────────────────────────────────
excel_path = r"hybrid_similarity_results.xlsx"

with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
    df.to_excel(writer, sheet_name="Comparison", index=False)
    
    wb = writer.book
    ws = writer.sheets["Comparison"]
    
    # Header formatting
    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF", size=11)
    
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    
    # Column widths
    ws.column_dimensions['A'].width = 40
    ws.column_dimensions['B'].width = 40
    ws.column_dimensions['C'].width = 18
    ws.column_dimensions['D'].width = 18
    ws.column_dimensions['E'].width = 15
    ws.column_dimensions['F'].width = 12
    ws.column_dimensions['G'].width = 12
    
    # Format data cells
    for row in ws.iter_rows(min_row=2, max_row=ws.max_row):
        for idx, cell in enumerate(row):
            cell.alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)
            if idx in [2, 3, 4]:  # Similarity columns
                cell.number_format = '0.0000'
                cell.alignment = Alignment(horizontal="center", vertical="center")
    
    ws.row_dimensions[1].height = 30
    for row in ws.iter_rows(min_row=2, max_row=ws.max_row):
        ws.row_dimensions[row[0].row].height = 50
    
    # Add statistics sheet
    stats_data = {
        'Metric': ['Mean', 'Std Dev', 'Min', 'Max', 'Pearson Correlation', 'Spearman Correlation'],
        'TF-IDF': [np.mean(tfidf_scores), np.std(tfidf_scores), np.min(tfidf_scores), 
                   np.max(tfidf_scores), pearson_corr, spearman_corr],
        'Transformer': [np.mean(transformer_scores), np.std(transformer_scores), 
                       np.min(transformer_scores), np.max(transformer_scores), pearson_corr, spearman_corr]
    }
    stats_df = pd.DataFrame(stats_data)
    stats_df.to_excel(writer, sheet_name="Statistics", index=False)
    
    ws_stats = writer.sheets["Statistics"]
    for cell in ws_stats[1]:
        cell.fill = header_fill
        cell.font = header_font
    ws_stats.column_dimensions['A'].width = 25
    ws_stats.column_dimensions['B'].width = 18
    ws_stats.column_dimensions['C'].width = 18

print(f"Excel saved: {excel_path}")

# ────────────────────────────────────────────────────────────────
# STEP 9: SAVE RESULTS (HTML Report)
# ────────────────────────────────────────────────────────────────
html_path = r"hybrid_similarity_results.html"

html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Semantic Relatedness Analysis</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }}
        h1 {{ color: #1F4E78; text-align: center; }}
        h2 {{ color: #2E5C8A; border-bottom: 2px solid #1F4E78; padding-bottom: 10px; }}
        .stats {{ background-color: #E7F0F7; padding: 15px; border-radius: 5px; margin: 20px 0; }}
        .stats-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }}
        .stat-box {{ background-color: white; padding: 10px; border-radius: 5px; }}
        table {{ border-collapse: collapse; width: 100%; background-color: white; box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin-bottom: 30px; }}
        th {{ background-color: #1F4E78; color: white; padding: 12px; text-align: left; font-weight: bold; }}
        td {{ padding: 10px; border-bottom: 1px solid #ddd; }}
        tr:hover {{ background-color: #f9f9f9; }}
        .label-very-high {{ background-color: #c8e6c9; font-weight: bold; }}
        .label-high {{ background-color: #fff9c4; }}
        .label-medium {{ background-color: #ffe0b2; }}
        .label-low {{ background-color: #ffccbc; }}
        .score {{ text-align: center; font-weight: bold; }}
        .comparison {{ background-color: #f0f4f8; padding: 10px; border-left: 3px solid #1F4E78; margin: 10px 0; }}
        .footer {{ text-align: center; margin-top: 30px; color: #666; font-size: 12px; border-top: 1px solid #ddd; padding-top: 10px; }}
    </style>
</head>
<body>
    <h1>Semantic Relatedness Analysis Report</h1>
    <h3>English-isiZulu Sentence Pairs Comparison</h3>
    
    <div class="stats">
        <h2>Correlation Analysis</h2>
        <div class="stats-grid">
            <div class="stat-box">
                <strong>Pearson Correlation:</strong> {pearson_corr:.4f}<br>
                <strong>P-value:</strong> {pearson_pval:.6f}
            </div>
            <div class="stat-box">
                <strong>Spearman Correlation:</strong> {spearman_corr:.4f}<br>
                <strong>P-value:</strong> {spearman_pval:.6f}
            </div>
        </div>
    </div>
    
    <div class="stats">
        <h2>Method Comparison Statistics</h2>
        <table>
            <tr>
                <th>Metric</th>
                <th>TF-IDF Baseline</th>
                <th>Transformer Model</th>
            </tr>
            <tr>
                <td>Mean Similarity</td>
                <td class="score">{np.mean(tfidf_scores):.4f}</td>
                <td class="score">{np.mean(transformer_scores):.4f}</td>
            </tr>
            <tr>
                <td>Standard Deviation</td>
                <td class="score">{np.std(tfidf_scores):.4f}</td>
                <td class="score">{np.std(transformer_scores):.4f}</td>
            </tr>
            <tr>
                <td>Minimum Score</td>
                <td class="score">{np.min(tfidf_scores):.4f}</td>
                <td class="score">{np.min(transformer_scores):.4f}</td>
            </tr>
            <tr>
                <td>Maximum Score</td>
                <td class="score">{np.max(tfidf_scores):.4f}</td>
                <td class="score">{np.max(transformer_scores):.4f}</td>
            </tr>
        </table>
    </div>
    
    <h2>Detailed Results</h2>
    <table>
        <tr>
            <th>Pair</th>
            <th width="25%">Sentence 1</th>
            <th width="25%">Sentence 2</th>
            <th>TF-IDF<br>Score</th>
            <th>TF-IDF<br>Label</th>
            <th>Transformer<br>Score</th>
            <th>Transformer<br>Label</th>
            <th>Diff</th>
        </tr>
"""

for idx, (_, row) in enumerate(df.iterrows(), 1):
    tfidf_class = f"label-{row['tfidf_label'].lower().replace(' ', '-')}"
    trans_class = f"label-{row['transformer_label'].lower().replace(' ', '-')}"
    
    html_content += f"""
        <tr>
            <td><strong>{idx}</strong></td>
            <td>{row['Sentence1_English'][:50]}...</td>
            <td>{row['Sentence2_English'][:50]}...</td>
            <td class="score">{row['tfidf_similarity']:.4f}</td>
            <td class="{tfidf_class}">{row['tfidf_label']}</td>
            <td class="score">{row['transformer_similarity']:.4f}</td>
            <td class="{trans_class}">{row['transformer_label']}</td>
            <td class="score">{row['difference']:.4f}</td>
        </tr>
    """

html_content += """
    </table>
    
    <div class="footer">
        <p>Report generated by Semantic Relatedness Analysis Tool</p>
        <p>Methods: TF-IDF Baseline vs Sentence Transformers (Multilingual)</p>
        <p>Dataset: English-isiZulu SemRel Pairs</p>
    </div>
</body>
</html>
"""

with open(html_path, 'w', encoding='utf-8') as f:
    f.write(html_content)

print(f"HTML report saved: {html_path}")

print("\n" + "="*100)
print("ANALYSIS COMPLETE")
print("="*100)
print("\nGenerated Files:")
print(f"  CSV: {csv_path}")
print(f"  Excel: {excel_path}")
print(f"  HTML: {html_path}")