import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import euclidean_distances, cosine_similarity
from embeddings_lab import (
    build_tfidf, compute_tfidf_similarity, load_glove, text_to_glove, extract_bert_embedding
)

def normalize(matrix):
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1e-9
    return matrix / norms

def run_tier_1():
    import torch
    from transformers import AutoTokenizer, AutoModel

    df = pd.read_csv("data/bbc_news.csv")
    texts = df["text"].tolist()[:50] # Subset for speed
    queries = [df[df["category"] == cat]["text"].iloc[0] for cat in df["category"].unique()]
    texts = list(set(texts + queries))
    
    tfidf_matrix, _ = build_tfidf(texts)
    tfidf_dense = tfidf_matrix.toarray()
    
    glove = load_glove("data/glove_50k_50d.txt")
    glove_matrix = np.array([text_to_glove(t, glove) for t in texts])
    
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = AutoModel.from_pretrained("distilbert-base-uncased")
    model.eval()
    bert_matrix = np.array([extract_bert_embedding(t, tokenizer, model) for t in texts])
    
    # Normalization
    tfidf_norm = normalize(tfidf_dense)
    glove_norm = normalize(glove_matrix)
    bert_norm = normalize(bert_matrix)
    
    for method, raw_mat, norm_mat in [("TF-IDF", tfidf_dense, tfidf_norm), ("GloVe", glove_matrix, glove_norm), ("BERT", bert_matrix, bert_norm)]:
        print(f"\n--- {method} ---")
        cos_sim = cosine_similarity(raw_mat)
        euc_dist = euclidean_distances(norm_mat)
        
        for q in queries:
            try:
                q_idx = texts.index(q)
            except ValueError:
                continue
                
            c_sim = cos_sim[q_idx].copy()
            c_sim[q_idx] = -1
            top_cos = np.argsort(c_sim)[::-1][:3]
            
            e_dist = euc_dist[q_idx].copy()
            e_dist[q_idx] = np.inf
            top_euc = np.argsort(e_dist)[:3]
            
            if list(top_cos) != list(top_euc):
                print(f"Mismatch for query: {q[:30]}...")
                print(f"  Cosine: {[texts[i][:20] for i in top_cos]}")
                print(f"  Euclidean: {[texts[i][:20] for i in top_euc]}")
            
    print("\nNote: When vectors are L2-normalized, euclidean distance is monotonically related to cosine similarity. Thus, ranking should be identical.")

if __name__ == "__main__":
    run_tier_1()
