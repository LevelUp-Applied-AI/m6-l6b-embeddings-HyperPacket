import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
import torch
from transformers import AutoTokenizer, AutoModel
import os
import random

# Ensure reproducible results
np.random.seed(42)
random.seed(42)
torch.manual_seed(42)

def load_glove(filepath):
    glove = {}
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if parts:
                word = parts[0]
                vec = np.array([float(x) for x in parts[1:]])
                glove[word] = vec
    return glove

def extract_bert_embedding(text, tokenizer, model):
    enc = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
    with torch.no_grad():
        outputs = model(**enc)
    last_hidden = outputs.last_hidden_state  # (1, seq, 768)
    mask = enc["attention_mask"].unsqueeze(-1).float()  # (1, seq, 1)
    embedding = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
    return embedding.squeeze(0).numpy()

def main():
    # 1. Word Embeddings Visualization
    print("Loading GloVe...")
    glove = load_glove("data/glove_50k_50d.txt")
    
    # 5 semantic categories mirroring BBC News or general distinct topics
    categories = {
        "Business": ["money", "market", "stock", "economy", "bank", "trade", "finance", "investment", "corporate", "profit", "price", "growth", "inflation", "currency", "debt", "business", "company", "industry", "tax", "budget", "executive", "ceo", "share", "fund", "wealth", "capital", "revenue", "loss", "earnings", "manager", "worker", "employment", "salary", "wage", "strike", "union", "consumer", "retail", "sales", "product"],
        "Entertainment": ["film", "movie", "music", "actor", "actress", "star", "director", "theatre", "cinema", "song", "album", "band", "singer", "pop", "rock", "art", "artist", "stage", "performance", "television", "tv", "show", "radio", "media", "broadcast", "celebrity", "hollywood", "award", "oscar", "concert", "dance", "festival", "comedy", "drama", "poetry", "literature", "book", "author", "writer", "novel"],
        "Politics": ["government", "president", "minister", "parliament", "election", "vote", "party", "law", "court", "judge", "justice", "police", "crime", "prison", "security", "military", "war", "army", "navy", "force", "weapon", "peace", "treaty", "nation", "state", "leader", "mayor", "governor", "council", "campaign", "candidate", "poll", "policy", "debate", "crisis", "protest", "reform", "rights", "citizen", "border"],
        "Sport": ["sport", "game", "team", "player", "match", "club", "league", "cup", "final", "champion", "victory", "defeat", "goal", "score", "points", "coach", "manager", "stadium", "fan", "football", "soccer", "tennis", "golf", "cricket", "rugby", "basketball", "baseball", "race", "track", "olympic", "medal", "athlete", "fitness", "training", "injury", "season", "title", "tournament", "pitch", "referee"],
        "Tech": ["computer", "internet", "software", "network", "digital", "technology", "tech", "user", "data", "system", "online", "web", "site", "email", "mobile", "phone", "device", "screen", "video", "console", "app", "code", "program", "file", "server", "database", "virus", "security", "hacker", "cyber", "broadband", "connection", "link", "speed", "memory", "chip", "processor", "hardware", "innovation", "algorithm"]
    }
    
    words = []
    labels = []
    vectors = []
    
    for category, word_list in categories.items():
        for word in word_list:
            if word in glove:
                words.append(word)
                labels.append(category)
                vectors.append(glove[word])
            else:
                print(f"Warning: Word '{word}' not in GloVe vocabulary.")

    vectors = np.array(vectors)
    
    print("Running t-SNE for word embeddings...")
    # perplexity=15 is a good balance for 200 points
    tsne_word = TSNE(n_components=2, perplexity=15, random_state=42)
    vectors_2d = tsne_word.fit_transform(vectors)
    
    df_words = pd.DataFrame({
        "x": vectors_2d[:, 0],
        "y": vectors_2d[:, 1],
        "Category": labels,
        "Word": words
    })
    
    plt.figure(figsize=(12, 8))
    sns.scatterplot(data=df_words, x="x", y="y", hue="Category", palette="tab10", s=60, alpha=0.8)
    
    # Annotate notable words (randomly or manually selected)
    notable_words = ["money", "movie", "president", "soccer", "internet", "inflation", "oscar", "army", "olympic", "hacker", "software", "capital", "concert", "election", "goal", "bank", "film", "law", "stadium", "computer"]
    for i in range(len(df_words)):
        if df_words.iloc[i]["Word"] in notable_words:
            plt.annotate(df_words.iloc[i]["Word"], (df_words.iloc[i]["x"], df_words.iloc[i]["y"]), 
                         xytext=(5, 5), textcoords='offset points', fontsize=9, alpha=0.9,
                         arrowprops=dict(arrowstyle="-", color='gray', lw=0.5))
            
    plt.title("t-SNE Projection of Word Embeddings (GloVe 50d)")
    plt.legend(title="Semantic Category")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("word_embeddings.png", dpi=300, bbox_inches='tight')
    print("Saved word_embeddings.png")
    
    # 2. Document Embeddings Visualization
    print("Loading BBC News data...")
    df = pd.read_csv("data/bbc_news.csv")
    
    # Select 20 articles, 4 from each category
    sampled_docs = pd.concat([df[df["category"] == cat].sample(4, random_state=42) for cat in df["category"].unique()]).reset_index(drop=True)
    
    print("Loading DistilBERT...")
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = AutoModel.from_pretrained("distilbert-base-uncased")
    model.eval()
    
    doc_vectors = []
    doc_labels = []
    doc_texts = []
    
    for _, row in sampled_docs.iterrows():
        text = row["text"]
        cat = row["category"]
        emb = extract_bert_embedding(text, tokenizer, model)
        doc_vectors.append(emb)
        doc_labels.append(cat)
        # Clean text for annotation (replace newlines)
        clean_text = " ".join(text.split())
        doc_texts.append(clean_text[:30] + "...")
        
    doc_vectors = np.array(doc_vectors)
    
    print("Running t-SNE for document embeddings...")
    # perplexity=5 is good for a small number of points (20)
    tsne_doc = TSNE(n_components=2, perplexity=5, random_state=42)
    doc_vectors_2d = tsne_doc.fit_transform(doc_vectors)
    
    df_docs = pd.DataFrame({
        "x": doc_vectors_2d[:, 0],
        "y": doc_vectors_2d[:, 1],
        "Category": doc_labels,
        "Text": doc_texts
    })
    
    plt.figure(figsize=(10, 7))
    sns.scatterplot(data=df_docs, x="x", y="y", hue="Category", palette="Set2", s=100, alpha=0.9)
    
    # Annotate each document
    for i in range(len(df_docs)):
        plt.annotate(df_docs.iloc[i]["Text"], (df_docs.iloc[i]["x"], df_docs.iloc[i]["y"]), 
                     xytext=(5, 5), textcoords='offset points', fontsize=8, alpha=0.8,
                     bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.6))
        
    plt.title("t-SNE Projection of BBC News Articles (DistilBERT)")
    plt.legend(title="BBC News Category")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("doc_embeddings.png", dpi=300, bbox_inches='tight')
    print("Saved doc_embeddings.png")

if __name__ == "__main__":
    main()
