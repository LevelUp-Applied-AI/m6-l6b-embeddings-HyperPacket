import pandas as pd
from embeddings_lab import load_glove

df = pd.read_csv("data/bbc_news.csv")
texts = df["text"].tolist()
glove = load_glove("data/glove_50k_50d.txt")

vocab = set()
for t in texts:
    vocab.update(t.lower().split())
    
oov_words = [w for w in vocab if w not in glove]
oov_rate = len(oov_words) / len(vocab)
print(f"Total words: {len(vocab)}, OOV words: {len(oov_words)}, OOV rate: {oov_rate:.2%}")
print(f"Sample OOV: {list(oov_words)[:20]}")
