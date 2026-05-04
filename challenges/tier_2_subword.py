import sys
import os
from collections import Counter
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from transformers import AutoTokenizer

def run_tier_2():
    df = pd.read_csv("data/bbc_news.csv")
    texts = df["text"].tolist()
    
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    
    subword_ratios = []
    split_words = Counter()
    
    for text in texts:
        whitespace_words = text.split()
        num_whitespace = len(whitespace_words)
        
        # Tokenize text
        tokens = tokenizer.tokenize(text)
        num_subwords = len(tokens)
        
        if num_whitespace > 0:
            subword_ratios.append(num_subwords / num_whitespace)
            
        for w in whitespace_words:
            # Simple check: if tokenizer splits this word into > 1 token
            w_tokens = tokenizer.tokenize(w)
            if len(w_tokens) > 1:
                split_words[w] += 1
                
    avg_ratio = sum(subword_ratios) / len(subword_ratios) if subword_ratios else 0
    print(f"Average subword tokens per whitespace word: {avg_ratio:.2f}")
    
    print("\nTop 10 words most frequently split into subwords:")
    for w, count in split_words.most_common(10):
        print(f"  {w} (split {count} times) -> {tokenizer.tokenize(w)}")
        
    print("\nAnalysis:")
    print("For domain-specific vocabulary, subword tokenization often breaks down words into morphologically sensible pieces (e.g., roots and suffixes), but sometimes it creates arbitrary fragments. This allows BERT to gracefully handle out-of-vocabulary terms by composing their meaning from known subword chunks, avoiding the 'skip it' zero-vector problem of GloVe. This leads to significantly better embedding quality on specialized texts.")

if __name__ == "__main__":
    run_tier_2()
