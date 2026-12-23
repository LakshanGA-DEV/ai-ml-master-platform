"""Deterministic educational BPE on Unicode characters."""
from collections import Counter

def pair_counts(corpus):
    counts=Counter()
    for word in corpus:
        counts.update(zip(word,word[1:]))
    return dict(counts)

def merge_once(word,pair):
    out=[];i=0
    while i<len(word):
        if i+1<len(word) and (word[i],word[i+1])==tuple(pair):
            out.append(word[i]+word[i+1]);i+=2
        else:out.append(word[i]);i+=1
    return out

def train_bpe(words,num_merges):
    if num_merges<0:raise ValueError('negative merge count')
    corpus=[list(w) for w in words];merges=[]
    for _ in range(num_merges):
        counts=pair_counts(corpus)
        if not counts:break
        best=min(counts,key=lambda pair:(-counts[pair],pair))
        merges.append(best)
        corpus=[merge_once(w,best) for w in corpus]
    return merges

def encode_word(word,merges):
    tokens=list(word)
    for pair in merges:tokens=merge_once(tokens,pair)
    return tokens

def decode_word(tokens):return ''.join(tokens)
