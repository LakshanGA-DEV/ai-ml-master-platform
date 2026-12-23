import math
import random

def layer_norm_rows(rows, eps=1e-5):
    output=[]
    for row in rows:
        if not row: raise ValueError('empty row')
        mean=sum(row)/len(row)
        var=sum((x-mean)**2 for x in row)/len(row)
        output.append([(x-mean)/math.sqrt(var+eps) for x in row])
    return output

def batch_norm_features(rows, eps=1e-5):
    if not rows or not rows[0]: raise ValueError('empty input')
    width=len(rows[0])
    if any(len(r)!=width for r in rows):raise ValueError('ragged matrix')
    means=[sum(row[j] for row in rows)/len(rows) for j in range(width)]
    vars_=[sum((row[j]-means[j])**2 for row in rows)/len(rows) for j in range(width)]
    return [[(row[j]-means[j])/math.sqrt(vars_[j]+eps) for j in range(width)] for row in rows]

def inverted_dropout(rows, p=0.5, seed=7, training=True):
    if not (0<=p<1): raise ValueError('p must lie in [0,1)')
    if not training: return [row[:] for row in rows]
    rng=random.Random(seed)
    return [[x/(1-p) if rng.random()>=p else 0.0 for x in row] for row in rows]

