"""Stable masked attention and minimal Transformer primitives."""
import math

def stable_softmax(scores,allowed=None):
    if allowed is None:allowed=[True]*len(scores)
    if len(scores)!=len(allowed):raise ValueError('mask shape mismatch')
    idx=[i for i,ok in enumerate(allowed) if ok]
    if not idx:raise ValueError('fully masked row')
    high=max(scores[i] for i in idx)
    weights=[math.exp(scores[i]-high) if i in idx else 0.0 for i in range(len(scores))]
    z=sum(weights)
    return [w/z for w in weights]

def attention(q,k,v,causal=True,key_valid=None):
    if not q or not k or len(k)!=len(v):raise ValueError('invalid token counts')
    d=len(q[0]);vd=len(v[0])
    if d==0 or vd==0 or any(len(x)!=d for x in q+k) or any(len(x)!=vd for x in v):raise ValueError('vector shape mismatch')
    if causal and len(q)!=len(k):raise ValueError('causal requires aligned self-attention tokens')
    if key_valid is None:key_valid=[True]*len(k)
    if len(key_valid)!=len(k):raise ValueError('mask shape mismatch')
    outputs=[];weights=[]
    for i,query in enumerate(q):
        scores=[sum(a*b for a,b in zip(query,key))/math.sqrt(d) for key in k]
        allowed=[bool(key_valid[j]) and (not causal or j<=i) for j in range(len(k))]
        p=stable_softmax(scores,allowed)
        weights.append(p)
        outputs.append([sum(p[j]*v[j][col] for j in range(len(k))) for col in range(vd)])
    return outputs,weights

def residual(a,b):
    if len(a)!=len(b):raise ValueError('residual mismatch')
    return [x+y for x,y in zip(a,b)]

def layer_norm(x,eps=1e-5):
    if not x or eps<=0:raise ValueError('invalid normalization')
    mean=sum(x)/len(x)
    var=sum((a-mean)**2 for a in x)/len(x)
    return [(a-mean)/math.sqrt(var+eps) for a in x]
