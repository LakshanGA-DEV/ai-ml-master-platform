"""Reference solutions for LAB-27; standard-library-only."""
import math

def rnn_states(xs, wx, wh, bias=0.0, h0=0.0, mask=None):
    if mask is None: mask=[True]*len(xs)
    if len(mask)!=len(xs): raise ValueError('mask length must match inputs')
    h=float(h0);out=[]
    for x,keep in zip(xs,mask):
        if keep: h=wx*float(x)+wh*h+bias
        out.append(h)
    return out

def gru_update(previous, candidate, retention_gate):
    if not 0<=retention_gate<=1: raise ValueError('gate out of [0,1]')
    return retention_gate*previous+(1-retention_gate)*candidate

def masked_mse(preds, targets, valid):
    if len(preds)!=len(targets) or len(valid)!=len(preds):raise ValueError('shape mismatch')
    values=[(float(p)-float(t))**2 for p,t,m in zip(preds,targets,valid) if m]
    if not values:raise ValueError('no valid targets')
    return sum(values)/len(values)

def clip_global_norm(gradients,max_norm):
    if not max_norm>0:raise ValueError('max_norm must be positive')
    norm=math.sqrt(sum(float(g)**2 for g in gradients))
    scale=min(1.0,max_norm/norm) if norm else 1.0
    return [float(g)*scale for g in gradients]
