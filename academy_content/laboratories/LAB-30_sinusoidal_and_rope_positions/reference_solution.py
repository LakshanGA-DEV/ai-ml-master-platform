"""Sinusoidal absolute encodings and RoPE pair rotations."""
import math

def _check(position,d,base):
    if not isinstance(d,int) or d<2 or d%2:raise ValueError('even positive dim >=2 required')
    if position<0 or base<=1:raise ValueError('invalid position/base')

def sinusoidal_position(position,dim,base=10000.0):
    _check(position,dim,base)
    out=[]
    for i in range(0,dim,2):
        angle=position/(base**(i/dim))
        out.extend([math.sin(angle),math.cos(angle)])
    return out

def rope_rotate(vector,position,base=10000.0):
    dim=len(vector);_check(position,dim,base)
    out=[]
    for i in range(0,dim,2):
        angle=position/(base**(i/dim))
        c,s=math.cos(angle),math.sin(angle)
        x,y=float(vector[i]),float(vector[i+1])
        out.extend([x*c-y*s,x*s+y*c])
    return out

def dot(a,b):
    if len(a)!=len(b):raise ValueError('mismatched lengths')
    return sum(x*y for x,y in zip(a,b))

def norm_sq(vector):return dot(vector,vector)
