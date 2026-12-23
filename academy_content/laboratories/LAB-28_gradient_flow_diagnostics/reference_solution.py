import math

def chain_output(x, weights):
    y=float(x)
    for weight in weights:y*=weight
    return y

def chain_input_gradient(weights):
    grad=1.0
    for weight in weights:grad*=weight
    return grad

def clip_global_norm(grads, max_norm, eps=1e-12):
    if max_norm<=0:raise ValueError('max_norm must be positive')
    norm=math.sqrt(sum(float(g)**2 for g in grads))
    factor=min(1.0,max_norm/(norm+eps)) if norm>max_norm else 1.0
    return [float(g)*factor for g in grads]

def central_difference(f,x,h=1e-5):
    if h<=0:raise ValueError('h must be positive')
    return (f(x+h)-f(x-h))/(2*h)

