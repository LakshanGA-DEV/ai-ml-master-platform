def stable_softmax(scores,allowed=None):
    # TODO: subtract maximum over allowed scores, normalize and zero forbidden keys.
    raise NotImplementedError

def attention(q,k,v,causal=True,key_valid=None):
    # TODO: implement scaled Q K^T, masking and weighted V aggregation.
    raise NotImplementedError

def residual(a,b):
    # TODO: shape-check and elementwise add vectors.
    raise NotImplementedError

def layer_norm(x,eps=1e-5):
    # TODO: normalize per token using population variance.
    raise NotImplementedError
