def chain_output(x, weights):
    # TODO: forward scalar chain
    raise NotImplementedError

def chain_input_gradient(weights):
    # TODO: analytical derivative with respect to chain input x
    raise NotImplementedError

def clip_global_norm(grads,max_norm,eps=1e-12):
    # TODO: preserve direction while limiting Euclidean norm
    raise NotImplementedError

def central_difference(f,x,h=1e-5):
    # TODO: approximate derivative numerically
    raise NotImplementedError

