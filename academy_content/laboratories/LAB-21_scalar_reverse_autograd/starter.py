class Value:
    def __init__(self, data, children=()):
        self.data=float(data)
        self.grad=0.0
        self._prev=tuple(children)

    def __add__(self, other):
        # TODO: create output node and local addition derivative
        raise NotImplementedError
    __radd__=__add__

    def __mul__(self, other):
        # TODO: create output node and local multiplication derivative
        raise NotImplementedError
    __rmul__=__mul__

    def relu(self):
        # TODO: ReLU forward plus chosen zero subgradient
        raise NotImplementedError

    def backward(self):
        # TODO: topological reverse pass and accumulate gradients
        raise NotImplementedError
