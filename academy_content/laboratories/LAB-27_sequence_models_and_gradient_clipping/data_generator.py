"""Deterministic toy sequence examples; no network or randomness."""
def example():
    return {'inputs':[2.,4.], 'mask':[True,True], 'weights':{'wx':1.,'wh':.5},'clipping_input':[3.,4.]}
