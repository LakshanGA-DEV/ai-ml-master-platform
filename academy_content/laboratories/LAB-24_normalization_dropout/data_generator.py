import random

def example_batch(seed=7):
    rng=random.Random(seed)
    return [[rng.uniform(-2,2)+i for i in range(3)] for _ in range(4)]

