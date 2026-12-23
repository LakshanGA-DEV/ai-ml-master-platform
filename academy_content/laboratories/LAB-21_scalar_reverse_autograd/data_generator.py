import random

def seeded_points(seed=2121):
    rng=random.Random(seed)
    return [rng.uniform(-4,4) for _ in range(5)]

def finite_difference(f,x,epsilon=1e-5):
    return (f(x+epsilon)-f(x-epsilon))/(2*epsilon)
