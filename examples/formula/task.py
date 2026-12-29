"""Synthetic signed scalar regression with a magnitude shift."""

import math
import random

MAX_MEAN = 1e-8
MAX_GROUP = 1e-7
SCOPE = "Finite scalar inputs, |x| <= 10, noiseless synthetic data. Revalidate on noise or unit changes."


def cases(split, seed):
    rng = random.Random(seed)
    for group, low, high in [("near", 0, 1), ("far", 1, 3) if split == "dev" else ("far", 3, 10)]:
        for _ in range(48):
            x = rng.choice([-1, 1]) * rng.uniform(low, high)
            yield group, x, 2 * x + 0.5 * x * abs(x)


def loss(x, target, y):
    if type(y) not in (float, int) or not -1e6 <= y <= 1e6 or not math.isfinite(y):
        raise ValueError("expected bounded scalar")
    return abs(target - y)
