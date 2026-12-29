"""Single machine, all jobs available now. Minimize mean completion time."""

import random

MAX_MEAN = 1e-9
MAX_GROUP = 1e-9
SCOPE = "Positive integer durations, 4-48 jobs, equal weights, no release times or setup costs."


def cost(jobs, order):
    return sum((len(jobs) - k) * jobs[i] for k, i in enumerate(order))


def cases(split, seed):
    rng = random.Random(seed)
    for n in ([4, 12] if split == "dev" else [16, 48]):
        for _ in range(32):
            jobs = [rng.randint(1, 50) for _ in range(n)]
            optimum = sum((len(jobs) - k) * d for k, d in enumerate(sorted(jobs)))
            yield str(n), jobs, optimum


def loss(jobs, optimum, order):
    if (type(order) is not list or any(type(i) is not int for i in order)
            or sorted(order) != list(range(len(jobs)))):
        raise ValueError("expected a permutation of job indices")
    return (cost(jobs, order) - optimum) / optimum
