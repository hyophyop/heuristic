"""Learn gains for a feedback controller in a scalar discrete-time simulator."""

import random

MAX_MEAN = 0.08
MAX_GROUP = 0.1
SCOPE = "Scalar simulation only. Initial error <= 1, actuator gain 0.6-1.4, no sensor noise."


def cases(split, seed):
    rng = random.Random(seed)
    ranges = [(0.85, 1), (1, 1.15)] if split == "dev" else [(0.6, 0.85), (1.15, 1.4)]
    for label, (lo, hi) in zip(("weak", "strong"), ranges):
        for _ in range(48):
            yield label, rng.uniform(-1, 1), rng.uniform(lo, hi)


def loss(initial_error, actuator_gain, gain):
    if type(gain) not in (int, float) or not 0 <= gain <= 1.4:
        raise ValueError("gain outside allowed interval")
    error = initial_error
    total = 0.0
    for _ in range(12):
        action = max(-0.5, min(0.5, -gain * error))
        error += actuator_gain * action
        total += abs(error)
    return total / 12
