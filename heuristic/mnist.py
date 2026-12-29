"""Fit signed gradient histograms on MNIST and export a quantized stdlib classifier."""
import base64
import gzip
from functools import lru_cache

import numpy as np

BASE = "https://storage.googleapis.com/cvdf-datasets/mnist/"
HASHES = {
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}
FILES = {name: (BASE + name, sha) for name, sha in HASHES.items()}
MAX_MEAN = MAX_GROUP = .05
BUDGET = 6
SCOPE = ("MNIST 28x28 grayscale, white strokes on black. Flat 784 bytes or base64. "
         "Public test and reserved train[30000:40000], original and right shift. Revalidate on new writers or preprocessing.")


def versions():
    return {"numpy": np.__version__}


@lru_cache(maxsize=2)
def dataset(assets, split):
    prefix = "t10k" if split == "holdout" else "train"
    images = gzip.decompress((assets / f"{prefix}-images-idx3-ubyte.gz").read_bytes())
    labels = gzip.decompress((assets / f"{prefix}-labels-idx1-ubyte.gz").read_bytes())
    return (np.frombuffer(images, np.uint8, offset=16).reshape(-1, 28, 28),
            np.frombuffer(labels, np.uint8, offset=8))


def cases(split, seed, assets, trials):
    images, labels = dataset(assets, split)
    if split == "dev":
        indices = np.random.default_rng(seed).choice(np.arange(50000, 60000), 2000, replace=False)
        images, labels = images[indices], labels[indices]
    else:
        train, y = dataset(assets, "train")
        yield from pairs(train[30000:40000], y[30000:40000], "reserved_")
    yield from pairs(images, labels)


def pairs(images, labels, prefix=""):
    shifted = np.zeros_like(images)
    shifted[:, :, 1:] = images[:, :, :-1]
    for name, batch in (("clean", images), ("right1", shifted)):
        for x, y in zip(batch, labels, strict=True):
            yield prefix + name, base64.b64encode(x.tobytes()).decode(), int(y)


def loss(x, target, prediction):
    if type(prediction) is not int or not 0 <= prediction <= 9:
        raise ValueError("expected one digit")
    return int(target != prediction)


def features(images, cells, bins):
    # Match the scalar feature extraction in the exported solver.
    pixels = images.astype(np.int16)
    x = pixels[:, 1:-1, 2:] - pixels[:, 1:-1, :-2]
    y = pixels[:, 2:, 1:-1] - pixels[:, :-2, 1:-1]
    angles = np.arctan2(y.astype(float), x)
    directions = np.floor(angles * (bins / (2 * np.pi)) + .5).astype(int) % bins
    # Distribute a pixel over adjacent cells instead of jumping at cell boundaries.
    left, frac = np.divmod(np.arange(26) * (cells-1), 25)
    weights = [(left, 25-frac), (np.minimum(left+1, cells-1), frac)]
    size = cells * cells * bins
    hist = np.zeros(len(images)*size)
    intensity = (abs(x)+abs(y)).astype(float) / 625
    directions += np.arange(len(images))[:, None, None] * size
    for row, wy in weights:
        for col, wx in weights:
            index = (row[:, None] * cells + col[None, :]) * bins + directions
            strength = intensity * (wy[:, None] * wx[None, :])
            hist += np.bincount(index.ravel(), weights=strength.ravel(), minlength=len(hist))
    return np.sqrt(hist.reshape(len(images), size))


def fit(images, labels, cells, bins):
    size = cells * cells * bins
    gram = np.eye(size) * 100000
    rhs = np.zeros((size, 10))
    for i in range(0, len(images), 512):
        f = features(images[i:i+512], cells, bins)
        gram += f.T @ f
        rhs += f.T @ np.eye(10)[labels[i:i+512]]
    return np.linalg.solve(gram, rhs).T


PRELUDE = '''from base64 import b64decode, b85decode

def pixels(image):
    data = b64decode(image) if isinstance(image, str) else bytes(image)
    if len(data) != 784:
        raise ValueError("expected 28x28 grayscale bytes")
    return data
'''


def baseline(assets):
    images, labels = dataset(assets, "train")
    small = images[:10000].reshape(-1, 7, 4, 7, 4).mean(axis=(2, 4))
    centers = [small[labels[:10000] == i].mean(axis=0).round().astype(int).ravel().tolist()
               for i in range(10)]
    return PRELUDE + f'''
CENTERS = {centers!r}

def solve(image):
    p = pixels(image)
    a = [sum(p[i + 28*y + x] for x in range(4) for y in range(4))/16
         for i in range(784) if i%28%4 == 0 and i//28%4 == 0]
    return min(range(10), key=lambda d: sum((x-y)**2 for x,y in zip(a, CENTERS[d])))
'''


def classifier(cells, bins, weights, levels=127):
    coeff = np.rint(weights * (levels / np.abs(weights).max())).astype(np.int16) + levels
    if levels == 7:
        flat = coeff.ravel()
        coeff = flat[::2] * 16 + flat[1::2]
    packed = base64.b85encode(coeff.astype(np.uint8).tobytes())
    return PRELUDE + f'''
from math import atan2, sqrt, tau

C, B = {cells}, {bins}
W = b85decode({packed!r})
if {levels} == 7:
    W = [v for pair in W for v in (pair//16, pair%16)]

def neighbors(i):
    j, r = divmod(i*(C-1), 25)
    return [(j,25-r), (j+1,r)] if r else [(j,25)]

GRID = [neighbors(i) for i in range(26)]

def solve(image):
    p = pixels(image)
    h = [0] * (C*C*B)
    for row in range(26):
        for col in range(26):
            i = 29 + row*28 + col
            x, y = p[i+1]-p[i-1], p[i+28]-p[i-28]
            if x or y:
                bucket = int((atan2(y, x)*(B/tau)+.5)//1) % B
                strength = abs(x) + abs(y)
                for r, vy in GRID[row]:
                    for c, vx in GRID[col]:
                        h[(r*C+c)*B+bucket] += strength*vx*vy
    f = [sqrt(v) for v in h]
    # Every class has the same quantization offset and scale.
    return max(range(10), key=lambda d: sum(a*b for a,b in zip(f,W[d*len(f):(d+1)*len(f)])))
'''


def search(exp, assets, trial):
    images, labels = dataset(assets, "train")
    results = []
    for cells, bins in ((4, 8), (5, 8), (6, 8), (5, 12)):
        w = fit(images[:30000], labels[:30000], cells, bins)
        row = trial(exp, classifier(cells, bins, w), f"{cells}x{cells} cells, {bins} directions", 0)
        results.append((row, cells, bins, w))
    # Reserve a small margin for held-out data when minimizing serialized size.
    def rank(item):
        row = item[0]
        return max(0, row["worst_group"] - .032), row["bytes"], row["mean"]

    parent, c, b, w = min(results, key=rank)
    row = trial(exp, classifier(c, b, w, 7), "reduce weights to 4 bits", parent["id"])
    return min(results + [(row, c, b, w)], key=rank)[0]["id"]
