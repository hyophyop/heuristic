"""CPU MuJoCo evaluation of a compact 22-joint open-loop plan.

Scene, posture data and evaluation conventions: Trinkle23897/beating-neural-nets,
unitree/, revision specified below. No downloaded Python is executed.
"""
import ast
import math
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import mujoco as mj
import numpy as np

REV = "bbf62bc062c414a93d293769867ca0a9adfae2ae"
PATH = f"Trinkle23897/beating-neural-nets/{REV}/unitree"
FILES = {
    "scene.npz": (f"https://media.githubusercontent.com/media/{PATH}/scene.npz",
                  "04d32013c179d2f3272e0d4bb07e473465a25f9193ab30be94ae449903fd22cc"),
    "policy.txt": (f"https://raw.githubusercontent.com/{PATH}/365b.py",
                   "03f54aafa3c4c2de609832a572a0e46242929403bbbad74af00d6ce09f8cab3b"),
}
MAX_MEAN, MAX_GROUP = 0.5, 0.75
SCOPE = ("Simulation only. One noisy palm-frame observation, 22 joints, 50 Hz, fixed wrist. "
         "Reuses eight poses and the phase model family from " + PATH + "/365b.py. Revalidate on any plant change.")


def poses(path):
    literals = [n.value for n in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
                if isinstance(n, ast.Constant) and isinstance(n.value, str) and len(n.value) == 176]
    packed, = literals
    return [[round(((ord(c) + 26) % 226 - 127) * .014, 3) for c in packed[i::8]]
            for i in range(8)]


def policy(table, offset, height=0, angle=0):
    return f'''from math import atan2

POSES = {table!r}

def solve(eye):
    # Initial observation only. Each row is held for six 20 ms ticks.
    phase = int(({offset} + {height} * eye[2] + {angle} * atan2(eye[4], eye[3])) % 48)
    return [phase, POSES]

def play(eye):
    phase, poses = solve(eye)
    return [], [poses[((phase + tick) % 48) // 6] for tick in range(48)]
'''


@lru_cache(maxsize=2)
def plant(scene, thick):
    with np.load(scene, allow_pickle=False) as data:
        binary = data["mjb_thick" if thick else "mjb"].tobytes()
        model = mj.MjModel.from_binary_path("hand.mjb", {"hand.mjb": binary})
        return model, data["static"], data["dynamic"], float(data["speed"].item())


def release(model, seed):
    rng = np.random.default_rng(seed)
    d = mj.MjData(model)
    d.qpos[:22] = 0
    d.qpos[22:25] = rng.uniform([-.115, -.015, .35], [-.085, .015, .65])
    yaw, pitch = rng.uniform([-180, -10], [180, 10])
    a, b = np.deg2rad([yaw, -pitch]) / 2
    c, s = np.cos(a), np.sin(a)
    d.qpos[25:] = c*np.cos(b), -s*np.sin(b), c*np.sin(b), s*np.cos(b)
    mj.mj_forward(model, d)

    def noise(bound):
        axis = rng.normal(size=3)
        quat, matrix = np.empty(4), np.empty(9)
        mj.mju_axisAngle2Quat(quat, axis / np.linalg.norm(axis), rng.uniform(-bound, bound))
        mj.mju_quat2Mat(matrix, quat)
        return matrix.reshape(3, 3)

    palm = d.xmat[1].reshape(3, 3)
    shift = rng.uniform(-.008, .008, 3)
    bias = noise(.05)
    pos = (d.qpos[22:25] - d.xpos[1]) @ palm + shift + rng.uniform(-.002, .002, 3)
    axis = d.xmat[-1].reshape(3, 3)[:, 0]
    direction = noise(.015) @ bias @ (axis @ palm)
    return d, [*(np.tanh(4 * pos) / 4), *direction]


def cases(split, seed, assets, trials):
    # A fixed development distribution. Holdout uses disjoint seeds, paired across sizes.
    start = seed % 1_000_000 if split == "dev" else 2_000_000 + seed % 1_000_000_000
    for thick in ((False, True) if split == "holdout" else (False,)):
        model = plant(assets / "scene.npz", thick)[0]
        for i in range(trials if split == "holdout" else 10):
            _, eye = release(model, start+i)
            yield ("17.6mm" if thick else "16mm"), eye, (start+i, thick)


def simulate(job):
    scene, (seed, thick), (phase, table) = job
    m, static, dynamic, speed = plant(scene, thick)
    m.dof_frictionloss[:22] = static
    d, _ = release(m, seed)
    pen, = np.flatnonzero(m.geom_bodyid == m.nbody - 1)
    radius, half = m.geom_size[pen, :2]
    substeps = round(.02 / m.opt.timestep)
    dx, dy = d.xmat[-1, 0], d.xmat[-1, 3]
    net, touched, failure = 0., False, None
    friction_gap = static - dynamic
    for step in range(3000 * substeps):
        if step % substeps == 0:
            d.ctrl[::2] = table[((phase + step // substeps) % 48) // 6]
        m.dof_frictionloss[:22] = dynamic + friction_gap * np.exp(-(d.qvel[:22] / speed)**2)
        mj.mj_step(m, d)
        if d.warning.number.any():
            failure = "physics"
            break
        if not touched and d.ncon:
            contacts = d.contact
            hands = (m.geom_bodyid[contacts.geom] != 0).all(axis=1)
            touched = bool((hands & (contacts.geom == pen).any(axis=1) & (contacts.dist <= 0)).any())
        w, x, y, z = d.qpos[25:]
        ax, ay, az = 1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y)
        bottom = d.qpos[24] - radius * math.sqrt(max(0, 1-az*az)) - half * abs(az)
        if bottom <= 0:
            failure = "dropped" if touched else "missed"
            break
        net += dx*ay - dy*ax
        dx, dy = ax, ay
    turns = abs(net) / math.tau
    if failure is None and not (touched and math.isfinite(turns) and turns >= 10):
        failure = "insufficient turns"
    return dict(seed=seed, turns=round(turns, 3), failure=failure)


def batch_loss(cases, predictions, assets):
    jobs = []
    for (_, _, target), plan in zip(cases, predictions, strict=True):
        if not isinstance(plan, list) or len(plan) != 2:
            raise ValueError("expected phase and poses")
        phase, table = plan
        if (type(phase) is not int or not 0 <= phase < 48
                or not isinstance(table, list) or len(table) != 8
                or any(not isinstance(row, list) or len(row) != 22 for row in table)
                or any(type(v) not in (int, float) or not -4 <= v <= 4 for row in table for v in row)):
            raise ValueError("invalid phase or pose table")
        jobs.append((assets / "scene.npz", target, plan))
    with ProcessPoolExecutor(max_workers=4) as pool:
        details = list(pool.map(simulate, jobs))
    return [int(r["failure"] is not None) for r in details], details


def search(exp, assets, trial):
    table = poses(assets / "policy.txt")
    # Approximately pi-periodic pen direction, falling height changes arrival time.
    # The structure and initial slopes come from the published policy family.
    def attempt(offset, height, angle, parent):
        source = policy(table, offset, height, angle)
        row = trial(exp, source, f"phase offset={offset}, height={height}, yaw={angle}", parent)
        return row["mean"], row["worst_group"], row["id"], offset

    coarse = [attempt(k, -140, -15.28, 0) for k in range(0, 48, 8)]
    _, _, parent, center = min(coarse)
    fine = [attempt(center + delta, -140, -15.28, parent) for delta in (-2, 2)]
    _, _, parent, center = min(coarse + fine)
    # Change height sensitivity while keeping timing near the center of the observation range.
    slopes = [attempt(round(center - diff*.23, 2), -140 + diff, -15.28, parent)
              for diff in (-30, 30)]
    return min(coarse + fine + slopes)[2]


BUDGET = 11


def versions():
    return {"numpy": np.__version__, "mujoco": mj.__version__}


def baseline(assets):
    return policy(poses(assets / "policy.txt"), 0)
